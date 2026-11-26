"""Local training jobs: immutable datasets, one worker, atomic checkpoints.

The numerical engine is independent of HTTP. No user originals are copied or
modified; each job owns a snapshot of the already aligned face crops.
"""
from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import re
import shutil
import threading
import time
import uuid

import cv2
import torch

from .model import describe_model
from .storage import Store, write_json

ACTIVE_STATES = {"preparing", "running", "stopping"}
CHECKPOINT_NAME = re.compile(r"step-[0-9]+-[a-f0-9]{32}")


def now():
    return datetime.now(timezone.utc).isoformat()


def integer(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"{label}需为 {minimum}～{maximum} 的整数")
    return value


class TrainingManager:
    def __init__(self, store, device, on_checkpoint, engine_factory=None):
        self.store, self.device, self.on_checkpoint = store, device, on_checkpoint
        self.engine_factory = engine_factory
        self.root = store.root / "training"
        self.root.mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.jobs = {}
        self.active_id = None
        self.worker = None
        self.stop_event = threading.Event()
        self.closed = False
        self._restore()

    def _persist(self, job):
        job["updated_at"] = now()
        write_json(self.root / job["id"] / "job.json", job)

    def _checkpoint(self, job_id):
        directory = self.root / Store.validate_id(job_id)
        pointer = directory / "latest.json"
        if not pointer.exists():
            return None
        data = json.loads(pointer.read_text(encoding="utf-8"))
        name = data.get("directory", "")
        if not isinstance(name, str) or not CHECKPOINT_NAME.fullmatch(name):
            raise ValueError("训练存档指针无效")
        path = (directory / "checkpoints" / name).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_dir():
            raise ValueError("训练存档目录不存在")
        descriptor = describe_model(path)
        if descriptor["iteration"] != data.get("iteration") or not (path / "trainer.pt").is_file():
            raise ValueError("训练存档不完整")
        return path, descriptor["iteration"]

    def _restore(self):
        for file in sorted(self.root.glob("*/job.json")):
            try:
                job = json.loads(file.read_text(encoding="utf-8"))
                if Store.validate_id(job["id"]) != file.parent.name:
                    continue
                checkpoint = self._checkpoint(job["id"])
                interrupted = job["state"] in ACTIVE_STATES
                if checkpoint:
                    directory, iteration = checkpoint
                    job["saved_iteration"] = iteration
                    job["iteration"] = iteration
                    job["model_id"] = self.on_checkpoint(deepcopy(job), directory)
                    if interrupted:
                        job["state"] = "paused"
                        job["error"] = "上次服务退出，已恢复到最近保存的迭代；可以继续训练。"
                elif interrupted or job.get("saved_iteration", 0):
                    job.update(state="failed", iteration=0, saved_iteration=0, model_id=None,
                               error="上次服务退出时尚无存档，请重新创建训练任务。")
                self.jobs[job["id"]] = job
                self._persist(job)
                # Staging directories never become resume candidates.
                for temporary in (file.parent / "checkpoints").glob(".pending-*"):
                    if temporary.is_dir() and not temporary.is_symlink():
                        shutil.rmtree(temporary)
            except (ValueError, KeyError, TypeError, OSError):
                # Leave damaged local records intact for recovery; expose a clear
                # failed entry when a valid job id is available.
                if re.fullmatch(r"[a-f0-9]{32}", file.parent.name):
                    self.jobs[file.parent.name] = {
                        "id": file.parent.name, "name": "存档不可读取", "state": "failed",
                        "iteration": 0, "saved_iteration": 0, "target_iteration": 0,
                        "config": {}, "model_id": None, "preview_url": None, "loss": None,
                        "error": "训练记录或存档损坏，原文件已保留。请重新创建任务。",
                        "created_at": "", "updated_at": "", "seconds_per_step": None,
                    }

    def status(self):
        with self.lock:
            return {"jobs": sorted(deepcopy(list(self.jobs.values())), key=lambda j: j["created_at"], reverse=True),
                    "active_id": self.active_id}

    def is_active(self):
        with self.lock:
            return self.active_id is not None

    def _available(self):
        if self.closed:
            raise ValueError("服务正在退出，请重新启动后操作")
        if self.active_id is not None:
            raise ValueError("已有训练任务正在运行，请先暂停并保存")

    def _snapshot(self, identity, destination):
        destination.mkdir()
        original = self.store.identity_path(identity["id"])
        for item in identity["items"]:
            item_id = Store.validate_id(item["id"])
            crop = (original / (item_id + ".jpg")).resolve()
            if not crop.is_relative_to(original) or not crop.is_file():
                raise ValueError("素材人脸文件缺失，请检查人物素材库")
            shutil.copyfile(crop, destination / crop.name)
            write_json(destination / ("item-" + item_id + ".json"), item)

    def start(self, payload):
        with self.lock:
            self._available()
            source_id = Store.validate_id(payload.get("source_id"))
            target_id = Store.validate_id(payload.get("target_id"))
            if source_id == target_id:
                raise ValueError("源人物与目标人物需分别选择两个不同的人物素材库")
            source = self.store.identity(source_id)
            target = self.store.identity(target_id)
            if not source["count"] or not target["count"]:
                raise ValueError("源人物和目标人物都需要先添加照片素材")
            name = payload.get("name", "")
            if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80:
                raise ValueError("请填写 1～80 字的训练任务名称")
            resolution = payload.get("resolution", 128)
            if type(resolution) is not int or resolution not in (128, 256):
                raise ValueError("训练分辨率请选择 128 或 256")
            batch = integer(payload.get("batch_size", 2), "批量大小", 1, 4)
            if batch not in (1, 2, 4):
                raise ValueError("批量大小请选择 1、2 或 4")
            steps = integer(payload.get("steps", 1000), "训练迭代数", 1, 100000)
            job_id = uuid.uuid4().hex
            directory = self.root / job_id
            directory.mkdir()
            try:
                self._snapshot(source, directory / "source")
                self._snapshot(target, directory / "target")
                (directory / "checkpoints").mkdir()
                job = {"id": job_id, "name": name.strip(), "source_id": source_id, "target_id": target_id,
                       "source_name": source["name"], "target_name": target["name"],
                       "source_count": source["count"], "target_count": target["count"],
                       "config": {"resolution": resolution, "batch_size": batch,
                                  "learning_rate": 0.0001, "seed": int(job_id[:8], 16)},
                       "state": "preparing", "iteration": 0, "saved_iteration": 0,
                       "target_iteration": steps, "loss": None, "preview_url": None, "model_id": None,
                       "error": None, "seconds_per_step": None, "created_at": now(), "updated_at": now()}
                self._persist(job)
                self.jobs[job_id] = job
            except Exception:
                shutil.rmtree(directory)
                raise
            self._launch(job, None)
            return deepcopy(job)

    def _launch(self, job, checkpoint):
        self.stop_event = threading.Event()
        self.active_id = job["id"]
        self.worker = threading.Thread(target=self._run, args=(job["id"], checkpoint, self.stop_event),
                                       name="facework-training", daemon=False)
        self.worker.start()

    def stop(self, job_id):
        with self.lock:
            job = self.jobs.get(Store.validate_id(job_id))
            if job is None:
                raise ValueError("训练任务不存在")
            if self.active_id == job_id and job["state"] in ACTIVE_STATES:
                self.stop_event.set()
                job["state"] = "stopping"
                self._persist(job)
            return deepcopy(job)

    def resume(self, job_id, payload):
        with self.lock:
            self._available()
            job = self.jobs.get(Store.validate_id(job_id))
            if job is None:
                raise ValueError("训练任务不存在")
            checkpoint = self._checkpoint(job_id)
            if checkpoint is None:
                raise ValueError("此任务尚未保存模型，请重新创建训练任务")
            steps = integer(payload.get("steps", 1000), "追加迭代数", 1, 100000)
            directory, iteration = checkpoint
            job.update(state="preparing", iteration=iteration, saved_iteration=iteration,
                       target_iteration=iteration + steps, error=None, seconds_per_step=None)
            self._persist(job)
            self._launch(job, directory)
            return deepcopy(job)

    def _preview(self, engine, job):
        ok, encoded = cv2.imencode(".png", engine.preview())
        if not ok:
            raise ValueError("训练预览无法编码")
        directory = self.root / job["id"]
        temporary = directory / "preview.tmp"
        temporary.write_bytes(encoded.tobytes())
        temporary.replace(directory / "preview.png")
        with self.lock:
            job["preview_url"] = f'/data/training/{job["id"]}/preview.png?v={engine.iteration}'

    def _save(self, engine, job):
        directory = self.root / job["id"]
        checkpoints = directory / "checkpoints"
        token = uuid.uuid4().hex
        staging = checkpoints / (".pending-" + token)
        staging.mkdir()
        try:
            engine.save(staging)
            info = describe_model(staging)
            if info["iteration"] != engine.iteration or not (staging / "trainer.pt").is_file():
                raise ValueError("训练器未保存完整存档")
            published = checkpoints / f"step-{engine.iteration}-{token}"
            staging.rename(published)
            write_json(directory / "latest.json", {"directory": published.name, "iteration": engine.iteration})
            with self.lock:
                job["saved_iteration"] = engine.iteration
                self._persist(job)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        # Callback takes Runtime.lock, so never call it while holding self.lock.
        model_id = self.on_checkpoint(deepcopy(job), published)
        with self.lock:
            job["model_id"] = model_id
            self._persist(job)
        # Only prune our own versioned directories, after successful publication.
        versions = sorted((p for p in checkpoints.iterdir() if CHECKPOINT_NAME.fullmatch(p.name)
                           and p.is_dir() and not p.is_symlink()), key=lambda p: int(p.name.split("-")[1]), reverse=True)
        for old in versions[2:]:
            if old != published:
                shutil.rmtree(old)

    def _run(self, job_id, checkpoint, stop):
        engine = None
        job = self.jobs[job_id]
        try:
            factory = self.engine_factory
            if factory is None:
                from .training_core import TrainingEngine
                factory = TrainingEngine
            directory = self.root / job_id
            engine = factory(directory / "source", directory / "target", deepcopy(job["config"]), self.device,
                             resume_path=checkpoint)
            with self.lock:
                job["state"] = "stopping" if stop.is_set() else "running"
                job["iteration"] = engine.iteration
                self._persist(job)
            last_save = last_preview = time.monotonic()
            while engine.iteration < job["target_iteration"] and not stop.is_set():
                started = time.monotonic()
                loss = engine.step()
                elapsed = time.monotonic() - started
                with self.lock:
                    job.update(iteration=engine.iteration, loss=loss, seconds_per_step=elapsed)
                stamp = time.monotonic()
                if engine.iteration == 1 or engine.iteration % 10 == 0 or stamp - last_preview >= 10:
                    self._preview(engine, job)
                    last_preview = stamp
                if engine.iteration == 1 or engine.iteration % 25 == 0 or stamp - last_save >= 30:
                    self._save(engine, job)
                    last_save = time.monotonic()
                with self.lock:
                    self._persist(job)
            if engine.iteration > 0:
                self._preview(engine, job)
                if engine.iteration != job["saved_iteration"]:
                    self._save(engine, job)
            with self.lock:
                job["state"] = "paused" if stop.is_set() else "completed"
                if not engine.iteration:
                    job["error"] = "已在第一次迭代前暂停，尚无模型存档；请重新创建任务。"
                self._persist(job)
        except Exception as exc:
            with self.lock:
                job["state"] = "failed"
                job["error"] = f"训练失败：{type(exc).__name__}: {exc}。已保存的存档仍可继续。"
                try:
                    self._persist(job)
                except OSError:
                    pass
        finally:
            del engine
            gc.collect()
            try:
                if self.device == "mps" and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                elif self.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            finally:
                with self.lock:
                    self.active_id = None

    def close(self):
        with self.lock:
            self.closed = True
            self.stop_event.set()
            if self.active_id and self.jobs[self.active_id]["state"] in ACTIVE_STATES:
                self.jobs[self.active_id]["state"] = "stopping"
            worker = self.worker
        if worker and worker.is_alive():
            worker.join()
