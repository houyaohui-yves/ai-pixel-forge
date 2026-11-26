"""Sequential, resumable visual auditions of saved identities on fixed targets.

The runtime admits one compute task at a time. This manager owns a short-held
state lock, while inference runs without either HTTP/runtime or state locks.
Identity means and targets are copied once, so a resumed comparison uses the
same material even after the library or source video has changed.
"""
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import threading
import uuid

import numpy as np

from .geometry import align_face
from .pipeline import BlendOptions
from .storage import save_png, write_json


ACTIVE = {"running", "pausing"}
TERMINAL = {"completed", "failed"}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ComparisonManager:
    def __init__(self, runtime):
        self.runtime = runtime
        self.store = runtime.store
        self.root = self.store.root / "comparisons"
        if self.root.is_symlink() or not self.root.resolve().is_relative_to(self.store.root):
            raise ValueError("人物对比目录不能指向其他位置")
        self.root.mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.jobs = {}
        self.active_id = None
        self.worker = None
        self.stop_event = threading.Event()
        self.closed = False
        for directory in self.root.iterdir():
            if not directory.is_dir() or directory.is_symlink() or directory.name.startswith("."):
                continue
            try:
                self.store.validate_id(directory.name)
                job = self.runtime.diagnostics._json(directory / "job.json", directory)
                if job.get("id") != directory.name or not isinstance(job.get("candidates"), list) or not isinstance(job.get("targets"), list):
                    continue
                if job["state"] in ACTIVE:
                    job["state"] = "interrupted"
                    for candidate in job["candidates"]:
                        for result in candidate["results"]:
                            if result["state"] == "running":
                                result["state"] = "pending"
                    self._save(job)
                self.jobs[job["id"]] = job
            except (ValueError, TypeError, KeyError, OSError):
                continue

    def _directory(self, job_id):
        path = self.root / self.store.validate_id(job_id)
        if path.is_symlink() or not path.resolve().is_relative_to(self.root):
            raise ValueError("无效的人物对比路径")
        return path

    def _job(self, job_id):
        self.store.validate_id(job_id)
        if job_id not in self.jobs:
            raise ValueError("人物对比记录不存在")
        return self.jobs[job_id]

    def _save(self, job):
        job["updated_at"] = now()
        results = [result for candidate in job["candidates"] for result in candidate["results"]]
        job["progress"] = {"done": sum(result["state"] in TERMINAL for result in results),
                           "failed": sum(result["state"] == "failed" for result in results), "total": len(results)}
        write_json(self._directory(job["id"]) / "job.json", job)

    @staticmethod
    def _public(job):
        # Private means, fingerprints and target landmarks never enter job.json.
        return deepcopy(job)

    def _available(self):
        if self.closed:
            raise ValueError("服务正在退出")
        if self.active_id is not None:
            raise ValueError("已有人物对比正在处理，请先暂停并等待保存")

    def is_active(self):
        with self.lock:
            return self.active_id is not None

    def status(self):
        with self.lock:
            jobs = sorted(self.jobs.values(), key=lambda job: job["updated_at"], reverse=True)
            return {"jobs": [self._public(job) for job in jobs], "active_id": self.active_id}

    def get(self, job_id):
        with self.lock:
            return self._public(self._job(job_id))

    def create(self, payload):
        with self.runtime.lock:
            self.runtime.require_idle_training()
            with self.lock:
                self._available()
            if not isinstance(payload, dict):
                raise ValueError("人物对比参数需为对象")
            targets = payload.get("targets")
            if not isinstance(targets, list) or not 1 <= len(targets) <= 5:
                raise ValueError("请选择 1～5 张目标画面并逐张指定人脸")
            ids = payload.get("identity_ids")
            if not isinstance(ids, list) or not ids:
                raise ValueError("请至少选择一位已建立身份档案的人物")
            ids = [self.store.validate_id(value) for value in ids]
            if len(set(ids)) != len(ids):
                raise ValueError("人物选择不能重复")
            name = payload.get("name", "人物试换对比")
            if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100:
                raise ValueError("对比名称需为 1～100 个字符")
            options = BlendOptions.from_dict(payload, feather=8, erode=2)
            ready = self.runtime.identity_engine.status()
            if not ready.get("ready"):
                raise ValueError("人物换脸引擎尚未就绪：" + "；".join(ready.get("issues", [])))
            job_id = uuid.uuid4().hex
            pending = self.root / (".pending-" + job_id)
            pending.mkdir()
            url = f"/data/comparisons/{job_id}/"
            private = {"version": 1, "engine": self.runtime.identity_engine.fingerprint, "targets": [], "sources": []}
            job = {"id": job_id, "name": name.strip(), "created_at": now(), "updated_at": now(),
                   "state": "paused", "targets": [], "candidates": [], "progress": {},
                   "favorite_ids": [], "options": asdict(options), "error": None}
            try:
                resolver = self.runtime.diagnostics
                canonical_targets = []
                for index, descriptor in enumerate(targets):
                    canonical, refs, paths, label, _ = resolver._resolve(descriptor, source=False)
                    if canonical in canonical_targets:
                        raise ValueError("同一张画面中的同一人脸不能重复加入对比")
                    canonical_targets.append(canonical)
                    stamps = resolver._manifest(paths)
                    ref = refs[0]
                    image = resolver._image(ref["path"])
                    crop, _ = align_face(image, np.asarray(ref["face"]["landmarks"], np.float32), 256, "f")
                    filename = f"target-{index}.png"
                    save_png(pending / filename, image)
                    save_png(pending / f"target-{index}-crop.png", crop)
                    if resolver._manifest(paths) != stamps:
                        raise ValueError("准备对比期间目标素材已变化，请重新选择")
                    record = {"index": index, "label": label, "url": url + filename,
                              "crop_url": url + f"target-{index}-crop.png"}
                    if canonical["kind"] == "video":
                        info = resolver._json(ref["path"].with_suffix(".json"), ref["path"].parent)
                        record["time"] = info["time"]
                    job["targets"].append(record)
                    private["targets"].append({"file": filename, "sha256": digest(pending / filename),
                                               "face": deepcopy(ref["face"]), "original": canonical})
                for identity_id in ids:
                    embedding, profile = self.runtime.profiles.get(identity_id)
                    info = self.store.identity(identity_id)
                    area = self.store.identity_path(identity_id)
                    # A visible, fixed representative of the full profile, not a
                    # different, target-specific profile selected by a score.
                    first_id = profile["item_ids"][0]
                    source = resolver._file(area / (first_id + ".jpg"), area)
                    filename = f"source-{identity_id}.png"
                    save_png(pending / filename, resolver._image(source))
                    check_vector, check_profile = self.runtime.profiles.get(identity_id)
                    if profile["fingerprint"] != check_profile["fingerprint"] or not np.array_equal(embedding, check_vector):
                        raise ValueError("准备对比期间人物档案已变化，请重新开始")
                    private["sources"].append({"identity_id": identity_id, "embedding": embedding.tolist(),
                                               "profile_fingerprint": profile["fingerprint"], "item_ids": profile["item_ids"]})
                    job["candidates"].append({"identity_id": identity_id, "name": info["name"], "source_url": url + filename,
                        "results": [{"target_index": index, "state": "pending"} for index in range(len(targets))]})
                write_json(pending / "private.json", private)
                job["progress"] = {"done": 0, "failed": 0, "total": len(ids) * len(targets)}
                write_json(pending / "job.json", job)
                pending.rename(self._directory(job_id))
            except BaseException:
                shutil.rmtree(pending, ignore_errors=True)
                raise
            with self.lock:
                self.jobs[job_id] = job
                self._launch(job)
                return self._public(job)

    def _snapshot(self, job):
        directory = self._directory(job["id"])
        private = self.runtime.diagnostics._json(directory / "private.json", directory)
        if private.get("version") != 1 or private.get("engine") != self.runtime.identity_engine.fingerprint:
            raise ValueError("人物对比快照或引擎版本已改变，请重新创建对比")
        if len(private.get("targets", [])) != len(job["targets"]) or len(private.get("sources", [])) != len(job["candidates"]):
            raise ValueError("人物对比快照不完整，请重新创建")
        for index, target in enumerate(private["targets"]):
            if target.get("file") != f"target-{index}.png":
                raise ValueError("无效的目标快照路径")
            path = self.runtime.diagnostics._file(directory / target["file"], directory)
            if digest(path) != target["sha256"]:
                raise ValueError("已保存目标画面已改变，请重新创建对比")
        for source, candidate in zip(private["sources"], job["candidates"]):
            if source["identity_id"] != candidate["identity_id"]:
                raise ValueError("人物快照与对比记录不匹配")
            self.runtime.profiles._validate_mean(source["embedding"])
        return private

    def _launch(self, job):
        self._available()
        self.active_id = job["id"]
        self.stop_event = threading.Event()
        job.update(state="running", error=None)
        try:
            self._save(job)
            self.worker = threading.Thread(target=self._worker, args=(job["id"],), daemon=True,
                                           name="facework-comparison-" + job["id"][:8])
            self.worker.start()
        except BaseException as exc:
            self.active_id = None
            job.update(state="failed", error="无法启动人物对比：" + str(exc)[:400])
            self._save(job)
            raise

    def pause(self, job_id):
        with self.lock:
            job = self._job(job_id)
            if self.active_id != job_id:
                raise ValueError("该人物对比当前未运行")
            if job["state"] not in ACTIVE:
                return self._public(job)
            self.stop_event.set()
            job["state"] = "pausing"
            self._save(job)
            return self._public(job)

    def resume(self, job_id):
        with self.runtime.lock:
            self.runtime.require_idle_training()
            with self.lock:
                self._available()
                job = self._job(job_id)
                if job["state"] not in ("paused", "interrupted", "failed", "completed_with_errors"):
                    raise ValueError("该人物对比没有待继续的结果")
                self._snapshot(job)
                for candidate in job["candidates"]:
                    for index, result in enumerate(candidate["results"]):
                        if result["state"] != "completed":
                            candidate["results"][index] = {"target_index": result["target_index"], "state": "pending"}
                self._launch(job)
                return self._public(job)

    def _worker(self, job_id):
        job = self.jobs[job_id]
        try:
            private = self._snapshot(job)
            directory = self._directory(job_id)
            options = BlendOptions.from_dict(job["options"], erode=2)
            self.runtime.pipeline.invalidate_model()
            for candidate, source in zip(job["candidates"], private["sources"]):
                embedding = self.runtime.profiles._validate_mean(source["embedding"])
                for result in candidate["results"]:
                    if result["state"] == "completed":
                        continue
                    if self.stop_event.is_set():
                        break
                    index = result["target_index"]
                    target = private["targets"][index]
                    with self.lock:
                        result["state"] = "running"
                        self._save(job)
                    basename = f"result-{candidate['identity_id']}-{index}-{uuid.uuid4().hex}"
                    result_path = directory / (basename + ".png")
                    crop_path = directory / (basename + "-crop.png")
                    try:
                        image_path = self.runtime.diagnostics._file(directory / target["file"], directory)
                        if digest(image_path) != target["sha256"]:
                            raise ValueError("对比中的目标快照发生变化，请重新创建对比")
                        image = self.runtime.diagnostics._image(image_path)
                        output = self.runtime.identity_engine.process_frame(image, embedding, face=target["face"], options=options)
                        crop, _ = align_face(output.image, np.asarray(target["face"]["landmarks"], np.float32), 256, "f")
                        save_png(result_path, output.image)
                        save_png(crop_path, crop)
                        with self.lock:
                            result.update(state="completed", result_url=f"/data/comparisons/{job_id}/{result_path.name}",
                                          crop_url=f"/data/comparisons/{job_id}/{crop_path.name}",
                                          elapsed_ms=output.elapsed_ms, warnings=list(output.warnings))
                            self._save(job)
                    except Exception as exc:
                        result_path.unlink(missing_ok=True)
                        crop_path.unlink(missing_ok=True)
                        with self.lock:
                            result.clear()
                            result.update(target_index=index, state="failed", error=str(exc)[:600])
                            self._save(job)
                if self.stop_event.is_set():
                    break
            with self.lock:
                results = [result for candidate in job["candidates"] for result in candidate["results"]]
                if all(result["state"] in TERMINAL for result in results):
                    job["state"] = "completed_with_errors" if any(result["state"] == "failed" for result in results) else "completed"
                else:
                    job["state"] = "paused"
        except Exception as exc:
            with self.lock:
                job.update(state="failed", error=str(exc)[:600])
        finally:
            with self.lock:
                try:
                    self._save(job)
                finally:
                    self.active_id = None

    def favorite(self, job_id, payload):
        with self.lock:
            job = self._job(job_id)
            identity_id = self.store.validate_id(payload.get("identity_id"))
            if type(payload.get("selected")) is not bool:
                raise ValueError("收藏状态需为布尔值")
            if identity_id not in [candidate["identity_id"] for candidate in job["candidates"]]:
                raise ValueError("该人物不在此次对比中")
            ids = set(job["favorite_ids"])
            if payload["selected"]:
                ids.add(identity_id)
            else:
                ids.discard(identity_id)
            job["favorite_ids"] = [candidate["identity_id"] for candidate in job["candidates"] if candidate["identity_id"] in ids]
            self._save(job)
            return self._public(job)

    def delete(self, job_id):
        with self.lock:
            self._job(job_id)
            if self.active_id == job_id:
                raise ValueError("请先暂停人物对比并等待保存后再删除")
            shutil.rmtree(self._directory(job_id))
            del self.jobs[job_id]

    def close(self):
        with self.lock:
            self.closed = True
            if self.active_id:
                self.stop_event.set()
        if self.worker and self.worker.is_alive():
            self.worker.join()
