"""Persist local, directional face-pair diagnostics and reproducible trial swaps.

Basic diagnostics only use saved detector landmarks and image pixels. Identity
inference is opt-in. The runtime lock serializes inference and report mutations.
"""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import uuid

import cv2
import numpy as np

from .compatibility import analyze_pair, render_face, LIMITS, OCCLUSION
from .pipeline import BlendOptions
from .storage import save_png, write_json


IDENTITY_NOTE = "ArcFace 余弦值仅描述身份表征接近程度，不是换脸适配度、成功率或自然度；越像并不等于换得越好。"
STALE = "诊断所用素材、身份档案或引擎已变化，请重新进行诊断后再试换"


class DiagnosisManager:
    def __init__(self, runtime):
        self.runtime = runtime
        self.store = runtime.store
        self.root = self.store.root / "diagnostics"
        if not self.root.resolve().is_relative_to(self.store.root):
            raise ValueError("诊断目录不能指向数据目录之外")
        self.root.mkdir(exist_ok=True)

    def _directory(self, report_id):
        report_id = self.store.validate_id(report_id)
        path = self.root / report_id
        if path.is_symlink() or not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("无效的诊断目录")
        if not (path / "report.json").is_file():
            raise ValueError("诊断报告不存在")
        return path

    def _file(self, path, area=None):
        """Keep records in their expected area, including symlink resolution."""
        path = Path(path)
        area = Path(area or self.store.root).resolve()
        if not area.is_relative_to(self.store.root) or not path.resolve().is_relative_to(area) or not path.is_file():
            raise ValueError("素材文件不存在或路径无效，请重新导入")
        return path

    def _json(self, path, area=None):
        try:
            value = json.loads(self._file(path, area).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("素材记录无法读取，请重新导入") from exc
        if not isinstance(value, dict):
            raise ValueError("素材记录无效，请重新导入")
        return value

    def _image(self, path):
        try:
            result = cv2.imdecode(np.frombuffer(self._file(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        except (cv2.error, OSError) as exc:
            raise ValueError("素材图片无法读取，请重新导入") from exc
        if result is None:
            raise ValueError("素材图片无法读取，请重新导入")
        return result

    def _stamp(self, path):
        path = self._file(path)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return {"path": path.relative_to(self.store.root).as_posix(), "sha256": digest}

    def _manifest(self, paths):
        return [self._stamp(path) for path in dict.fromkeys(paths)]

    def _verify(self, private):
        try:
            if private["engine"] != self.runtime.identity_engine.fingerprint:
                raise ValueError(STALE)
            for entry in private["files"]:
                if self._stamp(self.store.root / entry["path"]) != entry:
                    raise ValueError(STALE)
            if private["source"]["kind"] == "identity":
                _, profile = self.runtime.profiles.get(private["source"]["identity_id"])
                if profile["fingerprint"] != private["profile_fingerprint"]:
                    raise ValueError(STALE)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise ValueError(STALE) from exc

    @staticmethod
    def _face(record, descriptor):
        index = descriptor.get("face_index")
        faces = record.get("faces", [])
        if type(index) is not int or not 0 <= index < len(faces):
            raise ValueError("请明确选择一张有效人脸；多人照片需要点选人脸")
        return faces[index]

    def _resolve(self, descriptor, *, source):
        if not isinstance(descriptor, dict):
            raise ValueError("请选择源 A 和目标 B 素材")
        kind = descriptor.get("kind")
        paths = []
        if kind == "image":
            image_id = self.store.validate_id(descriptor.get("image_id"))
            area = self.store.root / "images"
            path = self._file(area / (image_id + ".png"), area)
            record_path = self._file(path.with_suffix(".json"), area)
            face = self._face(self._json(record_path, area), descriptor)
            canonical = {"kind": kind, "image_id": image_id, "face_index": descriptor["face_index"]}
            label = ("源照片 A" if source else "目标照片 B") + f" · 人脸 {descriptor['face_index'] + 1}"
            refs = [{"path": path, "face": face, "label": label}]
            paths = [path, record_path]
            profile = None
        elif kind == "video" and not source:
            job_id = self.store.validate_id(descriptor.get("job_id"))
            reference_id = self.store.validate_id(descriptor.get("reference_id"))
            job = self.runtime.video.get(job_id)
            path = self.runtime.video.file(job_id, "analysis", reference_id + ".png")
            area = path.parent
            record_path = self._file(area / (reference_id + ".json"), area)
            record = self._json(record_path, area)
            face = self._face(record, descriptor)
            canonical = {"kind": kind, "job_id": job_id, "reference_id": reference_id,
                         "face_index": descriptor["face_index"]}
            label = f"{job.get('name') or job.get('filename', '视频参考帧')} · {float(record.get('time', 0)):.2f} 秒 · 人脸 {descriptor['face_index'] + 1}"
            refs = [{"path": path, "face": face, "label": label}]
            paths = [path, record_path]
            profile = None
        elif kind == "identity" and source:
            identity_id = self.store.validate_id(descriptor.get("identity_id"))
            area = self.store.identity_path(identity_id)
            info = self.store.identity(identity_id)
            _, profile = self.runtime.profiles.get(identity_id)
            ids = descriptor.get("item_ids", profile["item_ids"][:4])
            if not isinstance(ids, list) or not 1 <= len(ids) <= 4:
                raise ValueError("请选择 1～4 张已建档的人物参考图")
            ids = [self.store.validate_id(value) for value in ids]
            if len(set(ids)) != len(ids) or any(value not in profile["item_ids"] for value in ids):
                raise ValueError("请选择当前身份档案内的 1～4 张不同参考图")
            items = {item["id"]: item for item in info["items"]}
            refs = []
            # Verify all profile sources, including references not inspected here:
            # the trial uses the complete saved mean, never a newly built subset.
            paths = [self._file(area / name, area) for name in ("identity.json", "profile.json")]
            for item_id in profile["item_ids"]:
                paths.extend(self._file(area / name, area) for name in
                             (item_id + "-source.png", "item-" + item_id + ".json"))
            for item_id in ids:
                item = items[item_id]
                metadata = item["metadata"]
                face = {"box": metadata["source_rect"], "landmarks": metadata["source_landmarks"]}
                refs.append({"path": self._file(area / (item_id + "-source.png"), area), "face": face,
                             "label": item.get("filename", item_id), "item_id": item_id})
            canonical = {"kind": kind, "identity_id": identity_id, "item_ids": ids}
            label = info["name"] + " · 身份档案"
        else:
            raise ValueError("不支持的素材类型；源需为照片或身份档案，目标需为照片或视频参考帧")
        return canonical, refs, paths, label, profile

    @staticmethod
    def _cosine(first, second):
        first, second = np.asarray(first, np.float64), np.asarray(second, np.float64)
        if first.shape != (512,) or second.shape != (512,) or not np.isfinite(first).all() or not np.isfinite(second).all():
            raise ValueError("身份特征无效")
        norm = np.linalg.norm(first) * np.linalg.norm(second)
        if norm < 1e-12:
            raise ValueError("身份特征无效")
        return round(float(np.clip(np.dot(first, second) / norm, -1, 1)), 4)

    def create(self, payload):
        with self.runtime.lock:
            self.runtime.require_idle_training()
            if not isinstance(payload, dict):
                raise ValueError("诊断参数需为对象")
            occlusions = [payload.get(key + "_occlusion", "unknown") for key in ("source", "target")]
            if any(not isinstance(value, str) or value not in OCCLUSION for value in occlusions):
                raise ValueError("遮挡确认需为 unknown、clear 或 occluded")
            requested = payload.get("include_identity", False)
            if not isinstance(requested, bool):
                raise ValueError("身份相似度开关需为布尔值")
            source, sources, paths_a, label_a, profile = self._resolve(payload.get("source"), source=True)
            target, targets, paths_b, label_b, _ = self._resolve(payload.get("target"), source=False)
            private = {"source": source, "target": target, "files": self._manifest(paths_a + paths_b),
                       "engine": self.runtime.identity_engine.fingerprint,
                       "profile_fingerprint": profile["fingerprint"] if profile else None}
            target_ref = targets[0]
            target_image = self._image(target_ref["path"])
            report_id = uuid.uuid4().hex
            pending = self.root / (".pending-" + report_id)
            pending.mkdir()
            url = "/data/diagnostics/" + report_id + "/"
            identity = {"requested": requested, "available": False, "comparisons": [], "note": IDENTITY_NOTE,
                        "status": "not_requested" if not requested else "unavailable"}
            try:
                target_vector = None
                if requested:
                    try:
                        self.runtime.pipeline.invalidate_model()
                        target_vector = self.runtime.identity_engine.embed(target_image, target_ref["face"]["landmarks"])
                    except Exception as exc:
                        identity["reason"] = "可选身份指标不可用：" + str(exc)
                save_png(pending / "target.png", target_image)
                crop, overlay = render_face(target_image, target_ref["face"])
                save_png(pending / "target-crop.png", crop)
                save_png(pending / "target-landmarks.png", overlay)
                comparisons, source_images = [], []
                for index, ref in enumerate(sources):
                    source_image = self._image(ref["path"])
                    diagnosis = analyze_pair(source_image, ref["face"], target_image, target_ref["face"],
                                             source_occlusion=occlusions[0], target_occlusion=occlusions[1])
                    comparisons.append({"source_index": index, "diagnosis": diagnosis})
                    crop, overlay = render_face(source_image, ref["face"])
                    name = f"source-{index}"
                    save_png(pending / (name + ".png"), crop)
                    save_png(pending / (name + "-landmarks.png"), overlay)
                    image_info = {"label": ref["label"], "crop_url": url + name + ".png",
                                  "landmarks_url": url + name + "-landmarks.png"}
                    if "item_id" in ref:
                        image_info["item_id"] = ref["item_id"]
                    source_images.append(image_info)
                    if target_vector is not None:
                        try:
                            vector = self.runtime.identity_engine.embed(source_image, ref["face"]["landmarks"])
                            identity["comparisons"].append({"source_index": index, "cosine": self._cosine(vector, target_vector)})
                        except Exception as exc:
                            identity["reason"] = "部分可选身份指标不可用：" + str(exc)
                identity["available"] = len(identity["comparisons"]) == len(sources)
                if requested:
                    identity["status"] = "available" if identity["available"] else "unavailable"
                rank = {"try": 0, "unknown": 1, "risk": 2, "replace": 3}
                overall = dict(max(comparisons, key=lambda c: rank[c["diagnosis"]["overall"]["status"]])["diagnosis"]["overall"])
                if len(sources) > 1:
                    overall["summary"] += " 多张参考图采用较谨慎的提示；请分别查看每张的诊断依据。"
                report = {"id": report_id, "created_at": datetime.now(timezone.utc).isoformat(),
                          "source_label": label_a, "target_label": label_b, "source_kind": source["kind"],
                          "overall": overall, "source_images": source_images,
                          "target": {"label": label_b, "url": url + "target.png", "crop_url": url + "target-crop.png",
                                     "landmarks_url": url + "target-landmarks.png"},
                          "comparisons": comparisons, "identity": identity, "limits": list(LIMITS),
                          "trial": None, "can_trial": True}
                if profile:
                    report["source_profile"] = {"count": profile["count"], "inspected_count": len(sources),
                        "note": "诊断只检查所选参考图；试换使用完整的已保存身份档案，不改变档案，也不以参考图子集重新建档。"}
                self._verify(private)
                write_json(pending / "private.json", private)
                write_json(pending / "report.json", report)
                pending.rename(self.root / report_id)
                return report
            except BaseException:
                shutil.rmtree(pending, ignore_errors=True)
                raise

    def get(self, report_id):
        with self.runtime.lock:
            directory = self._directory(report_id)
            return self._json(directory / "report.json", directory)

    def list(self):
        with self.runtime.lock:
            reports = []
            for directory in self.root.iterdir():
                if not directory.is_dir() or directory.is_symlink() or directory.name.startswith("."):
                    continue
                try:
                    report = self.get(directory.name)
                    reports.append({key: report[key] for key in ("id", "created_at", "source_label", "target_label")}
                                   | {"status": report["overall"]["status"], "title": report["overall"]["title"],
                                      "has_trial": report["trial"] is not None})
                except (ValueError, KeyError, TypeError, OSError):
                    continue
            return sorted(reports, key=lambda r: r["created_at"], reverse=True)[:100]

    def trial(self, report_id, payload):
        with self.runtime.lock:
            self.runtime.require_idle_training()
            options = BlendOptions.from_dict(payload, feather=8, erode=2)
            directory = self._directory(report_id)
            report = self.get(report_id)
            private = self._json(directory / "private.json", directory)
            self._verify(private)
            _, sources, _, _, _ = self._resolve(private["source"], source=True)
            _, targets, _, _, _ = self._resolve(private["target"], source=False)
            target = targets[0]
            target_image = self._image(target["path"])
            self.runtime.pipeline.invalidate_model()
            if private["source"]["kind"] == "identity":
                vector, _ = self.runtime.profiles.get(private["source"]["identity_id"])
            else:
                source = sources[0]
                vector = self.runtime.identity_engine.embed(self._image(source["path"]), source["face"]["landmarks"])
            result = self.runtime.identity_engine.process_frame(target_image, vector, face=target["face"], options=options)
            outside = result.mask == 0
            checks = {"mask_pixels": int(np.count_nonzero(result.mask)),
                      "outside_mask_unchanged": bool(np.array_equal(result.image[outside], target_image[outside]))}
            warnings = list(result.warnings)
            if report["identity"]["requested"]:
                try:
                    before = self.runtime.identity_engine.embed(target_image, target["face"]["landmarks"])
                    after = self.runtime.identity_engine.embed(result.image, target["face"]["landmarks"])
                    checks["identity"] = {"source_to_target": self._cosine(vector, before),
                        "source_to_result": self._cosine(vector, after),
                        "note": "使用同一目标关键点比较试换前后身份表征；仅供辅助观察，不独立证明身份还原、自然度或细节质量。"}
                except Exception as exc:
                    warnings.append("试换已完成，但可选身份复核不可用：" + str(exc))
            # External edits during inference must not publish a mixed snapshot.
            self._verify(private)
            trial_id = uuid.uuid4().hex
            result_name, mask_name = "result-" + trial_id + ".png", "mask-" + trial_id + ".png"
            url = "/data/diagnostics/" + report_id + "/"
            trial = {"id": trial_id, "result_url": url + result_name, "mask_url": url + mask_name,
                     "elapsed_ms": result.elapsed_ms, "device": result.device, "warnings": warnings,
                     "options": asdict(options), "checks": checks, "feedback": None}
            try:
                save_png(directory / result_name, result.image)
                save_png(directory / mask_name, result.mask)
                report["trial"] = trial
                write_json(directory / "report.json", report)
            except BaseException:
                (directory / result_name).unlink(missing_ok=True)
                (directory / mask_name).unlink(missing_ok=True)
                raise
            return trial

    def feedback(self, report_id, payload):
        with self.runtime.lock:
            report = self.get(report_id)
            trial = report.get("trial")
            if not trial or payload.get("trial_id") != trial["id"]:
                raise ValueError("试换结果已变化或尚未生成，请刷新后对当前结果记录反馈")
            feedback = {}
            for key in ("identity", "naturalness", "detail"):
                value = payload.get(key)
                if value is not None and (type(value) is not int or not 1 <= value <= 5):
                    raise ValueError("人工反馈需为 1～5 的整数或留空")
                feedback[key] = value
            notes = payload.get("notes", "")
            if not isinstance(notes, str) or len(notes) > 1000:
                raise ValueError("反馈备注不能超过 1000 字")
            feedback["notes"] = notes.strip()
            trial["feedback"] = feedback
            write_json(self._directory(report_id) / "report.json", report)
            return feedback

    def delete(self, report_id):
        with self.runtime.lock:
            shutil.rmtree(self._directory(report_id))
