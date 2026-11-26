"""Local, reusable identity vectors built from explicitly selected face assets.

Profiles contain a mean of unit ArcFace vectors, not newly trained model
weights. Source images and face landmarks remain in the existing Store.
The caller serializes mutation and inference with the Runtime lock.
"""
from datetime import datetime, timezone
import hashlib
import json
import math

import cv2
import numpy as np

from .storage import write_json


PROFILE_VERSION = 1
DEFAULT_ITEMS = 8
MAX_ITEMS = 12


class IdentityProfiles:
    def __init__(self, store, engine):
        self.store = store
        self.engine = engine

    @staticmethod
    def _public(profile=None, *, state="missing", message="尚未建立人物身份，请先提取身份特征"):
        profile = profile if isinstance(profile, dict) else {}
        ids = profile.get("item_ids", [])
        ids = ids if isinstance(ids, list) and all(isinstance(value, str) for value in ids) else []
        return {
            "ready": state == "ready", "state": state, "count": len(ids),
            "item_ids": ids, "updated_at": profile.get("updated_at") if isinstance(profile.get("updated_at"), str) else None,
            "fingerprint": profile.get("fingerprint") if isinstance(profile.get("fingerprint"), str) else None,
            "message": message,
        }

    @staticmethod
    def _rank(item):
        """A curation convenience, never an identity or output-quality score."""
        quality = item.get("quality", {})
        if not isinstance(quality, dict):
            return float("-inf")
        try:
            sharpness = float(quality.get("sharpness", 0))
            yaw = float(quality.get("yaw", 1))
            brightness = float(quality.get("brightness", 0))
            if not all(math.isfinite(v) for v in (sharpness, yaw, brightness)):
                return float("-inf")
            return math.log1p(max(sharpness, 0)) - 2 * abs(yaw) - abs(brightness - 128) / 128
        except (TypeError, ValueError):
            return float("-inf")

    def _select(self, info, item_ids):
        items = {item["id"]: item for item in info["items"]}
        if item_ids is None:
            selected = sorted(items.values(), key=lambda item: (-self._rank(item), item["id"]))[:DEFAULT_ITEMS]
        else:
            if not isinstance(item_ids, list):
                raise ValueError("请选择 1～12 张人物素材")
            ids = list(dict.fromkeys(self.store.validate_id(value) for value in item_ids))
            if not 1 <= len(ids) <= MAX_ITEMS:
                raise ValueError("请选择 1～12 张人物素材")
            if any(value not in items for value in ids):
                raise ValueError("选中的人物素材不存在，请刷新素材库")
            selected = [items[value] for value in ids]
        if not selected:
            raise ValueError("人物素材库为空，请先添加至少一张清晰的人脸照片")
        return selected

    def _fingerprint(self, directory, selected):
        records = []
        for item in selected:
            item_id = self.store.validate_id(item["id"])
            source = directory / (item_id + "-source.png")
            # Do not follow a manually introduced symlink outside this identity.
            if not source.resolve().is_relative_to(directory) or not source.is_file():
                raise ValueError("人物素材原图缺失，请重新添加该素材后提取身份")
            metadata = item.get("metadata", {})
            if not isinstance(metadata, dict):
                raise ValueError("人物素材关键点无效，请重新添加该素材")
            points = np.asarray(metadata.get("source_landmarks"), dtype=np.float64)
            if points.shape != (68, 2) or not np.isfinite(points).all():
                raise ValueError("人物素材关键点无效，请重新添加该素材")
            stat = source.stat()
            records.append({"id": item_id, "sha256": item.get("sha256"),
                            "source_landmarks": points.tolist(),
                            "source_size": stat.st_size, "source_mtime_ns": stat.st_mtime_ns})
        payload = {"version": PROFILE_VERSION, "engine": self.engine.fingerprint, "items": records}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode()).hexdigest()

    @staticmethod
    def _validate_mean(value):
        vector = np.asarray(value, dtype=np.float64)
        if vector.shape != (512,) or not np.isfinite(vector).all():
            raise ValueError("人物身份特征无效，请重新提取")
        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or not 1e-8 < norm <= 1.0001:
            raise ValueError("人物身份特征无效，请重新提取")
        return vector.astype(np.float32)

    def _read(self, identity_id, info=None):
        directory = self.store.identity_path(identity_id)
        path = directory / "profile.json"
        if not path.is_file():
            return None, self._public()
        profile = None
        try:
            # A profile holds 512 floats and a short selection, never images.
            if not path.resolve().is_relative_to(directory) or path.stat().st_size > 128 * 1024:
                raise ValueError("人物身份档案损坏，请重新提取")
            profile = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(profile, dict) or profile.get("version") != PROFILE_VERSION:
                raise ValueError("人物身份档案版本已变化，请重新提取")
            self._validate_mean(profile.get("embedding"))
            if info is None or "items" not in info:
                info = self.store.identity(identity_id)
            ids = profile.get("item_ids")
            if not isinstance(ids, list) or len(ids) != len(set(ids)):
                raise ValueError("人物身份档案的素材记录无效，请重新提取")
            selected = self._select(info, ids)
            if profile.get("fingerprint") != self._fingerprint(directory, selected):
                raise ValueError("选中的素材或身份引擎已变化，请重新提取身份")
            return profile, self._public(profile, state="ready", message="身份已就绪，可用于不同目标照片")
        except (ValueError, TypeError, KeyError, OSError, OverflowError):
            return None, self._public(profile, state="stale", message="身份档案已失效或素材发生变化，请重新提取身份")

    def summary(self, identity_id, info=None):
        """Return status only; never expose the stored biometric vector to UI."""
        return self._read(identity_id, info)[1]

    def get(self, identity_id):
        profile, public = self._read(identity_id)
        if profile is None:
            raise ValueError(public["message"])
        return self._validate_mean(profile["embedding"]).copy(), public

    def build(self, identity_id, item_ids=None):
        directory = self.store.identity_path(identity_id)
        info = self.store.identity(identity_id)
        selected = self._select(info, item_ids)
        fingerprint = self._fingerprint(directory, selected)
        embeddings = []
        for item in selected:
            source = directory / (item["id"] + "-source.png")
            try:
                image = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            except (OSError, cv2.error) as exc:
                raise ValueError("人物素材原图无法读取，请重新添加该素材") from exc
            if image is None:
                raise ValueError("人物素材原图无法读取，请重新添加该素材")
            points = np.asarray(item["metadata"]["source_landmarks"], np.float32)
            vector = np.asarray(self.engine.embed(image, points), np.float64)
            if vector.shape != (512,) or not np.isfinite(vector).all():
                raise ValueError("提取的人物身份特征无效，原有身份档案未更新")
            norm = float(np.linalg.norm(vector))
            if not math.isfinite(norm) or norm <= 1e-8:
                raise ValueError("提取的人物身份特征无效，原有身份档案未更新")
            embeddings.append((vector / norm).astype(np.float32))
        # Reference semantics: average normalized embeddings, without normalizing
        # the average again. This retains agreement between selected portraits.
        mean = self._validate_mean(np.mean(embeddings, axis=0))
        # Refuse a partial snapshot if files changed while inference was running.
        refreshed = self._select(self.store.identity(identity_id), [item["id"] for item in selected])
        if self._fingerprint(directory, refreshed) != fingerprint:
            raise ValueError("提取期间素材发生变化，请重新提取，原有身份档案未更新")
        profile = {"version": PROFILE_VERSION, "engine": self.engine.fingerprint,
                   "fingerprint": fingerprint, "item_ids": [item["id"] for item in selected],
                   "updated_at": datetime.now(timezone.utc).isoformat(), "embedding": mean.tolist()}
        write_json(directory / "profile.json", profile)
        return self._public(profile, state="ready", message="身份已就绪，可用于不同目标照片")
