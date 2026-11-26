"""Conservative target association and small, resumable temporal state.

Reference vectors describe the original target person B, never the generated
identity A. Similarity thresholds are engineering defaults, not calibrated
identity probabilities. Ambiguous matches are deliberately left unchanged.
"""
from __future__ import annotations

import hashlib
import math

import cv2
import numpy as np

from ..geometry import _image, _landmarks


TRACK_VERSION = 1
SIMILARITY_THRESHOLD = .50
ACQUIRE_THRESHOLD = .55
AMBIGUITY_MARGIN = .08
REASONS = {
    "no_face": "此帧未检测到人脸，保留原画面",
    "invalid_landmarks": "人脸关键点不完整，保留原画面",
    "identity_mismatch": "未能可靠匹配所选目标人物，保留原画面",
    "ambiguous_identity": "多个候选人物相似，保留原画面以避免误换",
    "low_detection_confidence": "目标人脸检测置信度不足，保留原画面",
    "face_too_small": "目标人脸过小，保留原画面",
    "face_at_edge": "目标人脸部分离开画面，保留原画面",
    "extreme_pose": "目标面部偏转过大，保留原画面",
    "geometry_discontinuity": "目标位置变化较大且身份匹配不足，保留原画面",
}


def validate_stability(value):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
            or not 0 <= value <= 1 or not math.isfinite(value)):
        raise ValueError("视频稳定强度需为 0～1 之间的数值")
    return float(value)


def unit_vector(value):
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (512,) or not np.isfinite(vector).all():
        raise ValueError("目标参考身份需为有效的 512 维特征")
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 1e-8:
        raise ValueError("目标参考身份特征为空或无效")
    return (vector / norm).astype(np.float32)


def _box(value):
    box = np.asarray(value, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
        raise ValueError("目标人脸框无效")
    return box


def _geometry_distance(previous, current):
    old_size, new_size = previous[2:] - previous[:2], current[2:] - current[:2]
    shift = np.linalg.norm((current[:2] + current[2:] - previous[:2] - previous[2:]) / 2)
    movement = float(shift / max(float(np.linalg.norm(old_size)), 1.))
    scale = np.maximum(new_size / old_size, old_size / new_size)
    return movement, float(scale.max())


class TargetTracker:
    """Single target tracker with fresh identity confirmation on every frame."""

    def __init__(self, target_embeddings, state=None, stability=.5):
        self.stability = validate_stability(stability)
        vectors = np.asarray(target_embeddings)
        if vectors.shape == (512,):
            vectors = vectors[None]
        if vectors.ndim != 2 or vectors.shape[1] != 512 or not 1 <= len(vectors) <= 12:
            raise ValueError("请提供 1～12 个目标人物参考特征")
        self.references = np.stack([unit_vector(v) for v in vectors])
        self.references.setflags(write=False)
        self.reference_digest = hashlib.sha256(self.references.astype("<f4").tobytes()).hexdigest()
        self.previous_gray = None
        self.previous_shape = None
        self.previous_box = None
        self.previous_points = None
        self.frames_seen = 0
        self.missed = 0
        if state is not None:
            self._restore(state)

    def reset_geometry(self):
        self.previous_box = None
        self.previous_points = None

    def _observe_frame(self, image):
        gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
        cut = False
        if self.previous_gray is not None:
            difference = float(np.abs(gray.astype(np.float32) - self.previous_gray).mean() / 255)
            old_hist = np.histogram(self.previous_gray, bins=16, range=(0, 256))[0].astype(np.float32)
            new_hist = np.histogram(gray, bins=16, range=(0, 256))[0].astype(np.float32)
            histogram_gap = float(cv2.compareHist(old_hist, new_hist, cv2.HISTCMP_BHATTACHARYYA))
            cut = self.previous_shape != image.shape[:2] or difference > .24 or (difference > .10 and histogram_gap > .65)
        self.previous_gray = gray
        self.previous_shape = image.shape[:2]
        self.frames_seen += 1
        if cut:
            self.reset_geometry()
        return bool(cut)

    @staticmethod
    def _candidate(face, index, shape):
        if not isinstance(face, dict):
            raise ValueError("人脸记录无效")
        points = _landmarks(face.get("landmarks"))
        box = _box(face.get("box"))
        eye_left, eye_right = points[36:42].mean(0), points[42:48].mean(0)
        eyes = eye_right - eye_left
        eye_sq = float(eyes @ eyes)
        if eye_sq < 1:
            raise ValueError("目标关键点退化")
        score = float(face.get("score", 1.))
        if not math.isfinite(score):
            raise ValueError("人脸检测分数无效")
        yaw = float(abs(2 * np.dot(points[30] - (eye_left + eye_right) / 2, eyes) / eye_sq))
        size = box[2:] - box[:2]
        height, width = shape
        visible_size = np.maximum(0, np.minimum(box[2:], [width, height]) - np.maximum(box[:2], 0))
        visible_ratio = float(np.prod(visible_size) / np.prod(size))
        issue = None
        if score < .70:
            issue = "low_detection_confidence"
        elif float(size.min()) < 48:
            issue = "face_too_small"
        elif visible_ratio < .85:
            issue = "face_at_edge"
        elif yaw > .80:
            issue = "extreme_pose"
        return {"index": index, "box": box, "points": points, "score": score, "issue": issue}

    def _miss(self, info, reason):
        self.reset_geometry()
        self.missed += 1
        info.update(reason=reason, warnings=[REASONS[reason]])
        return None, info

    def select(self, image_bgr, faces, embed):
        """Return a selected/smoothed face and diagnostics, or None.

        embed always sees the original current frame and raw detector points.
        Inference failures propagate to the job manager instead of becoming
        ordinary no-match frames. Geometry never overrides an ambiguous ID.
        """
        image = _image(image_bgr)
        if not isinstance(faces, (list, tuple)):
            raise ValueError("视频人脸检测结果无效")
        cut = self._observe_frame(image)
        threshold = ACQUIRE_THRESHOLD if self.previous_box is None else SIMILARITY_THRESHOLD
        info = {"swapped": False, "reason": None, "scene_cut": cut, "similarity": None,
                "margin": None, "candidate_count": len(faces), "face_index": None,
                "match_threshold": threshold, "warnings": []}
        if not faces:
            return self._miss(info, "no_face")
        candidates = []
        for index, face in enumerate(faces):
            try:
                candidate = self._candidate(face, index, image.shape[:2])
            except (ValueError, TypeError, KeyError, OverflowError):
                continue
            # Preserve model errors: bad weights, OOM and NaNs are job failures.
            vector = unit_vector(embed(image, candidate["points"].copy()))
            candidate["similarity"] = float(np.clip((self.references @ vector).max(), -1., 1.))
            candidates.append(candidate)
        if not candidates:
            return self._miss(info, "invalid_landmarks")
        candidates.sort(key=lambda candidate: candidate["similarity"], reverse=True)
        best = candidates[0]
        similarity = best["similarity"]
        margin = similarity - candidates[1]["similarity"] if len(candidates) > 1 else None
        info.update(similarity=similarity, margin=margin, face_index=best["index"])
        if similarity < threshold:
            return self._miss(info, "identity_mismatch")
        if margin is not None and margin < AMBIGUITY_MARGIN:
            return self._miss(info, "ambiguous_identity")
        # Check quality after identity ranking; never replace a low-quality B
        # by another person's clearer or larger face.
        if best["issue"]:
            return self._miss(info, best["issue"])
        box, points = best["box"].copy(), best["points"].copy()
        alpha = 1.
        if self.previous_box is not None:
            movement, scale = _geometry_distance(self.previous_box, box)
            if movement > .70 or scale > 1.7:
                self.reset_geometry()
                if similarity < ACQUIRE_THRESHOLD + .05:
                    return self._miss(info, "geometry_discontinuity")
            else:
                landmark_motion = float(np.sqrt(np.mean((points - self.previous_points) ** 2)) /
                                        max(float(np.linalg.norm(box[2:] - box[:2])), 1.))
                # .5 preserves the original .65 + .35 * motion formula exactly.
                # At 0 use current geometry; at 1 damp small jitter more strongly.
                # Real motion still uses current coordinates, never mixed pixels.
                history_weight = .7 * self.stability
                alpha = (1. - history_weight) + history_weight * min(1., max(movement, landmark_motion) / .12)
                box = alpha * box + (1 - alpha) * self.previous_box
                points = alpha * points + (1 - alpha) * self.previous_points
        self.previous_box, self.previous_points = box.copy(), points.copy()
        self.missed = 0
        info.update(reason="matched", smoothing_weight=float(alpha))
        selected = {"box": box.tolist(), "landmarks": points.astype(np.float32), "score": best["score"]}
        return selected, info

    def snapshot(self):
        return {"version": TRACK_VERSION, "reference_digest": self.reference_digest, "stability": self.stability,
                "previous_gray": self.previous_gray.tolist() if self.previous_gray is not None else None,
                "previous_shape": list(self.previous_shape) if self.previous_shape is not None else None,
                "previous_box": self.previous_box.tolist() if self.previous_box is not None else None,
                "previous_points": self.previous_points.tolist() if self.previous_points is not None else None,
                "frames_seen": self.frames_seen, "missed": self.missed}

    def _restore(self, state):
        if not isinstance(state, dict) or state.get("version") != TRACK_VERSION or state.get("reference_digest") != self.reference_digest:
            raise ValueError("视频跟踪存档版本或目标人物不匹配")
        try:
            # Before configurable stability, snapshots always used the .5 formula.
            if validate_stability(state.get("stability", .5)) != self.stability:
                raise ValueError("视频跟踪存档与当前稳定强度不匹配")
            for name in ("frames_seen", "missed"):
                value = state[name]
                if type(value) is not int or value < 0:
                    raise ValueError("无效跟踪计数")
                setattr(self, name, value)
            if self.missed > self.frames_seen:
                raise ValueError("无效跟踪计数")
            gray, shape = state["previous_gray"], state["previous_shape"]
            if (gray is None) != (shape is None) or (self.frames_seen > 0) != (gray is not None):
                raise ValueError("跟踪帧记录不完整")
            if gray is not None:
                array = np.asarray(gray, dtype=np.float64)
                if array.shape != (32, 32) or not np.isfinite(array).all() or np.any(array < 0) or np.any(array > 255) or not np.equal(array, np.rint(array)).all():
                    raise ValueError("无效跟踪缩略图")
                if not isinstance(shape, list) or len(shape) != 2 or any(type(v) is not int or not 1 <= v <= 16384 for v in shape):
                    raise ValueError("无效跟踪画面尺寸")
                self.previous_gray, self.previous_shape = array.astype(np.uint8), tuple(shape)
            box, points = state["previous_box"], state["previous_points"]
            if (box is None) != (points is None) or (box is not None and (gray is None or self.missed)):
                raise ValueError("跟踪几何记录不完整")
            if box is not None:
                self.previous_box, self.previous_points = _box(box).copy(), _landmarks(points).copy()
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise ValueError("视频跟踪存档损坏，不能继续此片段") from exc
