"""Reusable frame processor with frozen source identity and target tracking."""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from ..geometry import _image
from ..pipeline import BlendOptions
from .tracking import TargetTracker, validate_stability


# Default-valued additions preserve signatures from the original three options.
# Nondefaults remain signed and cannot reuse those earlier checkpoints.
_NEW_BLEND_DEFAULTS = {"color_strength": 1.0, "mask_top": 0, "mask_bottom": 0,
                       "mask_left": 0, "mask_right": 0}


class FrameProcessor:
    def __init__(self, pipeline, identity_engine, source_embedding, target_embeddings,
                 options: BlendOptions | None = None, state=None, stability=.5):
        self.pipeline, self.identity_engine = pipeline, identity_engine
        self.options = options or BlendOptions()
        self.stability = validate_stability(stability)
        vector = np.array(source_embedding, dtype=np.float32, copy=True)
        norm = float(np.linalg.norm(vector))
        if vector.shape != (512,) or not np.isfinite(vector).all() or not math.isfinite(norm) or not 1e-6 < norm <= 1.001:
            raise ValueError("视频任务的源人物身份特征无效")
        vector.setflags(write=False)
        self.source_embedding = vector
        signature_options = {key: value for key, value in self.options.__dict__.items()
                             if key not in _NEW_BLEND_DEFAULTS or value != _NEW_BLEND_DEFAULTS[key]}
        if self.stability != .5:
            signature_options["stability"] = self.stability
        self.signature = hashlib.sha256(vector.astype("<f4").tobytes() + json.dumps(
            signature_options, sort_keys=True, allow_nan=False,
        ).encode()).hexdigest()
        self.swapped_frames = 0
        tracker_state = None
        if state is not None:
            if not isinstance(state, dict) or state.get("version") != 1 or state.get("signature") != self.signature:
                raise ValueError("视频处理存档与当前源人物或融合配置不匹配")
            try:
                checkpoint_stability = validate_stability(state.get("stability", .5))
            except ValueError as exc:
                raise ValueError("视频处理存档的稳定强度无效") from exc
            if checkpoint_stability != self.stability:
                raise ValueError("视频处理存档与当前稳定强度不匹配")
            count = state.get("swapped_frames")
            if type(count) is not int or count < 0:
                raise ValueError("视频处理存档计数无效")
            self.swapped_frames = count
            tracker_state = state.get("tracker")
            if not isinstance(tracker_state, dict):
                raise ValueError("视频处理存档缺少跟踪状态")
        self.tracker = TargetTracker(target_embeddings, tracker_state, stability=self.stability)
        if self.swapped_frames > self.tracker.frames_seen:
            raise ValueError("视频处理存档计数不一致")

    def process(self, frame_bgr):
        frame = _image(frame_bgr)
        faces = self.pipeline.detect(frame)
        selected, info = self.tracker.select(frame, faces, self.identity_engine.embed)
        if selected is None:
            return frame.copy(), info
        result = self.identity_engine.process_frame(frame, self.source_embedding,
                                                    face=selected, options=self.options)
        output = _image(result.image)
        if output.shape != frame.shape:
            raise ValueError("视频换脸输出尺寸与当前帧不一致")
        self.swapped_frames += 1
        info.update(swapped=True, device=result.device, elapsed_ms=result.elapsed_ms,
                    warnings=list(result.warnings))
        return output, info

    def snapshot(self):
        """Independent JSON value; checkpoints never contain full image frames."""
        return {"version": 1, "signature": self.signature, "stability": self.stability,
                "swapped_frames": self.swapped_frames, "tracker": self.tracker.snapshot()}
