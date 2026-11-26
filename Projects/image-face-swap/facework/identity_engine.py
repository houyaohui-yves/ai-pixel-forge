"""Local, reusable identity-conditioned inference; no downloads or UI state.

Tensor and five-point alignment conventions are compatible with the locally
supplied ArcFace W600K R50 and HyperSwap 1a 256 models. The caller selects the
target face and owns any video tracking or temporal smoothing.
"""
from __future__ import annotations

import hashlib
import importlib.util
from dataclasses import asdict
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from .geometry import _image, _landmarks, blend_face, prepare_mask, quality_report, warp_mask
from .pipeline import BlendOptions, FrameResult


MODEL_HASHES = {
    "arcface_w600k_r50.onnx": "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1",
    "hyperswap_1a_256.onnx": "c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add",
}
_TEMPLATES = {
    "recognition": np.array([
        [.34191607, .46157411], [.65653393, .45983393], [.50022500, .64050536],
        [.37097589, .82469196], [.63151696, .82325089],
    ], np.float32),
    "swap": np.array([
        [.36167656, .40387734], [.63696719, .40235469], [.50019687, .56044219],
        [.38710391, .72160547], [.61507734, .72034453],
    ], np.float32),
}


def _align(image, landmarks, kind):
    image = _image(image)
    points = _landmarks(landmarks).astype(np.float32)
    five = np.array([points[36:42].mean(0), points[42:48].mean(0),
                     points[30], points[48], points[54]], np.float32)
    if np.linalg.norm(five[1] - five[0]) < 1 or np.linalg.matrix_rank(five - five.mean(0)) < 2:
        raise ValueError("人脸关键点退化，无法提取可靠身份或对齐目标")
    size = 112 if kind == "recognition" else 256
    affine, _ = cv2.estimateAffinePartial2D(
        five, _TEMPLATES[kind] * size, method=cv2.RANSAC, ransacReprojThreshold=100,
    )
    if affine is None or not np.isfinite(affine).all() or abs(np.linalg.det(affine[:, :2])) < 1e-9:
        raise ValueError("人脸五点对齐失败，请使用面部更完整的照片")
    return cv2.warpAffine(image, affine, (size, size), flags=cv2.INTER_AREA,
                          borderMode=cv2.BORDER_REPLICATE), affine


def _tensor(image):
    return np.ascontiguousarray(
        (image[:, :, ::-1].astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None],
    )


def _basic_mask(landmarks, affine):
    points = cv2.transform(np.asarray(landmarks, np.float32)[None], affine)[0]
    brows = points[17:27].copy()
    brows[:, 1] -= max(4., float(points[8, 1] - points[27, 1]) * .20)
    # Geometry outside the crop can occur with strongly turned faces. Clipping
    # only far outside the image also avoids overflowing OpenCV's integer type.
    vertices = np.clip(np.concatenate([points, brows]), -4096, 4096).round().astype(np.int32)
    mask = np.zeros((256, 256), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(vertices), 255)
    mask[[0, -1], :] = 0
    mask[:, [0, -1]] = 0
    if not mask.any():
        raise ValueError("目标人脸遮罩为空，请重新选择清晰、完整的目标脸")
    return mask.astype(np.float32) / 255


def _target_geometry(image, face):
    """One alignment and base-mask path for previews and generated pixels."""
    if not isinstance(face, dict) or "landmarks" not in face or "box" not in face:
        raise ValueError("请选择带有效关键点的目标人脸")
    points = _landmarks(face["landmarks"])
    aligned, affine = _align(image, points, "swap")
    return points, aligned, affine, _basic_mask(points, affine)


def _embedding(value):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != (512,) or not np.isfinite(value).all():
        raise ValueError("人物身份特征无效，请重新建立身份档案")
    norm = float(np.linalg.norm(value))
    # A profile may average multiple unit vectors without renormalizing.
    if not 1e-6 < norm <= 1.001:
        raise ValueError("人物身份特征范数无效，请重新建立身份档案")
    return np.ascontiguousarray(value)


def _load_ort():
    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        raise ValueError("身份换脸依赖不可用，请在项目虚拟环境中安装 requirements.txt 后重启服务") from exc
    ort.disable_telemetry_events()
    return ort


class IdentityEngine:
    """Shared immutable model weights plus a caller-provided identity vector."""

    fingerprint = "arcface-hyperswap-v1:" + hashlib.sha256(
        "|".join(MODEL_HASHES.values()).encode("ascii")
    ).hexdigest()

    def __init__(self, model_dir, cache_dir, device="auto"):
        if device not in ("auto", "cpu", "mps", "coreml", "cuda"):
            raise ValueError("身份换脸设备需为 auto、cpu、mps、coreml 或 cuda")
        self.model_dir = Path(model_dir).resolve()
        self.cache_dir = Path(cache_dir).resolve()
        self.device = device
        self._sessions = {}
        self._signature = None
        self._warnings = []
        self._error = None
        self._error_signature = None
        self._lock = threading.RLock()

    def status(self):
        """Fast readiness check; model hashes are verified on the first use."""
        with self._lock:
            if self._error and self._file_signature() != self._error_signature:
                # A replacement download must be retryable from the UI. This
                # is only a stat check; _ensure_sessions still verifies hashes.
                self._error = None
                self._error_signature = None
                self._warnings.clear()
            issues = [f"缺少身份换脸权重：{name}，请手动放入 {self.model_dir}"
                      for name in MODEL_HASHES if not (self.model_dir / name).is_file()]
            if importlib.util.find_spec("onnxruntime") is None:
                issues.append("缺少 onnxruntime，请安装项目 requirements.txt 后重启")
            if self._error:
                issues.append(self._error)
            return {"ready": not issues, "issues": issues + list(self._warnings),
                    "provider": self._provider_label()}

    def release(self):
        with self._lock:
            self._sessions.clear()
            self._signature = None
            self._warnings.clear()
            self._error = None
            self._error_signature = None

    def _file_signature(self):
        signature = []
        for name in MODEL_HASHES:
            try:
                stat = (self.model_dir / name).stat()
                signature.append((stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino))
            except OSError:
                signature.append(None)
        return tuple(signature)

    def _provider_label(self):
        if not self._sessions:
            return "未加载"
        providers = {provider for session in self._sessions.values() for provider in session.get_providers()}
        if "CoreMLExecutionProvider" in providers:
            return "CoreML + CPU"
        if "CUDAExecutionProvider" in providers:
            return "CUDA + CPU"
        return "CPU"

    def _providers(self, ort):
        available = ort.get_available_providers()
        if "CPUExecutionProvider" not in available:
            raise ValueError("当前 ONNX Runtime 缺少 CPU 执行支持，请重新安装项目依赖")
        if self.device == "cpu":
            return ["CPUExecutionProvider"]
        if self.device in ("auto", "cuda") and "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if self.device in ("auto", "mps", "coreml") and "CoreMLExecutionProvider" in available:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            return [("CoreMLExecutionProvider", {
                "ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU",
                "RequireStaticInputShapes": "1", "ModelCacheDirectory": str(self.cache_dir),
            }), "CPUExecutionProvider"]
        if self.device in ("mps", "coreml", "cuda"):
            self._warnings.append("ONNX Runtime 未提供所选设备的加速支持，身份换脸使用 CPU")
        return ["CPUExecutionProvider"]

    @staticmethod
    def _check_io(session, kind):
        if kind == "recognizer":
            expected_in = {"input": (1, 3, 112, 112)}
            expected_out = {"output": (1, 512)}
        else:
            expected_in = {"source": (1, 512), "target": (1, 3, 256, 256)}
            expected_out = {"output": (1, 3, 256, 256), "mask": (1, 1, 256, 256)}
        for nodes, expected in ((session.get_inputs(), expected_in), (session.get_outputs(), expected_out)):
            if {node.name for node in nodes} != set(expected):
                raise ValueError("身份换脸模型接口与预期不符，请检查权重版本")
            for node in nodes:
                shape = list(node.shape)
                if kind == "recognizer" and shape and (shape[0] is None or isinstance(shape[0], str)):
                    shape[0] = 1
                if node.type != "tensor(float)" or tuple(shape) != expected[node.name]:
                    raise ValueError("身份换脸模型张量类型或尺寸与预期不符")

    def _create_sessions(self, ort, providers):
        sessions = {}
        for kind, name in zip(("recognizer", "swapper"), MODEL_HASHES, strict=True):
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            if kind == "recognizer":
                options.add_free_dimension_override_by_name("None", 1)
            session = ort.InferenceSession(str(self.model_dir / name), sess_options=options, providers=providers)
            self._check_io(session, kind)
            sessions[kind] = session
        return sessions

    def _ensure_sessions(self):
        signature = self._file_signature()
        if None in signature:
            self._sessions.clear()
            self._error = "身份换脸权重缺失或无法读取，请检查本地模型目录"
            self._error_signature = signature
            raise ValueError(self._error)
        if self._sessions and self._signature == signature:
            return
        self._sessions.clear()
        self._warnings.clear()
        try:
            for name, expected in MODEL_HASHES.items():
                with (self.model_dir / name).open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != expected:
                    raise ValueError(f"权重校验失败：{name}，请重新检查手动下载的文件")
            ort = _load_ort()
            providers = self._providers(ort)
            try:
                sessions = self._create_sessions(ort, providers)
            except Exception as exc:
                if providers == ["CPUExecutionProvider"] or isinstance(exc, ValueError):
                    raise
                self._warnings.append("加速引擎加载失败，已回退 CPU；首次处理可能较慢")
                sessions = self._create_sessions(ort, ["CPUExecutionProvider"])
            requested_acceleration = len(providers) > 1
            actual_acceleration = any(
                p in ("CoreMLExecutionProvider", "CUDAExecutionProvider")
                for session in sessions.values() for p in session.get_providers()
            )
            if requested_acceleration and not actual_acceleration and not self._warnings:
                self._warnings.append("加速引擎未启用，身份换脸实际使用 CPU")
            self._sessions = sessions
            self._signature = signature
            self._error = None
            self._error_signature = None
        except Exception as exc:
            self._error_signature = signature
            self._error = str(exc) if isinstance(exc, ValueError) else (
                f"身份换脸模型加载失败（{type(exc).__name__}），请检查可用内存和模型，或以 --device cpu 重启"
            )
            raise ValueError(self._error) from exc

    def _run(self, kind, inputs, names):
        try:
            return self._sessions[kind].run(names, inputs)
        except Exception as exc:
            raise ValueError(
                f"身份换脸推理失败（{type(exc).__name__}，{self._provider_label()}）；"
                "请检查可用内存，或以 --device cpu 重启后重试"
            ) from exc

    def embed(self, image_bgr, landmarks68):
        aligned, _ = _align(image_bgr, landmarks68, "recognition")
        with self._lock:
            self._ensure_sessions()
            value = np.asarray(self._run("recognizer", {"input": _tensor(aligned)}, ["output"])[0])
            if value.shape != (1, 512) or not np.isfinite(value).all():
                raise ValueError("身份提取产生了无效数据，请检查源照片")
            value = value[0].astype(np.float32)
            norm = float(np.linalg.norm(value))
            if not np.isfinite(norm) or norm <= 1e-6:
                raise ValueError("未能从照片提取有效人物身份，请更换源照片")
            return _embedding(value / norm)

    def preview_mask(self, frame_bgr, *, face, options=None):
        """Return the exact uint8 compositing mask without loading ONNX models."""
        image = _image(frame_bgr)
        options = options or BlendOptions()
        _, _, affine, mask = _target_geometry(image, face)
        prepared = prepare_mask(mask, options.feather, options.erode, mask_top=options.mask_top,
                                mask_bottom=options.mask_bottom, mask_left=options.mask_left,
                                mask_right=options.mask_right)
        full_mask = np.rint(warp_mask(prepared, affine, image.shape) * 255).astype(np.uint8)
        if not full_mask.any():
            raise ValueError("融合区域为空，请减小边缘收缩或更换目标照片")
        return full_mask

    def process_frame(self, frame_bgr, embedding, *, face, options=None):
        start = time.perf_counter()
        image = _image(frame_bgr)
        source = _embedding(embedding)
        points, aligned, affine, mask = _target_geometry(image, face)
        warnings = list(quality_report(image, face["box"], points)["warnings"])
        options = options or BlendOptions()
        with self._lock:
            self._ensure_sessions()
            output, model_mask = self._run("swapper", {
                "source": source.reshape(1, 512), "target": _tensor(aligned),
            }, ["output", "mask"])
            if (output.shape != (1, 3, 256, 256) or not np.isfinite(output).all()
                    or output.min() < -1.05 or output.max() > 1.05):
                raise ValueError("换脸模型输出无效，未保存结果")
            if (model_mask.shape != (1, 1, 256, 256) or not np.isfinite(model_mask).all()
                    or model_mask.min() < -.05 or model_mask.max() > 1.05 or not np.any(model_mask > 0)):
                raise ValueError("换脸模型遮罩无效，未保存结果")
            pixels = np.clip(output[0].transpose(1, 2, 0).astype(np.float32) * .5 + .5, 0, 1)[:, :, ::-1].copy()
            merged, full_mask = blend_face(image, pixels, mask, affine, **asdict(options))
            if not full_mask.any():
                raise ValueError("融合区域为空，请减小边缘收缩或更换目标照片")
            warnings.extend(self._warnings)
            warnings.append("当前使用基础人脸遮罩，眼镜、头发或手部遮挡需人工检查")
            return FrameResult(merged, full_mask, round((time.perf_counter() - start) * 1000),
                               self._provider_label(), warnings)
