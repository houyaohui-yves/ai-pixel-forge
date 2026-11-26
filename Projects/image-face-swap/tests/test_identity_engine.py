"""Contract tests for identity-conditioned inference, without model downloads."""
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from facework import identity_engine as module
from facework.geometry import LANDMARK_TEMPLATE
from facework.pipeline import BlendOptions


def face():
    points = np.full((68, 2), (150., 175.))
    points[17:49] = LANDMARK_TEMPLATE[:32] * 100 + 100
    points[54] = LANDMARK_TEMPLATE[32] * 100 + 100
    angles = np.linspace(np.pi, 0, 17)
    points[:17] = np.column_stack([150 + 65 * np.cos(angles), 145 + 70 * np.sin(angles)])
    return {"landmarks": points, "box": [85, 100, 215, 215]}


class FakeSession:
    def __init__(self, runtime, kind, providers):
        self.runtime = runtime
        self.kind = kind
        self.providers = [p[0] if isinstance(p, tuple) else p for p in providers]
        if runtime.silent_cpu:
            self.providers = ["CPUExecutionProvider"]

    def get_providers(self):
        return self.providers

    @staticmethod
    def node(name, shape):
        return SimpleNamespace(name=name, shape=shape, type="tensor(float)")

    def get_inputs(self):
        if self.kind == "recognizer":
            return [self.node("input", [1, 3, 112, 112])]
        return [self.node("source", [1, 512]), self.node("target", [1, 3, 256, 256])]

    def get_outputs(self):
        if self.kind == "recognizer":
            return [self.node("output", [1, 512])]
        output = [self.node("output", [1, 3, 256, 256])]
        if not self.runtime.missing_mask:
            output.append(self.node("mask", [1, 1, 256, 256]))
        return output

    def run(self, names, inputs):
        if self.runtime.run_error:
            raise self.runtime.run_error
        self.runtime.calls.append((self.kind, {k: v.copy() for k, v in inputs.items()}))
        if self.kind == "recognizer":
            return [self.runtime.embedding.copy()]
        values = {"output": self.runtime.output, "mask": self.runtime.mask}
        return [values[name].copy() for name in names]


class FakeRuntime:
    available = ["CPUExecutionProvider"]
    fail_acceleration = False
    silent_cpu = False
    missing_mask = False
    run_error = None

    def __init__(self):
        self.calls = []
        self.loads = []
        self.embedding = np.arange(1, 513, dtype=np.float32).reshape(1, 512)
        self.output = np.full((1, 3, 256, 256), -1., np.float32)
        self.output[:, 0] = 1.
        self.mask = np.ones((1, 1, 256, 256), np.float32)

    def get_available_providers(self):
        return self.available

    def SessionOptions(self):
        return SimpleNamespace(add_free_dimension_override_by_name=lambda *args: None)

    def InferenceSession(self, path, *, sess_options, providers):
        self.loads.append(providers)
        if self.fail_acceleration and len(providers) > 1:
            raise RuntimeError("Accelerator cannot compile")
        return FakeSession(self, "recognizer" if "arcface" in path else "swapper", providers)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    hashes = {}
    for name in module.MODEL_HASHES:
        contents = name.encode("ascii")
        (model_dir / name).write_bytes(contents)
        hashes[name] = hashlib.sha256(contents).hexdigest()
    monkeypatch.setattr(module, "MODEL_HASHES", hashes)
    runtime = FakeRuntime()
    monkeypatch.setattr(module, "_load_ort", lambda: runtime)
    engine = module.IdentityEngine(model_dir, tmp_path / "cache", device="cpu")
    return engine, runtime


def test_status_does_not_load_models_or_runtime(prepared, monkeypatch):
    engine, runtime = prepared
    monkeypatch.setattr(module.importlib.util, "find_spec", lambda name: object())
    assert engine.status() == {"ready": True, "issues": [], "provider": "未加载"}
    assert not runtime.loads
    (engine.model_dir / "hyperswap_1a_256.onnx").unlink()
    assert not engine.status()["ready"]
    assert "hyperswap" in engine.status()["issues"][0]


def test_embedding_uses_rgb_normalization_and_returns_unit_vector(prepared):
    engine, runtime = prepared
    image = np.full((300, 300, 3), (255, 0, 0), np.uint8)
    actual = engine.embed(image, face()["landmarks"])
    assert actual.shape == (512,) and actual.dtype == np.float32
    assert float(np.linalg.norm(actual)) == pytest.approx(1)
    tensor = runtime.calls[0][1]["input"]
    assert tensor.flags.c_contiguous
    assert tensor.shape == (1, 3, 112, 112)
    np.testing.assert_array_equal(tensor[0, :, 55, 55], [-1, -1, 1])


def test_same_identity_is_reused_and_only_selected_region_changes(prepared):
    engine, runtime = prepared
    embedding = np.full(512, .5 / np.sqrt(512), np.float32)
    source_copy = embedding.copy()
    targets = [np.full((300, 300, 3), n, np.uint8) for n in (20, 80)]
    for target in targets:
        result = engine.process_frame(target, embedding, face=face(),
                                      options=BlendOptions(feather=0, erode=0, color_match=False))
        assert result.device == "CPU"
        assert result.mask.any() and (result.mask == 0).any()
        np.testing.assert_array_equal(result.image[result.mask == 0], target[result.mask == 0])
        interior = result.mask == 255
        np.testing.assert_array_equal(result.image[interior], np.tile([0, 0, 255], (interior.sum(), 1)))
    first, second = [feed["source"] for kind, feed in runtime.calls if kind == "swapper"]
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[0], source_copy)
    np.testing.assert_array_equal(embedding, source_copy)
    assert len(runtime.loads) == 2, "Both target frames must reuse loaded weights"


@pytest.mark.parametrize("bad", [np.zeros(512), np.ones(512), np.ones(511), np.full(512, np.nan)])
def test_invalid_identity_fails_before_model_loading(prepared, bad):
    engine, runtime = prepared
    with pytest.raises(ValueError, match="身份特征"):
        engine.process_frame(np.zeros((300, 300, 3), np.uint8), bad, face=face())
    assert not runtime.loads


def test_checksum_mismatch_rejects_untrusted_model_before_loading(prepared):
    engine, runtime = prepared
    (engine.model_dir / "hyperswap_1a_256.onnx").write_bytes(b"bad download")
    with pytest.raises(ValueError, match="校验失败"):
        engine.embed(np.zeros((300, 300, 3), np.uint8), face()["landmarks"])
    assert not runtime.loads
    assert not engine.status()["ready"]


def test_changed_file_is_rechecked_after_initial_load(prepared):
    engine, runtime = prepared
    image = np.zeros((300, 300, 3), np.uint8)
    engine.embed(image, face()["landmarks"])
    (engine.model_dir / "hyperswap_1a_256.onnx").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="校验失败"):
        engine.embed(image, face()["landmarks"])
    assert not engine._sessions


@pytest.mark.parametrize("failure", ["bad_hash", "missing_file"])
def test_replacing_failed_download_makes_status_retryable_without_hashing(prepared, monkeypatch, failure):
    engine, runtime = prepared
    monkeypatch.setattr(module.importlib.util, "find_spec", lambda name: object())
    path = engine.model_dir / "hyperswap_1a_256.onnx"
    original = path.read_bytes()
    if failure == "bad_hash":
        path.write_bytes(b"bad download")
    else:
        path.unlink()
    image = np.zeros((300, 300, 3), np.uint8)
    with pytest.raises(ValueError):
        engine.embed(image, face()["landmarks"])
    assert not engine.status()["ready"]
    assert not runtime.loads
    path.write_bytes(original)
    with monkeypatch.context() as context:
        def forbidden_hash(*args, **kwargs):
            raise AssertionError("Refreshing status must not hash or load model files")
        context.setattr(module.hashlib, "file_digest", forbidden_hash)
        assert engine.status() == {"ready": True, "issues": [], "provider": "未加载"}
        assert not runtime.loads
    vector = engine.embed(image, face()["landmarks"])
    assert vector.shape == (512,)
    assert engine.status()["ready"]
    assert len(runtime.loads) == 2


def test_accelerator_failure_falls_back_and_reports_cpu(prepared):
    engine, runtime = prepared
    engine.device = "mps"
    runtime.available = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    runtime.fail_acceleration = True
    engine.embed(np.zeros((300, 300, 3), np.uint8), face()["landmarks"])
    status = engine.status()
    assert status["ready"]
    assert status["provider"] == "CPU"
    assert any("回退 CPU" in issue for issue in status["issues"])


def test_runtime_silent_fallback_is_visible(prepared):
    engine, runtime = prepared
    engine.device = "auto"
    runtime.available = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    runtime.silent_cpu = True
    engine.embed(np.zeros((300, 300, 3), np.uint8), face()["landmarks"])
    assert engine.status()["provider"] == "CPU"
    assert any("实际使用 CPU" in issue for issue in engine.status()["issues"])


def test_explicit_cpu_does_not_initialize_accelerator(prepared):
    engine, runtime = prepared
    runtime.available = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    engine.embed(np.zeros((300, 300, 3), np.uint8), face()["landmarks"])
    assert all(providers == ["CPUExecutionProvider"] for providers in runtime.loads)


def test_cuda_without_gpu_runtime_reports_cpu(prepared):
    engine, runtime = prepared
    engine.device = "cuda"
    engine.embed(np.zeros((300, 300, 3), np.uint8), face()["landmarks"])
    assert engine.status()["provider"] == "CPU"
    assert any("未提供" in issue for issue in engine.status()["issues"])


def test_missing_model_mask_contract_is_rejected(prepared):
    engine, runtime = prepared
    runtime.missing_mask = True
    with pytest.raises(ValueError, match="接口"):
        engine.embed(np.zeros((300, 300, 3), np.uint8), face()["landmarks"])


@pytest.mark.parametrize("field", ["output", "mask"])
def test_nonfinite_model_outputs_are_rejected(prepared, field):
    engine, runtime = prepared
    getattr(runtime, field).flat[0] = np.nan
    with pytest.raises(ValueError, match="无效"):
        engine.process_frame(np.zeros((300, 300, 3), np.uint8),
                             np.full(512, 1 / np.sqrt(512), np.float32), face=face())


def test_zero_identity_output_is_rejected(prepared):
    engine, runtime = prepared
    runtime.embedding[:] = 0
    with pytest.raises(ValueError, match="有效人物身份"):
        engine.embed(np.zeros((300, 300, 3), np.uint8), face()["landmarks"])


def test_inference_failure_has_actionable_error_and_no_fake_result(prepared):
    engine, runtime = prepared
    runtime.run_error = MemoryError("too large")
    with pytest.raises(ValueError, match="推理失败.*MemoryError.*CPU"):
        engine.embed(np.zeros((300, 300, 3), np.uint8), face()["landmarks"])


def test_release_drops_sessions_and_allows_reinitialization(prepared):
    engine, runtime = prepared
    image = np.zeros((300, 300, 3), np.uint8)
    engine.embed(image, face()["landmarks"])
    engine.release()
    assert engine.status()["provider"] == "未加载"
    engine.embed(image, face()["landmarks"])
    assert len(runtime.loads) == 4


@pytest.mark.parametrize('settings',[{},dict(color_strength=.35,mask_top=5,mask_bottom=-3,mask_left=-2,mask_right=4,feather=6,erode=2)])
def test_reference_preview_matches_actual_mask_without_loading_models(prepared,settings):
    engine,runtime=prepared
    image=np.full((300,300,3),(75,110,160),np.uint8)
    options=BlendOptions.from_dict(settings)
    preview=engine.preview_mask(image,face=face(),options=options)
    assert not runtime.loads and not runtime.calls
    result=engine.process_frame(image,np.ones(512,np.float32)/np.sqrt(512),face=face(),options=options)
    np.testing.assert_array_equal(preview,result.mask)
    np.testing.assert_array_equal(result.image[preview==0],image[preview==0])
