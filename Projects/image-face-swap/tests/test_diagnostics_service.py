"""Local diagnostic provenance and trial contracts using synthetic portraits."""
import base64
from copy import deepcopy
import json
import uuid

import cv2
import numpy as np
import pytest

from facework import server
from facework.geometry import LANDMARK_TEMPLATE
from facework.pipeline import FrameResult
from facework.storage import save_png, write_json


def synthetic_face(offset=0):
    points = np.full((68, 2), (150., 175.), np.float32)
    points[17:49] = LANDMARK_TEMPLATE[:32] * 100 + 100
    points[54] = LANDMARK_TEMPLATE[32] * 100 + 100
    angles = np.linspace(np.pi, 0, 17)
    points[:17] = np.column_stack([150 + 65 * np.cos(angles), 145 + 70 * np.sin(angles)])
    for start, count, horizontal, vertical in ((48, 12, 25, 11), (60, 8, 13, 5)):
        angles = np.linspace(np.pi, 3*np.pi, count, endpoint=False)
        points[start:start+count] = np.column_stack([150+horizontal*np.cos(angles), 180+vertical*np.sin(angles)])
    points[:, 0] += offset
    return {"box": [85+offset, 100, 215+offset, 220], "landmarks": points}


def synthetic_image(seed=1):
    image = np.random.default_rng(seed).integers(45, 210, (300, 520, 3), np.uint8)
    image[0, 0] = seed % 255
    return image


def encode(image):
    return base64.b64encode(cv2.imencode(".png", image)[1]).decode()


class FakeDiagnosticEngine:
    fingerprint = "synthetic-diagnostic-engine-v1"

    def __init__(self, *args, **kwargs):
        self.embed_calls = []
        self.swap_calls = []
        self.embedding_error = None
        self.ready = True

    def status(self):
        return {"ready": self.ready, "issues": [] if self.ready else ["缺少权重"], "provider": "cpu"}

    def release(self):
        pass

    def embed(self, image, landmarks):
        self.embed_calls.append((image.copy(), np.asarray(landmarks).copy()))
        if self.embedding_error:
            raise ValueError(self.embedding_error)
        vector = np.zeros(512, np.float32)
        vector[int(image[0, 0, 0])] = 1
        return vector

    def process_frame(self, image, embedding, *, face, options=None):
        self.swap_calls.append({"embedding": embedding.copy(), "face": deepcopy(face), "options": options})
        output = image.copy()
        output[140:150, 140:150] = (20, 100, 220)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[120:200, 100:200] = 255
        return FrameResult(output, mask, 3, "cpu", [])


@pytest.fixture
def diagnostic_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "IdentityEngine", FakeDiagnosticEngine)
    runtime = server.Runtime(tmp_path, tmp_path / "assets", "cpu", discover_legacy=False)
    monkeypatch.setattr(runtime.pipeline, "detect", lambda image: [synthetic_face(), synthetic_face(220)])
    yield runtime
    runtime.video.active_id = None
    runtime.video.close()
    runtime.training.close()


@pytest.fixture
def diagnosis(diagnostic_runtime):
    from facework.diagnostics import DiagnosisManager
    runtime = diagnostic_runtime
    manager = DiagnosisManager(runtime)
    source = runtime.analyze(encode(synthetic_image(1)))
    target = runtime.analyze(encode(synthetic_image(2)))
    payload = {
        "source": {"kind": "image", "image_id": source["image_id"], "face_index": 0},
        "target": {"kind": "image", "image_id": target["image_id"], "face_index": 1},
        "source_occlusion": "clear", "target_occlusion": "unknown",
    }
    return runtime, manager, payload


def assert_no_vectors(value):
    if isinstance(value, dict):
        assert not set(value).intersection({"embedding", "embeddings", "vector", "source_vector", "target_vector"})
        for child in value.values():
            assert_no_vectors(child)
    elif isinstance(value, list):
        assert not (len(value) == 512 and all(isinstance(x, (int, float)) for x in value))
        for child in value:
            assert_no_vectors(child)


def image_path(runtime, descriptor):
    return runtime.store.root / "images" / (descriptor["image_id"] + ".png")


def build_identity(runtime, count=3):
    identity_id = runtime.store.create_identity("Synthetic A")["id"]
    items = [runtime.store.add_face(identity_id, synthetic_image(10+i), synthetic_face(), f"source-{i}.png")["id"]
             for i in range(count)]
    profile = runtime.profiles.build(identity_id, items)
    runtime.identity_engine.embed_calls.clear()
    return identity_id, items, profile


def test_basic_report_without_identity_weights_persists_and_reloads(diagnosis, monkeypatch):
    runtime, manager, payload = diagnosis
    runtime.identity_engine.ready = False
    runtime.identity_engine.embedding_error = "权重未安装"
    report = manager.create(payload)
    runtime.store.validate_id(report["id"])
    assert_no_vectors(report)
    assert not runtime.identity_engine.embed_calls and not runtime.identity_engine.swap_calls
    directory = runtime.store.root / "diagnostics" / report["id"]
    assert json.loads((directory / "report.json").read_text()) == report
    assert (directory / "private.json").is_file()
    assert_no_vectors(json.loads((directory / "private.json").read_text()))
    assert len(list(directory.glob("*.png"))) >= 4
    from facework.diagnostics import DiagnosisManager
    reloaded = DiagnosisManager(runtime)
    monkeypatch.setattr(runtime.pipeline, "detect", lambda *args: pytest.fail("read/list must not redetect faces"))
    assert reloaded.get(report["id"]) == report
    assert report["id"] in [item["id"] for item in reloaded.list()]
    assert not runtime.identity_engine.embed_calls


@pytest.mark.parametrize("field,bad", [("face_index", -1), ("face_index", 2), ("face_index", True),
                                      ("face_index", "0"), ("image_id", "../images/other"),
                                      ("image_id", "0"*32)])
def test_invalid_image_or_face_selection_is_rejected(diagnosis, field, bad):
    runtime, manager, payload = diagnosis
    payload["source"][field] = bad
    with pytest.raises(ValueError):
        manager.create(payload)
    assert not runtime.identity_engine.embed_calls


def test_multiple_faces_require_explicit_selection_and_ignore_client_landmarks(diagnosis):
    runtime, manager, payload = diagnosis
    unspecified = deepcopy(payload)
    del unspecified["source"]["face_index"]
    with pytest.raises(ValueError):
        manager.create(unspecified)
    payload["source"]["face_index"] = 1
    payload["source"]["landmarks"] = [[-999, -999]] * 68
    report = manager.create(payload)
    manager.trial(report["id"], {})
    np.testing.assert_allclose(runtime.identity_engine.embed_calls[0][1], synthetic_face(220)["landmarks"])
    np.testing.assert_allclose(runtime.identity_engine.swap_calls[-1]["face"]["landmarks"], synthetic_face(220)["landmarks"])


@pytest.mark.parametrize("role", ["source", "target"])
def test_symlinked_image_outside_image_store_is_rejected(diagnosis, role, tmp_path):
    runtime, manager, payload = diagnosis
    path = image_path(runtime, payload[role])
    external = tmp_path / "outside-original.png"
    external.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(external)
    with pytest.raises(ValueError):
        manager.create(payload)


def test_optional_embedding_failure_keeps_base_report(diagnosis):
    runtime, manager, payload = diagnosis
    runtime.identity_engine.embedding_error = "synthetic inference failure"
    report = manager.create({**payload, "include_identity": True})
    assert runtime.identity_engine.embed_calls
    assert report["identity"]["requested"] and not report["identity"]["available"]
    assert report["identity"]["reason"]
    assert report["comparisons"] and report["comparisons"][0]["diagnosis"]["sections"]
    assert manager.get(report["id"])["id"] == report["id"]
    assert_no_vectors(report)
    assert not runtime.identity_engine.swap_calls


@pytest.mark.parametrize("change", ["source", "target", "analysis", "engine"])
def test_changed_input_or_engine_requires_fresh_diagnosis(diagnosis, change):
    runtime, manager, payload = diagnosis
    report = manager.create(payload)
    if change in ("source", "target"):
        save_png(image_path(runtime, payload[change]), synthetic_image(99))
    elif change == "analysis":
        path = image_path(runtime, payload["target"]).with_suffix(".json")
        info = json.loads(path.read_text())
        info["faces"][1]["landmarks"][30][0] += 2
        write_json(path, info)
    else:
        runtime.identity_engine.fingerprint = "changed-engine-v2"
    with pytest.raises(ValueError, match="重新.*诊断|诊断.*变化|变化.*诊断"):
        manager.trial(report["id"], {})
    assert not runtime.identity_engine.swap_calls


def test_trial_persists_output_and_forwards_current_blend_options(diagnosis):
    runtime, manager, payload = diagnosis
    report = manager.create(payload)
    trial = manager.trial(report["id"], {"color_strength": .35, "mask_top": 4, "mask_left": -3})
    options = runtime.identity_engine.swap_calls[-1]["options"]
    assert (options.feather, options.erode, options.color_strength, options.mask_top, options.mask_left) == (8, 2, .35, 4, -3)
    assert manager.get(report["id"])["trial"] == trial
    assert_no_vectors(trial)
    assert trial["result_url"].endswith(".png")
    assert len(list((runtime.store.root / "diagnostics" / report["id"]).glob("*.png"))) >= 5


def test_identity_reference_subset_uses_entire_ready_profile_for_trial(diagnosis):
    runtime, manager, payload = diagnosis
    identity_id, items, _ = build_identity(runtime)
    expected = runtime.profiles.get(identity_id)[0]
    payload["source"] = {"kind": "identity", "identity_id": identity_id, "item_ids": [items[1]]}
    report = manager.create(payload)
    assert not runtime.identity_engine.embed_calls
    runtime.identity_engine.embedding_error = "trial must reuse profile"
    manager.trial(report["id"], {})
    np.testing.assert_array_equal(runtime.identity_engine.swap_calls[-1]["embedding"], expected)
    assert not runtime.identity_engine.embed_calls
    assert_no_vectors(report)


def test_identity_source_requires_ready_profile_and_rejects_foreign_items(diagnosis):
    runtime, manager, payload = diagnosis
    identity_id = runtime.store.create_identity("Unprofiled")["id"]
    payload["source"] = {"kind": "identity", "identity_id": identity_id}
    with pytest.raises(ValueError):
        manager.create(payload)
    first, _, _ = build_identity(runtime)
    _, foreign, _ = build_identity(runtime, 1)
    payload["source"] = {"kind": "identity", "identity_id": first, "item_ids": foreign}
    with pytest.raises(ValueError):
        manager.create(payload)


def test_changed_identity_profile_requires_fresh_diagnosis(diagnosis):
    runtime, manager, payload = diagnosis
    identity_id, items, _ = build_identity(runtime)
    payload["source"] = {"kind": "identity", "identity_id": identity_id}
    report = manager.create(payload)
    runtime.profiles.build(identity_id, [items[-1]])
    runtime.identity_engine.embed_calls.clear()
    with pytest.raises(ValueError, match="重新.*诊断|诊断.*变化|变化.*诊断"):
        manager.trial(report["id"], {})
    assert not runtime.identity_engine.swap_calls


def make_video_reference(runtime):
    job = runtime.video.create({"filename": "synthetic.mp4", "size": 20})
    directory = runtime.video._directory(job["id"])
    reference_id = uuid.uuid4().hex
    face = synthetic_face()
    face["landmarks"] = face["landmarks"].tolist()
    reference = {"id": reference_id, "time": .5, "faces": [face]}
    save_png(directory / "analysis" / (reference_id + ".png"), synthetic_image(4))
    write_json(directory / "analysis" / (reference_id + ".json"), reference)
    runtime.video.jobs[job["id"]].update(state="ready", reference=reference, media={"fps": 30, "duration": 1})
    return {"kind": "video", "job_id": job["id"], "reference_id": reference_id, "face_index": 0}, directory


def test_video_reference_target_and_report_delete_preserve_inputs(diagnosis):
    runtime, manager, payload = diagnosis
    target, directory = make_video_reference(runtime)
    payload["target"] = target
    report = manager.create(payload)
    manager.trial(report["id"], {})
    report_dir = runtime.store.root / "diagnostics" / report["id"]
    manager.delete(report["id"])
    assert not report_dir.exists()
    assert directory.exists()
    assert (directory / "analysis" / (target["reference_id"] + ".png")).is_file()
    assert image_path(runtime, payload["source"]).is_file()
    assert manager.list() == []
    with pytest.raises(ValueError):
        manager.get(report["id"])


def test_video_reference_must_belong_to_selected_job(diagnosis):
    runtime, manager, payload = diagnosis
    first, _ = make_video_reference(runtime)
    second, _ = make_video_reference(runtime)
    payload["target"] = {**first, "reference_id": second["reference_id"]}
    with pytest.raises(ValueError):
        manager.create(payload)


def test_feedback_is_bound_to_trial_and_does_not_train(diagnosis):
    runtime, manager, payload = diagnosis
    report = manager.create(payload)
    trial = manager.trial(report["id"], {})
    feedback = manager.feedback(report["id"], {
        "trial_id": trial["id"], "identity": 4, "naturalness": 3, "detail": None,
        "notes": "Synthetic example: clearer face, visible boundary",
    })
    assert {key: feedback[key] for key in ("identity", "naturalness", "detail")} == {
        "identity": 4, "naturalness": 3, "detail": None,
    }
    assert manager.get(report["id"])["trial"]["feedback"] == feedback
    assert not runtime.training.is_active()
    assert len(runtime.identity_engine.swap_calls) == 1
    replacement = manager.trial(report["id"], {"color_strength": .5})
    assert replacement["id"] != trial["id"]
    with pytest.raises(ValueError):
        manager.feedback(report["id"], {"trial_id": trial["id"], "identity": 5})
    assert not manager.get(report["id"])["trial"]["feedback"]


@pytest.mark.parametrize("values", [{"identity": 0}, {"identity": 6}, {"naturalness": True},
                                    {"detail": 1.5}, {"detail": "4"}, {"notes": "x"*1001}])
def test_feedback_rejects_invalid_scores_and_oversized_notes(diagnosis, values):
    _, manager, payload = diagnosis
    report = manager.create(payload)
    trial = manager.trial(report["id"], {})
    with pytest.raises(ValueError):
        manager.feedback(report["id"], {"trial_id": trial["id"], **values})
    assert not manager.get(report["id"])["trial"]["feedback"]


def test_identity_reference_limit_and_default_selection(diagnosis):
    runtime, manager, payload = diagnosis
    identity_id, items, _ = build_identity(runtime, count=5)
    payload["source"] = {"kind": "identity", "identity_id": identity_id}
    report = manager.create(payload)
    assert len(report["comparisons"]) == 4
    for selected in ([], items, ["../other"], "all"):
        with pytest.raises(ValueError):
            manager.create({**payload, "source": {**payload["source"], "item_ids": selected}})


def test_delete_identity_report_keeps_library_and_profile(diagnosis):
    runtime, manager, payload = diagnosis
    identity_id, items, profile = build_identity(runtime)
    payload["source"] = {"kind": "identity", "identity_id": identity_id}
    report = manager.create(payload)
    manager.delete(report["id"])
    assert runtime.profiles.get(identity_id)[1]["fingerprint"] == profile["fingerprint"]
    directory = runtime.store.identity_path(identity_id)
    assert all((directory / (item + "-source.png")).is_file() for item in items)
    assert image_path(runtime, payload["target"]).is_file()


def test_empty_face_analysis_cannot_produce_report(diagnosis):
    runtime, manager, payload = diagnosis
    path = image_path(runtime, payload["source"]).with_suffix(".json")
    info = json.loads(path.read_text())
    info["faces"] = []
    write_json(path, info)
    with pytest.raises(ValueError):
        manager.create(payload)


@pytest.mark.parametrize("field,value", [("source_occlusion", "automatic"), ("target_occlusion", True),
                                        ("include_identity", 1), ("include_identity", "false")])
def test_diagnostic_flags_are_strictly_validated(diagnosis, field, value):
    _, manager, payload = diagnosis
    with pytest.raises(ValueError):
        manager.create({**payload, field: value})
