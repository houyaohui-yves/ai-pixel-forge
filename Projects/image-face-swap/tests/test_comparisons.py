"""Visual audition queue semantics using synthetic pixels and fake inference."""
from copy import deepcopy
import json
import threading

import numpy as np
import pytest

from facework.comparisons import ComparisonManager
from facework.storage import write_json, save_png
from test_diagnostics_service import (
    diagnostic_runtime, build_identity, encode, synthetic_image, assert_no_vectors,
    image_path, make_video_reference,
)


@pytest.fixture
def comparison(diagnostic_runtime):
    runtime = diagnostic_runtime
    manager = runtime.comparisons
    identities = [build_identity(runtime, 2)[0], build_identity(runtime, 1)[0]]
    targets = []
    for seed in (1, 2):
        image = runtime.analyze(encode(synthetic_image(seed)))
        targets.append({"kind": "image", "image_id": image["image_id"], "face_index": seed - 1})
    yield runtime, manager, {"identity_ids": identities, "targets": targets}
    manager.close()


def finished(manager, job):
    manager.worker.join(5)
    assert not manager.worker.is_alive(), "comparison queue did not finish"
    assert not manager.is_active()
    return manager.get(job["id"])


def file_url(runtime, url):
    assert url.startswith("/data/comparisons/")
    return runtime.store.root / url.removeprefix("/data/")


def hold_inference(runtime, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = runtime.identity_engine.process_frame
    def held(*args, **kwargs):
        entered.set()
        assert release.wait(5), "test did not release inference"
        return original(*args, **kwargs)
    monkeypatch.setattr(runtime.identity_engine, "process_frame", held)
    return entered, release


def test_every_person_uses_full_profile_on_each_target_without_identity_scoring(comparison):
    runtime, manager, payload = comparison
    vectors = [runtime.profiles.get(identity)[0] for identity in payload["identity_ids"]]
    job = finished(manager, manager.create(payload))
    assert job["state"] == "completed"
    assert job["progress"] == {"done": 4, "total": 4, "failed": 0}
    assert not runtime.identity_engine.embed_calls
    assert_no_vectors(job)
    assert_no_vectors(manager.status())
    assert len(runtime.identity_engine.swap_calls) == 4
    for candidate_index, candidate in enumerate(job["candidates"]):
        assert file_url(runtime, candidate["source_url"]).is_file()
        assert candidate["identity_id"] == payload["identity_ids"][candidate_index]
        for target_index, result in enumerate(candidate["results"]):
            call = runtime.identity_engine.swap_calls[candidate_index * 2 + target_index]
            np.testing.assert_array_equal(call["embedding"], vectors[candidate_index])
            assert call["options"].feather == 8 and call["options"].erode == 2
            assert result["target_index"] == target_index
            assert file_url(runtime, result["result_url"]).is_file()
            crop = runtime.diagnostics._image(file_url(runtime, result["crop_url"]))
            assert crop.shape == (256, 256, 3)
    stored = json.loads((runtime.store.root / "comparisons" / job["id"] / "job.json").read_text())
    assert stored == job
    assert "embedding" in (runtime.store.root / "comparisons" / job["id"] / "private.json").read_text()


def test_one_failure_does_not_abort_other_people_and_retry_keeps_completed_results(comparison, monkeypatch):
    runtime, manager, payload = comparison
    original = runtime.identity_engine.process_frame
    attempts = []
    def once(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 2:
            raise ValueError("synthetic failure")
        return original(*args, **kwargs)
    monkeypatch.setattr(runtime.identity_engine, "process_frame", once)
    job = finished(manager, manager.create(payload))
    assert job["state"] == "completed_with_errors"
    assert job["progress"] == {"done": 4, "total": 4, "failed": 1}
    assert job["candidates"][0]["results"][1]["error"] == "synthetic failure"
    first_url = job["candidates"][0]["results"][0]["result_url"]
    job = finished(manager, manager.resume(job["id"]))
    assert len(attempts) == 5 and job["state"] == "completed"
    assert job["candidates"][0]["results"][0]["result_url"] == first_url


def test_pause_status_favorites_do_not_wait_on_inference_and_resume_does_not_repeat(comparison, monkeypatch):
    runtime, manager, payload = comparison
    entered, release = hold_inference(runtime, monkeypatch)
    job = manager.create(payload)
    try:
        assert entered.wait(2)
        assert manager.status()["active_id"] == job["id"]
        assert manager.get(job["id"])["state"] == "running"
        favorite = manager.favorite(job["id"], {"identity_id": payload["identity_ids"][0], "selected": True})
        assert len(favorite["favorite_ids"]) == 1
        with pytest.raises(ValueError): manager.create(payload)
        with pytest.raises(ValueError): manager.delete(job["id"])
        assert manager.pause(job["id"])["state"] == "pausing"
        assert manager.is_active()
        # The compute worker must not hold Runtime.lock during inference.
        assert runtime.lock.acquire(blocking=False)
        runtime.lock.release()
    finally:
        release.set()
    job = finished(manager, job)
    assert job["state"] == "paused" and job["progress"]["done"] == 1
    result_url = job["candidates"][0]["results"][0]["result_url"]
    job = finished(manager, manager.resume(job["id"]))
    assert job["state"] == "completed" and len(runtime.identity_engine.swap_calls) == 4
    assert job["candidates"][0]["results"][0]["result_url"] == result_url


def test_resume_uses_immutable_mean_and_target_despite_library_or_upload_change(comparison, monkeypatch):
    runtime, manager, payload = comparison
    vectors = [runtime.profiles.get(identity)[0] for identity in payload["identity_ids"]]
    entered, release = hold_inference(runtime, monkeypatch)
    job = manager.create(payload)
    try:
        assert entered.wait(2)
        manager.pause(job["id"])
    finally:
        release.set()
    job = finished(manager, job)
    # Remove profile files and upstream uploads. Snapshot is the intentional
    # source of truth, so result identities cannot silently switch on resume.
    for identity_id in payload["identity_ids"]:
        (runtime.store.identity_path(identity_id) / "profile.json").unlink()
    for descriptor in payload["targets"]:
        image_path(runtime, descriptor).unlink()
    monkeypatch.setattr(runtime.profiles, "get", lambda *args: pytest.fail("resume must use its saved profile snapshot"))
    job = finished(manager, manager.resume(job["id"]))
    assert job["state"] == "completed"
    for index, call in enumerate(runtime.identity_engine.swap_calls):
        np.testing.assert_array_equal(call["embedding"], vectors[index // 2])


@pytest.mark.parametrize("change", ["engine", "target", "source", "path"])
def test_snapshot_damage_rejects_resume_without_inference(comparison, monkeypatch, change):
    runtime, manager, payload = comparison
    entered, release = hold_inference(runtime, monkeypatch)
    job = manager.create(payload)
    try:
        assert entered.wait(2)
        manager.pause(job["id"])
    finally:
        release.set()
    job = finished(manager, job)
    directory = runtime.store.root / "comparisons" / job["id"]
    if change == "engine":
        runtime.identity_engine.fingerprint = "changed-version"
    elif change == "target":
        save_png(directory / "target-1.png", synthetic_image(99))
    else:
        private = json.loads((directory / "private.json").read_text())
        if change == "source": private["sources"][0]["embedding"] = [0] * 512
        else: private["targets"][0]["file"] = "../outside.png"
        write_json(directory / "private.json", private)
    with pytest.raises(ValueError): manager.resume(job["id"])
    assert not manager.is_active()
    assert len(runtime.identity_engine.swap_calls) == 1


def test_restart_marks_interrupted_and_keeps_committed_results(comparison, monkeypatch):
    runtime, manager, payload = comparison
    entered, release = hold_inference(runtime, monkeypatch)
    job = manager.create(payload)
    try:
        assert entered.wait(2)
        manager.pause(job["id"])
    finally:
        release.set()
    job = finished(manager, job)
    manager.close()
    job["state"] = "running"
    job["candidates"][0]["results"][1]["state"] = "running"
    write_json(runtime.store.root / "comparisons" / job["id"] / "job.json", job)
    replacement = ComparisonManager(runtime)
    runtime.comparisons = replacement
    try:
        current = replacement.get(job["id"])
        assert current["state"] == "interrupted"
        assert current["candidates"][0]["results"][0]["state"] == "completed"
        assert current["candidates"][0]["results"][1]["state"] == "pending"
        current = finished(replacement, replacement.resume(job["id"]))
        assert current["state"] == "completed" and len(runtime.identity_engine.swap_calls) == 4
    finally:
        replacement.close()


def test_start_failure_releases_global_busy_and_keeps_retryable_job(comparison, monkeypatch):
    runtime, manager, payload = comparison
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", lambda self: (_ for _ in ()).throw(RuntimeError("cannot start")))
        with pytest.raises(RuntimeError, match="cannot start"):
            manager.create(payload)
    assert not manager.is_active()
    saved = manager.status()["jobs"][0]
    assert saved["state"] == "failed"
    assert finished(manager, manager.resume(saved["id"]))["state"] == "completed"


def test_video_target_snapshot_and_delete_preserve_other_material(comparison):
    runtime, manager, payload = comparison
    reference, directory = make_video_reference(runtime)
    payload["targets"] = [reference]
    job = finished(manager, manager.create(payload))
    assert job["targets"][0]["time"] == .5
    assert job["progress"]["total"] == 2
    job_id = job["id"]
    manager.delete(job_id)
    assert not (runtime.store.root / "comparisons" / job_id).exists()
    assert directory.exists()
    assert all(runtime.store.identity_path(value).exists() for value in payload["identity_ids"])
    assert not manager.status()["jobs"]
    with pytest.raises(ValueError): manager.get(job_id)


@pytest.mark.parametrize("field,bad", [("targets", []), ("targets", None), ("identity_ids", []),
    ("identity_ids", ["../outside"]), ("name", ""), ("name", "x"*101), ("color_match", 1)])
def test_invalid_input_rejected_without_partial_job(comparison, field, bad):
    runtime, manager, payload = comparison
    with pytest.raises(ValueError): manager.create({**payload, field: bad})
    assert not manager.status()["jobs"]
    assert not list(manager.root.glob(".pending-*"))
    assert not runtime.identity_engine.swap_calls


@pytest.mark.parametrize("bad", [None, -1, 2, True, "0"])
def test_explicit_valid_face_is_required_on_every_target(comparison, bad):
    runtime, manager, payload = comparison
    payload["targets"][1]["face_index"] = bad
    with pytest.raises(ValueError): manager.create(payload)
    assert not list(manager.root.iterdir())


def test_missing_profiles_duplicate_people_and_too_many_targets_are_not_silently_skipped(comparison):
    runtime, manager, payload = comparison
    empty_id = runtime.store.create_identity("not ready")["id"]
    for value in ({**payload, "identity_ids": payload["identity_ids"] + [empty_id]},
                  {**payload, "identity_ids": payload["identity_ids"] * 2},
                  {**payload, "targets": payload["targets"] * 3},
                  {**payload, "targets": [payload["targets"][0]] * 2}):
        with pytest.raises(ValueError): manager.create(value)
    assert not manager.is_active() and not list(manager.root.iterdir())


@pytest.mark.parametrize("active", ["training", "video"])
def test_compute_requires_other_devices_idle(comparison, monkeypatch, active):
    runtime, manager, payload = comparison
    monkeypatch.setattr(getattr(runtime, active), "is_active", lambda: True)
    with pytest.raises(ValueError): manager.create(payload)
    assert not runtime.identity_engine.swap_calls


def test_favorite_validation_persistence_and_removal(comparison):
    runtime, manager, payload = comparison
    job = finished(manager, manager.create(payload))
    identity_id = payload["identity_ids"][1]
    saved = manager.favorite(job["id"], {"identity_id": identity_id, "selected": True})
    assert saved["favorite_ids"] == [identity_id]
    with pytest.raises(ValueError): manager.favorite(job["id"], {"identity_id": identity_id, "selected": 1})
    with pytest.raises(ValueError): manager.favorite(job["id"], {"identity_id": "a"*32, "selected": True})
    reloaded = ComparisonManager(runtime)
    assert reloaded.get(job["id"])["favorite_ids"] == [identity_id]
    assert manager.favorite(job["id"], {"identity_id": identity_id, "selected": False})["favorite_ids"] == []


def test_closed_manager_rejects_new_work(comparison):
    _, manager, payload = comparison
    manager.close()
    with pytest.raises(ValueError, match="退出"):
        manager.create(payload)
