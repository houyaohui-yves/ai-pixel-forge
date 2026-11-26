"""Persistent identity reuse, selection bounds and atomic failure behavior."""
import hashlib
import json
import uuid

import numpy as np
import pytest

from facework.identity_profiles import IdentityProfiles
from facework.storage import Store, save_png, write_json


class FakeEngine:
    fingerprint = "test-recognizer-and-preprocessing-v1"

    def __init__(self):
        self.calls = []
        self.result = None

    def embed(self, image, landmarks):
        self.calls.append((image.copy(), landmarks.copy()))
        if self.result is not None:
            return self.result
        value = np.zeros(512, np.float32)
        value[int(image[0, 0, 0])] = 3  # Provider output is normalized by profiles.
        return value


@pytest.fixture
def library(tmp_path):
    store = Store(tmp_path)
    identity_id = store.create_identity("Test person")["id"]
    engine = FakeEngine()
    return store, identity_id, engine, IdentityProfiles(store, engine)


def add_item(store, identity_id, value, *, sharpness=100, yaw=0, brightness=128):
    """Small, explicit Store records isolate profile behavior from detection."""
    item_id = uuid.uuid4().hex
    directory = store.identity_path(identity_id)
    image = np.full((32, 40, 3), value, np.uint8)
    save_png(directory / (item_id + "-source.png"), image)
    points = np.column_stack((np.arange(68) % 8, np.arange(68) // 8)).tolist()
    item = {"id": item_id, "sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            "filename": "test.png", "quality": {"sharpness": sharpness, "yaw": yaw, "brightness": brightness},
            "metadata": {"source_landmarks": points, "source_filename": "/must/not/be/read.png"}}
    write_json(directory / ("item-" + item_id + ".json"), item)
    return item_id


def test_build_persists_mean_without_renormalizing_and_reloads(library):
    store, identity_id, engine, profiles = library
    first = add_item(store, identity_id, 1)
    second = add_item(store, identity_id, 2)
    assert profiles.summary(identity_id)["state"] == "missing"
    public = profiles.build(identity_id, [first, second, first])
    assert public["ready"] and public["count"] == 2
    assert public["item_ids"] == [first, second]
    assert "embedding" not in public
    assert len(engine.calls) == 2
    assert engine.calls[0][0].shape == (32, 40, 3)
    # Source filename metadata is ignored; canonical id-source.png was read.
    restored = IdentityProfiles(Store(store.root), FakeEngine())
    embedding, summary = restored.get(identity_id)
    assert summary == public
    expected = np.zeros(512, np.float32)
    expected[[1, 2]] = 0.5
    np.testing.assert_array_equal(embedding, expected)
    assert np.linalg.norm(embedding) < 1
    assert not restored.engine.calls  # Reuse never recomputes source identity.


def test_default_curation_is_bounded_and_prefers_clear_frontal_images(library):
    store, identity_id, engine, profiles = library
    good = [add_item(store, identity_id, index + 1, sharpness=200 + index) for index in range(8)]
    bad = add_item(store, identity_id, 20, sharpness=1, yaw=0.9, brightness=20)
    result = profiles.build(identity_id)
    assert result["count"] == len(engine.calls) == 8
    assert set(result["item_ids"]) == set(good)
    assert bad not in result["item_ids"]


def test_adding_and_removing_unselected_assets_does_not_invalidate(library):
    store, identity_id, engine, profiles = library
    chosen = add_item(store, identity_id, 1)
    profiles.build(identity_id, [chosen])
    extra = add_item(store, identity_id, 2)
    assert profiles.summary(identity_id)["ready"]
    store.delete_item(identity_id, extra)
    assert profiles.summary(identity_id)["ready"]
    store.delete_item(identity_id, chosen)
    assert profiles.summary(identity_id)["state"] == "stale"
    with pytest.raises(ValueError, match="重新提取"):
        profiles.get(identity_id)


@pytest.mark.parametrize("change", ["landmarks", "sha", "engine", "source", "missing_source"])
def test_selected_content_or_engine_change_invalidates_profile(library, change):
    store, identity_id, engine, profiles = library
    chosen = add_item(store, identity_id, 1)
    profiles.build(identity_id, [chosen])
    directory = store.identity_path(identity_id)
    record = directory / ("item-" + chosen + ".json")
    if change in ("landmarks", "sha"):
        item = json.loads(record.read_text())
        if change == "landmarks":
            item["metadata"]["source_landmarks"][0][0] += 1
        else:
            item["sha256"] = "changed"
        write_json(record, item)
    elif change == "engine":
        engine.fingerprint = "new-preprocessing-version"
    elif change == "source":
        (directory / (chosen + "-source.png")).write_bytes(b"changed source bytes")
    else:
        (directory / (chosen + "-source.png")).unlink()
    assert profiles.summary(identity_id)["state"] == "stale"


@pytest.mark.parametrize("selection", [[], "all", ["../other"], ["a" * 32]])
def test_invalid_selection_is_rejected_before_embedding(library, selection):
    store, identity_id, engine, profiles = library
    add_item(store, identity_id, 1)
    with pytest.raises(ValueError):
        profiles.build(identity_id, selection)
    assert not engine.calls
    assert not (store.identity_path(identity_id) / "profile.json").exists()


def test_too_many_or_empty_library_is_rejected(library):
    store, identity_id, engine, profiles = library
    with pytest.raises(ValueError, match="为空"):
        profiles.build(identity_id)
    ids = [add_item(store, identity_id, i) for i in range(13)]
    with pytest.raises(ValueError, match="1～12"):
        profiles.build(identity_id, ids)
    assert not engine.calls


@pytest.mark.parametrize("bad_vector", [np.zeros(512), np.full(512, np.nan), np.ones(511), np.full(512, np.inf)])
def test_failed_embedding_keeps_previous_complete_profile(library, bad_vector):
    store, identity_id, engine, profiles = library
    chosen = add_item(store, identity_id, 1)
    profiles.build(identity_id, [chosen])
    path = store.identity_path(identity_id) / "profile.json"
    original = path.read_bytes()
    engine.result = bad_vector
    with pytest.raises(ValueError, match="特征无效"):
        profiles.build(identity_id, [chosen])
    assert path.read_bytes() == original
    assert profiles.summary(identity_id)["ready"]


def test_failed_new_source_preserves_old_profile_and_selection(library):
    store, identity_id, engine, profiles = library
    chosen = add_item(store, identity_id, 1)
    profiles.build(identity_id, [chosen])
    directory = store.identity_path(identity_id)
    original = (directory / "profile.json").read_bytes()
    broken = add_item(store, identity_id, 2)
    (directory / (broken + "-source.png")).write_bytes(b"not an image")
    with pytest.raises(ValueError, match="原图无法读取"):
        profiles.build(identity_id, [broken])
    assert (directory / "profile.json").read_bytes() == original
    assert profiles.summary(identity_id)["item_ids"] == [chosen]
    assert profiles.summary(identity_id)["ready"]


def test_corrupt_profile_reports_stale_without_exposing_embedding(library):
    store, identity_id, engine, profiles = library
    path = store.identity_path(identity_id) / "profile.json"
    path.write_text("{partial JSON")
    summary = profiles.summary(identity_id)
    assert summary["state"] == "stale" and "embedding" not in summary
    with pytest.raises(ValueError, match="重新提取"):
        profiles.get(identity_id)


def test_profile_status_uses_metadata_without_decoding_images(library, monkeypatch):
    store, identity_id, engine, profiles = library
    chosen = add_item(store, identity_id, 1)
    profiles.build(identity_id, [chosen])
    monkeypatch.setattr("facework.identity_profiles.cv2.imdecode", lambda *args: pytest.fail("status decoded source"))
    assert profiles.summary(identity_id, store.identity(identity_id))["ready"]
    assert profiles.get(identity_id)[1]["ready"]
