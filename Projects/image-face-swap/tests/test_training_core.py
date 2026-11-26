"""Real optimizer, checkpoint continuation and inference compatibility checks."""
import json

import cv2
import numpy as np
import pytest
import torch

from facework.model import SAEHDPredictor, describe_model
from facework.training_core import FaceDataset, TrainingEngine, normalized_config


@pytest.fixture(autouse=True)
def limited_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def make_faceset(directory, color=0, count=2):
    directory.mkdir(parents=True)
    angles = np.linspace(0, 2 * np.pi, 68, endpoint=False)
    landmarks = np.stack((128 + 70 * np.cos(angles), 130 + 90 * np.sin(angles)), axis=1)
    y, x = np.mgrid[:256, :256]
    for index in range(count):
        image = np.stack(((x + color + index * 11) % 256, (y + index * 7) % 256,
                          ((x + y) // 2 + color) % 256), axis=2).astype(np.uint8)
        item_id = f"{index + 1:032x}"
        ok, encoded = cv2.imencode(".jpg", image)
        assert ok
        (directory / f"{item_id}.jpg").write_bytes(encoded.tobytes())
        (directory / f"item-{item_id}.json").write_text(json.dumps({"id": item_id,
            "metadata": {"face_type": "full_face", "landmarks": landmarks.tolist()}}))
    return directory


@pytest.fixture
def datasets(tmp_path):
    return make_faceset(tmp_path / "source"), make_faceset(tmp_path / "target", color=73)


def test_both_decoders_and_shared_encoder_learn_and_export_matches_inference(tmp_path, datasets):
    engine = TrainingEngine(*datasets, {"resolution": 64, "batch_size": 1}, "cpu")
    tracked = {name: next(part.parameters()).detach().clone() for name, part in engine.model.parts.items()}
    losses = engine.step()
    assert engine.iteration == 1
    assert set(losses) == {"source_loss", "target_loss", "mask_loss", "total_loss"}
    assert all(np.isfinite(value) and value > 0 for value in losses.values())
    for name, part in engine.model.parts.items():
        assert not torch.equal(tracked[name], next(part.parameters()))

    checkpoint = tmp_path / "checkpoint"
    engine.save(checkpoint)
    descriptor = describe_model(checkpoint)
    assert (descriptor["archi"], descriptor["face_type"], descriptor["iteration"]) == ("df", "f", 1)
    predictor = SAEHDPredictor(descriptor)
    target, _ = engine.target.sample(0)
    with torch.inference_mode():
        tensor = torch.from_numpy(target.transpose(2, 0, 1).copy()).float().unsqueeze(0) / 255
        code = engine.model.encode(tensor)
        expected_face, source_mask = engine.model.decode(engine.model.parts["decoder_src"], code)
        target_mask = engine.model.decode(engine.model.parts["decoder_dst"], code, mask_only=True)
        expected_face = expected_face[0].permute(1, 2, 0).numpy()
        expected_mask = (source_mask * target_mask)[0, 0].numpy()
    actual_face, actual_mask = predictor.predict(target)
    np.testing.assert_allclose(actual_face, expected_face, atol=2e-6, rtol=1e-5)
    np.testing.assert_allclose(actual_mask, expected_mask, atol=2e-6, rtol=1e-5)
    assert np.isfinite(actual_mask).all() and actual_mask.max() > 0
    preview = engine.preview()
    assert preview.shape == (128, 192, 3) and preview.dtype == np.uint8
    assert np.unique(preview).size > 32


def test_resume_matches_uninterrupted_optimizer_and_random_sampling(tmp_path, datasets):
    config = {"resolution": 64, "batch_size": 1, "seed": 19}
    engine = TrainingEngine(*datasets, config, "cpu")
    engine.step()
    checkpoint = tmp_path / "checkpoint"
    engine.save(checkpoint)
    uninterrupted_loss = engine.step()

    resumed = TrainingEngine(*datasets, config, "cpu", resume_path=checkpoint)
    assert resumed.iteration == 1
    continued_loss = resumed.step()
    assert resumed.iteration == 2
    assert continued_loss == pytest.approx(uninterrupted_loss, abs=1e-6)
    for expected, actual in zip(engine.model.parameters(), resumed.model.parameters(), strict=True):
        torch.testing.assert_close(expected, actual, atol=1e-7, rtol=1e-6)
    np.testing.assert_array_equal(engine.preview(), resumed.preview())


def test_resume_refuses_different_training_config(tmp_path, datasets):
    engine = TrainingEngine(*datasets, {"resolution": 64, "batch_size": 1}, "cpu")
    engine.save(tmp_path / "checkpoint")
    with pytest.raises(ValueError, match="配置"):
        TrainingEngine(*datasets, {"resolution": 64, "batch_size": 2}, "cpu", tmp_path / "checkpoint")


def test_missing_image_or_bad_landmarks_cannot_be_trained(tmp_path):
    directory = make_faceset(tmp_path / "source", count=1)
    record = next(directory.glob("item-*.json"))
    item = json.loads(record.read_text())
    item["metadata"]["landmarks"] = [[float("nan"), 128]] * 68
    record.write_text(json.dumps(item))
    with pytest.raises(ValueError, match="关键点"):
        FaceDataset(directory, 64)
    item["metadata"]["landmarks"] = [[128, 128]] * 68
    record.write_text(json.dumps(item))
    with pytest.raises(ValueError, match="遮罩"):
        FaceDataset(directory, 64)
    next(directory.glob("*.jpg")).unlink()
    with pytest.raises(ValueError, match="图片不存在"):
        FaceDataset(directory, 64)


@pytest.mark.parametrize("config", [{"resolution": True}, {"resolution": 224}, {"batch_size": 0},
                                    {"seed": -1}, {"learning_rate": float("nan")}, {"learning_rate": True}])
def test_invalid_training_settings_rejected(config):
    with pytest.raises(ValueError):
        normalized_config(config)
