"""Exercise the public identity/profile/swap contract without external models."""
import base64
from http.client import HTTPConnection
import json
import threading

import cv2
import numpy as np
import pytest

from facework import server
from facework.geometry import LANDMARK_TEMPLATE
from facework.pipeline import FrameResult


class FakeIdentityEngine:
    fingerprint = "test-identity-model-v1"

    def __init__(self, *args, **kwargs):
        self.inputs = []
        self.released = False

    def status(self):
        return {"ready": True, "issues": [], "provider": "cpu"}

    def release(self):
        self.released = True

    def embed(self, image, landmarks):
        return np.ones(512, np.float32) / np.sqrt(512)

    def process_frame(self, image, embedding, *, face, options=None):
        self.inputs.append(embedding.copy())
        return FrameResult(image.copy(), np.full(image.shape[:2], 255, np.uint8), 1, "cpu", [])


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "IdentityEngine", FakeIdentityEngine)
    runtime = server.Runtime(tmp_path, tmp_path / "assets", "cpu", discover_legacy=False)
    landmarks = np.zeros((68, 2), np.float32)
    landmarks[17:49] = LANDMARK_TEMPLATE[:32] * 100 + (100, 100)
    landmarks[54] = LANDMARK_TEMPLATE[32] * 100 + (100, 100)
    face = {"box": [90, 90, 210, 220], "landmarks": landmarks}
    monkeypatch.setattr(runtime.pipeline, "detect", lambda image: [face])
    image = np.random.default_rng(84).integers(0, 256, (300, 300, 3), dtype=np.uint8)
    encoded = base64.b64encode(cv2.imencode(".png", image)[1]).decode()
    httpd = server.LocalServer(("127.0.0.1", 0), server.make_handler(runtime))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    def request(method, path, value=None):
        connection = HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
        try:
            connection.request(method, path, body=json.dumps(value) if value is not None else None,
                               headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            body = response.read()
            if response.getheader("Content-Type", "").startswith("application/json"):
                body = json.loads(body)
            return response.status, body
        finally:
            connection.close()

    yield runtime, request, encoded
    runtime.training.close()
    httpd.shutdown()
    httpd.server_close()
    thread.join(3)


def test_identity_profile_reused_for_two_targets_and_invalidated_on_delete(service):
    runtime, request, encoded = service
    code, identity = request("POST", "/api/identities", {"name": "Source A"})
    assert code == 200
    path = f'/api/identities/{identity["id"]}'
    assert request("POST", path + "/profile", {})[0] == 400
    code, added = request("POST", path + "/items", {"image": encoded})
    assert code == 200
    item_id = added["items"][0]["id"]
    code, built = request("POST", path + "/profile", {"item_ids": [item_id]})
    assert code == 200 and built["profile"]["ready"]
    assert built["identity"]["profile"]["ready"]
    assert "embedding" not in json.dumps(built)
    assert request("GET", "/api/status")[1]["identities"][0]["profile"]["ready"]

    for _ in range(2):
        code, analysis = request("POST", "/api/analyze", {"image": encoded})
        assert code == 200
        payload = {"engine": "identity", "source_identity_id": identity["id"],
                   "image_id": analysis["image_id"], "face_index": 0}
        code, result = request("POST", "/api/swap", payload)
        assert code == 200 and result["engine"] == "identity"
        code, png = request("GET", result["result_url"])
        assert code == 200 and cv2.imdecode(np.frombuffer(png, np.uint8), 1).shape == (300, 300, 3)
        record = json.loads((runtime.store.root / "results" / (result["result_url"].split("/")[-1].replace(".png", ".json"))).read_text())
        assert record["source_item_ids"] == [item_id]
        assert record["profile_fingerprint"] == built["profile"]["fingerprint"]
    np.testing.assert_array_equal(*runtime.identity_engine.inputs)
    assert request("DELETE", path + f"/items/{item_id}")[0] == 200
    assert request("GET", path)[1]["profile"]["state"] == "stale"
    assert request("POST", "/api/swap", payload)[0] == 400


def test_profile_build_blocks_during_training_and_releases_before_training(service, monkeypatch):
    runtime, request, _ = service
    identity = runtime.store.create_identity("A")
    monkeypatch.setattr(runtime.training, "is_active", lambda: True)
    code, error = request("POST", f'/api/identities/{identity["id"]}/profile', {})
    assert code == 400 and "暂停训练" in error["error"]
    runtime.release_inference()
    assert runtime.identity_engine.released


def test_legacy_swap_payload_and_unknown_mode(service, monkeypatch):
    runtime, request, encoded = service
    analysis = request("POST", "/api/analyze", {"image": encoded})[1]
    runtime.models["old"] = {"id": "old", "name": "Existing SAEHD"}
    monkeypatch.setattr(runtime.pipeline, "process_frame", lambda image, model, **kwargs:
                        FrameResult(image, np.ones(image.shape[:2], np.uint8), 2, "cpu", []))
    payload = {"image_id": analysis["image_id"], "model_id": "old"}
    assert request("POST", "/api/swap", payload)[1]["engine"] == "saehd"
    assert request("POST", "/api/swap", {**payload, "engine": "unknown"})[0] == 400
