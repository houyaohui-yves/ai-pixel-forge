"""Local multi-person trial HTTP contracts with synthetic faces and weights."""
from copy import deepcopy
from http.client import HTTPConnection
import json
import threading
import time

import cv2
import numpy as np
import pytest

from facework import server
from facework.video import media
from test_diagnostics_service import (
    assert_no_vectors, diagnostic_runtime, encode, synthetic_face, synthetic_image,
)


@pytest.fixture
def comparison_http(diagnostic_runtime):
    runtime = diagnostic_runtime
    people = []
    for index in range(2):
        person = runtime.store.create_identity(f"Synthetic candidate {index}")
        item = runtime.store.add_face(person["id"], synthetic_image(10 + index), synthetic_face(), f"person-{index}.png")
        runtime.profiles.build(person["id"], [item["id"]])
        people.append(person["id"])
    runtime.identity_engine.embed_calls.clear()
    targets = [runtime.analyze(encode(synthetic_image(seed))) for seed in (2, 3)]
    payload = {"name": "HTTP synthetic comparison", "identity_ids": people,
               "targets": [{"kind": "image", "image_id": record["image_id"], "face_index": index}
                           for index, record in enumerate(targets)]}
    httpd = server.LocalServer(("127.0.0.1", 0), server.make_handler(runtime))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    def request(method, path, value=None, headers=None):
        connection = HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=3)
        try:
            connection.request(method, path, body=json.dumps(value) if value is not None else None,
                               headers={"Content-Type": "application/json", **(headers or {})})
            response = connection.getresponse()
            body = response.read()
            if response.getheader("Content-Type", "").startswith("application/json"):
                body = json.loads(body)
            return response.status, body
        finally:
            connection.close()

    try:
        yield runtime, request, payload
    finally:
        runtime.comparisons.close()
        httpd.shutdown()
        httpd.server_close()
        thread.join(3)


def wait_job(request, identifier, states=("completed", "completed_with_errors", "failed")):
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        status, body = request("GET", "/api/comparisons/" + identifier)
        assert status == 200, body
        job = body["job"]
        if job["state"] in states and request("GET", "/api/comparisons")[1]["active_id"] != identifier:
            return job
        time.sleep(.015)
    pytest.fail(f"Comparison did not reach {states}: {job}")


def create_job(request, payload):
    status, body = request("POST", "/api/comparisons", payload)
    assert status == 200, body
    return body["job"]


def test_http_all_selected_people_and_frames_produce_images_without_vectors(comparison_http):
    runtime, request, payload = comparison_http
    created = create_job(request, payload)
    job = wait_job(request, created["id"])
    assert job["state"] == "completed", job
    assert job["progress"] == {"done": 4, "total": 4, "failed": 0}
    assert_no_vectors(job)
    assert {person["identity_id"] for person in job["candidates"]} == set(payload["identity_ids"])
    assert len(runtime.identity_engine.swap_calls) == 4
    assert not runtime.identity_engine.embed_calls, "Comparison must reuse complete prepared profiles"
    for candidate in job["candidates"]:
        assert {result["target_index"] for result in candidate["results"]} == {0, 1}
        for result in candidate["results"]:
            assert result["state"] == "completed"
            code, png = request("GET", result["result_url"])
            assert code == 200 and cv2.imdecode(np.frombuffer(png, np.uint8), 1).shape == (300, 520, 3)
            code, crop = request("GET", result["crop_url"])
            assert code == 200 and cv2.imdecode(np.frombuffer(crop, np.uint8), 1).shape == (256, 256, 3)
    collection = request("GET", "/api/comparisons")[1]
    assert collection["active_id"] is None
    assert job["id"] in [entry["id"] for entry in collection["jobs"]]
    assert_no_vectors(collection)
    assert request("GET", f'/data/comparisons/{job["id"]}/private.json')[0] == 400


def test_http_user_favorites_persist_and_delete_preserves_inputs(comparison_http):
    runtime, request, payload = comparison_http
    job = wait_job(request, create_job(request, payload)["id"])
    path = "/api/comparisons/" + job["id"]
    chosen = payload["identity_ids"][1]
    code, body = request("POST", path + "/favorite", {"identity_id": chosen, "selected": True})
    assert code == 200 and body["job"]["favorite_ids"] == [chosen]
    assert request("GET", path)[1]["job"]["favorite_ids"] == [chosen]
    assert request("POST", path + "/favorite", {"identity_id": chosen, "selected": "true"})[0] == 400
    assert request("POST", path + "/favorite", {"identity_id": "f" * 32, "selected": True})[0] == 400
    assert request("POST", path + "/favorite", {"identity_id": chosen, "selected": False})[1]["job"]["favorite_ids"] == []
    assert len(runtime.identity_engine.swap_calls) == 4, "Human favorites must not rerun inference or train"
    assert request("DELETE", path) == (200, {"ok": True})
    assert request("GET", path)[0] == 400
    assert all((runtime.store.root / "images" / (target["image_id"] + ".png")).is_file() for target in payload["targets"])
    assert all(runtime.profiles.get(identity_id)[1]["ready"] for identity_id in payload["identity_ids"])
    assert not (runtime.store.root / "comparisons" / job["id"]).exists()


def test_http_running_work_remains_readable_pauseable_and_excludes_other_compute(comparison_http, monkeypatch):
    runtime, request, payload = comparison_http
    entered, release = threading.Event(), threading.Event()
    original = runtime.identity_engine.process_frame

    def blocked(*args, **kwargs):
        entered.set()
        if not release.wait(8):
            raise RuntimeError("Test inference gate was not released")
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime.identity_engine, "process_frame", blocked)
    payload["identity_ids"] = payload["identity_ids"][:1]
    try:
        job = create_job(request, payload)
        assert entered.wait(2)
        path = "/api/comparisons/" + job["id"]
        assert request("GET", "/api/comparisons")[1]["active_id"] == job["id"]
        assert request("GET", path)[1]["job"]["state"] == "running"
        assert request("GET", "/api/status")[1]["comparison_active"] is True
        assert request("DELETE", path)[0] == 400
        for endpoint in (
            "/api/analyze", "/api/swap", "/api/models", "/api/training", "/api/comparisons",
            f'/api/identities/{payload["identity_ids"][0]}/profile',
            f'/api/video/{"a" * 32}/reference', f'/api/video/{"a" * 32}/comparison-frames',
            f'/api/video/{"a" * 32}/run', "/api/diagnostics",
        ):
            code, error = request("POST", endpoint, payload if endpoint == "/api/comparisons" else {})
            assert code == 400 and "error" in error, (endpoint, error)
            assert "对比" in error["error"] or "试换" in error["error"], (endpoint, error)
        code, body = request("POST", path + "/pause", {})
        assert code == 200 and body["job"]["state"] in ("pausing", "paused")
    finally:
        release.set()
    paused = wait_job(request, job["id"], ("paused",))
    assert paused["progress"]["done"] == 1
    assert request("GET", "/api/status")[1]["comparison_active"] is False
    assert request("POST", path + "/resume", {})[0] == 200
    completed = wait_job(request, job["id"])
    assert completed["progress"] == {"done": 2, "total": 2, "failed": 0}
    assert len(runtime.identity_engine.swap_calls) == 2, "Resume must preserve the already committed result"


@pytest.mark.parametrize("active", ["training", "video"])
def test_http_cannot_start_comparison_while_training_or_video_active(comparison_http, monkeypatch, active):
    runtime, request, payload = comparison_http
    job = wait_job(request, create_job(request, payload)["id"])
    monkeypatch.setattr(getattr(runtime, active), "is_active", lambda: True)
    code, body = request("POST", "/api/comparisons", payload)
    assert code == 400 and ("训练" if active == "training" else "视频") in body["error"]
    assert request("GET", "/api/comparisons")[0] == 200
    assert request("GET", "/api/comparisons/" + job["id"])[0] == 200
    assert len(runtime.identity_engine.swap_calls) == 4


def test_http_invalid_selection_paths_and_foreign_origin_do_not_infer(comparison_http):
    runtime, request, payload = comparison_http
    invalid = [
        {**payload, "identity_ids": []}, {**payload, "identity_ids": ["../outside"]},
        {**payload, "identity_ids": ["a" * 32]}, {**payload, "targets": []},
        {**payload, "targets": payload["targets"] * 3},
    ]
    for key, value in (("image_id", "../outside"), ("face_index", True), ("face_index", -1), ("face_index", 8)):
        changed = deepcopy(payload)
        changed["targets"][0][key] = value
        invalid.append(changed)
    missing = deepcopy(payload)
    del missing["targets"][0]["face_index"]
    invalid.append(missing)
    for value in invalid:
        code, body = request("POST", "/api/comparisons", value)
        assert code == 400 and "error" in body, (value, body)
    for identifier in ("%2E%2E%2Foutside", "a" * 31, "a" * 32):
        assert request("GET", "/api/comparisons/" + identifier)[0] == 400
        assert request("DELETE", "/api/comparisons/" + identifier)[0] == 400
    assert request("POST", "/api/comparisons", payload, {"Origin": "https://example.com"})[0] == 403
    assert not runtime.identity_engine.swap_calls and not runtime.identity_engine.embed_calls


def test_http_comparison_start_is_serialized_with_runtime(comparison_http, monkeypatch):
    runtime, request, payload = comparison_http
    original = runtime.comparisons.create

    def checked(value):
        assert runtime.lock._is_owned(), "Create must reserve the device under Runtime.lock"
        return original(value)

    monkeypatch.setattr(runtime.comparisons, "create", checked)
    assert wait_job(request, create_job(request, payload)["id"])["state"] == "completed"


def test_http_range_frames_preserve_reference_and_feed_explicit_faces_to_comparison(comparison_http, monkeypatch):
    runtime, request, payload = comparison_http
    code, body = request("POST", "/api/video/uploads", {"filename": "synthetic.mp4", "size": 1})
    assert code == 200
    video_id = body["job"]["id"]
    reference = {"id": "d" * 32, "time": .1, "faces": []}
    runtime.video.jobs[video_id].update(state="ready", reference=deepcopy(reference),
        media={"fps": 30., "fps_num": 30, "fps_den": 1, "frame_count": 60, "duration": 2., "width": 520, "height": 300})
    sampled = []

    def frames(path, info, indices):
        sampled.extend(indices)
        for index in indices:
            yield synthetic_image(index + 2)

    monkeypatch.setattr(media, "selected_frames", frames)
    path = f"/api/video/{video_id}/comparison-frames"
    code, body = request("POST", path, {"start": .2, "end": 1.5, "count": 3})
    assert code == 200, body
    references = body["references"]
    assert len(references) == len(sampled) == 3
    assert len({ref["id"] for ref in references}) == 3
    assert all(.2 <= ref["time"] < 1.5 and len(ref["faces"]) == 2 for ref in references)
    assert request("GET", f"/api/video/{video_id}")[1]["job"]["reference"] == reference
    for ref in references:
        code, png = request("GET", ref["url"])
        assert code == 200 and cv2.imdecode(np.frombuffer(png, np.uint8), 1).shape == (300, 520, 3)
    for value in ({"start": 1., "end": .2, "count": 3}, {"start": 0., "end": 3., "count": 3},
                  {"start": 0., "end": 1., "count": True}, {"start": 0., "end": 1., "count": 6}):
        assert request("POST", path, value)[0] == 400
    targets = [{"kind": "video", "job_id": video_id, "reference_id": ref["id"], "face_index": 1}
               for ref in references]
    job = wait_job(request, create_job(request, {**payload, "targets": targets})["id"])
    assert job["state"] == "completed" and job["progress"]["total"] == 6
    assert len(runtime.identity_engine.swap_calls) == 6
    for call in runtime.identity_engine.swap_calls:
        np.testing.assert_allclose(call["face"]["landmarks"], synthetic_face(220)["landmarks"])
