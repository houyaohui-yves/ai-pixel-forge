"""Public diagnostic routes, local artifacts and serialized compute admission."""
from copy import deepcopy
from http.client import HTTPConnection
import json
import threading

import cv2
import numpy as np
import pytest

from facework import server
from test_diagnostics_service import (
    assert_no_vectors, diagnostic_runtime, encode, image_path, synthetic_image,
)


@pytest.fixture
def diagnostic_http(diagnostic_runtime):
    runtime = diagnostic_runtime
    httpd = server.LocalServer(("127.0.0.1", 0), server.make_handler(runtime))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    def request(method, path, value=None, headers=None):
        connection = HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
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
        source_code, source = request("POST", "/api/analyze", {"image": encode(synthetic_image(1))})
        target_code, target = request("POST", "/api/analyze", {"image": encode(synthetic_image(2))})
        assert source_code == target_code == 200
        payload = {
            "source": {"kind": "image", "image_id": source["image_id"], "face_index": 0},
            "target": {"kind": "image", "image_id": target["image_id"], "face_index": 1},
        }
        yield runtime, request, payload
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(3)


def test_http_create_list_get_trial_and_delete_preserve_originals(diagnostic_http):
    runtime, request, payload = diagnostic_http
    code, body = request("POST", "/api/diagnostics", payload)
    assert code == 200, body
    report = body["report"]
    assert_no_vectors(report)
    assert not runtime.identity_engine.embed_calls
    path = "/api/diagnostics/" + report["id"]
    assert request("GET", path) == (200, {"report": report})
    code, collection = request("GET", "/api/diagnostics")
    assert code == 200 and report["id"] in [item["id"] for item in collection["reports"]]
    code, body = request("POST", path + "/trial", {"color_strength": .45, "mask_bottom": -2})
    assert code == 200, body
    trial = body["trial"]
    assert_no_vectors(trial)
    code, png = request("GET", trial["result_url"])
    assert code == 200 and cv2.imdecode(np.frombuffer(png, np.uint8), 1).shape == (300, 520, 3)
    assert request("GET", path)[1]["report"]["trial"] == trial
    assert request("GET", f'/data/diagnostics/{report["id"]}/private.json')[0] == 400
    assert request("DELETE", path) == (200, {"ok": True})
    assert request("GET", path)[0] == 400
    assert request("GET", "/api/diagnostics") == (200, {"reports": []})
    assert all(image_path(runtime, payload[role]).is_file() for role in ("source", "target"))


@pytest.mark.parametrize("active", ["training", "video"])
def test_http_compute_is_blocked_while_status_and_reports_remain_readable(diagnostic_http, monkeypatch, active):
    runtime, request, payload = diagnostic_http
    report = request("POST", "/api/diagnostics", payload)[1]["report"]
    monkeypatch.setattr(getattr(runtime, active), "is_active", lambda: True)
    for path, body in (("/api/diagnostics", payload), (f'/api/diagnostics/{report["id"]}/trial', {})):
        code, result = request("POST", path, body)
        assert code == 400 and ("训练" if active == "training" else "视频任务") in result["error"]
    assert request("GET", "/api/diagnostics")[0] == 200
    assert request("GET", f'/api/diagnostics/{report["id"]}')[0] == 200
    assert not runtime.identity_engine.embed_calls and not runtime.identity_engine.swap_calls


def test_http_create_and_trial_hold_runtime_lock(diagnostic_http, monkeypatch):
    runtime, request, payload = diagnostic_http
    called = []
    for method in ("create", "trial"):
        original = getattr(runtime.diagnostics, method)
        def checked(*args, method=method, original=original, **kwargs):
            assert runtime.lock._is_owned(), f"{method} bypassed runtime serialization"
            called.append(method)
            return original(*args, **kwargs)
        monkeypatch.setattr(runtime.diagnostics, method, checked)
    code, body = request("POST", "/api/diagnostics", payload)
    assert code == 200, body
    assert request("POST", f'/api/diagnostics/{body["report"]["id"]}/trial', {})[0] == 200
    assert called == ["create", "trial"]


def test_http_invalid_inputs_fail_without_inference(diagnostic_http):
    runtime, request, payload = diagnostic_http
    invalid = []
    for key, value in (("image_id", "../../outside"), ("face_index", -1), ("face_index", True)):
        changed = deepcopy(payload)
        changed["target"][key] = value
        invalid.append(changed)
    missing = deepcopy(payload)
    del missing["source"]["face_index"]
    invalid.extend([missing, {**payload, "include_identity": "false"},
                    {**payload, "source_occlusion": "automatically_clear"}])
    for body in invalid:
        code, result = request("POST", "/api/diagnostics", body)
        assert code == 400 and "error" in result
    for identifier in ("%2E%2E%2Foutside", "a"*31, "a"*32):
        assert request("GET", "/api/diagnostics/" + identifier)[0] == 400
        assert request("DELETE", "/api/diagnostics/" + identifier)[0] == 400
    assert not runtime.identity_engine.embed_calls and not runtime.identity_engine.swap_calls


def test_http_origin_guard_applies_to_diagnostics(diagnostic_http):
    _, request, payload = diagnostic_http
    assert request("POST", "/api/diagnostics", payload, {"Origin": "https://example.com"})[0] == 403


def test_http_feedback_is_saved_against_generated_trial(diagnostic_http):
    _, request, payload = diagnostic_http
    report = request("POST", "/api/diagnostics", payload)[1]["report"]
    path = "/api/diagnostics/" + report["id"]
    trial = request("POST", path + "/trial", {})[1]["trial"]
    code, body = request("POST", path + "/feedback", {
        "trial_id": trial["id"], "identity": 5, "naturalness": 4, "detail": None, "notes": "local feedback",
    })
    assert code == 200, body
    feedback = body["feedback"]
    assert feedback["identity"] == 5 and feedback["detail"] is None
    assert request("GET", path)[1]["report"]["trial"]["feedback"] == feedback
    assert request("POST", path + "/feedback", {"trial_id": trial["id"], "identity": True})[0] == 400
