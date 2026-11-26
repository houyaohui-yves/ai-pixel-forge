"""Synthetic diagnostics invariants without weights, identities or private images."""
import copy
import json

import cv2
import numpy as np
import pytest

from facework.compatibility import analyze_pair, inspect_face, render_face
from facework.geometry import LANDMARK_TEMPLATE


def sample():
    rng = np.random.default_rng(18)
    texture = rng.integers(-35, 36, (640, 640, 1), dtype=np.int16)
    image = np.clip(np.array([110, 125, 145], np.int16) + texture, 0, 255).astype(np.uint8)
    points = np.full((68, 2), (50., 75.))
    points[17:49] = LANDMARK_TEMPLATE[:32] * 100
    angles = np.linspace(np.pi, 0, 17)
    points[:17] = np.column_stack([50 + 50 * np.cos(angles), 30 + 70 * np.sin(angles)])
    points[48:60] = [(25,79),(31,73),(41,70),(49,70),(57,70),(67,73),
                     (73,79),(67,83),(57,86),(49,87),(41,86),(31,83)]
    points[60:68] = [(31,79),(40,77),(49,77),(58,77),(67,79),(58,81),(49,81),(40,81)]
    points = points * 2 + (220, 180)
    face = {"box": [212, 172, 428, 388], "landmarks": points}
    return image, face


def section(result, key):
    return next(item for item in result["sections"] if item["key"] == key)


def pair(source=None, target=None, **kwargs):
    if source is None: source = sample()
    if target is None: target = sample()
    return analyze_pair(*source, *target, source_occlusion="clear", target_occlusion="clear", **kwargs)


def test_clear_pair_has_explanations_and_finite_schema_without_score():
    result = pair()
    assert result["overall"]["status"] == "try"
    assert {item["key"] for item in result["sections"]} == {"quality", "pose", "geometry", "color", "occlusion"}
    assert all(item["status"] == "ok" for item in result["sections"])
    assert "256×256" in " ".join(result["limits"])
    for item in result["sections"]:
        assert set(item) == {"key", "title", "status", "summary", "observations", "recommendations"}
        for observation in item["observations"]:
            assert set(observation) == {"label", "source", "target", "unit"}
    serialized = json.dumps(result, allow_nan=False, ensure_ascii=False)
    assert "score" not in serialized and "embedding" not in serialized


@pytest.mark.parametrize("scale,angle,translation", [(1.,0.,(35.,-10.)), (1.3,0.,(0.,0.)), (1.,23.,(0.,0.)), (.8,-19.,(-15.,12.))])
def test_geometry_invariant_under_translation_rotation_and_scale(scale, angle, translation):
    image, face = sample()
    affine = cv2.getRotationMatrix2D((320, 280), angle, scale)
    affine[:, 2] += translation
    transformed = cv2.transform(face["landmarks"][None], affine)[0]
    corners = cv2.transform(np.array([[[212.,172.],[428.,172.],[428.,388.],[212.,388.]]]), affine)[0]
    changed_face = {"landmarks": transformed, "box": np.concatenate([corners.min(0), corners.max(0)])}
    changed_image = cv2.warpAffine(image, affine, (640,640), borderMode=cv2.BORDER_REFLECT)
    result = pair((image,face), (changed_image,changed_face))
    geometry = section(result, "geometry")
    assert geometry["status"] == "ok"
    for item in geometry["observations"]:
        assert item["source"] == pytest.approx(item["target"], abs=1e-4)


def test_brightness_change_does_not_become_shape_difference():
    image, face = sample()
    brighter = np.clip(image.astype(np.int16) + 45, 0, 255).astype(np.uint8)
    result = pair((image,face), (brighter,face))
    assert section(result,"geometry")["status"] == "ok"
    assert all(item["source"] == item["target"] for item in section(result,"geometry")["observations"])
    assert section(result,"color")["status"] == "caution"
    assert result["overall"]["status"] == "try"


def test_large_color_difference_is_an_adjustment_hint_not_rejection():
    image, face = sample()
    colored = image[:, :, ::-1].copy()
    result = pair((image,face), (colored,face))
    assert section(result,"color")["status"] == "caution"
    assert result["overall"]["status"] == "try"
    assert section(result,"color")["recommendations"]


@pytest.mark.parametrize("condition", ["side", "open_mouth", "crop", "small", "invalid_jaw"])
def test_unreliable_conditions_hide_geometric_comparison(condition):
    image, face = sample()
    if condition == "side":
        face["landmarks"][30,0] += 45
    elif condition == "open_mouth":
        face["landmarks"][65:68,1] += 30
    elif condition == "crop":
        face["landmarks"][:,0] -= 245
        face["box"] = [-33,172,183,388]
    elif condition == "small":
        image = cv2.resize(image,(192,192))
        face["landmarks"] *= .3
        face["box"] = (np.array(face["box"]) * .3).tolist()
    else:
        face["landmarks"][:17] = face["landmarks"][30]
    result = pair(target=(image,face))
    geometry = section(result,"geometry")
    assert geometry["status"] == "unknown"
    assert geometry["observations"] == []
    assert geometry["summary"] and geometry["recommendations"]
    json.dumps(result,allow_nan=False)


def test_occlusion_defaults_are_unknown_not_automatic_clear():
    image, face = sample()
    result = analyze_pair(image,face,image,face)
    assert result["overall"]["status"] == "unknown"
    assert section(result,"occlusion")["status"] == "unknown"
    assert section(result,"geometry")["status"] == "unknown"
    assert section(result,"color")["status"] == "unknown"
    item = section(result,"occlusion")["observations"][0]
    assert item["source"] == item["target"] == "尚未人工确认"


@pytest.mark.parametrize("role", ["source", "target"])
def test_confirmed_occlusion_blocks_geometry_and_changes_conclusion(role):
    image, face = sample()
    options = {"source_occlusion":"clear", "target_occlusion":"clear"}
    options[role + "_occlusion"] = "occluded"
    result = analyze_pair(image,face,image,face,**options)
    assert section(result,"occlusion")["status"] == "risk"
    assert section(result,"geometry")["status"] == "unknown"
    assert result["overall"]["status"] == "risk"


def test_blur_and_original_pixel_size_are_independent_checks():
    image, face = sample()
    blur = cv2.GaussianBlur(image,(31,31),8)
    report = inspect_face(blur,face,"clear")
    sharp = inspect_face(image,face,"clear")
    assert report["quality"]["min_side_px"] == sharp["quality"]["min_side_px"]
    assert report["quality"]["sharpness_128"] < sharp["quality"]["sharpness_128"]
    assert pair(target=(blur,face))["overall"]["status"] == "replace"
    small_face = {"landmarks":face["landmarks"]*.2, "box":(np.array(face["box"])*.2).tolist()}
    small_image = cv2.resize(image,(128,128))
    result = pair(source=(small_image,small_face))
    assert result["overall"]["status"] == "replace"
    assert "源 A" in section(result,"quality")["summary"]


@pytest.mark.parametrize("value", [0,255])
def test_extreme_exposure_changes_conclusion(value):
    image, face = sample()
    result = pair(target=(np.full_like(image,value),face))
    assert result["overall"]["status"] == "replace"
    assert "曝光" in section(result,"quality")["summary"]
    assert section(result,"geometry")["status"] == "unknown"


def test_source_target_direction_matters_at_model_resolution_limit():
    image, face = sample()
    large = cv2.resize(image,(1920,1920))
    large_face = {"landmarks":face["landmarks"]*3, "box":(np.array(face["box"])*3).tolist()}
    forward = pair((image,face),(large,large_face))
    reverse = pair((large,large_face),(image,face))
    assert "目标 B" in section(forward,"quality")["summary"]
    assert "256×256" in section(forward,"quality")["summary"]
    assert "256×256" not in section(reverse,"quality")["summary"]
    assert forward["overall"]["status"] == "risk"
    assert reverse["overall"]["status"] == "try"


def test_render_returns_independent_aligned_images_and_does_not_mutate_input():
    image, face = sample()
    original, points = image.copy(), face["landmarks"].copy()
    crop, overlay = render_face(image,face)
    assert crop.shape == overlay.shape == (256,256,3)
    assert crop.dtype == overlay.dtype == np.uint8
    assert np.any(crop != overlay)
    overlay[:] = 0
    assert crop.any()
    np.testing.assert_array_equal(image,original)
    np.testing.assert_array_equal(face["landmarks"],points)


@pytest.mark.parametrize("invalid", ["nan_points", "nan_box", "inf_points", "huge", "missing", "no_choice", "zero_eyes", "out_of_frame"])
def test_invalid_face_inputs_raise_explainable_errors(invalid):
    image, face = sample()
    if invalid == "nan_points":face["landmarks"][30,0] = np.nan
    elif invalid == "nan_box":face["box"][0] = np.nan
    elif invalid == "inf_points":face["landmarks"][8,1] = np.inf
    elif invalid == "huge":face["landmarks"][8,1] = 1e200
    elif invalid == "missing":face.pop("landmarks")
    elif invalid == "no_choice":face = [face,copy.deepcopy(face)]
    elif invalid == "zero_eyes":face["landmarks"][36:48] = (300,250)
    else:face["box"] = [-100,-100,-10,-10]
    with pytest.raises(ValueError,match="人脸|关键点|选择"):
        inspect_face(image,face)
    with pytest.raises(ValueError):render_face(image,face)


@pytest.mark.parametrize("occlusion", [None,False,1,float("nan"),"automatic_clear",{}])
def test_invalid_manual_confirmation_is_rejected(occlusion):
    image, face = sample()
    with pytest.raises(ValueError,match="遮挡"):
        inspect_face(image,face,occlusion)


def test_reports_contain_only_finite_json_and_are_independent():
    image, face = sample()
    report = inspect_face(image,face,"clear")
    json.dumps(report,allow_nan=False)
    first = pair(); first["limits"].clear()
    second = pair()
    assert len(second["limits"]) >= 5
    assert first["sections"] is not second["sections"]
