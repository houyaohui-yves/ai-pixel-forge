"""Target identity association, no-match behavior and deterministic resume."""
import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from facework.geometry import LANDMARK_TEMPLATE
from facework.pipeline import BlendOptions
from facework.video.processor import FrameProcessor
from facework.video.tracking import TargetTracker


def vector(axis=0, similarity=None):
    value = np.zeros(512, np.float32)
    if similarity is None:
        value[axis] = 1.
    else:
        value[0], value[axis] = similarity, np.sqrt(1 - similarity ** 2)
    return value


def face(x=20, y=30, identity=None, scale=1., score=.99):
    points = np.full((68, 2), (50., 75.))
    points[17:49] = LANDMARK_TEMPLATE[:32] * 100
    points[54] = LANDMARK_TEMPLATE[32] * 100
    angles = np.linspace(np.pi, 0, 17)
    points[:17] = np.column_stack([50 + 50 * np.cos(angles), 30 + 70 * np.sin(angles)])
    points = points * scale + (x, y)
    return {"landmarks": points, "box": [x, y, x + 100 * scale, y + 110 * scale],
            "score": score, "identity": vector() if identity is None else identity}


def frame(level=64):
    return np.full((240, 360, 3), level, np.uint8)


class Pipeline:
    def __init__(self, schedule, engine):
        self.schedule = iter(schedule)
        self.engine = engine

    def detect(self, current):
        faces = next(self.schedule)
        self.engine.current = current
        self.engine.faces = faces
        return faces


class Engine:
    def __init__(self):
        self.selected = []
        self.sources = []
        self.embedding_frames = []
        self.embedding_error = None
        self.swap_error = None

    def embed(self, image, points):
        assert image is self.current, "Identity must be computed from the original current frame"
        self.embedding_frames.append(image.copy())
        if self.embedding_error:
            raise self.embedding_error
        for candidate in self.faces:
            if np.array_equal(candidate["landmarks"], points):
                return candidate["identity"].copy()
        raise AssertionError("Identity extraction must use raw, unsmoothed detector landmarks")

    def process_frame(self, image, source, *, face, options):
        if self.swap_error:
            raise self.swap_error
        self.selected.append(copy.deepcopy(face))
        self.sources.append(source.copy())
        output = image.copy()
        x, y = np.rint(face["landmarks"][30]).astype(int)
        output[y, x] = [200, 150, 100]
        return SimpleNamespace(image=output, warnings=["基础遮罩"], device="CPU", elapsed_ms=1)


def processor(schedule, *, source=None, targets=None, state=None, options=None, stability=.5):
    engine = Engine()
    pipeline = Pipeline(schedule, engine)
    value = FrameProcessor(pipeline, engine, vector(1) if source is None else source,
                           [vector()] if targets is None else targets, options, state, stability=stability)
    return value, engine


def test_tracks_b_instead_of_source_a_and_ignores_face_order_or_area():
    small_b = face(20, identity=vector())
    large_a = face(140, identity=vector(1), scale=1.4)
    pipeline, engine = processor([[large_a, small_b], [small_b, large_a]])
    for expected in (1, 0):
        original = frame()
        result, info = pipeline.process(original)
        assert info["swapped"] and info["face_index"] == expected
        assert info["similarity"] == pytest.approx(1.)
        assert (result != original).any()
        assert engine.selected[-1]["box"][0] == pytest.approx(20)
    assert len(engine.sources) == 2
    np.testing.assert_array_equal(engine.sources[0], vector(1))
    np.testing.assert_array_equal(engine.sources[0], engine.sources[1])
    assert all(np.array_equal(image, frame()) for image in engine.embedding_frames)


@pytest.mark.parametrize("stability", [0., .5, 1.])
def test_two_similar_people_are_rejected_even_if_previous_location_is_close(stability):
    selected = face(20)
    distractor = face(150, identity=vector(2, similarity=.96))
    value, engine = processor([[selected], [selected, distractor]], stability=stability)
    assert value.process(frame())[1]["swapped"]
    original = frame()
    result, info = value.process(original)
    assert not info["swapped"] and info["reason"] == "ambiguous_identity"
    assert info["margin"] == pytest.approx(.04)
    np.testing.assert_array_equal(result, original)
    assert len(engine.selected) == 1


def test_crossing_people_keep_the_reference_target():
    schedule = []
    for bx, ax in ((20, 190), (80, 130), (140, 70), (200, 10)):
        schedule.append([face(ax, identity=vector(1)), face(bx)])
    value, engine = processor(schedule)
    for _ in schedule:
        _, info = value.process(frame())
        assert info["swapped"] and info["face_index"] == 1
    assert [f["box"][0] for f in engine.selected] == pytest.approx([20, 80, 140, 200])


@pytest.mark.parametrize("stability", [0., .5, 1.])
def test_absence_has_no_largest_face_fallback_and_return_reacquires(stability):
    value, engine = processor([[face(20)], [], [face(150, identity=vector(1))], [face(200)]], stability=stability)
    outcomes = [value.process(frame())[1] for _ in range(4)]
    assert [info["reason"] for info in outcomes] == ["matched", "no_face", "identity_mismatch", "matched"]
    assert len(engine.selected) == 2
    assert engine.selected[-1]["box"][0] == pytest.approx(200)
    assert outcomes[-1]["smoothing_weight"] == 1.


@pytest.mark.parametrize("stability", [0., .5, 1.])
def test_scene_cut_resets_smoothing_and_does_not_authorize_other_person(stability):
    value, engine = processor([[face(20)], [face(25)], [face(190)], [face(195, identity=vector(1))]], stability=stability)
    assert not value.process(frame(0))[1]["scene_cut"]
    value.process(frame(0))
    _, cut = value.process(frame(240))
    assert cut["scene_cut"] and cut["swapped"] and cut["smoothing_weight"] == 1.
    assert engine.selected[-1]["box"][0] == pytest.approx(190)
    unchanged, cut = value.process(frame(0))
    assert cut["scene_cut"] and not cut["swapped"]
    np.testing.assert_array_equal(unchanged, frame(0))


def test_small_jitter_is_smoothed_but_large_motion_has_no_trailing_face():
    value, engine = processor([[face(20)], [face(22)], [face(200)]])
    value.process(frame())
    assert value.process(frame())[1]["smoothing_weight"] < 1.
    assert 20 < engine.selected[-1]["box"][0] < 22
    assert value.process(frame())[1]["smoothing_weight"] == 1.
    assert engine.selected[-1]["box"][0] == pytest.approx(200)


@pytest.mark.parametrize("stability", [0., .5, 1.])
def test_geometric_jump_needs_stronger_identity_confirmation(stability):
    value, engine = processor([[face(20)], [face(200, identity=vector(2, similarity=.57))]], stability=stability)
    value.process(frame())
    output, info = value.process(frame())
    assert not info["swapped"] and info["reason"] == "geometry_discontinuity"
    np.testing.assert_array_equal(output, frame())


@pytest.mark.parametrize("change, reason", [
    ({"score": .60}, "low_detection_confidence"),
    ({"scale": .4}, "face_too_small"),
    ({"x": -45}, "face_at_edge"),
])
def test_low_quality_best_identity_never_falls_back_to_bystander(change, reason):
    candidate = face(**change)
    value, engine = processor([[candidate, face(150, identity=vector(2, similarity=.70))]])
    output, info = value.process(frame())
    assert info["reason"] == reason and not info["swapped"]
    np.testing.assert_array_equal(output, frame())
    assert not engine.selected


def test_extreme_pose_and_invalid_landmarks_are_marked():
    turned = face()
    turned["landmarks"][30, 0] += 90
    invalid = face()
    invalid["landmarks"] = np.full((68, 2), np.nan)
    value, engine = processor([[turned], [invalid]])
    assert value.process(frame())[1]["reason"] == "extreme_pose"
    assert value.process(frame())[1]["reason"] == "invalid_landmarks"
    assert not engine.selected


@pytest.mark.parametrize("kind", ["embedding", "swap"])
def test_model_failure_is_not_silently_written_as_unchanged_video(kind):
    value, engine = processor([[face()]])
    setattr(engine, kind + "_error", ValueError("model failure"))
    with pytest.raises(ValueError, match="model failure"):
        value.process(frame())


@pytest.mark.parametrize("stability", [0., .5, 1.])
def test_resume_matches_continuous_frame_processing_and_snapshot_is_independent(stability):
    schedule = [[face(20)], [face(21)], [face(23)], [], [face(100)], [face(102)]]
    originals = [frame(n) for n in (60, 60, 61, 61, 62, 62)]
    uninterrupted, _ = processor(schedule, stability=stability)
    expected = [uninterrupted.process(image) for image in originals]
    first, _ = processor(schedule[:2], stability=stability)
    actual = [first.process(image) for image in originals[:2]]
    checkpoint = first.snapshot()
    serialized = json.loads(json.dumps(checkpoint, allow_nan=False))
    checkpoint["tracker"]["previous_gray"][0][0] = 255
    assert first.snapshot()["tracker"]["previous_gray"][0][0] == 60
    resumed, _ = processor(schedule[2:], state=serialized, stability=stability)
    actual += [resumed.process(image) for image in originals[2:]]
    for (a, ai), (b, bi) in zip(expected, actual):
        np.testing.assert_array_equal(a, b)
        assert ai == bi
    assert uninterrupted.snapshot() == resumed.snapshot()


def test_target_gallery_accepts_new_angle_without_changing_source():
    source = vector(1)
    value, engine = processor([[face(identity=vector(2))]], source=source, targets=[vector(), vector(2)])
    source[:] = 0
    _, info = value.process(frame())
    assert info["swapped"]
    np.testing.assert_array_equal(engine.sources[0], vector(1))


@pytest.mark.parametrize("kind", ["source", "target", "options", "corrupt"])
def test_checkpoint_rejects_changed_identity_options_and_corruption(kind):
    original, _ = processor([[face()]])
    original.process(frame())
    state = original.snapshot()
    kwargs = {"state": state}
    if kind == "source":
        kwargs["source"] = vector(3)
    elif kind == "target":
        kwargs["targets"] = [vector(3)]
    elif kind == "options":
        kwargs["options"] = BlendOptions(feather=3)
    else:
        state["tracker"]["previous_gray"] = [[float("nan")]]
    with pytest.raises(ValueError, match="存档"):
        processor([], **kwargs)


@pytest.mark.parametrize("targets", [[], np.zeros((1, 512)), np.ones((1, 511)), np.full((1, 512), np.nan), np.ones((13, 512))])
def test_invalid_target_reference_fails_early(targets):
    with pytest.raises(ValueError):
        TargetTracker(targets)


def test_empty_and_invalid_frames_are_not_passed_to_inference():
    value, _ = processor([])
    for bad in (np.empty((0, 0, 3), np.uint8), np.zeros((10, 10), np.uint8), np.zeros((10, 10, 3), np.float32)):
        with pytest.raises(ValueError):
            value.process(bad)


def test_stability_strength_changes_only_small_motion_and_zero_uses_raw_geometry():
    boxes, weights = [], []
    schedule = [[face(20)], [face(22)], [face(80)], [face(230)]]
    for stability in (0., .5, 1.):
        value, engine = processor(schedule, stability=stability)
        info = [value.process(frame())[1] for _ in schedule]
        boxes.append(engine.selected[1]["box"][0])
        weights.append(info[1]["smoothing_weight"])
        assert [item["match_threshold"] for item in info] == [.55, .50, .50, .50]
        # Fast continuous movement and a confirmed geometric jump must not lag.
        assert [item["smoothing_weight"] for item in info[2:]] == [1., 1.]
        assert [item["box"][0] for item in engine.selected[2:]] == [80., 230.]
        if stability == 0:
            for selected, original in zip(engine.selected, schedule):
                np.testing.assert_array_equal(selected["box"], original[0]["box"])
                np.testing.assert_array_equal(selected["landmarks"], original[0]["landmarks"].astype(np.float32))
    assert boxes[0] == 22 and 20 < boxes[2] < boxes[1] < boxes[0]
    assert weights[0] == 1 and weights[2] < weights[1] < weights[0]


def test_default_stability_preserves_previous_formula_exactly():
    schedule = [[face(x)] for x in (20, 22, 21, 25)]
    value, engine = processor(schedule)
    previous_box, previous_points = None, None
    for detection in schedule:
        _, info = value.process(frame())
        box = np.asarray(detection[0]["box"], np.float64)
        points = detection[0]["landmarks"].copy()
        alpha = 1.
        if previous_box is not None:
            movement = float(np.linalg.norm((box[:2] + box[2:] - previous_box[:2] - previous_box[2:]) / 2)
                             / np.linalg.norm(previous_box[2:] - previous_box[:2]))
            landmark_motion = float(np.sqrt(np.mean((points - previous_points)**2)) / np.linalg.norm(box[2:] - box[:2]))
            alpha = .65 + .35 * min(1., max(movement, landmark_motion) / .12)
            box = alpha * box + (1 - alpha) * previous_box
            points = alpha * points + (1 - alpha) * previous_points
        assert info["smoothing_weight"] == alpha
        np.testing.assert_array_equal(engine.selected[-1]["box"], box)
        np.testing.assert_array_equal(engine.selected[-1]["landmarks"], points.astype(np.float32))
        previous_box, previous_points = box, points


@pytest.mark.parametrize("stability", [False, True, -.1, 1.01, float("nan"), float("inf"), "0.5", None, 10**400])
def test_invalid_stability_rejected(stability):
    with pytest.raises(ValueError, match="稳定强度"):
        TargetTracker([vector()], stability=stability)
    with pytest.raises(ValueError, match="稳定强度"):
        processor([], stability=stability)


@pytest.mark.parametrize("stability", [0., .5, 1.])
def test_checkpoint_binds_stability_for_tracker_and_processor(stability):
    value, _ = processor([[face()]], stability=stability)
    value.process(frame())
    state = value.snapshot()
    assert state["stability"] == state["tracker"]["stability"] == stability
    other = 1. if stability != 1. else 0.
    with pytest.raises(ValueError, match="存档"):
        processor([], state=state, stability=other)
    with pytest.raises(ValueError, match="存档"):
        TargetTracker([vector()], state=state["tracker"], stability=other)
    for level in (state, state["tracker"]):
        altered = copy.deepcopy(state)
        container = altered if level is state else altered["tracker"]
        container["stability"] = False
        with pytest.raises(ValueError, match="存档"):
            processor([], state=altered, stability=stability)


def legacy_checkpoint():
    value, _ = processor([[face()], [face(22)]])
    value.process(frame()); value.process(frame())
    state = value.snapshot()
    state.pop("stability")
    state["tracker"].pop("stability")
    original_options = {"feather": 8, "erode": 4, "color_match": True}
    state["signature"] = hashlib.sha256(vector(1).astype("<f4").tobytes() + json.dumps(
        original_options, sort_keys=True, allow_nan=False,
    ).encode()).hexdigest()
    return value, state


def test_legacy_checkpoint_defaults_resume_without_changing_output():
    original, state = legacy_checkpoint()
    # A compatible options object also exercises compatibility before the shared
    # BlendOptions additions land, independently of dataclass field ordering.
    options = SimpleNamespace(**{**BlendOptions().__dict__, "color_strength": 1.0,
                                 "mask_top": 0, "mask_bottom": 0, "mask_left": 0, "mask_right": 0})
    resumed, _ = processor([[face(24)]], state=state, options=options)
    original.pipeline.schedule = iter([[face(24)]])
    expected, expected_info = original.process(frame())
    actual, actual_info = resumed.process(frame())
    np.testing.assert_array_equal(actual, expected)
    assert actual_info == expected_info
    assert resumed.snapshot() == original.snapshot()
    for stability in (0., 1.):
        with pytest.raises(ValueError, match="存档"):
            processor([], state=state, stability=stability)
        with pytest.raises(ValueError, match="存档"):
            TargetTracker([vector()], state=state["tracker"], stability=stability)


@pytest.mark.parametrize("option", ["color_strength", "mask_top", "mask_bottom", "mask_left", "mask_right"])
def test_legacy_checkpoint_rejects_new_nondefault_blend_option(option):
    _, state = legacy_checkpoint()
    values = {**BlendOptions().__dict__, "color_strength": 1.0, "mask_top": 0,
              "mask_bottom": 0, "mask_left": 0, "mask_right": 0}
    values[option] = .5 if option == "color_strength" else 2
    with pytest.raises(ValueError, match="存档"):
        processor([], state=state, options=SimpleNamespace(**values))
