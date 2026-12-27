"""Sensor-only VFM tests. All images, features and model outputs are NumPy data."""

from contextlib import nullcontext
from dataclasses import replace
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from rua.hal.contract import CameraFrame
from rua.perception import OpenVocabGrounder
from rua.types import PerceivedObject, SceneSnapshot, Transform


def _object(index, y, *, x=0.0, height=0.01):
    center = np.array([x, y, 1.0])
    offsets = np.array([[a, b, c] for a in (-0.02, 0.02)
                        for b in (-0.05, 0.05) for c in (-height / 2, height / 2)])
    points = offsets + center
    return PerceivedObject(
        object_id=f"obj_{index}", points=points, normals=np.zeros_like(points),
        centroid=center, bbox_min=points.min(axis=0), bbox_max=points.max(axis=0),
        obb_center=center, obb_axes=np.eye(3), obb_extents=np.ptp(points, axis=0),
        mean_rgb=np.array([130, 130, 130]), color_name="gray",
    )


def _scene(*objects):
    return SceneSnapshot(
        timestamp_ns=0, table_z_m=0.99, table_normal=np.array([0, 0, 1]),
        objects=objects, obstacle_points=np.empty((0, 3)), all_scene_points=np.empty((0, 3)),
    )


def _frame(focal=100, *, value=42, depth=None):
    return CameraFrame(
        name="camera", rgb=np.full((101, 101, 3), value, np.uint8),
        depth_m=None if depth is None else np.full((101, 101), depth, np.float32),
        intrinsics=np.array([[focal, 0, 50], [0, focal, 50], [0, 0, 1]]),
        extrinsics=np.eye(4),
    )


class _Processor:
    def __init__(self):
        self.calls = []

    def __call__(self, *, text, images, **kwargs):
        self.calls.append((text, images, kwargs))
        return dict(pixel_values=images, input_ids=np.arange(len(text))[:, None],
                    attention_mask=np.ones((len(text), 1)), pixel_attention_mask=np.ones(len(images)),
                    spatial_shapes=np.ones((len(images), 2)))


def _grounder(model):
    grounder = OpenVocabGrounder(enable_vfm=True)
    grounder._vfm_ready = True
    grounder._processor = _Processor()
    grounder._model = model
    return grounder


def _single_view_model(logits):
    """Give each scale and each prompt the same object × noun scores."""
    def forward(**inputs):
        values = np.repeat(np.repeat(logits, 2, axis=0), 3, axis=1)
        return {"logits_per_image": values}

    return forward


def test_lazy_load_pools_prompts_and_scales_before_object_softmax(monkeypatch):
    class Model:
        config = SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=64))

        def to(self, device):
            assert device == "cuda"
            return self

        def train(self, training):
            assert not training

        def __call__(self, **inputs):
            # The first crop and first template both favour the wrong object.
            logits = np.array([[6., 2., -5.], [-4., -1., 2.], [0., 0., 0.], [0., 0., 0.]])
            logits[2:] += np.log(3)
            return SimpleNamespace(
                logits_per_image=10000. + logits,
                image_embeds=np.eye(2), text_embeds=np.array([[1., 0.]]),
            )

    processor = _Processor()
    model = Model()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **kw: processor),
        AutoModel=SimpleNamespace(from_pretrained=lambda *a, **kw: model),
    ))
    objects = (_object(0, -0.2), _object(1, 0.2))
    grounder = OpenVocabGrounder(enable_vfm=True, device="cuda")
    assert grounder._ensure_vfm() and not grounder.vfm_active
    scores = grounder._vfm_scores(objects, "power drill", [_frame()])
    np.testing.assert_allclose(scores, [0.25, 0.75])
    assert grounder.vfm_active
    text, crops, options = processor.calls[0]
    assert text == ["a photo of a power drill", "a tabletop power drill", "power drill on a table"]
    assert [c.shape for c in crops] == [(27, 27, 3), (59, 59, 3)] * 2
    assert options["padding"] == "max_length" and options["max_length"] == 64
    assert options["truncation"]
    assert grounder.ground(_scene(*objects), "power drill", rgb_frames=[_frame()]) is objects[1]


@pytest.mark.parametrize("api", ["embeds", "tensor", "pooled"])
def test_cosine_feature_apis_and_missing_crop(api):
    images = np.array([[-2., 0.], [-5., 0.], [-30., 40.], [-6., -8.]])
    texts = np.array([[10., 0.], [2., 0.], [1., 0.]])

    def features(x):
        return SimpleNamespace(pooler_output=x) if api == "pooled" else x

    class Features:
        def get_image_features(self, pixel_values, pixel_attention_mask, spatial_shapes):
            assert len(pixel_values) == len(pixel_attention_mask) == len(spatial_shapes) == 4
            return features(images)

        def get_text_features(self, input_ids, attention_mask):
            assert len(input_ids) == len(attention_mask) == 3
            return features(texts)

    def forward(**inputs):
        return SimpleNamespace(image_embeds=images, text_embeds=texts)

    grounder = _grounder(forward if api == "embeds" else Features())
    objects = (_object(0, -0.2), _object(1, 2.0), _object(2, 0.2))
    scores = grounder._vfm_scores(objects, "tuna fish can", [_frame()])
    assert grounder.vfm_active
    np.testing.assert_allclose(scores[[0, 2]], [-1., -0.6])
    assert np.isneginf(scores[1])
    assert np.argmax(scores) == 2


def test_top_two_complete_views_adaptive_padding_and_unequal_camera_counts():
    objects = (_object(0, 0), _object(1, 2), _object(2, 0.65))
    frames = [
        _frame(60, value=11), _frame(100, value=22), _frame(800, value=33),
        _frame(900, value=44, depth=0.5),  # occluded
        _frame(1010, value=55),  # partially out of frame despite the large projected area
    ]
    # Object 0 has two good views, object 1 none, object 2 only the widest camera.
    def forward(**inputs):
        logits = np.array([[4., 0.], [0., 0.], [-6., 0.], [2., 0.], [0., 0.], [0., 0.]])
        logits[-2:, 1] = np.log(3)
        return {"logits_per_image": np.repeat(logits, 3, axis=1)}

    grounder = _grounder(forward)
    scores = grounder._vfm_scores(objects, ["tuna fish can", "tomato soup can"], frames)
    assert grounder.vfm_active and len(grounder._processor.calls) == 1
    prompts, crops, _ = grounder._processor.calls[0]
    assert prompts[::3] == ["a photo of a tuna fish can", "a photo of a tomato soup can"]
    assert [c[len(c) // 2, len(c) // 2, 0] for c in crops] == [33, 33, 22, 22, 11, 11]
    # Projected long edge of 81 px: ceil(15%) = 13, ceil(35%) = 29.
    assert [len(c) for c in crops] == [107, 139, 27, 59, 23, 55]
    np.testing.assert_allclose(scores[[0, 2]], [[0.5, 0.25], [0.5, 0.75]])
    assert np.isneginf(scores[1]).all()


def test_sole_visible_candidate_beats_missing_view_even_if_listed_last():
    scene = _scene(_object(0, 2.0), _object(1, 0.1))
    grounder = _grounder(_single_view_model([[-10.]]))
    ranked = grounder.score_objects(scene, "banana", rgb_frames=[_frame()])
    assert ranked[0][0] is scene.objects[1] and grounder.vfm_active
    assert all(np.isfinite(score) for _, score in ranked)


def test_subject_and_anchor_share_one_pass_then_resolve_in_3d():
    # The strongest banana is on the wrong side. A distractor is closer to the mug.
    right, left, mug, other, far = (_object(i, y) for i, y in enumerate((-0.2, 0.25, 0, 0.1, -0.4)))
    scene = _scene(right, left, mug, other, far)
    logits = np.array([[9, 0], [8.9, 0], [0, 10], [0, 0], [0, 0]])
    grounder = _grounder(_single_view_model(logits))
    frames = [_frame()]
    query = "the banana to the left of the mug"
    assert grounder.ground(scene, query, rgb_frames=frames) is left
    assert grounder.vfm_active
    assert [call[0] for call in grounder._processor.calls] == [[
        "a photo of a banana", "a tabletop banana", "banana on a table",
        "a photo of a mug", "a tabletop mug", "mug on a table",
    ]]
    assert grounder.ground(scene, query.replace("left", "right"), rgb_frames=frames) is right
    # Move only the model's mug response. Both bananas are now to its left.
    logits[:, 1] = [0, 0, 0, 0, 10]
    assert grounder.ground(scene, query, rgb_frames=frames) is right


def test_attributes_disambiguate_both_phrases_within_semantic_classes():
    def colored(i, y, name, rgb):
        return replace(_object(i, y), color_name=name, mean_rgb=np.array(rgb))

    front = colored(0, -0.1, "red", [210, 45, 45])
    left = colored(1, 0.3, "red", [210, 45, 45])
    decoy = colored(2, 0.15, "blue", [45, 95, 215])
    brown = colored(3, -0.3, "brown", [135, 82, 48])
    green = colored(4, 0.0, "green", [50, 175, 65])
    scene = _scene(front, left, decoy, brown, green)
    logits = np.array([[5, 0], [5, 0], [5, 0], [0, 5], [0, 5]])
    grounder = _grounder(_single_view_model(logits))
    query = "the red mug to the left of the green bottle"
    assert grounder.ground(scene, query, rgb_frames=[_frame()]) is left
    assert grounder.ground(scene, query.replace("green", "brown"), rgb_frames=[_frame()]) is front
    assert grounder.ground(scene, query.replace("red", "blue"), rgb_frames=[_frame()]) is decoy


@pytest.mark.parametrize("query, noun, winner", [
    ("the short block nearest the front", "block", 1),
    ("the block closest to the front", "block", 1),
    ("the leftmost block", "block", 1),
    ("the rightmost block", "block", 0),
    ("the back block", "block", 0),
    ("the block nearest the back", "block", 0),
    ("the tallest bottle", "bottle", 0),
    ("the shortest bottle", "bottle", 1),
])
def test_spatial_size_constraints_survive_opposing_visual_logits(query, noun, winner):
    scene = _scene(_object(0, -0.2, x=0.25, height=0.14), _object(1, 0.1, x=0.05))
    logits = np.zeros((2, 1))
    logits[1 - winner] = 100
    grounder = _grounder(_single_view_model(logits))
    ranked = grounder.score_objects(scene, query, rgb_frames=[_frame()])
    assert ranked[0][0] is scene.objects[winner] and grounder.vfm_active
    assert grounder._processor.calls[0][0] == [
        f"a photo of a {noun}", f"a tabletop {noun}", f"{noun} on a table",
    ]


@pytest.mark.parametrize("query, noun", [
    ("mustard bottle", "mustard bottle"),
    ("the red bottle", "bottle"),  # Neither grey candidate matches the colour.
])
def test_visual_match_overrides_misleading_shape_when_measurements_tie(query, noun):
    tall, short = _object(0, 0, height=0.16), _object(1, 0.2)
    scene = _scene(tall, short)
    grounder = _grounder(_single_view_model([[0.], [10.]]))
    assert grounder.ground(scene, query) is tall
    assert grounder.ground(scene, query, rgb_frames=[_frame()]) is short
    assert grounder.vfm_active
    assert grounder._processor.calls[0][0][0] == f"a photo of a {noun}"


def test_open_noun_and_color_anchor_use_independent_weights_in_one_batch():
    tall = _object(0, 0.2, height=0.16)
    short = _object(1, 0.1)
    red = replace(_object(2, -0.1), color_name="red", mean_rgb=np.array([210, 45, 45]))
    # The short object has the best visual match for both nouns. The anchor's
    # measured colour should resolve only the box, leaving vision to pick the bottle.
    grounder = _grounder(_single_view_model([[0, 0], [10, 10], [0, 0]]))
    query = "the mustard bottle to the left of the red box"
    assert grounder.ground(_scene(tall, short, red), query, rgb_frames=[_frame()]) is short
    assert grounder.vfm_active and len(grounder._processor.calls) == 1


def test_color_constraint_and_same_color_semantic_tie_break():
    wood = replace(_object(0, -0.1), color_name="brown", mean_rgb=np.array([135, 82, 48]))
    cup = replace(_object(1, 0.1), color_name="brown", mean_rgb=np.array([132, 80, 47]))
    bottle = replace(_object(2, 0, x=0.25), color_name="blue", mean_rgb=np.array([45, 95, 215]))
    scene = _scene(wood, cup, bottle)
    # Vision prefers the cup for both nouns. Choosing it as anchor would exclude it.
    grounder = _grounder(_single_view_model([[0, 0], [10, 10], [0, 0]]))
    query = "the brown cup in front of the blue bottle"
    assert grounder.ground(scene, query) is wood
    assert grounder.ground(scene, query, rgb_frames=[_frame()]) is cup
    assert grounder.vfm_active
    assert grounder._processor.calls[0][0][::3] == ["a photo of a cup", "a photo of a bottle"]

    grounder = _grounder(_single_view_model([[0], [10]]))
    ranked = grounder.score_objects(
        _scene(wood, bottle), "the wooden container", rgb_frames=[_frame()]
    )
    assert ranked[0][0] is wood and grounder.vfm_active
    assert ranked[0][1] == pytest.approx(0.70)
    assert grounder._processor.calls[0][0][0] == "a photo of a container"


def test_bare_spatial_query_and_omitted_subject_do_not_generate_crop_prompts():
    scene = _scene(_object(0, -0.2), _object(1, 0.2))
    grounder = _grounder(_single_view_model([[10], [0]]))
    assert grounder.ground(scene, "leftmost", rgb_frames=[_frame()]) is scene.objects[1]
    assert not grounder.vfm_active and not grounder._processor.calls
    assert grounder.ground(scene, "left of the mug", rgb_frames=[_frame()]) is scene.objects[1]
    assert grounder.vfm_active
    assert grounder._processor.calls[0][0] == [
        "a photo of a mug", "a tabletop mug", "mug on a table",
    ]


def test_square_context_crop_keeps_pixels_and_selects_visible_wrist_view():
    obj = _object(0, 0.0, x=0.4)
    image = np.zeros((101, 101, 3), dtype=np.uint8)
    image[45:56, 48:53, 0] = 255
    pose = Transform(np.array([0.3, 0., 0.]), np.eye(3))
    mount = Transform(np.array([0.1, 0., 0.]), np.eye(3))
    wrist = replace(_frame(depth=1.0), frame="wrist", rgb=image, extrinsics=mount.as_matrix())
    occluded = replace(_frame(200, value=89, depth=0.5), extrinsics=(pose @ mount).as_matrix())
    grounder = OpenVocabGrounder(pad_px=2)
    assert grounder._crop_object_rgb(obj, [wrist, occluded]) is None
    crop = grounder._crop_object_rgb(obj, [_frame(60), wrist, occluded], wrist_pose=pose)
    assert crop.shape == (15, 15, 3) and crop.dtype == np.uint8
    np.testing.assert_array_equal(crop[:, 3:12], image[43:58, 46:55])
    assert np.all(crop[:, :3] == 127)
    assert np.count_nonzero(crop[..., 0] == 255) == 11 * 5
    assert grounder._crop_object_rgb(obj, [wrist], pose, pad_px=0).shape == (11, 11, 3)


def test_cropped_frame_edge_is_padded_without_wrapping():
    crop = OpenVocabGrounder(pad_px=3)._crop_object_rgb(_object(0, 0, x=0.48), [_frame()])
    assert crop.shape == (17, 17, 3)
    assert np.all(crop[:, 3:11] == 42)
    assert np.all(crop[:, 11:] == 127)


def test_active_is_per_query_including_empty_scene_and_scoring_failure():
    scene = _scene(_object(0, -0.2), _object(1, 0.2))
    grounder = _grounder(_single_view_model([[2], [0]]))
    query = "leftmost object"
    for failure in ("empty", "no_frames", "no_crops", "bad_scores"):
        grounder.score_objects(scene, query, rgb_frames=[_frame()])
        assert grounder.vfm_active
        if failure == "empty":
            assert grounder.score_objects(_scene(), query, rgb_frames=[_frame()]) == []
        else:
            frames = [] if failure == "no_frames" else [_frame(depth=0.2)]
            if failure == "bad_scores":
                grounder._model = _single_view_model([[np.nan], [1]])
                frames = [_frame()]
            assert grounder.ground(scene, query, rgb_frames=frames) is scene.objects[1]
        assert not grounder.vfm_active
    assert "invalid" in grounder.vfm_error


def test_geometry_default_and_missing_dependencies(monkeypatch):
    scene = _scene(_object(0, 0, x=0.25), _object(1, 0, x=0.05))
    query = "the short block nearest the front"
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    default = OpenVocabGrounder()
    assert default.ground(scene, query, rgb_frames=[_frame()]) is scene.objects[1]
    assert default._vfm_ready is None and not default.vfm_active
    missing = OpenVocabGrounder(enable_vfm=True)
    assert missing.ground(scene, query, rgb_frames=[_frame()]) is scene.objects[1]
    assert not missing.vfm_active and missing.vfm_error


def test_g11_shared_inputs_external_3d_audit_and_fallback():
    from benchmarks.gauntlet11_vfm_grounding import _audit, _ground

    scene = _scene(_object(0, -0.2), _object(1, 0.0))
    frames = (_frame(depth=1.0),)
    model = _grounder(_single_view_model([[0.], [3.]]))
    geometry = _ground(OpenVocabGrounder(), scene, frames, "power drill")
    visual = _ground(model, scene, frames, "power drill")
    assert not geometry["vfm_active"] and visual["vfm_active"]
    assert visual["grounding_ms"] >= 0 and "target_centroid_m" not in visual
    for row in (geometry, visual):
        _audit(row, np.array([0., 0., 1.05]))
    assert not geometry["top1_correct"] and visual["top1_correct"]
    assert visual["centroid_err_mm"] == pytest.approx(50.)
    _audit(visual, np.array([0., 0., 1.05001]))
    assert not visual["top1_correct"]

    model._vfm_ready = False
    failed = _ground(model, scene, frames, "power drill")
    assert not failed["vfm_active"] and failed["audit_status"] == "unavailable"
    assert failed["error"] and "perceived_id" not in failed
