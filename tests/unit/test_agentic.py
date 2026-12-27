"""Pure NumPy snapshots, prewritten observations and the actual SDK compiler."""

import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.gauntlet10_agentic import (
    BLOCKED, RELOCATE, ZONES, WorkshopMockProvider, _score, reference_program,
)
from rua import agentic
from rua.agentic import AgenticSession, format_turn_prompt, summarize_scene
from rua.hal import RobotCapabilities, RobotObservation
from rua.primitives import ControlOutput, PrimitiveSpec, default_registry
from rua.program import prompt, repair_prompt
from rua.providers import MockProvider
from rua.sdk import Session
from rua.types import PerceivedObject, SceneSnapshot


def _box(color, xy, size=(0.05, 0.05, 0.05)):
    size = np.asarray(size)
    center = np.r_[xy, size[2] / 2]
    lo, hi = center - size / 2, center + size / 2
    return PerceivedObject(
        object_id=color, color_name=color, points=np.stack((lo, hi)), normals=np.zeros((2, 3)),
        centroid=center, bbox_min=lo, bbox_max=hi, obb_center=center,
        obb_axes=np.eye(3), obb_extents=size, mean_rgb=np.zeros(3),
    )


def _scene(*objects):
    return SceneSnapshot(
        timestamp_ns=0, table_z_m=np.float32(0), table_normal=np.array([0., 0., 1.]),
        objects=objects, obstacle_points=np.empty((0, 3)), all_scene_points=np.empty((0, 3)),
        metadata={"private": "audit-only"},
    )


TARGET = ZONES[BLOCKED]["target"]
RED = _box("red", (0.52035, -0.13975))
SLAB = (0.15, 0.08, 0.045)
BLUE = _box("blue", TARGET, SLAB)
PARKED = _box("blue", ZONES[BLOCKED]["clear_zone"], SLAB)


def test_inventory_and_prompt_are_compact_and_sensor_only():
    history = [
        {"op": "articulate", "handle_id": "drawer", "joint_type": "prismatic",
         "displacement": np.float32(0.18), "success": np.bool_(True), "private": "audit-only"},
    ]
    summary = summarize_scene(
        _scene(BLUE, RED), history, held_object_id="red",
        discovered_axes={"drawer": SimpleNamespace(joint_type="prismatic", pivot="audit-only"),
                         "door": {"joint_type": "revolute", "travel": np.float64(0.75)}},
        target_zones={"target": np.array(TARGET)},
    )
    assert summary["table_z_m"] == 0
    assert summary["held_object"] == "red"
    assert summary["target_zones"] == {"target": list(TARGET)}
    slab, red = summary["objects"]
    assert slab["size_m"] == list(SLAB)
    assert slab["id"] == slab["color"] == "blue"
    assert slab["graspable_hint"] is False
    assert red["graspable_hint"] is True
    assert red["centroid_m"] == [0.52, -0.14, 0.025]
    assert summary["recent_ops"][0]["success"] is True
    assert summary["discovered_axes"]["drawer"] == {
        "joint_type": "prismatic", "travel": 0.18, "unit": "m",
    }
    assert summary["discovered_axes"]["door"]["unit"] == "rad"
    previous = {"stop_reason": "blocked", "completed_ops": ["sense"],
                "objects_newly_revealed": ["red"], "audit": "audit-only"}
    text = format_turn_prompt("Clear workspace", 2, summary, previous)
    assert all(word in text for word in (
        "Clear workspace", "Turn: 2", "blocked", "completed_ops", "objects_newly_revealed",
        "hold(ticks=1)", "# DONE", "SceneSummary",
    ))
    assert "audit-only" not in text
    assert "points" not in text
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert summarize_scene(None, [])["objects"] == []


def test_jaw_width_uses_the_short_horizontal_axis():
    objects = [_box("gray", (0., 0.), size) for size in (
        (0.085, 0.10, 0.02), (0.10, 0.085, 0.02), (0.10, 0.086, 0.01),
    )]
    boxes = summarize_scene(_scene(*objects), [])["objects"]
    assert [o["graspable_hint"] for o in boxes] == [True, True, False]


class _EncoderPort:
    """A constant encoder packet. Only count dispatches, with no physics or rendering."""

    capabilities = RobotCapabilities(1, 1, ("joint_pos",), False, False, False)
    ticks = 0

    def observe(self):
        return RobotObservation(self.ticks, np.zeros(1), np.zeros(1), control_hz=500)

    def reset(self, **kwargs):
        raise AssertionError("The live port must never be reset")

    def step(self, action, *, mode):
        self.ticks += 1
        return self.observe()

    def close(self):
        pass


@pytest.mark.parametrize("stop", [RuntimeError, LookupError, ValueError, TimeoutError])
def test_stop_then_reobserve_and_replan(stop):
    port = _EncoderPort()
    observations = iter((_scene(BLUE), _scene(PARKED, RED), _scene(PARKED, _box("red", TARGET))))
    history, prompts, records = [], [], []

    def sense(obs, hal, *, mode, voxel_mm):
        assert hal is port and mode == 0 and voxel_mm > 0
        history.append({"op": "sense"})
        return next(observations)

    def run(instruction, **options):
        prompts.append(instruction)
        assert options == {"reset": False, "compile_retries": 1, "system": "bounded",
                           "timeout_s": 8, "max_steps": 20}
        if len(prompts) == 1:
            raise stop("blocked")
        history.extend([{"op": "grasp"}, {"op": "place"}])
        return dict(completed=True, steps=9, requests=[{
            "source": 'grasp("red")\nplace("target")', "compile_attempts": 1,
        }])

    checks = []

    def check():
        checks.append("audit-only")
        return len(checks) == 2

    runtime = SimpleNamespace(sense=sense, history=history)
    runner = AgenticSession(SimpleNamespace(hal=port, run=run), runtime, goal_check_fn=check)
    receipt = runner.run_agentic("place red", system="bounded", timeout_s=8,
                                 max_steps_per_turn=20, on_turn=records.append)
    assert receipt["total_turns"] == len(checks) == 2
    assert receipt["termination"] == "goal_check"
    assert receipt["adapted"] and receipt["total_steps"] == 9
    assert records == receipt["turns"]
    assert records[0]["stop_reason"] == "blocked"
    assert records[0]["objects_newly_revealed"] == ["red"]
    assert records[0]["operations"] == []
    assert records[1]["completed_ops"] == ["grasp", "place"]
    assert "blocked" in prompts[1] and '"objects_newly_revealed":["red"]' in prompts[1]
    assert "audit-only" not in "".join(prompts)
    assert receipt["final_scene_summary"]["objects"][1]["centroid_m"][:2] == list(TARGET)
    assert len([entry for entry in history if entry["op"] == "sense"]) == 3


def _blocked_trial(limit):
    """Use a fixed observation transcript and one-tick acknowledgements in the SDK."""
    stage = SimpleNamespace(scene=_scene(BLUE, RED), history=[],
                            ctx=SimpleNamespace(metadata={"targets": ZONES[BLOCKED]}))
    registry = default_registry()

    def add(name, arguments, **params):
        @registry.register
        class Command:
            spec = PrimitiveSpec(name, "Acknowledge a call", params, arguments=arguments)

            def bind(self, hal, params):
                pass

            def step(self, obs, context):
                entry = {"op": name, **context["symbols"]}
                stage.history.append(entry)
                if name == "push":
                    stage.scene = _scene(PARKED, RED)
                if name == "place":
                    if stage.scene.objects[0] is BLUE:
                        entry.update(success=False, reason="blocked")
                        raise RuntimeError("blocked")
                    stage.scene = _scene(PARKED, _box("red", TARGET))
                return ControlOutput(obs.q, done=True)

    add("sense", ())
    add("push", ("object_id", "target_id"))
    add("grasp", ("object_id",), squeeze_mm=(0, 8, 3), lift_mm=(0, 200, 95))
    add("place", ("target_id",), clearance_mm=(0, 150, 15))
    provider = WorkshopMockProvider(single_shot=limit == 1)
    port = _EncoderPort()
    with Session(hal=port, provider=provider, registry=registry) as session:
        runner = AgenticSession(session, stage, sense_fn=lambda: stage.scene)
        result = runner.run_agentic("place red", max_turns=limit)
        assert session.provider is provider
        assert result["total_steps"] + result["total_standby_steps"] == port.ticks
        return result


def test_single_shot_vs_agentic_with_real_sdk_and_prompt_driven_mock():
    direct, agent = _blocked_trial(1), _blocked_trial(4)
    assert direct["turns"][0]["prompt_summary"] == agent["turns"][0]["prompt_summary"]
    assert direct["turns"][0]["stop_reason"] == "blocked"
    assert direct["turns"][0]["completed_ops"] == ["sense", "grasp"]
    assert direct["total_turns"] == 1 and not direct["adapted"]
    assert direct["final_scene_summary"]["objects"][1]["centroid_m"][:2] != list(TARGET)
    push, pick, done = agent["turns"]
    assert push["program"] == 'push("blue", "clear_zone")'
    assert pick["prompt_summary"]["objects"][0]["centroid_m"][:2] == [0.38, 0.04]
    assert pick["completed_ops"] == ["sense", "grasp", "place"]
    assert done["program"] == "hold(ticks=1) # DONE"
    assert agent["termination"] == "done" and agent["adapted"]
    assert agent["total_compile_repairs"] == 0
    assert agent["final_scene_summary"]["objects"][1]["centroid_m"][:2] == list(TARGET)
    json.dumps(agent, allow_nan=False)


@pytest.mark.parametrize("blocked,free", [("left", "right"), ("right", "left")])
def test_reference_policy_reads_both_sides_and_post_push_inventory(blocked, free):
    zones = ZONES[RELOCATE]
    obstacle = _box("yellow", zones["clear_" + blocked], (0.08, 0.068, 0.12))

    def packet(xy, turn):
        scene = _scene(RED, obstacle, _box("blue", xy, SLAB))
        summary = summarize_scene(scene, [], target_zones=zones)
        instruction = format_turn_prompt("relocate", turn, summary, None)
        return prompt({"instruction": instruction})

    before = packet(zones["target"], 1)
    after = packet(zones["clear_" + free], 2)
    expected = f'push("blue", "clear_{free}")'
    assert reference_program(before) == expected
    assert reference_program(repair_prompt(before, "bad()", "invalid")) == expected
    assert reference_program(after).startswith('sense()\ngrasp("red"')
    assert reference_program(packet(zones["target"], 2)) == expected


@pytest.mark.parametrize("marker", ["DONE", "# DONE", "hold(ticks=1) # DONE"])
def test_marker_only_and_compile_repair(marker):
    provider = MockProvider(["missing()", "hold(ticks=2) # DONE", marker])
    with Session(provider=provider, hal=_EncoderPort()) as session:
        runner = AgenticSession(session, SimpleNamespace(history=[]), sense_fn=lambda: None)
        result = runner.run_agentic("finish")
        assert session.provider is provider
    first, last = result["turns"]
    assert first["compile_attempts"] == 2 and first["steps"] == 2
    assert first["compile_repairs"][0]["source"] == "missing()"
    assert last["compile_attempts"] == 1
    assert result["total_steps"] == 3 and result["total_compile_repairs"] == 1
    assert result["termination"] == "done"
    assert not result["adapted"]


def test_failed_observation_retains_motion_history_and_invalidates_old_scene():
    runtime = SimpleNamespace(history=[], ctx=SimpleNamespace(scene=None, esdf=None))
    observations = iter([_scene(BLUE), None, _scene(PARKED)])

    def sense():
        scene = next(observations)
        if scene is None:
            raise TimeoutError("private driver diagnostic")
        return scene

    def run(text, **options):
        if not runtime.history:
            assert runtime.ctx.scene.objects[0] is BLUE
            runtime.ctx.esdf = object()
            runtime.history.append({"op": "push", "success": True})
            return {"steps": 2, "source": 'push("blue", "clear_zone")'}
        assert runtime.ctx.scene is runtime.ctx.esdf is None
        assert "private driver diagnostic" not in text
        assert "TimeoutError" in text and "sense()" in text
        return {"steps": 1, "source": "sense()"}

    runner = AgenticSession(SimpleNamespace(run=run), runtime, sense_fn=sense)
    receipt = runner.run_agentic("clear", max_turns=2)
    turn, retry = receipt["turns"]
    assert turn["completed_ops"] == ["push"]
    assert retry["prompt_summary"]["objects"] == []
    assert receipt["total_steps"] == 3 and runtime.ctx.scene.objects[0] is PARKED


def test_static_audit_requires_clear_pad_full_settle_and_no_recontact():
    # Fixed final telemetry only. The caller already scored lift, release and placement.
    def score(*, xy=(0.38, 0.04), speed=0., contact=45, window=1000):
        row = dict(lifted=True, placed=True, released=True, stable_post_release=True,
                   missing_control_ticks=0)
        snap = {
            "substeps_500hz": 50 + window, "target_zone": {"xy": TARGET},
            "objects": {
                "obj_box_red": {"last_robot_contact_tick": contact},
                "obj_slab_blue": {
                    "pos": [*xy, 0.0225], "half_xy": [0.075, 0.04], "on_support": True,
                    "linvel": [speed, 0, 0], "angvel": [0, 0, 0], "last_robot_contact_tick": 20,
                },
            },
        }
        _score(row, snap, start_tick=50)
        return row["success"]

    assert score()
    assert not score(xy=TARGET)
    assert not score(xy=(0.38, 0.12))  # slab edge still overlaps the pad
    assert not score(speed=0.03)
    assert not score(contact=82)
    assert not score(window=999)


def test_agentic_zone_one_imports():
    tree = ast.parse(Path(agentic.__file__).read_text(encoding="utf-8"))
    allowed = sys.stdlib_module_names | {"numpy", "rua"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [("rua." if node.level else "") + (node.module or "")]
        else:
            continue
        for module in modules:
            assert module.split(".")[0] in allowed
            assert not module.startswith("rua.sim")
