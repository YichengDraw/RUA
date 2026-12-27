"""Bounded manipulation programs on a Cartesian wrist with encoder feedback."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rua import Session, UniversalManipulationEngine, compile_pipeline
from rua.hal import CameraFrame, RobotCapabilities, RobotObservation
from rua.perception import ScenePerceiver
from rua.primitives.manipulation import ManipulationRuntime, manipulation_registry
from rua.program import ProgramError
from rua.providers import MockProvider
from rua.types import (
    GraspCandidate,
    HandSpec,
    JointSpec,
    LinkCapsule,
    PerceivedObject,
    PlannedTrajectory,
    RobotMorphology,
    SceneSnapshot,
    Transform,
    rodrigues,
)

X, Y, Z = np.eye(3)
PEG = np.array([0.22, -0.15, 0.04])
RIM = np.array([0.43, 0.15, 0.05])


def test_tendon_spring_scaling_preserves_stroke_and_force_limits():
    from rua.sim.mujoco_hal import _stiffen_gripper_tendons

    # Weak, scale-limited, at threshold, motor, unlimited, arm, direct finger.
    m = SimpleNamespace(
        actuator_gainprm=np.array([[4 / 255], [0.1], [10.], [1.], [1.], [1.], [1.]]),
        actuator_biasprm=np.tile([0., -100., -10.], (7, 1)),
        actuator_ctrlrange=np.tile([0., 1.], (7, 1)),
        actuator_forcerange=np.tile([-40., 100.], (7, 1)),
        actuator_forcelimited=np.array([1, 1, 1, 1, 0, 1, 1]),
    )
    m.actuator_ctrlrange[0] = [0., 255.]
    m.actuator_forcerange[0] = [-100., 100.]
    m.actuator_biasprm[3, 1] = 0.
    limits = m.actuator_forcerange.copy()
    gain, bias = m.actuator_gainprm.copy(), m.actuator_biasprm.copy()
    _stiffen_gripper_tendons(m, np.arange(6), [0, 1, 2, 3, 4, 6])
    scale = np.array([15., 20., 1., 1., 1., 1., 1.])[:, None]
    np.testing.assert_allclose(m.actuator_gainprm, gain * scale)
    np.testing.assert_allclose(m.actuator_biasprm, bias * scale)
    np.testing.assert_array_equal(m.actuator_forcerange, limits)
    assert -255 * m.actuator_gainprm[0, 0] / m.actuator_biasprm[0, 1] == pytest.approx(0.04)


def test_live_rewire_uses_actuator_count_with_two_finger_encoders():
    from benchmarks.gauntlet3_recovery import LiveTrial

    wiring = {}
    trial = LiveTrial("live_rewire", True)
    trial.hal = SimpleNamespace(actuator_count=8, set_wiring=wiring.update)
    trial.engine = SimpleNamespace(morphology=SimpleNamespace(dof=7))
    trial.inject(SimpleNamespace(q=np.zeros(9), timestamp_ns=123))
    np.testing.assert_array_equal(wiring["perm"], [1, 0, 2, 3, 4, 5, 6, 7])
    np.testing.assert_array_equal(wiring["signs"], [-1, -1, 1, 1, 1, 1, 1, 1])


def test_engine_alias_is_lazy_and_numpy_only():
    # Import in a fresh interpreter, independent of pytest's collection order.
    script = """
import sys
import rua
assert "rua.engine" not in sys.modules
assert "UniversalManipulationEngine" in rua.__all__
assert hasattr(rua, "UniversalManipulationEngine")
from rua.engine import UniversalManipulationEngine
assert rua.UniversalManipulationEngine is UniversalManipulationEngine is rua.UniversalGraspPlaceEngine
assert not {"scipy", "cv2", "torch", "mujoco", "mani_skill"} & sys.modules.keys()
"""
    subprocess.run(
        [sys.executable, "-B", "-c", script], cwd=Path(__file__).resolve().parents[2], check=True
    )


def box(name, center, size, color="blue"):
    center, size = np.asarray(center), np.asarray(size)
    points = center + (np.indices((2, 2, 2)).reshape(3, -1).T - 0.5) * size
    rgb = {"orange": [255, 130, 15], "red": [240, 20, 20], "gray": [45, 55, 60]}
    return PerceivedObject(
        name, points, np.zeros_like(points), center, points.min(0), points.max(0),
        center, np.eye(3), size, np.array(rgb.get(color, [25, 65, 210])), color,
    )


def socket():
    body = box("fixture", RIM - 0.025 * Z, [0.10, 0.10, 0.05], "gray")
    xy = np.mgrid[-50:51:2, -50:51:2].reshape(2, -1).T / 1000
    face = xy[np.linalg.norm(xy, axis=1) > 0.012]
    points = np.vstack([body.points, RIM + np.c_[face, np.zeros(len(face))]])
    return replace(body, points=points, normals=np.zeros_like(points))


def snapshot(*objects):
    return SceneSnapshot(
        0, 0.0, Z, objects, np.empty((0, 3)), np.vstack([obj.points for obj in objects])
    )


class FixturePerceiver(ScenePerceiver):
    """Supply successive observations while retaining the real query resolver."""

    def __init__(self, *frames):
        super().__init__()
        self.frames = frames
        self.seen = []

    def perceive(self, obs, **kwargs):
        frame = self.frames[min(len(self.seen), len(self.frames) - 1)]
        self.seen.append(obs.timestamp_ns)
        return replace(frame, timestamp_ns=obs.timestamp_ns)


class Stage:
    capabilities = RobotCapabilities(7, 1, ("joint_pos",), False, True, False, gripper_width_index=6)
    morphology = RobotMorphology(
        "stage", Transform.identity(),
        tuple(
            JointSpec(str(i), "prismatic" if i < 3 else "revolute", axis,
                      Transform.identity(), -7, 7, i, max_velocity=70.0)
            for i, axis in enumerate((X, Y, Z, Z, Y, X))
        ),
        HandSpec("parallel_jaw", np.zeros(3), -Z, -Y, 0.08, 0.0, 0.02, 0.01),
        capsules=(LinkCapsule(5, np.zeros(3), 0.02 * Z, 0.008),),
    )

    def __init__(self):
        self.reset()

    def reset(self, *, seed=None):
        self.actions = []
        self.q = np.array([0.33, 0.0, 0.18, 0, 0, 0, 0.08])
        self.dq = self.effort = np.zeros(7)
        return self.observe()

    def observe(self):
        return RobotObservation(
            len(self.actions) * 2_000_000, self.q, self.dq, effort=self.effort,
            gripper_width_m=self.q[-1:], control_hz=500,
        )

    def constrain(self, q):
        q[2] = max(q[2], 0.0)

    def step(self, action, *, mode="joint_pos"):
        assert mode == "joint_pos" and action.shape == (7,) and np.isfinite(action).all()
        self.actions.append(action.copy())
        q = action.copy()
        self.constrain(q)
        self.effort = 3000 * (action - q)
        self.dq = 500 * (q - self.q)
        self.q = q
        return self.observe()

    def close(self):
        pass


class DrawerAndSocket(Stage):
    """Slider, biased socket and a jam that requires unloading before seating."""

    def reset(self, *, seed=None):
        self.handle = np.array([0.58, 0.0, 0.25])
        self.held = None
        self.jammed = self.unloaded = False
        self.depth = self.travel = 0.0
        return super().reset(seed=seed)

    def scene(self, travel=0.0):
        return snapshot(
            box("handle", self.handle - travel * X, [0.02, 0.024, 0.11], "orange"),
            box("plug", PEG, [0.022, 0.022, 0.08], "red"),
            socket(),
        )

    def constrain(self, q):
        super().constrain(q)
        if q[-1] > 0.025:
            self.held = None
        elif self.held is None:
            if np.linalg.norm(q[:3] - self.handle) < 0.004:
                self.held = "handle"
            elif np.linalg.norm(q[:2] - PEG[:2]) < 0.004 and 0.02 < q[2] < 0.075:
                self.held, self.tip = "peg", q[2]

        if self.held == "handle":
            self.handle[0] = np.clip(q[0], 0.36, 0.58)
            self.travel = max(self.travel, 0.58 - self.handle[0])
            q[:3], q[-1] = self.handle, 0.024
        if self.held == "peg":
            q[-1] = 0.022
            offset = q[:2] - RIM[:2]
            if np.linalg.norm(offset) > 0.05:
                return
            depth = RIM[2] + self.tip - q[2]
            if np.linalg.norm(offset - [0.004, 0]) > 0.0015:
                depth = min(depth, 0.0)
            if depth > 0.010 and not self.unloaded:
                self.jammed = True
            if self.jammed:
                depth = min(depth, 0.010)
                if depth <= 0.008:
                    self.jammed, self.unloaded = False, True
            q[2] = RIM[2] + self.tip - depth
            self.depth = max(self.depth, depth)


def engine_for(stage, *scenes):
    engine = UniversalManipulationEngine(stage, stage.morphology)
    engine.perceiver = engine.runtime.ctx.perceiver = FixturePerceiver(*scenes)
    return engine


def test_engine_and_runtime_cap_transit_at_start_clearance(monkeypatch):
    stage = Stage()
    engine = engine_for(stage)
    engine.esdf = engine.runtime.ctx.esdf = object()
    requested = []

    def plan(start, goal, *, min_clearance_m, **kwargs):
        requested.append(min_clearance_m)
        return PlannedTrajectory(np.stack([start, goal]), 0.00637, 0., "direct", True)

    monkeypatch.setattr(engine.planner, "state_clearance", lambda q, **kw: 0.00637)
    monkeypatch.setattr(engine.planner, "plan", plan)
    start = stage.q[:6].copy()
    goal = start.copy()
    goal[0] += 0.1
    engine._plan_and_move(stage.observe(), goal)
    assert engine.runtime._transit(start, goal, 0.14)
    assert engine.runtime._transit(start, goal, 0.14, clearance_m=0.004)
    assert requested == pytest.approx([0.00627, 0.00627, 0.004])


def test_vertical_pinch_clears_local_rim_before_moving_sideways(monkeypatch):
    stage = Stage()
    peg = box("peg", PEG + 0.07 * Z, [0.028, 0.028, 0.08], "red")
    # The inner edge leaves 2.5 mm beside the 45 mm wrist sweep.
    lip = box("lip", PEG + 0.0505 * X + 0.10 * Z, [0.006, 0.002, 0.16])
    roof = box("roof", PEG + 0.16 * X + 0.30 * Z, [0.04, 0.10, 0.01])
    runtime = engine_for(stage).runtime
    runtime.ctx.scene = snapshot(peg, lip, roof)
    gap = 0.003

    def clearance(q, **kwargs):
        return gap if q[2] < lip.bbox_max[2] and q[0] < 0.23 else 0.00637

    monkeypatch.setattr(runtime.ctx.planner, "state_clearance", clearance)

    def attempt():
        return runtime.plan_grasp_sequence(
            stage.observe(), stage, object_id="peg", approach_tilt_deg=0.,
            squeeze_m=0.003, lift_m=0.10, speed=0.5, retries=1,
        )

    plan = attempt()
    grasp = runtime.ctx.active_grasp
    assert runtime.ctx.grasp_synthesizer.collision_margin_m == 0.003
    assert grasp.strategy == "top_pinch"
    assert grasp.pregrasp_pose.p[2] > lip.bbox_max[2]
    lift = np.asarray(plan["lift"])
    np.testing.assert_allclose(lift[:, :2] - peg.centroid[:2], 0., atol=0.0015)
    assert np.all(np.diff(lift[:, 2]) >= -1e-6)
    bottom = lift[-1, 2] - (grasp.pose.p[2] - peg.bbox_min[2])
    assert lip.bbox_max[2] < bottom < roof.bbox_min[2]
    gap = -0.001
    runtime.ctx.grasp_synthesizer = lambda obj: [grasp]
    with pytest.raises(RuntimeError, match="no_feasible_grasp_sequence"):
        attempt()


@pytest.mark.parametrize("tilted", [False, True])
@pytest.mark.parametrize("start_gap,expected_margin", [(0.00637, 0.004), (0.003, 0.0029)])
def test_center_pinch_uses_tray_height_and_leans_away_from_roof(
    monkeypatch, tilted, start_gap, expected_margin,
):
    stage = Stage()
    peg = box("peg", PEG + 0.07 * Z, [0.028, 0.028, 0.08], "red")
    lip = box("lip", peg.centroid - 0.06 * X, [0.006, 0.02, 0.04])
    roof = box("roof", peg.centroid + 0.07 * X + 0.125 * Z, [0.01, 0.03, 0.01])
    runtime = engine_for(stage).runtime
    runtime.ctx.scene = snapshot(peg, lip, roof)
    runtime.ctx.grasp_synthesizer = lambda obj: []
    solve = runtime._solve
    planner = runtime.ctx.planner
    clearance, plan_path = planner.state_clearance, planner.plan
    requested = []

    def drawer_clearance(q, **kwargs):
        return start_gap if np.array_equal(q, stage.q[:6]) else clearance(q, **kwargs)

    def drawer_transit(start, goal, *, min_clearance_m, **kwargs):
        requested.append(min_clearance_m)
        return plan_path(start, goal, min_clearance_m=min_clearance_m, **kwargs)

    def solve_in_drawer(pose, seed, **kwargs):
        if tilted and pose.R[2, 2] < -0.999:
            return None
        return solve(pose, seed, **kwargs)

    monkeypatch.setattr(runtime, "_solve", solve_in_drawer)
    monkeypatch.setattr(planner, "state_clearance", drawer_clearance)
    monkeypatch.setattr(planner, "plan", drawer_transit)
    plan = runtime.plan_grasp_sequence(
        stage.observe(), stage, object_id="red", approach_tilt_deg=0.,
        squeeze_m=0.003, lift_m=0.10, speed=0.5, retries=1,
    )
    assert requested and all(m == pytest.approx(expected_margin) for m in requested)
    grasp = runtime.ctx.active_grasp
    np.testing.assert_allclose(grasp.pose.p, peg.centroid, atol=1e-6)
    assert lip.bbox_max[2] < grasp.pregrasp_pose.p[2] < roof.bbox_min[2]
    offset = grasp.pregrasp_pose.p - grasp.pose.p
    assert np.degrees(np.arctan2(-offset[0], offset[2])) == pytest.approx(12 if tilted else 0)
    assert grasp.close_width_m == pytest.approx(0.014)
    np.testing.assert_allclose(np.asarray(plan["lift"])[:, -1], grasp.close_width_m)


@pytest.mark.parametrize("squeeze,expected", [(0., 0.029), (0.003, 0.018), (0.012, 0.017)])
def test_grasp_preserves_zero_squeeze_and_clamps_a_narrow_opening(squeeze, expected):
    stage = Stage()
    peg = box("peg", PEG, [0.028, 0.028, 0.08], "red")
    runtime = engine_for(stage).runtime
    runtime.ctx.scene = snapshot(peg)
    grasp = runtime.ctx.grasp_synthesizer.synthesize(peg, runtime.ctx.scene, runtime._tcp_hand)[0]
    runtime.ctx.grasp_synthesizer = lambda obj: [replace(grasp, width_m=0.032, close_width_m=0.029)]
    plan = runtime.plan_grasp_sequence(
        stage.observe(), stage, object_id="peg", approach_tilt_deg=0.,
        squeeze_m=squeeze, lift_m=0.10, speed=0.5, retries=1,
    )
    assert runtime.ctx.active_grasp.close_width_m == pytest.approx(expected)
    np.testing.assert_allclose(np.asarray(plan["lift"])[:, -1], expected)


@pytest.mark.parametrize("last_change,expected", [(1, 12), (7, 10), (9, 11), (12, 12)])
def test_grasp_waits_for_two_stable_width_changes_before_lift(monkeypatch, last_change, expected):
    stage = Stage()
    runtime = engine_for(stage).runtime
    lift = stage.q.copy()
    lift[2], lift[-1] = 0.28, 0.01
    plan = {"approach": [], "close_width_m": 0.01, "lift": [lift], "attached_radius_m": 0.03}
    monkeypatch.setattr(runtime, "plan_grasp_sequence", lambda *args, **kwargs: plan)
    policy = manipulation_registry(runtime).bind("grasp", stage, {"squeeze_mm": 3})
    for tick in range(13):
        gap = 0.06 - min(tick, last_change) * 0.003
        obs = replace(stage.observe(), gripper_width_m=np.array([gap]))
        out = policy.step(obs, {"symbols": {"object_id": "red"}})
        assert out.action[-1] == pytest.approx(0.01)
        if out.done:
            break
        assert out.action[2] == stage.q[2]
    assert out.done and tick == expected
    np.testing.assert_array_equal(out.action, lift)


def run_session(stage, runtime, programs, *, monitor=None):
    with Session(
        hal=stage, registry=manipulation_registry(runtime), provider=MockProvider(programs)
    ) as session:
        result = session.run("Execute the requested manipulation", max_steps=800, monitor=monitor)
    assert result["success"], (result, runtime.history)
    # Even one extra HAL dispatch from inside any policy breaks this equality.
    assert len(stage.actions) == result["ticks"] == result["steps"] + result["standby_steps"]
    assert result["steps"] > 1
    return result


PROGRAM = """sense()
articulate("handle", target_mm=180)
sense()
grasp("red", squeeze_mm=3)
mate("socket", search_radius_mm=15)
articulate("handle", target_mm=-180)"""


def test_compile_repair_open_grasp_mate_close_on_live_clock():
    stage = DrawerAndSocket()
    engine = engine_for(stage, stage.scene(), stage.scene(0.18))
    runtime = engine.runtime
    registry = engine.registry()
    bad = PROGRAM.replace("search_radius_mm", "radius")
    with pytest.raises(ProgramError, match="radius"):
        compile_pipeline(bad, stage, registry=registry)
    bound = compile_pipeline(PROGRAM, stage, registry=registry)
    assert [step[0] for step in bound.plan["steps"]] == [
        "sense", "articulate", "sense", "grasp", "mate", "articulate",
    ]
    assert not stage.actions and not engine.perceiver.seen

    result = run_session(stage, runtime, [bad, PROGRAM])
    request, = result["requests"]
    assert request["compile_attempts"] == 2 and request["program"] == bound.plan
    repair, = request["compile_repairs"]
    assert repair["source"] == bad and "search_radius_mm" in repair["error"]
    opened, closed = [entry for entry in runtime.history if entry["op"] == "articulate"]
    assert opened["displacement"] == pytest.approx(0.18, abs=0.002)
    assert closed["displacement"] == pytest.approx(-0.18, abs=0.002)
    assert stage.travel == pytest.approx(0.18, abs=0.002)
    assert stage.handle[0] == pytest.approx(0.58, abs=0.002)
    axis = runtime.ctx.metadata["screw_axes"]["handle"]
    assert axis.joint_type == "prismatic" and axis.axis @ X < -0.99
    mating, = [entry for entry in runtime.history if entry["op"] == "mate"]
    assert mating["touchdown"] and mating["spiral_points"] > 1
    assert mating["wedge_recoveries"] == 1 and stage.unloaded
    assert mating["depth_mm"] == pytest.approx(32, abs=0.2)
    assert stage.depth == pytest.approx(0.032, abs=0.0002) and stage.held is None


def _clipped_rim(obj):
    pts = obj.points[obj.points[:, 0] <= obj.centroid[0] - .012]
    return replace(obj, object_id="obj_1", points=pts, normals=np.zeros_like(pts),
                   bbox_min=pts.min(0), bbox_max=pts.max(0), centroid=pts.mean(0))


def test_workshop_uses_intact_rim_after_opening_but_live_peg_and_handle():
    stage = DrawerAndSocket()
    stage.morphology = replace(stage.morphology, metadata={"tendon_driven": True})
    handle, peg, rim = stage.scene(.18).objects
    clipped = _clipped_rim(rim)
    assert .030 < rim.centroid[0] - clipped.centroid[0] < .040
    # The exposed peg takes the old socket's cluster ID.
    first = snapshot(stage.scene().by_id("handle"), replace(rim, object_id="obj_0"))
    second = snapshot(handle, replace(peg, object_id="obj_0"), clipped)
    runtime = engine_for(stage, first, second).runtime
    run_session(stage, runtime, [PROGRAM])
    mate, = [op for op in runtime.history if op["op"] == "mate"]
    assert mate["success"] and mate["rim_reused"] and mate["rim_points"] == len(rim.points)
    assert mate["close_width_m"] == stage.morphology.hand.min_aperture_m
    assert stage.depth == pytest.approx(.032, abs=.0002)
    assert stage.handle[0] == pytest.approx(.58, abs=.001)
    assert runtime.ctx.scene.by_id("obj_1") is clipped
    assert runtime.ctx.scene.by_id("obj_0").color_name == "red"


@pytest.mark.parametrize("change", ["shift", "higher", "far", "grasp", "handle", "reset"])
def test_sense_rejects_stale_fixture_geometry(change):
    stage = Stage()
    rim = box("fixture", RIM - .025 * Z, [.056, .056, .05], "gray") if change == "grasp" else socket()
    clipped = _clipped_rim(rim)
    if change == "handle":
        rim = replace(rim, label="handle")
    if change == "far":
        # A small patch in the far corner is inside the old box, but its
        # centroid is more than 40 mm away and the association is ambiguous.
        clipped = box("obj_1", RIM - .042 * (X + Y) - .025 * Z, [.016, .016, .05], "gray")
    if change in ("shift", "higher"):
        offset = .012 * Y if change == "shift" else .018 * Z
        clipped = replace(clipped, points=clipped.points + offset, centroid=clipped.centroid + offset,
                          bbox_min=clipped.bbox_min + offset, bbox_max=clipped.bbox_max + offset)
    runtime = engine_for(stage, snapshot(rim), snapshot(clipped)).runtime
    runtime.sense(replace(stage.observe(), timestamp_ns=1), stage, mode=2, voxel_mm=15)
    if change == "grasp":
        runtime.plan_grasp_sequence(
            stage.observe(), stage, object_id=rim.object_id, approach_tilt_deg=0.,
            squeeze_m=.003, lift_m=.1, speed=.5, retries=0,
        )
        runtime.ctx.active_grasp = None
    obs = replace(stage.observe(), timestamp_ns=0 if change == "reset" else 2)
    runtime.sense(obs, stage, mode=2, voxel_mm=15)
    assert runtime._socket_views.get(clipped.object_id, clipped) is clipped


@pytest.mark.parametrize("tendon,fault,release", [
    (False, None, True), (True, None, True), (True, None, False),
    (True, "collapse", True), (True, "spread", True),
    (True, "upward", True), (True, "tipped", True),
])
def test_direct_mating_checks_held_shaft_before_release(tendon, fault, release):
    stage = Stage()
    hand = replace(stage.morphology.hand, min_aperture_m=.00003)
    stage.morphology = replace(stage.morphology, hand=hand, metadata={"tendon_driven": tendon})
    stage.q[-1] = .028
    peg = box("peg", PEG, [.028, .028, .080], "red")
    # A partial surface shifts the perceived centroid. A noisy fitted normal
    # also projects 11.3 mm of the 40 mm tip offset onto the horizontal plane.
    peg = replace(peg, centroid=peg.centroid + .0113 * X)
    rim = socket()
    slope = .0113 / .040
    yaw = np.deg2rad(10.)
    pts = RIM + (rim.points - RIM) @ rodrigues(Z, yaw).T
    pts[:, 2] += (pts[:, 0] - RIM[0]) * slope / np.sqrt(1 - slope**2)
    rim = replace(rim, points=pts, bbox_min=pts.min(0), bbox_max=pts.max(0))
    visible = box("obj_2", RIM + (.040 if fault == "upward" else .007) * Z,
                  [.080, .028, .028] if fault == "tipped" else [.028, .028, .080], "red")
    visible = replace(visible, points=np.repeat(visible.points, 3, axis=0))
    runtime = engine_for(stage, snapshot(visible)).runtime
    runtime.ctx.scene = snapshot(peg, rim)
    rot = np.diag([1., -1., -1.])
    runtime.ctx.active_grasp = GraspCandidate(
        Transform(PEG, rot), Transform(PEG + .08 * Z, rot), .05, .014,
        1., 1., 1., 1., "top_pinch", object_id=peg.object_id,
    )
    policy = manipulation_registry(runtime).bind("mate", stage, {"release": int(release)})
    frame = CameraFrame("overhead", None, np.ones((1, 1), np.float32), None, None)
    phases = []

    def run():
        for _ in range(120):
            obs = (replace(stage.observe(), cameras=(frame,)) if release
                   else replace(stage.observe(), gripper_width_m=None))
            out = policy.step(obs, {"symbols": {"socket_id": "socket"}})
            phase = runtime.ctx.phase
            phases.append(phase)
            if phase in ("prealign", "touchdown", "seat"):
                assert out.action[-1] == pytest.approx(hand.min_aperture_m if tendon else .014)
            if phase == "touchdown":
                np.testing.assert_allclose(out.action[:2], RIM[:2], atol=.0005)
                assert out.action[3] == pytest.approx(yaw, abs=.002)
            stage.step(out.action)
            stage.q[-1] = max(.028, stage.q[-1])
            if phase == "touchdown" and stage.q[2] < .080:
                if fault == "collapse":
                    stage.q[-1] = .014
                elif fault == "spread":
                    stage.q[-1] = .032
            if out.done:
                return
        pytest.fail("mating did not terminate")

    if fault:
        with pytest.raises(RuntimeError, match="slip"):
            run()
        assert "release" not in phases and not runtime.history[-1]["success"]
    else:
        run()
        assert ("release" in phases) == release and runtime.history[-1]["success"]
        assert runtime.history[-1]["depth_mm"] >= 31
        if not release:
            assert runtime.ctx.active_grasp.close_width_m == hand.min_aperture_m
            assert stage.actions[-1][-1] == pytest.approx(hand.min_aperture_m)
    assert not runtime.history[-1]["touchdown"]


def test_engine_uses_protruding_handle_and_reverses_without_probing():
    stage = DrawerAndSocket()

    def scene(travel):
        handle, peg, fixture = stage.scene(travel).objects
        return snapshot(peg, fixture, replace(handle, object_id="obj_2"))

    engine = engine_for(stage, scene(0), scene(0.18))
    opened = engine.articulate()
    assert opened.success and opened.steps == len(stage.actions)
    assert opened.axis_estimate.axis @ X < -0.99
    closed = engine.articulate(target_displacement=-0.18)
    assert closed.success and closed.steps < opened.steps
    assert closed.steps + opened.steps == len(stage.actions)
    assert closed.displacement_achieved == pytest.approx(-0.18, abs=0.001)
    assert stage.handle[0] == pytest.approx(0.58, abs=0.001)
    assert engine.runtime.ctx.metadata["screw_axes"]["handle"] is opened.axis_estimate


def test_drawer_retreat_can_relax_wrist_roll_after_releasing_handle(monkeypatch):
    stage = DrawerAndSocket()
    runtime = engine_for(stage, stage.scene()).runtime
    solve = runtime._chain.inverse_kinematics
    withdrawal = []

    def limited_ik(pose, *args, **kwargs):
        solution = solve(pose, *args, **kwargs)
        if runtime.ctx.phase == "retreat":
            if not kwargs.get("free_yaw"):
                return *solution[:3], False
            withdrawal.append(pose.p)
        return solution

    monkeypatch.setattr(runtime._chain, "inverse_kinematics", limited_ik)
    run_session(stage, runtime, ['sense()\narticulate("handle", target_mm=180)'])
    assert stage.held is None and len(withdrawal) >= 2
    assert withdrawal[-1][2] > withdrawal[0][2]
    np.testing.assert_allclose(withdrawal[-1][:2], withdrawal[-2][:2], atol=1e-5)


def test_drawer_pull_unfolds_with_open_fingers_before_sensing():
    stage = DrawerAndSocket()
    home = np.array([0.33, -0.20, 0.42, 0., 0., 0.])
    stage.morphology = replace(stage.morphology, home_q=home)
    runtime = engine_for(stage, stage.scene(), stage.scene(0.18)).runtime
    run_session(stage, runtime, ['sense()\narticulate("handle", target_mm=180)\nsense()'])
    path = np.asarray(stage.actions)
    np.testing.assert_allclose(path[-1, :-1], home)
    np.testing.assert_allclose(path[-15:, -1], stage.morphology.hand.max_aperture_m)
    assert np.all(np.diff(path[-15:, 2]) >= 0)
    assert runtime.ctx.planner.state_clearance(stage.q[:-1], esdf=runtime.ctx.esdf) > 0


@pytest.mark.parametrize("via_dsl", [False, True])
def test_close_as_first_command_without_cached_axis(via_dsl):
    stage = DrawerAndSocket()
    stage.handle[0] -= 0.18
    engine = engine_for(stage, stage.scene())
    if via_dsl:
        run_session(stage, engine.runtime, ['sense()\narticulate("handle", target_mm=-180)'])
        displacement = engine.runtime.history[-1]["displacement"]
    else:
        # With probing disabled, only the signed hint can point the wrist inward.
        trace = engine.articulate("handle", -0.18, direction_hint=-X, enable_screw_id=False)
        assert trace.success and trace.target_displacement == pytest.approx(-0.18)
        displacement = trace.displacement_achieved
    assert displacement == pytest.approx(-0.18, abs=0.001)
    assert stage.handle[0] == pytest.approx(0.58, abs=0.001)


def test_valve_arc_crosses_pi_and_shares_the_axis_between_dsl_and_engine():
    class Valve(Stage):
        radius = 0.04
        angle = 0.
        pivot = np.array([0.58, -0.04, 0.25])
        handle = pivot + radius * Y
        held = False

        def constrain(self, q):
            super().constrain(q)
            if q[-1] > 0.025:
                self.held = False
            elif np.linalg.norm(q[:3] - self.handle) < 0.004:
                self.held = True
            if self.held:
                r = q[:3] - self.pivot
                angle = np.arctan2(-r[0], r[1])
                turns = round((self.angle - angle) / (2 * np.pi))
                self.angle = np.clip(angle + 2 * np.pi * turns, 0., 5.)
                radial = -np.sin(self.angle) * X + np.cos(self.angle) * Y
                self.handle = self.pivot + self.radius * radial
                q[:3], q[3], q[-1] = self.handle, self.angle, 0.024

        def scene(self):
            return snapshot(box("handle", self.handle, [0.02, 0.024, 0.085], "orange"))

    stage = Valve()
    engine = engine_for(stage, stage.scene())
    for sign in (1, -1):
        engine.runtime.ctx.scene = stage.scene()
        program = f'articulate("handle", mode_id=2, target_mm={180 * sign})'
        pipeline = compile_pipeline(program, stage, registry=engine.registry())
        for _ in range(200):
            output = pipeline.step(stage.observe())
            stage.step(output.action)
            if pipeline.done:
                break
        assert pipeline.done
        assert engine.runtime.history[-1]["displacement"] == pytest.approx(sign * 4.5, abs=0.005)
    assert stage.angle < 0.005
    axis = engine.runtime.ctx.metadata["screw_axes"]["handle"]
    assert axis.joint_type == "revolute" and axis.radius_m == pytest.approx(stage.radius)
    opened = engine.articulate(mode="revolute", target_displacement=0.5)
    assert opened.success and stage.angle == pytest.approx(0.5, abs=0.005)


def test_engine_held_peg_uses_original_tip_offset_after_relabeling():
    stage = DrawerAndSocket()
    peg = replace(stage.scene().by_id("plug"), object_id="obj_0")
    engine = engine_for(stage, snapshot(peg, socket()), snapshot(replace(socket(), object_id="obj_0")))
    first = engine.mate(enable_spiral_search=False)
    assert not first.success and first.reason == "blocked_at_entry"
    assert first.touchdown_detected and first.spiral_points_searched == 0
    assert stage.held == "peg" and 0.040 < stage.tip < 0.075
    retry = engine.mate(already_grasped=True)
    assert retry.success and retry.wedge_recoveries == 1 and stage.unloaded
    assert first.steps + retry.steps == len(stage.actions)
    assert stage.depth == pytest.approx(0.032, abs=0.0002) and stage.held is None
    assert engine.runtime.ctx.active_grasp is None


def test_engine_rejects_empty_pinch_and_counts_pickup_against_budget():
    stage = Stage()
    engine = engine_for(stage, DrawerAndSocket().scene())
    trace = engine.mate()
    assert not trace.success and trace.reason == "lost_grasp"
    assert trace.steps == len(stage.actions)
    stage.reset()
    trace = engine.mate(max_steps=4)
    assert not trace.success and trace.steps == len(stage.actions) == 4
    assert engine.max_step_rad == 0.14


def test_single_tendon_uses_both_encoders_and_center_of_opposing_pads():
    stage = Stage()
    stage.capabilities = replace(stage.capabilities, dof=8, gripper_width_index=None)
    hand = replace(
        stage.morphology.hand, tcp_offset=0.005 * X - 0.080 * Z,
        hand_joint_indices=(6, 7), open_ctrl=np.array([255.]), closed_ctrl=np.zeros(1),
        aperture_samples_m=np.array([0., 0.080]),
    )
    pads = tuple(LinkCapsule(6, y * Y - 0.07 * Z, y * Y - 0.09 * Z, 0.005)
                 for y in (-0.020, 0.020))
    stage.morphology = replace(
        stage.morphology, hand=hand, capsules=pads,
        metadata={"hand_q_samples": np.array([[0., 0.], [0.04, 0.04]])},
    )
    engine = engine_for(stage)
    obs = RobotObservation(0, np.r_[stage.q[:6], 0.04, 0.04], np.zeros(8),
                           gripper_width_m=np.array([0.08]))
    command = engine._pack_action(obs, obs.q[:6], 0.028)
    np.testing.assert_allclose(command[-2:], [0.014, 0.014])
    tcp = engine.chain.forward_kinematics(obs.q[:6])[0]
    center = tcp @ engine._pad_to_tcp().inv()
    np.testing.assert_allclose(center.p, obs.q[:3] - 0.08 * Z, atol=1e-10)


@pytest.mark.parametrize("width,closed", [(0.020, 0.006), (0.030, 0.016), (0.060, 0.046)])
def test_pinch_uses_local_shaft_width_and_keeps_a_loaded_jaw_at_setpoint(width, closed):
    class LoadedJaw(Stage):
        def constrain(self, q):
            super().constrain(q)
            q[-1] = max(q[-1], closed)

    # Wide end returns and sparse outliers make the full cloud 74 mm across.
    peg = box("rod", [0.22, -0.15, 0.0265], [0.22, 0.074, 0.053], "red")
    x, y, z = np.mgrid[-110:111, -1:2:2, -1:2:2].reshape(3, -1)
    span = np.where((abs(x) >= 90) | (x % 16 == 0), 0.074, width)
    points = peg.centroid + np.c_[x * 0.001, y * span / 2, z * 0.0265]
    peg = replace(peg, points=points, normals=np.zeros_like(points))
    scene = snapshot(peg)
    stage = LoadedJaw()
    engine = engine_for(stage, scene)
    grasp = engine._pinch_and_lift(
        stage.observe(), scene, peg, tool=False, squeeze_m=0.004, clearance_z=0.09, max_steps=120,
        insert_axis=X,
    )
    assert abs(grasp.R[:, 0] @ X) > 0.999
    assert grasp.p[0] < peg.centroid[0] and abs(grasp.p[2] - peg.centroid[2]) < 0.001
    assert np.any(np.isclose(np.asarray(stage.actions)[:, -1], closed))
    assert stage.q[-1] == pytest.approx(closed)
    assert stage.q[2] > 0.09 and engine.runtime.ctx.active_grasp is not None
    assert engine._steps == len(stage.actions) <= 24
    assert engine.max_step_rad == 0.14


@pytest.mark.parametrize("task,axis,size,depth,budget", [
    ("PlugCharger-v1", X, [0.060, 0.037, 0.026], 0.016, 200),
    ("PegInsertionSide-v1", Y, [0.040, 0.210, 0.040], 0.105, 100),
])
def test_horizontal_pickup_to_seat_on_one_rgbd_snapshot(task, axis, size, depth, budget):
    from benchmarks.gauntlet6_mating import _run_native

    class LoadedStage(Stage):
        def constrain(self, q):
            super().constrain(q)
            q[-1] = max(q[-1], 0.030)

    stage = LoadedStage()
    color = "white" if task == "PlugCharger-v1" else "red"
    peg = box("obj_0", [0.22, -0.15, size[2] / 2], size, color)
    fixture = socket()
    center = RIM + 0.05 * Z
    rotation = np.column_stack((np.cross(axis, Z), Z, -axis))
    points = (fixture.points - RIM) @ rotation.T + center
    side = replace(fixture, points=points, centroid=center + 0.025 * axis,
                   bbox_min=points.min(0), bbox_max=points.max(0))
    engine = engine_for(stage, snapshot(peg, side))
    row = {"scene": task, "method": "rua_compliant_spiral"}
    trace = _run_native(engine, row, None, budget)
    assert trace.success and trace.steps == len(stage.actions) <= budget
    assert len(engine.perceiver.seen) == 1
    assert trace.insertion_depth_m == pytest.approx(depth, abs=0.0001)
    # Compare the leading end in the pickup frame with the released wrist.
    actions = np.asarray(stage.actions)
    grasp = actions[np.argmin(actions[:, 2]), :3]
    tip_offset = peg.centroid + 0.5 * max(size) * axis - grasp
    np.testing.assert_allclose(actions[-11, :3] + tip_offset, center + depth * axis, atol=0.0002)


@pytest.mark.parametrize("axis,roll_deg", [(X, 90), (Y, 15)])
def test_side_mating_checks_both_ik_poses_and_preserves_off_center_tip(monkeypatch, axis, roll_deg):
    class HoldingRod(Stage):
        def constrain(self, q):
            super().constrain(q)
            q[-1] = max(q[-1], 0.024)

    stage = HoldingRod()
    stage.q[:3], stage.q[-1] = PEG - 0.035 * X, 0.024
    peg = box("rod", PEG, [0.20, 0.024, 0.024])
    fixture = socket()
    rotation = np.column_stack((np.cross(axis, Z), Z, -axis))
    points = (fixture.points - RIM) @ rotation.T + RIM
    side = replace(fixture, points=points, bbox_min=points.min(0), bbox_max=points.max(0))
    engine = engine_for(stage, snapshot(peg, side))
    tcp = engine.chain.forward_kinematics(stage.q[:6])[0]
    tip_local = tcp.inv().apply(PEG + 0.100 * X)
    entry = RIM - 0.135 * axis
    lateral = np.cross(axis, -Z)
    checked = []
    solve = engine.chain.inverse_kinematics

    def limited_ik(target_pose, q_init=None, **kwargs):
        # The rim admits two mirror rolls. Only one also clears the standoff.
        approach = target_pose.R[:, 2]
        standoff = np.allclose(target_pose.p, entry - 0.045 * axis, atol=0.0002)
        at_rim = np.allclose(target_pose.p, entry, atol=0.0002)
        if (standoff and approach @ lateral <= 0) or (
            at_rim and not np.isclose(approach @ -Z, np.cos(np.deg2rad(roll_deg)))
        ):
            return np.zeros(6), 1., 1., False
        solution = solve(target_pose, q_init, **kwargs)
        if solution[-1] and not stage.actions:
            checked.append(target_pose)
        return solution

    monkeypatch.setattr(engine.chain, "inverse_kinematics", limited_ik)
    trace = engine.mate("rod", "fixture", insert_axis=axis, already_grasped=True, release_after=False)
    assert trace.success and trace.steps == len(stage.actions)
    pose = engine.chain.forward_kinematics(stage.q[:6])[0]
    np.testing.assert_allclose(pose.R[:, 0], axis, atol=0.001)
    np.testing.assert_allclose(pose.apply(tip_local), RIM + 0.032 * axis, atol=0.0002)
    for point in (entry - 0.045 * axis, entry):
        assert any(np.allclose(p.p, point, atol=0.0002) and np.allclose(p.R, pose.R, atol=0.001)
                   for p in checked)


def test_external_tip_tcp_can_insert_sideways_without_a_second_rotation():
    stage = Stage()
    stage.morphology = replace(
        stage.morphology, hand=replace(stage.morphology.hand, approach_axis=X),
    )
    fixture = socket()
    points = (fixture.points - RIM)[:, [2, 0, 1]] * [-1., 1., 1.] + RIM
    side = replace(fixture, points=points, bbox_min=points.min(0), bbox_max=points.max(0))
    engine = engine_for(stage, snapshot(side))
    trace = engine.mate(already_grasped=True, insert_axis=X, release_after=False)
    assert trace.success and trace.steps == len(stage.actions)
    np.testing.assert_allclose(stage.q[:3], RIM + 0.032 * X, atol=0.0001)
    np.testing.assert_allclose(stage.q[3:6], 0, atol=0.001)


def test_engine_push_upright_and_surface_use_measured_scene():
    stage = Stage()
    bar = box("slab", [0.35, 0.02, 0.02], [0.12, 0.025, 0.04])
    moved = box("other_id", [0.42, 0.02, 0.02], [0.12, 0.025, 0.04])
    standing = box("stood", [0.42, 0.02, 0.06], [0.04, 0.025, 0.12])
    engine = engine_for(stage, snapshot(bar), snapshot(moved), snapshot(moved), snapshot(standing))
    push = engine.push_object("blue", [0.42, 0.02], target_yaw=0)
    assert push.success and push.push_strokes == 1
    upright = engine.upright_object("long bar")
    assert upright.success and upright.reason == "upright_verified"
    surface = engine.trace_surface([0.30, 0.10], [0.06, 0.04], n_passes=2)
    assert surface.success and surface.push_strokes == 2
    assert push.steps + upright.steps + surface.steps == len(stage.actions)


@pytest.mark.parametrize("end_faces_only", [False, True])
def test_engine_calibrates_tool_at_grasp_and_reuses_it_in_dsl(end_faces_only):
    class ToolStage(Stage):
        def constrain(self, q):
            super().constrain(q)
            q[-1] = max(q[-1], 0.02)

    stage = ToolStage()
    tool = box("stick", [0.26, -0.1, 0.01], [0.16, 0.02, 0.02], "yellow")
    if not end_faces_only:
        points = np.mgrid[0.18:0.34:41j, -0.11:-0.09:2j, 0:0.02:2j].reshape(3, -1).T
        tool = replace(tool, points=points, normals=np.zeros_like(points))

    def puck(x):
        return box("puck", [x, 0.09, 0.02], [0.04, 0.04, 0.04], "red")

    engine = engine_for(stage, snapshot(tool, puck(0.55)), snapshot(puck(0.55)),
                        snapshot(puck(0.47)), snapshot(puck(0.47)), snapshot(puck(0.39)))
    trace = engine.use_tool("yellow", "red", [0.47, 0.09])
    assert trace.success and trace.steps == len(stage.actions)
    assert engine.runtime.ctx.active_grasp.close_width_m == pytest.approx(0.006)
    spec = engine.runtime.ctx.metadata["active_tool"]
    assert spec.tool_id == "stick"
    np.testing.assert_allclose(spec.T_tcp_to_tip.p, [0.12, 0., 0.], atol=0.002)
    stage.actions.clear()
    engine.runtime.ctx.metadata["targets"] = {"goal": [0.39, 0.09]}
    run_session(stage, engine.runtime, ['sense(mode=2)\npush("puck", "goal", mode_id=3)'])
    assert engine.runtime.history[-1]["strokes"] == 1
    path = np.asarray(stage.actions)
    assert np.allclose(path[:, -1], 0.02)
    assert np.min(path[:, 0]) < 0.32  # the tip extends 120 mm beyond the wrist


def test_lost_handle_and_unknown_push_target_never_report_completion():
    class SlippingDrawer(DrawerAndSocket):
        def constrain(self, q):
            super().constrain(q)
            if self.travel > 0.05:
                self.held = None
                q[-1] = 0.

    stage = SlippingDrawer()
    engine = engine_for(stage, stage.scene())
    engine.runtime.ctx.scene = stage.scene()
    pipeline = compile_pipeline('push("plug", "missing_goal")', stage, registry=engine.registry())
    with pytest.raises(LookupError, match="missing_goal"):
        pipeline.step(stage.observe())
    assert not stage.actions
    pipeline = compile_pipeline('articulate("handle")', stage, registry=engine.registry())
    with pytest.raises(RuntimeError, match="slip"):
        for _ in range(150):
            output = pipeline.step(stage.observe())
            stage.step(output.action)
    assert not pipeline.done and not engine.runtime.history[-1]["success"]
    assert 0.05 < stage.travel < 0.08


@pytest.mark.parametrize("source", [
    'articulate("handle", mode_id=1.5)',
    'mate("fixture", search_radius_mm=31)',
    'push("block", "goal", strokes=0)',
    'upright("bar", squeeze_mm=16)',
    'trace_surface("pad", passes=2.5)',
])
def test_reject_invalid_settings_before_first_tick(source):
    stage = Stage()
    with pytest.raises(ProgramError):
        compile_pipeline(source, stage, registry=manipulation_registry())
    assert not stage.actions


def test_push_reperceives_between_strokes():
    stage = Stage()
    goal = box("goal", [0.40, 0, 0.001], [0.02, 0.02, 0.002])
    vision = FixturePerceiver(*(
        snapshot(box("block", [x, 0, 0.03], [0.05, 0.04, 0.06]), goal)
        for x in (0.25, 0.34, 0.4)
    ))
    runtime = ManipulationRuntime(morphology=stage.morphology, perceiver=vision)
    run_session(stage, runtime, ['sense(mode=2)\npush("block", "goal", tol_mm=10)'])
    push = runtime.history[-1]
    assert push["op"] == "push" and push["success"] and push["strokes"] == 2
    assert len(vision.seen) >= 3 and np.all(np.diff(vision.seen[:3]) > 0)
    path = np.asarray(stage.actions)
    contact = path[path[:, 2] < 0.035]
    assert np.ptp(contact[:, 0]) > 0.15 and stage.q[2] > 0.06


def test_upright_turns_wrist_before_release():
    stage = Stage()
    fallen = box("bar", [0.3, 0, 0.015], [0.12, 0.03, 0.03])
    stood = box("bar", [0.3, 0, 0.06], [0.03, 0.03, 0.12])
    vision = FixturePerceiver(snapshot(fallen), snapshot(stood))
    runtime = ManipulationRuntime(morphology=stage.morphology, perceiver=vision)
    run_session(stage, runtime, ['sense(mode=2)\nupright("bar")'])
    path = np.asarray(stage.actions)
    held = path[path[:, 6] < 0.03]
    assert np.ptp(held[:, 4]) == pytest.approx(np.pi / 2, abs=0.02)
    assert np.max(held[:, 2]) > 0.10 and stage.q[-1] > 0.03
    assert runtime.history[-1]["success"]


def test_surface_contact_alternates_three_rows_then_withdraws():
    stage = Stage()
    pad = box("pad", [0.3, 0.1, 0.001], [0.06, 0.06, 0.002])
    runtime = ManipulationRuntime(morphology=stage.morphology)
    runtime.ctx.scene = snapshot(pad)
    run_session(stage, runtime, ['trace_surface("pad", span_mm=60, passes=3)'])
    path = np.asarray(stage.actions)
    for i, y in enumerate([0.07, 0.10, 0.13]):
        row = path[(path[:, 2] < 0) & (abs(path[:, 1] - y) < 0.001)]
        assert (row[-1, 0] - row[0, 0]) * (-1)**i > 0.055
    assert stage.q[2] > 0.04 and runtime.history[-1]["passes"] == 3


def test_local_event_replaces_a_running_policy_before_next_dispatch():
    stage = Stage()
    runtime = ManipulationRuntime(morphology=stage.morphology)
    runtime.ctx.scene = snapshot(box("pad", [0.3, 0, 0.001], [0.1, 0.1, 0.002]))
    program = """def on_event(event, state, params):
    if event["kind"] == "stop" and state["current"] == "trace_surface":
        hold(ticks=2)
trace_surface("pad")"""
    stops = []

    def monitor(obs):
        if not stops and obs.q[2] < 0.01:
            stops.append(obs.q)
            return {"kind": "stop"}

    result = run_session(stage, runtime, [program], monitor=monitor)
    replacement, = result["events"]
    assert replacement["local"] and replacement["event"]["step"] + 2 == result["steps"]
    np.testing.assert_array_equal(stage.actions[-2:], [stops[0], stops[0]])


def test_mate_rejects_gradual_aperture_collapse_below_70_percent():
    stage = Stage()
    hand = replace(stage.morphology.hand, min_aperture_m=0.00003)
    stage.morphology = replace(stage.morphology, hand=hand, metadata={"tendon_driven": True})
    stage.q[-1] = 0.028
    peg = box("peg", PEG, [0.028, 0.028, 0.080], "red")
    rim = socket()
    runtime = engine_for(stage, snapshot(peg, rim)).runtime
    runtime.ctx.scene = snapshot(peg, rim)
    rot = np.diag([1.0, -1.0, -1.0])
    runtime.ctx.active_grasp = GraspCandidate(
        Transform(PEG, rot), Transform(PEG + 0.08 * Z, rot), 0.05, 0.014,
        1.0, 1.0, 1.0, 1.0, "top_pinch", object_id=peg.object_id,
    )
    policy = manipulation_registry(runtime).bind("mate", stage, {"release": 1})
    collapsing = 0.028
    with pytest.raises(RuntimeError, match="slip"):
        for _ in range(120):
            obs = stage.observe()
            out = policy.step(obs, {"symbols": {"socket_id": "socket"}})
            stage.step(out.action)
            if runtime.ctx.phase == "touchdown":
                # Gradually narrow gap 2 mm/tick: must trigger slip at < 70%
                # (19.6 mm) rather than silently walking held_gap down to 4 mm.
                collapsing = max(0.012, collapsing - 0.002)
            stage.q[-1] = collapsing
            if out.done:
                break
    assert collapsing >= 0.015  # Caught well before reaching empty 4 mm pads.
