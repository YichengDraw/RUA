"""Analytical contact fixtures. Controllers see encoders and noisy RGB-D only."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from rua.hal.contract import CameraFrame, RobotCapabilities, RobotObservation
from rua.morphology.kinematics import KinematicChain
from rua.nonprehensile import (
    ExtrinsicUprightController,
    PlanarPushingController,
    ToolFrameAdapter,
    compute_push_contact_pose,
    extract_object_xy_yaw,
)
from rua.perception import ScenePerceiver
from rua.perception.pointcloud import segment_objects
from rua.types import (
    HandSpec,
    JointSpec,
    RobotMorphology,
    SceneSnapshot,
    ToolFrameSpec,
    Transform,
    rodrigues,
)

X, Y, Z = np.eye(3)
TABLE = 0.026


def _cloud(points):
    return segment_objects(points, cluster_radius=0.022)[0]


@pytest.mark.parametrize(
    "radius, bend",
    [(0.006, 0.0), (0.018, 0.0), (0.006, 0.07), (0.004, 0.018), (0.004, -0.018)],
)
def test_estimated_tool_in_rotated_tcp(radius, bend):
    rng = np.random.default_rng(135)
    angles = rng.uniform(-np.pi, np.pi, 1600)
    pts = np.column_stack(
        (
            np.linspace(-0.04, 0.24, len(angles)),
            radius * np.sin(angles),
            radius * np.cos(angles),
        )
    )
    if bend:
        angles = angles[:500]
        pts = np.vstack(
            (
                pts,
                np.column_stack(
                    (
                        0.24 + radius * np.sin(angles),
                        np.linspace(0, bend, len(angles)),
                        radius * np.cos(angles),
                    )
                ),
            )
        )
    R = rodrigues([1, 2, 3], 2.8)
    tcp = Transform([0.28, -0.1, 0.2], rodrigues([1, 0, 1], 1.3))
    obj = _cloud(tcp.apply(pts @ R.T + rng.normal(0, 0.0006, pts.shape)))
    spec = ToolFrameAdapter.estimate_from_object(obj, tcp)
    tip = spec.T_tcp_to_tip
    assert spec.shaft_axis_tcp @ R[:, 0] > 0.999
    assert spec.tip_radius_m == pytest.approx(radius, abs=0.003)
    assert np.linalg.norm(tip.p - R @ [0.24, bend, 0]) < 0.005
    assert np.linalg.norm(tip.p - spec.hook_offset_tcp - R[:, 0] * 0.24) < 0.005
    if bend:
        np.testing.assert_allclose(spec.hook_offset_tcp, R[:, 1] * bend, atol=0.004)
        assert abs(spec.hook_offset_tcp @ spec.shaft_axis_tcp) < 1e-10
    else:
        np.testing.assert_array_equal(spec.hook_offset_tcp, np.zeros(3))
    assert np.linalg.det(tip.R) == pytest.approx(1)
    moved = Transform([-0.12, 0.2, 0.5], rodrigues(Y, -0.3))
    moved_tip = ToolFrameAdapter.tcp_to_tip(moved, spec)
    recovered = ToolFrameAdapter.tip_to_tcp(moved_tip, spec)
    np.testing.assert_allclose(
        recovered.as_matrix(), moved.as_matrix(), atol=1e-10, rtol=0
    )


def test_isolated_depth_outlier_does_not_turn_a_rod_into_a_hook():
    rod = _cloud(_box([0.21, 0.02, 0.02], 0.005) + 0.06 * X)
    points = np.vstack([rod.points, [0.165, 0.034, 0.0]])
    spec = ToolFrameAdapter.estimate_from_object(replace(rod, points=points), Transform.identity())
    np.testing.assert_array_equal(spec.hook_offset_tcp, np.zeros(3))


@pytest.mark.parametrize("mode, sign", [("push", 1), ("pull", -1), ("tool_pull", -1)])
def test_push_line_corrective_moment_and_far_side(mode, sign):
    a, b, length = compute_push_contact_pose(
        [0, 0],
        0,
        [0.075, 0.05],
        [sign * 0.09, 0],
        mode=mode,
        target_yaw=1.0,
        table_z_m=TABLE,
        obj_height_m=0.04,
    )
    np.testing.assert_allclose(a.p, [-sign * 0.11, -sign * 0.0225, TABLE + 0.02])
    np.testing.assert_allclose(b.p - a.p, [sign * 0.105, 0, 0])
    assert np.cross(a.p, b.p - a.p)[2] > 0
    assert length == pytest.approx(np.linalg.norm(a.p - b.p))


def test_poke_standoff_and_follow_through_are_relative_to_first_contact():
    start, end, length = compute_push_contact_pose(
        [0, 0], 0, [0.02, 0.02], [0.14, 0], mode="poke", pusher_radius_m=0.01
    )
    assert start.p[0] == pytest.approx(-0.03 - 0.010)
    assert end.p[0] == pytest.approx(-0.03 + 0.14 + 0.020)
    assert length == pytest.approx(0.17)


def _box(dimensions, spacing=0.002):
    """Points on the visible and hidden faces for depth-buffer projection."""
    grids = [np.linspace(-d / 2, d / 2, int(d / spacing) + 1) for d in dimensions]
    faces = []
    for k in range(3):
        axes = grids.copy()
        axes[k] = grids[k][[0, -1]]
        faces.append(np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 3))
    return np.vstack(faces)


def _camera(points, tick, *, side=False):
    # Project surface samples to a pinhole imager and keep the nearest return.
    if side:
        camera = Transform([0.35, -0.62, TABLE + 0.08], np.column_stack((X, -Z, Y)))
    else:
        camera = Transform([0.35, 0, TABLE + 0.78], np.column_stack((X, -Y, -Z)))
    K = np.array([[240, 0, 108], [0, 240, 48], [0, 0, 1.0]])
    depth = np.full((96, 216), np.inf)
    if not side:
        depth[::3, ::3] = 0.78  # Sparse table returns suffice to fit the support plane.
    uvw = camera.inv().apply(points) @ K.T
    u, v = np.rint(uvw[:, :2] / uvw[:, 2:]).astype(int).T
    np.minimum.at(depth, (v, u), uvw[:, 2])
    rgb = np.full((*depth.shape, 3), 130, dtype=np.uint8)
    rgb[depth < 0.775] = [235, 34, 28]
    depth += np.random.default_rng(tick).normal(0, 0.0004, depth.shape)
    depth[~np.isfinite(depth)] = 0
    return CameraFrame(
        "side" if side else "top",
        rgb,
        depth.astype(np.float32),
        K,
        camera.as_matrix(),
        timestamp_ns=tick,
    )


class _Arm:
    """Cartesian slides with optional yaw/pitch wrist and coupled jaws."""

    def __init__(self, *, wrist=False, stick=False, reach=0.8, tool=None):
        home = Transform.identity()
        axes = (X, Y, Z, Z, Y) if wrist else (X, Y, Z)
        joints = tuple(
            JointSpec(
                str(i),
                "prismatic" if i < 3 else "revolute",
                axis,
                home,
                -3.0,
                reach if i == 0 else 3.0,
                i,
            )
            for i, axis in enumerate(axes)
        )
        hand = HandSpec(
            "stick" if stick else "parallel_jaw",
            np.zeros(3),
            -Z,
            -Y,
            0.0 if stick else 0.08,
            0.0,
            0.04,
            0.02,
        )
        self.robot = RobotMorphology("slides", home, joints, hand)
        self.chain = KinematicChain(self.robot)
        self.tool = tool
        self.q = np.zeros(len(joints) + int(not stick))
        self.q[:3] = [0.18, 0, TABLE + 0.16]
        if not stick:
            self.q[-1] = 0.022 if tool else 0.08
        self.capabilities = RobotCapabilities(
            len(self.q),
            1,
            ("joint_pos",),
            True,
            False,
            False,
            gripper_width_index=None if stick else len(joints),
        )
        self.commands, self.tips = [], []
        self.frames = 0

    def tip(self):
        tcp = self.chain.forward_kinematics(self.q[: self.chain.dof])[0]
        return tcp if self.tool is None else tcp @ self.tool.T_tcp_to_tip

    def cameras(self):
        return ()

    def _observation(self, cameras=()):
        width = None if self.capabilities.gripper_width_index is None else self.q[-1:]
        return RobotObservation(
            len(self.commands),
            self.q,
            np.zeros_like(self.q),
            gripper_width_m=width,
            cameras=cameras,
        )

    def observe(self):
        self.frames += 1
        return self._observation(self.cameras())

    def contact(self, before, after):
        pass

    def step(self, action, *, mode="joint_pos"):
        assert mode == "joint_pos" and action.shape == self.q.shape
        before = self.tip()
        self.commands.append(action.copy())
        self.q = action.copy()
        self.contact(before, self.tip())
        self.tips.append(self.tip().p)
        # Fast encoder updates omit images. Only observe() acquires RGB-D.
        return self._observation()

    def reset(self, *, seed=None):
        self.__init__()
        return self.observe()

    def close(self):
        pass


class _Planar(_Arm):
    """Unilateral disk-to-box/disk contact, friction loss and planar moment."""

    def __init__(self, *, tool=None, reach=0.8):
        super().__init__(wrist=tool is not None, tool=tool, reach=reach)
        self.xy = np.array([0.565, 0.0]) if tool else np.array([0.225, 0.015])
        self.yaw = 0.0 if tool else -0.08
        self.size = (
            np.array([0.056, 0.056, 0.03]) if tool else np.array([0.15, 0.096, 0.036])
        )
        points = _box(self.size)
        self.points = (
            points[np.linalg.norm(points[:, :2], axis=1) <= 0.028] if tool else points
        )

    def cameras(self):
        pts = (
            self.points @ rodrigues(Z, self.yaw).T
            + np.r_[self.xy, TABLE + self.size[2] / 2]
        )
        return (_camera(pts, len(self.commands)),)

    def contact(self, before, after):
        if after.p[2] > TABLE + self.size[2] or after.p[2] < TABLE:
            return
        rel = after.p[:2] - self.xy
        delta = after.p[:2] - before.p[:2]
        if rel @ delta >= 0:
            return
        if self.tool:
            gap = np.linalg.norm(rel) - 0.028 - self.tool.tip_radius_m
        else:
            local = rel @ rodrigues(Z, self.yaw)[:2, :2]
            gap = (
                np.linalg.norm(np.maximum(np.abs(local) - self.size[:2] / 2, 0)) - 0.02
            )
        if gap <= 0:
            shift = 0.82 * delta
            self.xy += shift
            torque = rel[0] * shift[1] - rel[1] * shift[0]
            self.yaw += torque / (self.size[:2] @ self.size[:2] / 6)


def test_closed_loop_oversize_slab_translation_and_yaw():
    hal = _Planar()
    assert min(hal.size[:2]) > hal.robot.hand.max_aperture_m
    goal = np.array([0.455, 0.015])
    trace = PlanarPushingController(hal.robot).push_to_goal(
        hal,
        ScenePerceiver(),
        "red block",
        goal,
        target_yaw=0.48,
        yaw_tol_rad=0.12,
        pos_tol_m=0.015,
    )
    assert trace.success, trace
    assert 1 < trace.push_strokes <= 6 and hal.frames == trace.push_strokes + 1
    assert trace.steps == len(hal.commands) <= 240
    assert np.linalg.norm(hal.xy - goal) < 0.016
    assert abs(hal.yaw - 0.48) < 0.13
    assert trace.final_yaw_error_rad < 0.12
    assert max(q[-1] for q in hal.commands) == 0
    assert hal.tips[-1][2] > TABLE + hal.size[2] + 0.04


@pytest.mark.parametrize("stroke,limit", [(0.09, 8), (0.24, 2)])
def test_hook_reaches_past_joint_limit_to_pull_puck(stroke, limit):
    tool = ToolFrameSpec(
        "hook", Transform([0.24, 0, 0.055], rodrigues(Y, 0.4)), 0.009, X, 0.055 * Z
    )
    hal = _Planar(tool=tool, reach=0.45)
    hal.q[3] = 0.4
    assert hal.xy[0] > hal.chain.upper[0]
    goal = np.array([0.36, 0.0])
    trace = PlanarPushingController(hal.chain).push_to_goal(
        hal,
        ScenePerceiver(),
        lambda scene: scene.objects[0],
        goal,
        tool_spec=tool,
        mode="tool_pull",
        pos_tol_m=0.012,
        stroke_m=stroke,
        max_strokes=limit,
    )
    assert trace.success and trace.mode == "tool_pull", trace
    assert 1 <= trace.push_strokes <= limit
    assert np.linalg.norm(hal.xy - goal) < 0.013
    assert max(q[0] for q in hal.commands) <= 0.45
    assert max(tip[0] for tip in hal.tips) > 0.60
    assert all(q[-1] == 0.022 for q in hal.commands)


def test_short_hook_would_drag_shaft_through_object():
    tool = ToolFrameSpec(
        "short", Transform([0.24, 0, 0.008], np.eye(3)), 0.009, X, 0.008 * Z
    )
    hal = _Planar(tool=tool, reach=0.45)
    trace = PlanarPushingController(hal.robot).push_to_goal(
        hal,
        ScenePerceiver(),
        "obj_0",
        [0.36, 0.0],
        tool_spec=tool,
        mode="pull",
    )
    assert not trace.success and trace.reason == "hook_too_shallow"
    assert not hal.commands


def test_single_blind_stroke_skips_reobservation():
    hal = _Planar()
    trace = PlanarPushingController(hal.robot).push_to_goal(
        hal,
        ScenePerceiver(),
        "obj_0",
        [0.46, 0.015],
        closed_loop=False,
    )
    assert not trace.success and trace.reason == "open_loop_unverified"
    assert hal.frames == trace.push_strokes == 1
    assert 0.26 < hal.xy[0] < 0.34
    assert hal.tips[-1][2] > TABLE + hal.size[2]


def test_rejected_stroke_does_not_start_descent():
    hal = _Planar()
    controller = PlanarPushingController(hal.robot)
    trace = controller.push_to_goal(
        hal, ScenePerceiver(), "obj_0", [0.45, 0.0], max_steps=5
    )
    assert not trace.success and trace.steps == 0 and trace.reason == "step_budget"
    missing = controller.push_to_goal(
        hal, ScenePerceiver(), lambda scene: None, [0.45, 0.0]
    )
    assert not missing.success and missing.reason == "object_not_found"
    assert not hal.commands


def test_interleaved_hal_channels_preserve_arm_and_jaw():
    class JawFirst(_Planar):
        def __init__(self):
            super().__init__()
            self.capabilities = replace(self.capabilities, gripper_width_index=0)

        def _observation(self, cameras=()):
            obs = super()._observation(cameras)
            return replace(obs, q=np.roll(obs.q, 1))

        def step(self, action, *, mode="joint_pos"):
            assert action[0] == 0
            return super().step(np.roll(action, -1), mode=mode)

    hal = JawFirst()
    ctrl = PlanarPushingController(hal.chain, hal.robot)
    trace = ctrl.push_to_goal(hal, ScenePerceiver(), "obj_0", [0.31, 0.015])
    assert trace.success and trace.push_strokes == 1
    assert np.linalg.norm(hal.xy - [0.31, 0.015]) < 0.035


class _Surface(_Arm):
    def __init__(self):
        super().__init__(stick=True)
        self.contact_points = []

    def contact(self, before, after):
        # A slight unmodelled slope rules out replaying a constant Z command.
        floor = TABLE + 0.022 * (after.p[0] - 0.24)
        if after.p[2] <= floor:
            self.q[2] = floor
            self.contact_points.append((after.p[0], after.p[1], floor - after.p[2]))


def test_stick_guarded_zigzag_tracks_normal_residual():
    hal = _Surface()
    stick = ToolFrameAdapter.from_stick_morphology(hal.robot)
    np.testing.assert_array_equal(stick.T_tcp_to_tip.as_matrix(), np.eye(4))
    assert stick.tip_radius_m == 0.015
    trace = PlanarPushingController(hal.robot).trace_surface(
        hal,
        [0.30, 0.0],
        [0.12, 0.08],
        surface_z_m=TABLE,
        tool_spec=stick,
    )
    assert trace.success and trace.push_strokes == 3, trace
    assert trace.steps == len(hal.commands) <= 200
    points = np.array(hal.contact_points)
    for i, y in enumerate([-0.04, 0.0, 0.04]):
        xs = points[np.abs(points[:, 1] - y) < 0.0001, 0]
        assert len(xs) >= 24 and np.ptp(xs) > 0.119
        assert np.all(np.diff(xs) * (-1) ** i >= -1e-5)
    np.testing.assert_allclose(points[3:, 2], 0.004, atol=0.0005)
    assert hal.tips[-1][2] > TABLE + 0.045


def test_no_surface_does_not_report_success():
    hal = _Arm(stick=True)
    trace = PlanarPushingController(hal.robot).trace_surface(
        hal,
        [0.30, 0.0],
        [0.12, 0.08],
        surface_z_m=TABLE,
    )
    assert not trace.success and trace.reason == "touchdown_not_detected"
    assert trace.push_strokes == 0
    assert hal.tips[-1][2] > TABLE + 0.045


class _Peg(_Arm):
    """Rigid relative grasp while jaws are in contact. Release preserves rotation."""

    length = 0.16
    diameter = 0.032

    def __init__(self, *, slips=False):
        super().__init__(wrist=True)
        self.peg = Transform(
            [0.36, 0.01, TABLE + self.diameter / 2], rodrigues(Z, 0.32)
        )
        self.held = None
        self.slips = slips
        self.local_points = _box([self.length, self.diameter, self.diameter])
        self.bottom_heights = []
        self.release_pose = None

    def cameras(self):
        points = self.peg.apply(self.local_points)
        return tuple(_camera(points, len(self.commands), side=s) for s in (False, True))

    def contact(self, before, after):
        if self.q[-1] > self.diameter:
            if self.held is not None:
                self.release_pose = after
                self.held = None
            return
        if self.held is None:
            if np.linalg.norm(self.peg.p - after.p) > 0.008:
                return
            assert abs(self.peg.R[:, 0] @ after.R[:, 1]) < 0.05
            assert after.R[2, 2] < -0.99
            self.held = after.inv() @ self.peg
        self.q[-1] = self.diameter
        if not self.slips:
            self.peg = after @ self.held
            self.bottom_heights.append(
                float(self.peg.apply(self.local_points)[:, 2].min())
            )


@pytest.mark.parametrize("slips", [False, True])
def test_uprighting_reobserves_peg_after_release(slips):
    hal = _Peg(slips=slips)
    trace = ExtrinsicUprightController(hal.robot).upright(
        hal, ScenePerceiver(), "red peg"
    )
    assert hal.frames == 2 and 0 < trace.steps == len(hal.commands) <= 180, trace
    assert hal.release_pose is not None and hal.held is None
    assert hal.q[-1] > hal.diameter + 0.015
    if slips:
        assert not trace.success and trace.reason == "upright_unconfirmed"
        return
    assert trace.success and trace.mode == "upright", trace
    angle = math.acos(abs(hal.peg.R[2, 0]))
    assert angle < math.radians(5)
    assert min(hal.bottom_heights) >= TABLE - 0.001
    assert hal.bottom_heights[-1] == pytest.approx(TABLE + 0.003, abs=0.004)
    assert hal.release_pose.p[2] == pytest.approx(
        TABLE + 0.5 * hal.length + 0.003, abs=0.004
    )
    assert np.linalg.norm(hal.tip().p[:2] - hal.peg.p[:2]) > 0.07
    assert trace.final_error_m < 0.006


def test_planar_footprint_ignores_vertical_major_axis():
    points = _box([0.12, 0.05, 0.18], spacing=0.008) @ rodrigues(Z, 0.37).T + [
        0.24,
        0.04,
        0.09,
    ]
    xy, yaw, half = extract_object_xy_yaw(_cloud(points))
    np.testing.assert_allclose(xy, [0.24, 0.04], atol=1e-6)
    assert yaw == pytest.approx(0.37)
    np.testing.assert_allclose(half, [0.06, 0.025], atol=1e-6)


def _scene(*objects):
    return SceneSnapshot(
        0,
        TABLE,
        Z,
        tuple(objects),
        np.empty((0, 3)),
        np.vstack([o.points for o in objects]),
    )


class _TwoTone:
    def __init__(self, arm):
        self.arm = arm

    def perceive(self, *args, **kwargs):
        arm = self.arm
        # A 20 mm gap in depth returns at the colour boundary.
        span = arm.length / 2 - 0.01
        points = _box([span, arm.diameter, arm.diameter], spacing=0.005)
        parts = []
        for sign, color in ((1, "blue"), (-1, "red")):
            xyz = arm.peg.apply(points + sign * (0.01 + span / 2) * X)
            parts.append(replace(_cloud(xyz), object_id=color, color_name=color))
        return _scene(*parts)


@pytest.mark.parametrize("yaw", [-1.18, -0.03, 0.83, 2.46])
def test_fast_upright_keeps_compensation_and_timing_across_grasp_angles(yaw):
    hal = _Peg()
    hal.peg = Transform(hal.peg.p, rodrigues(Z, yaw))
    trace = ExtrinsicUprightController(hal.robot).upright(
        hal, _TwoTone(hal), "red", max_steps=50
    )
    assert trace.success and trace.steps <= 45, trace
    assert math.degrees(trace.final_yaw_error_rad) == pytest.approx(3, abs=0.1)
    assert hal.release_pose.p[2] == pytest.approx(TABLE + hal.length / 2 + 0.002, abs=0.0002)
    np.testing.assert_allclose(hal.tip().p - hal.release_pose.p, 0.08 * Z, atol=0.0002)


def test_fast_upright_waits_for_wrist_and_rechecks_partial_peg():
    class BrakingWrist(_Peg):
        loaded_holds = 0

        def _observation(self, cameras=()):
            obs = super()._observation(cameras)
            if (self.held is not None and abs(self.peg.R[2, 0]) > 0.99
                    and self.q[2] <= TABLE + self.length / 2 + 0.0022):
                self.loaded_holds += 1
                if self.loaded_holds < 5:
                    return replace(obs, dq=np.ones_like(obs.dq))
            return obs

    class PartialView(_TwoTone):
        frames = 0

        def perceive(self, *args, **kwargs):
            self.frames += 1
            scene = super().perceive(*args, **kwargs)
            if self.frames == 2:
                return _scene(scene.by_id("red"))
            return scene

    hal = BrakingWrist()
    views = PartialView(hal)
    trace = ExtrinsicUprightController(hal.robot).upright(hal, views, "red", max_steps=50)
    assert trace.success and trace.steps <= 50
    assert hal.loaded_holds >= 5 and views.frames == 3
    assert hal.release_pose is not None and hal.held is None


def test_two_tone_peg_is_lifted_flat_before_turn_and_lowered_before_release():
    class LongPeg(_Peg):
        length, diameter = 0.24, 0.05

        def contact(self, before, after):
            super().contact(before, after)
            if self.held is not None:
                carried.append((self.peg.p.copy(), abs(self.peg.R[2, 0])))

    carried = []
    hal = LongPeg()
    trace = ExtrinsicUprightController(hal.robot).upright(
        hal, _TwoTone(hal), "blue", max_steps=50
    )
    assert trace.success and 0 < trace.steps <= 42, trace
    assert trace.initial_error_m == pytest.approx(hal.length / 2, abs=0.001)
    high = TABLE + hal.length / 2 + 0.06
    first_turn = next(i for i, (_, sine) in enumerate(carried) if sine > 0.001)
    assert carried[first_turn - 1][0][2] == pytest.approx(high, abs=0.001)
    for p, sine in carried:
        np.testing.assert_allclose(p[:2], [0.36, 0.01], atol=0.001)
        if 0.001 < sine < math.sin(math.radians(93)) - 0.001:
            assert p[2] == pytest.approx(high, abs=0.001)
    release_z = TABLE + hal.length / 2 + 0.002
    assert hal.release_pose.p[2] == pytest.approx(release_z, abs=0.0002)
    assert hal.release_pose.R[2, 2] == pytest.approx(math.sin(math.radians(3)), abs=0.001)
    assert trace.final_yaw_error_rad < math.radians(5)
    commands = np.array(hal.commands)
    assert commands[:, -1].min() == pytest.approx(hal.diameter - 0.018, abs=0.0002)
    opening = np.flatnonzero(np.diff(commands[:, -1]) > 0)
    assert len(opening) == 4
    # Arrival at the table, two loaded holds, then a gradual release.
    stop = opening[0]
    np.testing.assert_allclose(commands[stop - 2 : stop + 1, 2], release_z, atol=0.0002)
    np.testing.assert_allclose(np.diff(commands[stop - 2 : stop + 1], axis=0), 0)
    # Unload gently at both ends, then let the open pads clear before retreat.
    increments = np.diff(commands[stop : stop + 5, -1])
    assert increments[0] < increments[1] and increments[-1] < increments[-2]
    np.testing.assert_allclose(np.diff(commands[stop : stop + 6, :-1], axis=0), 0)
    assert commands[stop + 5, -1] == pytest.approx(commands[:, -1].max())
    np.testing.assert_allclose(np.diff(commands[-4:], axis=0), 0)
    retreat = np.array(hal.tips[stop + 5:])
    np.testing.assert_allclose(retreat[:, :2] - hal.release_pose.p[:2], 0, atol=0.0002)
    assert np.min(np.diff(retreat[:, 2])) >= -1e-6
    assert hal.tip().p[2] == pytest.approx(release_z + 0.08, abs=0.001)


@pytest.mark.parametrize("tilt_deg,accepted", [(17.5, True), (22.0, False)])
def test_final_tilt_uses_both_colours_after_withdrawal(tilt_deg, accepted):
    hal = _Peg()

    class SettledView(_TwoTone):
        def perceive(self, *args, **kwargs):
            if hal.release_pose is not None:
                # Specify the final observed tilt independently of the wrist setpoint.
                hal.peg = Transform(hal.peg.p, rodrigues(Y, math.radians(tilt_deg - 90)))
            return super().perceive(*args, **kwargs)

    trace = ExtrinsicUprightController(hal.robot).upright(
        hal, SettledView(hal), "red", max_steps=50
    )
    assert trace.success is accepted, trace
    assert math.degrees(trace.final_yaw_error_rad) == pytest.approx(tilt_deg, abs=0.1)
    assert trace.final_error_m == pytest.approx(
        0.5 * hal.length * math.sin(math.radians(tilt_deg)), abs=0.001
    )


@pytest.mark.parametrize(
    "separation,angle,width", [(0.035, 0, 0.032), (0.01, 0.65, 0.032), (0.01, 0, 0.012)]
)
def test_peg_does_not_merge_unrelated_neighbours(separation, angle, width):
    from rua.nonprehensile.upright import _merge_segments

    bar = _cloud(_box([0.10, 0.032, 0.032], 0.006))
    axis = rodrigues(Z, angle)
    pts = (_box([0.10, width, width], 0.005) + 0.05 * X) @ axis.T + (
        0.05 + separation
    ) * X
    other = replace(_cloud(pts), object_id="other")
    assert _merge_segments(_scene(bar, other), bar) is bar


@pytest.mark.parametrize("allow_retreat", [True, False])
def test_all_peg_branches_are_checked_before_moving(allow_retreat):
    hal = _Peg()
    attempted = set()
    axis = hal.peg.R[:, 0].copy()
    solve = hal.chain.inverse_kinematics

    def limited(pose, seed, **kwargs):
        assert not hal.commands
        if (
            abs(pose.R[2, 2] - math.sin(math.radians(3))) < 0.001
            and pose.p[2] > TABLE + 0.5 * hal.length + 0.07
        ):
            branch = (pose.R[:, 2] @ axis > 0, pose.R[:, 1] @ np.cross(axis, Z) > 0)
            attempted.add(branch)
            if not allow_retreat or branch != (False, True):
                return seed, 1.0, 1.0, False
        return solve(pose, seed, **kwargs)

    hal.chain.inverse_kinematics = limited
    trace = ExtrinsicUprightController(hal.chain).upright(
        hal, _TwoTone(hal), "red", max_steps=50
    )
    if allow_retreat:
        assert trace.success and hal.release_pose.R[:, 2] @ axis < -0.99, trace
    else:
        assert trace.reason == "unreachable_waypoint" and not hal.commands, trace
    assert len(attempted) == 4


@pytest.mark.parametrize("mode,sign", [("push", 1), ("pull", -1)])
def test_short_budget_includes_two_complete_cube_strokes(mode, sign):
    hal = _Planar()
    hal.xy = np.array([0.35, 0.0])
    hal.yaw = 0.0
    hal.size = np.full(3, 0.04)
    hal.points = _box(hal.size)
    goal = hal.xy + [sign * 0.20, 0.0]
    trace = PlanarPushingController(hal.robot).push_to_goal(
        hal, ScenePerceiver(), "red", goal, mode=mode, stroke_m=0.145, max_steps=50
    )
    assert trace.success and trace.push_strokes == 2 and trace.steps < 50, trace
    assert np.linalg.norm(hal.xy - goal) < 0.035
    assert hal.tip().p[2] > TABLE + 0.04


@pytest.mark.parametrize("mode,sign", [("push", 1), ("pull", -1)])
def test_cube_reacquired_after_colour_loss_only_with_previous_sighting(mode, sign):
    hal = _Planar()
    hal.xy, hal.yaw = np.array([0.35, 0.0]), 0.0
    hal.size = np.full(3, 0.04)
    hal.points = _box(hal.size)
    goal = hal.xy + [sign * 0.20, 0.0]
    cube = _cloud(_box(hal.size, 0.005) + [*hal.xy, TABLE + 0.02])
    seen = []

    class CubeViews:
        def perceive(self, *args, **kwargs):
            shifted = cube.points + np.r_[hal.xy - cube.centroid[:2], 0.0]
            color = "blue" if not seen else "gray"
            seen.append(color)
            return _scene(replace(_cloud(shifted), color_name=color))

    def blue(scene):
        if scene.objects[0].color_name != "blue":
            raise LookupError("occluded")
        return scene.objects[0]

    ctrl = PlanarPushingController(hal.robot)
    trace = ctrl.push_to_goal(
        hal, CubeViews(), blue, goal, mode=mode, stroke_m=0.145, max_steps=50
    )
    assert trace.success and trace.push_strokes == 2, trace
    assert seen == ["blue", "gray", "gray"]
    missing = ctrl.push_to_goal(hal, CubeViews(), blue, goal, mode=mode, max_steps=50)
    assert missing.reason == "object_not_found" and missing.steps == 0


def test_reacquisition_prefers_nearest_block_and_rejects_pad_wrist_and_distant_objects():
    from rua.nonprehensile.pushing import _nearest_compact_object

    def block(x, z, height=0.04):
        return _cloud(_box([0.04, 0.04, height], 0.005) + [x, 0.0, TABLE + z])

    previous = block(0.3, 0.02)
    near = block(0.37, 0.02)
    clutter = (block(0.3, 0.003, 0.005), block(0.31, 0.14), block(0.55, 0.02))
    assert _nearest_compact_object(_scene(*clutter), previous, 0.145) is None
    scene = _scene(*clutter, block(0.41, 0.02), near)
    assert _nearest_compact_object(scene, previous, 0.145) is near


def test_one_poke_fits_remaining_budget_after_pickup():
    from benchmarks.gauntlet7_nonprehensile import _run_native

    tool = ToolFrameSpec("rod", Transform(0.13 * X, np.eye(3)), 0.010, X)
    hal = _Planar(tool=tool)
    hal.xy = np.array([0.36, 0.0])
    goal = hal.xy + [0.14, 0.0]

    def after_pickup(tool_query, object_query, target, *, max_steps, **kwargs):
        return PlanarPushingController(hal.chain).push_to_goal(
            hal, ScenePerceiver(), object_query, target,
            tool_spec=tool, max_steps=max_steps - 18, **kwargs,
        )

    engine = SimpleNamespace(use_tool=after_pickup)
    trace = _run_native(engine, {"scene": "PokeCube-v1"}, goal, 300)
    assert trace.success and trace.push_strokes == 1, trace
    assert 18 + trace.steps <= 50
    assert np.linalg.norm(hal.xy - goal) < 0.025
    assert hal.tip().p[2] > TABLE + hal.size[2]


@pytest.mark.parametrize("shaded", [False, True])
def test_poke_correction_uses_new_gap_and_reserves_withdrawal(shaded):
    tool = ToolFrameSpec("rod", Transform(0.14 * X, np.eye(3)), 0.01, X)
    hal = _Arm(wrist=True, tool=tool)
    block = _box([0.04] * 3, 0.005)
    views = iter(
        _scene(replace(_cloud(block + [x, 0, TABLE + 0.02]),
                       object_id="shaded" if shaded and i else "red"))
        for i, x in enumerate((0.40, 0.455, 0.50))
    )
    trace = PlanarPushingController(hal.robot).push_to_goal(
        hal, SimpleNamespace(perceive=lambda *a, **kw: next(views)),
        lambda scene: scene.by_id("red"), [0.5, 0],
        mode="poke", stroke_m=np.inf, max_strokes=2, tool_spec=tool, max_steps=32,
    )
    assert trace.success and trace.push_strokes == 2 and trace.steps <= 32, trace
    tips = np.array(hal.tips)
    contact = tips[:, 2] < TABLE + 0.04
    starts = np.flatnonzero(np.diff(contact.astype(int)) == 1) + 1
    ends = np.flatnonzero(np.diff(contact.astype(int)) == -1)
    np.testing.assert_allclose(tips[ends, 0] - tips[starts, 0], [0.142, 0.075], atol=0.001)
    assert tips[-1, 2] > TABLE + 0.04


def test_poke_removes_measured_tail_and_grasp_returns_but_keeps_low_post():
    from rua.nonprehensile.pushing import _Motion, _stroke_obstacles

    hal = _Arm(wrist=True)
    grasp = hal.tip()
    rod = _cloud(grasp.apply(_box([0.24, 0.05, 0.05], 0.005) + 0.060 * X))
    tool = ToolFrameAdapter.estimate_from_object(rod, grasp)
    motion = _Motion(PlanarPushingController(hal.robot), hal, 32, tool)
    cube = _cloud(_box([0.04] * 3, 0.005) + [0.41, 0, TABLE + 0.02])
    split_tail = replace(rod, object_id="tail", points=rod.points[rod.points[:, 0] < grasp.p[0]])
    post = np.array([0.29, 0.0, TABLE + 0.025])
    returns = np.vstack([rod.points, grasp.p + 0.044 * Y + 0.040 * Z, post])
    scene = replace(_scene(cube, split_tail), obstacle_points=returns)
    kept = _stroke_obstacles(scene, cube, motion.tip, tool, tool.tip_radius_m, "poke")
    np.testing.assert_allclose(kept, post[None])
    seen = []

    def perceive(obs, *, capsules_world, wrist_pose):
        seen.extend(capsules_world)
        return scene

    motion.locate(SimpleNamespace(perceive=perceive), cube.object_id)
    np.testing.assert_allclose(seen[-1][0], grasp.p - 0.060 * X, atol=0.001)


def test_tool_pose_fallback_is_continuous_through_contact_and_withdrawal():
    tool = ToolFrameSpec(
        "hook", Transform([0.19, 0, 0.06], np.eye(3)), 0.009, X, 0.06 * Z
    )
    hal = _Planar(tool=tool, reach=0.8)
    hal.q[3] = 0.3
    solve = hal.chain.inverse_kinematics
    rejected = []

    def limited(pose, seed, **kwargs):
        # The nominal orientation fails late, near the end of the sweep.
        if pose.p[2] < TABLE + 0.08 and abs(pose.R[1, 0]) < 0.30 and pose.p[0] < 0.36:
            assert not hal.commands
            rejected.append(pose)
            return seed, 1.0, 1.0, False
        return solve(pose, seed, **kwargs)

    hal.chain.inverse_kinematics = limited
    trace = PlanarPushingController(hal.chain).push_to_goal(
        hal,
        ScenePerceiver(),
        "red",
        [0.48, 0.0],
        mode="tool_pull",
        tool_spec=tool,
        max_steps=50,
        max_strokes=1,
    )
    assert rejected and trace.steps > 0, trace
    nominal = math.atan2(rejected[0].R[1, 0], rejected[0].R[0, 0])
    assert abs(hal.commands[-1][3] - nominal) == pytest.approx(
        math.radians(20), abs=0.002
    )
    assert hal.tip().p[2] > TABLE + hal.size[2]


def test_short_flat_hook_clears_cube_while_reaching_over_near_face():
    from rua.nonprehensile.pushing import _Motion, _stroke

    bend = 0.075 * Y
    tool = ToolFrameSpec("hook", Transform(0.15 * X + bend, np.eye(3)), 0.035, X, bend)
    hal = _Arm(tool=tool)
    motion = _Motion(PlanarPushingController(hal.robot), hal, 100, tool)
    cube = _cloud(_box([0.04, 0.04, 0.04], 0.005) + [0.42, 0.0, TABLE + 0.02])
    start = Transform([0.49, 0.0, TABLE + 0.02], np.eye(3))
    end = Transform([0.30, 0.0, TABLE + 0.02], np.eye(3))
    path = list(_stroke(motion, _scene(cube), cube, start, end, tool.tip_radius_m))
    contact = min(path, key=lambda t: t.p[2])
    assert 0 < contact.p[1] < 0.02
    assert (contact.p - bend)[1] + tool.tip_radius_m < cube.bbox_min[1] - 0.003
    assert contact.p[2] - tool.tip_radius_m >= TABLE


@pytest.mark.parametrize("bend_m", [0.015, -0.018])
def test_partial_hook_catches_near_edge_without_dragging_shaft(bend_m):
    from rua.nonprehensile.pushing import _Motion, _stroke

    bend = bend_m * Y
    tool = ToolFrameSpec("hook", Transform(0.15 * X + bend, np.eye(3)), 0.01, X, bend)
    hal = _Arm(tool=tool)
    motion = _Motion(PlanarPushingController(hal.robot), hal, 67, tool)
    center = np.array([0.42, 0.0, TABLE + 0.02])
    cube = _cloud(_box([0.04] * 3, 0.005) + center)
    start = Transform(center + 0.045 * X, np.eye(3))
    end = Transform(center - 0.16 * X, np.eye(3))
    path = list(_stroke(motion, _scene(cube), cube, start, end, 0.01, mode="tool_pull"))
    sweep = np.array([p.p for p in path if abs(p.p[2] - center[2]) < 1e-6])
    assert sweep[0, 0] == pytest.approx(cube.bbox_max[0] + 0.01 + 0.025)
    assert sweep[-1, 0] == pytest.approx(end.p[0])
    assert np.all(np.abs(sweep[:, 1] - bend_m) > 0.02 + 0.01 + 0.003)
    assert np.all(np.abs(sweep[:, 1]) < 0.02 + 0.01)


def test_measured_flat_hook_wraps_behind_puck_and_sweeps_to_pad():
    from rua.nonprehensile.pushing import _contact_rotation, _Motion, _stroke

    # Same dimensions as the yellow L and red puck, in the table frame.
    shaft = _box([0.21, 0.020, 0.020], 0.004)
    prong = _box([0.020, 0.075, 0.020], 0.004) + [0.095, 0.0475, 0]
    grasp = Transform(-0.0525 * X, np.diag([1.0, -1.0, -1.0]))
    tool = ToolFrameAdapter.estimate_from_object(_cloud(np.vstack((shaft, prong))), grasp)
    hal = _Arm(tool=tool)
    motion = _Motion(PlanarPushingController(hal.robot), hal, 300, tool)
    center = np.array([0.74, 0.06, TABLE + 0.022])
    puck = _cloud(_box([0.052, 0.052, 0.044], 0.004) + center)
    goal = np.array([0.54, 0.06])
    radius = tool.tip_radius_m
    start, end, _ = compute_push_contact_pose(
        center[:2], 0, [0.026, 0.026], goal, mode="tool_pull",
        pusher_radius_m=radius, table_z_m=TABLE, obj_height_m=0.044,
    )
    rotation = _contact_rotation(motion, start.R[:, 0], "tool_pull")
    # Repeated target returns and a stray edge point can be labelled as clutter.
    noise = center + [0.030, 0.0, 0.0]
    scene = replace(_scene(puck), obstacle_points=np.vstack((puck.points, noise)))
    path = list(_stroke(
        motion, scene, puck, Transform(start.p, rotation),
        Transform(end.p, rotation), radius, mode="tool_pull",
    ))
    low = [p for p in path if abs(p.p[2] - center[2]) < 0.001]
    assert path[0].p[2] >= puck.bbox_max[2] + 0.065
    # Both endpoints share the measured bend's lateral shift.
    np.testing.assert_allclose(low[0].p - low[-1].p, (center[0] - goal[0] + 0.025) * X, atol=1e-12)
    assert low[0].p[0] - radius == pytest.approx(puck.bbox_max[0] + 0.025)
    for tip in low:
        tcp = ToolFrameAdapter.tip_to_tcp(tip, tool)
        elbow = tip.p - tcp.R @ tool.hook_offset_tcp
        assert max(tcp.p[1], elbow[1]) + radius < puck.bbox_min[1]
        assert tip.p[1] > center[1]
    assert low[-1].p[0] - radius - 0.026 == pytest.approx(goal[0], abs=0.001)
    np.testing.assert_allclose(path[-1].p - low[-1].p, 0.10 * Z - 0.08 * X, atol=0.0002)


def test_rotated_hook_mask_keeps_puck_visible_inside_open_corner():
    from rua.nonprehensile.pushing import _Motion
    from rua.perception.pointcloud import mask_robot_points

    hal = _Arm(wrist=True)
    hal.q[3] = 0.65
    tcp = hal.tip()
    points = tcp.apply(_flat_hook_points(0.02) - 0.06 * X)
    tool = ToolFrameAdapter.estimate_from_object(_cloud(points), tcp)
    motion = _Motion(PlanarPushingController(hal.chain), hal, 300, tool)
    puck = _cloud(_box([0.052, 0.052, 0.044], 0.005) + tcp.apply([0.06, 0.075, -0.10]))
    inside = tcp.apply([0.06, 0.075, 0.0])

    def perceive(obs, *, capsules_world, wrist_pose):
        visible = np.vstack((inside, puck.points))
        kept, _ = mask_robot_points(np.vstack((points, visible)), capsules_world=capsules_world[-2:])
        np.testing.assert_allclose(kept, visible)
        return _scene(puck)

    motion.locate(SimpleNamespace(perceive=perceive), puck.object_id)


def _flat_hook_points(width, blade_side=1):
    if width == 0.05:
        rail = _box([0.20, width, width], 0.005) + 0.100 * X
        blade = _box([width, 0.10, width], 0.005) + 0.175 * X + blade_side * 0.050 * Y
    else:
        rail = _box([0.21, width, width], 0.005) + 0.105 * X
        blade = _box([width, 0.075, width], 0.005) + 0.200 * X + blade_side * 0.0475 * Y
    return np.vstack((rail, blade))


@pytest.mark.parametrize("side,yaw", [(1, 0.36), (-1, -1.11), (1, 2.57), (-1, 3.14)])
def test_blade_from_top_surface_is_orthogonal_and_keeps_its_sign(side, yaw):
    rng = np.random.default_rng(35)
    points = _flat_hook_points(0.05, side)
    points = points[points[:, 2] > 0.024]
    R = rodrigues(Z, yaw)
    origin = np.array([-0.199, -0.254, TABLE + 0.025])
    obj = _cloud(origin + points @ R.T + rng.normal(0, 0.0005, points.shape))
    grasp = Transform(origin + R @ (0.045 * X), R @ np.diag([-1., 1., -1.]))
    tool = ToolFrameAdapter.estimate_from_object(obj, grasp)
    np.testing.assert_allclose(grasp.R @ tool.hook_offset_tcp, R @ (side * 0.1 * Y), atol=0.004)
    np.testing.assert_allclose(grasp.R @ tool.shaft_axis_tcp, R @ X, atol=0.025)
    assert abs(tool.shaft_axis_tcp @ tool.hook_offset_tcp) < 1e-10
    assert tool.tip_radius_m == pytest.approx(0.025, abs=0.002)
    tip = ToolFrameAdapter.tcp_to_tip(grasp, tool)
    np.testing.assert_allclose(tip.p, origin + R @ (0.175 * X + side * 0.10 * Y), atol=0.004)


@pytest.mark.parametrize("reach,gap", [(0.33, 0.012), (0.315, 0.004), (0.29, None)])
def test_hook_reach_trims_only_free_space_and_never_flips(reach, gap):
    bend = -0.075 * Y
    tool = ToolFrameSpec("hook", Transform(0.14 * X + bend, np.eye(3)), 0.01, X, bend)
    hal = _Arm(wrist=True, tool=tool, reach=reach)
    cube = _cloud(_box([0.04] * 3, 0.005) + [0.42, 0, TABLE + 0.02])
    trace = PlanarPushingController(hal.chain, max_step_rad=0.48).push_to_goal(
        hal, SimpleNamespace(perceive=lambda *a, **kw: _scene(cube)), "obj_0", [0.26, 0],
        mode="tool_pull", tool_spec=tool, max_steps=75, closed_loop=False, stroke_m=0.19,
    )
    if gap is None:
        assert trace.reason == "unreachable_waypoint" and not hal.commands
        return
    assert trace.push_strokes == 1 and trace.steps <= 25, trace
    tips = np.array(hal.tips)
    low = tips[tips[:, 2] < TABLE + 0.025]
    assert low[0, 0] - tool.tip_radius_m == pytest.approx(cube.bbox_max[0] + gap, abs=0.0002)
    assert low[-1, 0] == pytest.approx(0.26 + 0.020 + 0.010, abs=0.0002)
    assert np.max(np.diff(low[:, 0])) < 0.0002
    assert np.max(np.array(hal.commands)[:, 0]) <= reach


@pytest.mark.parametrize("coupled,slip", [(False, False), (True, False), (True, True)])
def test_hook_pickup_uses_pad_centre_and_pulls_across_far_face(coupled, slip):
    from benchmarks.gauntlet7_nonprehensile import TOOL, _run_mujoco, _run_native

    width = 0.020 if coupled else 0.050
    pad_to_tcp = Transform(0.006 * (X + Z), np.eye(3)) if coupled else Transform.identity()
    origin = np.array([0.15, -0.12, TABLE + width / 2]) if coupled else np.array(
        [-0.199, -0.254, TABLE + width / 2]
    )
    center = np.array([0.54, 0.06]) if coupled else np.array([0.068, -0.210])
    color = "yellow" if coupled else "red"
    block = "red" if coupled else "blue"
    hook = replace(_cloud(_flat_hook_points(width) + origin), object_id=color)
    rotated = _box([0.04] * 3, 0.005) @ rodrigues(Z, 0.35).T
    cube = replace(_cloud(rotated + np.r_[center, TABLE + 0.02]), object_id=block)

    class LoadedJaw(_Arm):
        pinch = None

        def contact(self, before, after):
            if self.q[-1] <= width:
                if self.pinch is None:
                    self.pinch = after
                if not slip or after.p[2] < self.pinch.p[2] + 0.045:
                    self.q[-1] = width

    hal = LoadedJaw(wrist=True)
    base = Transform.identity() if coupled else Transform(-0.615 * X, np.eye(3))
    hal.robot = replace(hal.robot, base_pose=base, metadata={"tendon_driven": coupled})
    hal.chain = KinematicChain(hal.robot)
    sightings = []

    def perceive(*args, **kwargs):
        sightings.append(len(hal.commands))
        if hal.pinch is None:
            return _scene(hook, cube)
        if coupled and len(sightings) > 2:
            # The puck is visible only after the blade clears the tabletop.
            tail, blade = kwargs["capsules_world"][-2:]
            assert tail[1] == pytest.approx(blade[0])
            assert blade[1][2] >= TABLE + 0.119
        if not coupled and len(sightings) == 4:
            # A completed pull can coast past the line. Never reverse to push it back.
            moved = _cloud(rotated + [-0.25, center[1], TABLE + 0.02])
            return _scene(replace(moved, object_id=block))
        return _scene(cube)

    engine = SimpleNamespace(
        chain=hal.chain, morphology=hal.robot, hal=hal, perceiver=SimpleNamespace(perceive=perceive),
        _select_object=lambda scene, name: scene.by_id(name), _pad_to_tcp=lambda: pad_to_tcp,
    )
    if coupled:
        row = {"scene": TOOL}
        trace = _run_mujoco(engine, row, 300)
    else:
        row = {"scene": "PullCubeTool-v1"}
        trace = _run_native(engine, row, None, 100)
    assert hal.pinch is not None, trace
    pad = hal.pinch @ pad_to_tcp.inv()
    np.testing.assert_allclose(pad.p[1:], origin[1:], atol=0.0002)
    if slip:
        assert trace.reason == "handle_slipped" and trace.push_strokes == 0
        return
    assert trace.steps == len(hal.commands)
    if coupled:
        assert trace.push_strokes == row["max_strokes"] and trace.reason == "stroke_budget", trace
    else:
        assert trace.success and trace.push_strokes == 2, trace
        assert sightings[1] <= 21 and trace.steps <= 100
        np.testing.assert_allclose(row["requested_xy_m"], [-0.20, center[1]], atol=0.0002)
    first = np.array(hal.commands[sightings[1]:sightings[2]])
    if coupled:
        np.testing.assert_allclose(first[:, -1], 0.0)
    flat = ToolFrameAdapter.fit_tabletop(hook.points, TABLE)
    tool = flat.in_tcp(color, hal.pinch)
    pull = row["requested_xy_m"] - center
    pull /= np.linalg.norm(pull)
    contacts = []
    for q in first:
        tcp = hal.chain.forward_kinematics(q[:-1])[0]
        tip = ToolFrameAdapter.tcp_to_tip(tcp, tool)
        if tip.p[2] < cube.bbox_max[2]:
            blade = (tcp.R @ tool.hook_offset_tcp)[:2]
            assert abs(blade @ pull) < 0.0002
            assert (tcp.R @ tool.shaft_axis_tcp)[:2] @ pull < -0.99
            contacts.append(tip.p[:2])
    assert (contacts[0] - center) @ -pull > np.max((cube.points[:, :2] - center) @ -pull) + width / 2
    assert (contacts[0] - center) @ blade > 0
    assert (contacts[0] - blade - center) @ blade < 0
    assert np.min(np.diff(contacts, axis=0) @ pull) > -0.0002
    if coupled:
        assert (contacts[-1] - contacts[0]) @ pull == pytest.approx(row["stroke_m"] + 0.025, abs=0.0003)
        tip = ToolFrameAdapter.tcp_to_tip(tcp, tool)
        np.testing.assert_allclose(tip.p[:2] - contacts[-1], [-0.08, 0], atol=0.0003)
    else:
        assert 0.045 <= contacts[0][0] - center[0] <= 0.0652
        assert contacts[0][0] <= 0.15
        assert contacts[-1][0] == pytest.approx(-0.20 + cube.bbox_max[0] - center[0] + width / 2, abs=0.0003)
        np.testing.assert_allclose(np.array(contacts)[:, 1], contacts[0][1], atol=0.0003)


def test_short_budget_does_not_begin_an_incomplete_pickup():
    hook = _cloud(_flat_hook_points(0.05) + [0.18, 0.0, TABLE + 0.025])
    hal = _Arm(wrist=True)
    trace = PlanarPushingController(hal.robot, max_step_rad=0.48).push_to_goal(
        hal, SimpleNamespace(perceive=lambda *a, **kw: _scene(hook)), "blue", [0.25, 0],
        mode="tool_pull", hook_selector=hook.object_id, max_steps=10,
    )
    assert trace.reason == "step_budget" and not hal.commands


@pytest.mark.parametrize("cube_x,expected", [(0.07, 0.135), (0.096, 0.15), (0.125, None)])
def test_hook_reach_clamp_never_descends_on_near_face(cube_x, expected):
    bend = -0.10 * Y
    tool = ToolFrameSpec("hook", Transform(0.13 * X + bend, np.eye(3)), 0.025, X, bend)
    hal = _Arm(wrist=True, tool=tool)
    hal.q[:2] = [-0.20, -0.12]
    cube = _cloud(_box([0.04] * 3, 0.005) + [cube_x, -0.21, TABLE + 0.02])
    trace = PlanarPushingController(hal.chain).push_to_goal(
        hal, SimpleNamespace(perceive=lambda *a, **kw: _scene(cube)), cube.object_id,
        [-0.20, -0.21], tool_spec=tool, mode="tool_pull", hook_max_x_m=0.15,
        max_steps=100, stroke_m=0.30, closed_loop=False,
    )
    if expected is None:
        assert trace.reason == "unreachable_waypoint" and not hal.commands
        return
    assert trace.push_strokes == 1, trace
    tips = np.asarray(hal.tips)
    low = tips[tips[:, 2] < cube.bbox_max[2] + tool.tip_radius_m]
    assert low[0, 0] == pytest.approx(expected, abs=0.0002)
    assert low[0, 0] - tool.tip_radius_m > cube.bbox_max[0]
    assert np.max(np.diff(low[:, 0])) < 0.0002
    assert low[-1, 0] == pytest.approx(-0.20 + 0.045, abs=0.0002)


@pytest.mark.parametrize("stall", [False, True])
def test_hook_waits_above_cube_for_measured_far_side_clearance(stall):
    from rua.nonprehensile.pushing import _Blocked, _Motion, _execute_hook_pull

    class LaggingArm(_Arm):
        def contact(self, before, after):
            if stall or len(self.commands) == 1:
                self.q[0] = -0.075  # Blade centre at 55 mm, on the near side.

    bend = -0.10 * Y
    tool = ToolFrameSpec("hook", Transform(0.13 * X + bend, np.eye(3)), 0.025, X, bend)
    hal = LaggingArm(tool=tool)
    motion = _Motion(PlanarPushingController(hal.chain), hal, 100, tool)
    cube = _cloud(_box([0.04] * 3, 0.005) + [0.07, 0.0, TABLE + 0.02])
    high = np.array([0.005, 0.07, TABLE + 0.10])
    plan = [(high, None), (high - 0.073 * Z, None)]
    if stall:
        with pytest.raises(_Blocked, match="hook_not_past_object"):
            _execute_hook_pull(motion, plan, cube, -X[:2])
        assert np.all(np.array(hal.tips)[:, 2] > cube.bbox_max[2] + tool.tip_radius_m)
    else:
        _execute_hook_pull(motion, plan, cube, -X[:2])
        assert len(hal.tips) == 3
        np.testing.assert_allclose(hal.tips[2] - hal.tips[1], -0.073 * Z)


def test_hook_masks_current_hand_shaft_prong_and_lifted_cluster_only():
    from rua.nonprehensile.pushing import _Blocked, _Motion, _stroke, _stroke_obstacles

    bend = 0.075 * Y
    tool = ToolFrameSpec("hook", Transform(0.15 * X + bend, np.eye(3)), 0.01, X, bend)
    hal = _Arm(tool=tool)
    hal.q[2] = TABLE + 0.08
    motion = _Motion(PlanarPushingController(hal.robot), hal, 100, tool)
    tcp = motion.tcp.p
    cube = _cloud(_box([0.04] * 3, 0.005) + [0.42, 0.075, TABLE + 0.02])
    # Include low shaft returns and a high wrist point outside the tool capsule.
    returns = np.array(
        [tcp - 0.30 * X, tcp + 0.08 * X - 0.075 * Y, motion.tip.p + 0.06 * X,
         tcp + 0.08 * X - 0.055 * Z, tcp - 0.45 * X + 0.06 * Z,
         tcp - 0.45 * X - 0.075 * Z]
    )
    fragment = _cloud(_box([0.02] * 3, 0.005) + tcp + 0.18 * Y)
    fragment = replace(fragment, object_id="lifted")
    distant = replace(_cloud(fragment.points + 0.32 * Y), object_id="distant")
    goal = np.array([0.57, 0.0])
    returns = np.vstack((returns, cube.centroid, np.r_[goal, TABLE + 0.011]))
    scene = replace(_scene(cube, fragment, distant), obstacle_points=returns)
    points = _stroke_obstacles(scene, cube, motion.tip, tool, 0.01, "tool_pull", goal)
    np.testing.assert_allclose(points, distant.points)

    # Beside the lifted tool, low points on the proposed shaft path still block.
    hit = np.array([0.42, 0.0225, TABLE + 0.025])
    post = _cloud(_box([0.02, 0.02, 0.14], 0.005) + hit + 0.045 * Z)
    post = replace(post, object_id="post")
    start = Transform([0.47, 0.075, TABLE + 0.02], np.eye(3))
    end = Transform([0.30, 0.075, TABLE + 0.02], np.eye(3))
    for clutter in (replace(scene, obstacle_points=hit[None]), _scene(cube, post)):
        with pytest.raises(_Blocked, match="shaft_path_obstructed"):
            list(_stroke(motion, clutter, cube, start, end, 0.01, mode="tool_pull"))


def test_poke_filters_target_fragments_but_keeps_real_tip_and_shaft_obstacles():
    from rua.nonprehensile.pushing import _Blocked, _Motion, _stroke

    tool = ToolFrameSpec("rod", Transform(0.14 * X, np.eye(3)), 0.01, X)
    hal = _Arm(tool=tool)
    motion = _Motion(PlanarPushingController(hal.robot), hal, 50, tool)
    center = np.array([0.42, 0.0, TABLE + 0.02])
    cube = _cloud(_box([0.04] * 3, 0.005) + center)
    fragment = replace(cube, object_id="fragment", points=cube.points + 0.004 * X)
    start = Transform(center - 0.04 * X, np.eye(3))
    end = Transform(center + 0.10 * X, np.eye(3))

    def path(obstacle):
        scene = replace(_scene(cube, fragment), obstacle_points=np.array([obstacle]))
        return list(_stroke(motion, scene, cube, start, end, 0.01, mode="poke"))

    assert path(center + 0.06 * X + 0.12 * Z)
    with pytest.raises(_Blocked, match="contact_path_obstructed"):
        path(center + 0.06 * X)
    with pytest.raises(_Blocked, match="contact_path_obstructed"):
        path(start.p + 0.12 * Z)
    with pytest.raises(_Blocked, match="shaft_path_obstructed"):
        path(start.p - 0.08 * X)
    with pytest.raises(_Blocked, match="shaft_path_obstructed"):
        path(start.p - 0.08 * X + 0.050 * Z)


def test_compliant_jaw_moves_in_small_steps_under_load():
    # The calibrated TCP sits on a distal corner. Contact occurs at the
    # midpoint of the opposing pads throughout the turn.
    pad_to_tcp = Transform(0.006 * X + 0.006 * Z, np.eye(3))

    class OffsetPeg(_Peg):
        def tip(self):
            return super().tip() @ pad_to_tcp.inv()

    hal = OffsetPeg()
    robot = replace(hal.robot, metadata={"tendon_driven": True})
    trace = ExtrinsicUprightController(robot).upright(
        hal,
        _TwoTone(hal),
        "red",
        squeeze_m=0.08,
        max_steps=180,
        pad_to_tcp=pad_to_tcp,
    )
    assert trace.success and trace.steps <= 180, trace
    loaded = np.array([q for q in hal.commands if q[-1] == 0])
    assert np.max(np.abs(np.diff(loaded[:, 2]))) < 0.004
    assert np.max(np.abs(np.diff(loaded[:, 4]))) < 0.035
    assert min(hal.bottom_heights) >= TABLE - 0.001
    assert hal.bottom_heights[-1] == pytest.approx(TABLE + 0.002, abs=0.001)


def _tee():
    return np.vstack(
        [
            _box([0.20, 0.05, 0.04], 0.005) - 0.0375 * Y,
            _box([0.05, 0.15, 0.04], 0.005) + 0.0625 * Y,
        ]
    )


def test_tee_yaw_for_every_degree_with_reversed_pca_and_sparse_depth():
    from rua.nonprehensile.pushing import _footprint

    rng = np.random.default_rng(791)
    shape = _tee()
    original = _cloud(shape)
    origin = np.array([0.32, -0.02, TABLE + 0.02])
    errors = []
    for degree in range(361):
        yaw = math.radians(degree)
        rotation = rodrigues(Z, yaw - math.pi / 2)
        sample = shape[rng.choice(len(shape), 240, replace=False)]
        points = origin + sample @ rotation.T + rng.normal(0, 0.0008, sample.shape)
        axes = rotation @ original.obb_axes
        if degree % 2:
            axes[:, :2] *= -1
        obj = replace(original, points=points, obb_axes=axes)
        _, measured, _, directed = _footprint(obj, directed=True)
        assert directed, degree
        errors.append(abs(math.remainder(measured - yaw, math.tau)))
    assert max(errors) < math.radians(5), (np.argmax(errors), math.degrees(max(errors)))


@pytest.mark.parametrize("yaw", [math.pi / 6, -5 * math.pi / 6, 3.135, -1.92])
def test_tee_footprint_points_from_crossbar_to_stem_in_noisy_views(yaw):
    from rua.nonprehensile.pushing import _footprint

    rng = np.random.default_rng(42)
    shape = _tee()
    points = shape[rng.choice(len(shape), 1200, replace=False)]
    rotation = rodrigues(Z, yaw - math.pi / 2)
    origin = np.array([0.32, -0.02, TABLE + 0.02])
    tee = _cloud(origin + points @ rotation.T + rng.normal(0, 0.0007, points.shape))
    center, measured, half, directed = _footprint(tee, directed=True)
    assert directed and abs(math.remainder(yaw - measured, math.tau)) < 0.035
    # The area ratio of bar to stem is 4:3 in this fixture.
    centroid = origin + rotation @ ((4 * -0.0375 + 3 * 0.0625) / 7 * Y)
    np.testing.assert_allclose(center, centroid[:2], atol=0.003)
    np.testing.assert_allclose(half, 0.10, atol=0.003)


@pytest.mark.parametrize("turn", [-3.12, -1.217, -0.2, 0.2, 1.217, 3.12])
@pytest.mark.parametrize("distance", [0.0, 0.025, 0.13])
def test_tee_all_candidate_lines_keep_correct_signed_moment(turn, distance):
    from rua.nonprehensile.pushing import _footprint, _stick_contacts

    tee = _cloud(_tee() @ rodrigues(Z, 0.41).T + [0.32, -0.02, TABLE + 0.02])
    center, yaw, half, directed = _footprint(tee, directed=True)
    assert directed
    delta = distance * np.array([0.8, 0.6])
    lines = list(_stick_contacts(tee, center, yaw, half, delta, turn, 0.09, 0.008, TABLE + 0.02))
    assert len(lines) >= 3
    for start, end in lines:
        d = end.p[:2] - start.p[:2]
        d /= np.linalg.norm(d)
        r = start.p[:2] + 0.015 * d - center
        torque = np.cross(np.r_[r, 0.0], np.r_[d, 0.0])[2]
        assert np.sign(torque) == np.sign(turn)
        assert abs(torque) <= 0.080 + 1e-8
        if abs(turn) > 0.35:
            assert abs(torque) >= 0.060 - 1e-8
    if abs(turn) > 0.35:
        stem = np.array([math.cos(yaw), math.sin(yaw)])
        alignment = abs(lines[0][0].R[:2, 0] @ stem)
        assert min(alignment, 1 - alignment) < 1e-6


@pytest.mark.parametrize("distance,travel", [(0.009, 0.009), (0.0292, 0.0292), (0.035, 0.035)])
def test_tee_finishing_tap_caps_loaded_travel_without_overshoot(distance, travel):
    from rua.nonprehensile.pushing import _footprint, _stick_contacts

    tee = _cloud(_tee())
    center, yaw, half, _ = _footprint(tee, directed=True)
    start, end = next(_stick_contacts(
        tee, center, yaw, half, distance * X[:2], 0.068, 0.09, 0.008, TABLE + 0.02
    ))
    np.testing.assert_allclose(end.p - start.p, (0.015 + travel) * X, atol=1e-8)


@pytest.mark.parametrize("distance,turn", [(0.04, 0.18), (0.0592, 0), (0.079, -0.10), (0.13, -0.18)])
def test_aligned_translation_passes_through_tee_centroid(distance, turn):
    from rua.nonprehensile.pushing import _footprint, _stick_contacts

    tee = _cloud(_tee() @ rodrigues(Z, 0.47).T)
    center, yaw, half, directed = _footprint(tee, directed=True)
    assert directed
    d = 0.6 * X + 0.8 * Y
    start, end = next(_stick_contacts(
        tee, center, yaw, half, distance * d[:2], turn, 0.11, 0.008, TABLE + 0.02
    ))
    assert (start.p[:2] - center) @ [-0.8, 0.6] == pytest.approx(0, abs=1e-8)
    np.testing.assert_allclose(end.p - start.p, (0.015 + min(distance + 0.015, 0.11)) * d)


def test_stick_budget_uses_remaining_ticks_for_full_sweeps_and_fresh_observations():
    from benchmarks.gauntlet7_nonprehensile import _run_native

    hal = _Arm(stick=True)
    center = np.array([0.32, -0.02, TABLE + 0.02])
    # A fixed aligned sighting keeps the error large past the eighth stroke.
    tee = _cloud(_tee() @ rodrigues(Z, -math.pi / 3).T + center)
    engine = SimpleNamespace(
        chain=hal.chain, morphology=hal.robot, hal=hal,
        perceiver=SimpleNamespace(perceive=lambda *a, **kw: _scene(tee)),
        _select_object=lambda scene, query: scene.objects[0],
    )
    trace = _run_native(engine, {"scene": "PushT-v1"}, center + 0.13 * X, 100)
    assert trace.reason == "step_budget" and trace.push_strokes == 9, trace
    assert trace.steps == 98 and hal.frames == 10
    tips = np.asarray(hal.tips)
    low = tips[:, 2] < tee.bbox_max[2]
    starts = np.flatnonzero(np.diff(low.astype(int)) == 1) + 1
    ends = np.flatnonzero(np.diff(low.astype(int)) == -1)
    assert len(starts) == len(ends) == trace.push_strokes
    np.testing.assert_allclose(tips[starts - 1, 2], tee.bbox_max[2] + 0.03, atol=0.0002)
    np.testing.assert_allclose(tips[ends + 1] - tips[ends], np.tile(0.045 * Z, (len(ends), 1)), atol=0.0002)
    np.testing.assert_allclose(tips[low, 2], center[2], atol=0.0002)
    np.testing.assert_allclose(np.linalg.norm(tips[ends] - tips[starts], axis=1), 0.125, atol=0.001)


def test_stick_lifts_from_measured_contact_after_lateral_deflection():
    class DeflectedStick(_Arm):
        deflected = None

        def contact(self, before, after):
            if self.deflected is None and before.p[2] < TABLE + 0.04 < after.p[2]:
                self.q[:3] = before.p + 0.003 * Y
                self.deflected = len(self.commands) - 1

    hal = DeflectedStick(stick=True)
    tee = _cloud(_tee() + [0.32, -0.02, TABLE + 0.02])
    trace = PlanarPushingController(hal.chain).push_to_goal(
        hal, SimpleNamespace(perceive=lambda *a, **kw: _scene(tee)), "obj_0",
        [0.39, -0.02], target_yaw=math.pi / 2, max_steps=100, max_strokes=1,
        tool_spec=ToolFrameAdapter.from_stick_morphology(hal.robot),
    )
    assert trace.reason == "stroke_budget" and hal.frames == 2, trace
    np.testing.assert_allclose(hal.tips[-1] - hal.tips[hal.deflected], 0.045 * Z, atol=0.0002)


def test_hidden_crossbar_cannot_confirm_directed_yaw():
    hal = _Arm(stick=True)
    stick = ToolFrameAdapter.from_stick_morphology(hal.robot)
    center = np.array([0.32, -0.02, TABLE + 0.02])
    fragment = _cloud(_box([0.05, 0.15, 0.04], 0.005) + center)
    trace = PlanarPushingController(hal.chain).push_to_goal(
        hal, SimpleNamespace(perceive=lambda *a, **kw: _scene(fragment)),
        "obj_0", center[:2], target_yaw=math.pi / 2, tool_spec=stick, max_steps=100,
    )
    assert not trace.success and trace.reason == "orientation_unconfirmed"


def test_round_stick_uses_free_yaw_and_rejects_reversed_tee():
    hal = _Arm(wrist=True, stick=True)
    hal.q[3] = 1.1
    stick = ToolFrameAdapter.from_stick_morphology(hal.robot, tip_radius_m=0.008)
    shape = _tee()
    center = np.array([0.32, -0.02, TABLE + 0.02])
    target = math.pi / 6
    angles = iter([target + math.pi, target + 0.45, target])

    class TeeViews:
        def perceive(self, *args, **kwargs):
            R = rodrigues(Z, next(angles) - math.pi / 2)
            return _scene(_cloud(shape @ R.T + center))

    solve = hal.chain.inverse_kinematics

    def check_yaw(*args, **kwargs):
        assert kwargs["free_yaw"]
        return solve(*args, **kwargs)

    hal.chain.inverse_kinematics = check_yaw
    trace = PlanarPushingController(hal.chain).push_to_goal(
        hal,
        TeeViews(),
        "obj_0",
        center[:2],
        target_yaw=target,
        tool_spec=stick,
        yaw_tol_rad=0.075,
        pos_tol_m=0.006,
        max_steps=100,
    )
    assert trace.success and trace.push_strokes == 2 and trace.steps < 100, trace
    np.testing.assert_allclose(np.asarray(hal.commands)[:, 3], 1.1, atol=1e-5)


@pytest.mark.parametrize("budget,blocked", [(11, False), (9, False), (100, True), (5, False)])
def test_stick_replans_before_descent_and_reserves_withdrawal(budget, blocked):
    hal = _Arm(stick=True)
    stick = ToolFrameAdapter.from_stick_morphology(hal.robot, tip_radius_m=0.008)
    center = np.array([0.32, -0.02, TABLE + 0.02])
    scene = _scene(_cloud(_tee() + center))
    solve = hal.chain.inverse_kinematics
    rejected = []

    def limited(pose, seed, **kwargs):
        if blocked and pose.p[2] < TABLE + 0.04 and abs(pose.p[1] - center[1]) < 0.005:
            assert not hal.commands
            rejected.append(pose)
            return seed, 1.0, 1.0, False
        return solve(pose, seed, **kwargs)

    hal.chain.inverse_kinematics = limited
    trace = PlanarPushingController(hal.chain).push_to_goal(
        hal, SimpleNamespace(perceive=lambda *a, **kw: scene), "obj_0",
        center[:2] + [0.09, 0], target_yaw=math.pi / 2,
        tool_spec=stick, max_steps=budget, closed_loop=False,
    )
    if budget == 5:
        assert trace.reason == "step_budget" and not hal.commands
        return
    assert trace.push_strokes == 1 and trace.steps <= budget, trace
    tips = np.asarray(hal.tips)
    low = tips[tips[:, 2] < TABLE + 0.025]
    if blocked:
        assert rejected and np.min(np.abs(low[:, 1] - center[1])) > 0.009
        assert np.linalg.norm(low[-1, :2] - low[0, :2]) == pytest.approx(0.105, abs=0.001)
    else:
        assert np.ptp(low[:, 0]) == pytest.approx(0.105, abs=0.001)
    assert tips[-1, 2] > TABLE + 0.04


@pytest.mark.parametrize(
    "budget,change_face,angle",
    [(7, False, 0), (8, False, 0), (32, True, 0), (32, True, math.pi / 6)],
)
def test_stick_direct_correction_and_alternate_face(budget, change_face, angle):
    from rua.nonprehensile.pushing import _footprint

    hal = _Arm(stick=True)
    stick = ToolFrameAdapter.from_stick_morphology(hal.robot, tip_radius_m=0.008)
    tee = _cloud(_tee() @ rodrigues(Z, angle).T + [0.32, -0.02, TABLE + 0.02])
    scene = _scene(tee)
    center, yaw, _, directed = _footprint(tee, directed=True)
    assert directed
    solve = hal.chain.inverse_kinematics

    def limited(pose, seed, **kwargs):
        # All three parallel contact lines are out of reach.
        if change_face and abs(pose.p[1] - center[1]) < 0.016:
            assert not hal.commands
            return seed, 1.0, 1.0, False
        return solve(pose, seed, **kwargs)

    hal.chain.inverse_kinematics = limited
    trace = PlanarPushingController(hal.chain).push_to_goal(
        hal, SimpleNamespace(perceive=lambda *a, **kw: scene), "obj_0",
        center + [0.051, 0], target_yaw=yaw, tool_spec=stick,
        max_steps=budget, closed_loop=False,
    )
    assert trace.push_strokes == 1 and trace.steps <= budget, trace
    tips = np.asarray(hal.tips)
    low = tips[tips[:, 2] < TABLE + 0.025]
    sweep = low[-1] - low[0]
    if change_face:
        assert sweep[0] > 0.02 and abs(sweep[1]) > 0.02
    else:
        travel = 0.066 if budget == 8 else 0.066 / 2
        np.testing.assert_allclose(sweep, [0.015 + travel, 0, 0], atol=0.001)
    assert tips[-1, 2] > TABLE + 0.04


@pytest.mark.parametrize("tendon,expected", [(False, 0.017), (True, 0.0)])
def test_held_tool_preserves_squeeze_across_pickup_handoff(tendon, expected):
    from rua.nonprehensile.pushing import _Motion

    tool = ToolFrameSpec("rod", Transform(0.12 * X, np.eye(3)), 0.011, X)
    hal = _Arm(wrist=True, tool=tool)
    n = hal.robot.dof
    hand = replace(hal.robot.hand, hand_joint_indices=(n, n + 1))
    robot = replace(hal.robot, hand=hand, metadata={"tendon_driven": tendon})
    hal.capabilities = replace(hal.capabilities, dof=n + 2, gripper_width_index=None)
    hal.q = np.r_[hal.q[:n], 0.011, 0.011]
    obs = replace(hal.observe(), gripper_width_m=np.array([0.022]))
    hal.observe = lambda: obs
    motion = _Motion(PlanarPushingController(robot), hal, 50, tool)
    motion.step(motion.q, motion.contact_width())
    np.testing.assert_allclose(hal.commands[-1][-2:], expected / 2)


@pytest.mark.parametrize(
    "task,limit",
    [
        ("PushCube-v1", 50),
        ("PullCube-v1", 50),
        ("PokeCube-v1", 50),
        ("LiftPegUpright-v1", 50),
        ("PullCubeTool-v1", 100),
        ("PushT-v1", 100),
    ],
)
def test_gauntlet_respects_native_and_caller_budgets(monkeypatch, task, limit):
    from benchmarks.gauntlet7_nonprehensile import _run_native

    def record(*args, **kwargs):
        return kwargs

    arm = _Arm(stick=task == "PushT-v1")
    engine = SimpleNamespace(
        chain=arm.chain,
        morphology=arm.robot,
        hal=arm,
        perceiver=None,
        use_tool=record,
        upright_object=record,
        push_object=record,
    )
    monkeypatch.setattr(PlanarPushingController, "push_to_goal", record)
    for requested in (300, 35):
        row = {"scene": task}
        goal = (
            None
            if task in ("LiftPegUpright-v1", "PullCubeTool-v1")
            else [0.40, 0, TABLE]
        )
        cmd = _run_native(engine, row, goal, requested)
        assert row["native_step_limit"] == limit
        assert cmd["max_steps"] == row["control_budget"] == min(limit, requested)
        if task == "PushT-v1":
            assert ToolFrameAdapter.is_axial_stick(cmd["tool_spec"])
            assert cmd["target_yaw"] == pytest.approx(math.pi / 6)
            assert cmd["max_strokes"] == 14 and cmd["stroke_m"] == 0.11
            np.testing.assert_allclose(
                row["requested_xy_m"], [0.40, 0] + (0.3 / 7 - 0.0375) * rodrigues(Z, -math.pi / 3)[:2, 1]
            )
        elif task == "PullCubeTool-v1":
            assert row["max_step_rad"] == 0.48
            assert cmd["mode"] == "tool_pull" and cmd["max_strokes"] == 3
            assert callable(cmd["hook_selector"])
        elif task == "PokeCube-v1":
            assert cmd["mode"] == "poke" and cmd["max_strokes"] == 2


def test_fit_tabletop_recovers_tail_occluded_hook_via_secondary_axis():
    # Tail is occluded so the remaining blade (+Y, 10.5 cm) is slightly wider
    # than the visible stub (+X, 8.5 cm), making argmax(obb_extents) pick the blade first.
    blade = _box([0.014, 0.105, 0.016], 0.004) + np.array([0.08, 0.045, TABLE + 0.008])
    shaft = _box([0.085, 0.014, 0.016], 0.004) + np.array([0.04, 0.0, TABLE + 0.008])
    fit = ToolFrameAdapter.fit_tabletop(np.vstack((shaft, blade)), table_z_m=TABLE)
    assert fit is not None
    assert np.linalg.norm(fit.blade) >= 0.04


def test_poke_masks_cantilevered_droop_while_preserving_tail_obstacles():
    from rua.nonprehensile.pushing import _Motion, _stroke_obstacles

    tool = ToolFrameSpec("rod", Transform(0.18 * X, np.eye(3)), 0.02, X)
    hal = _Arm(tool=tool)
    motion = _Motion(PlanarPushingController(hal.robot), hal, 50, tool)
    cube = _cloud(_box([0.04] * 3, 0.005) + np.array([0.55, 0.0, TABLE + 0.02]))
    tcp_p = motion.tcp.p
    # Forward tip point drooping 55 mm below the kinematic shaft at lever=15 cm.
    drooped_tip = tcp_p + np.array([0.15, 0.005, -0.055])
    # Real tabletop obstacle directly beneath the wrist/tail (lever=0).
    under_tail = tcp_p + np.array([0.0, 0.0, -0.070])
    scene = replace(_scene(cube), obstacle_points=np.vstack((drooped_tip, under_tail)))
    kept = _stroke_obstacles(scene, cube, motion.tip, tool, 0.02, "poke")
    assert len(kept) == 1
    np.testing.assert_allclose(kept[0], under_tail)
