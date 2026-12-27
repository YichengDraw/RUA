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


@pytest.mark.parametrize("radius, bend", [(0.006, 0.0), (0.018, 0.0), (0.006, 0.07)])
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


def test_hook_reaches_past_joint_limit_to_pull_puck():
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
    )
    assert trace.success and trace.mode == "tool_pull", trace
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
        if 0.001 < sine < 0.999:
            assert p[2] == pytest.approx(high, abs=0.001)
    release_z = TABLE + hal.length / 2
    assert hal.release_pose.p[2] == pytest.approx(release_z, abs=0.0002)
    assert trace.final_yaw_error_rad < math.radians(6)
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
    assert hal.tip().p[2] == pytest.approx(hal.release_pose.p[2], abs=0.001)


@pytest.mark.parametrize("tilt_deg,accepted", [(17.5, True), (22.0, False)])
def test_final_tilt_uses_both_colours_after_withdrawal(tilt_deg, accepted):
    hal = _Peg()

    class SettledView(_TwoTone):
        def perceive(self, *args, **kwargs):
            if hal.release_pose is not None:
                hal.peg = Transform(hal.peg.p, rodrigues(Y, math.radians(tilt_deg)) @ hal.peg.R)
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
            abs(pose.R[2, 2]) < 0.001
            and np.linalg.norm(pose.p[:2] - [0.36, 0.01]) > 0.07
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
    assert path[0].p[2] == pytest.approx(puck.bbox_max[2] + 0.065)
    # Both endpoints share the measured bend's lateral shift.
    np.testing.assert_allclose(low[0].p - low[-1].p, start.p - end.p + 0.022 * X)
    assert low[0].p[0] - radius > puck.bbox_max[0]
    for tip in low:
        tcp = ToolFrameAdapter.tip_to_tcp(tip, tool)
        elbow = tip.p - tcp.R @ tool.hook_offset_tcp
        assert max(tcp.p[1], elbow[1]) + radius < puck.bbox_min[1]
        assert tip.p[1] > center[1]
    assert low[-1].p[0] - radius - 0.026 == pytest.approx(goal[0], abs=0.001)
    assert path[-1].p[2] > puck.bbox_max[2]


def test_hook_masks_current_hand_shaft_prong_and_lifted_cluster_only():
    from rua.nonprehensile.pushing import _Blocked, _Motion, _stroke, _stroke_obstacles

    bend = 0.075 * Y
    tool = ToolFrameSpec("hook", Transform(0.15 * X + bend, np.eye(3)), 0.01, X, bend)
    hal = _Arm(tool=tool)
    hal.q[2] = TABLE + 0.08
    motion = _Motion(PlanarPushingController(hal.robot), hal, 100, tool)
    tcp = motion.tcp.p
    cube = _cloud(_box([0.04] * 3, 0.005) + [0.42, 0.075, TABLE + 0.02])
    # All three returns sit outside the old 42 mm mask.
    returns = np.array(
        [tcp - 0.055 * X, tcp + 0.08 * X - 0.06 * Y, motion.tip.p + 0.06 * X]
    )
    fragment = _cloud(_box([0.02] * 3, 0.005) + tcp + 0.18 * Y)
    fragment = replace(fragment, object_id="lifted")
    distant = replace(_cloud(fragment.points + 0.10 * Y), object_id="distant")
    scene = replace(_scene(cube, fragment, distant), obstacle_points=returns)
    points = _stroke_obstacles(scene, cube, motion.tip, tool, 0.01, "tool_pull")
    np.testing.assert_allclose(points, distant.points)

    # The shaft crosses this spot. Even inside the mask the table obstacle
    # must block descent, whether observed as one depth return or a full post.
    hit = np.array([0.26, 0.0225, TABLE + 0.025])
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
        travel = 0.045 if budget == 11 else 0.010
        assert np.ptp(low[:, 0]) == pytest.approx(0.015 + travel, abs=0.001)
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
    if budget < 8:
        assert trace.reason == "step_budget" and not hal.commands
        return
    assert trace.push_strokes == 1 and trace.steps <= budget, trace
    tips = np.asarray(hal.tips)
    low = tips[tips[:, 2] < TABLE + 0.025]
    sweep = low[-1] - low[0]
    if change_face:
        assert sweep[0] > 0.02 and abs(sweep[1]) > 0.02
    else:
        np.testing.assert_allclose(sweep, [0.066, 0, 0], atol=0.001)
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
            assert cmd["max_strokes"] == 8
        elif task == "PokeCube-v1":
            assert cmd["mode"] == "poke" and cmd["max_strokes"] == 1
