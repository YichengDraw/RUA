"""Unit tests for 3D ESDF, RRT-Connect+CHOMP-lite planning, zero-privilege recovery, and manipulation primitives."""

from __future__ import annotations

import math
import os
import time

import numpy as np
import pytest

from rua import compile_pipeline
from rua.hal import DummyTableHAL, RobotObservation
from rua.planning import ESDFBuilder, MotionPlanner, MPLibPlanner
from rua.primitives.manipulation import ManipulationRuntime, manipulation_registry
from rua.rebind import as_source
from rua.recovery import (
    DisturbanceMonitor,
    MonitorConfig,
    RecoveryStrategy,
    SkillContext,
)
from rua.types import (
    ActuatorMap,
    CameraCalibration,
    DisturbanceEvent,
    GraspCandidate,
    HandSpec,
    JointSpec,
    LinkCapsule,
    PerceivedObject,
    RobotMorphology,
    SceneSnapshot,
    Transform,
)


def _make_6dof_arm() -> RobotMorphology:
    """Realistic 6-DoF tabletop manipulator morphology with link capsules."""
    joints = (
        JointSpec(
            name="j0_yaw",
            joint_type="revolute",
            axis=np.array([0.0, 0.0, 1.0]),
            origin=Transform(np.array([0.0, 0.0, 0.14]), np.eye(3)),
            lower=-math.pi,
            upper=math.pi,
            qpos_index=0,
            max_velocity=2.0,
        ),
        JointSpec(
            name="j1_shoulder",
            joint_type="revolute",
            axis=np.array([0.0, 1.0, 0.0]),
            origin=Transform(np.array([0.0, 0.0, 0.10]), np.eye(3)),
            lower=-1.8,
            upper=1.8,
            qpos_index=1,
            max_velocity=1.8,
        ),
        JointSpec(
            name="j2_elbow",
            joint_type="revolute",
            axis=np.array([0.0, 1.0, 0.0]),
            origin=Transform(np.array([0.0, 0.0, 0.30]), np.eye(3)),
            lower=-2.2,
            upper=2.2,
            qpos_index=2,
            max_velocity=2.0,
        ),
        JointSpec(
            name="j3_forearm_roll",
            joint_type="revolute",
            axis=np.array([0.0, 0.0, 1.0]),
            origin=Transform(np.array([0.0, 0.0, 0.24]), np.eye(3)),
            lower=-math.pi,
            upper=math.pi,
            qpos_index=3,
            max_velocity=2.5,
        ),
        JointSpec(
            name="j4_wrist_pitch",
            joint_type="revolute",
            axis=np.array([0.0, 1.0, 0.0]),
            origin=Transform(np.array([0.0, 0.0, 0.06]), np.eye(3)),
            lower=-2.1,
            upper=2.1,
            qpos_index=4,
            max_velocity=2.5,
        ),
        JointSpec(
            name="j5_wrist_yaw",
            joint_type="revolute",
            axis=np.array([0.0, 0.0, 1.0]),
            origin=Transform(np.array([0.0, 0.0, 0.06]), np.eye(3)),
            lower=-math.pi,
            upper=math.pi,
            qpos_index=5,
            max_velocity=3.0,
        ),
    )
    hand = HandSpec(
        kind="parallel_jaw",
        tcp_offset=np.array([0.0, 0.0, 0.09]),
        approach_axis=np.array([0.0, 0.0, 1.0]),
        closing_axis=np.array([0.0, 1.0, 0.0]),
        max_aperture_m=0.08,
        min_aperture_m=0.004,
        pad_depth_m=0.03,
        pad_width_m=0.02,
        palm_radius_m=0.032,
    )
    capsules = (
        LinkCapsule(-1, np.array([0.0, 0.0, 0.02]), np.array([0.0, 0.0, 0.10]), 0.042),
        LinkCapsule(0, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.09]), 0.038),
        LinkCapsule(1, np.array([0.0, 0.0, 0.02]), np.array([0.0, 0.0, 0.28]), 0.032),
        LinkCapsule(2, np.array([0.0, 0.0, 0.02]), np.array([0.0, 0.0, 0.22]), 0.028),
        LinkCapsule(3, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.05]), 0.025),
        LinkCapsule(4, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.05]), 0.024),
        LinkCapsule(6, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.08]), 0.026),
    )
    return RobotMorphology(
        name="test_6dof_arm",
        base_pose=Transform.identity(),
        arm_joints=joints,
        hand=hand,
        capsules=capsules,
        home_q=np.array([0.0, 0.3, 0.6, 0.0, 0.4, 0.0]),
    )


def _sample_box_points(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    spacing: float = 0.012,
) -> np.ndarray:
    xs = np.arange(lo[0], hi[0] + 1e-6, spacing)
    ys = np.arange(lo[1], hi[1] + 1e-6, spacing)
    zs = np.arange(lo[2], hi[2] + 1e-6, spacing)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])


def _make_obs(
    q: np.ndarray,
    dq: np.ndarray | None = None,
    *,
    effort: np.ndarray | None = None,
    gripper_width_m: float | None = None,
    timestamp_ns: int = 0,
    control_hz: float = 20.0,
) -> RobotObservation:
    q_arr = np.asarray(q, dtype=np.float64)
    dq_arr = np.zeros_like(q_arr) if dq is None else np.asarray(dq, dtype=np.float64)
    gw = None if gripper_width_m is None else np.array([float(gripper_width_m)], dtype=np.float64)
    return RobotObservation(
        timestamp_ns=timestamp_ns,
        q=q_arr,
        dq=dq_arr,
        effort=None if effort is None else np.asarray(effort, dtype=np.float64),
        gripper_width_m=gw,
        control_hz=control_hz,
    )


# ---------------------------------------------------------------------------
# 1. ESDFBuilder tests
# ---------------------------------------------------------------------------


def test_esdf_build_speed_accuracy_and_gradient():
    # Vertical wall at y in [-0.02, 0.02], x in [0.15, 0.55], z in [0.0, 0.30] + table at z=0.0.
    wall_pts = _sample_box_points((0.15, -0.015, 0.0), (0.55, 0.015, 0.30), spacing=0.015)
    bounds = (np.array([-0.15, -0.45, -0.06]), np.array([0.75, 0.45, 0.54]))

    # Warm up lazy scipy import once, then time 60x60x40 workspace build.
    _ = ESDFBuilder.build(wall_pts, table_z_m=0.0, voxel_size=0.015, bounds=bounds)
    t0 = time.perf_counter()
    esdf = ESDFBuilder.build(wall_pts, table_z_m=0.0, voxel_size=0.015, bounds=bounds)
    build_ms = (time.perf_counter() - t0) * 1000.0

    assert esdf.esdf_m.shape == (60, 60, 40)
    assert build_ms < 15.0, f"60x60x40 ESDF build took {build_ms:.2f} ms (limit 15 ms)"

    # Inside wall and below table must be negative.
    assert ESDFBuilder.query_trilinear(esdf, np.array([0.35, 0.0, 0.15])) < 0.0
    assert ESDFBuilder.query_trilinear(esdf, np.array([0.35, 0.25, -0.02])) < 0.0

    # Outside wall (y = +0.165, x = 0.35, z = 0.20): distance to wall face (~0.015) ~ 0.15 m.
    d_pos = ESDFBuilder.query_trilinear(esdf, np.array([0.35, 0.165, 0.20]))
    assert 0.12 <= d_pos <= 0.18

    # Above table (far from wall, x = 0.0, y = 0.30, z = 0.12): distance to table ~ 0.12 m.
    d_table = ESDFBuilder.query_trilinear(esdf, np.array([0.0, 0.30, 0.12]))
    assert abs(d_table - 0.12) < 0.02

    # Gradient must point AWAY from the wall (+y on +y side, -y on -y side) and +z above table.
    g_right = ESDFBuilder.esdf_gradient(esdf, np.array([0.35, 0.12, 0.18]))
    g_left = ESDFBuilder.esdf_gradient(esdf, np.array([0.35, -0.12, 0.18]))
    g_table = ESDFBuilder.esdf_gradient(esdf, np.array([0.0, 0.30, 0.10]))

    assert g_right[1] > 0.85 and abs(np.linalg.norm(g_right) - 1.0) < 0.2
    assert g_left[1] < -0.85 and abs(np.linalg.norm(g_left) - 1.0) < 0.2
    assert g_table[2] > 0.85

    # Exact Euclidean inflation shifts signed distance by -inflation_m.
    esdf_inf = ESDFBuilder.build(
        wall_pts, table_z_m=0.0, voxel_size=0.015, bounds=bounds, inflation_m=0.03
    )
    d_inf = ESDFBuilder.query_trilinear(esdf_inf, np.array([0.35, 0.165, 0.20]))
    assert abs((d_pos - d_inf) - 0.03) < 1e-4

    # Capsule clearance: intersecting vs clear.
    hit_clear = ESDFBuilder.capsule_clearance(
        esdf, [(np.array([0.35, -0.05, 0.15]), np.array([0.35, 0.05, 0.15]), 0.02)]
    )
    free_clear = ESDFBuilder.capsule_clearance(
        esdf, [(np.array([0.35, 0.22, 0.25]), np.array([0.35, 0.30, 0.25]), 0.02)]
    )
    assert hit_clear < 0.0
    assert free_clear > 0.10


# ---------------------------------------------------------------------------
# 2. MotionPlanner tests (direct, divider wall, attached object, Cartesian, self-collision)
# ---------------------------------------------------------------------------


def test_motion_planner_direct_fast_path():
    morph = _make_6dof_arm()
    esdf = ESDFBuilder.build(np.empty((0, 3)), table_z_m=0.0, voxel_size=0.02)
    planner = MotionPlanner(morph, esdf=esdf)

    q_start = np.array([-0.3, 0.4, 0.7, 0.0, 0.4, 0.0])
    q_goal = np.array([0.3, 0.4, 0.7, 0.0, 0.4, 0.0])
    traj = planner.plan(q_start, q_goal, min_clearance_m=0.01)

    assert traj.success
    assert traj.planner == "direct"
    assert traj.min_clearance_m >= 0.01
    assert traj.planning_s < 0.05
    np.testing.assert_allclose(traj.waypoints[0], q_start)
    np.testing.assert_allclose(traj.waypoints[-1], q_goal)


def test_nearest_equivalent_respects_turn_limits_and_slides():
    from dataclasses import replace

    arm = _make_6dof_arm()
    joints = list(arm.arm_joints)
    joints[0] = replace(joints[0], lower=-math.tau, upper=math.tau)
    joints[1] = replace(joints[1], joint_type="prismatic", lower=-8., upper=8.)
    joints[3] = replace(joints[3], joint_type="continuous", lower=-math.tau, upper=math.tau)
    planner = MotionPlanner(replace(arm, arm_joints=tuple(joints)))
    target = np.array([-6.15, -6.2, 2.1, 6.1, .2, .1])
    current = np.array([6.15, 6.2, -2.1, -.1, .2, .1])
    # Joint 0's nearest two-turn shift crosses its upper stop. One turn fits.
    # A slide and a narrow elbow must retain their original coordinates.
    near = planner.nearest_equivalent_q(target, current)
    np.testing.assert_allclose(near - target, [math.tau, 0., 0., -math.tau, 0., 0.])
    assert planner._within_limits(near)
    np.testing.assert_allclose(planner.forward_kinematics(near).R,
                               planner.forward_kinematics(target).R, atol=1e-12)
    np.testing.assert_allclose(planner.forward_kinematics(near).p,
                               planner.forward_kinematics(target).p, atol=1e-12)


def test_restarted_ik_shortens_wrist_transit_but_exact_joint_goal_is_preserved():
    from dataclasses import replace

    arm = _make_6dof_arm()
    wrist = replace(arm.arm_joints[-1], lower=-math.tau, upper=math.tau)
    home = arm.home_q.copy()
    home[-1] = -.1
    planner = MotionPlanner(replace(arm, arm_joints=(*arm.arm_joints[:-1], wrist), home_q=home),
                            check_self_collision=False)
    start = home.copy()
    start[-1] = math.tau - .2
    # Limit the first solve to one evaluation so only the home restart converges.
    target = planner.forward_kinematics(home)
    goal, ok, _ = planner._kin.solve_ik(target, start, max_iters=1, restarts=0)
    assert ok and goal[-1] == pytest.approx(math.tau - .1)
    short = planner.plan(start, goal)
    assert short.success and len(short.waypoints) <= 3
    explicit = planner.plan(start, home)
    assert explicit.success
    np.testing.assert_allclose(explicit.waypoints[-1], home)


def _slide_and_divider():
    from dataclasses import replace

    # A two-axis slide carries a sphere above a table with a low divider.
    arm = _make_6dof_arm()
    joints = tuple(
        JointSpec(name, "prismatic", axis, Transform.identity(), 0., .30, i)
        for i, (name, axis) in enumerate(zip(("x", "z"), np.eye(3)[::2]))
    )
    cap = LinkCapsule(1, np.zeros(3), np.zeros(3), .010)
    morph = replace(arm, arm_joints=joints, capsules=(cap,), home_q=None,
                    hand=replace(arm.hand, tcp_offset=np.zeros(3)))
    wall = _sample_box_points((.14, -.03, 0.), (.15, .03, .075), spacing=.005)
    field = ESDFBuilder.build(wall, table_z_m=0., voxel_size=.005,
                              bounds=(np.array([-.1, -.1, -.05]), np.array([.4, .1, .4])))
    return morph, field


def test_final_shortcuts_remove_bends_without_cutting_the_payload_corner():
    planner = MotionPlanner(*_slide_and_divider())
    t = np.linspace(0., 1., 33)
    arc = np.column_stack((.28 * t, .06 + .11 * np.sin(math.pi * t)))
    opts = dict(esdf=planner.esdf, attached_radius_m=.025, min_clearance_m=.008,
                check_step=.01)
    assert not planner._path_clearance(arc[[0, -1]], **opts)[0]
    corners = planner._shortcut_path(list(arc), **opts)
    assert 2 < len(corners) < len(arc) // 2
    dense = planner._resample_polyline(corners, max_step_rad=.004)
    np.testing.assert_allclose(dense[[0, -1]], arc[[0, -1]])
    assert np.max(np.linalg.norm(np.diff(dense, axis=0), axis=1)) <= .004 + 1e-12
    assert all(np.any(np.all(dense == c, axis=1)) for c in corners)
    assert planner._path_clearance(dense, **opts)[0]


def test_carried_sphere_can_only_escape_shallow_scene_overlap():
    planner = MotionPlanner(*_slide_and_divider())
    field = planner.esdf
    radius = .0469
    start, lift = np.array([0., .0226]), np.array([0., .10])
    assert planner.state_clearance(start) > .008
    direct = planner.plan(start, lift, attached_radius_m=radius)
    assert direct.success and direct.planner == "direct"
    assert direct.min_clearance_m == pytest.approx(-.0243)
    for a, b in (([0., .021], lift), (start, [0., .028]), (start, [0., .050]),
                 ([0., .050], lift), (start, [0., .31])):
        result = planner.plan(a, b, attached_radius_m=radius)
        assert not result.success and result.iterations == 0

    # Reject initial worsening, a plateau, and loss of margin after escaping.
    for heights in ((.0226, .02, .1), (.0226, .03, .03, .1), (.0226, .08, .05, .1)):
        path = np.column_stack((np.zeros(len(heights)), heights))
        ok, _ = planner._path_clearance(path, esdf=field, attached_radius_m=radius,
                                       min_clearance_m=.008, check_step=.01, allow_escape=True)
        assert not ok

    goal = np.array([.28, .09])
    detour = planner.plan(start, goal, attached_radius_m=radius)
    assert detour.success and detour.planner.startswith("rrt_connect")
    np.testing.assert_allclose(detour.waypoints[[0, -1]], [start, goal])
    samples = np.concatenate([np.linspace(a, b, 41, endpoint=False)
                              for a, b in zip(detour.waypoints, detour.waypoints[1:])])
    gaps = planner._clearances(samples, field, radius)
    clear = np.flatnonzero(gaps >= .008)[0]
    assert np.all(np.diff(gaps[:clear + 1]) > 0) and np.all(gaps[clear:] >= .008)


def test_idle_uses_open_jaw_escape_and_rechecks_the_reverse_corridor(monkeypatch):
    from types import SimpleNamespace

    from rua.engine import UniversalGraspPlaceEngine
    from rua.types import PlannedTrajectory

    arm, field = _slide_and_divider()
    hal = SimpleNamespace(capabilities=SimpleNamespace(live_physics=True))
    engine = UniversalGraspPlaceEngine(hal, arm)
    engine.esdf = field
    executed = []

    def capture(obs, waypoints, **kwargs):
        executed.append(waypoints)
        return obs, None

    monkeypatch.setattr(engine, "_execute_waypoints", capture)
    opened = arm.hand.max_aperture_m
    idle = dict(phase="idle", grip_width_m=opened)
    _, clearance, _ = engine._plan_and_move(_make_obs([0., .0096]), np.array([0., .1]), **idle)
    assert clearance == pytest.approx(-.0004)
    with pytest.raises(RuntimeError, match="no_safe_idle_path"):
        engine._plan_and_move(_make_obs([0., .005]), np.array([0., .1]), **idle)

    # Both ends clear the table, but a straight return crosses the divider.
    home, pre = np.array([.28, .0266]), np.array([0., .020])
    engine._plan_and_move(_make_obs(home), pre, grip_width_m=opened)
    approach = executed[-1]
    blocked = PlannedTrajectory(np.stack([pre, home]), .01, .0, "rrt_connect", False)
    monkeypatch.setattr(engine.planner, "plan", lambda *args, **kw: blocked)
    engine._plan_and_move(_make_obs(pre), home, **idle)
    np.testing.assert_allclose(executed[-1][1:-1], approach[::-1])
    engine._approach_path = np.stack([home, pre])
    with pytest.raises(RuntimeError, match="no_safe_idle_path"):
        engine._plan_and_move(_make_obs(pre), home, **idle)


def test_home_capsule_overlap_is_pair_specific_and_cannot_deepen():
    from dataclasses import replace

    arm = _make_6dof_arm()
    home = np.zeros(arm.dof)
    # Centers are 50 mm apart at home, with 4.31 mm of proxy overlap.
    a, b = np.array([0.03, 0., 0.36]), np.zeros(3)
    shoulder = LinkCapsule(0, a, a, 0.027155)
    elbow = LinkCapsule(2, b, b, 0.027155)
    morph = replace(arm, capsules=(shoulder, elbow), home_q=home)
    planner = MotionPlanner(morph)
    away, deeper = home.copy(), home.copy()
    away[1], deeper[1] = -0.2, 0.01
    assert planner.state_clearance(home) > 0
    assert planner.plan(home, away).success
    assert planner.state_clearance(deeper) < 0
    assert not planner.plan(deeper, away, min_clearance_m=0.).success
    field = ESDFBuilder.build(None, table_z_m=0.)
    assert not planner.plan(deeper, away, esdf=field).success
    assert planner.state_clearance(home, attached_radius_m=0.5) < 0

    # A different capsule on the same link must not inherit the allowance.
    other = replace(shoulder, radius=0.022)
    extra = MotionPlanner(replace(morph, capsules=(shoulder, elbow, other)))
    assert extra.state_clearance(home) == pytest.approx(0.000845)
    # The same overlap across three links, and a deep home overlap, both block.
    base = replace(shoulder, link_index=-1, p0=a + [0, 0, 0.14], p1=a + [0, 0, 0.14])
    for first in (base, replace(shoulder, radius=0.04)):
        blocked = MotionPlanner(replace(morph, capsules=(first, elbow)))
        assert blocked.state_clearance(home) < 0


def test_motion_planner_avoids_tall_divider_wall_and_carried_object():
    morph = _make_6dof_arm()
    # Tall divider wall along y=0 separating left (y<0) and right (y>0) workspace.
    wall_pts = _sample_box_points((0.18, -0.02, 0.0), (0.65, 0.02, 0.52), spacing=0.015)
    bounds = (np.array([-0.25, -0.55, -0.06]), np.array([0.75, 0.55, 0.90]))
    esdf = ESDFBuilder.build(wall_pts, table_z_m=0.0, voxel_size=0.015, bounds=bounds)
    planner = MotionPlanner(morph, esdf=esdf)

    # Start on right side (+y), goal on left side (-y), arm reaching forward beside the tall wall.
    q_start = np.array([0.65, 0.70, 0.90, 0.0, 0.35, 0.0])
    q_goal = np.array([-0.65, 0.70, 0.90, 0.0, 0.35, 0.0])

    # Endpoints themselves must be collision-free.
    assert planner.state_clearance(q_start) > 0.015
    assert planner.state_clearance(q_goal) > 0.015

    # Prove straight-line joint interpolation COLLIDES with the divider wall!
    mid_clearances = [
        planner.state_clearance(q_start + t * (q_goal - q_start))
        for t in np.linspace(0.0, 1.0, 21)
    ]
    assert min(mid_clearances) < -0.02, "Straight-line interpolation must hit the divider wall"

    # RRT-Connect + CHOMP-lite must find a smooth collision-free route over/around the wall!
    traj = planner.plan(
        q_start,
        q_goal,
        min_clearance_m=0.01,
        max_iters=600,
        step_rad=0.20,
        smooth=True,
        seed=7,
    )
    assert traj.success
    assert traj.planner == "rrt_connect+chomp_lite"
    assert traj.min_clearance_m >= 0.01
    assert traj.planning_s < 0.5, f"Planning took {traj.planning_s:.3f}s (limit 0.5s)"
    np.testing.assert_allclose(traj.waypoints[0], q_start)
    np.testing.assert_allclose(traj.waypoints[-1], q_goal)

    # Independently verify dense interpolated path clearance.
    for i in range(len(traj.waypoints) - 1):
        for frac in (0.0, 0.5, 1.0):
            q_chk = traj.waypoints[i] + frac * (traj.waypoints[i + 1] - traj.waypoints[i])
            assert planner.state_clearance(q_chk) >= 0.009

    # Now test attached_radius_m: a bulky carried object must avoid a low shelf overhang
    # that the bare hand clears directly!
    q_left = np.array([0.55, 0.45, 0.95, 0.0, 0.20, 0.0])
    q_right = np.array([-0.55, 0.45, 0.95, 0.0, 0.20, 0.0])
    mid_tcp = planner.forward_kinematics(0.5 * (q_left + q_right)).p
    bar_z_lo = float(mid_tcp[2]) + 0.065
    bar_pts = _sample_box_points(
        (float(mid_tcp[0]) - 0.08, -0.05, bar_z_lo),
        (float(mid_tcp[0]) + 0.08, 0.05, bar_z_lo + 0.06),
        spacing=0.015,
    )
    esdf_bar = ESDFBuilder.build(bar_pts, table_z_m=0.0, voxel_size=0.015, bounds=bounds)
    planner_bar = MotionPlanner(morph, esdf=esdf_bar)

    carried_r = 0.095
    bare_mid = min(
        planner_bar.state_clearance(q_left + t * (q_right - q_left), attached_radius_m=0.0)
        for t in np.linspace(0.0, 1.0, 21)
    )
    carried_mid = min(
        planner_bar.state_clearance(q_left + t * (q_right - q_left), attached_radius_m=carried_r)
        for t in np.linspace(0.0, 1.0, 21)
    )
    assert bare_mid >= 0.01
    assert carried_mid < -0.01, "Carried object must collide with overhang on direct path"

    traj_bare = planner_bar.plan(q_left, q_right, min_clearance_m=0.01, attached_radius_m=0.0)
    assert traj_bare.success and traj_bare.planner == "direct"

    traj_carried = planner_bar.plan(
        q_left,
        q_right,
        min_clearance_m=0.01,
        attached_radius_m=carried_r,
        max_iters=600,
        seed=3,
    )
    assert traj_carried.success
    assert traj_carried.planner == "rrt_connect+chomp_lite"
    assert traj_carried.min_clearance_m >= 0.01
    for wp in traj_carried.waypoints:
        assert planner_bar.state_clearance(wp, attached_radius_m=carried_r) >= 0.01


def test_motion_planner_cartesian_waypoints_and_mplib_lazy():
    morph = _make_6dof_arm()
    esdf = ESDFBuilder.build(np.empty((0, 3)), table_z_m=0.0, voxel_size=0.02)
    planner = MotionPlanner(morph, esdf=esdf)

    q_start = np.array([0.0, 0.35, 0.80, 0.0, 0.45, 0.0])
    p1 = planner.forward_kinematics(np.array([0.25, 0.45, 0.85, 0.15, 0.35, -0.15]))
    p2 = planner.forward_kinematics(np.array([0.30, 0.55, 0.95, 0.10, 0.35, -0.10]))

    traj = planner.plan_cartesian_waypoints(
        [p1, p2], q_start, min_clearance_m=0.008, seed=0
    )
    assert traj.success
    assert traj.min_clearance_m >= 0.008
    t_end = planner.forward_kinematics(traj.waypoints[-1])
    assert float(np.linalg.norm(t_end.p - p2.p)) < 0.012

    # Self-collision check: folding elbow + wrist back onto base pedestal reduces clearance.
    q_folded = np.array([0.0, 0.1, 2.2, 0.0, 2.0, 0.0])
    assert planner.state_clearance(q_folded, esdf=None) < planner.state_clearance(q_start, esdf=None)

    # MPLibPlanner must fail gracefully with ImportError if mplib is absent (never at import time).
    try:
        import mplib  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError):
            MPLibPlanner(morph, urdf_path="dummy.urdf")


# ---------------------------------------------------------------------------
# 3. DisturbanceMonitor tests (nominal noise + all 4 disturbance types)
# ---------------------------------------------------------------------------


def test_disturbance_monitor_zero_false_positives_on_noisy_nominal_tracking():
    rng = np.random.default_rng(42)
    monitor = DisturbanceMonitor(MonitorConfig(arm_dof=6, gripper_index=6))
    monitor.set_table_baseline(np.array([0.0, 0.0, 1.0]), 0.0)

    q = np.array([0.0, 0.2, 0.5, 0.0, 0.3, 0.0, 0.07], dtype=np.float64)
    events = []
    for t in range(90):
        phase = "approach" if t < 30 else ("carry" if t < 60 else "place")
        target = np.array(
            [0.4 * math.sin(t * 0.08), 0.2 + 0.2 * math.cos(t * 0.08), 0.5, 0.0, 0.3, 0.0, 0.07]
        )
        if phase == "carry":
            target[6] = 0.042
        # Realistic first-order servo tracking + sensor noise.
        dq_true = 3.0 * (target - q)
        q = q + 0.35 * (target - q)
        q_noisy = q + rng.normal(0.0, 0.0015, size=7)
        q_noisy[6] = max(0.0, q[6] + float(rng.normal(0.0, 0.0008)))
        dq_noisy = dq_true + rng.normal(0.0, 0.004, size=7)
        eff = np.abs(target - q) * 2.0 + rng.normal(0.0, 0.05, size=7)
        eff[6] = 4.0 + float(rng.normal(0.0, 0.12)) if phase == "carry" else 0.1

        # Noisy table estimate within tolerance (< 4 deg, < 15 mm).
        noisy_n = np.array([rng.normal(0.0, 0.008), rng.normal(0.0, 0.008), 1.0])
        noisy_z = float(rng.normal(0.0, 0.002))

        obs = _make_obs(
            q_noisy,
            dq_noisy,
            effort=eff,
            gripper_width_m=float(q_noisy[6]),
            timestamp_ns=(t + 1) * 50_000_000,
        )
        ev = monitor.update(
            obs,
            last_action=target,
            phase=phase,
            table_normal=noisy_n,
            table_z_m=noisy_z,
        )
        if ev is not None:
            events.append(ev)

    assert events == [], f"Unexpected false positives on noisy nominal tracking: {events}"


def test_disturbance_monitor_detects_all_four_fault_types():
    # (a) Drop & slip detection during carry (with debounce!).
    mon_drop = DisturbanceMonitor(MonitorConfig(arm_dof=6, gripper_index=6, drop_debounce_ticks=2))
    q_hold = np.array([0.1, 0.2, 0.4, 0.0, 0.2, 0.0, 0.042])
    assert mon_drop.update(
        _make_obs(q_hold, effort=np.array([0.2] * 6 + [5.0]), gripper_width_m=0.042, timestamp_ns=1),
        last_action=q_hold,
        phase="carry",
    ) is None
    # Single-tick glitch must NOT fire due to debounce.
    q_dropped = q_hold.copy()
    q_dropped[6] = 0.003
    assert mon_drop.update(
        _make_obs(q_dropped, effort=np.array([0.2] * 6 + [0.1]), gripper_width_m=0.003, timestamp_ns=2),
        last_action=q_hold,
        phase="carry",
    ) is None
    # Second consecutive collapsed tick MUST fire drop.
    ev_drop = mon_drop.update(
        _make_obs(q_dropped, effort=np.array([0.2] * 6 + [0.1]), gripper_width_m=0.003, timestamp_ns=3),
        last_action=q_hold,
        phase="carry",
    )
    assert ev_drop is not None and ev_drop.kind == "drop"

    # Slip variant: sustained jaw-width jump while closed without hitting min_aperture_m.
    mon_slip = DisturbanceMonitor(MonitorConfig(arm_dof=6, gripper_index=6, drop_debounce_ticks=2))
    mon_slip.update(
        _make_obs(q_hold, effort=np.array([0.2] * 6 + [4.0]), gripper_width_m=0.042, timestamp_ns=1),
        last_action=q_hold,
        phase="carry",
    )
    q_slipped = q_hold.copy()
    q_slipped[6] = 0.055
    ev_slip = None
    for t in range(3):
        ev = mon_slip.update(
            _make_obs(q_slipped, effort=np.array([0.2] * 6 + [4.0]), gripper_width_m=0.055, timestamp_ns=t + 2),
            last_action=q_hold,
            phase="carry",
        )
        if ev is not None:
            ev_slip = ev
            break
    assert ev_slip is not None and ev_slip.kind == "slip"

    # Effort-drop variant: position-controlled jaw stays fixed while grip load disappears.
    mon_eff = DisturbanceMonitor(MonitorConfig(arm_dof=6, gripper_index=6, drop_debounce_ticks=2))
    mon_eff.update(
        _make_obs(q_hold, effort=np.array([0.2] * 6 + [6.0]), gripper_width_m=0.042, timestamp_ns=1),
        last_action=q_hold,
        phase="carry",
    )
    ev_eff = None
    for t in range(3):
        ev = mon_eff.update(
            _make_obs(q_hold, effort=np.array([0.2] * 6 + [0.3]), gripper_width_m=0.042, timestamp_ns=t + 2),
            last_action=q_hold,
            phase="carry",
        )
        if ev is not None:
            ev_eff = ev
            break
    assert ev_eff is not None and ev_eff.kind == "drop" and ev_eff.detail["cause"] == "effort_drop"

    # (b) Stall detection during approach (high tracking error + low velocity).
    mon_stall = DisturbanceMonitor(MonitorConfig(arm_dof=6, gripper_index=6, stall_debounce_ticks=3))
    q_stuck = np.zeros(7)
    q_cmd = np.array([0.4, 0.3, 0.0, 0.0, 0.0, 0.0, 0.07])
    ev_stall = None
    for t in range(4):
        ev = mon_stall.update(
            _make_obs(q_stuck, dq=np.full(7, 0.002), timestamp_ns=(t + 1) * 50_000_000),
            last_action=q_cmd,
            phase="approach",
        )
        if ev is not None:
            ev_stall = ev
            break
    assert ev_stall is not None and ev_stall.kind == "obstruction"

    # (c) Motor fault / rewiring detection (negative cosine alignment).
    mon_motor = DisturbanceMonitor(
        MonitorConfig(arm_dof=6, gripper_index=6, motor_fault_debounce_ticks=3)
    )
    q_cur = np.zeros(7)
    ev_motor = None
    for t in range(5):
        cmd = q_cur + np.array([0.15, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0])
        if t == 0:
            mon_motor.update(_make_obs(q_cur, timestamp_ns=10), last_action=cmd, phase="approach")
        else:
            # Inverted wiring: joints move opposite to command!
            q_cur = q_cur - np.array([0.05, 0.035, 0.0, 0.0, 0.0, 0.0, 0.0])
            ev_motor = mon_motor.update(
                _make_obs(q_cur, dq=np.array([-1.0, -0.7, 0, 0, 0, 0, 0]), timestamp_ns=(t + 1) * 50_000_000),
                last_action=cmd,
                phase="approach",
            )
            if ev_motor is not None:
                break
    assert ev_motor is not None and ev_motor.kind == "motor_fault"
    assert 0 in ev_motor.detail["inverted_joints"]

    # (d) Camera bump detection (tilted normal > 4 deg or dz > 15 mm).
    mon_cam = DisturbanceMonitor()
    mon_cam.set_table_baseline(np.array([0.0, 0.0, 1.0]), 0.0)
    assert mon_cam.check_camera_bump(np.array([0.01, 0.0, 0.9999]), 0.002, timestamp_ns=10) is None
    tilt_rad = math.radians(8.0)
    ev_cam = mon_cam.check_camera_bump(
        np.array([math.sin(tilt_rad), 0.0, math.cos(tilt_rad)]), 0.025, timestamp_ns=20
    )
    assert ev_cam is not None and ev_cam.kind == "camera_bump"
    assert ev_cam.detail["angle_deg"] > 7.5 and ev_cam.detail["dz_m"] > 0.02


# ---------------------------------------------------------------------------
# 4. RecoveryStrategy live non-paused state machine tests
# ---------------------------------------------------------------------------


def test_recovery_strategy_all_handlers_and_escalation():
    morph = _make_6dof_arm()
    esdf = ESDFBuilder.build(np.empty((0, 3)), table_z_m=0.0, voxel_size=0.02)
    planner = MotionPlanner(morph, esdf=esdf)

    mug_fallen = PerceivedObject(
        object_id="mug",
        points=np.array([[0.32, 0.05, 0.04], [0.34, 0.06, 0.06]]),
        normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        centroid=np.array([0.33, 0.055, 0.05]),
        bbox_min=np.array([0.30, 0.02, 0.00]),
        bbox_max=np.array([0.36, 0.09, 0.08]),
        obb_center=np.array([0.33, 0.055, 0.04]),
        obb_axes=np.eye(3),
        obb_extents=np.array([0.06, 0.07, 0.08]),
        mean_rgb=np.array([180.0, 60.0, 40.0]),
        color_name="red",
        label="mug",
    )

    class StubPerceiver:
        def __init__(self) -> None:
            self.calls = 0

        def perceive(self, obs: RobotObservation, morphology=None) -> SceneSnapshot:
            self.calls += 1
            return SceneSnapshot(
                timestamp_ns=obs.timestamp_ns,
                table_z_m=0.0,
                table_normal=np.array([0.0, 0.0, 1.0]),
                objects=(mug_fallen,),
                obstacle_points=np.empty((0, 3)),
                all_scene_points=mug_fallen.points,
            )

    class StubGraspSynth:
        def __init__(self) -> None:
            self.calls = 0

        def synthesize(self, obj: PerceivedObject, scene=None, hand=None) -> list[GraspCandidate]:
            self.calls += 1
            q_reach = np.array([0.15, 0.65, 1.10, 0.0, 0.45, 0.0])
            pose = planner.forward_kinematics(q_reach)
            pre = Transform(pose.p + np.array([0.0, 0.0, 0.07]), pose.R)
            return [
                GraspCandidate(
                    pose=pose,
                    pregrasp_pose=pre,
                    width_m=0.075,
                    close_width_m=0.032,
                    score=0.9,
                    antipodal_score=0.9,
                    clearance_score=0.9,
                    com_score=0.9,
                    strategy="antipodal_6dof",
                    object_id=obj.object_id,
                )
            ]

    class StubCalibrator:
        def __init__(self) -> None:
            self.calls = 0

        def recalibrate_wrist_camera(self, obs=None, hal=None, morphology=None) -> CameraCalibration:
            self.calls += 1
            return CameraCalibration(
                intrinsics=np.eye(3),
                extrinsics=np.eye(4),
                frame="wrist",
                residual_m=0.002,
                inlier_ratio=0.95,
                method="plane_handeye",
            )

    class StubWiringWatcher:
        def __init__(self) -> None:
            self.calls = 0

        def reidentify(self, hal=None, obs=None) -> ActuatorMap:
            self.calls += 1
            return ActuatorMap(
                permutation=np.arange(6),
                signs=np.ones(6),
                gains=np.ones(6),
            )

    perceiver = StubPerceiver()
    grasp_synth = StubGraspSynth()
    calibrator = StubCalibrator()
    watcher = StubWiringWatcher()
    monitor = DisturbanceMonitor()
    ctx = SkillContext(
        morphology=morph,
        planner=planner,
        perceiver=perceiver,
        grasp_synthesizer=grasp_synth,
        camera_calibrator=calibrator,
        wiring_watcher=watcher,
        monitor=monitor,
        target_object_id="mug",
        esdf=esdf,
        q_goal=np.array([0.2, 0.5, 0.9, 0.0, 0.4, 0.0]),
        max_local_retries=2,
    )
    q_cur = np.array([0.0, 0.4, 0.8, 0.0, 0.4, 0.0, 0.03])
    for k in range(5):
        ctx.record_q(q_cur - np.array([0.04 * (4 - k), 0, 0, 0, 0, 0, 0]))

    strategy = RecoveryStrategy()

    # 1) Drop recovery: open -> retract -> relocalize -> resynthesize -> replan.
    drop_ev = DisturbanceEvent("drop", 0.9, step=10, timestamp_ns=1_000_000_000)
    strategy.start(drop_ev, _make_obs(q_cur, gripper_width_m=0.003, timestamp_ns=1_000_000_000), ctx)
    ticks = 0
    while strategy.is_active:
        time.sleep(0.001)
        ticks += 1
        out = strategy.step(
            _make_obs(q_cur, gripper_width_m=float(q_cur[-1]), timestamp_ns=1_000_000_000 + ticks * 50_000_000),
            ctx,
        )
        q_cur = out.action
        if out.done:
            break
    assert ticks >= 3
    assert perceiver.calls == 1 and grasp_synth.calls == 1
    assert ctx.receipts[-1].outcome == "recovered"
    assert not ctx.receipts[-1].escalate_to_agent
    assert "open_gripper" in ctx.receipts[-1].actions_taken
    assert "resynthesize_grasp" in ctx.receipts[-1].actions_taken

    # 2) Stall recovery: backoff -> rebuild ESDF -> increase clearance -> replan.
    prev_clear = ctx.min_clearance_m
    stall_ev = DisturbanceEvent("stall", 0.7, step=20, timestamp_ns=2_000_000_000)
    strategy.start(stall_ev, _make_obs(q_cur, timestamp_ns=2_000_000_000), ctx)
    while strategy.is_active:
        time.sleep(0.001)
        out = strategy.step(_make_obs(q_cur, timestamp_ns=2_100_000_000), ctx)
        q_cur = out.action
        if out.done:
            break
    assert ctx.min_clearance_m > prev_clear
    assert ctx.receipts[-1].outcome == "recovered"
    assert "backoff_trajectory" in ctx.receipts[-1].actions_taken

    def finish_async(start):
        for i in range(1, 500):
            out = strategy.step(_make_obs(q_cur, timestamp_ns=start + 50_000_000 * i), ctx)
            if out.done:
                assert ctx.receipts[-1].recovery_steps == i
                return out
            time.sleep(0.001)
        pytest.fail("Recovery worker did not publish its result")

    # 3) Camera bump recovery: triggers recalibrate_wrist_camera.
    cam_ev = DisturbanceEvent("camera_bump", 0.8, step=30, timestamp_ns=3_000_000_000)
    strategy.start(cam_ev, _make_obs(q_cur, timestamp_ns=3_000_000_000), ctx)
    out = finish_async(3_000_000_000)
    assert out.done and calibrator.calls == 1
    assert ctx.receipts[-1].outcome == "recovered"

    # 4) Motor fault recovery: triggers wiring_watcher.reidentify.
    mot_ev = DisturbanceEvent("motor_fault", 0.9, step=40, timestamp_ns=4_000_000_000)
    strategy.start(mot_ev, _make_obs(q_cur, timestamp_ns=4_000_000_000), ctx)
    out = finish_async(4_000_000_000)
    assert out.done and watcher.calls == 1
    assert isinstance(ctx.metadata["actuator_map"], ActuatorMap)
    assert ctx.receipts[-1].outcome == "recovered"

    # 5) Exceeding local retry budget MUST escalate cleanly to slow-brain Agent.
    for extra_attempt in range(2):
        ev_extra = DisturbanceEvent("drop", 0.9, step=50 + extra_attempt, timestamp_ns=5_000_000_000)
        strategy.start(ev_extra, _make_obs(q_cur, timestamp_ns=5_000_000_000), ctx)
        while strategy.is_active:
            time.sleep(0.001)
            out = strategy.step(_make_obs(q_cur, timestamp_ns=5_100_000_000), ctx)
            if out.done:
                break
    assert ctx.receipts[-1].outcome == "escalated"
    assert ctx.receipts[-1].escalate_to_agent is True


# ---------------------------------------------------------------------------
# 5. Manipulation primitives + Pipeline + EventPolicy live execution test
# ---------------------------------------------------------------------------


def test_manipulation_registry_pipeline_and_live_drop_event():
    now_ns = [0]

    def clock() -> int:
        return now_ns[0]

    hal = DummyTableHAL(dof=7, control_hz=20.0, clock_ns=clock)
    try:
        runtime = ManipulationRuntime()
        reg = manipulation_registry(runtime)

        source = """tune(speed=0.5, clearance_mm=15)
def on_event(event, state, params):
    if event['kind'] == 'drop':
        recover(strategy_id=1, retreat_mm=90, speed=0.4)
        grasp('mug', approach_tilt_deg=20)
        place('tray', clearance_mm=15)
sense(mode=0, voxel_mm=20)
calibrate(target_mode=0)
move_pose(x=0.1, y=0.05, z=0.25, clearance_mm=15, speed=0.6, safe=1)
grasp('mug', approach_tilt_deg=30, squeeze_mm=4, lift_mm=100)
place('tray', clearance_mm=15, release_slow=1, retreat_mm=80)"""

        pipeline = compile_pipeline(source, hal, registry=reg)
        # Verify AST plan round-trips cleanly.
        assert compile_pipeline(as_source(pipeline.plan), hal, registry=reg).plan == pipeline.plan

        obs = hal.reset(seed=0)
        injected_drop = False
        steps = 0
        while not pipeline.done and steps < 120:
            # Inject a live sensor-detected drop event as soon as we enter place (carrying mug).
            if not injected_drop and pipeline.current == "place":
                drop_ev = DisturbanceEvent(
                    kind="drop",
                    severity=0.95,
                    step=steps,
                    timestamp_ns=obs.timestamp_ns,
                    detail={"cause": "jaw_collapse"},
                )
                runtime.record_event(drop_ev)
                switched = pipeline.on_event(
                    RecoveryStrategy.to_event_dict(
                        drop_ev, phase="carry", object_id="mug", target_id="tray"
                    ),
                    obs,
                )
                assert switched is True
                assert pipeline.current == "recover"
                injected_drop = True

            cmd = pipeline.step(obs)
            now_ns[0] += 50_000_000  # advance monotonic clock 50 ms (20 Hz live physics)
            obs = hal.step(cmd.action, mode=cmd.mode)
            steps += 1

        assert injected_drop is True
        assert pipeline.done is True
        assert runtime.ctx.esdf is not None  # sense built a real ESDF from DummyTableHAL depth!
        ops = [entry["op"] for entry in runtime.history]
        assert "sense" in ops
        assert "calibrate" in ops
        assert "move_pose" in ops
        assert "recover" in ops
        assert ops.count("grasp") == 2  # initial grasp + post-drop re-grasp!
        assert ops.count("place") == 1  # recovered and completed placement!
        assert len(runtime.ctx.receipts) == 1
        assert runtime.ctx.receipts[0].event_kind == "drop"
        assert runtime.ctx.receipts[0].outcome == "recovered"
    finally:
        hal.close()

# Additional live monitoring and scoring regressions.


@pytest.mark.parametrize("width, kind", [
    (0.002, "drop"), (0.0279, "drop"), (0.028, "slip"),
    (0.036, "slip"), (0.0361, None), (0.0551, "drop"),
])
def test_jaw_thresholds_and_rearming(width, kind):
    monitor = DisturbanceMonitor(MonitorConfig(arm_dof=6, gripper_index=6))
    q = np.zeros(7)
    def tick(w, phase="carry"):
        return monitor.update(_make_obs(q, gripper_width_m=w), phase=phase)
    assert tick(0.040) is None
    assert tick(width) is None
    event = tick(width)
    assert (event.kind if event else None) == kind
    assert tick(0.08, "place") is None
    assert tick(0.005) is None
    assert tick(0.003) is None


def test_live_drop_and_camera_bump_on_panda_sensor_trace():
    # Widths in metres, rounded to 1 mm, after a signed two-finger opening.
    monitor = DisturbanceMonitor(MonitorConfig(arm_dof=7, min_aperture_m=0.0))
    for step, width in enumerate((0.052, 0.061, 0.068, 0.073)):
        obs = _make_obs(np.zeros(9), gripper_width_m=width, timestamp_ns=step * 50_000_000)
        event = monitor.update(obs, phase="carry")
        if step < 3:
            assert event is None
    assert event.kind == "drop" and event.detail["cause"] == "forced_opening"
    assert event.timestamp_ns == 150_000_000
    monitor.set_table_baseline(np.array([0., 0., 1.]), 0.)
    def tilt(theta):
        angle = math.radians(theta)
        return np.array([0., math.sin(angle), math.cos(angle)])
    assert monitor.check_camera_bump(tilt(4.), 0.018) is None
    assert monitor.check_camera_bump(tilt(4.001), 0.).kind == "camera_bump"
    monitor.acknowledge("camera_bump")
    assert monitor.check_camera_bump(tilt(0.), -0.0181).kind == "camera_bump"


@pytest.mark.parametrize("response", ["lag", "blocked", "spike"])
def test_monitored_carry_waits_for_lag_without_masking_obstructions(response):
    from types import SimpleNamespace

    from rua.engine import UniversalGraspPlaceEngine

    commands = []
    goal = np.r_[1.2, np.zeros(5)]

    def step(action, *, mode):
        repeated = bool(commands) and action[0] == commands[-1]
        commands.append(action[0])
        # Slow encoder trace advances 50 mrad/tick against 80 mrad commands.
        q = np.zeros(6)
        if response != "blocked":
            q[0] = min(action[0], .05 * len(commands))
        effort = np.zeros(6)
        if response == "spike" and repeated:
            effort[0] = 160.
        return _make_obs(q, effort=effort)

    caps = SimpleNamespace(live_physics=True, gripper_width_index=None)
    engine = UniversalGraspPlaceEngine(SimpleNamespace(capabilities=caps, step=step), _make_6dof_arm())
    obs, event = engine._move_joint_linear(
        _make_obs(np.zeros(6)), goal, phase="carry", check_monitor=True, settle_ticks=6,
    )
    assert np.any(np.diff(commands) == 0.)
    if response == "lag":
        assert event is None
        np.testing.assert_allclose(obs.q, goal)
    else:
        assert event.kind == "obstruction"
        if response == "blocked":
            assert event.detail["cause"] == "tracking_error"
            assert event.detail["consecutive_ticks"] == engine.monitor.config.stall_debounce_ticks
        else:
            assert event.detail["cause"] == "effort_spike"
            assert np.count_nonzero(np.diff(commands) == 0.) == 1


def test_industrial_arm_gravity_and_moving_obstruction():
    cfg = MonitorConfig(arm_dof=7, effort_spike_threshold=105., stall_debounce_ticks=3)
    monitor = DisturbanceMonitor(cfg)
    q = np.zeros(7)
    for step in range(80):
        q += 0.002
        effort = np.linspace(40., 80., 7) * (-1)**step
        obs = _make_obs(q, dq=np.full(7, 0.04), effort=effort)
        assert not monitor.update_all(obs, phase="approach", last_action=q + 0.01)
    for i in range(3):
        event = monitor.update(obs, phase="carry", last_action=q + 0.2)
        if i < 2:
            assert event is None
    assert event.kind == "obstruction"
    monitor.acknowledge(event.kind)
    spike = _make_obs(q, effort=np.r_[np.zeros(6), -105.1])
    assert monitor.update(spike, phase="carry").detail["cause"] == "effort_spike"


def test_heavy_arm_adaptive_effort_threshold_ignores_nominal_carry_and_catches_collision():
    cfg = MonitorConfig(arm_dof=7, effort_spike_threshold=100., stall_debounce_ticks=3)
    monitor = DisturbanceMonitor(cfg)
    q = np.zeros(7)
    # Heavy 7-DoF arm records ~95 Nm gravity torque (> 0.78 * 100) during free approach.
    for _ in range(10):
        obs = _make_obs(q, dq=np.full(7, 0.05), effort=np.r_[95.0, np.zeros(6)])
        assert monitor.update(obs, phase="approach", last_action=q + 0.01) is None
    # Dynamic carry acceleration up to 180 Nm (< 2.2 * 95 = 209 Nm) does not false-alarm.
    accel = _make_obs(q, dq=np.full(7, 1.2), effort=np.r_[180.0, np.zeros(6)])
    assert monitor.update(accel, phase="carry", last_action=q + 0.04) is None
    # Genuine impact (> 209 Nm) still fires effort_spike immediately.
    impact = _make_obs(q, dq=np.zeros(7), effort=np.r_[220.0, np.zeros(6)])
    event = monitor.update(impact, phase="carry", last_action=q + 0.04)
    assert event is not None and event.kind == "obstruction" and event.detail["cause"] == "effort_spike"


def test_wiring_alarm_and_nonblocking_reidentification():
    from rua.calibration import OnlineWiringWatcher

    wiring = ActuatorMap(np.arange(2), np.ones(2), np.ones(2))
    watcher = OnlineWiringWatcher(wiring, streak_required=2, reid_probes=8)
    monitor = DisturbanceMonitor(MonitorConfig(arm_dof=2), wiring_watcher=watcher)
    q = np.zeros(2)
    monitor.update(_make_obs(q), phase="approach")
    for i in range(1, 6):
        cmd = np.array([0.04, 0.005])
        q -= cmd[::-1]
        obs = _make_obs(q, timestamp_ns=i * 50_000_000)
        event = monitor.update(obs, phase="approach", last_action=cmd, action_mode="joint_delta")
        if event is not None:
            break
    assert event.kind == "motor_fault" and event.detail["cause"] == "wiring_residual"
    ctx = SkillContext(monitor=monitor, wiring_watcher=watcher)
    strategy = RecoveryStrategy()
    strategy.start(event, obs, ctx, onset_timestamp_ns=17)
    for ticks in range(1, 200):
        out = strategy.step(obs, ctx)
        if out.done:
            break
        q = q - (out.action - q)[::-1]
        obs = _make_obs(q, timestamp_ns=obs.timestamp_ns + 50_000_000)
        time.sleep(0.001)
    receipt = strategy.last_receipt
    assert receipt.outcome == "recovered"
    assert receipt.recovery_steps == ticks
    assert receipt.detection_latency_s == (event.timestamp_ns - 17) / 1_000_000_000
    assert np.array_equal(ctx.metadata["actuator_map"].permutation, [1, 0])
    assert np.array_equal(ctx.metadata["actuator_map"].signs, [-1., -1.])


def test_slip_recovery_immutable_receipt_exact_sensor_clock():
    import json
    from dataclasses import FrozenInstanceError

    evidence = {"trace": [np.array([0.040, 0.034])]}
    event = DisturbanceEvent("slip", 0.4, 13, 1_100_000_083, evidence)
    q = np.r_[np.zeros(6), 0.034]
    ctx = SkillContext(phase="carry", morphology=_make_6dof_arm())
    strategy = RecoveryStrategy()
    strategy.start(event, _make_obs(q), ctx, onset_timestamp_ns=900_000_000)
    evidence["trace"][0][:] = 0.0
    first = strategy.step(_make_obs(q, timestamp_ns=1_150_000_083), ctx)
    assert not first.done and 0.004 < first.action[-1] < q[-1]
    assert strategy.step(_make_obs(first.action, timestamp_ns=1_200_000_083), ctx).done
    receipt = ctx.receipts[0]
    assert receipt.detection_latency_s == 0.200000083
    assert receipt.recovery_steps == 2 and ctx.phase == "carry"
    assert receipt.detail["trace"][0] == (0.04, 0.034)
    with pytest.raises(TypeError):
        receipt.detail["trace"][0][1] = 1.0
    with pytest.raises(FrozenInstanceError):
        receipt.outcome = "changed"
    assert json.loads(json.dumps(receipt.to_dict()))["event_kind"] == "slip"


@pytest.mark.parametrize("fault", ["none", "tip", "fall", "spin", "slide", "miss", "low_lift", "held"])
def test_physical_audit_settling_and_tamper_detection(fault):
    from benchmarks.auditor import PhysicalAuditor, canonical_sha256, verify_receipt

    class Stream:
        tick = 0

        def _ground_truth_audit(self):
            height = 0.03
            if self.tick == 1:
                height += 0.044 if fault == "low_lift" else 0.045
            if self.tick >= 2 and fault == "fall":
                height = -0.25
            body = {"pos": [0.07 if fault == "miss" else 0., 0., height],
                    "quat": [0.707, 0.707, 0, 0] if fault == "tip" else [1, 0, 0, 0],
                    "linvel": [0.025 if fault == "slide" else 0., 0., 0.],
                    "angvel": [0., 0., 0.25 if fault == "spin" else 0.]}
            return {"step_count": self.tick, "sim_time_s": self.tick / 20,
                    "objects": {"box": body}, "last_step_max_penetration_m": 0.002,
                    "episode_max_contact_force_n": 60.}

        def advance(self):
            self.tick += 1

    stream = Stream()
    audit = PhysicalAuditor(stream, [0., 0., 0.03], object_name="box", physics_dt_s=0.002)
    stream.advance()
    audit.sample()
    stream.advance()
    row = audit.finish(stream.advance, released=fault != "held")
    assert stream.tick == 42 and row["substeps_500hz"] == 1050
    assert row["episode_max_penetration_mm"] == 2.0
    assert row["success"] == (fault == "none")
    sealed = {"payload": row, "sha256": canonical_sha256(row)}
    assert verify_receipt(sealed)
    row["success"] = not row["success"]
    assert not verify_receipt(sealed)


def test_sensor_boundary_and_unsmoothed_planner_fallback():
    from benchmarks.baselines import SensorHAL

    hal = DummyTableHAL(dof=7)
    try:
        sensor = SensorHAL(hal)
        assert not hasattr(sensor, "_ground_truth_audit")
        assert not hasattr(sensor, "inject_drop")
        assert sensor.reset(seed=1).q.shape == (7,)
    finally:
        hal.close()
    morph = _make_6dof_arm()
    backend = MPLibPlanner(morph, urdf_path="missing_robot.urdf", allow_fallback=True)
    result = backend.plan(morph.home_q, morph.home_q + 0.03)
    assert result.success and result.planner == "fallback:direct"
    assert result.planning_s > 0 and backend.last_error


@pytest.mark.parametrize("directory", ["rethink_sawyer", "rethink_robotics_sawyer"])
def test_sawyer_menagerie_alias(tmp_path, directory):
    from benchmarks.baselines import resolve_mjcf

    path = tmp_path / "mujoco_menagerie" / directory / "sawyer.xml"
    path.parent.mkdir(parents=True)
    path.touch()
    assert resolve_mjcf("Sawyer", mjcf_dir=tmp_path) == path


@pytest.mark.parametrize("sampled", [True, False])
def test_tendon_jaw_projects_both_encoders(sampled):
    from dataclasses import replace

    from benchmarks.gauntlet4_agent_dx import _JawHAL

    arm = _make_6dof_arm()
    hand = replace(arm.hand, hand_joint_indices=(6, 7), hand_actuator_indices=(6,),
                   open_ctrl=np.array([255.]), closed_ctrl=np.zeros(1), min_aperture_m=0.,
                   aperture_samples_m=np.array([0.08, 0., 0.04]) if sampled else None)
    # Out-of-order samples and a reversed second slide distinguish the calibration
    # from the symmetric fallback for uncalibrated slides.
    direction = -1 if sampled else 1
    positions = np.array([[0.04, -0.04], [0., 0.], [0.02, -0.02]])
    metadata = {"hand_q_samples": positions} if sampled else {}
    obs = _make_obs(np.r_[arm.home_q, 0.02, direction * 0.02],
                    dq=np.r_[np.zeros(6), 0.01, direction * 0.01],
                    effort=np.r_[np.zeros(6), 2., direction * 4.])
    jaw = _JawHAL(DummyTableHAL(dof=8), replace(arm, hand=hand, metadata=metadata), obs)
    assert jaw.latest.q[-1] == pytest.approx(0.04)
    assert jaw.latest.dq[-1] == pytest.approx(0.02)
    assert jaw.latest.effort[-1] == pytest.approx(3.)


def test_signed_jaw_pair_receives_symmetric_recovery_without_single_width_index():
    from dataclasses import replace

    morph = _make_6dof_arm()
    hand = replace(morph.hand, hand_joint_indices=(6, 7), open_ctrl=np.array([0.04, -0.04]),
                   closed_ctrl=np.zeros(2), min_aperture_m=0.)
    ctx = SkillContext(morphology=replace(morph, hand=hand), phase="carry")
    q = np.r_[morph.home_q, 0.025, -0.025]
    obs = _make_obs(q, gripper_width_m=0.05)
    for kind, aperture in (("drop", 0.08), ("slip", 0.048)):
        strategy = RecoveryStrategy()
        strategy.start(DisturbanceEvent(kind, 0.8, 1, 0), obs, ctx)
        out = strategy.step(obs, ctx)
        np.testing.assert_allclose(out.action[-2:], [aperture / 2, -aperture / 2])


def test_substep_peak_between_identical_control_samples():
    from types import SimpleNamespace

    from benchmarks.auditor import PhysicalAuditor
    from benchmarks.baselines import AuditedClock

    class Plant:
        capabilities = SimpleNamespace(dof=2)
        tick = 0

        def reset(self, *, seed=None):
            self.tick = 0
            return _make_obs(np.zeros(2), control_hz=500.)

        def step(self, action, *, mode):
            self.tick += 1
            return _make_obs(action, timestamp_ns=self.tick * 2_000_000, control_hz=500.)

        def _ground_truth_audit(self):
            body = {"pos": [0., 0., 0.09 if self.tick == 11 else 0.03],
                    "quat": [1., 0., 0., 0.], "linvel": [0.]*3, "angvel": [0.]*3}
            return {"objects": {"cube": body}, "sim_time_s": self.tick / 500.,
                    "last_step_max_contact_force_n": 56. if self.tick == 12 else 2.,
                    "last_step_max_penetration_m": 0.003 if self.tick == 13 else 0.}

        def close(self):
            pass

        inject_impulse = bump_camera = close

    hal = AuditedClock(Plant())
    obs = hal.reset()
    assert obs.control_hz == 20.
    audit = PhysicalAuditor(hal, (0., 0.), object_name="cube")
    hal.step(obs.q)
    assert audit.sample()["pos"][2] == 0.03
    row = audit.finish(lambda: hal.step(obs.q))
    assert row["lifted"] and row["pose_samples"] == 1026
    assert row["episode_max_contact_force_n"] == 56.
    assert row["episode_max_penetration_mm"] == 3.


def test_slab_esdf_matches_full_distance_transform():
    from scipy.ndimage import distance_transform_edt

    rng = np.random.default_rng(721)
    for axis in range(3):
        block = np.repeat(rng.random((3, 17, 21)) < 0.3, 6, axis=0)
        block = np.moveaxis(block, 0, axis)
        h = 0.01
        field = ESDFBuilder.build((np.argwhere(block) + 0.5) * h, voxel_size=h,
                                  bounds=(np.zeros(3), np.array(block.shape) * h))
        expected = np.where(block, 0.5 - distance_transform_edt(block),
                            distance_transform_edt(~block) - 0.5) * h
        np.testing.assert_allclose(field.esdf_m, expected, atol=1e-8)


def test_off_axis_first_link_and_stationary_base_are_distinguished():
    from dataclasses import replace

    m = _make_6dof_arm()
    base = LinkCapsule(-1, np.zeros(3), np.array([0., 0., 0.03]), 0.04)
    shaft = LinkCapsule(0, np.array([0., 0., -0.14]), np.zeros(3), 0.02)
    lever = LinkCapsule(0, np.zeros(3), np.array([0.15, 0., 0.]), 0.02)
    field = ESDFBuilder.build(np.array([[0.15, 0., 0.14]]), table_z_m=0., voxel_size=0.01)
    def clearance(capsules):
        return MotionPlanner(replace(m, capsules=capsules), field).state_clearance(m.home_q)
    assert clearance((base, shaft)) >= 0.
    assert clearance((base, shaft, lever)) < 0.


@pytest.mark.parametrize("source", ["sensor_replay"] + (["mujoco"] if os.getenv("RUA_MJCF_DIR") else []))
def test_panda_disturbance_detection(source):
    """Exercise real 500 Hz HAL ticks on an asset host and replay on CPU CI."""
    from benchmarks.baselines import resolve_mjcf, run_mujoco
    from benchmarks.gauntlet3_recovery import LiveTrial

    if source == "sensor_replay":
        monitor = DisturbanceMonitor(MonitorConfig(arm_dof=2))
        monitor.set_table_baseline(np.array([0., 0., 1.]), -0.00006)
        assert monitor.check_camera_bump(np.array([0., 0.18, 0.984]), 0.067).kind == "camera_bump"
        for mm in (52.17, 61., 68., 72.7):
            event = monitor.update(_make_obs([0., 0.], gripper_width_m=mm / 1000), phase="carry")
        assert event.kind == "drop"
        return
    for kind in ("nominal", "midair_drop", "camera_bump", "live_rewire"):
        trial = LiveTrial(kind, False)
        row = run_mujoco(resolve_mjcf("Panda"), "tabletop", 0, setup=trial.setup, driver=trial)
        assert not row.get("error"), row
        assert row["substeps_500hz"] == (row["control_ticks"] + 40) * 25
        if kind == "nominal":
            assert row["control_ticks"] > 20 and row["false_positives"] == 0
        else:
            assert row["injected"] and row["detected"]
        if kind == "midair_drop":
            assert row["dropped_in_air"] and 0 < row["detection_latency_ms"] <= 150.


def test_target_motion_is_one_shot_and_invalidated_by_camera_motion():
    monitor = DisturbanceMonitor()
    monitor.set_table_baseline(np.array([0., 0., 1.]), 0.)
    origin = np.array([0.42, -0.1])
    monitor.set_target_baseline(origin)
    obs = _make_obs([0.], timestamp_ns=50_000_000)
    assert monitor.update(obs, phase="approach", target_xy=origin + [0.01, 0.]) is None
    moved = origin + [0.1, 0.]
    event = monitor.update(obs, phase="approach", target_xy=moved)
    assert event.kind == "target_moved" and event.detail["xy_shift_m"] == pytest.approx(.1)
    assert monitor.update(obs, phase="approach", target_xy=moved) is None
    monitor.set_target_baseline(origin)
    alarm = monitor.update(obs, phase="approach", target_xy=moved,
                           table_normal=np.array([0., .2, .98]), table_z_m=0.)
    assert alarm.kind == "camera_bump"
    assert monitor.update(obs, phase="approach", target_xy=moved) is None


def test_reacquisition_needs_two_fresh_visible_frames_below_five_mm():
    from types import SimpleNamespace

    from benchmarks.gauntlet3_recovery import LiveTrial
    from rua.hal.contract import CameraFrame

    # A lost patch breaks the streak. A repeated timestamp is not a new image.
    packets = iter([(1, .010), (2, None), (3, .011), (3, .012), (4, .018), (5, .021)])

    class Sensor:
        last = _make_obs(np.zeros(6))

        def step(self, action):
            self.last = _make_obs(action, timestamp_ns=self.last.timestamp_ns + 50_000_000)

        def observe(self):
            tick, x = next(packets)
            rgb = np.zeros((8, 8, 3), np.uint8)
            rgb[:, :, 0] = 220 if x is not None else 0
            pose = np.eye(4)
            pose[0, 3] = x or 0.
            k = np.array([[100., 0., 3.], [0., 100., 3.], [0., 0., 1.]])
            cam = CameraFrame("side", rgb, np.full((8, 8), .05, np.float32), k, pose)
            return SimpleNamespace(timestamp_ns=tick * 50_000_000, cameras=(None, cam))

    trial = LiveTrial("lateral_knock", True)
    trial.sensor = Sensor()
    trial.engine = SimpleNamespace(morphology=_make_6dof_arm(),
                                   perceiver=SimpleNamespace(grounder=None))
    trial.signals = SimpleNamespace(xy=np.zeros(2))
    row = {}
    trial.reacquire(row)
    assert row["settled_timestamp_ns"] == 250_000_000
    assert row["settle_delta_m"] == pytest.approx(.003)


@pytest.mark.parametrize("second_fails", [False, True])
def test_fixed_camera_corrections_publish_together(second_fails):
    from dataclasses import replace
    from threading import Event

    from rua.hal.contract import CameraFrame

    entered, release = Event(), Event()

    class Calibrator:
        def calibrate_fixed_depth(self, *, morphology, depth_frames, q_samples):
            assert morphology.dof == len(q_samples[0])
            displacement = depth_frames[0][0, 0]
            if displacement > .01:
                entered.set()
                assert release.wait(timeout=2)
                if second_fails:
                    return None
            pose = np.eye(4)
            pose[0, 3] = displacement
            return CameraCalibration(np.eye(3), pose, "world", .002, .95, "test")

    cams = tuple(CameraFrame(k, None, np.full((2, 2), x, np.float32), np.eye(3), np.eye(4))
                 for k, x in (("left", .009), ("right", .012)))
    obs = replace(_make_obs(np.zeros(6)), cameras=cams)
    samples = {c.name: {"depth_frames": [c.depth_m], "q_samples": [obs.q]} for c in cams}
    ctx = SkillContext(morphology=_make_6dof_arm(), camera_calibrator=Calibrator(),
                       metadata={"fixed_calibration_views": samples})
    strategy = RecoveryStrategy()
    strategy.start(DisturbanceEvent("camera_bump", .9, 1, 0), obs, ctx)
    try:
        assert not strategy.step(obs, ctx).done and entered.wait(timeout=2)
        assert np.array_equal(strategy.step(obs, ctx).action, obs.q)
        assert "camera_calibrations" not in ctx.metadata
    finally:
        release.set()
    for i in range(1, 500):
        if strategy.step(replace(obs, timestamp_ns=i * 50_000_000), ctx).done:
            break
        time.sleep(.001)
    assert not strategy.is_active and strategy.needs_escalation == second_fails
    if second_fails:
        assert "camera_calibrations" not in ctx.metadata
    else:
        fits = ctx.metadata["camera_calibrations"]
        assert [fits[k].extrinsics[0, 3] for k in ("left", "right")] == pytest.approx([.009, .012])
    assert all(np.array_equal(cam.extrinsics, np.eye(4)) for cam in obs.cameras)


def test_gauntlet_report_keeps_suites_separate_and_counts_all_trials(tmp_path):
    from benchmarks.auditor import verify_receipt, write_report

    rows = [
        {"suite": "mujoco", "method": "A", "scene": "table", "audit_status": "scored", "success": True,
         "camera_translation_mm": 3.5, "min_clearance_m": .005, "perceive_ms": 12.},
        {"suite": "mujoco", "method": "A", "scene": "table", "error": "sensor failed", "success": False},
        {"suite": "maniskill", "method": "A", "scene": "table", "native_success": True},
        {"suite": "maniskill", "method": "A", "scene": "table", "audit_status": "unavailable"},
        {"suite": "agent", "method": "B|C", "scene": "table", "passed": True, "composition_ok": True,
         "request_to_ready_s": 2.5, "request_to_action_s": 2.7, "adapt_s": .1},
    ]
    path = tmp_path / "trial.json"
    receipt = write_report(path, rows, "Suite checks", ("scene", "method"))
    assert verify_receipt(receipt)
    mj, ms, agent = receipt["payload"]["aggregate"]
    assert mj["success_pct"] == 50. and mj["errors"] == 1 and mj["perceive_ms"] == 12.
    assert mj["camera_translation_mm"] == 3.5
    assert ms["native_success_pct"] == 50. and ms["unavailable"] == 1
    assert agent["passed_pct"] == 100. and agent["request_to_ready_s"] == 2.5
    md = path.with_suffix(".md").read_text()
    assert r"B\|C" in md and md.index("request_to_action_s") < md.index("adapt_s")
    with pytest.raises(FileExistsError):
        write_report(path, rows, "Duplicate")


def test_recovery_report_excludes_nominal_from_disturbance_rate(tmp_path):
    from benchmarks.auditor import write_report

    rows = [
        {"disturbance": "nominal", "method": "ON", "false_positives": 0, "success": True},
        {"disturbance": "midair_drop", "method": "ON", "true_relift": True, "detected": True,
         "success": True, "recovered": True, "detection_latency_ms": 50.},
        {"disturbance": "midair_drop", "method": "ON", "true_relift": False, "detected": False,
         "success": False, "recovered": False, "detection_latency_ms": None},
    ]
    data = write_report(tmp_path, rows, "Recovery", ("disturbance", "method"))["payload"]
    assert data["summary"][0]["false_positives"] == 0
    assert data["summary"][1]["true_relift_pct"] == 50.
    assert data["aggregate"][0]["episodes"] == 2
    assert data["aggregate"][0]["recovered_pct"] == 50.
    assert data["aggregate"][0]["detection_latency_ms"] == 50.
