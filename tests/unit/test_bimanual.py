"""M5 kinematics, sensor-only control and independent G9 scoring. No simulator."""

import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.gauntlet9_bimanual import (
    CARRY, COMMAND_XY, HANDOFF, INSERT, _insertion_clearance, _settle, handoff_metrics, score_episode,
)
from rua.bimanual import BimanualCoordinator, BimanualTrace, DualArmCollisionChecker
from rua.bimanual.coordinator import _Episode, _hand_sweep, _rim_axes, _Stopped
from rua.hal.contract import CameraFrame, RobotObservation
from rua.morphology.kinematics import KinematicChain
from rua.planning.esdf import ESDFBuilder
from rua.types import (
    HandSpec, JointSpec, LinkCapsule, OccupancyESDF, PerceivedObject, RobotMorphology,
    SceneSnapshot, Transform, rodrigues,
)

X, Y, Z = np.eye(3)
ZERO = np.zeros(3)


def test_all_three_camera_frusta_include_table_and_outer_pick_positions():
    # Pinhole projection only. No device, graphics context or image generation.
    from rua.bimanual.dual_hal import _AIM, _CAMERAS
    from rua.sim.mujoco_hal import intrinsics_from_fovy, lookat_quat, quat_to_rotmat

    assert set(_CAMERAS) == {"overhead", "side_left", "side_right"}
    points = np.array([[x, y, z] for x in (.20, .84) for y in (-.62, .62) for z in (0., .12)]
                      + [[.5, y, .05] for y in (-.44, .44)])
    for position, fovy in _CAMERAS.values():
        rotation = quat_to_rotmat(lookat_quat(position, _AIM))
        local = (points - position) @ rotation * [1., -1., -1.]
        assert np.min(local[:, 2]) > 0
        pixels = local @ intrinsics_from_fovy(640, 480, fovy).T
        uv = pixels[:, :2] / pixels[:, 2:]
        assert np.all((0 <= uv) & (uv < [640, 480]))


def _hand():
    return HandSpec("parallel_jaw", ZERO, -Z, X, 0.08, 0., 0.012, 0.01,
                    hand_joint_indices=(6,), open_ctrl=np.array([0.08]), closed_ctrl=np.zeros(1))


def _slider(axis=X, a=ZERO, b=ZERO, radius=0.015):
    joint = JointSpec("slide", "prismatic", axis, Transform.identity(), -2, 2)
    return RobotMorphology("slider", Transform.identity(), (joint,), _hand(),
                           (LinkCapsule(0, a, b, radius),))


@pytest.mark.parametrize("a,b,c,d,distance", [
    (-X, X, -Y, Y, 0.),                                      # interior crossing
    (-X, X, -Y + 0.2 * Z, Y + 0.2 * Z, 0.2),               # skew axes
    (ZERO, X, -X + Y, X + Y, 1.),                            # parallel, overlapping projections
    (ZERO, X, 2 * X, 3 * X, 1.),                             # disjoint collinear
    (ZERO, ZERO, -Y + Z, Y + Z, 1.),                         # point against segment
    (Y, Y, X, X, np.sqrt(2.)),                                # both degenerate
    (-1e-5 * X, 1e-5 * X, -1e-5 * Y, 1e-5 * Y, 0.),        # sub-millimetre
    (-X, X, -X + 1e-10 * Y, X - 1e-10 * Y, 0.),            # almost parallel
])
def test_capsule_distance(a, b, c, d, distance):
    left, right = _slider(X, a, b, 0.02), _slider(Y, c, d, 0.04)
    for pair in ((left, right), (right, left)):
        checker = DualArmCollisionChecker(*pair)
        assert checker.inter_arm_clearance([0], [0]) == pytest.approx(distance - 0.06, abs=1e-13)
        ok, gap, env = checker.is_state_safe([0], [0])
        assert ok == (distance > 0.075)
        assert gap == pytest.approx(distance - 0.06)
        assert env == np.inf


def test_every_capsule_and_calibrated_jaw_gap():
    left = _slider()
    finger = LinkCapsule(1, X, X, 0.01)
    samples = ((replace(finger, p0=X + 0.08 * Y, p1=X + 0.08 * Y),), (finger,))
    left = replace(left, capsules=left.capsules + (finger,),
                   metadata={"hand_capsule_samples": samples},
                   hand=replace(left.hand, aperture_samples_m=np.array([0.08, 0.])))
    checker = DualArmCollisionChecker([left, _slider(X, X, X)])
    assert checker.inter_arm_clearance([0], [0]) == pytest.approx(-0.025)
    calibrated = checker.at_widths(0.04, 0.)
    assert calibrated.inter_arm_clearance([0], [0]) == pytest.approx(0.015)
    assert not calibrated.is_state_safe([0], [0], min_inter_arm_m=0.016)[0]
    assert not checker.is_state_safe([3.], [0])[0]  # outside the slide range
    assert checker.inter_arm_clearance([0], [0]) < 0  # original checker unchanged


def test_coupled_transit_staggers_perpendicular_crossing():
    checker = DualArmCollisionChecker([_slider(X), _slider(Y)])
    path = checker.plan_coupled_transit([-.2], [-.2], [.2], [.2], max_step_rad=.02)
    q = np.asarray(path)[:, :, 0]
    np.testing.assert_allclose(q[[0, -1]], [[-.2, -.2], [.2, .2]])
    assert np.abs(np.diff(q, axis=0)).max() <= .0200001
    assert np.max(np.abs(q[:, 0] - q[:, 1])) > .1
    assert all(checker.is_state_safe(*pair)[0] for pair in path)
    assert checker.plan_coupled_transit([-.2], [-.2], [0.], [0.]) == []


def test_fixed_arm_has_to_yield_and_return():
    checker = DualArmCollisionChecker(_slider(X), _slider(Y))
    args = ([-.1], [0.], [.1], [0.])
    assert checker.plan_coupled_transit(*args, allow_retract=False) == []
    path = checker.plan_coupled_transit(*args, max_step_rad=.01)
    assert path and max(abs(right[0]) for _, right in path) >= .045
    assert path[-1][1][0] == 0
    assert all(checker.is_state_safe(*pair)[0] for pair in path)


def test_esdf_rejects_blocked_interior_even_with_clear_endpoints():
    # Signed distance to a slab through x = 0, sampled at cell centres.
    grid = np.broadcast_to((abs(np.arange(-24, 25)) * .01 - .005)[:, None, None], (49, 5, 5))
    field = OccupancyESDF(origin=np.array([-.245, -.025, -.025]), voxel_size=.01,
                          occupied=grid <= 0, esdf_m=grid)
    checker = DualArmCollisionChecker(_slider(), _slider())
    assert checker.is_state_safe([-.15], [.2], field)[0]
    assert checker.is_state_safe([.10], [.2], field)[0]
    assert checker.is_state_safe([0.], [.2], field)[2] == pytest.approx(-.020)
    assert checker.plan_coupled_transit([-.15], [.20], [.10], [.20], field,
                                        max_step_rad=.01) == []


def _arm(side):
    """Independent XYZ slides and wrist angles exercise the actual FK/Jacobian/IK."""
    left = side == 0
    axes = (X, Y, Z, X, Y, Z) + (() if left else (Z,))
    joints = tuple(JointSpec(str(i), "prismatic" if i < 3 else "revolute", axis,
                             Transform.identity(), -1.2 if i < 3 else -3.2,
                             1.2 if i < 3 else 3.2, max_velocity=3.) for i, axis in enumerate(axes))
    hand, metadata = _hand(), {}
    if left:
        # One actuator controls two mirrored finger encoders.
        hand = replace(hand, hand_joint_indices=(6, 7), aperture_samples_m=np.array([0., .04, .08]))
        metadata = {"hand_q_samples": np.array([[0., 0.], [.02, -.02], [.04, -.04]])}
    else:
        hand = replace(hand, hand_joint_indices=(15,))
    base = Transform([0., .38 if left else -.38, 0.], np.eye(3))
    return RobotMorphology(str(side), base, joints, hand,
                           (LinkCapsule(len(joints), .04 * Z, .09 * Z, .012),),
                           metadata=metadata)


def test_mixed_dof_packing_uses_encoder_sweeps():
    engine = BimanualCoordinator([_arm(0), _arm(1)])
    left, right = np.arange(6), -np.arange(7)
    q = engine.pack_action(left, right, [.05, .06])
    assert q.shape == (16,)
    np.testing.assert_allclose(q, np.r_[left, .025, -.025, right, .06])
    for actual, expected in zip(engine.arm_positions(q), (left, right)):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError):
        engine.arm_positions(q[:-1])


def test_four_bar_contacts_group_followers_pads_and_inner_knuckles_per_wrist():
    from rua.bimanual.dual_hal import _finger_geoms

    # Each wrist has a fixed palm, two driver/follower pairs with tiled pads,
    # and two independent inner links. One patch is on a driver, one on a tip.
    model = SimpleNamespace(nbody=19, body_parentid=np.array(
        [0, 0, 1, 2, 3, 4, 2, 2, 7, 2, 0, 10, 11, 12, 13, 11, 11, 16, 11]),
        body_jntnum=np.array([0] + [1, 0, 1, 1, 0, 1, 1, 1, 1] * 2),
        geom_bodyid=np.array([0, 1, 2, 3, 4, 4, 5, 6, 7, 8, 8, 9,
                              10, 11, 12, 13, 13, 14, 15, 16, 17, 17, 18]))
    pos = np.zeros((19, 3))
    pos[1:, 1] = np.tile([0., 0., .035, .046, .046, .020, -.035, -.046, -.020], 2)
    pos[1:10, 1] += .38
    pos[10:, 1] -= .38
    data = SimpleNamespace(xpos=pos, geom_xpos=pos[model.geom_bodyid])
    for i in (0, 1):
        wrist, first = 1 + 9 * i, 1 + 11 * i
        robot = SimpleNamespace(metadata=dict(wrist_body_id=wrist,
                                jaw_patches=((wrist + 2, first + 2), (wrist + 7, first + 8))))
        expected = np.full(len(model.geom_bodyid), -1)
        expected[first+2:first+11] = [0] * 5 + [1] * 4
        np.testing.assert_array_equal(_finger_geoms(model, data, robot), expected)


@pytest.mark.parametrize("opened,closed,rows", [
    (255., 0., [[.04, .04], [.02, .02], [0., 0.]]),
    (0., 255., [[0.] * 6, [.36, -.28, .28, -.36, .28, -.28], [.8, -.62, .62, -.8, .62, -.62]]),
])
def test_two_seven_joint_arms_use_encoder_sweeps_for_one_drive_per_hand(opened, closed, rows):
    # Synthetic tendon and reversed linkage sweeps, in open-to-closed order.
    rows = np.asarray(rows)
    stride = 7 + rows.shape[1]
    arms = []
    for i in (0, 1):
        arm = _arm(1)
        hand = replace(arm.hand, open_ctrl=np.array([opened]), closed_ctrl=np.array([closed]),
                       hand_joint_indices=tuple(range(i * stride + 7, (i + 1) * stride)),
                       hand_actuator_indices=(i * 8 + 7,), aperture_samples_m=np.array([.08, .04, 0.]))
        arms.append(replace(arm, base_pose=_arm(i).base_pose, hand=hand, metadata={"hand_q_samples": rows}))
        samples, gaps = _hand_sweep(arms[-1])
        np.testing.assert_array_equal(samples, rows[::-1])
        np.testing.assert_array_equal(gaps, [0., .04, .08])
    coordinator = BimanualCoordinator(arms)
    left, right = np.arange(7) * .1, -np.arange(7) * .1
    for widths, a, b in [((0., .08), rows[2], rows[0]), ((.06, .02), rows[:2].mean(0), rows[1:].mean(0))]:
        cmd = coordinator.pack_action(left, right, widths)
        np.testing.assert_allclose(cmd, np.r_[left, a, right, b])
        np.testing.assert_allclose(coordinator.arm_positions(cmd), [left, right])


def _part(color, center, size, yaw=0.):
    """Small fixed point fixtures, kept sparse to use the NumPy rim fit."""
    xy = np.mgrid[-.5:.5:11j, -.5:.5:11j].reshape(2, -1).T
    if color == "dark":
        xy = xy[np.max(abs(xy), axis=1) > .14]
    points = np.c_[xy * size[:2], np.full(len(xy), size[2])]
    points = points @ rodrigues(Z, yaw).T + np.r_[center, 0.]
    rgb = {"dark": [35, 35, 35], "red": [188, 20, 30], "blue": [18, 34, 200]}[color]
    return PerceivedObject("part_" + color, points, np.zeros_like(points), points.mean(0),
                           points.min(0), points.max(0), points.mean(0), np.eye(3),
                           np.asarray(size), np.array(rgb), color)


class _Clouds:
    def __init__(self, scene):
        self.objects = {
            HANDOFF: (_part("red", (.49, .415), (.05, .05, .05), np.deg2rad(2)),),
            CARRY: (_part("blue", (.42, .001), (.045, .42, .045), np.deg2rad(4)),),
            INSERT: (_part("red", (.48, -.26), (.028, .028, .092)),
                     _part("dark", (.50, .04), (.12, .12, .054))),
        }[scene]

    def perceive(self, obs, *, capsules_world, workspace_bounds):
        assert type(obs) is RobotObservation and len(capsules_world) == 2
        assert obs.cameras[0].name == "overhead"
        self.mask, self.bounds = capsules_world, workspace_bounds
        return SceneSnapshot(obs.timestamp_ns, 0., Z, self.objects, getattr(self, "obstacles", np.empty((0, 3))),
                             np.vstack([o.points for o in self.objects]))

    def resolve_query(self, snapshot, query):
        return next(o for o in snapshot.objects if o.color_name == query)


class _SensorsOnly:
    """A narrow port. Attribute delegation would expose the test fixture."""
    __slots__ = ("observe", "step")

    def __init__(self, fixture):
        self.observe, self.step = fixture.observe, fixture.step

    def __getattr__(self, name):
        raise AssertionError(f"unauthorized HAL read {name}")


class _Encoders:
    """Scripted sensor responses for opposing fingers, a stopped rim and a blocked tip."""

    def __init__(self, scene, *, miss=False, bore_offset=0.):
        self.scene = scene
        self.miss, self.bore_offset = miss, bore_offset
        self.rim_stop = .061
        self.commands, self.readings = [], []
        self.q = np.r_[.3, 0., .3, 0., 0., 0., .04, -.04, .3, 0., .3, 0., 0., 0., 0., .08]
        self.initial = self.q.copy()
        self.camera = CameraFrame("overhead", np.zeros((1, 1, 3), np.uint8),
                                  np.ones((1, 1), np.float32), np.eye(3), np.eye(4))
        self.morphs = [_arm(0), _arm(1)]
        self.coordinator = BimanualCoordinator(self.morphs, perceiver=_Clouds(scene))
        self.port = _SensorsOnly(self)

    def observe(self):
        return RobotObservation(50_000_000 * len(self.commands), self.q, np.zeros_like(self.q),
                                gripper_width_m=np.array([self.q[6] - self.q[7], self.q[-1]]),
                                cameras=(self.camera,))

    def step(self, action, *, mode):
        assert mode == "joint_pos" and action.shape == (16,)
        assert np.isfinite(action).all()
        assert action[6] == pytest.approx(-action[7])
        self.commands.append(action.copy())
        q = action.copy()
        grip = {HANDOFF: .05, CARRY: .045, INSERT: .028}[self.scene]
        if self.scene != INSERT:
            q[6:8] = [max(q[6], grip / 2), min(q[7], -grip / 2)]
        if not self.miss:
            q[-1] = max(q[-1], grip)
        if self.scene == INSERT:
            if q[1] + .38 < .11:
                q[2] = max(q[2], self.rim_stop)
            # At the socket, script an axial stop 3 mm below the visible
            # entry until the shaft is within the square hole's 2 mm play.
            if q[9] - .38 > 0. and max(abs(q[8] - .50 - self.bore_offset), abs(q[9] - .42)) > .002:
                q[10] = max(q[10], .054 + .069 - .003)
        self.q = q
        result = self.observe()
        self.readings.append(result)
        return result

    def run(self, **kw):
        method = {HANDOFF: "handoff", CARRY: "dual_carry", INSERT: "stabilize_and_mate"}[self.scene]
        trace = getattr(self.coordinator, method)(self.port, **kw)
        assert isinstance(trace, BimanualTrace)
        assert trace.steps == len(self.commands)
        assert trace.total_s > 0 and trace.min_inter_arm_clearance_m > 0
        assert trace.events[0]["event"] == "perceived"
        return trace


def _events(trace):
    return {e["event"]: e["step"] for e in trace.events}


def test_opening_jaw_clearance_checked_before_command():
    f = _Encoders(INSERT)
    f.q[1], f.q[9] = -.355, .355  # 50 mm apart
    f.q[6:8] = 0.
    left, right = f.morphs
    cap = left.capsules[0]
    opened = replace(cap, p0=cap.p0 - .04 * Y, p1=cap.p1 - .04 * Y)
    midway = replace(cap, p0=cap.p0 - .02 * Y, p1=cap.p1 - .02 * Y)
    left = replace(left, metadata={**left.metadata, "hand_capsule_samples": ((cap,), (midway,), (opened,))})
    owner = BimanualCoordinator([left, right], perceiver=f.coordinator.perceiver)
    ep = _Episode(owner, f.port, BimanualTrace("stabilize_and_mate", True), 600)
    with pytest.raises(_Stopped, match="inter_arm_clearance"):
        ep.tick(widths={0: .08})
    assert not f.commands


def test_carry_self_filter_keeps_the_divider_and_clears_both_home_arms(monkeypatch):
    f = _Encoders(CARRY)
    checker = f.coordinator.checker
    home = f.coordinator.arm_positions(f.initial)
    caps = checker.link_capsules_world(*home)
    returns = np.vstack([[a, b, (a + b) / 2, b + (r + .040) * X] for a, b, r in caps])
    divider = np.array([[.53, .38, .12], [.53, -.38, .12]])
    clouds = f.coordinator.perceiver
    clouds.obstacles = np.vstack((returns, [.15, .38, .26], [.17, -.38, .11],
                                  [.41, .18, .007], [.56, .18, .030],
                                  [.42, 0., .045], [.49, .18, .045], divider))
    ep = _Episode(f.coordinator, f.port, BimanualTrace("dual_carry", True), 500)
    # The pre-clustering ROI and 25 mm shared perception margin apply to
    # the same world-frame capsules as the raw obstacle path.
    assert clouds.bounds[0][0] == pytest.approx(.16)
    clean = checker.filter_robot_points(np.vstack((returns, divider)), clouds.mask, margin_m=.025)
    np.testing.assert_array_equal(clean, divider)

    def point_field(points, *, voxel_size):
        # Exact NumPy distance field for a few isolated returns. Keep this
        # regression independent of the optional SciPy voxel builder.
        origin = np.array([.255, -.405, .095])
        axes = [o + voxel_size * (np.arange(n) + .5) for o, n in zip(origin, (33, 83, 34))]
        x, y, z = np.ix_(*axes)
        distance = np.full((len(x), y.size, z.size), np.inf)
        for a, b, c in points:
            np.minimum(distance, (x-a)**2 + (y-b)**2 + (z-c)**2, out=distance)
        distance = np.sqrt(distance) - voxel_size / 2
        return OccupancyESDF(origin, voxel_size, distance <= 0, distance)

    contaminated = point_field(returns, voxel_size=.010)
    assert checker.is_state_safe(*home, contaminated)[2] < 0
    monkeypatch.setattr(ESDFBuilder, "build", staticmethod(point_field))
    ep.obstacles(ep.resolve("blue"))
    assert ep.trace.metrics["obstacle_points"] == len(divider)
    ok, gap, env = checker.is_state_safe(*home, ep.esdf)
    assert ok and gap > .05 and .05 < env < .5
    assert ep.trace.metrics["initial_env_clearance_m"] == pytest.approx(env)
    for i in (0, 1):
        blocked = [q.copy() for q in home]
        blocked[i][:3] = [.53, 0., .08]
        assert checker.is_state_safe(*blocked, ep.esdf)[2] < 0


def test_retraction_insets_commands_but_measured_limit_remains_strict():
    f = _Encoders(HANDOFF)
    right = f.morphs[1]
    joints = list(right.arm_joints)
    joints[2] = replace(joints[2], upper=.40)
    joints[3] = replace(joints[3], lower=-.001)
    owner = BimanualCoordinator([f.morphs[0], replace(right, arm_joints=tuple(joints))],
                                perceiver=f.coordinator.perceiver)
    ep = _Episode(owner, f.port, BimanualTrace("handoff", True), 500)
    ep.shift([1], .10 * Z, retract=True)
    assert .399 < f.q[10] <= .3995 and f.q[11] >= .004
    assert max(np.abs(np.diff(np.asarray(f.commands)[:, 10]))) <= .008001
    overrun = f.q.copy()
    overrun[10] = .40001
    with pytest.raises(_Stopped, match="joint_limit"):
        ep._check(overrun, measured=True)


def test_handoff_has_stable_receiver_before_opening_and_orthogonal_jaws():
    f = _Encoders(HANDOFF)
    trace = f.run()
    assert trace.success, trace.reason
    events = _events(trace)
    assert events["left_grip_stable"] < events["right_grip_stable"] < events["left_released"]
    shared = events["shared_grasp"]
    assert shared == events["right_grip_stable"] + 4
    np.testing.assert_array_equal(f.commands[shared-4:shared], np.tile(f.commands[shared-5], (4, 1)))
    for obs in f.readings[shared - 4:shared]:
        np.testing.assert_allclose(obs.gripper_width_m, [.05, .05])
    assert f.commands[shared - 1][6] == 0. and f.commands[shared][6] > 0.
    assert f.commands[shared][-1] == 0.
    poses = [KinematicChain(m).forward_kinematics(q)[0] for m, q in
             zip(f.morphs, f.coordinator.arm_positions(f.commands[shared - 1]))]
    assert abs(poses[0].R[:, 1] @ poses[1].R[:, 1]) < 1e-5
    np.testing.assert_allclose(trace.metrics["exchange_center_m"], [.5, 0, .24], atol=1e-5)
    assert events["left_retreated"] < events["right_released"] < events["right_retreated"]
    np.testing.assert_allclose(f.q[8:10], [.50, -.02], atol=1e-5)


def test_failed_receiver_never_releases_donor():
    f = _Encoders(HANDOFF, miss=True)
    trace = f.run()
    assert not trace.success and trace.reason == "grasp_unconfirmed"
    closed_at = _events(trace)["left_grip_stable"]
    assert "left_released" not in _events(trace)
    assert all(q[6] == 0 for q in f.commands[closed_at:])


def test_unstable_receiver_does_not_authorize_release():
    f = _Encoders(HANDOFF)

    def step(action, *, mode):
        obs = f.step(action, mode=mode)
        if action[-1] == 0:
            # A contact-sized gap alone is insufficient while the hand is slipping.
            return replace(obs, gripper_width_m=[.05, .05 + .002 * (len(f.commands) % 2)])
        return obs

    f.port.step = step
    trace = f.run()
    assert not trace.success and trace.reason == "grasp_unconfirmed"
    assert "left_released" not in _events(trace)


def test_receiver_slip_during_shared_hold_keeps_donor_closed():
    f = _Encoders(HANDOFF)
    closed_ticks = 0

    def step(action, *, mode):
        nonlocal closed_ticks
        obs = f.step(action, mode=mode)
        if action[-1] == 0:
            closed_ticks += 1
            if closed_ticks == 8:
                return replace(obs, gripper_width_m=[.05, .01])
        return obs

    f.port.step = step
    trace = f.run()
    assert trace.reason == "right_lost_grasp"
    assert trace.steps == _events(trace)["right_grip_stable"] + 3
    assert all(q[6] == 0 for q in f.commands[-3:])
    assert "left_released" not in _events(trace)


def test_bar_every_loaded_command_preserves_relative_pose():
    f = _Encoders(CARRY)
    trace = f.run()
    assert trace.success, trace.reason
    ev = _events(trace)
    assert ev["left_grip_stable"] == ev["right_grip_stable"]
    assert ev["left_released"] == ev["right_released"]
    grasp = np.array(trace.metrics["grasp_points_m"])
    assert np.linalg.norm(grasp[0] - grasp[1]) == pytest.approx(.7 * .42)
    assert grasp[0, 1] > grasp[1, 1]
    np.testing.assert_allclose(trace.metrics["bar_axis"], rodrigues(Z, np.deg2rad(4)) @ Y, atol=1e-6)
    loaded = np.asarray(f.commands[ev["lift_start"] - 1:ev["lowered"]])
    delta = loaded[:, 8:11] - loaded[:, :3] - .76 * Y
    assert np.max(np.linalg.norm(delta - delta[0], axis=1)) < 1e-6
    assert trace.metrics["max_relative_drift_m"] < 1e-6
    for rotations in (loaded[:, 3:6], loaded[:, 11:15]):
        assert np.abs(rotations - rotations[0]).max() < 1e-6
    assert max(loaded[:, 2]) == pytest.approx(.175, abs=1e-6)
    assert max(loaded[:, 10]) == pytest.approx(.175, abs=1e-6)
    np.testing.assert_allclose((loaded[-1, 8:10] + loaded[-1, :2]) / 2, COMMAND_XY[CARRY], atol=1e-6)
    assert COMMAND_XY[CARRY] == (.64, 0.)


def test_bar_stops_on_persistent_one_arm_lag():
    f = _Encoders(CARRY)

    def step(action, *, mode):
        obs = f.step(action, mode=mode)
        if action[6] == action[-1] == 0 and action[2] > .06:
            q = obs.q.copy()
            q[10] -= .009
            return replace(obs, q=q)
        return obs

    f.port.step = step
    trace = f.run()
    assert trace.reason == "closed_chain_tracking_error"
    assert trace.metrics["max_tracking_drift_m"] == pytest.approx(.009, abs=1e-6)
    assert trace.metrics["max_relative_drift_m"] < 1e-6
    np.testing.assert_allclose(f.commands[-3:], np.tile(f.commands[-1], (3, 1)))
    assert "left_released" not in _events(trace)


@pytest.mark.parametrize("yaw", [-44., -17., 0., 38., 44.])
def test_rim_axes_resolve_both_sign_and_quarter_turn(yaw):
    rot = rodrigues(Z, np.deg2rad(yaw))
    for direction in (X, -X, Y, -Y):
        rim_x, rim_y = _rim_axes(rot @ direction, -Z)
        assert rim_y[1] > .7 and rim_x[0] < 0
        np.testing.assert_allclose(rim_y, rot @ Y, atol=1e-12)
        np.testing.assert_allclose(rim_x, -rot @ X, atol=1e-12)


def test_insert_fixture_has_a_seeded_physical_offset_under_a_centred_mouth():
    from rua.bimanual.dual_hal import _bore_offset, _socket_layers, _SOCKET_MASS_KG, _SOCKET_SLIDING

    assert (_SOCKET_MASS_KG, _SOCKET_SLIDING) == (.18, .04)
    offsets = [_bore_offset(np.random.default_rng(seed)) for seed in range(12)]
    assert min(offsets) < 0 < max(offsets)
    for seed, dx in enumerate(offsets):
        assert dx == _bore_offset(np.random.default_rng(seed))
        assert .005 <= abs(dx) <= .008
        bore, bevel, mouth = _socket_layers(dx)
        assert bore[1] == bevel[0] and bevel[1] == mouth[0]
        assert mouth[1] - bore[0] == pytest.approx(.054)
        np.testing.assert_allclose(bore[3], bevel[2])
        for layer, centre, half in [(bore, dx, .016), (bevel, dx, .0175), (mouth, 0., .026)]:
            walls = layer[3]
            np.testing.assert_allclose([walls[0, 1, 0], walls[1, 0, 0]], [centre-half, centre+half])
            assert np.prod(walls[:, 1] - walls[:, 0], axis=1).sum() == pytest.approx(.12**2 - (2*half)**2)
        assert abs(dx) + .0175 < .026  # full lead-in accessible through the mouth


@pytest.mark.parametrize("offset", [0., .005, -.005, .008, -.008])
def test_stabilize_keeps_preload_through_guarded_insertion(offset):
    f = _Encoders(INSERT, bore_offset=offset)
    trace = f.run()
    assert trace.success, trace.reason
    events = _events(trace)
    assert events["left_press"] < events["right_grip_stable"] < events["guarded_insertion"]
    assert events["right_released_and_retreated"] < events["left_retreated"]
    held = np.array(f.commands[events["left_press"] - 1:events["right_released_and_retreated"]])
    assert np.max(abs(held[:, :8] - held[0, :8])) == 0.
    assert held[0, 2] < .061 and held[0, 1] + .38 > .075
    entry = np.array(trace.metrics["socket_entry_m"])
    np.testing.assert_allclose(trace.metrics["press_point_m"], entry + .048 * Y + .030 * X, atol=1e-6)
    left, right = f.coordinator.arm_positions(f.commands[events["guarded_insertion"] - 1])
    approach = f.coordinator.chains[0].forward_kinematics(left)[0].R[:, 2]
    np.testing.assert_allclose(approach / -approach[2], -Z - .95 * Y - .55 * X, atol=1e-5)
    rotation = f.coordinator.chains[1].forward_kinematics(right)[0].R
    np.testing.assert_allclose(rotation[:, 2], -Z, atol=1e-5)
    assert abs(rotation[:, 1] @ X) > .999
    assert trace.min_inter_arm_clearance_m > .035
    assert f.q[9] - .38 < entry[1] - .08
    assert trace.metrics["insertion_depth_m"] > .025
    assert trace.metrics["touchdown_detected"] == bool(offset)
    assert (trace.metrics["spiral_points_searched"] > 0) == bool(offset)
    np.testing.assert_allclose(trace.metrics["engagement_offset_m"], [offset, 0.], atol=.002)
    assert f.q[-1] > .07 and f.q[2] > .12


@pytest.mark.parametrize("residual,signal", [(.00035, "deflection"), (.0002, "stall"), (0., None)])
def test_press_reaches_last_probe_and_requires_persistent_load(residual, signal):
    f = _Encoders(INSERT)
    f.rim_stop = .054 - .008 + residual
    trace = f.run()
    assert min(q[2] for q in f.commands) == pytest.approx(.046, abs=1e-6)
    if signal is None:
        assert trace.reason == "rim_contact_unconfirmed"
        assert "left_press" not in _events(trace)
    else:
        assert trace.success, trace.reason
        assert trace.metrics["press_signal"] == signal
        assert trace.metrics["press_deflection_m"] == pytest.approx(residual, abs=1e-6)
        assert trace.metrics["press_socket_shift_m"] == pytest.approx(0.)


def test_press_checks_fresh_socket_edges_before_peg_pick():
    f = _Encoders(INSERT)

    def observe():
        if f.commands:
            clouds = f.coordinator.perceiver
            clouds.objects = (clouds.objects[0], _part("dark", (.51, .04), (.12, .12, .054)))
        return f.observe()

    f.port.observe = observe
    trace = f.run()
    assert trace.reason == "socket_displaced"
    assert trace.metrics["press_socket_shift_m"] == pytest.approx(.010)
    assert "right_grip_stable" not in _events(trace)


def test_press_rejects_small_residual_while_still_moving():
    f = _Encoders(INSERT)
    f.rim_stop = .0462

    def step(action, *, mode):
        obs = f.step(action, mode=mode)
        dq = obs.dq.copy()
        dq[2] = -.005
        return replace(obs, dq=dq)

    f.port.step = step
    trace = f.run()
    assert trace.reason == "rim_contact_unconfirmed"
    assert "left_press" not in _events(trace)


def test_only_guarded_insertion_uses_reduced_clearance(monkeypatch):
    f = _Encoders(INSERT)
    checks = []
    original = DualArmCollisionChecker.is_state_safe

    def check(self, left, right, esdf=None, min_inter_arm_m=.015, min_env_m=.005):
        checks.append((len(f.commands), min_inter_arm_m))
        return original(self, left, right, esdf, min_inter_arm_m, min_env_m)

    monkeypatch.setattr(DualArmCollisionChecker, "is_state_safe", check)
    trace = f.run()
    assert trace.success, trace.reason
    events = _events(trace)
    start, end = events["guarded_insertion"], events["right_released_and_retreated"]
    assert {gap for tick, gap in checks if start < tick < end} == {.0005}
    assert {gap for tick, gap in checks if tick < start or tick > end} == {.015}


@pytest.mark.parametrize("scene,flag", [(HANDOFF, "enable_handoff"), (CARRY, "enable_dual"),
                                         (INSERT, "enable_stabilize")])
def test_paired_ablation_moves_only_the_right_arm(scene, flag):
    f = _Encoders(scene)
    trace = f.run(**{flag: False})
    assert trace.success and not trace.enable_bimanual, trace.reason
    assert all(np.array_equal(action[:8], f.initial[:8]) for action in f.commands)
    assert "right_grip_stable" in _events(trace)
    if scene == CARRY:
        np.testing.assert_allclose(trace.metrics["grasp_points_m"][0][:2], [.42, .001], atol=1e-6)


def test_budget_and_missing_jaw_feedback():
    f = _Encoders(HANDOFF)
    result = f.run(max_steps=4, enable_bimanual=False)
    assert not result.success and result.reason == "max_steps" and result.steps == 4
    assert not result.enable_bimanual
    f.port.observe = lambda: replace(f.observe(), gripper_width_m=None)
    result = f.coordinator.handoff(f.port)
    assert result.reason == "missing_jaw_feedback" and result.steps == 0


@pytest.mark.parametrize("module", ["collision", "coordinator"])
def test_no_simulator_or_privileged_inputs(module):
    path = Path(__file__).parents[2] / "rua" / "bimanual" / f"{module}.py"
    tree = ast.parse(path.read_text())
    forbidden = {"mujoco", "mani_skill", "gymnasium", "sim", "_ground_truth_audit",
                 "qpos", "xpos", "segm", "extra", "get_mesh_data"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not forbidden.intersection(alias.name.split(".")) for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert not forbidden.intersection((node.module or "").split("."))
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value not in forbidden


def _sample(left=False, right=False, table=False):
    return {"off_table": not table, "on_table": table, "finger_contacts": [[left] * 2, [right] * 2]}


def _audit(name, xyz):
    obj = dict(pos=xyz, linvel=[0., 0., 0.], angvel=[0., 0., 0.], quat=[1., 0., 0., 0.])
    return {"objects": {name: obj}, "interarm_min_distance_m": .004, "peak_z_m": {name: .14}}


def test_handoff_scorer_rejects_drops_and_direct_placement():
    seq = [_sample(True), _sample(True, True), _sample(right=True), _sample(table=True)]
    snap = _audit("cube", [.5, -.4, .025])
    assert score_episode(HANDOFF, snap, seq)["success"]
    gap = handoff_metrics([seq[0], _sample(), *seq[2:]])
    assert not gap["transfer_complete"] and gap["drop_index"] == 1 and gap["drop_reason"] == "contact_gap"
    assert not handoff_metrics([seq[0], _sample(table=True), *seq[2:]])["transfer_complete"]
    direct = score_episode(HANDOFF, snap, seq[2:])
    assert direct["task_success"] and not direct["success"]
    landed = dict(seq[-1], pos=[.5, -.4, .025])
    assert score_episode(HANDOFF, snap, [*seq[:3], dict(_sample(), pos=[.5, -.4, .028]), landed])["success"]
    falling = dict(_sample(), pos=[.5, -.4, .20])
    assert not score_episode(HANDOFF, snap, [*seq[:3], falling, landed])["success"]
    missed = dict(seq[-1], pos=[.5, 0., .025])
    assert not score_episode(HANDOFF, snap, [*seq[:3], missed, landed])["success"]
    snap["interarm_min_distance_m"] = 0.
    assert not score_episode(HANDOFF, snap, seq)["success"]


def test_bar_scoring_and_release_window():
    snap = _audit("bar", [.71, 0., .0225])
    samples = [_sample(table=True)] * 1001
    assert score_episode(CARRY, snap, samples)["success"]
    assert not score_episode(CARRY, snap, [_sample(True), *samples[1:]])["success"]
    snap["peak_z_m"]["bar"] = .139
    assert not score_episode(CARRY, snap, samples)["success"]
    snap["peak_z_m"]["bar"] = .2
    snap["objects"]["bar"]["linvel"] = [.025, 0., 0.]
    assert not score_episode(CARRY, snap, samples)["success"]


def test_insert_scoring_uses_moving_rim_and_lower_face():
    snap = _audit("peg", [.512, .04, .08])
    snap.update(peg_half_length_m=.046, socket=dict(center=[.5, .04, .054],
                max_drift_m=.007, max_tilt_rad=0.))
    snap["objects"]["socket"] = {"quat": [1, 0, 0, 0]}
    result = score_episode(INSERT, snap, [_sample()])
    assert result["success"] and result["socket_drift_mm"] == pytest.approx(7.)
    snap["objects"]["peg"]["pos"][0] += .0001
    assert not score_episode(INSERT, snap, [_sample()])["success"]


def test_insert_clearance_includes_subtick_minimum_and_excludes_settling():
    samples = [dict(interarm_distance_m=.080) for _ in range(4 * 25)]
    samples[24]["interarm_distance_m"] = .02  # before standoff
    samples[57]["interarm_distance_m"] = .038
    samples[75]["interarm_distance_m"] = .01  # after withdrawal
    start = dict(event="guarded_insertion", step=1)
    end = dict(event="right_released_and_retreated", step=3)
    assert _insertion_clearance(samples, [start, end], 4) == pytest.approx(.038)
    assert _insertion_clearance(samples, [start], 3) == pytest.approx(.038)
    assert _insertion_clearance(samples, [], 4) is None


def test_g9_holds_last_command_for_1000_audit_samples_and_rejects_gaps():
    calls = []
    cmd = np.array([.3, .4, .08])
    sensor = SimpleNamespace(ticks=1, last_action=cmd, last=SimpleNamespace(control_hz=20))
    packet = [_sample(table=True)] * 25

    def audit():
        ticks = len(calls) + 1
        return dict(step_count=ticks, sim_time_s=.05 * ticks, physics_dt_s=.002,
                    episode_max_contact_force_n=1., episode_max_penetration_m=.001,
                    interarm_contact_substeps=0, last_substeps=packet)

    port = SimpleNamespace(capabilities=SimpleNamespace(live_physics=True), step=calls.append,
                           _ground_truth_audit=audit)
    samples, row = list(packet), {}
    _settle(port, sensor, samples, row)
    assert len(calls) == row["post_release_ticks"] == 40
    np.testing.assert_array_equal(calls, np.tile(cmd, (40, 1)))
    assert len(samples) - 25 == 1000
    assert row["live_physics"] and row["settling_s"] == pytest.approx(2.)
    packet.pop()
    with pytest.raises(RuntimeError, match="Incomplete"):
        _settle(port, sensor, [], {})


def test_verify_socket_ignores_single_pixel_edge_outlier_while_catching_real_shift():
    f = _Encoders(INSERT)
    orig_socket = f.coordinator.perceiver.objects[1]
    noisy_pts = np.vstack([orig_socket.points, orig_socket.points[:1] + [0.025, -0.025, 0.0]])
    noisy_socket = replace(orig_socket, points=noisy_pts)

    def observe():
        if f.commands:
            clouds = f.coordinator.perceiver
            clouds.objects = (clouds.objects[0], noisy_socket)
        return f.observe()

    f.port.observe = observe
    trace = f.run()
    assert trace.success, trace.reason
    assert trace.metrics["press_socket_shift_m"] < 0.002


def test_approach_routes_preferred_branch_over_esdf_via_elevated_hover():
    # A vertical divider at x = 0.40 extending up to z = 0.28 blocks the straight
    # joint line from start (x = 0.30, z = 0.30) to pregrasp (x = 0.50, z = 0.16),
    # while an elevated hover (+0.12 m -> z = 0.28, capsule z = 0.32..0.37) clears it.
    f = _Encoders(CARRY)
    ep = _Episode(f.coordinator, f.port, BimanualTrace("dual_carry", True), 500)
    ys, zs = np.meshgrid(np.linspace(-0.45, 0.45, 31), np.linspace(0.02, 0.28, 14))
    wall_pts = np.column_stack((np.full(ys.size, 0.40), ys.ravel(), zs.ravel()))
    ep.esdf = ESDFBuilder.build(wall_pts, voxel_size=0.015)

    pref_q0 = np.array([0.50, 0.0, 0.16, 0.0, 0.0, 0.0])
    target = ep.chains[0].forward_kinematics(pref_q0, tcp_local=ep.local[0])[0]
    # Direct linear transit from start [0.30, 0, 0.30] to [0.50, 0, 0.16] clips the divider.
    assert not ep.checker.plan_coupled_transit(
        ep.cmd[ep.arms[0]], ep.cmd[ep.arms[1]], pref_q0, ep.cmd[ep.arms[1]],
        esdf=ep.esdf, min_inter_arm_m=ep.min_inter_arm_m,
    )
    chosen = ep.approach({0: target}, preferred_q={0: pref_q0})
    assert 0 in chosen
    np.testing.assert_allclose(ep.cmd[ep.arms[0]], pref_q0, atol=1e-5)
    # Must have arched up over z >= 0.275 before descending to z = 0.16.
    assert max(c[2] for c in f.commands) >= 0.275


def test_square_axis_resists_dense_cloud_corner_outliers():
    from rua.bimanual.coordinator import _square_axis

    rot = rodrigues(Z, np.deg2rad(18.0))
    xy = np.mgrid[-0.014:0.0141:0.0015, -0.014:0.0141:0.0015].reshape(2, -1).T
    pts = np.c_[xy @ rot[:2, :2].T, np.full(len(xy), 0.05)]
    # Add 3% flying-pixel outliers sticking diagonally off one corner.
    rng = np.random.default_rng(7)
    outliers = np.c_[rng.uniform(0.03, 0.06, size=(12, 2)), np.full(12, 0.05)]
    axis = _square_axis(np.vstack((pts, outliers)), trim=0.05)
    err_deg = np.degrees(np.arccos(min(1.0, max(
        abs(axis[:2] @ rot[:2, 0]), abs(axis[:2] @ rot[:2, 1]),
    ))))
    assert err_deg <= 3.0
