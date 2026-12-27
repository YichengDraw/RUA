"""Analytical mechanisms and encoder-only control with the production FK/IK chain."""

from dataclasses import replace

import numpy as np
import pytest

from rua.articulation import ArticulationController, ScrewAxisIdentifier
from rua.hal.contract import RobotCapabilities, RobotObservation
from rua.morphology.kinematics import KinematicChain
from rua.types import (
    HandSpec,
    JointSpec,
    LinkCapsule,
    PerceivedObject,
    PlannedTrajectory,
    RobotMorphology,
    SceneSnapshot,
    Transform,
    normalize,
    rodrigues,
)

X, Y, Z = np.eye(3)


def _angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(a @ b, -1, 1)))


def test_compliant_trial_discounts_load_and_rejects_cross_motion():
    direction, score = ScrewAxisIdentifier.choose_compliant_direction(
        [3 * X, Y, -Z, -Y],
        [0.018 * X, 0.013 * Y, 0.03 * Z, 0.05 * X],
        [0.12, 0.001, 0, 0],
    )
    np.testing.assert_allclose(direction, Y)
    assert 0 < score <= 0.013


@pytest.mark.parametrize("sigma", [0.002, 0.004])
def test_noisy_drawer(sigma):
    rng = np.random.default_rng(8)
    axis = normalize(np.array([-0.8, -0.4, 0.1]))
    poses = [
        Transform(x * axis + rng.normal(0, sigma, 3), rodrigues(Y, rng.normal(0, 0.002)))
        for x in np.linspace(0, 0.22, 36)
    ]
    estimator = ScrewAxisIdentifier()
    est = estimator.fit(poses)
    assert est.joint_type == "prismatic"
    assert _angle_deg(est.axis, axis) < 2.0
    assert est.samples_used == len(poses) and 0 < est.residual_m < 3 * sigma
    back = estimator.advance_pose(est, poses[-1], -0.035)
    assert estimator.measured_displacement(est, poses[-1], back) == pytest.approx(-0.035)


@pytest.mark.parametrize("axis,radius", [(Z, 0.5), (-Z, 0.23), (Y, 0.16), (X, 0.04)])
@pytest.mark.parametrize("sigma", [0.002, 0.004])
def test_noisy_hinges_and_valve(axis, radius, sigma):
    rng = np.random.default_rng(27)
    pivot = np.array([0.56, -0.13, 0.42])
    radial = radius * normalize(np.cross(axis, [0.3, -0.9, 0.4]))
    initial = rodrigues(normalize(X + Z), 0.7)
    poses = []
    for angle in np.linspace(0, 1.25, 48):
        rotation = rodrigues(axis, angle)
        noise = rodrigues(normalize(rng.normal(size=3)), rng.normal(0, 0.002))
        poses.append(Transform(pivot + rotation @ radial + rng.normal(0, sigma, 3),
                               noise @ rotation @ initial))
    estimator = ScrewAxisIdentifier()
    est = estimator.fit(poses)
    assert est.joint_type == "revolute"
    assert _angle_deg(est.axis, axis) < 3
    assert np.linalg.norm(est.pivot - pivot) < 0.008
    assert abs(est.radius_m - radius) < 0.008
    assert est.probe_direction @ (poses[-1].p - poses[0].p) > 0
    assert 0 < est.confidence <= 1
    np.testing.assert_allclose(est.probe_direction, estimator.tangent_at(est, poses[0]))
    advanced = estimator.advance_pose(est, poses[0], 0.4 * est.radius_m)
    np.testing.assert_allclose(advanced.R, rodrigues(est.axis, 0.4) @ poses[0].R)
    assert estimator.measured_displacement(est, advanced, poses[0]) == pytest.approx(-0.4)


def test_plane_circle_fit_without_wrist_rotation():
    rng = np.random.default_rng(17)
    axis = normalize(X + 2 * Y - Z)
    radial = 0.24 * normalize(np.cross(axis, Z))
    poses = [
        Transform(rodrigues(axis, a) @ radial + rng.normal(0, 0.002, 3), np.eye(3))
        for a in np.linspace(0, 1.8, 64)
    ]
    est = ScrewAxisIdentifier.fit(poses)
    assert est.joint_type == "revolute"
    assert _angle_deg(est.axis, axis) < 3
    assert np.linalg.norm(est.pivot) < 0.008
    assert abs(est.radius_m - 0.24) < 0.008


def test_short_arc_uses_orientation_and_stationary_trace_uses_prior():
    poses = [Transform(rodrigues(-Z, a) @ (0.5 * Y), rodrigues(-Z, a))
             for a in np.linspace(0, 0.06, 4)]
    short = ScrewAxisIdentifier.fit(poses[:1], probe_direction=X)
    assert short.confidence == 0.0
    np.testing.assert_allclose(short.axis, X)
    est = ScrewAxisIdentifier.fit(poses)
    assert est.joint_type == "revolute"
    assert est.radius_m == pytest.approx(0.5)
    np.testing.assert_allclose(est.axis, -Z, atol=1e-9)


def test_short_noisy_slider_does_not_need_a_circle():
    rng = np.random.default_rng(79)
    for sigma in (0.002, 0.004):
        traces = [
            [Transform(x * X + rng.normal(0, sigma, 3), np.eye(3))
             for x in np.linspace(0, 0.06, 7)]
            for _ in range(32)
        ]
        assert sum(ScrewAxisIdentifier.fit(p).joint_type == "prismatic" for p in traces) >= 30


def test_shallow_arm_sag_along_straight_drawer_stays_prismatic():
    rng = np.random.default_rng(11)
    # 10 cm straight pull with 0.8 mm vertical droop and < 2 deg wrist jitter.
    s = np.linspace(0.0, 0.10, 28)
    sag = -0.0022 * (s / 0.10) ** 2
    pts = np.column_stack((-s, 0.15 * s, sag)) + rng.normal(0, 0.0003, (len(s), 3))
    poses = [Transform(pt, rodrigues(Y, 0.015 * float(t / 0.10))) for pt, t in zip(pts, s)]
    est = ScrewAxisIdentifier.fit(poses)
    assert est.joint_type == "prismatic"
    assert _angle_deg(est.axis, normalize(np.array([-1.0, 0.15, 0.0]))) < 2.0


def _robot():
    joints = tuple(
        JointSpec(str(i), "prismatic" if i < 3 else "revolute", axis,
                  Transform.identity(), -7, 7, i)
        for i, axis in enumerate((X, Y, Z, Z, Y, X))
    )
    hand = HandSpec(
        "parallel_jaw", np.zeros(3), X, Y, 0.08, 0.0, 0.04, 0.01,
        hand_joint_indices=(6, 7), open_ctrl=np.array([0.04, -0.04]),
        closed_ctrl=np.zeros(2),
    )
    return RobotMorphology("cartesian_wrist", Transform.identity(), joints, hand)


class MockHAL:
    """Project a grasped Cartesian wrist onto a mechanical track with a hard stop.

    The transverse spring is rigid. Beyond its breakaway load the track binds
    from friction. All controller feedback comes from ordinary joint readings.
    """

    def __init__(
        self, kind, *, jaw=True, yaw=0.0, stop=None, slips=0, width_sensor=True, swivel=False
    ):
        self.capabilities = RobotCapabilities(
            7 if jaw else 8, 1, ("joint_pos",), False, True, False,
            gripper_width_index=6 if jaw else None,
        )
        self.chain = KinematicChain(_robot())
        self.origin = np.array([0.5, 0.1, 0.4])
        self.tangent = -rodrigues(Z, yaw) @ X
        self.axis, self.radius, self.wrist = {
            "drawer": (None, 0.0, 3), "left": (Z, 0.30, 3),
            "right": (-Z, 0.22, 3), "flap": (Y, 0.20, 4), "valve": (X, 0.04, 5),
        }[kind]
        if self.axis is not None:
            if kind == "valve":
                self.tangent = Z
            self.lever = self.radius * np.cross(self.tangent, self.axis)
            self.pivot = self.origin - self.lever
        self.yaw = yaw
        self.stop = stop if stop is not None else (0.3 if self.axis is None else 5.0)
        self.slips = slips
        self.swivel = swivel
        self.width_sensor = width_sensor
        self.handle = self.chain.forward_kinematics(self._at(0))[0]
        self.reset()

    def reset(self, *, seed=None):
        self.progress = 0.0
        self.arm = self._at(0)
        self.arm[:3] += 0.12 * self.tangent
        self.width = 0.08
        self.held = self.dropped = False
        self.loads = []
        self.commands = []
        self.grasp_positions = []
        self.last_contact = None
        self.effort = np.zeros(self.capabilities.dof)
        return self.observe()

    def _at(self, s):
        q = np.r_[self.origin, self.yaw, 0.0, 0.0]
        if self.axis is None:
            q[:3] += s * self.tangent
        else:
            q[:3] = self.pivot + rodrigues(self.axis, s) @ self.lever
            q[self.wrist] = s * np.sum(self.axis)
        return q

    def _project(self, p):
        if self.axis is None:
            value = self.tangent @ (p - self.origin)
        else:
            r = p - self.pivot
            value = np.arctan2(self.tangent @ r, (self.lever @ r) / self.radius)
            value += 2 * np.pi * round((self.progress - value) / (2 * np.pi))
        return float(np.clip(value, 0, self.stop))

    def observe(self):
        fingers = [self.width] if self.capabilities.dof == 7 else [self.width / 2, -self.width / 2]
        q = np.r_[self.arm, fingers]
        return RobotObservation(
            len(self.commands) * 10_000_000, q, np.zeros_like(q), effort=self.effort,
            gripper_width_m=np.array([self.width]) if self.width_sensor else None,
            control_hz=100,
        )

    def step(self, action, *, mode="joint_pos"):
        assert mode == "joint_pos" and action.shape == (self.capabilities.dof,)
        self.commands.append(action.copy())
        goal = action[:6]
        width = action[6] if len(action) == 7 else action[6] - action[7]
        if width > 0.035:
            self.held = self.dropped = False
        if not self.dropped and not self.held and width <= 0.024:
            self.held = np.linalg.norm(goal[:3] - self._at(self.progress)[:3]) < 0.005
            if self.held:
                self.grasp_positions.append(self._project(goal[:3]))
        if self.held:
            s = self._project(goal[:3])
            off_track = np.linalg.norm(goal[:3] - self._at(s)[:3])
            self.loads.append(off_track)
            if self.slips and self.progress >= 0.06:
                self.last_contact = self.arm[:3].copy()
                self.dropped, self.held = True, False
                self.slips -= 1
            elif off_track < 0.014:
                self.progress = s
        self.arm = self._at(self.progress) if self.held else goal.copy()
        if self.held and self.swivel:
            # A freely spinning knob transmits position but no wrist torque.
            self.arm[3:] = goal[3:]
        self.width = 0.024 if self.held else (0.0 if self.dropped else width)
        self.effort[:6] = 300 * (goal - self.arm)
        return self.observe()

    def close(self):
        pass


def _run(hal, **kwargs):
    controller = ArticulationController(hal.chain, hal.chain.morphology)
    trace = controller.execute(hal, hal.handle, **kwargs)
    assert trace.steps == len(hal.commands)
    assert trace.total_s > 0
    return trace


@pytest.mark.parametrize("jaw", [True, False])
@pytest.mark.parametrize("yaw", [-1.2, 0.37, 2.5])
def test_drawer_multiple_yaws_and_hand_layouts(jaw, yaw):
    hal = MockHAL("drawer", jaw=jaw, yaw=yaw, width_sensor=False)
    trace = _run(hal)
    assert trace.success and trace.joint_type == "prismatic"
    assert _angle_deg(trace.axis_estimate.axis, hal.tangent) < 2
    assert trace.displacement_achieved == pytest.approx(hal.progress, abs=0.001)
    assert hal.progress >= 0.18 and not hal.held
    assert hal.width == pytest.approx(0.08)
    if not jaw:
        assert all(q[6] == -q[7] for q in hal.commands)


def test_inward_drawer_selects_a_full_stroke_before_grasping(monkeypatch):
    hal = MockHAL("drawer", swivel=True)
    hal.progress = .196
    hal.handle = Transform(hal._at(hal.progress)[:3], np.column_stack((Y, Z, X)))
    hand = replace(_robot().hand, open_ctrl=np.array([.08]), closed_ctrl=np.zeros(1))
    hal.chain = KinematicChain(replace(_robot(), hand=hand))
    controller = ArticulationController(hal.chain, hal.chain.morphology)
    controller._panel = hal.handle, .045, Z
    solve = hal.chain.inverse_kinematics
    checked, executed = {}, []

    def limited_ik(pose, seed, **kwargs):
        angle = round(_angle_deg(pose.R[:, 2], X))
        if kwargs["rot_weight"] == .02 and not hal.held:
            bar = hal.handle.p + .05 * hand.pad_depth_m * pose.R[:, 2]
            distance = round(1000 * (pose.p - bar) @ X)
            checked.setdefault(angle, set()).add(distance)
            # The first three grasps reach the bar and the endpoint, but the
            # elbow cannot cross the third waypoint on any of those branches.
            if angle != 25 and distance == 135:
                return seed, .005, 0., False
        if hal.held:
            executed.append((angle, kwargs["rot_weight"]))
        q, dp, dr, ok = solve(pose, seed, **kwargs)
        # Past mid-stroke the wrist needs another 20 degrees of pitch. The
        # Cartesian wrist can yield that angle without changing TCP position.
        if pose.p[0] > hal.handle.p[0] + .09 and q[4] < np.pi / 4:
            dr = np.pi / 4 - q[4]
            q[4] = np.pi / 4
            return q, dp, dr, False
        return q, dp, dr, ok

    monkeypatch.setattr(hal.chain, "inverse_kinematics", limited_ik)
    trace = controller.execute(hal, hal.handle, mode="prismatic", initial_direction_hint=X,
                               enable_screw_id=False)
    assert trace.success and trace.regrasps == 0 and len(hal.grasp_positions) == 1
    assert all(135 in checked[angle] for angle in (35, 45, 55))
    assert checked[25] == {45, 90, 135, 180}
    assert all(weight == .02 for _, weight in executed)
    assert executed[0][0] == 25 and 25 < executed[-1][0] < 45
    assert hal.grasp_positions[0] - hal.progress == pytest.approx(.180, abs=.001)


@pytest.mark.parametrize("opening,failure,reason", [
    (.196, "approach_blocked", "target_reached"),
    (.155, "unreachable_pose", "end_stop"),
])
def test_inward_closed_jaw_push_excludes_free_travel(monkeypatch, opening, failure, reason):
    class FrontContact(MockHAL):
        def step(self, action, *, mode="joint_pos"):
            self.commands.append(action.copy())
            self.arm, self.width = action[:6].copy(), action[6]
            # A compact jaw bears on the near face without ever holding the bar.
            face = self._at(self.progress)[0] - .012
            if self.width < .001 and self.arm[0] > face:
                self.progress = max(0., self.progress - (self.arm[0] - face))
                self.arm[0] = self._at(self.progress)[0] - .012
            return self.observe()

    class NarrowTransit:
        def plan(self, start, goal, **kwargs):
            return PlannedTrajectory(np.stack([start, goal]), 0., 0., "direct", hal.width < .001)

    hal = FrontContact("drawer")
    hal.progress = opening
    hal.arm = hal._at(opening)
    hal.handle = Transform(hal.arm[:3].copy(), hal.handle.R)
    hal.arm[0] -= .10
    controller = ArticulationController(hal.chain, hal.chain.morphology, NarrowTransit())
    solve = hal.chain.inverse_kinematics
    starts = []

    def compact_ik(pose, seed, **kwargs):
        if failure == "unreachable_pose" and hal.width > .001:
            return seed, .005, 0., False
        if kwargs["rot_weight"] == .05:
            assert hal.width < .001 and kwargs["restarts"] == 4
            starts.append(pose.p)
        return solve(pose, seed, **kwargs)

    monkeypatch.setattr(hal.chain, "inverse_kinematics", compact_ik)
    trace = controller.execute(hal, hal.handle, mode="prismatic", initial_direction_hint=X)
    assert starts
    np.testing.assert_allclose(starts[0], hal.handle.p - .040 * X)
    assert trace.reason == reason and trace.success == (reason == "target_reached")
    assert trace.regrasps == 0 and trace.steps == len(hal.commands)
    assert trace.displacement_achieved == pytest.approx(opening - hal.progress, abs=.0002)
    assert hal.progress == pytest.approx(max(0., opening - .180), abs=.0002)
    assert all(action[6] == 0. for action in hal.commands[1:-1])
    assert hal.width == pytest.approx(.08)


@pytest.mark.parametrize("failure,opening,identified,budget,reason", [
    ("slip", .196, True, 160, "target_reached"),
    ("slip", .196, False, 160, "target_reached"),
    ("stall", .196, True, 160, "target_reached"),
    ("slip", .155, True, 160, "end_stop"),
    ("slip", .196, True, 22, "max_steps"),
])
def test_inward_push_resumes_after_partial_grasp(failure, opening, identified, budget, reason):
    class PartialSlide(MockHAL):
        def step(self, action, *, mode="joint_pos"):
            self.commands.append(action.copy())
            self.width = action[6]
            if self.width > .035:
                self.held = False
            if self.held and opening - self.progress >= .048 - .0001:
                if failure == "slip":
                    self.held = False
                    self.width = 0.
                else:
                    self.width = .024
                    return self.observe()
            self.arm = action[:6].copy()
            if self.held:
                self.progress = self._project(self.arm[:3])
                self.width = .024
            elif action[6] == 0.:
                # The compact pads push on the near face, 12 mm from the centre.
                face = self._at(self.progress)[0] - .012
                if self.arm[0] > face:
                    self.progress = max(0., self.progress - (self.arm[0] - face))
                    self.arm[0] = self._at(self.progress)[0] - .012
            return self.observe()

    class BlockedRegrasp:
        def plan(self, start, goal, **kwargs):
            return PlannedTrajectory(np.stack([start, goal]), 0., 0., "blocked", False)

    hal = PartialSlide("drawer")
    hal.progress, hal.arm, hal.width, hal.held = opening, hal._at(opening), .024, True
    handle = hal.chain.forward_kinematics(hal.arm)[0]
    controller = ArticulationController(hal.chain, hal.chain.morphology, BlockedRegrasp())
    prior = ScrewAxisIdentifier.fit([handle], probe_direction=X) if identified else None
    commands = controller.commands(
        hal, handle, target_displacement=.180, mode="auto", initial_direction_hint=X,
        handle_width_m=.024, approach_and_grasp=False, enable_screw_id=identified,
        enable_compliance=True, max_steps=budget, release_after=True, prior=prior, speed=.8,
    )
    with pytest.raises(StopIteration) as done:
        action = next(commands)
        while True:
            action = commands.send(hal.step(action))
    trace = done.value.value
    assert trace.reason == reason and trace.success == (reason == "target_reached")
    assert trace.regrasps == (failure == "slip")
    assert trace.steps == len(hal.commands) <= budget
    assert hal.width == pytest.approx(.08)
    assert trace.target_displacement == pytest.approx(.180)
    first_closed = next(cmd for cmd in hal.commands if cmd[6] == 0.)
    assert first_closed[0] == pytest.approx(handle.p[0] + .048 - .040, abs=.0001)
    assert trace.displacement_achieved == pytest.approx(opening - hal.progress, abs=.0002)
    if reason == "max_steps":
        assert trace.steps == budget and .048 - .0001 <= trace.displacement_achieved < .180
    else:
        assert hal.progress == pytest.approx(max(0., opening - .180), abs=.0002)


def test_inward_loaded_stop_near_closed_does_not_reopen_or_reapproach():
    hal = MockHAL("drawer")
    hal.progress, hal.arm = .155, hal._at(.155)
    hal.handle = hal.chain.forward_kinematics(hal.arm)[0]
    hal.held, hal.width = True, .024
    trace = _run(hal, initial_direction_hint=X, mode="prismatic", approach_and_grasp=False)
    assert not trace.success and trace.reason == "end_stop"
    assert trace.displacement_achieved == pytest.approx(.155, abs=.0002)
    assert hal.progress == 0. and "front_contact" not in trace.timings_ms


@pytest.mark.parametrize("kind", ["left", "right", "flap", "valve"])
@pytest.mark.parametrize("swivel", [False, True])
def test_interactive_hinges_and_valve(kind, swivel):
    hal = MockHAL(kind, jaw=False, swivel=swivel)
    trace = _run(hal, mode="revolute", target_displacement=1.1, release_after=False)
    assert trace.success and trace.joint_type == "revolute"
    assert trace.axis_estimate.samples_used >= 4
    assert trace.axis_estimate.radius_m == pytest.approx(hal.radius, abs=0.003)
    assert _angle_deg(trace.axis_estimate.axis, hal.axis) < 3
    assert trace.displacement_achieved == pytest.approx(hal.progress, abs=0.005)
    assert hal.progress >= 1.1 and hal.held
    assert hal.width == pytest.approx(0.024)


@pytest.mark.parametrize("kind", ["left", "right"])
def test_blind_straight_pull_binds_on_door(kind):
    adaptive, blind = MockHAL(kind), MockHAL(kind)
    good = _run(adaptive, mode="revolute", target_displacement=1.0)
    bad = _run(blind, mode="revolute", target_displacement=1.0,
               enable_screw_id=False, enable_compliance=False)
    assert good.success and not bad.success
    assert "probe" not in bad.timings_ms and bad.axis_estimate is None
    assert blind.progress < 0.5 and max(blind.loads) > 0.014
    assert bad.max_residual_norm > 2 * good.max_residual_norm
    assert bad.displacement_achieved == pytest.approx(blind.progress - blind.grasp_positions[0])


@pytest.mark.parametrize("kind", ["left", "right", "valve"])
def test_matched_initial_tangent_limits_transverse_loading(kind):
    adaptive, blind = MockHAL(kind), MockHAL(kind)
    for hal, enabled in [(adaptive, True), (blind, False)]:
        hal.arm, hal.held, hal.width = hal._at(0), True, .024
        _run(hal, mode="revolute", target_displacement=1., initial_direction_hint=hal.tangent,
             approach_and_grasp=False, release_after=False,
             enable_screw_id=enabled, enable_compliance=enabled)
    # This track reports transverse error in metres, not a force measurement.
    assert adaptive.progress >= 1. > blind.progress
    assert max(adaptive.loads) * 5 < max(blind.loads)
    commands = np.asarray(blind.commands)[:, :3] - blind.origin
    assert np.max(np.linalg.norm(np.cross(commands, blind.tangent), axis=1)) < .001


def test_auto_converts_metres_and_tracks_valve_through_pi():
    hal = MockHAL("valve")
    trace = _run(hal, target_displacement=0.15)
    assert trace.success and trace.joint_type == "revolute"
    assert trace.target_displacement == pytest.approx(3.75, abs=0.01)
    assert trace.displacement_achieved == pytest.approx(hal.progress, abs=0.005)
    assert hal.progress >= 3.75


def test_short_valve_turn_uses_the_probe_before_a_full_identification_arc():
    hal = MockHAL("valve")
    trace = _run(hal, mode="revolute", target_displacement=0.18)
    assert trace.success and trace.joint_type == "revolute"
    assert 0.18 <= hal.progress < 0.185


def test_orthogonal_admittance_yields_only_on_the_adaptive_path():
    class SideLoadHAL(MockHAL):
        disturbed_at = None

        def step(self, action, *, mode="joint_pos"):
            obs = super().step(action, mode=mode)
            if self.held and self.progress >= 0.04 and self.disturbed_at is None:
                self.arm[:3] += 0.003 * Y
                self.disturbed_at = len(self.commands)
                return self.observe()
            return obs

    for identify, comply in [(True, True), (True, False), (False, True)]:
        hal = SideLoadHAL("drawer")
        trace = _run(hal, enable_screw_id=identify, enable_compliance=comply)
        assert trace.success
        correction = hal.commands[hal.disturbed_at][1] - hal.origin[1]
        if identify and comply:
            assert 0.002 < correction < 0.003
        else:
            assert abs(correction) < 0.0001


def test_lagging_servo_stops_at_measured_drawer_travel():
    class LaggingHAL(MockHAL):
        def observe(self):
            return replace(super().observe(), control_hz=20.)

        def step(self, action, *, mode="joint_pos"):
            cmd = action.copy()
            if self.held:
                cmd[:6] = self.arm + .38 * (cmd[:6] - self.arm)
            return super().step(cmd, mode=mode)

    hal = LaggingHAL("drawer")
    trace = _run(hal)
    assert trace.success
    assert .180 <= hal.progress <= .181
    assert trace.displacement_achieved == pytest.approx(hal.progress, abs=.0002)


def test_loaded_finger_spread_does_not_count_as_handle_travel():
    from rua.articulation.controller import _Servo

    hal = MockHAL("left")
    servo = _Servo(ArticulationController(hal.chain, hal.chain.morphology), hal, 20)
    servo.holding_gap, servo.loaded_pad = .020, -1.
    # Contact holds the negative-Y finger while the opposing pad opens by 24 mm.
    hal.width = .044
    hal.arm[:3] += .012 * Y
    start = servo.pose
    servo.observe()
    np.testing.assert_allclose(servo.contact_pose.p, start.p, atol=1e-8)
    np.testing.assert_allclose(servo.pose.p, start.p + .012 * Y, atol=1e-8)
    np.testing.assert_allclose(servo.ik(servo.pose), hal.arm, atol=1e-7)


def test_already_grasped_blind_drawer_has_no_pregrasp_or_probe():
    hal = MockHAL("drawer", yaw=0.8)
    hal.arm, hal.held, hal.width = hal._at(0), True, 0.024
    trace = _run(hal, approach_and_grasp=False, enable_screw_id=False,
                 initial_direction_hint=hal.tangent, release_after=False)
    assert trace.success and hal.held and "probe" not in trace.timings_ms
    np.testing.assert_allclose(hal.commands[0][:3], hal.origin + 0.010 * hal.tangent, atol=1e-5)
    assert trace.displacement_achieved == pytest.approx(hal.progress)


@pytest.mark.parametrize("jaw", [False, True])
def test_slip_recovery_excludes_free_wrist_motion(jaw):
    hal = MockHAL("drawer", jaw=jaw, yaw=0.53, slips=1, width_sensor=jaw)
    trace = _run(hal)
    assert trace.success and trace.regrasps == 1
    assert hal.progress >= 0.18
    assert trace.displacement_achieved == pytest.approx(hal.progress, abs=0.001)
    assert not hal.held


def test_transient_jaw_compression_does_not_trigger_regrasp():
    class CompressedHAL(MockHAL):
        compressed = False

        def step(self, action, *, mode="joint_pos"):
            obs = super().step(action, mode=mode)
            if self.held and self.progress > .048 and not self.compressed:
                self.compressed = True
                return replace(obs, gripper_width_m=np.array([.010]))
            return obs

    hal = CompressedHAL("drawer")
    trace = _run(hal)
    assert hal.compressed and trace.success and trace.regrasps == 0


def test_empty_jaws_at_nonzero_command_cannot_report_free_motion_as_a_pull():
    hal = MockHAL("drawer")
    hal.handle = Transform(hal.handle.p + .045 * Y, hal.handle.R)
    trace = _run(hal)
    assert not trace.success and trace.reason == "slip"
    assert trace.displacement_achieved == hal.progress == 0


def test_regrasp_callback_uses_the_same_step_budget():
    hal = MockHAL("drawer", slips=1)
    calls = []

    def regrasp(control, last_valid):
        calls.append(last_valid.p.copy())
        q = control.observe().q.copy()
        q[:3] = last_valid.p
        q[control.capabilities.gripper_width_index] = 0.08
        control.step(q.copy())
        q[control.capabilities.gripper_width_index] = 0.016
        control.step(q)

    trace = _run(hal, regrasp_fn=regrasp)
    assert trace.success and trace.regrasps == len(calls) == 1
    np.testing.assert_allclose(calls[0], hal.last_contact, atol=1e-6)
    assert hal.progress >= 0.18


def test_repeated_slip_is_bounded():
    hal = MockHAL("drawer", slips=4)
    trace = _run(hal)
    assert not trace.success and trace.regrasps == 2
    assert trace.reason == "slip" and not hal.held


def test_hard_stop_is_not_reported_as_target_travel():
    hal = MockHAL("drawer", stop=0.072)
    trace = _run(hal)
    assert trace.reason == "end_stop" and not trace.success
    assert trace.displacement_achieved == pytest.approx(0.072, abs=0.001)
    assert trace.steps < 100 and not hal.held


def test_release_is_inside_the_tick_budget():
    hal = MockHAL("left")
    trace = _run(hal, max_steps=18)
    assert not trace.success and trace.reason == "max_steps"
    assert trace.steps == 18 and hal.width == pytest.approx(0.08)


def test_find_frontmost_handle_and_color_override():
    rng = np.random.default_rng(101)

    def cluster(name, colour, centre, extents):
        centre, extents = np.array(centre), np.array(extents)
        axes = np.column_stack((Z, Y, -X))
        points = centre + (rng.uniform(-0.5, 0.5, (500, 3)) * extents) @ axes.T
        points += rng.normal(0, 0.001, points.shape)
        return PerceivedObject(
            name, points, np.zeros_like(points), centre, points.min(0), points.max(0),
            centre, axes, extents, np.zeros(3), colour,
        )

    front = cluster("a", "red", [0.45, 0.08, 0.35], [0.14, 0.024, 0.022])
    back = cluster("b", "blue", [0.55, -0.08, 0.35], [0.13, 0.024, 0.022])
    panel = cluster("c", "blue", [0.6, 0, 0.3], [0.48, 0.33, 0.02])
    scene = SceneSnapshot(0, 0, Z, (panel, front, back), np.empty((0, 3)), panel.points)
    robot = _robot()
    controller = ArticulationController(KinematicChain(robot), robot)
    for query, expected in [("handle", front), ("blue handle", back)]:
        pose, width = controller.find_handle_pose(scene, query, approach_hint=X)
        np.testing.assert_allclose(pose.p, expected.obb_center, atol=0.003)
        np.testing.assert_allclose(pose.R[:, 2], X)
        assert abs(pose.R[:, 1] @ Y) > 0.99
        assert np.linalg.det(pose.R) == pytest.approx(1.0)
        assert width == pytest.approx(0.024, abs=0.003)


def _fixture_cloud(kind, painted, hinge=0):
    rng = np.random.default_rng(39)
    yaw = rodrigues(Z, -.24)
    centre = np.array([.51, -.03, .145])

    def box(n, offset, size):
        return offset + rng.uniform(-.5, .5, (n, 3)) * size

    if kind == "valve":
        angle = rng.uniform(0, 2 * np.pi, 1500)
        support = np.column_stack((.043 * np.cos(angle) - .089, .043 * np.sin(angle),
                                   rng.uniform(-.13, -.055, len(angle))))
        body = np.vstack([support, box(450, [-.041, 0, -.039], [.11, .027, .019])])
        handle = box(320, [0, 0, 0], [.02, .021, .054])
    else:
        panel = box(4800, [.055, .075 * hinge, 0], [.012, .24 if hinge else .30, .26])
        size = [.02, .112, .019] if kind == "drawer" else [.02, .019, .10]
        handle = box(450, [0, 0, 0], size)
        major = Y if kind == "drawer" else Z
        mounts = [box(95, .03 * X + side * .043 * major, [.04, .012, .012])
                  for side in (-1, 1)]
        body = np.vstack([panel, *mounts])
    points = centre + np.vstack([body, handle]) @ yaw.T
    rgb = np.full_like(points, 130.)
    if painted:
        rgb[-len(handle):] = [34., 190., 147.]
        rgb[-len(handle) // 2:] *= .43
        rgb[:25] = [225., 15., 32.]  # unrelated speckles
    obj = PerceivedObject(
        "fixture", points, np.zeros_like(points), points.mean(0), points.min(0), points.max(0),
        points.mean(0), yaw, np.ptp(points @ yaw, axis=0), rgb.mean(0),
    )
    scene = SceneSnapshot(0, 0., Z, (obj,), np.empty((0, 3)), points)
    return scene, (points, rgb), centre, yaw


@pytest.mark.parametrize("kind", ["drawer", "door", "valve"])
@pytest.mark.parametrize("painted", [False, True])
def test_handle_inside_fixture(kind, painted):
    scene, rgbd, centre, yaw = _fixture_cloud(kind, painted)
    robot = _robot()
    controller = ArticulationController(KinematicChain(robot), robot)
    pose, width = controller.find_handle_pose(scene, rgbd=rgbd if painted else None)
    assert np.linalg.norm(pose.p - centre) < .010
    assert .014 < width < .026
    assert np.linalg.det(pose.R) == pytest.approx(1.)
    assert pose.R[:, 2] @ (-Z if kind == "valve" else yaw @ X) > .98
    closing = Z if kind == "drawer" else yaw @ Y
    assert abs(pose.R[:, 1] @ closing) > .98


def test_single_visible_bar_face_seats_inside_pad_depth():
    scene, _, centre, yaw = _fixture_cloud("drawer", False)
    obj = scene.objects[0]
    pts = (obj.points[-450:] - centre) @ yaw
    pts[:, 0] = -.010
    front = centre + pts @ yaw.T
    cloud = np.vstack([obj.points[:-450], front])
    scene = replace(scene, objects=(replace(obj, points=cloud),), all_scene_points=cloud)
    robot = _robot()
    controller = ArticulationController(KinematicChain(robot), robot)
    pose, width = controller.find_handle_pose(scene)
    assert .014 < width < .023
    assert np.linalg.norm(pose.p - centre) < .005
    assert 0 < (pose.p - front.mean(0)) @ pose.R[:, 2] < robot.hand.pad_depth_m


def test_painted_top_knob_keeps_support_when_colour_split():
    scene, rgbd, centre, _ = _fixture_cloud("valve", True)
    obj = scene.objects[0]
    knob = replace(obj, object_id="handle", points=obj.points[-320:])
    scene = replace(scene, objects=(knob, replace(obj, points=obj.points[:-320])))
    robot = _robot()
    controller = ArticulationController(KinematicChain(robot), robot)
    pose, width = controller.find_handle_pose(scene, rgbd=rgbd)
    assert .014 < width < .026
    assert np.linalg.norm(pose.p - centre) < .010
    assert pose.R[:, 2] @ -Z > .98
    assert controller._fixture is not None


@pytest.mark.parametrize("side", [-1, 1])
def test_off_centre_bar_identifies_hinge_from_short_opening_stroke(side):
    scene, _, centre, yaw = _fixture_cloud("door", False, side)
    robot = _robot()
    controller = ArticulationController(KinematicChain(robot), robot)
    pose, _ = controller.find_handle_pose(scene)
    _, pivot, up = controller._fixture
    truth = centre + yaw @ np.array([.055, .195 * side, 0])
    assert np.linalg.norm(pivot - truth) < .016
    stroke = [Transform(truth + rodrigues(-side * Z, a) @ (pose.p - truth), pose.R)
              for a in np.linspace(0, .09, 6)]
    direction = normalize(stroke[-1].p - pose.p)
    est = ScrewAxisIdentifier.from_support(stroke, pivot, up, direction)
    assert est.joint_type == "revolute" and est.axis @ (-side * Z) > .99
    assert est.radius_m == pytest.approx(np.linalg.norm(centre - truth), abs=.015)


def test_flipped_jaws_avoid_wrist_limit():
    hal = MockHAL("drawer")
    robot = _robot()
    joints = tuple(replace(joint, lower=-.5, upper=.5) if i >= 3 else joint
                   for i, joint in enumerate(robot.arm_joints))
    robot = replace(robot, arm_joints=joints)
    hal.chain = KinematicChain(robot)
    hal.handle = Transform(hal.handle.p, hal.handle.R @ np.diag([-1., -1., 1.]))
    trace = _run(hal)
    assert trace.success and hal.progress >= .18
    assert np.max(abs(np.array(hal.commands)[:, 3:6])) < .01


@pytest.mark.parametrize("cached", [False, True])
def test_dsl_drawer_closes_from_open_and_preserves_opening_axis(cached):
    from rua import compile_pipeline
    from rua.primitives.manipulation import ManipulationRuntime, manipulation_registry

    hal = MockHAL("drawer")
    robot = replace(hal.chain.morphology, capsules=(LinkCapsule(5, np.zeros(3), .02 * Z, .008),))
    runtime = ManipulationRuntime(morphology=robot)
    registry = manipulation_registry(runtime)
    for mm in (180, -180):
        centre = hal._at(hal.progress)[:3]
        size = np.array([.018, .100, .018])
        pts = centre + (np.indices((2, 2, 2)).reshape(3, -1).T - .5) * size
        obj = PerceivedObject(
            "handle", pts, np.zeros_like(pts), centre, pts.min(0), pts.max(0),
            centre, np.eye(3), size, np.zeros(3),
        )
        runtime.ctx.scene = SceneSnapshot(0, 0., Z, (obj,), np.empty((0, 3)), pts)
        if not cached:
            runtime.ctx.metadata.pop("screw_axes", None)
        policy = compile_pipeline(f'articulate("handle", target_mm={mm})', hal, registry=registry)
        for _ in range(240):
            count = len(hal.commands)
            output = policy.step(hal.observe())
            assert len(hal.commands) == count
            hal.step(output.action)
            if policy.done:
                break
        assert policy.done
        assert hal.progress == pytest.approx(.18 if mm > 0 else 0., abs=.001)
        assert runtime.history[-1]["displacement"] == pytest.approx(mm / 1000., abs=.001)
        assert runtime.ctx.metadata["screw_axes"]["handle"].axis @ X < -.99

