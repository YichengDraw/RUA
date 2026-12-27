"""Analytical contact tests. Only the test fixture knows the socket geometry."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import Voronoi, cKDTree

from rua.hal import RobotCapabilities, RobotObservation
from rua.mating import (
    CompliantMatingController,
    ContactMonitor,
    SpiralSearchPolicy,
    chamfer_tilt_rotation,
    estimate_socket_entry_from_cloud,
    orthonormal_basis,
)
from rua.morphology.kinematics import KinematicChain
from rua.types import HandSpec, JointSpec, RobotMorphology, Transform


@pytest.mark.parametrize("radius,pitch", [(0.015, 0.0022), (0.009, 0.001), (0.003, 0.004)])
def test_spiral_covers_entire_disk(radius, pitch):
    points = np.array(list(SpiralSearchPolicy(radius, pitch)))
    r = np.linalg.norm(points, axis=1)
    np.testing.assert_array_equal(points[0], [0, 0])
    assert np.all(np.diff(r) >= -1e-14)
    assert r[-1] == pytest.approx(radius)
    assert np.max(np.linalg.norm(np.diff(points, axis=0), axis=1)) <= pitch

    # Check actual arc length (including the transition onto the rim).
    b = 0.6 * pitch / (2 * np.pi)
    t = r / b
    arc = 0.5 * b * (t * np.hypot(1, t) + np.arcsinh(t))
    rim = np.isclose(r, radius, atol=1e-12, rtol=0)
    angles = np.arctan2(points[rim, 1], points[rim, 0])
    sweep = (angles - radius / b) % (2 * np.pi)
    sweep[-1] = 2 * np.pi
    arc[rim] += radius * sweep
    np.testing.assert_allclose(np.diff(arc), arc[-1] / (len(arc) - 1), atol=1e-12)

    # On each clipped Voronoi cell, distance to its site is convex. A maximum
    # lies at a Voronoi vertex or on the circle. Bound between boundary probes
    # by the half-arc length using the 1-Lipschitz distance to the sample set.
    tree = cKDTree(points)
    vertices = Voronoi(points).vertices
    inside = vertices[np.linalg.norm(vertices, axis=1) <= radius]
    assert tree.query(inside)[0].max() <= pitch / 2
    theta = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
    circle = radius * np.column_stack((np.cos(theta), np.sin(theta)))
    assert tree.query(circle)[0].max() + np.pi * radius / len(theta) <= pitch / 2


def test_default_sweep_covers_tight_clearance_disk_within_two_hundred_ticks():
    points = np.array(list(SpiralSearchPolicy()))
    radius = 0.015
    assert len(points) <= 200 and np.linalg.norm(points, axis=1).max() <= radius
    tree = cKDTree(points)
    vertices = Voronoi(points).vertices
    inside = vertices[np.linalg.norm(vertices, axis=1) <= radius]
    assert tree.query(inside)[0].max() <= 0.0015
    theta = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
    rim = radius * np.column_stack((np.cos(theta), np.sin(theta)))
    assert tree.query(rim)[0].max() + np.pi * radius / len(theta) <= 0.0015
    blocked = MockHAL(dx=0.020)
    trace = blocked.execute()
    assert trace.reason == "search_exhausted"
    assert trace.spiral_points_searched == len(points) and trace.steps < 240


def test_search_frame_tilt_and_contact_thresholds():
    u, v, n = orthonormal_basis(np.array([0.5, -2.0, 0.3]))
    basis = np.column_stack((u, v, n))
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.cross(u, v), n)
    tilt = chamfer_tilt_rotation(n, u + n, 5.0)
    angle = np.deg2rad(5)
    np.testing.assert_allclose(tilt @ n, np.cos(angle) * n + np.sin(angle) * u)
    assert list(SpiralSearchPolicy(0)) == [(0, 0)]
    with pytest.raises(ValueError):
        SpiralSearchPolicy(spiral_pitch_m=0)
    with pytest.raises(ValueError):
        orthonormal_basis(np.zeros(3))
    monitor = ContactMonitor()
    assert monitor.axial_progress(u + 0.02 * n, u, 2 * n) == pytest.approx(0.02)
    assert monitor.detect_touchdown(0.003, 0.0008, 0.0001)
    assert monitor.detect_touchdown(0.003, 0.002, 0.0025)
    assert not monitor.detect_touchdown(0.003, 0.0029, 0.0001, 12)
    assert monitor.detect_hole_engagement(0.003, 0.0, 0.0)
    assert not monitor.detect_hole_engagement(0.0029, 0.0, 0.0)
    assert not monitor.detect_hole_engagement(0.006, 0.0, 0.004)
    assert monitor.detect_wedge(0.0001, 0.0035, 0.0034)
    assert not monitor.detect_wedge(0.003, 0.0035, 0.0005, 20.0)


@pytest.mark.parametrize("side", [False, True])
@pytest.mark.parametrize("dark", [False, True])
def test_socket_entry_from_noisy_offset_cavity(side, dark):
    rng = np.random.default_rng(17)
    if side:
        angle = np.deg2rad(12)
        axis = np.array([np.cos(angle), np.sin(angle), 0])
        u, v = np.array([-np.sin(angle), np.cos(angle), 0]), np.array([0, 0, 1])
        hint = np.array([1.0, 0, 0])
    else:
        axis = np.array([0, 0, -1])
        u, v = np.eye(3)[:2]
        hint = None
    origin = np.array([0.18, -0.22, 0.05])
    hole = np.array([0.008, -0.005])
    xy = rng.uniform([-0.036, -0.028], [0.036, 0.028], size=(3500, 2))
    bore = np.linalg.norm(xy - hole, axis=1) < 0.010
    face = np.column_stack((xy, bore * 0.016))
    if dark:
        face = face[~bore]
    walls = rng.uniform([-0.036, -0.028, 0], [0.036, 0.028, 0.032], (1600, 3))
    walls[:800, 0] = 0.036 * np.sign(walls[:800, 0])
    walls[800:, 1] = 0.028 * np.sign(walls[800:, 1])
    points = origin + np.vstack([face, walls]) @ np.stack([u, v, axis])
    points += rng.normal(0, 0.00045, points.shape)
    center, direction = estimate_socket_entry_from_cloud(points, insert_axis_hint=hint)
    assert np.linalg.norm(center - (origin + hole[0] * u + hole[1] * v)) < 0.0025
    assert direction @ axis > 0.999


@pytest.mark.parametrize("visible_slots", [1, 2])
def test_two_blade_socket_aims_between_slots_even_when_one_is_occluded(visible_slots):
    yz = np.mgrid[-40:40.1:0.5, -30:30.1:0.5].reshape(2, -1).T / 1000
    # Offset the pair so the two-slot case cannot pass by aiming at the box center.
    shift = 0.004 if visible_slots == 2 else 0.
    for y in (-0.007, 0.007)[:visible_slots]:
        yz = yz[(abs(yz[:, 0] - y - shift) > 0.00125) | (abs(yz[:, 1]) > 0.0037)]
    points = np.c_[np.zeros(len(yz)), yz]
    center, axis = estimate_socket_entry_from_cloud(
        points, insert_axis_hint=np.array([1., 0., 0.]), paired_slots=True,
    )
    np.testing.assert_allclose(center, [0., shift, 0.], atol=0.0004)
    np.testing.assert_allclose(axis, [1., 0., 0.])


@pytest.mark.parametrize("paired", [True, False])
def test_sparse_side_socket_rejects_two_edge_gaps(paired):
    rng = np.random.default_rng(86)
    center = np.array([0.0598, 0.0905, 0.1000])
    # Most returns surround two patches of missing depth 45 mm left of
    # centre. Only 34 more returns describe the rest of the front face.
    t = np.linspace(0, 2 * np.pi, 26, endpoint=False)
    ring = 0.005 * np.column_stack((np.cos(t), np.sin(t)))
    face = rng.uniform([-0.060, -0.040], [0.060, 0.040], (34, 2))
    face[:4] = [[-0.060, -0.040], [-0.060, 0.040], [0.060, -0.040], [0.060, 0.040]]
    yz = np.vstack((face, ring + [-0.045, -0.010], ring + [-0.045, 0.010]))
    points = center + np.c_[np.zeros(86), yz] + rng.normal(0, 0.0004, (86, 3))
    entry, axis = estimate_socket_entry_from_cloud(
        points, insert_axis_hint=np.array([1., 0., 0.]), paired_slots=paired,
    )
    assert np.linalg.norm(entry - center) < 0.008
    assert axis[0] > 0.999


@pytest.mark.parametrize("gap", [(0.045, 0.), (0., -0.031)])
def test_dense_side_socket_rejects_missing_depth_at_either_edge(gap):
    yz = np.mgrid[-60:61, -40:41].reshape(2, -1).T / 1000
    yz = yz[np.linalg.norm(yz - gap, axis=1) > 0.007]
    entry, _ = estimate_socket_entry_from_cloud(
        np.c_[np.zeros(len(yz)), yz], insert_axis_hint=np.array([1., 0., 0.]),
    )
    np.testing.assert_allclose(entry, 0., atol=0.0004)


@pytest.mark.parametrize("partial", [True, False])
def test_sparse_rim_with_partial_floor_or_incomplete_contrast(partial):
    rng = np.random.default_rng(31)
    center = np.array([0.008, -0.004])
    xy = np.mgrid[-40:41:3, -30:31:3].reshape(2, -1).T / 1000
    inside = np.linalg.norm(xy - center, axis=1) < 0.011
    if partial:
        # The visible half of the floor has a biased centroid.
        floor = xy[inside & (xy[:, 0] > center[0])]
        xy = xy[~inside]
    else:
        # Spurious depth returns fill the gap at rim height. Only the recessed
        # returns can disambiguate this socket from a solid face.
        floor = xy[inside]
    points = np.vstack([np.c_[xy, np.zeros(len(xy))], np.c_[floor, -0.015 * np.ones(len(floor))]])
    points += rng.normal(0, 0.00055, points.shape)
    estimated, axis = estimate_socket_entry_from_cloud(points)
    assert np.linalg.norm(estimated - np.r_[center, 0]) < 0.0025
    np.testing.assert_array_equal(axis, [0, 0, -1])


class MockHAL:
    """Cartesian stage, two wrist axes, rigid rim and a cylindrical 1.5 mm clearance.

    A wedged peg bears on one wall at 10 mm. The latch clears only when the
    command follows the lateral deflection and physically unloads by 3 mm.
    """

    clearance = 0.0015
    surface = np.array([0.0, 0.0, 0.05])

    def __init__(
        self, dx=0.0, dy=0.0, *, wedge=False, multi=False, side=False, effort=True, floor=0.034
    ):
        self.n = np.array([1.0, 0, 0]) if side else np.array([0.0, 0, -1])
        self.hole = self.surface + (np.array([0, dx, dy]) if side else np.array([dx, dy, 0]))
        self.floor = floor
        self.wedge = wedge
        self.jammed = False
        self.unloaded = False
        self.released = False
        self.captured_at = None
        self.commands = []
        self.history = []
        self.arm = [0, 1, 2, 3, 4] if multi else [1, 2, 3, 4, 5]
        self.fingers = [5, 6, 7] if multi else [0]
        self.closed = np.array([0.9, -0.8, 0.7]) if multi else np.zeros(1)
        self.opened = np.zeros(3) if multi else np.array([0.08])
        self.capabilities = RobotCapabilities(
            dof=9 if multi else 7, arms=1, action_modes=("joint_pos",),
            has_depth=False, has_effort=effort, has_tactile=False,
            gripper_width_index=None if multi else 0,
        )
        joints = tuple(
            JointSpec(
                str(i), "prismatic" if i < 3 else "revolute", np.eye(3)[i % 3],
                Transform.identity(), -0.5, 0.5, qpos_index=index,
            )
            for i, index in enumerate(self.arm)
        )
        hand = HandSpec(
            "multi_finger" if multi else "parallel_jaw", np.zeros(3), self.n,
            np.array([0.0, 1.0, 0.0]), 0.08, 0.0, 0.01, 0.01,
            hand_joint_indices=tuple(self.fingers) if multi else (),
            closed_ctrl=self.closed if multi else np.zeros(0),
            open_ctrl=self.opened if multi else np.zeros(0),
        )
        self.morphology = RobotMorphology("stage", Transform.identity(), joints, hand)
        self.chain = KinematicChain(self.morphology)
        self.entry = Transform(self.surface, self.chain.forward_kinematics(np.zeros(5))[0].R)
        self.q = np.zeros(self.capabilities.dof)
        self.q[self.arm[:3]] = self.surface - 0.085 * self.n + np.array([0.012, -0.008, 0.0])
        self.q[self.fingers] = self.closed + 0.2 * (self.opened - self.closed)
        self.q[-1] = 0.37  # An unrelated actuator must never move.
        self.dq = np.zeros_like(self.q)
        self.load = np.zeros_like(self.q)

    def observe(self):
        return RobotObservation(
            timestamp_ns=10_000_000 * len(self.history), q=self.q, dq=self.dq,
            effort=self.load if self.capabilities.has_effort else None, control_hz=100,
        )

    def step(self, action, *, mode="joint_pos"):
        assert mode == "joint_pos" and action.shape == self.q.shape
        assert action[-1] == 0.37
        self.commands.append(action.copy())
        q = action.copy()
        fraction = (q[self.fingers] - self.closed) / (self.opened - self.closed)
        np.testing.assert_allclose(fraction, fraction[0], atol=1e-8)
        if fraction[0] > 0.21 and not self.released:
            self.released = True
            self.release_tick = len(self.history)
        if not self.released:
            q[self.fingers] = self.closed + 0.2 * (self.opened - self.closed)
            pos = action[self.arm[:3]]
            depth = (pos - self.hole) @ self.n
            lateral = pos - self.hole - depth * self.n
            if depth > 0:
                if np.linalg.norm(lateral) > self.clearance and self.captured_at is None:
                    depth = 0.0
                else:
                    if self.captured_at is None:
                        self.captured_at = pos.copy()
                    if np.linalg.norm(lateral) > self.clearance:
                        lateral *= self.clearance / np.linalg.norm(lateral)
                    if self.wedge and not self.unloaded and depth >= 0.010 and not self.jammed:
                        self.jammed = True
                        self.contact_lateral = 0.2 * lateral
                    if self.jammed:
                        recentered = np.linalg.norm(lateral - self.contact_lateral) < 0.0001
                        if depth <= 0.00705 and recentered and self.wedge != "permanent":
                            self.unloaded = True
                            self.jammed = False
                        else:
                            depth = min(depth, 0.010)
                            lateral = self.contact_lateral
                    depth = min(depth, self.floor)
                    # A tapered seat below the parallel bore gently recenters the tool.
                    if depth > 0.014:
                        lateral *= min(1.0, 0.00015 / max(1e-12, np.linalg.norm(lateral)))
                q[self.arm[:3]] = self.hole + lateral + depth * self.n
        self.load = 2500 * (action - q)
        self.dq = 100 * (q - self.q)
        self.q = q
        self.history.append(q.copy())
        return self.observe()

    def execute(self, **kwargs):
        controller = CompliantMatingController(self.chain, self.morphology)
        return controller.execute(self, self.entry, insert_axis=self.n, **kwargs)


@pytest.mark.parametrize("dx,dy", [(6, 0), (-7, 0), (0, 8), (0, -9), (5, 6), (-6, -6)])
def test_paired_visual_ablation_and_guarded_insertion(dx, dy):
    x, y = dx / 1000, dy / 1000
    fixture = {"dx": x, "dy": y, "wedge": True, "multi": dx < 0, "effort": dy != 0}
    tilt = 4.0 if dx < 0 else 0.0
    visual = MockHAL(**fixture)
    blocked = visual.execute(enable_spiral_search=False, chamfer_tilt_deg=tilt)
    assert not blocked.success and blocked.touchdown_detected
    assert blocked.insertion_depth_m == blocked.spiral_points_searched == 0
    assert blocked.wedge_recoveries == 0 and not visual.released
    straight = np.array(visual.commands)[:, visual.arm[:3]]
    standoff = np.argmin(abs(straight[:, 2] - 0.095))
    np.testing.assert_allclose(straight[standoff], [0, 0, 0.095], atol=2e-5)
    np.testing.assert_allclose(straight[standoff:, :2], 0, atol=2e-5)
    approach = straight[standoff:, 2] - visual.surface[2]
    travel = -np.diff(approach)
    assert np.max(travel) <= 0.010 + 2e-5
    assert np.max(travel[approach[:-1] <= 0.015 + 2e-5]) <= 0.003 + 2e-5

    hal = MockHAL(**fixture)
    trace = hal.execute(chamfer_tilt_deg=tilt)
    assert trace.success, trace
    assert trace.touchdown_detected and trace.spiral_points_searched > 1
    assert trace.steps == len(hal.history) <= 260
    assert trace.max_effort_proxy > 0 and trace.wedge_recoveries == 1
    assert hal.unloaded and hal.released
    assert trace.insertion_depth_m == pytest.approx(0.032, abs=0.0001)
    # The trace records the first capture sample, before wall relaxation.
    offset = trace.engagement_offset_m * [1, -1]
    path = np.array(list(SpiralSearchPolicy()))
    clear = np.linalg.norm(path - [x, -y], axis=1) <= hal.clearance
    np.testing.assert_allclose(trace.engagement_offset_m, path[clear][0], atol=1e-10)
    np.testing.assert_allclose(offset, hal.captured_at[:2], atol=2e-5)
    assert np.linalg.norm(offset - [x, y]) <= hal.clearance
    history = np.array(hal.history)
    positions = history[:, hal.arm[:3]]
    assert np.max(np.abs(np.diff(history[:, hal.arm], axis=0))) <= 0.02 + 1e-6
    assert np.linalg.norm(positions[hal.release_tick, :2] - [x, y]) <= 0.00016
    assert np.max(np.abs(history[:, hal.arm[3:]])) == pytest.approx(np.deg2rad(tilt), abs=1e-4)
    np.testing.assert_allclose(history[hal.release_tick, hal.arm[3:]], 0, atol=1e-4)
    assert np.min(np.diff(0.05 - positions[:hal.release_tick, 2])) == pytest.approx(
        -0.003, abs=2e-5
    )
    grip = np.array(hal.commands)[:, hal.fingers]
    np.testing.assert_allclose(grip[:hal.release_tick] - hal.closed, 0)
    opening = grip[hal.release_tick:hal.release_tick + 5, 0] - hal.closed[0]
    assert np.all(np.diff(opening / (hal.opened[0] - hal.closed[0])) > 0)
    np.testing.assert_allclose(grip[hal.release_tick + 4:] - hal.opened, 0, atol=1e-10)
    retreat = positions[hal.release_tick:] - positions[hal.release_tick]
    np.testing.assert_allclose(retreat[:8], 0, atol=2e-5)
    np.testing.assert_allclose(retreat[:, :2], 0, atol=2e-5)
    np.testing.assert_allclose(retreat[-1], -0.060 * hal.n, atol=2e-5)


@pytest.mark.parametrize("miss_mm,rim_error_mm", [(3.5, 3.2), (5, -1.8), (6, -3.2), (8, 3.2)])
def test_noisy_rim_needs_measured_touchdown_before_capture(miss_mm, rim_error_mm):
    for search in (False, True):
        hal = MockHAL(dx=miss_mm / 1000, effort=False)
        hal.entry = Transform(hal.surface - rim_error_mm / 1000 * hal.n, hal.entry.R)
        trace = hal.execute(enable_spiral_search=search)
        assert trace.touchdown_detected
        if search:
            assert trace.success and hal.released
            assert 1 < trace.spiral_points_searched <= 60
            assert trace.insertion_depth_m == pytest.approx(0.032, abs=0.0001)
        else:
            assert trace.reason == "blocked_at_entry" and not hal.released
            assert trace.spiral_points_searched == trace.insertion_depth_m == 0


def test_small_rim_deflections_cost_one_tick_per_search_point():
    class UnevenRim(MockHAL):
        def step(self, action, *, mode="joint_pos"):
            super().step(action, mode=mode)
            if (action[self.arm[:3]] - self.surface) @ self.n > 0:
                self.q[self.arm[:3]] += (len(self.history) % 2) * 0.0003 * self.n
            return self.observe()

    hal = UnevenRim(dx=0.020, effort=False)
    trace = hal.execute(search_radius_m=0.008)
    assert trace.reason == "search_exhausted" and not hal.released
    path = np.array(list(SpiralSearchPolicy(0.008)))
    commands = np.array(hal.commands)[-len(path):, hal.arm[:2]]
    np.testing.assert_allclose(commands, path * [1, -1], atol=2e-5)


class HeldPeg(MockHAL):
    response = 1.

    def observe(self):
        return replace(super().observe(), gripper_width_m=self.q[self.fingers])

    def step(self, action, *, mode="joint_pos"):
        command = action.copy()
        z = self.arm[2]
        command[z] = self.q[z] + self.response * (action[z] - self.q[z])
        return super().step(command, mode=mode)


@pytest.mark.parametrize("response", [1.0, 0.45])
def test_loaded_peg_moves_between_probe_points_above_rim(response):
    hal = HeldPeg(dx=0.006, effort=False)
    hal.response = response
    trace = hal.execute(max_steps=380, release_after=False)
    assert trace.success and trace.spiral_points_searched > 1
    np.testing.assert_allclose(trace.engagement_offset_m * [1, -1], hal.captured_at[:2], atol=2e-5)
    commands = np.asarray(hal.commands)[:, hal.arm[:3]]
    shifts = np.linalg.norm(np.diff(commands[:, :2], axis=0), axis=1) > 0.0005
    near_face = abs(commands[1:, 2] - hal.surface[2]) < 0.003
    transfers = commands[1:][shifts & near_face]
    assert len(transfers) == trace.spiral_points_searched - 1
    assert np.all(transfers[:, 2] > hal.surface[2])


def test_unloaded_transfers_leave_time_for_outer_spiral_and_release():
    hal = HeldPeg(dx=0.0148)
    trace = hal.execute(max_steps=300)
    assert trace.success and hal.released
    assert trace.spiral_points_searched > 140
    assert trace.steps <= 300


@pytest.mark.parametrize("binding_depth", [0.003, 0.0065])
def test_side_load_during_capture_or_descent_unloads_before_next_advance(binding_depth):
    class SideLoad(MockHAL):
        binding_tick = None

        def step(self, action, *, mode="joint_pos"):
            super().step(action, mode=mode)
            if self.binding_tick is None and self.surface[2] - self.q[self.arm[2]] >= binding_depth:
                self.q[self.arm[0]] += 0.0028
                self.binding_tick = len(self.history)
                self.stopped_at = self.q[self.arm[:3]]
            return self.observe()

    hal = SideLoad(dx=0.005, effort=False)
    trace = hal.execute()
    assert trace.success and trace.wedge_recoveries == 1
    retreat = hal.commands[hal.binding_tick][hal.arm[:3]] - hal.stopped_at
    np.testing.assert_allclose(retreat, -0.003 * hal.n, atol=2e-5)
    assert trace.insertion_depth_m == pytest.approx(0.032, abs=0.0001)


@pytest.mark.parametrize("floor", [0.025, 0.0316])
def test_direct_hit_without_search_and_clean_early_floor(floor):
    hal = MockHAL(side=True, floor=floor, effort=False)
    trace = hal.execute(enable_spiral_search=False, release_after=False)
    assert trace.success and trace.reason == "bottom_out"
    assert not trace.touchdown_detected and not hal.released
    assert trace.spiral_points_searched == trace.wedge_recoveries == 0
    assert trace.insertion_depth_m == pytest.approx(floor)


def test_shallow_target_caps_preload_at_engagement_depth():
    hal = MockHAL(0.006)
    trace = hal.execute(target_depth_m=0.003, release_after=False)
    assert trace.success and trace.spiral_points_searched > 1
    assert trace.insertion_depth_m == pytest.approx(0.003, abs=1e-6)
    np.testing.assert_allclose(trace.engagement_offset_m * [1, -1], hal.captured_at[:2], atol=2e-5)


def test_visual_ablation_does_not_unwedge_after_direct_entry():
    hal = MockHAL(wedge=True)
    trace = hal.execute(enable_spiral_search=False)
    assert not trace.success and trace.reason == "wedged"
    assert trace.wedge_recoveries == 0 and not hal.released


@pytest.mark.parametrize("side,gain", [(False, 0.25), (True, 0.12)])
def test_slow_free_motion_is_not_surface_contact(side, gain):
    class LaggedHAL(MockHAL):
        def step(self, action, *, mode="joint_pos"):
            command = action.copy()
            command[self.arm] = self.q[self.arm] + gain * (action[self.arm] - self.q[self.arm])
            return super().step(command, mode=mode)

    hal = LaggedHAL(effort=False, side=side)
    trace = hal.execute(release_after=False)
    assert trace.success and not trace.touchdown_detected
    assert trace.spiral_points_searched == 0
    assert (hal.q[hal.arm[:3]] - hal.surface) @ hal.n == pytest.approx(0.032, abs=0.0001)


@pytest.mark.parametrize("gain", [0.25, 0.12])
def test_partial_drop_holds_lateral_position_while_slow_drive_engages(gain):
    class SlowAxialStage(MockHAL):
        def step(self, action, *, mode="joint_pos"):
            command = action.copy()
            axis = self.arm[2]
            command[axis] = self.q[axis] + gain * (action[axis] - self.q[axis])
            return super().step(command, mode=mode)

    hal = SlowAxialStage(dx=0.006, effort=False)
    trace = hal.execute(release_after=False)
    assert trace.success and trace.touchdown_detected
    np.testing.assert_allclose(trace.engagement_offset_m * [1, -1], hal.captured_at[:2], atol=2e-5)
    assert trace.insertion_depth_m == pytest.approx(0.032, abs=0.0001)


def test_wrist_motion_from_a_levered_peg_is_not_a_hole_drop():
    class LeveredPeg(MockHAL):
        def observe(self):
            return replace(super().observe(), gripper_width_m=self.q[self.fingers])

        def step(self, action, *, mode="joint_pos"):
            super().step(action, mode=mode)
            if self.captured_at is not None:
                # The wrist yields as the peg rotates between the pads.
                self.q[self.fingers] += 0.008
            return self.observe()

    hal = LeveredPeg(dx=0.004)
    trace = hal.execute(search_radius_m=0.006)
    assert trace.touchdown_detected and hal.captured_at is not None
    assert not trace.success and not hal.released
    assert trace.insertion_depth_m == 0.


def test_transient_jaw_spread_during_guarded_hold_invalidates_depth():
    class SlippingJaw(MockHAL):
        slipped = False

        def observe(self):
            return replace(super().observe(), gripper_width_m=self.q[self.fingers])

        def step(self, action, *, mode="joint_pos"):
            obs = super().step(action, mode=mode)
            if not self.slipped and (self.q[self.arm[:3]] - self.surface) @ self.n >= 0.029:
                self.slipped = True
                return replace(obs, gripper_width_m=obs.gripper_width_m + 0.005)
            return obs

    hal = SlippingJaw(dx=0.005, floor=0.029)
    trace = hal.execute()
    assert hal.slipped and not trace.success and not hal.released
    assert trace.reason == "jaw_spread"


def test_unload_before_release_detects_rebound():
    class SpringBack(MockHAL):
        def step(self, action, *, mode="joint_pos"):
            arm = self.arm[:3]
            depth = (self.q[arm] - self.surface) @ self.n
            if depth >= 0.031 and np.linalg.norm(action[arm] - self.q[arm]) < 0.0001:
                action = action.copy()
                action[arm] = self.surface + 0.004 * self.n
            return super().step(action, mode=mode)

    blocked = SpringBack(dx=0.005)
    trace = blocked.execute()
    assert not trace.success and trace.reason == "unstable_contact" and not blocked.released
    assert trace.insertion_depth_m == pytest.approx(0.004)


def test_bottom_out_requires_28_mm_and_unloads_before_opening():
    shallow = MockHAL(dx=0.005, floor=0.0275)
    trace = shallow.execute()
    assert not trace.success and not shallow.released

    hal = MockHAL(dx=0.005, floor=0.028)
    trace = hal.execute()
    assert trace.success and trace.reason == "bottom_out"
    opening = np.array(hal.commands)[hal.release_tick:hal.release_tick + 8, hal.arm[:3]]
    np.testing.assert_allclose((opening - hal.surface) @ hal.n, hal.floor, atol=2e-5)


def test_standoff_exits_after_twenty_ticks_despite_oscillating_error():
    class DriftingStage(MockHAL):
        def step(self, action, *, mode="joint_pos"):
            command = action.copy()
            if len(self.history) < 20:
                command[self.arm[0]] += 0.004 * (-1) ** len(self.history)
            return super().step(command, mode=mode)

    hal = DriftingStage()
    trace = hal.execute(release_after=False)
    assert trace.success
    np.testing.assert_allclose(hal.commands[20][hal.arm[:3]], hal.surface - 0.035 * hal.n, atol=2e-5)


@pytest.mark.parametrize("side", [True, False])
def test_static_servo_droop_during_approach_and_after_release(side):
    class LoadedStage(MockHAL):
        def step(self, action, *, mode="joint_pos"):
            command = action.copy()
            # Static position error changes when the weight leaves the jaws.
            sag = 0.001 if self.released else 0.004
            command[self.arm[2]] -= sag
            obs = super().step(command, mode=mode)
            self.load[self.arm[2]] += 14.  # steady gravity compensation
            return obs

    hal = LoadedStage(dx=0.006, side=side)
    trace = hal.execute()
    assert trace.success and trace.touchdown_detected
    assert trace.insertion_depth_m == pytest.approx(0.032, abs=0.0001)
    assert trace.steps - hal.release_tick <= 5 + 3 + 10 + 8
    assert (hal.history[hal.release_tick][hal.arm[:3]] - hal.q[hal.arm[:3]]) @ hal.n > 0.055


def test_backoff_allows_a_small_rebound_but_requires_actual_unloading():
    class ElasticStage(MockHAL):
        rebounds = 0

        def step(self, action, *, mode="joint_pos"):
            arm = self.arm[:3]
            if (self.jammed and (action[arm] - self.q[arm]) @ self.n < -0.001
                    and (self.rebounds == 0 or self.stuck)):
                self.rebounds += 1
                action = action.copy()
                action[arm] = self.q[arm] + 0.00005 * self.n
            return super().step(action, mode=mode)

    for stuck in (False, True):
        hal = ElasticStage(0.006, wedge=True)
        hal.stuck = stuck
        trace = hal.execute()
        if stuck:
            assert not trace.success and trace.reason == "backoff_stalled"
            assert hal.rebounds == 8 and not hal.released
        else:
            assert trace.success and trace.wedge_recoveries == 1
            assert hal.rebounds == 1 and hal.unloaded


def test_no_retreat_if_gripper_stays_closed():
    class StuckJawHAL(MockHAL):
        def step(self, action, *, mode="joint_pos"):
            command = action.copy()
            command[self.fingers] = self.q[self.fingers]
            return super().step(command, mode=mode)

    hal = StuckJawHAL()
    trace = hal.execute()
    assert not trace.success and trace.reason == "release_stalled"
    assert not hal.released
    assert (hal.q[hal.arm[:3]] - hal.surface) @ hal.n == pytest.approx(0.032, abs=0.0001)


def test_side_insertion_and_axial_retreat():
    hal = MockHAL(-0.005, 0.006, side=True, multi=True)
    trace = hal.execute()
    assert trace.success and trace.wedge_recoveries == 0
    assert np.linalg.norm(trace.engagement_offset_m - [-0.005, 0.006]) <= hal.clearance
    history = np.array(hal.history)[:, :3]
    np.testing.assert_allclose(history[-1] - history[hal.release_tick], -0.060 * hal.n, atol=2e-5)


@pytest.mark.parametrize("budget,depth,dx,pitch,clearance", [
    (100, 0.105, 0.005, None, 0.0015),
    (200, 0.016, 0.003, 0.00115, 0.0005),
])
def test_side_search_with_pickup_ticks_already_spent(budget, depth, dx, pitch, clearance):
    hal = MockHAL(dx=dx, side=True, floor=depth + 0.005, effort=False)
    hal.clearance = clearance
    setup_ticks = 30
    trace = hal.execute(max_steps=budget - setup_ticks, target_depth_m=depth, spiral_pitch_m=pitch)
    assert trace.success and trace.touchdown_detected and hal.released
    assert trace.steps + setup_ticks <= budget
    assert trace.insertion_depth_m == pytest.approx(depth, abs=0.0001)
    assert np.linalg.norm(trace.engagement_offset_m - [dx, 0.]) <= clearance


def test_seating_uses_measured_plane_and_relaxes_wall_load():
    hal = MockHAL(-0.006, 0.0)
    hal.entry = Transform(hal.surface + 0.002 * hal.n, hal.entry.R)
    trace = hal.execute(release_after=False)
    assert trace.success and trace.touchdown_detected
    assert trace.insertion_depth_m == pytest.approx(0.032, abs=0.0001)
    assert (hal.q[hal.arm[:3]] - hal.surface) @ hal.n == pytest.approx(0.032, abs=0.0001)
    # Admittance must move the command itself toward the wall-constrained pose.
    target = hal.commands[-1][hal.arm[:2]]
    assert np.linalg.norm(target - hal.hole[:2]) < 0.00025


@pytest.mark.parametrize("compliance,recoveries", [(False, 0), (True, 3)])
def test_persistent_wedge_never_releases(compliance, recoveries):
    hal = MockHAL(0.006, 0, wedge="permanent")
    trace = hal.execute(enable_compliance=compliance)
    assert not trace.success and trace.reason == "wedged" and not hal.released
    assert trace.wedge_recoveries == recoveries
    assert trace.insertion_depth_m == pytest.approx(0.010)


def test_step_budget_and_exhausted_search():
    hal = MockHAL(0.009, 0)
    trace = hal.execute(max_steps=30)
    assert not trace.success and trace.reason == "max_steps"
    assert trace.steps == len(hal.history) == 30 and not hal.released
    hal = MockHAL(0.009, 0)
    trace = hal.execute(search_radius_m=0.002)
    assert not trace.success and trace.reason == "search_exhausted"
    assert trace.spiral_points_searched == len(list(SpiralSearchPolicy(0.002)))
    assert not hal.released
