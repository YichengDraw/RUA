"""Analytical contact tests. Only the test fixture knows the socket geometry."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import Voronoi, cKDTree

from rua.hal import CameraFrame, RobotCapabilities, RobotObservation
from rua.mating import (
    CompliantMatingController,
    ContactMonitor,
    SocketEntryPose,
    SpiralSearchPolicy,
    chamfer_tilt_rotation,
    estimate_socket_entry_from_cloud,
    orthonormal_basis,
    refine_socket_entry_from_hand_camera,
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


def hand_frame(entry, axis, cue, *, wrist=None):
    """One millimetre per pixel on a face 40 mm ahead of the entry TCP."""
    u, v, n = orthonormal_basis(axis)
    camera = Transform(entry - 0.080 * n, np.column_stack((u, v, n)))
    if wrist is not None:
        camera = wrist.inv() @ camera
    K = np.array([[120., 0., 80.], [0., 120., 64.], [0., 0., 1.]])
    y, x = np.mgrid[-64:65, -80:81]
    depth = np.full(x.shape, 0.120)
    rgb = np.full((*x.shape, 3), [240, 150, 65], dtype=np.uint8)
    if cue in ("recess", "void"):
        cavity = (abs(x - 9) <= 12) & (abs(y - 18) <= 12)
        depth[cavity] = 0.150 if cue == "recess" else 0.
    if cue in ("slots", "one_slot"):
        # Different areas must not bias the midpoint toward one blade.
        rgb[(abs(x + 53) <= 1) & (abs(y + 3) <= 5)] = 15
        if cue == "slots":
            rgb[(abs(x + 39) <= 1) & (abs(y + 3) <= 3)] = 15
    # A dark finger in front of the rim and missing background at the edge.
    depth[22:39, 72:110] = 0.085
    rgb[22:39, 72:110] = 5
    depth[:, 137:] = 0.
    depth += (depth > 0) * np.random.default_rng(8).normal(0, 0.0007, x.shape)
    return CameraFrame("hand_camera", rgb, depth.astype(np.float32), K, camera.as_matrix(),
                       frame="world" if wrist is None else "wrist")


@pytest.mark.parametrize("cue", ["recess", "void", "slots"])
def test_hand_camera_refines_at_the_mouth_and_keeps_axial_grasp_offset(cue):
    entry = np.array([0.14, -0.23, 0.08])
    axis = np.array([1., 0., 0.]) if cue == "slots" else np.array([0., 1., 0.])
    u, v, n = orthonormal_basis(axis)
    wrist = Transform([0.08, 0.04, 0.27], np.column_stack((v, n, u)))
    frame = hand_frame(entry, axis, cue, wrist=wrist)
    target = refine_socket_entry_from_hand_camera(frame, entry, axis, wrist_pose=wrist)
    du, dv = (-0.046, -0.003) if cue == "slots" else (0.009, 0.018)
    np.testing.assert_allclose(target, entry + du * u + dv * v, atol=0.0004)
    assert abs((target - entry) @ n) < 1e-10


@pytest.mark.parametrize("cue", ["blank", "one_slot"])
def test_hand_camera_rejects_foreground_edge_and_incomplete_pair(cue):
    entry, axis = np.zeros(3), np.array([1., 0., 0.])
    frame = hand_frame(entry, axis, cue)
    assert refine_socket_entry_from_hand_camera(frame, entry, axis) is None
    assert refine_socket_entry_from_hand_camera(replace(frame, intrinsics=None), entry, axis) is None


def test_finger_blocking_half_a_recess_is_not_an_off_center_hole():
    entry, axis = np.zeros(3), np.array([1., 0., 0.])
    frame = hand_frame(entry, axis, "recess")
    depth = frame.depth_m.copy()
    depth[70:95, 77:89] = 0.085
    assert refine_socket_entry_from_hand_camera(replace(frame, depth_m=depth), entry, axis) is None


@pytest.mark.parametrize("axial,gap,missing", [
    (0.152, 7, False), (0.215, 2, False), (0.152, 2, True),
])
def test_wrist_finds_offset_bore_with_nearer_shaft_and_broken_rim(axial, gap, missing):
    # 2 mm per pixel on the box face. The shaft connects the bore to the
    # exterior, and the much closer flat tool tip competes with the box.
    y, x = np.mgrid[-64:64, -64:64]
    depth = np.zeros(x.shape, dtype=np.float32)
    face = (abs(x + 24) <= 15) & (abs(y - 38) <= 15)
    depth[face] = 0.250 + np.random.default_rng(16).normal(0, 0.0009, face.sum())
    bore = (abs(x + 22) <= 3) & (abs(y - 42) <= 3)
    depth[bore] = 0.270
    shaft = (x >= -22 - gap // 2) & (x < -22 - gap // 2 + gap) & (y >= 46)
    depth[(abs(x) <= 10) & (abs(y) <= 9)] = 0.250 - axial + 0.030
    depth[shaft] = 0. if missing else 0.250 - axial + 0.030
    K = np.array([[125., 0., 64.], [0., 125., 64.], [0., 0., 1.]])
    u, v, n = orthonormal_basis(np.array([0., 1., 0.]))
    camera = Transform((axial - 0.250) * n, np.column_stack((u, v, n)))
    frame = CameraFrame("hand_camera", None, depth, K, camera.as_matrix())
    refined = refine_socket_entry_from_hand_camera(frame, np.zeros(3), n, paired_slots=False)
    np.testing.assert_allclose(refined, -0.044 * u + 0.084 * v, atol=0.0006)


@pytest.mark.parametrize("slots", [0, 1, 2])
def test_wrist_uses_blade_midpoint_or_visible_face_when_blurred(slots):
    y, x = np.mgrid[-64:64, -64:64]
    depth = np.zeros(x.shape, dtype=np.float32)
    rgb = np.full((*x.shape, 3), 200, np.uint8)
    face = (abs(x + 3) <= 9) & (abs(y + 21) <= 6)
    depth[face] = 0.140
    # A noisy row remains on the face. Two low-contrast, pixel-wide slots
    # have a midpoint displaced from the visible face centre.
    depth[face & (y == -19)] += 0.006
    for col in (-4, 2)[:slots]:
        rgb[(x == col) & (abs(y + 21) <= 2)] = 120
    depth[(abs(x - 2) <= 2) & (y > -19) & (y < -10)] = 0.095
    K = np.array([[70., 0., 64.], [0., 70., 64.], [0., 0., 1.]])
    u, v, n = orthonormal_basis(np.array([1., 0., 0.]))
    camera = Transform(-0.080 * n, np.column_stack((u, v, n)))
    frame = CameraFrame("hand_camera", rgb, depth, K, camera.as_matrix())
    refined = refine_socket_entry_from_hand_camera(frame, np.zeros(3), n, paired_slots=True)
    du = -0.002 if slots == 2 else -0.006
    np.testing.assert_allclose(refined, du * u - 0.042 * v, atol=0.0005)


@pytest.mark.parametrize("slots", [True, False])
def test_side_socket_ignores_bright_table_and_lower_stand(slots):
    entry = np.array([0., 0., 0.105])
    u, v, n = orthonormal_basis(np.array([1., 0., 0.]))
    camera = Transform(entry - 0.080 * n, np.column_stack((u, v, n)))
    K = np.array([[160., 0., 110.], [0., 160., 125.], [0., 0., 1.]])
    y, x = np.mgrid[-125:56, -110:111]
    # 1 mm per pixel at the face. Downward rays meet the white table at Z=0.
    depth = np.zeros(x.shape, np.float32)
    depth[y < 0] = 0.160 * 105 / -y[y < 0]
    stand = (abs(x) <= 55) & (y >= -105) & (y <= -45)
    # Offset the face from the slots so falling back to its centre is observable.
    cx, cy = (53, 7) if slots else (45, 0)
    face = (abs(x - cx) <= 26) & (abs(y - cy) <= 21)
    depth[stand | face] = 0.160
    rgb = np.full((*x.shape, 3), 240, np.uint8)
    if slots:
        rgb[(abs(abs(x - 45) - 7) <= 1) & (abs(y) <= 5)] = 15
    frame = CameraFrame("hand_camera", rgb, depth, K, camera.as_matrix())
    refined = refine_socket_entry_from_hand_camera(frame, entry, n, paired_slots=True)
    assert refined is not None
    assert abs(refined[1] - 0.045) < 0.003
    assert abs(refined[2] - entry[2]) < 0.001


@pytest.mark.parametrize("row,expected_z", [(7, -0.014), (-19, 0.035)])
def test_wrist_finds_distant_side_bore_past_nearby_shaft(row, expected_z):
    entry = np.array([0.030, 0.038, 0.124])
    u, v, n = orthonormal_basis(np.array([0., 1., 0.]))
    camera = Transform(entry - 0.040 * n, np.column_stack((u, v, n)))
    K = np.array([[150., 0., 64.], [0., 150., 64.], [0., 0., 1.]])
    y, x = np.mgrid[-64:64, -64:64]
    depth = np.zeros(x.shape, np.float32)
    # 2 mm per pixel at the mouth. Image down is world -Z. A +38 mm
    # opening is visible inside the search window but clipped to +35 mm.
    depth[(abs(x - 42) <= 15) & (abs(y - row) <= 15)] = 0.300
    depth[(abs(x - 42) <= 2) & (abs(y - row) <= 2)] = 0.330
    depth[(abs(x) <= 12) & (abs(y) <= 12)] = 0.071
    frame = CameraFrame("hand_camera", None, depth, K, camera.as_matrix())
    refined = refine_socket_entry_from_hand_camera(frame, entry, n, paired_slots=False)
    assert refined is not None
    assert np.linalg.norm(refined - (entry + [0.084, 0., expected_z])) < 0.002
    assert abs(refined[2] - entry[2]) <= 0.035 + 1e-10


def test_only_paired_socket_can_use_a_blank_face_and_correction_is_clipped():
    u, v, n = orthonormal_basis(np.array([1., 0., 0.]))
    camera = Transform(0.104 * (u - v) - 0.080 * n, np.column_stack((u, v, n)))
    K = np.array([[120., 0., 8.], [0., 120., 8.], [0., 0., 1.]])
    depth = np.zeros((17, 17), np.float32)
    depth[4:13, 4:13] = 0.120
    frame = CameraFrame("hand_camera", None, depth, K, camera.as_matrix())
    assert refine_socket_entry_from_hand_camera(frame, np.zeros(3), n, paired_slots=False) is None
    corrected = refine_socket_entry_from_hand_camera(frame, np.zeros(3), n, paired_slots=True)
    np.testing.assert_allclose(corrected, 0.100 * (u - v))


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


class TendonPeg(HeldPeg):
    """Width samples starting at the first loaded stroke."""

    def __init__(self, spreads, *, start_depth=0., max_gap=0.080):
        super().__init__(dx=0.005, effort=False)
        self.morphology = replace(
            self.morphology, hand=replace(self.morphology.hand, max_aperture_m=max_gap),
            metadata={"tendon_driven": True},
        )
        self.spreads = iter(spreads)
        self.start_depth = start_depth
        self.samples = 0

    def step(self, action, *, mode="joint_pos"):
        obs = super().step(action, mode=mode)
        if not self.released and (self.samples or (action[self.arm[:3]] - self.surface) @ self.n
                                  > self.start_depth):
            self.samples += 1
            return replace(obs, gripper_width_m=obs.gripper_width_m + next(self.spreads, 0.))
        return obs


def test_tendon_rim_flex_recovers_and_resets_consecutive_spread_count():
    hal = TendonPeg([0.0015, 0.0025] + [0.003] * 3 + [0.] + [0.005] * 3)
    trace = hal.execute(max_steps=380)
    assert trace.success and hal.released and trace.touchdown_detected
    assert trace.spiral_points_searched > 1 and hal.samples > 9
    assert trace.insertion_depth_m == pytest.approx(0.032, abs=0.0001)


@pytest.mark.parametrize("spread,max_gap,ticks", [
    (0.0051, 0.080, 1), (0.005, 0.023, 1), (0.003, 0.080, 4),
])
def test_tendon_rejects_excessive_or_persistent_spread(spread, max_gap, ticks):
    hal = TendonPeg([spread] * 6, max_gap=max_gap)
    trace = hal.execute()
    assert trace.reason == "jaw_spread" and not hal.released
    assert hal.samples == ticks


@pytest.mark.parametrize("start_depth", [0.001, 0.010, 0.031])
def test_tendon_flex_just_before_drop_or_during_seating_stops_release(start_depth):
    hal = TendonPeg([0.004], start_depth=start_depth)
    hal.hole = hal.surface.copy()
    trace = hal.execute()
    assert not trace.success and trace.reason == "slip_off_rim" and not hal.released
    # In the first case the fingers already closed again by capture.
    assert hal.samples == (2 if start_depth == 0.001 else 1)


def test_tendon_flex_on_first_spiral_drop_cannot_be_hidden_by_reclosing():
    class RimSlip(TendonPeg):
        def step(self, action, *, mode="joint_pos"):
            probing = self.captured_at is None
            obs = super().step(action, mode=mode)
            if probing and self.captured_at is not None:
                self.flex_tick = len(self.history)
                return replace(obs, gripper_width_m=obs.gripper_width_m + 0.004)
            return obs

    hal = RimSlip([])
    trace = hal.execute(search_radius_m=0.010)
    assert trace.touchdown_detected and trace.spiral_points_searched > 1
    assert hal.flex_tick < trace.steps and trace.reason == "slip_off_rim"
    assert not trace.success and not hal.released


def test_tendon_flex_on_the_final_unloaded_hold_stops_release():
    class UnstableGrip(TendonPeg):
        def step(self, action, *, mode="joint_pos"):
            prev = self.q[self.arm[:3]]
            obs = super().step(action, mode=mode)
            if (prev - self.surface) @ self.n >= 0.031:
                return replace(obs, gripper_width_m=obs.gripper_width_m + 0.004)
            return obs

    hal = UnstableGrip([])
    trace = hal.execute()
    assert not trace.success and trace.reason == "slip_off_rim" and not hal.released


@pytest.mark.parametrize("height,valid", [(0.015, True), (0.016, False)])
def test_only_contact_near_the_planned_rim_starts_a_search(height, valid):
    hal = HeldPeg(dx=0.005)
    hal.entry = Transform(hal.surface + height * hal.n, hal.entry.R)
    trace = hal.execute()
    assert trace.touchdown_detected == trace.success == hal.released == valid
    if not valid:
        assert trace.reason == "missed_socket" and trace.spiral_points_searched == 0


@pytest.mark.parametrize("dx,when,reason", [
    (0., 0.005, "missed_socket"), (0., 0.020, "missed_socket"), (0.005, 0.020, "slip_off_rim"),
])
def test_lateral_escape_does_not_count_as_seating(dx, when, reason):
    class EscapingPeg(HeldPeg):
        def step(self, action, *, mode="joint_pos"):
            super().step(action, mode=mode)
            if (self.q[self.arm[:3]] - self.surface) @ self.n >= when:
                self.q[self.arm[0]] += 0.010 if dx == 0 else 0.012
            return self.observe()

    hal = EscapingPeg(dx=dx)
    trace = hal.execute()
    assert trace.touchdown_detected == (dx != 0)
    assert not trace.success and trace.reason == reason and not hal.released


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


def test_loaded_side_search_probes_every_blocked_point_once_without_lifting():
    hal = HeldPeg(dx=0.020, side=True, effort=False)
    trace = hal.execute(search_radius_m=0.006, max_steps=100)
    path = np.array(list(SpiralSearchPolicy(0.006, 0.004)))
    assert trace.reason == "search_exhausted" and trace.spiral_points_searched == len(path)
    commands = np.asarray(hal.commands)[:, hal.arm[:3]] - hal.surface
    np.testing.assert_allclose(commands[-len(path):, 1:], path, atol=2e-5)
    assert np.all(commands[-len(path):, 0] > 0)
    # Only the free-space approach takes 20 mm steps.
    start = np.argmin(abs(commands[:, 0] + 0.045))
    np.testing.assert_allclose(commands[start:start + 3, 0], [-0.045, -0.025, -0.006], atol=2e-5)


@pytest.mark.parametrize("axis,radius", [((0., 0., -1.), 0.010), ((0., 1., 0.), 0.015)])
def test_g6_records_and_applies_its_search_radius(axis, radius):
    from benchmarks.gauntlet6_mating import _mate

    row = {"method": "rua_compliant_spiral"}
    engine = SimpleNamespace(mate=lambda *args, **options: options)
    options = _mate(engine, row, 100, axis=axis)
    assert options["search_radius_m"] == row["search_radius_m"] == radius


def test_side_transit_span_is_opt_in_and_only_applies_to_free_rotary_motion():
    from benchmarks.gauntlet6_mating import SIDE_TRANSIT_STEP_RAD

    for transit, first_step in [(None, 0.02), (SIDE_TRANSIT_STEP_RAD, 0.55)]:
        hal = HeldPeg(side=True)
        hal.q[hal.arm[:3]] = hal.surface - 0.045 * hal.n
        hal.q[hal.arm[3]] = -0.4
        target = hal.q[hal.arm]
        target[3] = 0.4
        rotation = hal.chain.forward_kinematics(target)[0].R
        hal.entry = SocketEntryPose(hal.surface, rotation, hal.surface + 0.040 * hal.n,
                                    transit_step_rad=transit)
        trace = hal.execute(max_steps=100, release_after=False)
        assert trace.success and not trace.touchdown_detected
        assert hal.commands[0][hal.arm[3]] + 0.4 == pytest.approx(first_step, abs=2e-5)
        travel = np.diff(np.array(hal.commands)[:, hal.arm[0]])
        assert travel.max() <= 0.020 + 2e-5


def test_side_correction_uses_at_most_two_measurements_at_standoff(monkeypatch):
    hal = HeldPeg(dx=0.008, side=True)
    obs = hal.observe
    frame = hand_frame(hal.surface, hal.n, "recess")
    hal.observe = lambda: replace(obs(), cameras=(frame,))
    readings = []

    def refine(frame, reference, axis, **kwargs):
        readings.append(hal.q[hal.arm[:3]])
        return reference + np.array([0., 0.004 * len(readings), 0.])

    monkeypatch.setattr("rua.mating.controller.refine_socket_entry_from_hand_camera", refine)
    trace = hal.execute(max_steps=81)
    assert trace.success and not trace.touchdown_detected
    np.testing.assert_allclose(readings, [hal.surface - 0.045 * hal.n,
                                         hal.surface - 0.045 * hal.n + [0., 0.004, 0.]], atol=2e-5)


@pytest.mark.parametrize("drop,step", [(0.0045, 0.0035), (0.005, 0.006)])
def test_side_seating_speeds_up_at_five_mm_of_measured_capture(drop, step):
    class SideDrop(HeldPeg):
        def step(self, action, *, mode="joint_pos"):
            probing = self.captured_at is None
            super().step(action, mode=mode)
            if probing and self.captured_at is not None:
                self.q[self.arm[0]] = self.surface[0] + drop
                self.capture_tick = len(self.history)
            return self.observe()

    hal = SideDrop(dx=0.005, side=True, floor=0.050)
    trace = hal.execute(target_depth_m=0.045, max_steps=81)
    assert trace.success and trace.touchdown_detected and hal.released
    assert hal.commands[hal.capture_tick][hal.arm[0]] == pytest.approx(drop + step, abs=2e-5)
    assert trace.steps + 19 <= 100


@pytest.mark.parametrize("off_center", [False, True])
@pytest.mark.parametrize("cue,dx,dy,depth,budget", [
    ("slots", -0.046, -0.003, 0.016, 200),
    ("recess", 0.009, 0.018, 0.105, 100),
])
def test_live_hand_camera_corrects_before_side_touchdown(cue, dx, dy, depth, budget, off_center):
    class WristStage(HeldPeg):
        def observe(self):
            obs = super().observe()
            if abs(self.q[self.arm[0]] + 0.045) < 0.0001:
                return replace(obs, cameras=(self.frame,))
            return obs

    hal = WristStage(dx, dy, side=True, floor=depth + 0.005)
    reference = hal.entry.p
    if off_center:
        from benchmarks.gauntlet6_mating import _SideMatingEngine

        engine = _SideMatingEngine(hal, hal.morphology, paired_slots=cue == "slots")
        assert engine.max_step_rad == pytest.approx(0.48)
        reference = reference + np.array([0., 0.004, -0.003])
        center = reference + 0.040 * hal.n
        corners = np.indices((2, 2, 2)).reshape(3, -1).T - 0.5
        points = reference + 0.010 * hal.n + corners * [0.060, 0.020, 0.020]
        hal.entry = engine._insertion_pose(
            center, hal.n, hal.entry, SimpleNamespace(points=points), target_depth_m=depth,
        )
        assert isinstance(hal.entry, SocketEntryPose)
        assert hal.entry.transit_step_rad == pytest.approx(0.55)
        np.testing.assert_allclose(hal.entry.p, hal.surface, atol=1e-6)
    hal.frame = hand_frame(reference, hal.n, cue)
    hal.clearance = 0.0005 if cue == "slots" else 0.0015
    trace = hal.execute(max_steps=budget - 30, target_depth_m=depth)
    assert trace.success and hal.released and trace.steps + 30 <= budget
    assert not trace.touchdown_detected and trace.spiral_points_searched == 0
    positions = np.array(hal.history)[:, hal.arm[:3]]
    standoff = positions[abs(positions[:, 0] + 0.045) < 0.0001]
    assert 2 <= len(standoff) <= 4
    np.testing.assert_allclose(standoff[-1], hal.hole - 0.045 * hal.n, atol=0.0004)
    assert trace.insertion_depth_m == pytest.approx(depth, abs=0.0001)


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


def test_slow_opening_multilink_jaw_completes_release_and_vertical_rim_snaps_small_tilt():
    class SlowJawHAL(MockHAL):
        def step(self, action, *, mode="joint_pos"):
            cmd = action.copy()
            # Multi-link fingers open at 4 mm/tick, taking > 8 ticks past 50% span.
            delta = np.clip(cmd[self.fingers] - self.q[self.fingers], -0.02, 0.004)
            cmd[self.fingers] = self.q[self.fingers] + delta
            return super().step(cmd, mode=mode)

    hal = SlowJawHAL(dx=0.004)
    trace = hal.execute(max_wedge_recoveries=5)
    assert trace.success and hal.released

    # Tabletop socket face with 3 deg D435 tilt snaps cleanly to world -Z.
    xy = np.mgrid[-0.045:0.0451:0.003, -0.045:0.0451:0.003].reshape(2, -1).T
    xy = xy[np.max(np.abs(xy), axis=1) > 0.016]
    z = xy[:, 0] * np.tan(np.deg2rad(3.0))
    pts = np.column_stack((xy, z))
    _, axis = estimate_socket_entry_from_cloud(pts, insert_axis_hint=np.array([0.0, 0.0, -1.0]))
    np.testing.assert_array_equal(axis, [0.0, 0.0, -1.0])


def test_counterbore_spiral_resumption_finds_offset_inner_bore():
    class SteppedCounterboreHAL(MockHAL):
        """Wide 5 mm deep mouth centered at (0, 0), inner bore offset to (+5 mm, 0)."""

        def __init__(self):
            super().__init__(dx=0.0, dy=0.0, floor=0.038, effort=False)
            self.inner_hole = self.surface[:2] + np.array([0.005, 0.0])

        def step(self, action, *, mode="joint_pos"):
            cmd = action.copy()
            xy = cmd[self.arm[:2]]
            z = cmd[self.arm[2]]
            in_mouth = np.linalg.norm(xy - self.surface[:2]) <= 0.012
            in_bore = np.linalg.norm(xy - self.inner_hole) <= 0.0018
            if not in_mouth:
                cmd[self.arm[2]] = max(z, self.surface[2])
            elif not in_bore:
                # Drops 5 mm into the wide counterbore mouth, then hits flat ledge.
                cmd[self.arm[2]] = max(z, self.surface[2] - 0.005)
            else:
                cmd[self.arm[2]] = max(z, self.surface[2] - self.floor)
            self.commands.append(action.copy())
            self.q = cmd.copy()
            self.history.append(self.q.copy())
            return self.observe()

    hal = SteppedCounterboreHAL()
    trace = hal.execute(search_radius_m=0.010, max_wedge_recoveries=5, max_steps=320)
    assert trace.success, trace.reason
    assert trace.insertion_depth_m == pytest.approx(0.032, abs=0.0005)
    assert trace.spiral_points_searched > 5


def test_side_entry_restores_vertical_midpoint_from_front_bezel_slab():
    # Front face at x = 0.06 is obliquely clipped above z = 0.128, while top
    # bezel returns 12 mm behind the front face span z in [0.145, 0.153].
    y, z = np.meshgrid(np.linspace(-0.045, 0.045, 25), np.linspace(0.053, 0.128, 25))
    front = np.column_stack((np.full(y.size, 0.060), y.ravel(), z.ravel()))
    ty, tz = np.meshgrid(np.linspace(-0.025, 0.025, 8), np.linspace(0.145, 0.153, 4))
    bezel = np.column_stack((np.full(ty.size, 0.072), ty.ravel(), tz.ravel()))
    pts = np.vstack((front, bezel))
    entry, axis = estimate_socket_entry_from_cloud(
        pts, insert_axis_hint=np.array([1.0, 0.0, 0.0]), paired_slots=True,
    )
    assert axis[0] > 0.99
    assert entry[2] == pytest.approx(0.5 * (0.053 + 0.153), abs=0.002)


def test_face_camera_refines_off_center_side_cavity():
    from rua.mating import refine_socket_entry_from_face_cameras

    entry = np.array([0.0, 0.10, 0.12])
    u, v, n = orthonormal_basis(np.array([0.0, 1.0, 0.0]))
    # Fixed world camera viewing the front face from 0.45 m away along +Y.
    cam_pose = Transform(entry - 0.45 * n, np.column_stack((u, v, n)))
    K = np.array([[225.0, 0.0, 64.0], [0.0, 225.0, 64.0], [0.0, 0.0, 1.0]])
    y, x = np.mgrid[-64:64, -64:64]
    depth = np.zeros(x.shape, np.float32)
    rgb = np.full((*x.shape, 3), 210, np.uint8)
    # 2 mm/pixel at 0.45 m depth. Front face spans +/-90 mm; bore offset by (+30 mm, +16 mm).
    depth[(abs(x) <= 45) & (abs(y) <= 45)] = 0.450
    bore = (abs(x - 15) <= 6) & (abs(y + 8) <= 6)
    depth[bore] = 0.560
    rgb[bore] = 35
    frame = CameraFrame("base_camera", rgb, depth, K, cam_pose.as_matrix(), frame="world")
    refined = refine_socket_entry_from_face_cameras([frame], entry, n, paired_slots=False)
    assert refined is not None
    expected = entry + 0.030 * u + 0.016 * (-v if v[2] < 0 else v)
    # Image +x aligns with u (+0.030), image -y aligns with world +Z (+0.016).
    assert abs(refined[0] - (entry[0] + 0.030 * u[0])) < 0.003
    assert abs(refined[2] - (entry[2] + 0.016)) < 0.003


def test_deep_side_mating_performs_in_bore_regrip_past_housing_stop():
    class HousingStopSideHAL(MockHAL):
        """Side-insertion stage where the hand housing stops at 55 mm until regripped."""

        def __init__(self):
            super().__init__(dx=0.0, dy=0.0, side=True, effort=False, floor=0.14)
            self.housing_limit = self.surface[0] + 0.055
            self.regrip_opened = False
            self.regrip_retracted = False

        def step(self, action, *, mode="joint_pos"):
            cmd = action.copy()
            x_cur = float(self.q[self.arm[0]])
            x_cmd = float(cmd[self.arm[0]])
            f_open = float(cmd[self.fingers[0]]) > 0.05
            if f_open and x_cur >= self.housing_limit - 0.005:
                self.regrip_opened = True
            if self.regrip_opened and f_open and x_cmd < self.housing_limit - 0.030:
                self.regrip_retracted = True
            if not self.regrip_retracted:
                # Cap wrist progress at the fixture face until jaws open and retract.
                cmd[self.arm[0]] = min(x_cmd, self.housing_limit)
            else:
                cmd[self.arm[0]] = min(x_cmd, self.housing_limit)
            self.commands.append(action.copy())
            self.q = cmd.copy()
            self.history.append(self.q.copy())
            return self.observe()

    hal = HousingStopSideHAL()
    entry = SocketEntryPose(
        hal.entry.p, hal.entry.R, hal.surface, paired_slots=False, transit_step_rad=0.40,
    )
    trace = CompliantMatingController(hal.chain, hal.morphology).execute(
        hal, entry, insert_axis=hal.n, target_depth_m=0.095,
        search_radius_m=0.010, release_after=False, max_steps=120,
    )
    assert trace.success, trace.reason
    assert hal.regrip_opened and hal.regrip_retracted
    assert trace.insertion_depth_m >= 0.090
