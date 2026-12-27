"""Shared stdlib+NumPy data structures across morphology, calibration, perception, grasp, planning and recovery.

All types here are simulator-agnostic and strictly zero-privilege: they carry only
kinematic topology, calibrated sensor frames, reconstructed point-cloud geometry,
and control outputs — never simulator ground-truth object poses or masks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _vec3(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(3)
    if not np.isfinite(arr).all():
        raise ValueError("expected finite 3D vector")
    return arr


def _mat3(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(arr).all():
        raise ValueError("expected finite 3x3 matrix")
    return arr


def normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < eps:
        raise ValueError("cannot normalize zero vector")
    return arr / n


def rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation matrix for a unit axis and angle in radians."""
    k = normalize(axis)
    c, s = float(np.cos(angle)), float(np.sin(angle))
    kx, ky, kz = k
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def rot_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> so(3) rotation vector (radians)."""
    R = _mat3(R)
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(tr))
    if angle < 1e-8:
        return 0.5 * np.array(
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
            dtype=np.float64,
        )
    if np.pi - angle < 1e-4:
        # Near pi: extract unit axis from largest diagonal entry of (R + I)/2.
        M = 0.5 * (R + np.eye(3))
        i = int(np.argmax(np.diag(M)))
        axis = M[:, i].copy()
        n = float(np.linalg.norm(axis))
        axis = axis / n if n > 1e-12 else np.eye(3)[i]
        return angle * axis
    scale = angle / (2.0 * np.sin(angle))
    return scale * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class Transform:
    """Rigid body transform SE(3) with position p (3,) and rotation R (3,3)."""

    p: np.ndarray
    R: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "p", _vec3(self.p))
        object.__setattr__(self, "R", _mat3(self.R))

    @classmethod
    def identity(cls) -> Transform:
        return cls(np.zeros(3), np.eye(3))

    @classmethod
    def from_matrix(cls, T: np.ndarray) -> Transform:
        M = np.asarray(T, dtype=np.float64).reshape(4, 4)
        return cls(M[:3, 3], M[:3, :3])

    def as_matrix(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.R
        T[:3, 3] = self.p
        return T

    def inv(self) -> Transform:
        Rt = self.R.T
        return Transform(-(Rt @ self.p), Rt)

    def __matmul__(self, other: Transform) -> Transform:
        return Transform(self.p + self.R @ other.p, self.R @ other.R)

    def apply(self, pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim == 1:
            return self.p + self.R @ arr
        return arr @ self.R.T + self.p


@dataclass(frozen=True)
class JointSpec:
    """Single 1-DoF joint in a kinematic chain."""

    name: str
    joint_type: str  # "revolute" | "continuous" | "prismatic"
    axis: np.ndarray  # unit axis in joint-local frame
    origin: Transform  # fixed transform from parent joint/link to this joint
    lower: float
    upper: float
    qpos_index: int = 0
    actuator_index: int | None = None
    max_velocity: float = 2.0


@dataclass(frozen=True)
class LinkCapsule:
    """Collision capsule attached to a link index along the kinematic chain."""

    link_index: int  # -1 = base, 0..n-1 = after joint i, n = wrist/hand
    p0: np.ndarray  # local start point (3,)
    p1: np.ndarray  # local end point (3,)
    radius: float


@dataclass(frozen=True)
class HandSpec:
    """Topology-discovered end-effector specification (zero hardcoded link names)."""

    kind: str  # "parallel_jaw" | "hinge_jaw" | "multi_finger" | "suction"
    tcp_offset: np.ndarray  # TCP position in wrist link frame (3,)
    approach_axis: np.ndarray  # unit vector pointing forward out of palm/wrist in wrist frame
    closing_axis: np.ndarray  # unit vector along jaw closing / opposition axis in wrist frame
    max_aperture_m: float
    min_aperture_m: float
    pad_depth_m: float
    pad_width_m: float
    hand_joint_indices: tuple[int, ...] = ()
    hand_actuator_indices: tuple[int, ...] = ()
    open_ctrl: np.ndarray = field(default_factory=lambda: np.zeros(0))
    closed_ctrl: np.ndarray = field(default_factory=lambda: np.zeros(0))
    digit_groups: tuple[tuple[int, ...], ...] = ()  # e.g. (thumb_joints, finger1_joints, ...)
    thumb_group: int | None = None
    palm_radius_m: float = 0.045
    aperture_samples_m: np.ndarray | None = None  # optional calibrated width vs fraction [0..1]
    tcp_samples_local: np.ndarray | None = None  # optional TCP shift vs fraction [0..1]

    def tcp_at(self, width_m: float) -> np.ndarray:
        if (
            self.aperture_samples_m is None
            or self.tcp_samples_local is None
            or len(self.aperture_samples_m) < 2
        ):
            return self.tcp_offset.copy()
        w = float(np.clip(width_m, self.min_aperture_m, self.max_aperture_m))
        order = np.argsort(self.aperture_samples_m)
        xs = self.aperture_samples_m[order]
        ys = self.tcp_samples_local[order]
        return np.array([np.interp(w, xs, ys[:, k]) for k in range(3)], dtype=np.float64)

    def command_for_width(self, width_m: float) -> np.ndarray:
        if not self.open_ctrl.size:
            return np.zeros(0, dtype=np.float64)
        span = max(self.max_aperture_m - self.min_aperture_m, 1e-6)
        frac = float(np.clip((width_m - self.min_aperture_m) / span, 0.0, 1.0))
        return self.closed_ctrl + frac * (self.open_ctrl - self.closed_ctrl)


@dataclass(frozen=True)
class RobotMorphology:
    """Complete zero-hardcoding robot & hand description for planning and self-masking."""

    name: str
    base_pose: Transform
    arm_joints: tuple[JointSpec, ...]
    hand: HandSpec
    capsules: tuple[LinkCapsule, ...] = ()
    home_q: np.ndarray | None = None
    wrist_body_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def dof(self) -> int:
        return len(self.arm_joints)

    @property
    def lower_limits(self) -> np.ndarray:
        return np.array([j.lower for j in self.arm_joints], dtype=np.float64)

    @property
    def upper_limits(self) -> np.ndarray:
        return np.array([j.upper for j in self.arm_joints], dtype=np.float64)


@dataclass(frozen=True)
class ActuatorMap:
    """Identified mapping from logical control channels to physical actuator ports."""

    permutation: np.ndarray  # int (n,): physical port for each logical channel
    signs: np.ndarray  # float (n,): +1 or -1 polarity
    gains: np.ndarray  # float (n,): estimated displacement per unit command
    lag_steps: int = 0
    residual: float = 0.0
    probes_used: int = 0

    def to_physical(self, logical_cmd: np.ndarray) -> np.ndarray:
        u = np.asarray(logical_cmd, dtype=np.float64)
        out = np.zeros_like(u)
        for logical_i, phys_i in enumerate(self.permutation):
            out[int(phys_i)] = u[logical_i] * self.signs[logical_i]
        return out

    def to_logical(self, physical_obs: np.ndarray) -> np.ndarray:
        y = np.asarray(physical_obs, dtype=np.float64)
        return np.array(
            [y[int(p)] * s for p, s in zip(self.permutation, self.signs)],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class CameraCalibration:
    """Markerless camera calibration result."""

    intrinsics: np.ndarray  # (3, 3)
    extrinsics: np.ndarray  # (4, 4) T_world_cam or T_ee_cam
    frame: str  # "world" | "wrist"
    residual_m: float
    inlier_ratio: float
    method: str


@dataclass(frozen=True)
class PerceivedObject:
    """Zero-privilege object cluster reconstructed strictly from RGB-D point clouds."""

    object_id: str
    points: np.ndarray  # (N, 3) world-frame surface points
    normals: np.ndarray  # (N, 3) outward unit surface normals
    centroid: np.ndarray  # (3,)
    bbox_min: np.ndarray  # (3,) AABB min in world frame
    bbox_max: np.ndarray  # (3,) AABB max in world frame
    obb_center: np.ndarray  # (3,)
    obb_axes: np.ndarray  # (3, 3) columns are principal axes (major -> minor)
    obb_extents: np.ndarray  # (3,) full side lengths along obb_axes
    mean_rgb: np.ndarray  # (3,) float in [0, 255]
    color_name: str = "unknown"
    label: str = "object"
    confidence: float = 1.0

    @property
    def height_m(self) -> float:
        return float(self.bbox_max[2] - self.bbox_min[2])

    @property
    def footprint_xy(self) -> np.ndarray:
        return self.bbox_max[:2] - self.bbox_min[:2]


@dataclass(frozen=True)
class SceneSnapshot:
    """Reconstructed sensor-only 3D scene."""

    timestamp_ns: int
    table_z_m: float
    table_normal: np.ndarray  # (3,) unit normal pointing up
    objects: tuple[PerceivedObject, ...]
    obstacle_points: np.ndarray  # (M, 3) non-robot, non-table environment obstacle cloud
    all_scene_points: np.ndarray  # (K, 3) full robot-masked non-table cloud
    metadata: dict[str, Any] = field(default_factory=dict)

    def by_id(self, object_id: str) -> PerceivedObject:
        for obj in self.objects:
            if obj.object_id == object_id:
                return obj
        raise KeyError(f"unknown perceived object {object_id!r}")

    def describe(self) -> dict[str, Any]:
        """Compact JSON-safe summary for slow-brain Agent prompts."""
        return {
            "table_z_m": round(float(self.table_z_m), 4),
            "objects": {
                o.object_id: {
                    "label": o.label,
                    "color": o.color_name,
                    "xyz": np.round(o.centroid, 4).tolist(),
                    "extents": np.round(o.obb_extents, 4).tolist(),
                    "z_range": [round(float(o.bbox_min[2]), 4), round(float(o.bbox_max[2]), 4)],
                    "points": int(len(o.points)),
                }
                for o in self.objects
            },
        }


@dataclass(frozen=True)
class GraspCandidate:
    """SE(3) 6-DoF grasp pose with approach corridor, aperture, and quality scores."""

    pose: Transform  # target TCP pose in world frame
    pregrasp_pose: Transform  # standoff pose along -approach
    width_m: float  # required gripper opening before closing
    close_width_m: float  # target closed width (slightly smaller than object thickness)
    score: float
    antipodal_score: float
    clearance_score: float
    com_score: float
    strategy: str  # "antipodal_6dof" | "top_pinch" | "side_pinch" | "rim_pinch" | "enveloping"
    contact_points: np.ndarray | None = None  # (K, 3) predicted contact points
    object_id: str = ""


@dataclass(frozen=True)
class PlaceCandidate:
    """Stable SE(3) placement pose for an object held at a known relative grasp transform."""

    object_pose: Transform  # desired object frame in world
    tcp_pose: Transform  # corresponding TCP pose in world
    preplace_pose: Transform  # approach pose before lowering/inserting
    retreat_pose: Transform  # post-release withdrawal pose
    mode: str  # "upright" | "stack" | "pack" | "insert" | "support"
    score: float
    clearance_m: float
    support_z_m: float


@dataclass(frozen=True)
class OccupancyESDF:
    """Fast 3D voxel occupancy grid and Euclidean Signed Distance Field."""

    origin: np.ndarray  # (3,) world coordinates of voxel (0,0,0)
    voxel_size: float
    occupied: np.ndarray  # (Nx, Ny, Nz) bool
    esdf_m: np.ndarray  # (Nx, Ny, Nz) float32 signed distance in metres (>0 free, <=0 occupied)

    def query(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            pts = pts[None, :]
        idx = np.floor((pts - self.origin) / self.voxel_size).astype(int)
        shape = np.array(self.esdf_m.shape)
        inside = np.all((idx >= 0) & (idx < shape), axis=1)
        out = np.full(len(pts), 1.0, dtype=np.float64)
        if np.any(inside):
            valid = idx[inside]
            out[inside] = self.esdf_m[valid[:, 0], valid[:, 1], valid[:, 2]]
        return float(out[0]) if single else out


@dataclass(frozen=True)
class PlannedTrajectory:
    """Collision-free joint-space trajectory."""

    waypoints: np.ndarray  # (T, dof) float64
    min_clearance_m: float
    planning_s: float
    planner: str
    success: bool
    iterations: int = 0


@dataclass(frozen=True)
class DisturbanceEvent:
    """Sensor-detected disturbance emitted without simulator privileges."""

    kind: str  # "slip" | "drop" | "stall" | "obstruction" | "camera_bump" | "motor_fault"
    severity: float
    step: int
    timestamp_ns: int
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScrewAxisEstimate:
    """Online sensor-derived estimate of a 1-DoF prismatic or revolute manifold."""

    joint_type: str  # "prismatic" | "revolute"
    axis: np.ndarray  # (3,) unit pull direction (prismatic) or rotation axis (revolute)
    pivot: np.ndarray  # (3,) world-frame point on axis (origin for prismatic)
    radius_m: float  # lever radius from pivot to grasp point (0.0 for prismatic)
    confidence: float  # [0, 1]
    residual_m: float  # RMS kinematic fit error in metres
    samples_used: int
    probe_direction: np.ndarray  # (3,) unit positive opening tangent at grasp point

    def __post_init__(self) -> None:
        if self.joint_type not in ("prismatic", "revolute"):
            raise ValueError(f"Unsupported joint_type {self.joint_type!r}")
        object.__setattr__(self, "axis", normalize(_vec3(self.axis)))
        object.__setattr__(self, "pivot", _vec3(self.pivot))
        object.__setattr__(self, "probe_direction", normalize(_vec3(self.probe_direction)))


@dataclass(frozen=True)
class ArticulationTrace:
    """Zero-privilege report for 1-DoF articulated mechanism manipulation."""

    success: bool
    steps: int
    total_s: float
    joint_type: str
    axis_estimate: ScrewAxisEstimate | None
    displacement_achieved: float  # metres (prismatic) or radians (revolute)
    target_displacement: float
    max_residual_norm: float = 0.0
    regrasps: int = 0
    reason: str = ""
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class MatingTrace:
    """Zero-privilege report for guarded-contact tight-clearance assembly / mating."""

    success: bool
    steps: int
    total_s: float
    touchdown_detected: bool
    spiral_points_searched: int
    engagement_offset_m: np.ndarray  # (2,) (du, dv) offset in search plane where hole engaged
    insertion_depth_m: float
    max_effort_proxy: float = 0.0
    wedge_recoveries: int = 0
    reason: str = ""
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolFrameSpec:
    """Rigid virtual end-effector frame T_tcp_to_tip estimated from RGB-D point cloud."""

    tool_id: str
    T_tcp_to_tip: Transform
    tip_radius_m: float
    shaft_axis_tcp: np.ndarray  # (3,) unit principal shaft axis in TCP frame
    hook_offset_tcp: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    def __post_init__(self) -> None:
        object.__setattr__(self, "shaft_axis_tcp", normalize(_vec3(self.shaft_axis_tcp)))
        object.__setattr__(self, "hook_offset_tcp", _vec3(self.hook_offset_tcp))


@dataclass(frozen=True)
class PushTrace:
    """Zero-privilege report for non-prehensile pushing, tool-use, uprighting, or surface tracing."""

    success: bool
    steps: int
    total_s: float
    mode: str  # "push" | "pull" | "poke" | "tool_pull" | "upright" | "trace_surface"
    initial_error_m: float
    final_error_m: float
    final_yaw_error_rad: float = 0.0
    push_strokes: int = 0
    reason: str = ""
    timings_ms: dict[str, float] = field(default_factory=dict)
