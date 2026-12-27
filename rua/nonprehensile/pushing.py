"""Sensor-driven planar transport and guarded surface coverage."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from itertools import chain
from time import monotonic
from typing import TYPE_CHECKING

import numpy as np

from rua.hal.contract import RobotHAL
from rua.morphology.kinematics import KinematicChain
from rua.nonprehensile.tool_frame import ToolFrameAdapter
from rua.types import (
    PerceivedObject,
    PushTrace,
    RobotMorphology,
    SceneSnapshot,
    ToolFrameSpec,
    Transform,
    normalize,
    rodrigues,
    rot_to_rotvec,
)

if TYPE_CHECKING:
    from rua.perception.scene import ScenePerceiver


ObjectSelector = str | Callable[[SceneSnapshot], PerceivedObject | None]
_UP = np.array([0.0, 0.0, 1.0])
_MODES = ("push", "poke", "pull", "tool_pull")


def _yaw_error(target: float, yaw: float) -> float:
    # A PCA axis is undirected. Crossing an eigenvector sign change is zero motion.
    return math.remainder(target - yaw, math.pi)


def _xy(value: np.ndarray) -> np.ndarray:
    pair = np.asarray(value, dtype=float).reshape(2)
    if not np.isfinite(pair).all():
        raise ValueError("expected two finite coordinates")
    return pair


def extract_object_xy_yaw(obj: PerceivedObject) -> tuple[np.ndarray, float, np.ndarray]:
    """Return the observed centroid, principal yaw and half lengths in that basis."""
    xy = np.asarray(obj.points, dtype=float)[:, :2]
    if len(xy) < 3:
        raise ValueError("insufficient points for a planar footprint")
    center = xy.mean(axis=0)
    centered = xy - center
    values, axes = np.linalg.eigh(centered.T @ centered)
    axis = axes[:, -1]
    # For near-equal planar variances, retain the observed box convention.
    planar = obj.obb_axes[:2]
    ref = planar[:, np.argmax(np.linalg.norm(planar, axis=0) * obj.obb_extents)]
    if values[1] < 1.05 * values[0]:
        axis = normalize(ref)
    elif axis @ ref < 0:
        axis = -axis
    yaw = math.atan2(axis[1], axis[0])
    basis = np.column_stack((axis, [-axis[1], axis[0]]))
    lo, hi = np.percentile(centered @ basis, [0.5, 99.5], axis=0)
    return center, yaw, (hi - lo) / 2


def _footprint(
    obj: PerceivedObject, *, directed: bool = False
) -> tuple[np.ndarray, float, np.ndarray, bool]:
    """Fit visible edges even when occlusion skews the point-cloud covariance."""
    _, yaw, _ = extract_object_xy_yaw(obj)
    points = obj.points[:, :2]
    angles = yaw + np.linspace(-math.pi / 4, math.pi / 4, 61)
    axes = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    bases = np.stack((axes, np.column_stack((-axes[:, 1], axes[:, 0]))), axis=2)
    lo, hi = np.percentile(points @ bases, [1, 99], axis=1)
    i = int(np.argmin(np.prod(hi - lo, axis=1)))
    basis = bases[i]
    center = basis @ ((hi[i] + lo[i]) / 2)
    half = (hi[i] - lo[i]) / 2
    if directed:
        # A tee is not invariant under a half turn. Find the axis running
        # from the broad crossbar to the narrow stem, even for a square AABB.
        local = (points - center) @ basis
        for j in (0, 1):
            ends = [local[s * local[:, j] > 0.6 * half[j], 1 - j] for s in (-1, 1)]
            if min(map(len, ends)) < 3:
                continue
            widths = [np.ptp(np.percentile(p, [5, 95])) for p in ends]
            if min(widths) < 0.55 * max(widths) and max(widths) > 1.3 * half[1 - j]:
                axis = basis[:, j] * (1 if widths[0] > widths[1] else -1)
                # Use area, not pixel density, to compensate for the offset
                # between the bounding-box centre and the centroid of a tee.
                length = 2 * half[j]
                span = 2 * half[1 - j]
                thickness = min(widths)
                offset = (
                    (span - thickness)
                    * (length - thickness)
                    / (2 * (span + length - thickness))
                )
                return (
                    center - offset * axis,
                    math.atan2(axis[1], axis[0]),
                    half[[j, 1 - j]],
                    True,
                )
    j = int(np.argmax(half))
    return center, math.atan2(basis[1, j], basis[0, j]), half[[j, 1 - j]], False


def compute_push_contact_pose(
    obj_xy: np.ndarray,
    obj_yaw: float,
    obj_extents_xy: np.ndarray,
    target_xy: np.ndarray,
    *,
    target_yaw: float | None = None,
    mode: str = "push",
    pusher_radius_m: float = 0.02,
    table_z_m: float = 0.0,
    obj_height_m: float = 0.05,
) -> tuple[Transform, Transform, float]:
    """Plan a tip sweep, including the free approach to the trailing object face.

    Extents are half lengths. Both push and pull apply force toward the goal.
    For a pull, the hook descends *past* the object and the shaft points away
    from the goal. A poke starts 10 mm behind contact and follows through
    by 20 mm. Other strokes include 15 mm of approach clearance.
    """
    if mode not in _MODES:
        raise ValueError(f"unsupported transport mode {mode!r}")
    center, half = _xy(obj_xy), _xy(obj_extents_xy)
    if np.any(half <= 0) or pusher_radius_m < 0 or obj_height_m <= 0:
        raise ValueError("invalid contact geometry")
    u = np.array([math.cos(obj_yaw), math.sin(obj_yaw)])
    basis = np.column_stack((u, [-u[1], u[0]]))
    delta = _xy(target_xy) - center
    distance = float(np.linalg.norm(delta))
    d = delta / distance if distance > 1e-9 else u
    # The right normal crossed with the force d gives positive yaw.
    error = 0.0 if target_yaw is None else _yaw_error(target_yaw, obj_yaw)
    offset = np.clip(0.05 * error, -0.45 * half[1], 0.45 * half[1])
    lateral = offset * np.array([d[1], -d[0]])
    projected = d @ basis
    radius = float(np.abs(projected) @ half) + pusher_radius_m
    # The supporting corner can be further back than the intersection of
    # this particular push line with the expanded box. Account for that gap.
    active = np.abs(projected) > 1e-9
    bounds = half + pusher_radius_m + np.sign(projected) * (lateral @ basis)
    contact = min(radius, float(np.min(bounds[active] / np.abs(projected[active]))))
    if mode == "poke":
        approach = contact + 0.010
        distance += 0.020
    else:
        approach = radius + 0.015
    start = center + lateral - approach * d
    end = center + lateral + (distance - contact) * d
    z = table_z_m + 0.5 * obj_height_m
    x = np.r_[d if mode in ("push", "poke") else -d, 0.0]
    rotation = np.column_stack((x, np.cross(-_UP, x), -_UP))
    return (
        Transform(np.r_[start, z], rotation),
        Transform(np.r_[end, z], rotation),
        float(np.linalg.norm(end - start)),
    )


class _Blocked(Exception):
    """A motion or observation required by the primitive is unavailable."""


def _at_z(pose: Transform, z: float) -> Transform:
    return Transform(np.r_[pose.p[:2], z], pose.R)


def _line(a: Transform, b: Transform, spacing: float = 0.015) -> Iterator[Transform]:
    """Linear translation and shortest-arc rotation between two tip poses."""
    rot = rot_to_rotvec(b.R @ a.R.T)
    angle = float(np.linalg.norm(rot))
    n = math.ceil(max(float(np.linalg.norm(b.p - a.p)) / spacing, angle / 0.1))
    for i in range(1, n + 1):
        f = i / n
        R = rodrigues(rot, f * angle) @ a.R if angle > 1e-8 else b.R
        yield Transform(a.p + f * (b.p - a.p), R)


def _approach(
    current: Transform, start: Transform, hover: float, spacing: float = 0.025
) -> Iterator[Transform]:
    """Clear the surface vertically, transfer in joint space, then descend."""
    if current.p[2] < hover:
        yield from _line(current, _at_z(current, hover), 0.035)
    above = _at_z(start, hover)
    yield above
    yield from _line(above, start, spacing)


class _Controller:
    """Reuse a calibrated chain, or construct one from a bare morphology."""

    def __init__(
        self,
        chain: KinematicChain | RobotMorphology | None = None,
        morphology: RobotMorphology | None = None,
        max_step_rad: float = 0.25,
    ) -> None:
        if isinstance(chain, RobotMorphology):
            morphology, chain = chain, None
        if morphology is None:
            if chain is None:
                raise ValueError("supply a kinematic chain or robot morphology")
            morphology = chain.morphology
        if not 0 < max_step_rad < math.inf:
            raise ValueError("max_step_rad must be finite and positive")
        self.morphology = morphology
        self.chain = chain if chain is not None else KinematicChain(morphology)
        self.max_step_rad = max_step_rad


class _Motion:
    """Single-call state shared by contact primitives. All targets are tip poses."""

    def __init__(
        self,
        controller: _Controller,
        hal: RobotHAL,
        max_steps: int,
        tool: ToolFrameSpec | None = None,
    ) -> None:
        self.started = monotonic()
        self.chain, self.hal, self.tool = controller.chain, hal, tool
        robot = controller.morphology
        self.hand = robot.hand
        self.steps, self.limit = 0, max_steps
        self.obs = hal.observe()
        self.jaw = hal.capabilities.gripper_width_index
        # Joint addresses can precede the arm, or refer to the original robot
        # description before the HAL packed its own compact encoder vector.
        size = len(self.obs.q)
        self.fingers = (
            [self.jaw] if self.jaw is not None else list(self.hand.hand_joint_indices)
        )
        if any(i < 0 or i >= size for i in self.fingers):
            self.fingers = list(range(robot.dof, size))
        available = [i for i in range(size) if i not in self.fingers]
        self.arm = [j.qpos_index for j in robot.arm_joints]
        if len(set(self.arm)) != robot.dof or not set(self.arm) <= set(available):
            self.arm = available[: robot.dof]
        if len(self.arm) != self.chain.dof:
            raise ValueError("arm and HAL joint layout disagree")
        if not self.fingers and (
            len(self.hand.open_ctrl) == size - robot.dof
            or self.hand.kind == "parallel_jaw"
        ):
            self.fingers = [i for i in available if i not in self.arm]
        self.hold = self.obs.q[self.fingers]
        self.gaps = self.hand.aperture_samples_m
        self.samples = robot.metadata.get("hand_q_samples")
        if self.samples is not None and self.gaps is not None:
            order = np.argsort(self.gaps)
            self.gaps = self.gaps[order]
            self.samples = np.asarray(self.samples)[order]
        self.fast = max_steps <= 100
        # Revolute position setpoints use the requested joint-space increment.
        # Linear slides are always specified in metres per second.
        self.dq_limit = (
            np.array([j.max_velocity for j in robot.arm_joints]) / self.obs.control_hz
        )
        for i, joint in enumerate(robot.arm_joints):
            if joint.joint_type != "prismatic":
                self.dq_limit[i] = (
                    controller.max_step_rad
                    if self.fast
                    else min(controller.max_step_rad, self.dq_limit[i])
                )
        self.free_yaw = tool is not None and ToolFrameAdapter.is_axial_stick(tool)

    def contact_width(self) -> float | None:
        """Keep a grasped tool under load when switching from pickup to sweeping."""
        if self.tool is None:
            return self.hand.min_aperture_m
        if self.hand.kind != "parallel_jaw" or len(self.fingers) != 2:
            return None
        # The two encoders report the *loaded* opening. Replaying it as a
        # position target would remove the squeeze as soon as pickup ends.
        if self.chain.morphology.metadata.get("tendon_driven"):
            return self.hand.min_aperture_m
        if self.obs.gripper_width_m is None:
            return None
        return max(self.hand.min_aperture_m, float(self.obs.gripper_width_m[0]) - 0.005)

    @property
    def q(self) -> np.ndarray:
        return self.obs.q[self.arm]

    def _tcp_local(self, width: float | None = None) -> np.ndarray:
        if width is None and self.obs.gripper_width_m is not None:
            width = float(self.obs.gripper_width_m[0])
        return self.hand.tcp_at(width) if width is not None else self.hand.tcp_offset

    @property
    def tcp(self) -> Transform:
        return self.chain.forward_kinematics(self.q, tcp_local=self._tcp_local())[0]

    @property
    def tip(self) -> Transform:
        tcp = self.tcp
        return tcp if self.tool is None else ToolFrameAdapter.tcp_to_tip(tcp, self.tool)

    def locate(
        self, perceiver: ScenePerceiver, selector: ObjectSelector
    ) -> tuple[SceneSnapshot, PerceivedObject]:
        if self.steps and not self.obs.cameras:
            self.obs = self.hal.observe()
        tcp = self.tcp
        capsules = self.chain.link_capsules_world(self.q)
        if self.tool is not None:
            tip = ToolFrameAdapter.tcp_to_tip(tcp, self.tool)
            elbow = tip.p - tcp.R @ self.tool.hook_offset_tcp
            if np.linalg.norm(elbow - tcp.p) > 1e-6:
                capsules.append((tcp.p, elbow, self.tool.tip_radius_m))
            if np.linalg.norm(tip.p - elbow) > 1e-6:
                capsules.append((elbow, tip.p, self.tool.tip_radius_m))
        scene = perceiver.perceive(self.obs, capsules_world=capsules, wrist_pose=tcp)
        try:
            if callable(selector):
                obj = selector(scene)
            else:
                obj = next((o for o in scene.objects if o.object_id == selector), None)
                if obj is None:
                    obj = perceiver.resolve_query(scene, selector)
        except LookupError:
            obj = None
        if obj is None or len(obj.points) < 3:
            raise _Blocked("object_not_found")
        return scene, obj

    def solve(
        self, tip: Transform, seed: np.ndarray, width: float | None
    ) -> np.ndarray:
        target = (
            tip if self.tool is None else ToolFrameAdapter.tip_to_tcp(tip, self.tool)
        )
        q, _, _, ok = self.chain.inverse_kinematics(
            target,
            seed,
            tcp_local=self._tcp_local(width),
            free_yaw=self.free_yaw,
            pos_tol=0.0001,
            rot_tol=0.001,
            restarts=0,
            max_iters=45,
        )
        if not ok:
            raise _Blocked("unreachable_waypoint")
        return q

    def step(self, q: np.ndarray, width: float | None) -> None:
        if self.steps >= self.limit:
            raise _Blocked("step_budget")
        cmd = self.obs.q.astype(float, copy=True)
        cmd[self.arm] = q
        if self.fingers:
            if width is None:
                cmd[self.fingers] = self.hold
            elif self.jaw is not None:
                cmd[self.jaw] = width
            elif self.samples is not None and self.gaps is not None:
                cmd[self.fingers] = [
                    np.interp(width, self.gaps, joint) for joint in self.samples.T
                ]
            elif self.hand.kind == "parallel_jaw" and not self.hand.open_ctrl.size:
                cmd[self.fingers] = width / len(self.fingers)
            else:
                cmd[self.fingers] = self.hand.command_for_width(width)
        self.obs = self.hal.step(cmd, mode="joint_pos")
        self.steps += 1

    def plan(
        self, path: Iterable[tuple[Transform, float | None]]
    ) -> list[tuple[np.ndarray, float | None]]:
        # Check that the full stroke including withdrawal fits before descending.
        actions = []
        seed = self.q
        for pose, width in path:
            q = self.solve(pose, seed, width)
            ticks = max(1, math.ceil(float(np.max(np.abs(q - seed) / self.dq_limit))))
            if self.steps + len(actions) + ticks > self.limit:
                raise _Blocked("step_budget")
            actions.extend(
                (seed + (q - seed) * (i / ticks), width) for i in range(1, ticks + 1)
            )
            seed = q
        return actions

    def execute_plan(self, actions: Iterable[tuple[np.ndarray, float | None]]) -> None:
        for q, width in actions:
            self.step(q, width)

    def execute(self, path: Iterable[tuple[Transform, float | None]]) -> None:
        self.execute_plan(self.plan(path))

    def trace(
        self,
        mode: str,
        initial: float,
        final: float,
        reason: str,
        *,
        success: bool = False,
        yaw: float = 0.0,
        strokes: int = 0,
    ) -> PushTrace:
        return PushTrace(
            success=success,
            steps=self.steps,
            total_s=monotonic() - self.started,
            mode=mode,
            initial_error_m=initial,
            final_error_m=final,
            final_yaw_error_rad=yaw,
            push_strokes=strokes,
            reason=reason,
        )


def _contact_rotation(motion: _Motion, heading: np.ndarray, mode: str) -> np.ndarray:
    """Point a hook down with its shaft extended. Preserve free roll for a round tip."""
    current = motion.tip.R
    if all(j.joint_type == "prismatic" for j in motion.chain.morphology.arm_joints):
        return current
    tool = motion.tool
    if tool is None or ToolFrameAdapter.is_axial_stick(tool):
        axis = current[:, 2]
    else:
        tcp_R = current @ tool.T_tcp_to_tip.R.T
        shaft = tool.shaft_axis_tcp
        axis = tcp_R @ shaft
        bend = tool.hook_offset_tcp
        if abs(shaft[2]) < 0.5 and abs(bend[2]) <= 0.5 * np.linalg.norm(bend):
            # A rod pinched across its shaft extends out of the side of the
            # hand. Keep the fingers pointing down and the working end ahead.
            side = normalize(np.cross(_UP, shaft))
            local = np.column_stack((shaft, side, np.cross(shaft, side)))
            world = np.column_stack((heading, np.cross(-_UP, heading), -_UP))
            return world @ local.T @ tool.T_tcp_to_tip.R
        if np.linalg.norm(bend) > 1e-6:
            # Transform physical shaft and bend directions even for caller-defined
            # tip axes. The hook reaches over the object with the shank above it.
            normal = normalize(np.cross(shaft, bend))
            local = np.column_stack((shaft, np.cross(normal, shaft), normal))
            world = np.column_stack((heading, -_UP, np.cross(heading, -_UP)))
            return world @ local.T @ tool.T_tcp_to_tip.R
        if mode in ("pull", "tool_pull") and np.linalg.norm(tool.T_tcp_to_tip.p) > 1e-6:
            return _align(axis, heading) @ current
    return _align(axis, -_UP) @ current


def _contact_rotations(
    motion: _Motion, heading: np.ndarray, mode: str
) -> Iterator[np.ndarray]:
    """Keep a single rigid-tool orientation throughout each candidate stroke."""
    nominal = _contact_rotation(motion, heading, mode)
    yield nominal
    if motion.tool is None and mode in ("push", "pull"):
        # A slight forward lean extends a closed fingertip beyond the
        # vertical wrist's reach at the far end of the stroke.
        yield rodrigues(np.cross(heading, _UP), math.radians(15)) @ nominal
    if motion.tool is None or motion.free_yaw:
        return
    for tilt in (0.0, math.radians(12)):
        pitched = rodrigues(np.cross(heading, -_UP), tilt) @ nominal
        for yaw in (0.0, math.radians(20), -math.radians(20)):
            for flip in (0.0, math.pi):
                if tilt or yaw or flip:
                    yield rodrigues(_UP, yaw + flip) @ pitched


def _align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cross = np.cross(a, b)
    dot = float(a @ b)
    if np.linalg.norm(cross) < 1e-9:
        if dot >= 0:
            return np.eye(3)
        return rodrigues(np.cross(a, np.eye(3)[np.argmin(np.abs(a))]), math.pi)
    return rodrigues(cross, math.atan2(float(np.linalg.norm(cross)), dot))


def _segment_distances(
    points: np.ndarray, start: np.ndarray, end: np.ndarray
) -> np.ndarray:
    direction = end - start
    delta = points - start
    t = np.clip(delta @ direction / max(1e-12, direction @ direction), 0, 1)
    return np.linalg.norm(delta - t[:, None] * direction, axis=1)


def _stroke_obstacles(
    scene: SceneSnapshot,
    obj: PerceivedObject,
    current: Transform,
    tool: ToolFrameSpec | None,
    radius: float,
    mode: str,
) -> np.ndarray:
    """Remove returns from the held tool at its measured pose, before transfer."""
    others = [o for o in scene.objects if o.object_id != obj.object_id]
    points = scene.obstacle_points
    if tool is None or np.linalg.norm(tool.T_tcp_to_tip.p) == 0:
        return np.vstack([points, *(o.points for o in others)]) if others else points

    tcp = ToolFrameAdapter.tip_to_tcp(current, tool)
    elbow = current.p - tcp.R @ tool.hook_offset_tcp
    pulling = mode == "tool_pull"
    grounded = []
    clouds = [points]
    for other in others:
        if pulling:
            # Keep whole table-supported clusters, including tall obstacles
            # whose tops fall inside the enlarged hand mask.
            if other.bbox_min[2] <= scene.table_z_m + 0.012:
                grounded.append(other.points)
                continue
            if (
                other.centroid[2] > scene.table_z_m + 0.060
                and np.linalg.norm(other.centroid - tcp.p) <= 0.25
            ):
                continue
        clouds.append(other.points)
    if len(clouds) > 1:
        points = np.vstack(clouds)
    if len(points):
        mask_radius = radius + (0.055 if pulling else 0.032)
        # Clamping to the segment endpoints includes the ball around the TCP.
        held = (_segment_distances(points, tcp.p, elbow) < mask_radius) | (
            _segment_distances(points, elbow, current.p) < mask_radius
        )
        if pulling:
            # Unclustered low returns have no other evidence of table support.
            raw = scene.obstacle_points
            held[: len(raw)] &= raw[:, 2] > scene.table_z_m + 0.060
        points = points[~held]
    return np.vstack([points, *grounded]) if grounded else points


def _stroke(
    motion: _Motion,
    scene: SceneSnapshot,
    obj: PerceivedObject,
    start: Transform,
    end: Transform,
    radius: float,
    *,
    spacing: float = 0.007,
    mode: str = "push",
    compact: bool = False,
) -> Iterator[Transform]:
    top = float(obj.bbox_max[2])
    tool = motion.tool
    hook_pull = (
        mode == "tool_pull"
        and tool is not None
        and np.linalg.norm(tool.hook_offset_tcp) > 0.02
    )
    clearance = max(0.015, radius + 0.003) if compact else 0.05
    hover = top + clearance
    if tool is not None and np.linalg.norm(tool.hook_offset_tcp) > 1e-6:
        # A short hook may need to contact above mid-height to clear the
        # observed top face with both the shaft and the bend.
        tcp = ToolFrameAdapter.tip_to_tcp(start, tool)
        bend = tcp.R @ tool.hook_offset_tcp
        if abs(bend[2]) < 0.5 * np.linalg.norm(bend):
            # A flat hook catches the target on its inside edge, leaving
            # the long shaft beside the object. Limit the overhang by the
            # actual gap between the shaft and the visible near face.
            lateral = normalize(bend[:2])
            span = float(bend[:2] @ lateral)
            near = float(np.min((obj.points[:, :2] - start.p[:2]) @ lateral))
            overhang = np.clip(span + near - radius - 0.005, 0.0, 0.30 * span)
            shift = np.r_[overhang * lateral, 0.0]
            start, end = (
                Transform(start.p + shift, start.R),
                Transform(end.p + shift, end.R),
            )
        if hook_pull:
            # Leave the loaded endpoint fixed. The prong needs extra room
            # behind the object only while descending through its height.
            back = normalize(start.p[:2] - end.p[:2])
            start = Transform(start.p + np.r_[0.022 * back, 0.0], start.R)
        tcp = ToolFrameAdapter.tip_to_tcp(start, tool)
        elbow = start.p - bend
        under_shaft = _segment_distances(obj.points[:, :2], tcp.p[:2], elbow[:2])
        if np.any(under_shaft < radius + 0.003):
            rise = max(0.0, top + radius + 0.003 - min(tcp.p[2], elbow[2]))
            if start.p[2] + rise >= top:
                raise _Blocked("hook_too_shallow")
            start, end = _at_z(start, start.p[2] + rise), _at_z(end, end.p[2] + rise)

    if tool is not None and abs(tool.shaft_axis_tcp[2]) < 0.5:
        tcp = ToolFrameAdapter.tip_to_tcp(start, tool)
        elbow = start.p - tcp.R @ tool.hook_offset_tcp
        # Keep the underside of a thick horizontal shaft off the table.
        rise = max(0.0, scene.table_z_m + radius + 0.002 - min(tcp.p[2], elbow[2]))
        if start.p[2] + rise - radius >= top:
            raise _Blocked("shaft_path_obstructed")
        start, end = _at_z(start, start.p[2] + rise), _at_z(end, end.p[2] + rise)

    tool_contact = mode in ("poke", "tool_pull")
    current = motion.tip
    points = _stroke_obstacles(scene, obj, current, tool, radius, mode)
    if tool_contact and len(points):
        # A colour boundary can split target returns into nearby clusters.
        # Only exclude the measured footprint plus the depth noise margin.
        margin = 0.006
        target = (
            np.all(points[:, :2] >= obj.bbox_min[:2] - margin, axis=1)
            & np.all(points[:, :2] <= obj.bbox_max[:2] + margin, axis=1)
            & (points[:, 2] <= top + margin)
        )
        points = points[~target]
    if len(points):
        # Determine the transfer height before checking the vertical moves.
        nearby = (
            _segment_distances(points[:, :2], start.p[:2], current.p[:2])
            < radius + 0.01
        )
        if np.any(nearby):
            hover = max(hover, float(points[nearby, 2].max()) + 0.04)
    if hook_pull:
        hover += 0.015
    if len(points):
        if tool_contact:
            # A high return above the middle of a horizontal sweep is clear
            # of the tool. Check the two vertical moves at the ends as well.
            for a, b in (
                (start.p, end.p),
                (start.p, _at_z(start, hover).p),
                (end.p, _at_z(end, hover).p),
            ):
                if np.any(_segment_distances(points, a, b) < radius + 0.003):
                    raise _Blocked("contact_path_obstructed")
        else:
            distance = _segment_distances(points[:, :2], start.p[:2], end.p[:2])
            if np.any((distance < radius + 0.003) & (points[:, 2] > start.p[2] - radius)):
                raise _Blocked("contact_path_obstructed")
        if tool is not None and np.linalg.norm(tool.T_tcp_to_tip.p) > 0:
            tcp = ToolFrameAdapter.tip_to_tcp(start, tool)
            elbow = start.p - tcp.R @ tool.hook_offset_tcp
            low = min(tcp.p[2], elbow[2], start.p[2]) - radius - 0.003
            high = points[points[:, 2] > low]
            if len(high):
                for pose in (start, *_line(start, end, 0.005)):
                    shift = pose.p - start.p
                    if np.any(
                        _segment_distances(high, tcp.p + shift, elbow + shift)
                        < radius + 0.003
                    ) or np.any(
                        _segment_distances(high, elbow + shift, pose.p) < radius + 0.003
                    ):
                        raise _Blocked("shaft_path_obstructed")
    yield from _approach(current, start, hover, 0.04 if compact else 0.025)
    yield from _line(start, end, spacing)
    if spacing > 0.02:
        yield end
    yield from _line(end, _at_z(end, hover), 0.04 if compact else 0.028)


def _plan_stroke(
    motion: _Motion,
    scene: SceneSnapshot,
    obj: PerceivedObject,
    contacts: Iterable[tuple[Transform, Transform]],
    radius: float,
    mode: str,
    width: float | None,
    *,
    compact: bool = False,
) -> list[tuple[np.ndarray, float | None]]:
    reason = "contact_not_observed"
    for start, end in contacts:
        for rotation in _contact_rotations(motion, start.R[:, 0], mode):
            path = _stroke(
                motion,
                scene,
                obj,
                Transform(start.p, rotation),
                Transform(end.p, rotation),
                radius,
                spacing=0.035 if compact else (0.027 if motion.fast else 0.007),
                mode=mode,
                compact=compact,
            )
            try:
                return motion.plan((pose, width) for pose in path)
            except _Blocked as exc:
                if str(exc) == "step_budget" or reason in (
                    "contact_not_observed", "unreachable_waypoint"
                ):
                    reason = str(exc)
    raise _Blocked(reason)


def _stick_contacts(
    obj: PerceivedObject,
    center: np.ndarray,
    yaw: float,
    half: np.ndarray,
    delta: np.ndarray,
    turn: float,
    stroke: float,
    radius: float,
    z: float,
    *,
    corrective: bool = False,
) -> Iterator[tuple[Transform, Transform]]:
    """Try the desired moment arm first, then nearby points on the tee."""
    points = obj.points[:, :2] - center
    distance = float(np.linalg.norm(delta))
    stem = np.array([math.cos(yaw), math.sin(yaw)])
    if corrective and distance > 1e-6:
        # First try a direct push through the centre, without a yaw bias.
        turn = 0.0
    # Near the goal apply opposing, off-centre strokes along the stem.
    # The two sides of the crossbar provide torque of either sign.
    if distance < 0.04 * abs(turn) or distance < 1e-6:
        d = stem if delta @ stem >= 0 else -stem
    else:
        d = delta / distance
    travel = min(stroke, max(distance, 0.06 * abs(turn)))
    # For a planar pressure distribution, turn per metre scales as the
    # moment arm divided by the squared radius of gyration.
    lever = turn * (half @ half) / (3 * max(travel, 0.01))
    yield from _stick_lines(points, center, d, travel, lever, radius, z)
    if corrective:
        # Try the tee's two face normals in order of progress toward the goal.
        # For an axis-aligned goal, approach from either side at 45 degrees.
        faces = np.array([stem, [-stem[1], stem[0]]])
        projections = faces @ d
        if np.min(np.abs(projections)) < 0.2:
            side = np.array([-d[1], d[0]])
            headings = ((d + side) / math.sqrt(2), (d - side) / math.sqrt(2))
        else:
            order = np.argsort(-np.abs(projections))
            headings = faces[order] * np.sign(projections[order, None])
        for heading in headings:
            length = min(stroke, float(delta @ heading)) if distance > 1e-6 else travel
            yield from _stick_lines(points, center, heading, length, lever, radius, z)


def _stick_lines(
    points: np.ndarray,
    center: np.ndarray,
    d: np.ndarray,
    travel: float,
    lever: float,
    radius: float,
    z: float,
) -> Iterator[tuple[Transform, Transform]]:
    normal = np.array([d[1], -d[0]])
    across, along = points @ normal, points @ d
    lo, hi = np.percentile(across, [1, 99])
    lever = float(np.clip(lever, 0.72 * lo, 0.72 * hi))
    x = np.r_[d, 0.0]
    rotation = np.column_stack((x, np.cross(-_UP, x), -_UP))
    nudge = min(0.012, 0.15 * (hi - lo))
    lines = []
    for offset in (lever, lever - nudge, lever + nudge):
        # Recompute first contact for each line. The stem and crossbar can
        # have very different depths even on adjacent lines.
        lateral = np.abs(across - offset)
        touched = lateral < radius
        if not np.any(touched):
            continue
        reach = along[touched] - np.sqrt(radius**2 - lateral[touched] ** 2)
        contact = center + offset * normal + float(reach.min()) * d
        start = Transform(np.r_[contact - 0.015 * d, z], rotation)
        lines.append((start, contact))
        yield start, Transform(np.r_[contact + travel * d, z], rotation)
    # Prefer a full stroke on a neighbouring line. If none fits, shorten
    # only the loaded part, retaining the approach and withdrawal.
    if travel <= 0.010:
        return
    lengths = (0.5 * travel, 0.010) if travel > 0.025 else (0.5 * travel,)
    for length in lengths:
        for start, contact in lines:
            yield start, Transform(np.r_[contact + length * d, z], rotation)


class PlanarPushingController(_Controller):
    """Single-arm tip controller. Supply the robot morphology or its kinematic chain."""

    extract_object_xy_yaw = staticmethod(extract_object_xy_yaw)
    compute_push_contact_pose = staticmethod(compute_push_contact_pose)

    def push_to_goal(
        self,
        hal: RobotHAL,
        perceiver: ScenePerceiver,
        object_selector: ObjectSelector,
        target_xy: np.ndarray,
        *,
        target_yaw: float | None = None,
        tool_spec: ToolFrameSpec | None = None,
        mode: str = "push",
        max_strokes: int = 8,
        stroke_m: float = 0.09,
        pos_tol_m: float = 0.035,
        yaw_tol_rad: float = 0.25,
        max_steps: int = 240,
        closed_loop: bool = True,
    ) -> PushTrace:
        """Reconstruct after each stroke. Errors refer to the last measured scene.

        With feedback disabled, a completed blind stroke is reported as unverified.
        A held tool keeps a fixed grip command throughout transport.
        """
        goal = _xy(target_xy)
        if mode not in _MODES or stroke_m <= 0 or min(pos_tol_m, yaw_tol_rad) < 0:
            raise ValueError("invalid push mode, stroke length or tolerance")
        motion = _Motion(self, hal, max_steps, tool_spec)
        radius = (
            tool_spec.tip_radius_m
            if tool_spec
            else max(0.02, 0.5 * motion.hand.pad_width_m)
        )
        width = motion.contact_width()
        initial = error = math.inf
        yaw_error = 0.0
        strokes = 0
        try:
            while True:
                scene, obj = motion.locate(perceiver, object_selector)
                directed = False
                if target_yaw is None:
                    xy, yaw, half = extract_object_xy_yaw(obj)
                else:
                    xy, yaw, half, directed = _footprint(obj, directed=motion.free_yaw)
                error = float(np.linalg.norm(goal - xy))
                if not strokes:
                    initial = error
                period = math.tau if directed else math.pi
                turn = (
                    math.remainder(target_yaw - yaw, period)
                    if target_yaw is not None
                    else 0.0
                )
                yaw_error = abs(turn)
                if error <= pos_tol_m and yaw_error <= yaw_tol_rad:
                    return motion.trace(
                        mode,
                        initial,
                        error,
                        "at_goal",
                        success=True,
                        yaw=yaw_error,
                        strokes=strokes,
                    )
                if strokes >= max_strokes:
                    raise _Blocked("stroke_budget")
                if motion.steps >= motion.limit:
                    raise _Blocked("step_budget")
                if np.any(half <= 0) or obj.bbox_max[2] <= scene.table_z_m:
                    raise _Blocked("degenerate_footprint")

                contacts: Iterable[tuple[Transform, Transform]] = ()
                if not directed:
                    direction = (
                        (goal - xy) / error
                        if error > 1e-6
                        else np.array([math.cos(yaw), math.sin(yaw)])
                    )
                    travel = error
                    if error <= pos_tol_m and yaw_error > yaw_tol_rad:
                        travel += max(0.01, 0.6 * pos_tol_m)
                    start, end, _ = compute_push_contact_pose(
                        xy,
                        yaw,
                        half,
                        xy + direction * min(stroke_m, travel),
                        target_yaw=target_yaw,
                        mode=mode,
                        pusher_radius_m=radius,
                        table_z_m=scene.table_z_m,
                        obj_height_m=obj.bbox_max[2] - scene.table_z_m,
                    )
                    contacts = ((start, end),)
                stick = motion.free_yaw and target_yaw is not None
                if stick:
                    # A partially hidden crossbar can look rectangular. Keep
                    # the box contact first and still try the visible outline.
                    geometry = (
                        obj,
                        xy,
                        yaw,
                        half,
                        goal - xy,
                        turn,
                        stroke_m,
                        radius,
                        0.5 * (scene.table_z_m + obj.bbox_max[2]),
                    )
                    contacts = chain(contacts, _stick_contacts(*geometry))
                try:
                    plan = _plan_stroke(motion, scene, obj, contacts, radius, mode, width)
                except _Blocked as exc:
                    if (
                        not stick
                        or mode != "push"
                        or motion.limit - motion.steps < 8
                        or str(exc) not in ("step_budget", "unreachable_waypoint")
                    ):
                        raise
                    # Still preflight all joint increments and the full withdrawal.
                    plan = _plan_stroke(
                        motion,
                        scene,
                        obj,
                        _stick_contacts(*geometry, corrective=True),
                        radius,
                        mode,
                        width,
                        compact=True,
                    )
                motion.execute_plan(plan)
                strokes += 1
                if mode == "poke":
                    # Let the arm settle before taking the final observation.
                    for _ in range(min(3, motion.limit - motion.steps)):
                        if np.linalg.norm(motion.obs.dq[motion.arm]) <= 0.2:
                            break
                        motion.step(*plan[-1])
                if motion.tip.p[2] <= obj.bbox_max[2]:
                    raise _Blocked("withdrawal_blocked")
                if not closed_loop:
                    raise _Blocked("open_loop_unverified")
        except _Blocked as exc:
            return motion.trace(
                mode, initial, error, str(exc), yaw=yaw_error, strokes=strokes
            )

    def trace_surface(
        self,
        hal: RobotHAL,
        center_xy: np.ndarray,
        span_xy: np.ndarray,
        *,
        surface_z_m: float = 0.0,
        n_passes: int = 3,
        preload_m: float = 0.004,
        tool_spec: ToolFrameSpec | None = None,
        max_steps: int = 200,
    ) -> PushTrace:
        """Trace full-width alternating rows. Error is the normal preload residual.

        Downward command minus achieved displacement estimates contact deflection.
        A perfectly tracking free-space move provides no evidence of touchdown.
        """
        center, span = _xy(center_xy), _xy(span_xy)
        if n_passes < 1 or preload_m <= 0 or span[0] <= 0 or span[1] < 0:
            raise ValueError("expected positive preload, scan length and pass count")
        motion = _Motion(self, hal, max_steps, tool_spec)
        width = None if tool_spec else motion.hand.min_aperture_m
        R = _contact_rotation(motion, np.array([1.0, 0.0, 0.0]), "trace_surface")
        x0, y0 = center - span / 2
        x1, y1 = center + span / 2
        rows = np.linspace(y0, y1, n_passes) if n_passes > 1 else [center[1]]
        xy = np.array([x0, rows[0]])
        hover = surface_z_m + 0.05
        entry = Transform(np.r_[xy, surface_z_m + 0.012], R)
        initial = abs(float(motion.tip.p[2]) - surface_z_m)
        passes = 0
        error = preload_m
        reason = "coverage_complete"
        # Reserve a vertical withdrawal even on lost contact or step exhaustion.
        reserve = 1 + math.ceil((0.05 + 2 * preload_m) / 0.008)
        motion.limit -= reserve

        def track(point: np.ndarray, command_z: float) -> float:
            pose = Transform(np.r_[point, command_z], R)
            motion.execute([(pose, width)])
            actual = motion.tip.p
            if np.linalg.norm(actual[:2] - point) > 0.01:
                raise _Blocked("lateral_tracking_error")
            return float(actual[2] - command_z)

        try:
            motion.execute((p, width) for p in _approach(motion.tip, entry, hover))
            step = min(0.002, preload_m)
            floor = surface_z_m - 2 * preload_m
            command_z = float(entry.p[2])
            while command_z > floor:
                command_z = max(floor, command_z - step)
                residual = track(xy, command_z)
                if residual >= 0.25 * preload_m:
                    # Hold once to distinguish a surface stop from servo lag.
                    residual = track(xy, command_z)
                    if residual >= 0.25 * preload_m:
                        break
            else:
                raise _Blocked("touchdown_not_detected")

            for row, y in enumerate(rows):
                x = x1 if row % 2 == 0 else x0
                for corner in (np.array([xy[0], y]), np.array([x, y])):
                    n = math.ceil(float(np.linalg.norm(corner - xy)) / 0.005)
                    for i in range(1, n + 1):
                        point = xy + (corner - xy) * (i / n)
                        command_z = float(
                            np.clip(
                                command_z + 0.8 * (residual - preload_m),
                                floor,
                                entry.p[2],
                            )
                        )
                        residual = track(point, command_z)
                        error = abs(residual - preload_m)
                        if residual < 0.1 * preload_m or residual > 2 * preload_m:
                            raise _Blocked("preload_lost")
                    xy = corner
                passes += 1
            if error > 0.5 * preload_m:
                reason = "preload_tracking_error"
        except _Blocked as exc:
            reason = str(exc)

        motion.limit = max_steps
        current = motion.tip
        if current.p[2] < hover:
            try:
                motion.execute(
                    (p, width) for p in _line(current, _at_z(current, hover), 0.008)
                )
                if motion.tip.p[2] < hover - 0.005:
                    reason = "withdrawal_blocked"
            except _Blocked as exc:
                reason = str(exc)
        return motion.trace(
            "trace_surface",
            initial,
            error,
            reason,
            success=reason == "coverage_complete",
            strokes=passes,
        )
