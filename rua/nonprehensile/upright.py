"""Stand a fallen elongated object using its measured major axis."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from rua.hal.contract import RobotHAL
from rua.nonprehensile.pushing import (
    _UP,
    ObjectSelector,
    _approach,
    _at_z,
    _Blocked,
    _Controller,
    _line,
    _Motion,
    extract_object_xy_yaw,
)
from rua.types import PerceivedObject, PushTrace, SceneSnapshot, Transform, rodrigues

if TYPE_CHECKING:
    from rua.perception.scene import ScenePerceiver

_UPRIGHT_COS = 0.93
_FAST_LIMIT = 50
_FAST_TARGET = 45
_OBSERVATION_HOLD = 3


def _principal_box(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit the visible ends in 3D, including when the bar is standing."""
    centered = points - points.mean(axis=0)
    axes = np.linalg.eigh(centered.T @ centered)[1][:, ::-1]
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    lo, hi = np.percentile(points @ axes, [0.5, 99.5], axis=0)
    return axes @ ((lo + hi) / 2), axes, hi - lo


def _axis_geometry(obj: PerceivedObject) -> tuple[float, float]:
    _, axes, size = _principal_box(obj.points)
    return float(size[0]), math.acos(min(1.0, abs(float(axes[2, 0]))))


def _merge_segments(scene: SceneSnapshot, obj: PerceivedObject) -> PerceivedObject:
    """Join a two-tone bar split by colour at the nearest pair of facing ends."""
    if len(scene.objects) < 2:
        return obj
    center, axes, size = _principal_box(obj.points)
    axis = axes[:, 0]
    width = max(size[1:])
    if width >= size[0]:
        return obj
    nearest, gap = None, 0.030
    for other in scene.objects:
        if other.object_id == obj.object_id or len(other.points) < 3:
            continue
        c, basis, extent = _principal_box(other.points)
        direction = basis[:, 0]
        if abs(axis @ direction) <= 0.88:
            continue
        other_width = max(extent[1:])
        if other_width >= extent[0] or min(width, other_width) < 0.6 * max(
            width, other_width
        ):
            continue
        # Compare opposite ends along the center-to-center direction. Matching
        # either pair indiscriminately would also join parallel, adjacent bars.
        delta = c - center
        end = center + math.copysign(size[0] / 2, delta @ axis) * axis
        start = c - math.copysign(extent[0] / 2, delta @ direction) * direction
        distance = float(np.linalg.norm(start - end))
        if distance <= gap:
            nearest, gap = other, distance
    if nearest is None:
        return obj
    points = np.vstack((obj.points, nearest.points))
    center, axes, size = _principal_box(points)
    return replace(
        obj,
        points=points,
        normals=np.vstack((obj.normals, nearest.normals)),
        centroid=points.mean(axis=0),
        bbox_min=points.min(axis=0),
        bbox_max=points.max(axis=0),
        obb_center=center,
        obb_axes=axes,
        obb_extents=size,
    )


def _smoothstep(t: float) -> float:
    return t * t * (3 - 2 * t)


def _upright_path(
    current: Transform,
    grasp: Transform,
    pitch_axis: np.ndarray,
    length: float,
    table: float,
    opened: float,
    closed: float,
    *,
    fast: bool = False,
    compliant: bool = False,
    yaw_adjust: float = 0.0,
) -> Iterator[tuple[Transform, float]]:
    high = table + 0.5 * length + 0.060
    for pose in _approach(current, grasp, high, 0.04 if fast else 0.025):
        yield pose, opened
    if compliant:
        # Let the pads settle at the midpoint before loading the tendon.
        yield grasp, opened
        for fraction in (0.25, 0.50, 0.75):
            yield grasp, opened + fraction * (closed - opened)
    elif not fast:
        yield grasp, (opened + closed) / 2
    for _ in range(3 if fast else 5):
        yield grasp, closed

    # Clear both ends before rotating about the measured midpoint.
    lifted = _at_z(grasp, high)
    # Small setpoint changes keep the acceleration of a weak pinch low.
    lift_step = 0.0025 if compliant else (0.04 if fast else 0.008)
    for pose in _line(grasp, lifted, lift_step):
        yield pose, closed
    # Compensate wrist sag under load. Even with the extra three degrees,
    # seven pitch increments fit the default 0.25 rad joint step.
    pitch = math.radians(93 if fast else 90)
    n = 48 if compliant else (7 if fast else 20)
    for i in range(1, n + 1):
        # When a straight quarter turn runs into the wrist limit, turn
        # the lifted assembly about world Z without changing the end height.
        yaw = rodrigues(_UP, yaw_adjust * min(1.0, 2 * i / n))
        rotated = Transform(
            lifted.p, yaw @ rodrigues(pitch_axis, pitch * i / n) @ grasp.R
        )
        yield rotated, closed

    release = _at_z(rotated, table + 0.5 * length + (0.002 if fast else 0.001))
    descent = 24 if compliant else 5
    for i in range(1, descent):
        fraction = _smoothstep(i / descent)
        yield _at_z(rotated, high + fraction * (release.p[2] - high)), closed
    yield release, closed
    # Let the wrist settle under load for two ticks before opening.
    for _ in range(2):
        yield release, closed
    if fast:
        for i in range(1, 4):
            yield release, closed + _smoothstep(i / 4) * (opened - closed)
        yield release, opened
        # Give the pads one more tick to clear the peg before translating.
        yield release, opened
        retreat = _at_z(release, release.p[2] + 0.08)
    else:
        for fraction in np.linspace(0.2, 1.0, 5):
            yield release, closed + fraction * (opened - closed)
        # Back away along the now-horizontal fingers.
        retreat = Transform(release.p - 0.08 * release.R[:, 2], release.R)
    for pose in _line(release, retreat, 0.04 if fast else 0.028):
        yield pose, opened


def _best_plan(
    motion: _Motion,
    center: np.ndarray,
    axis: np.ndarray,
    length: float,
    table: float,
    opened: float,
    closed: float,
    pad_to_tcp: Transform | None = None,
) -> list[tuple[np.ndarray, float | None]]:
    """Plan both end choices and both jaw flips from the same measured start."""
    current = motion.tip
    if pad_to_tcp is not None:
        current = current @ pad_to_tcp.inv()
    # Turning +axis upward makes the final approach point along +axis.
    # On equal travel prefer the wrist on the base side of the bar.
    if axis @ (center - motion.chain.morphology.base_pose.p) < 0:
        axis = -axis
    best, cost = None, (math.inf, math.inf)
    reason = "unreachable_waypoint"
    fast = motion.limit <= _FAST_LIMIT
    # Reserve time for the final observation when comparing reachable paths.
    target = min(_FAST_TARGET, motion.limit) - _OBSERVATION_HOLD
    compliant = motion.limit >= 180 and motion.chain.morphology.metadata.get(
        "tendon_driven", False
    )
    for yaw_adjust in (0.0, math.pi / 3, -math.pi / 3):
        if yaw_adjust and best is not None and (not fast or len(best) <= target):
            break
        for direction in (axis, -axis):
            pitch = np.cross(direction, _UP)
            for closing in (pitch, -pitch):
                rotation = np.column_stack((np.cross(closing, -_UP), closing, -_UP))
                grasp = Transform(center, rotation)
                path = _upright_path(
                    current,
                    grasp,
                    pitch,
                    length,
                    table,
                    opened,
                    closed,
                    fast=fast,
                    compliant=compliant,
                    yaw_adjust=yaw_adjust,
                )
                # A calibrated TCP may refer to one corner of a multi-pad jaw.
                # Rotate the pad midpoint about the peg, then map back for IK.
                if pad_to_tcp is not None:
                    path = ((pose @ pad_to_tcp, gap) for pose, gap in path)
                try:
                    plan = motion.plan(path)
                except _Blocked as exc:
                    if str(exc) == "step_budget":
                        reason = str(exc)
                    continue
                joints = np.vstack([motion.q, *(q for q, _ in plan)])
                travel = float(np.linalg.norm(np.diff(joints, axis=0), axis=1).sum())
                excess = max(0, len(plan) - target) if fast else 0
                if (excess, travel + 1e-9) < cost:
                    best, cost = plan, (excess, travel)
    if best is None:
        raise _Blocked(reason)
    return best


class ExtrinsicUprightController(_Controller):
    """Top-down center pinch, quarter turn, supported release and visual check."""

    def upright(
        self,
        hal: RobotHAL,
        perceiver: ScenePerceiver,
        object_selector: ObjectSelector,
        *,
        max_steps: int = 180,
        squeeze_m: float = 0.005,
        pad_to_tcp: Transform | None = None,
    ) -> PushTrace:
        """Report the horizontal end offset in metres and tilt from vertical in radians."""
        if squeeze_m < 0:
            raise ValueError("squeeze_m must be nonnegative")
        motion = _Motion(self, hal, max_steps)
        initial = final = tilt = math.inf
        try:
            scene, obj = motion.locate(perceiver, object_selector)
            obj = _merge_segments(scene, obj)
            table = scene.table_z_m
            length, tilt = _axis_geometry(obj)
            initial = final = 0.5 * length * math.sin(tilt)
            if math.cos(tilt) > _UPRIGHT_COS:
                return motion.trace(
                    "upright", initial, final, "already_upright", success=True, yaw=tilt
                )

            _, yaw, half = extract_object_xy_yaw(obj)
            length = 2 * half[0]
            u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            basis = np.column_stack((u[:2], np.cross(u, _UP)[:2]))
            projected = obj.points[:, :2] @ basis
            bounds = np.percentile(projected, [0.5, 99.5], axis=0)
            # Outliers on the long edges can inflate a narrow grip by several
            # millimetres. Trim the two lateral tails and fit the top face.
            bounds[:, 1] = np.percentile(projected[:, 1], [5, 95])
            width = np.ptp(bounds[:, 1])
            height = float(np.percentile(obj.points[:, 2], 80)) - table
            if height <= 0 or height >= 0.65 * length or width >= 0.65 * length:
                raise _Blocked("not_fallen_bar")
            hand = motion.hand
            if not motion.fingers:
                raise _Blocked("no_gripper")
            opened = min(hand.max_aperture_m, width + 0.025)
            closed = max(hand.min_aperture_m, width - max(squeeze_m, 0.018))
            if opened < width + 0.003 or width < hand.min_aperture_m:
                raise _Blocked("aperture_mismatch")

            # One end can be sampled more densely. Rotate about the midpoint
            # of the two ends so the lower end will land at the planned height.
            xy = basis @ bounds.mean(axis=0)
            center = np.r_[xy, table + 0.5 * height]
            plan = _best_plan(
                motion, center, u, length, table, opened, closed, pad_to_tcp
            )
            if motion.limit <= _FAST_LIMIT:
                # Brake at the supported pose before unloading. Reserve the
                # entire opening, withdrawal and final observation sequence.
                release = next(i for i in range(1, len(plan)) if plan[i][1] > plan[i - 1][1])
                motion.execute_plan(plan[:release])
                spare = motion.limit - len(plan) - _OBSERVATION_HOLD
                for _ in range(min(2, spare)):
                    if (np.linalg.norm(motion.obs.dq[motion.arm]) < 0.12
                            and np.max(np.abs(motion.q - plan[release - 1][0])) < 0.004):
                        break
                    motion.step(*plan[release - 1])
                motion.execute_plan(plan[release:])
            else:
                motion.execute_plan(plan)
            end = motion.limit
            if end <= _FAST_LIMIT and motion.steps <= _FAST_TARGET:
                end = min(end, _FAST_TARGET)
            for _ in range(min(_OBSERVATION_HOLD, end - motion.steps)):
                motion.step(*plan[-1])
            scene, after = motion.locate(perceiver, object_selector)
            seen_length, tilt = _axis_geometry(_merge_segments(scene, after))
            if (seen_length < 0.65 * length or tilt > 0.10) and motion.limit <= _FAST_LIMIT:
                # The retreating jaw can still hide one colour, or a freshly
                # released peg can still be rocking upright; wait for remaining
                # fast-horizon ticks so it settles cleanly.
                wait_ticks = min(
                    2 if seen_length < 0.65 * length else 5,
                    motion.limit - motion.steps,
                )
                if wait_ticks > 0:
                    for _ in range(wait_ticks):
                        motion.step(*plan[-1])
                    scene, after = motion.locate(perceiver, object_selector)
                    seen_length, tilt = _axis_geometry(_merge_segments(scene, after))
            final = 0.5 * seen_length * math.sin(tilt)
            if seen_length < 0.65 * length or math.cos(tilt) <= _UPRIGHT_COS:
                raise _Blocked("upright_unconfirmed")
            return motion.trace(
                "upright",
                initial,
                final,
                "upright_verified",
                success=True,
                yaw=tilt,
                strokes=1,
            )
        except _Blocked as exc:
            return motion.trace(
                "upright",
                initial,
                final,
                str(exc),
                yaw=tilt,
                strokes=int(motion.steps > 0),
            )
