"""Calibrate a rigid virtual tool directly in the grasping TCP frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rua.types import (
    PerceivedObject,
    RobotMorphology,
    ToolFrameSpec,
    Transform,
    normalize,
)


def _outward_axis(points: np.ndarray) -> np.ndarray:
    centered = points - points.mean(axis=0)
    axis = np.linalg.eigh(centered.T @ centered)[1][:, -1]
    lo, hi = np.percentile(points @ axis, [0.5, 99.5])
    if hi - lo < 1e-6:
        raise ValueError("tool cloud has no measurable shaft")
    return -axis if -lo > hi else axis


@dataclass(frozen=True, kw_only=True)
class _MeasuredTool(ToolFrameSpec):
    """The visible handle can continue behind the grasping fingers."""

    tail_tcp: np.ndarray


@dataclass(frozen=True)
class _TabletopTool:
    """Centre line of a flat, constant-width shaft and its transverse blade."""

    tail: np.ndarray
    elbow: np.ndarray
    blade: np.ndarray
    radius: float

    def in_tcp(self, tool_id: str, grasp: Transform) -> ToolFrameSpec:
        local = grasp.inv()
        tail, elbow = local.apply(self.tail), local.apply(self.elbow)
        bend = local.R @ self.blade
        if not np.any(bend) and np.linalg.norm(tail) > np.linalg.norm(elbow):
            tail, elbow = elbow, tail
        axis = normalize(elbow - tail)
        side = normalize(bend) if np.any(bend) else local.R @ np.array([0., 0., 1.])
        rotation = np.column_stack((side, np.cross(axis, side), axis))
        return _MeasuredTool(
            tool_id, Transform(elbow + bend, rotation), self.radius, axis, bend,
            tail_tcp=tail,
        )


class ToolFrameAdapter:
    """The tip's +Z follows the shaft. For a hook, +X points along the bend."""

    @staticmethod
    def fit_tabletop(points: np.ndarray, table_z_m: float | None = None) -> _TabletopTool | None:
        """Fit a square-section rod lying flat, even if only its top is visible."""
        if len(points) < 12:
            return None
        # The long outside edge fixes the shaft direction. Including the
        # blade in a covariance fit can tilt this axis towards the prong.
        xy = points[:, :2]
        angles = np.linspace(0, np.pi / 2, 90, endpoint=False)
        axes = np.stack((np.cos(angles), np.sin(angles)), axis=1)
        bases = np.stack((axes, np.column_stack((-axes[:, 1], axes[:, 0]))), axis=2)
        lo, hi = np.percentile(xy @ bases, [0.5, 99.5], axis=1)
        i = int(np.argmin(np.prod(hi - lo, axis=1)))
        bottom, top = np.percentile(points[:, 2], [1, 99])
        # Try the longer OBB edge first, then the orthogonal edge (which handles
        # partial tail occlusion where the visible shaft is slightly shorter than
        # the transverse blade).
        ext = hi[i] - lo[i]
        order = (int(np.argmax(ext)), int(np.argmin(ext)))
        for idx in order:
            axis = bases[i, :, idx]
            side = np.array([-axis[1], axis[0]])
            along, across = xy @ axis, xy @ side
            a, b = np.percentile(along, [0.5, 99.5])
            span = b - a
            if span < 1e-6:
                continue
            ends = (across[along <= a + 0.32 * span], across[along >= b - 0.32 * span])
            if min(map(len, ends)) < 3:
                continue
            if np.ptp(np.percentile(ends[0], [2, 98])) > np.ptp(np.percentile(ends[1], [2, 98])):
                axis, along, a, b = -axis, -along, -b, -a
            body = along < a + 0.60 * span
            if body.sum() < 3:
                continue
            left, right = np.percentile(across[body], [1, 99])
            radius = 0.5 * (right - left)
            if radius < 0.001 or top - bottom > 3 * radius + 0.004:
                continue
            # A partial side view biases the mean surface height above the axis.
            z = top - radius if table_z_m is None else 0.5 * (table_z_m + top)
            middle = 0.5 * (left + right)
            lateral = across - middle
            distal = along >= b - 0.35 * span
            extremes = np.percentile(lateral[distal], [1, 99])
            reach = extremes[np.argmax(np.abs(extremes))]
            blade = distal & (np.sign(reach) * lateral > radius + max(0.004, 0.25 * radius))
            has_blade = blade.sum() >= 3
            min_aspect = 4.0 if has_blade else 5.0
            if span < min_aspect * radius:
                continue
            if has_blade:
                # Midpoint of both faces is stable under unequal sampling along
                # the blade. Its signed lateral extent determines the inner corner.
                b = float(np.mean(np.percentile(along[blade], [1, 99])))
            else:
                reach = 0.0
            return _TabletopTool(
                np.r_[a * axis + middle * side, z],
                np.r_[b * axis + middle * side, z],
                np.r_[reach * side, 0.0],
                float(radius),
            )
        return None

    @staticmethod
    def estimate_from_object(
        tool_obj: PerceivedObject, grasp_tcp_pose: Transform
    ) -> ToolFrameSpec:
        points = tool_obj.points[np.isfinite(tool_obj.points).all(axis=1)]
        if len(points) < 3:
            raise ValueError("at least three finite tool points are required")

        if abs(grasp_tcp_pose.R[2, 2]) > 0.97:
            flat = ToolFrameAdapter.fit_tabletop(points)
            if flat is not None:
                return flat.in_tcp(tool_obj.object_id, grasp_tcp_pose)

        # The bend biases a single global PCA. Refit on the proximal shaft,
        # excluding the last quarter by length, independent of sampling density.
        pts = grasp_tcp_pose.inv().apply(points)
        axis = _outward_axis(pts)
        along = pts @ axis
        lo, hi = np.percentile(along, [0.5, 99.5])
        body = pts[along < lo + 0.75 * (hi - lo)]
        if len(body) >= 3:
            refined = _outward_axis(body)
            axis = refined if refined @ axis >= 0 else -refined
        along = pts @ axis
        lo, hi = np.percentile(along, [0.5, 99.5])
        distal = along >= lo + 0.75 * (hi - lo)
        lateral = pts - along[:, None] * axis
        center = lateral[~distal].mean(axis=0)
        lateral -= center
        radius = max(
            0.001, float(np.percentile(np.linalg.norm(lateral[~distal], axis=1), 90))
        )

        # Compare the visible tip and shaft edges on the same side. A partial
        # view can hide the opposite edge even when the prong is clearly visible.
        far = lateral[distal]
        side = np.linalg.eigh(far.T @ far)[1][:, -1]
        projection = far @ side
        left, right = np.percentile(projection, [1, 99])
        if -left > right:
            side, projection = -side, -projection
        reach = max(-left, right)
        shaft_edge = np.percentile(lateral[~distal] @ side, 99)
        # Require several returns beyond the shaft, even for a wide tip band.
        band = (projection > shaft_edge + 0.003) & (
            np.abs(projection - reach) <= max(0.002, 0.4 * radius)
        )
        offset = np.zeros(3)
        if reach >= 0.015 and band.sum() >= 3:
            # Use the band to locate the prong cross-section, but retain its
            # outer percentile along the bend. Averaging there shortens the tip.
            offset = far[band].mean(axis=0)
            offset += (reach - offset @ side) * side
            hi = float(along[distal][band].mean())
            reference = offset
        else:
            reference = np.eye(3)[np.argmin(np.abs(axis))]

        y = normalize(np.cross(axis, reference))
        rotation = np.column_stack((np.cross(y, axis), y, axis))
        tip = Transform(center + hi * axis + offset, rotation)
        return _MeasuredTool(tool_obj.object_id, tip, radius, axis, offset,
                             tail_tcp=center + lo * axis)

    @staticmethod
    def shaft_start(tcp: Transform, spec: ToolFrameSpec) -> np.ndarray:
        """World-space proximal end, including any shaft behind the hand."""
        return tcp.apply(spec.tail_tcp) if isinstance(spec, _MeasuredTool) else tcp.p

    @staticmethod
    def capsules_world(
        tcp: Transform, spec: ToolFrameSpec
    ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Mask the two limbs separately so the open corner stays visible."""
        tail = ToolFrameAdapter.shaft_start(tcp, spec)
        tip = tcp.apply(spec.T_tcp_to_tip.p)
        elbow = tip - tcp.R @ spec.hook_offset_tcp
        return [
            (a, b, spec.tip_radius_m)
            for a, b in ((tail, elbow), (elbow, tip))
            if np.linalg.norm(b - a) > 1e-6
        ]

    @staticmethod
    def from_stick_morphology(
        morphology: RobotMorphology, *, tip_radius_m: float = 0.015
    ) -> ToolFrameSpec:
        """A built-in stick terminates at the TCP, whose approach axis is +Z."""
        if not np.isfinite(tip_radius_m) or tip_radius_m <= 0:
            raise ValueError("tip radius must be positive")
        return ToolFrameSpec(
            morphology.name,
            Transform.identity(),
            tip_radius_m,
            np.array([0.0, 0.0, 1.0]),
        )

    @staticmethod
    def is_axial_stick(spec: ToolFrameSpec) -> bool:
        """TCP yaw leaves both the shaft direction and the contact point unchanged."""
        return bool(
            np.linalg.norm(spec.shaft_axis_tcp[:2]) < 1e-6
            and np.linalg.norm(spec.T_tcp_to_tip.p[:2]) < 1e-6
            and np.linalg.norm(spec.hook_offset_tcp) < 1e-6
        )

    @staticmethod
    def tip_to_tcp(tip_pose: Transform, spec: ToolFrameSpec) -> Transform:
        return tip_pose @ spec.T_tcp_to_tip.inv()

    @staticmethod
    def tcp_to_tip(tcp_pose: Transform, spec: ToolFrameSpec) -> Transform:
        return tcp_pose @ spec.T_tcp_to_tip
