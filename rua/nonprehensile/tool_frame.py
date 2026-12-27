"""Calibrate a rigid virtual tool directly in the grasping TCP frame."""

from __future__ import annotations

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


class ToolFrameAdapter:
    """The tip's +Z follows the shaft. For a hook, +X points along the bend."""

    @staticmethod
    def estimate_from_object(
        tool_obj: PerceivedObject, grasp_tcp_pose: Transform
    ) -> ToolFrameSpec:
        pts = grasp_tcp_pose.inv().apply(tool_obj.points)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) < 3:
            raise ValueError("at least three finite tool points are required")

        # The bend biases a single global PCA. Refit on the proximal shaft,
        # excluding the last quarter by length, independent of sampling density.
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

        # Average only the outer tip band. A centroid of the entire bend would
        # stop around its midpoint. Compare with shaft thickness to reject fat rods.
        far = lateral[distal]
        side = np.linalg.eigh(far.T @ far)[1][:, -1]
        projection = far @ side
        left, right = np.percentile(projection, [1, 99])
        offset = np.zeros(3)
        if right - left > 0.025 and max(-left, right) > 1.5 * radius:
            if -left > right:
                projection = -projection
            band = np.abs(projection - max(-left, right)) <= max(0.001, 0.4 * radius)
            if not band.any():
                band[np.argmin(np.abs(projection - max(-left, right)))] = True
            offset = far[band].mean(axis=0)
            hi = float(along[distal][band].mean())
            reference = offset
        else:
            reference = np.eye(3)[np.argmin(np.abs(axis))]

        y = normalize(np.cross(axis, reference))
        rotation = np.column_stack((np.cross(y, axis), y, axis))
        tip = Transform(center + hi * axis + offset, rotation)
        return ToolFrameSpec(tool_obj.object_id, tip, radius, axis, offset)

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
