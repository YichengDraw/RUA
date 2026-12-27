"""Fit a line or a circular screw to a time-ordered series of measured TCP poses."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from rua.types import ScrewAxisEstimate, Transform, normalize, rodrigues, rot_to_rotvec


def _rms(errors: np.ndarray) -> float:
    return float(np.sqrt(np.sum(errors**2) / len(errors)))


def _circle(xy: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Taubin fit in centred plane coordinates, then minimize radial error."""
    squared = np.sum(xy**2, axis=1)
    scale = 2 * np.sqrt(squared.mean())
    if scale < 1e-10:
        return None
    design = np.column_stack(((squared - squared.mean()) / scale, xy))
    a, b, c = np.linalg.svd(design, full_matrices=False)[2][-1]
    if abs(a) < 1e-8:
        return None
    centre = -0.5 * scale * np.array([b, c]) / a
    for _ in range(3):
        delta = centre - xy
        distances = np.linalg.norm(delta, axis=1)
        if distances.min() < 1e-10:
            return None
        jac = delta / distances[:, None]
        step = np.linalg.lstsq(
            jac - jac.mean(axis=0), distances.mean() - distances, rcond=None
        )[0]
        centre += step
        if np.linalg.norm(step) < 1e-8:
            break
    return centre, float(np.mean(np.linalg.norm(xy - centre, axis=1)))


def _rotating_handle(
    points: np.ndarray, rotations: np.ndarray, spread: float, span: float
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Use rigid handle rotation to constrain the lever, even on a short arc."""
    if spread < 0.035:
        return None
    # A fixed world axis has constant coordinates R_i.T @ axis in the handle.
    change = (rotations - rotations.mean(axis=0)).transpose(0, 2, 1).reshape(-1, 3)
    _, singular, vectors = np.linalg.svd(change, full_matrices=False)
    if singular[1] < 1e-8 or singular[2] > 0.24 * singular[1]:
        return None
    axis = vectors[-1]
    relative = rotations @ rotations[0].T
    # In the transverse plane, fit z_i = centre + lever * exp(i theta_i).
    # Centring both variables eliminates the unknown pivot. This uses all
    # samples and avoids estimating curvature from a sub-millimetre sagitta.
    u = normalize(np.cross(axis, np.eye(3)[np.argmin(abs(axis))]))
    v = np.cross(axis, u)
    basis = u + 1j * v
    phase = (relative @ u) @ basis
    phase /= np.maximum(abs(phase), 1e-12)
    mean_phase = phase.mean()
    phase -= mean_phase
    energy = float(np.vdot(phase, phase).real)
    if energy < 1e-5:
        return None
    lever = np.vdot(phase, points @ basis) / energy
    radius = float(abs(lever))
    if not 0.01 <= radius <= 2.0:
        return None
    offsets = np.real(np.outer(phase * lever, basis.conj()))
    # Residual includes timing: an independent wrist turn is insufficient.
    if _rms(points - offsets) > min(0.24 * span, 0.014):
        return None
    pivot = -np.real(lever * mean_phase * basis.conj())
    radial = points - pivot
    radial -= np.outer(radial @ axis, axis)
    if np.linalg.norm(radial[0]) < 1e-9:
        return None
    rms = _rms(np.column_stack((points @ axis, np.linalg.norm(radial, axis=1) - radius)))
    return axis, pivot, radius, rms


class ScrewAxisIdentifier:
    """Stateless estimator. All axes, positions and directions are in world coordinates."""

    @staticmethod
    def support_centre(points: np.ndarray, up: np.ndarray, handle: np.ndarray) -> np.ndarray | None:
        """Estimate a pedestal axis from the visible lower rim, at grasp height."""
        u = normalize(np.cross(up, np.eye(3)[np.argmin(abs(up))]))
        basis = np.column_stack((u, np.cross(up, u)))
        xy = (points - handle) @ basis
        # Vertical support walls, unlike the top deck, span multiple heights.
        height = points @ up
        xy = xy[height < height.min() + .55 * np.ptp(height)]
        if len(xy) < 10:
            return None
        centre = xy.mean(0)
        fit = _circle(xy - centre)
        if fit is None:
            return None
        offset, radius = fit
        centre += offset
        residual = abs(np.linalg.norm(xy - centre, axis=1) - radius)
        if np.median(residual) > .006 or not .015 < np.linalg.norm(centre) < .35:
            return None
        return handle + basis @ centre

    @staticmethod
    def from_support(poses, pivot, axis, direction):
        """Test the visible pivot against the measured opening chord and its sign."""
        start = poses[0].p
        arm = start - pivot
        radial = arm - (arm @ axis) * axis
        radius = float(np.linalg.norm(radial))
        if radius > .01:
            tangent = normalize(np.cross(axis, radial))
            if tangent @ direction < 0:
                axis, tangent = -axis, -tangent
            offset = np.array([p.p - pivot for p in poses])
            planar = offset - np.outer(offset @ axis, axis)
            radial_error = np.linalg.norm(planar, axis=1) - radius
            rms = _rms(np.column_stack((radial_error, (offset - arm) @ axis)))
            if tangent @ direction > .85 and rms < .004:
                return ScrewAxisEstimate(
                    "revolute", axis, pivot, radius, 1 / (1 + rms / .006), rms,
                    len(poses), tangent,
                )
        return ScrewAxisIdentifier.fit(poses, probe_direction=direction)

    @staticmethod
    def choose_compliant_direction(
        probe_dirs: Sequence[np.ndarray],
        probe_obs_deltas: Sequence[np.ndarray],
        probe_residuals: Sequence[float],
    ) -> tuple[np.ndarray, float]:
        """Return the winning unit probe and its resistance-discounted travel in metres."""
        directions = np.asarray(probe_dirs, dtype=float)
        deltas = np.asarray(probe_obs_deltas, dtype=float)
        resistance = np.asarray(probe_residuals, dtype=float)
        if (
            directions.ndim != 2 or directions.shape[1] != 3 or not len(directions)
            or deltas.shape != directions.shape or resistance.shape != (len(directions),)
            or not all(np.isfinite(x).all() for x in (directions, deltas, resistance))
        ):
            raise ValueError("expected matching finite probe directions, displacements and costs")
        lengths = np.linalg.norm(directions, axis=1)
        if np.any(lengths < 1e-12):
            raise ValueError("probe directions must be nonzero")
        unit = directions / lengths[:, None]
        travel = np.einsum("ij,ij->i", unit, deltas)
        scores = np.maximum(0.0, travel) / (1.0 + np.abs(resistance) / 0.02)
        best = int(np.argmax(scores))
        return unit[best], float(scores[best])

    @staticmethod
    def fit(
        poses: Sequence[Transform],
        *,
        probe_direction: np.ndarray | None = None,
        min_arc_m: float = 0.025,
    ) -> ScrewAxisEstimate:
        """Infer the positive screw from opening motion. Short traces start as lines."""
        if not len(poses) or min_arc_m < 0 or not np.isfinite(min_arc_m):
            raise ValueError("expected poses and a finite nonnegative minimum arc")
        p = np.stack([pose.p for pose in poses])
        rotations = np.stack([pose.R for pose in poses])
        centre = p.mean(axis=0)
        x = p - centre
        _, singular, vectors = np.linalg.svd(x, full_matrices=False)
        chord = p[-1] - p[0]
        span = float(np.max(np.linalg.norm(p - p[0], axis=1)))
        hint = normalize(probe_direction) if probe_direction is not None else None
        if span < 1e-9 and hint is None:
            raise ValueError("a stationary trace needs a probe direction")
        line = vectors[0]
        if span < max(min_arc_m, 1e-9) and hint is not None:
            line = hint
        if line @ chord < 0:
            line = -line
        rms_prism = _rms(x - np.outer(x @ line, line))
        spread = max(np.linalg.norm(rot_to_rotvec(rotations[0].T @ r)) for r in rotations)
        circle = None
        if len(p) >= 3 and span >= min_arc_m:
            circle = _rotating_handle(x, rotations, spread, span)
            if len(p) >= 4 and singular[1] > 1e-9:
                xy = x @ vectors[:2].T
                fit = _circle(xy)
                if fit is not None:
                    c, radius = fit
                    radial = np.linalg.norm(xy - c, axis=1) - radius
                    rms_rev = _rms(np.column_stack((x @ vectors[2], radial)))
                    # A free 3D circle spends two more parameters than a line,
                    # leaving 2N-6 residual coordinates. Use the corresponding
                    # F-test ratio as a small-sample penalty for fitting noise.
                    gain = min(0.85, 0.001 ** (1 / (2 * len(p) - 6)))
                    # Without wrist rotation, reject shallow-sag noise circles
                    # caused by small arm droop along a straight drawer rail.
                    shallow_sag = spread < 0.035 and rms_rev > 5e-5 and (
                        radius > 0.85 or rms_prism < 0.0015 or span / radius < 0.25
                    )
                    if (
                        not shallow_sag
                        and 0.01 <= radius <= 2.0 and (rms_prism > .00035 or rms_rev < .00001)
                        and rms_rev < gain * rms_prism
                        and (circle is None or (
                            len(p) >= 8 and circle[3] > max(.00005, 2 * rms_rev)
                        ))
                    ):
                        circle = vectors[2], c @ vectors[:2], radius, rms_rev
        if circle is None:
            evidence = min(1.0, span / max(min_arc_m, 1e-9))
            confidence = evidence / (1.0 + rms_prism / 0.006)
            return ScrewAxisEstimate(
                "prismatic", line, p[0], 0.0, confidence, rms_prism, len(p), line
            )

        axis, offset, radius, rms_rev = circle
        pivot = centre + offset
        arms = p - pivot
        arms -= np.outer(arms @ axis, axis)
        turns = np.arctan2(
            np.cross(arms[:-1], arms[1:]) @ axis,
            np.einsum("ij,ij->i", arms[:-1], arms[1:]),
        )
        if turns.sum() < 0:
            axis = -axis
        tangent = normalize(np.cross(axis, arms[0]))
        confidence = 1.0 / (1.0 + rms_rev / 0.006)
        return ScrewAxisEstimate(
            "revolute", axis, pivot, radius, confidence, rms_rev, len(p), tangent
        )

    @staticmethod
    def tangent_at(est: ScrewAxisEstimate, pose: Transform) -> np.ndarray:
        """Unit tangent for increasing displacement at the measured pose."""
        if est.joint_type == "prismatic":
            return est.axis.copy()
        return normalize(np.cross(est.axis, pose.p - est.pivot))

    @staticmethod
    def advance_pose(est: ScrewAxisEstimate, pose: Transform, ds_m: float) -> Transform:
        """Advance the rigid grasp by signed arc length in metres."""
        if est.joint_type == "prismatic":
            return Transform(pose.p + ds_m * est.axis, pose.R)
        if est.radius_m <= 0:
            raise ValueError("a revolute estimate needs a positive radius")
        rotation = rodrigues(est.axis, ds_m / est.radius_m)
        return Transform(est.pivot + rotation @ (pose.p - est.pivot), rotation @ pose.R)

    @staticmethod
    def measured_displacement(
        est: ScrewAxisEstimate, start_pose: Transform, current_pose: Transform
    ) -> float:
        """Signed travel in metres or principal angle in radians about a hinge."""
        if est.joint_type == "prismatic":
            return float(est.axis @ (current_pose.p - start_pose.p))
        a, b = np.cross(est.axis, [start_pose.p - est.pivot, current_pose.p - est.pivot])
        return float(np.arctan2(est.axis @ np.cross(a, b), a @ b))
