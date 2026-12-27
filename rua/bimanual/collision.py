"""World-frame capsule clearance and synchronized free transits for two arms."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from copy import copy
from dataclasses import replace

import numpy as np

from rua.morphology.kinematics import KinematicChain
from rua.planning.esdf import ESDFBuilder
from rua.planning.planner import _SerialKinematics
from rua.types import OccupancyESDF, RobotMorphology

_Capsule = tuple[np.ndarray, np.ndarray, float]
_Pair = tuple[np.ndarray, np.ndarray]


def _chain(morph: RobotMorphology) -> KinematicChain:
    if not morph.capsules:
        # Use the same link and palm approximations as the single-arm planner.
        morph = replace(morph, capsules=_SerialKinematics._resolve_capsules(morph))
    if any(not np.isfinite(c.radius) or c.radius < 0 for c in morph.capsules):
        raise ValueError("capsule radii must be finite and nonnegative")
    return KinematicChain(morph)


def _at_width(chain: KinematicChain, width_m: float) -> KinematicChain:
    morph = chain.morphology
    rows = morph.metadata.get("hand_capsule_samples")
    if not rows:
        return chain
    gaps = morph.hand.aperture_samples_m
    fingers = [i for i, cap in enumerate(morph.capsules) if cap.link_index >= morph.dof]
    if gaps is None or len(gaps) != len(rows) or any(len(row) != len(fingers) for row in rows):
        raise ValueError("hand capsule samples must match the aperture samples and finger count")
    if not np.isfinite(width_m) or not np.isfinite(gaps).all():
        raise ValueError("jaw widths must be finite")
    order = np.argsort(gaps, kind="stable")
    # Interpolate in measured gap, even for reversed or uneven actuator travel.
    pos = np.interp(width_m, np.asarray(gaps)[order], np.arange(len(rows)))
    lo, hi = int(pos), int(np.ceil(pos))
    t = float(pos - lo)
    caps = list(morph.capsules)
    for i, a, b in zip(fingers, rows[order[lo]], rows[order[hi]]):
        caps[i] = replace(
            caps[i],
            p0=(1 - t) * a.p0 + t * b.p0,
            p1=(1 - t) * a.p1 + t * b.p1,
            radius=(1 - t) * a.radius + t * b.radius,
        )
    # Only the wrist geometry changes. Reuse the arm's kinematic coefficients.
    adjusted = copy(chain)
    adjusted.morphology = replace(morph, capsules=tuple(caps))
    return adjusted


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...i->...", a, b)


def _endpoint_sq(offset: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Squared distance from an endpoint to a finite axis, including a point axis."""
    length_sq = _dot(axis, axis)
    t = np.clip(_dot(offset, axis) / np.where(length_sq > 0, length_sq, 1.0), 0, 1)
    diff = offset - t[..., None] * axis
    return _dot(diff, diff)


def _gap(left: list[_Capsule], right: list[_Capsule]) -> float:
    """Minimum signed surface gap over the Cartesian product of both capsule sets."""
    a, b, lr = map(np.asarray, zip(*left))
    c, d, rr = map(np.asarray, zip(*right))
    u, v = (b - a)[:, None, :], d - c
    w = c - a[:, None, :]

    # For axes a + s*u and c + t*v, the minimum either lies on a boundary
    # of [0,1]^2 or at the common perpendicular. The four boundaries alone
    # cover parallel axes and zero-length capsules.
    sq = np.minimum(
        np.minimum(_endpoint_sq(w, u), _endpoint_sq(w + v, u)),
        np.minimum(_endpoint_sq(-w, v), _endpoint_sq(u - w, v)),
    )
    normal = np.cross(u, v)
    det = _dot(normal, normal)
    # Cross products avoid subtracting nearly equal squared dot products.
    s = _dot(np.cross(w, v), normal)
    t = _dot(np.cross(w, u), normal)
    inside = (s > 0) & (s < det) & (t > 0) & (t < det)
    perp_sq = _dot(w, normal) ** 2 / np.where(inside, det, 1.0)
    sq = np.where(inside, np.minimum(sq, perp_sq), sq)
    return float(np.min(np.sqrt(sq) - (lr[:, None] + rr)))


def _retreats(chain: KinematicChain, start: np.ndarray) -> Iterator[np.ndarray]:
    """Try the calibrated rest pose, then bounded single-joint sidesteps."""
    home = chain.morphology.home_q
    if home is not None:
        yield np.asarray(home, dtype=float).reshape(chain.dof)
    for i, joint in enumerate(chain.morphology.arm_joints):
        travel = 0.12 if joint.joint_type == "prismatic" else 0.5
        for delta in (travel, -travel):
            q = start.copy()
            q[i] = np.clip(q[i] + delta, joint.lower, joint.upper)
            yield q


class DualArmCollisionChecker:
    """Check inter-arm and environment gaps for morphologies in one world frame.

    Explicit link capsules take precedence over the planner's geometric fallback.
    Only the supplied arm geometry is checked. Payloads and collisions internal
    to a single arm require separate checks.
    """

    def __init__(
        self,
        left_morph: RobotMorphology | Sequence[RobotMorphology],
        right_morph: RobotMorphology | None = None,
    ) -> None:
        if right_morph is None:
            if isinstance(left_morph, RobotMorphology) or len(left_morph) != 2:
                raise ValueError("expected two arm morphologies")
            left_morph, right_morph = left_morph
        self.left = _chain(left_morph)
        self.right = _chain(right_morph)

    def at_widths(self, left_width_m: float, right_width_m: float) -> DualArmCollisionChecker:
        """Interpolate calibrated finger capsules at the measured jaw openings.

        Each sample row follows the order of wrist capsules in the morphology.
        Arms without calibration retain their static geometry.
        """
        left = _at_width(self.left, left_width_m)
        right = _at_width(self.right, right_width_m)
        if left is self.left and right is self.right:
            return self
        adjusted = copy(self)
        adjusted.left, adjusted.right = left, right
        return adjusted

    def inter_arm_clearance(self, q_left: np.ndarray, q_right: np.ndarray) -> float:
        """Return the closest cross-arm capsule gap in metres, negative on overlap."""
        return _gap(
            self.left.link_capsules_world(q_left),
            self.right.link_capsules_world(q_right),
        )

    def link_capsules_world(self, q_left: np.ndarray, q_right: np.ndarray) -> list[_Capsule]:
        """Both arms at the encoder sample that accompanied the depth frames."""
        return self.left.link_capsules_world(q_left) + self.right.link_capsules_world(q_right)

    @staticmethod
    def filter_robot_points(points: np.ndarray, capsules: Sequence[_Capsule], *,
                            margin_m: float = 0.045) -> np.ndarray:
        """Remove self returns from an unlabelled cloud, including capsule end caps."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        keep = np.ones(len(points), dtype=bool)
        for a, b, radius in capsules:
            keep &= _endpoint_sq(points - a, b - a) > (radius + margin_m) ** 2
        return points[keep]

    def is_state_safe(
        self,
        q_left: np.ndarray,
        q_right: np.ndarray,
        esdf: OccupancyESDF | None = None,
        min_inter_arm_m: float = 0.015,
        min_env_m: float = 0.005,
    ) -> tuple[bool, float, float]:
        """Return (within joint limits and margins, arm gap, environment gap).

        Both gaps must be positive even for zero margins. Environment clearance
        uses the shared voxel field sampler and is infinite when no field is given.
        """
        left = self.left.link_capsules_world(q_left)
        right = self.right.link_capsules_world(q_right)
        inter = _gap(left, right)
        env = np.inf if esdf is None else ESDFBuilder.capsule_clearance(esdf, left + right)
        safe = inter > 0 and inter >= min_inter_arm_m and env > 0 and env >= min_env_m
        for arm, q in ((self.left, q_left), (self.right, q_right)):
            values = np.asarray(q).reshape(-1)
            safe = safe and np.all((arm.lower <= values) & (values <= arm.upper))
        return bool(safe), inter, float(env)

    def plan_coupled_transit(
        self,
        q_left_start: np.ndarray,
        q_right_start: np.ndarray,
        q_left_goal: np.ndarray,
        q_right_goal: np.ndarray,
        esdf: OccupancyESDF | None = None,
        *,
        max_step_rad: float = 0.04,
        control_hz: float | None = None,
        min_inter_arm_m: float = 0.015,
        min_env_m: float = 0.005,
        allow_retract: bool = True,
    ) -> list[_Pair]:
        """Return checked joint pairs from start through goal, or [] if blocked.

        Try simultaneous motion, then each priority order. If allowed, one arm
        can retreat, wait for the other to pass, and return to its target.
        Set allow_retract=False to keep any arm with identical endpoints still.
        The step cap is per joint (metres for slides). Supplying control_hz also
        applies the joint velocity limits. Clearance is checked at each tick.
        """
        if not np.isfinite(max_step_rad) or max_step_rad <= 0:
            raise ValueError("max_step_rad must be finite and positive")
        if control_hz is not None and (not np.isfinite(control_hz) or control_hz <= 0):
            raise ValueError("control_hz must be finite and positive")

        arms = self.left, self.right
        start = (
            np.array(q_left_start, dtype=float).reshape(self.left.dof),
            np.array(q_right_start, dtype=float).reshape(self.right.dof),
        )
        goal = (
            np.array(q_left_goal, dtype=float).reshape(self.left.dof),
            np.array(q_right_goal, dtype=float).reshape(self.right.dof),
        )

        def safe(pair: _Pair) -> bool:
            return self.is_state_safe(*pair, esdf, min_inter_arm_m, min_env_m)[0]

        if not safe(start) or not safe(goal):
            return []
        steps = []
        for arm in arms:
            bound = np.full(arm.dof, max_step_rad, dtype=float)
            if control_hz is not None:
                speeds = np.array([j.max_velocity for j in arm.morphology.arm_joints])
                bound = np.minimum(bound, speeds / control_hz)
                if not np.all(bound > 0):
                    raise ValueError("joint velocities must be positive")
            steps.append(bound)

        def routes() -> Iterator[tuple[_Pair, ...]]:
            yield (goal,)
            moving = [not np.array_equal(a, b) for a, b in zip(start, goal)]
            if all(moving):
                yield (goal[0], start[1]), goal
                yield (start[0], goal[1]), goal
            if allow_retract:
                for i, arm in enumerate(arms):
                    if not moving[1 - i]:
                        continue
                    for q in _retreats(arm, start[i]):
                        if np.array_equal(q, start[i]) or np.array_equal(q, goal[i]):
                            continue
                        before = (q, start[1]) if i == 0 else (start[0], q)
                        after = (q, goal[1]) if i == 0 else (goal[0], q)
                        if safe(before) and safe(after):
                            yield before, after, goal

        def ticks(route: tuple[_Pair, ...]) -> Iterator[_Pair]:
            prev = start
            for target in route:
                count = max(
                    int(np.ceil(np.max(np.abs(b - a) / step, initial=0.0)))
                    for a, b, step in zip(prev, target, steps)
                )
                for k in range(1, count):
                    fraction = k / count
                    yield (
                        prev[0] + fraction * (target[0] - prev[0]),
                        prev[1] + fraction * (target[1] - prev[1]),
                    )
                if count:
                    yield target
                prev = target

        for route in routes():
            path = [start]
            for pair in ticks(route):
                if not safe(pair):
                    break
                path.append(pair)
            else:
                return path
        return []
