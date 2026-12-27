"""Sensor-driven transfer, rigid transport and stabilized insertion.

The HAL packs [left arm, left hand, right arm, right hand] in encoder order.
The controller owns the last *command* to each joint. In particular, holding
a loaded arm at its measured position each tick would unload its grip or press.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import product
from math import ceil
from time import perf_counter
from typing import Any

import numpy as np

from rua.hal.contract import RobotCapabilities, RobotHAL, RobotObservation
from rua.mating import CompliantMatingController, estimate_socket_entry_from_cloud
from rua.mating.controller import STANDOFF_M
from rua.morphology.kinematics import KinematicChain
from rua.planning.esdf import ESDFBuilder
from rua.types import PerceivedObject, RobotMorphology, Transform, normalize, rodrigues, rot_to_rotvec

from .collision import DualArmCollisionChecker

_X, _Y, _UP = np.eye(3)
_DOWN = -_UP
_SIDES = ("left", "right")
_SELF_MARGIN_M = 0.045
_TRANSIT_GAP_M = 0.015
_INSERT_GAP_M = 0.0005
_WORKSPACE_BOUNDS = (np.array([0.16, -np.inf, -np.inf]), np.full(3, np.inf))


@dataclass
class BimanualTrace:
    """Controller evidence. Final object pose and contact scoring belong to the caller."""

    mode: str
    enable_bimanual: bool
    success: bool = False
    reason: str = ""
    steps: int = 0
    total_s: float = 0.0
    min_inter_arm_clearance_m: float | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


class _Stopped(Exception):
    """An expected motion or sensing failure."""


def _hand_sweep(morph: RobotMorphology) -> tuple[np.ndarray, np.ndarray]:
    """Order whole encoder rows by measured opening, regardless of drive polarity."""
    samples = np.asarray(morph.metadata["hand_q_samples"])
    gaps = np.asarray(morph.hand.aperture_samples_m)
    order = np.argsort(gaps, kind="stable")
    return samples[order], gaps[order]


def _finger_command(morph: RobotMorphology, width: float) -> np.ndarray:
    """Convert a metric aperture to encoder positions, including passive fingers."""
    hand = morph.hand
    width = float(np.clip(width, hand.min_aperture_m, hand.max_aperture_m))
    if "hand_q_samples" in morph.metadata and hand.aperture_samples_m is not None:
        samples, gaps = _hand_sweep(morph)
        return np.array([np.interp(width, gaps, column) for column in samples.T])
    if hand.open_ctrl.size:
        return hand.command_for_width(width)
    return np.array([width])


def _frame(approach, closing) -> np.ndarray:
    z = normalize(approach)
    x = normalize(np.cross(closing, z))
    return np.column_stack((x, np.cross(z, x), z))


def _square_axis(points: np.ndarray, *, trim: float = 0.01) -> np.ndarray:
    """Closest face normal to +X. Square parts have no reliable PCA yaw."""
    angles = np.deg2rad(np.arange(-45, 45))
    axes = np.array([np.cos(angles), np.sin(angles)])
    both = np.column_stack((axes, np.stack((-axes[1], axes[0]))))
    lo, hi = np.quantile(points[:, :2] @ both, [trim, 1.0 - trim], axis=0)
    a, b = np.split(hi - lo, 2)
    return np.r_[axes[:, np.argmin(a * b)], 0.]


def _rim_axes(edge: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resolve the square's four equivalent markings in the measured rim plane."""
    side = normalize(np.cross(axis, edge))
    other = np.cross(side, axis)
    rim_y = max((side, other), key=lambda v: abs(v[1]))
    if rim_y[1] < 0:
        rim_y = -rim_y
    return normalize(np.cross(rim_y, axis)), rim_y


def _box(obj: PerceivedObject, table: float, jaw: np.ndarray):
    """Infer a supported part from its visible faces and the measured table."""
    basis = np.column_stack((jaw, np.cross(_UP, jaw), _UP))
    lo, hi = np.quantile(obj.points @ basis, [0.025, 0.975], axis=0)
    lo[2] = table
    # A high quantile of a flat surface is biased up by depth noise. Use the
    # centre of its upper band to keep the fingers below the top of the part.
    top = obj.points[:, 2]
    hi[2] = np.median(top[top >= hi[2] - 0.014])
    if np.any(hi <= lo):
        raise _Stopped("degenerate_object")
    return basis @ ((lo + hi) / 2), hi - lo


def _joint_margin(chain: KinematicChain, q: np.ndarray) -> float:
    """Minimum normalized distance from any joint limit in [0, 0.5]."""
    span = np.maximum(chain.upper - chain.lower, 1e-6)
    return float(np.min(np.minimum(q - chain.lower, chain.upper - q) / span))


def _carry_touchdown_margin(lower_tilt: float, half_height_m: float, dual: bool, has_esdf: bool) -> float:
    """Clearance above table at release so tilted bars settle flat without prying."""
    if not (dual and has_esdf):
        return 0.002
    theta = abs(float(np.arctan(lower_tilt)))
    corner_extra = max(0.0, half_height_m * (np.cos(theta) + np.sin(theta) - 1.0))
    return 0.016 + corner_extra + (0.014 if abs(lower_tilt) > 0.25 else 0.0)


def _bar(obj: PerceivedObject, table: float):
    points = obj.points
    centered = points - points.mean(axis=0)
    axis = np.linalg.eigh(centered.T @ centered)[1][:, -1]
    # Remove depth noise normal to the supporting surface and assign +Y to arm 0.
    axis = normalize(np.r_[axis[:2], 0.])
    if axis[1] < 0:
        axis = -axis
    jaw = np.cross(axis, _UP)
    center, size = _box(obj, table, jaw)
    lo, hi = np.quantile(points @ axis, [0.002, 0.998])
    center += ((lo + hi) / 2 - center @ axis) * axis
    return center, axis, float(hi - lo), float(size[0])


class BimanualCoordinator:
    """Compose two independent arm descriptions in a common world frame."""

    def __init__(
        self, morphologies: Sequence[RobotMorphology], *, perceiver=None,
        max_step_rad: float = 0.10, min_inter_arm_m: float = 0.003,
        enable_bimanual: bool = True,
    ):
        if len(morphologies) != 2 or any(m.dof == 0 for m in morphologies):
            raise ValueError("expected [left_morph, right_morph] with two articulated arms")
        if not np.isfinite([max_step_rad, min_inter_arm_m]).all() or max_step_rad <= 0 or min_inter_arm_m < 0:
            raise ValueError("invalid joint step or inter-arm margin")
        self.morphologies = tuple(morphologies)
        self.checker = DualArmCollisionChecker(self.morphologies)
        self.chains: tuple[KinematicChain, KinematicChain] = self.checker.left, self.checker.right
        self.perceiver = perceiver
        self.max_step_rad = max_step_rad
        self.min_inter_arm_m = min_inter_arm_m
        self.enable_bimanual = enable_bimanual
        self.arm_slices, self.hand_slices = [], []
        offset = 0
        for morph in self.morphologies:
            self.arm_slices.append(slice(offset, offset + morph.dof))
            offset += morph.dof
            hand = morph.hand
            n = len(hand.hand_joint_indices) or len(hand.open_ctrl) or 1
            if _finger_command(morph, hand.max_aperture_m).size != n:
                raise ValueError("coupled fingers require calibrated hand_q_samples")
            self.hand_slices.append(slice(offset, offset + n))
            offset += n
        self.dof = offset

    def arm_positions(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Extract both arm vectors from a compact action or observation."""
        q = np.asarray(q)
        if q.shape != (self.dof,):
            raise ValueError(f"expected {self.dof} joint positions, got {q.shape}")
        return q[self.arm_slices[0]], q[self.arm_slices[1]]

    def pack_action(self, q_left, q_right, widths_m) -> np.ndarray:
        action = np.empty(self.dof)
        for i, arm in enumerate((q_left, q_right)):
            action[self.arm_slices[i]] = np.asarray(arm).reshape(self.morphologies[i].dof)
            action[self.hand_slices[i]] = _finger_command(self.morphologies[i], widths_m[i])
        return action

    def _run(self, hal, mode, enabled, max_steps, *args):
        started = perf_counter()
        trace = BimanualTrace(mode, bool(enabled and self.enable_bimanual))
        try:
            episode = _Episode(self, hal, trace, max_steps)
            getattr(episode, mode)(*args)
            trace.success, trace.reason = True, "completed"
        except (_Stopped, np.linalg.LinAlgError) as exc:
            trace.reason = str(exc)
        trace.total_s = perf_counter() - started
        return trace

    def handoff(self, hal: RobotHAL, object_query="red", target_xy=(0.50, -0.40),
                enable_handoff=True, max_steps=500, *, enable_bimanual=True) -> BimanualTrace:
        """Transfer a cube through a shared grasp, or try a direct right-arm pick."""
        return self._run(hal, "handoff", enable_handoff and enable_bimanual,
                         max_steps, object_query, target_xy)

    def dual_carry(self, hal: RobotHAL, object_query="blue", target_xy=(0.64, 0.0),
                   enable_dual=True, max_steps=500, *, enable_bimanual=True) -> BimanualTrace:
        """Translate a bar at constant grasp separation, or carry from its midpoint."""
        return self._run(hal, "dual_carry", enable_dual and enable_bimanual,
                         max_steps, object_query, target_xy)

    def stabilize_and_mate(self, hal: RobotHAL, peg_query="red", socket_query="dark",
                           enable_stabilize=True, max_steps=600, *, enable_bimanual=True) -> BimanualTrace:
        """Run the same guarded insertion with or without left-hand preload."""
        return self._run(hal, "stabilize_and_mate", enable_stabilize and enable_bimanual,
                         max_steps, peg_query, socket_query)


class _Episode:
    """One finite-budget execution. All motion, including insertion, passes through tick."""

    def __init__(self, owner: BimanualCoordinator, hal: RobotHAL, trace: BimanualTrace, max_steps: int):
        self.owner, self.hal, self.trace, self.max_steps = owner, hal, trace, max_steps
        self.morphs, self.chains = owner.morphologies, owner.chains
        self.arms, self.hands = owner.arm_slices, owner.hand_slices
        self.min_inter_arm_m = max(owner.min_inter_arm_m, _TRANSIT_GAP_M)
        self.obs = hal.observe()
        self.cmd = self.obs.q.astype(float, copy=True)
        self.limits = [np.minimum(owner.max_step_rad, np.array([j.max_velocity for j in m.arm_joints])
                                  / self.obs.control_hz) for m in self.morphs]
        self.esdf = None
        self.held: dict[int, float] = {}
        self._check(self.obs.q, measured=True)
        self.local = [m.hand.tcp_at(self.widths[i]) for i, m in enumerate(self.morphs)]
        if owner.perceiver is None:
            from rua.perception import ScenePerceiver

            # The normal single-arm 35 cm graspability cutoff discards a long bar.
            owner.perceiver = ScenePerceiver(max_graspable_extent_m=0.55)
        self.perceiver = owner.perceiver
        self.view_capsules = self.checker.link_capsules_world(*owner.arm_positions(self.obs.q))
        self.scene = self._perceive(self.view_capsules)
        self.table = self.scene.table_z_m
        trace.metrics.update(table_z_m=self.table, perceived_objects=len(self.scene.objects))
        self.event("perceived")

    def _perceive(self, capsules):
        # ScenePerceiver crops and masks before fitting the table. Its shared
        # mask already adds 25 mm. Keep the physical collision radii unchanged.
        mask = [(a, b, r + _SELF_MARGIN_M - 0.025) for a, b, r in capsules]
        return self.perceiver.perceive(
            self.obs, capsules_world=mask, workspace_bounds=_WORKSPACE_BOUNDS,
        )

    @property
    def widths(self):
        w = self.obs.gripper_width_m
        if w is None or len(w) != 2:
            raise _Stopped("missing_jaw_feedback")
        return w

    @property
    def checker(self):
        return self.owner.checker.at_widths(*self.widths)

    def event(self, name):
        self.trace.events.append(dict(event=name, step=self.trace.steps, widths_m=self.widths.tolist()))

    def resolve(self, query, exclude=None):
        objects = tuple(o for o in self.scene.objects if o.object_id != exclude)
        if not objects:
            raise _Stopped(f"object_not_found: {query}")
        for obj in objects:
            if obj.object_id == query:
                return obj
        try:
            obj = self.perceiver.resolve_query(replace(self.scene, objects=objects), query)
        except LookupError as exc:
            raise _Stopped(f"object_not_found: {query}") from exc
        color = query.strip().casefold()
        if color == "dark" and np.mean(obj.mean_rgb) > 150:
            raise _Stopped(f"object_not_found: {query}")
        if color in {"red", "blue"} and obj.color_name != color:
            i = 0 if color == "red" else 2
            if obj.mean_rgb[i] <= 1.2 * max(np.delete(obj.mean_rgb, i)):
                raise _Stopped(f"object_not_found: {query}")
        return obj

    def obstacles(self, *contacts):
        excluded = {o.object_id for o in contacts}
        chunks = [self.scene.obstacle_points]
        chunks.extend(o.points for o in self.scene.objects if o.object_id not in excluded)
        points = np.vstack(chunks)
        # Include real dividers and other parts. Custom perceivers may return
        # raw obstacle clouds, so use the capsules from the same camera frame.
        points = points[(points[:, 0] >= 0.18) & (points[:, 2] > self.table + 0.030)]
        if self.trace.mode == "dual_carry":
            # Bar returns may be split across clusters. Measure distance to
            # the observed box so the divider remains in the distance field.
            for bar in contacts:
                nearest = np.clip(points, bar.bbox_min, bar.bbox_max)
                points = points[np.linalg.norm(points - nearest, axis=1) > 0.035]
        if len(points):
            points = self.owner.checker.filter_robot_points(points, self.view_capsules, margin_m=_SELF_MARGIN_M)
        self.esdf = ESDFBuilder.build(points, voxel_size=0.010) if len(points) else None
        self.trace.metrics["obstacle_points"] = len(points)
        if self.esdf is not None:
            _, _, env = self.checker.is_state_safe(*self.owner.arm_positions(self.obs.q), self.esdf)
            self.trace.metrics["initial_env_clearance_m"] = env

    def _check(self, q, *, measured=False, widths=None):
        checker = self.checker if widths is None else self.owner.checker.at_widths(*widths)
        ok, gap, env = checker.is_state_safe(
            *self.owner.arm_positions(q), self.esdf, min_inter_arm_m=self.min_inter_arm_m,
        )
        if measured:
            old = self.trace.min_inter_arm_clearance_m
            self.trace.min_inter_arm_clearance_m = gap if old is None else min(old, gap)
        if not ok:
            if gap <= 0 or gap < self.min_inter_arm_m:
                raise _Stopped("inter_arm_clearance")
            raise _Stopped("environment_clearance" if env < 0.005 else "joint_limit")

    def tick(self, joints=None, widths=None):
        if self.trace.steps >= self.max_steps:
            raise _Stopped("max_steps")
        for i, q in (joints or {}).items():
            self.cmd[self.arms[i]] = q
        for i, width in (widths or {}).items():
            self.cmd[self.hands[i]] = _finger_command(self.morphs[i], width)
        self._check(self.cmd)
        if widths and any(width > self.widths[i] for i, width in widths.items()):
            # An opening jaw can enter the other hand's envelope within a
            # single control tick. For gripping, retain the actual loaded gap.
            opened = self.widths.copy()
            for i, width in widths.items():
                opened[i] = max(opened[i], width)
            self._check(self.cmd, widths=opened)
        self.obs = self.hal.step(self.cmd.copy(), mode="joint_pos")
        self.trace.steps += 1
        self._check(self.obs.q, measured=True)
        for i, grip in self.held.items():
            hand = self.morphs[i].hand
            if not max(hand.min_aperture_m + 0.002, grip * 0.65) < self.widths[i] < min(
                hand.max_aperture_m - 0.001, grip + 0.010
            ):
                raise _Stopped(f"{_SIDES[i]}_lost_grasp")

    def hold(self, ticks=3):
        for _ in range(ticks):
            self.tick()

    def pose(self, i, *, measured=False):
        q = (self.obs.q if measured else self.cmd)[self.arms[i]]
        return self.chains[i].forward_kinematics(q, tcp_local=self.local[i])[0]

    def solve(self, i, pose, *, transit=False):
        q, _, _, ok = self.chains[i].inverse_kinematics(
            pose, self.cmd[self.arms[i]], tcp_local=self.local[i],
            pos_tol=1e-7, rot_tol=1e-6, damping=0.003, max_iters=60,
            restarts=3 if transit else 0,
        )
        if not ok:
            # Stay on the continuous joint branch (no random restarts during
            # Cartesian moves) with tighter damping and extra iterations.
            q, _, _, ok = self.chains[i].inverse_kinematics(
                pose, self.cmd[self.arms[i]], tcp_local=self.local[i],
                pos_tol=8e-7, rot_tol=2e-5, damping=0.001, max_iters=140,
                restarts=3 if transit else 0,
            )
        if not ok:
            # Near internal wrist singularities, stronger damping glides through
            # without oscillating or jumping branches.
            q, _, _, ok = self.chains[i].inverse_kinematics(
                pose, self.cmd[self.arms[i]], tcp_local=self.local[i],
                pos_tol=8e-7, rot_tol=2e-5, damping=0.02, max_iters=200,
                restarts=3 if transit else 0,
            )
        if not ok:
            raise _Stopped(f"{_SIDES[i]}_ik_unreachable")
        return q

    def approach(self, poses: dict[int, Transform], preferred_q: dict[int, np.ndarray] | None = None):
        """Choose a reachable jaw symmetry and a checked route to the pregrasp."""
        start = self.owner.arm_positions(self.cmd)
        options = []
        for i, pose in poses.items():
            ch = self.chains[i]
            q_mid = 0.5 * (ch.lower + ch.upper)
            choices = []
            if preferred_q and i in preferred_q:
                for sign in (1, -1):
                    candidate = Transform(pose.p, pose.R @ np.diag([sign, sign, 1]))
                    q, _, _, ok = ch.inverse_kinematics(
                        candidate, preferred_q[i], tcp_local=self.local[i],
                        pos_tol=1e-7, rot_tol=1e-6, damping=0.003, max_iters=60, restarts=0,
                    )
                    if ok:
                        choices.append(((0, float(np.linalg.norm(q - preferred_q[i]))), q, candidate))
            for sign in (1, -1):
                candidate = Transform(pose.p, pose.R @ np.diag([sign, sign, 1]))
                for seed_q, restarts in ((q_mid, 0), (start[i], 0), (start[i], 3)):
                    q, _, _, ok = ch.inverse_kinematics(
                        candidate, seed_q, tcp_local=self.local[i],
                        pos_tol=1e-7, rot_tol=1e-6, damping=0.003, max_iters=60, restarts=restarts,
                    )
                    if ok:
                        choices.append(
                            ((1, -_joint_margin(ch, q), float(np.linalg.norm(q - start[i]))), q, candidate)
                        )
            if not choices:
                raise _Stopped(f"{_SIDES[i]}_ik_unreachable")
            choices.sort(key=lambda x: x[0])
            uniq = []
            for item in choices:
                if not any(np.linalg.norm(item[1] - u[1]) < 0.05 for u in uniq):
                    uniq.append(item)
            options.append(uniq)
        for choices in product(*options):
            goal = list(start)
            for i, (_, q, _) in zip(poses, choices):
                goal[i] = q
            path = self.checker.plan_coupled_transit(
                *start, *goal, esdf=self.esdf, min_inter_arm_m=self.min_inter_arm_m,
                max_step_rad=self.owner.max_step_rad, control_hz=self.obs.control_hz,
                allow_retract=True,
            )
            if not path and self.esdf is not None and self.checker.is_state_safe(
                *goal, self.esdf, min_inter_arm_m=self.min_inter_arm_m
            )[0]:
                # Joint-space interpolation to a low pregrasp near a tabletop
                # obstacle can dip into the ESDF right before arrival. Route
                # via an elevated hover on the same continuous IK branch.
                for dz in (0.12, 0.18):
                    mid = list(start)
                    ok_mid = True
                    for i, (_, q, cand) in zip(poses, choices):
                        qh, _, _, ok = self.chains[i].inverse_kinematics(
                            Transform(cand.p + dz * _UP, cand.R), q,
                            tcp_local=self.local[i], pos_tol=1e-6, rot_tol=1e-5,
                            damping=0.003, max_iters=60, restarts=0,
                        )
                        if not ok:
                            ok_mid = False
                            break
                        mid[i] = qh
                    if not ok_mid:
                        continue
                    leg1 = self.checker.plan_coupled_transit(
                        *start, *mid, esdf=self.esdf, min_inter_arm_m=self.min_inter_arm_m,
                        max_step_rad=self.owner.max_step_rad, control_hz=self.obs.control_hz,
                        allow_retract=True,
                    )
                    if not leg1:
                        continue
                    leg2 = self.checker.plan_coupled_transit(
                        *mid, *goal, esdf=self.esdf, min_inter_arm_m=self.min_inter_arm_m,
                        max_step_rad=self.owner.max_step_rad, control_hz=self.obs.control_hz,
                        allow_retract=True,
                    )
                    if leg2:
                        path = leg1 + leg2[1:]
                        break
            if path:
                for pair in path[1:]:
                    self.tick({i: pair[i] for i in poses})
                self.hold()
                return {i: item[2] for i, item in zip(poses, choices)}
        raise _Stopped("transit_blocked")

    def line(self, goals: dict[int, Transform], *, spacing=0.008, rigid=False, retract=False):
        """Advance all wrists at one common fraction, subdividing before rate limits.

        In a rigid move both IK targets are generated from the same translation.
        Joint interpolation or independent rate limiting could stretch the grasp.
        """
        starts = {i: self.pose(i) for i in goals}
        bounds = {}
        if retract:
            # A free wrist can give up a few milliradians of exact IK to
            # leave room for servo overshoot. Encoder limits stay strict.
            for i in goals:
                chain = self.chains[i]
                inset = np.array([0.0005 if j.joint_type == "prismatic" else 0.005
                                  for j in self.morphs[i].arm_joints])
                inset = np.minimum(inset, 0.25 * (chain.upper - chain.lower))
                bounds[i] = chain.lower + inset, chain.upper - inset
        dp = {i: goals[i].p - pose.p for i, pose in starts.items()}
        rot = {i: rot_to_rotvec(goals[i].R @ pose.R.T) for i, pose in starts.items()}
        if rigid:
            if not np.allclose(dp[0], dp[1], atol=1e-8) or max(map(np.linalg.norm, rot.values())) > 1e-6:
                raise ValueError("rigid carry requires one translation and fixed wrist rotations")
            dp[1] = dp[0]
        count = max(1, ceil(max(np.linalg.norm(v) for v in dp.values()) / spacing),
                    ceil(max(np.linalg.norm(v) for v in rot.values()) / 0.055))
        fraction = 0.
        while fraction < 1 - 1e-10:
            step = min(1 - fraction, 1. / count)
            while True:
                joints = {}
                for i, start in starts.items():
                    angle = np.linalg.norm(rot[i])
                    t = fraction + step
                    R = start.R if angle < 1e-9 or rigid else rodrigues(rot[i], t * angle) @ start.R
                    joints[i] = self.solve(i, Transform(start.p + t * dp[i], R))
                    if retract:
                        joints[i] = np.clip(joints[i], *bounds[i])
                scale = max(np.max(np.abs(q - self.cmd[self.arms[i]]) / self.limits[i])
                            for i, q in joints.items())
                if scale <= 1 + 1e-7:
                    break
                step *= 0.95 / scale
                if step < 1e-6:
                    raise _Stopped("joint_rate_limit")
            if rigid:
                error = self.closure_error(joints, "max_relative_drift_m")
                if error >= 1e-6:
                    raise _Stopped("closed_chain_ik_error")
            self.tick(joints)
            fraction += step
            if rigid:
                self.track_grasp()
        self.hold()

    def shift(self, arms, delta, *, spacing=0.008, rigid=False, retract=False):
        goals = {}
        for i in arms:
            start = self.pose(i)
            goals[i] = Transform(start.p + delta, start.R)
        self.line(goals, spacing=spacing, rigid=rigid, retract=retract)

    def closure_error(self, joints, key):
        left, right = (self.chains[i].forward_kinematics(joints[i], tcp_local=self.local[i])[0]
                       for i in (0, 1))
        error = float(np.linalg.norm(right.p - left.p - self.separation))
        metrics = self.trace.metrics
        metrics[key] = max(metrics.get(key, 0.), error)
        return error

    def track_grasp(self):
        """Let a lagging arm catch up before advancing the shared setpoint."""
        for attempt in range(3):
            joints = self.owner.arm_positions(self.obs.q)
            if self.closure_error(joints, "max_tracking_drift_m") <= 0.004:
                return
            if attempt < 2:
                self.tick()
        raise _Stopped("closed_chain_tracking_error")

    def grasp(self, points, approach, jaw, width, preferred_q: dict[int, np.ndarray] | None = None):
        """Pre-open away from the part, approach, and verify opposed jaws together."""
        opened, pre = {}, {}
        for i, point in points.items():
            hand = self.morphs[i].hand
            if not hand.min_aperture_m + 0.002 < width < hand.max_aperture_m:
                raise _Stopped(f"{_SIDES[i]}_aperture_mismatch")
            self.local[i] = hand.tcp_at(width)
            opened[i] = min(hand.max_aperture_m, width + 0.025)
            pre[i] = Transform(point - 0.100 * approach, _frame(approach, jaw))
        self.tick(widths=opened)
        self.hold(2)
        chosen = self.approach(pre, preferred_q=preferred_q)
        if self.trace.mode == "handoff" and 0 in self.held:
            # Only the final approach to the donor and its withdrawal need
            # the close-range margin for two pairs of jaws on one cube.
            self.min_inter_arm_m = self.owner.min_inter_arm_m
        self.line({i: Transform(p, chosen[i].R) for i, p in points.items()}, spacing=0.006)
        initial = self.widths.copy()
        closed = {i: self.morphs[i].hand.min_aperture_m for i in points}
        history = []
        for _ in range(24):
            self.tick(widths=closed)
            history.append(self.widths)
            if len(history) < 5:
                continue
            if all(
                max(closed[i] + 0.002, 0.60 * width) < self.widths[i] < min(initial[i] - 0.001, width + 0.010)
                and np.ptp(np.asarray(history[-4:])[:, i]) <= 0.0006 for i in points
            ):
                for i in points:
                    self.held[i] = float(self.widths[i])
                    self.local[i] = self.morphs[i].hand.tcp_at(self.held[i])
                    self.event(f"{_SIDES[i]}_grip_stable")
                return
        raise _Stopped("grasp_unconfirmed")

    def release(self, arms):
        start = self.widths.copy()
        targets = {i: self.morphs[i].hand.max_aperture_m for i in arms}
        for i in arms:
            self.held.pop(i, None)  # A downward stabilizing press holds no part.
        for t in np.linspace(0.2, 1., 5):
            self.tick(widths={i: start[i] + t * (w - start[i]) for i, w in targets.items()})
        self.hold()
        for i in arms:
            if self.widths[i] < start[i] + 0.5 * (targets[i] - start[i]):
                raise _Stopped(f"{_SIDES[i]}_release_stalled")
            self.event(f"{_SIDES[i]}_released")

    def handoff(self, query, target):
        obj = self.resolve(query)
        self.obstacles(obj)
        jaw = _square_axis(obj.points)
        center, size = _box(obj, self.table, jaw)
        first = 0 if self.trace.enable_bimanual else 1
        # Leave the opposite half of the cube exposed beyond each palm.
        offset = 0.22 * size[2]
        self.grasp({first: center + offset * _UP}, _DOWN, jaw, size[0])
        self.shift([first], (self.table + 0.24 - center[2]) * _UP)
        if self.trace.enable_bimanual:
            meeting = np.array([0.50, 0., self.table + 0.24])
            sign = np.sign(self.pose(0).R[:, 1] @ jaw)
            # Turn the donor toward -Y. The other two side faces now point
            # up and down, allowing the receiver to close along world Z.
            self.line({0: Transform(meeting + offset * _Y, _frame(-_Y, sign * _X))})
            donor = self.pose(0, measured=True)
            cube = donor.p + offset * donor.R[:, 2]
            self.trace.metrics["exchange_center_m"] = cube.tolist()
            self.event("exchange_ready")
            self.grasp({1: cube - offset * _Y}, _Y, _UP, size[1])
            self.hold(4)  # Keep both grip monitors active for another 200 ms.
            self.event("shared_grasp")
            self.release([0])
            self.shift([0], 0.14 * _Y, retract=True)
            self.min_inter_arm_m = max(self.owner.min_inter_arm_m, _TRANSIT_GAP_M)
            self.event("left_retreated")
            wrist = rodrigues(_X, -np.pi / 2) @ self.pose(1).R
        else:
            wrist = self.pose(1).R
        # Preserve the gap established at grasp until the object is supported.
        self.line({1: Transform(np.r_[target, self.table + 0.24 + offset], wrist)})
        self.line({1: Transform(np.r_[target, center[2] + offset + 0.003], wrist)}, spacing=0.005)
        self.release([1])
        self.shift([1], 0.10 * _UP, retract=True)
        self.event("right_retreated")

    def _choose_carry_approach(self, points, axis, center, target, width, dual):
        """Select lowest height, pickup/place wrist pitches, and verified IK branch."""
        jaw = np.cross(axis, _UP)
        shift_xy = np.r_[np.asarray(target) - center[:2], 0.]
        heights = (0.175,) if self.esdf is None else (0.195, 0.205, 0.215, 0.225)
        pick_tilts = (0.0,) if self.esdf is None else (0.0, 0.05, 0.15, 0.30, 0.40, 0.45, 0.52, 0.58)
        place_tilts = (0.0,) if self.esdf is None else (0.0, -0.06, -0.12, -0.30, -0.40, -0.45, -0.52, -0.58)
        carry_checker = self.owner.checker.at_widths(width, width)
        open_w = min(self.morphs[0].hand.max_aperture_m, width + 0.025)
        open_checker = self.owner.checker.at_widths(open_w, open_w)
        max_checker = self.owner.checker.at_widths(
            self.morphs[0].hand.max_aperture_m, self.morphs[1].hand.max_aperture_m,
        )
        half_h = max(0.01, float(center[2] - self.table))
        best = (0.0, 0.0, self.table + 0.175 - center[2], None)
        for tilt in pick_tilts:
            approach = normalize(_DOWN + tilt * _X)
            R = _frame(approach, jaw)
            qs = {}
            ok_init = True
            for i, p in points.items():
                ch = self.chains[i]
                q_mid = 0.5 * (ch.lower + ch.upper)
                cands = []
                for sq in (q_mid, self.cmd[self.arms[i]]):
                    q, _, _, solved = ch.inverse_kinematics(
                        Transform(p, R), sq, tcp_local=self.local[i],
                        pos_tol=1e-7, rot_tol=1e-6, damping=0.003, max_iters=60, restarts=0,
                    )
                    if solved:
                        cands.append((_joint_margin(ch, q), q))
                if not cands:
                    ok_init = False
                    break
                qs[i] = max(cands, key=lambda x: x[0])[1]
            if not ok_init:
                continue
            q_init = list(self.owner.arm_positions(self.cmd))
            for i, q in qs.items():
                q_init[i] = q
            if not open_checker.is_state_safe(q_init[0], q_init[1], self.esdf,
                                              min_inter_arm_m=self.min_inter_arm_m)[0]:
                continue
            if not carry_checker.is_state_safe(q_init[0], q_init[1], self.esdf,
                                               min_inter_arm_m=self.min_inter_arm_m)[0]:
                continue
            for carry_z in heights:
                rise = self.table + carry_z - center[2]
                shift_up = rise * _UP
                q_cur = [q.copy() for q in q_init]
                base_p = {i: p.copy() for i, p in points.items()}
                ok = True
                for dp, samples in ((shift_up, 8), (shift_xy, 16)):
                    for k in range(1, samples + 1):
                        f = k / samples
                        for i in points:
                            q_n, _, _, solved = self.chains[i].inverse_kinematics(
                                Transform(base_p[i] + f * dp, R), q_cur[i],
                                tcp_local=self.local[i], pos_tol=1e-6, rot_tol=1e-5,
                                damping=0.003, max_iters=60, restarts=0,
                            )
                            if not solved:
                                ok = False
                                break
                            q_cur[i] = q_n
                        if not ok:
                            break
                        if not carry_checker.is_state_safe(q_cur[0], q_cur[1], self.esdf,
                                                           min_inter_arm_m=self.min_inter_arm_m)[0]:
                            ok = False
                            break
                    if not ok:
                        break
                    for i in points:
                        base_p[i] = base_p[i] + dp
                if not ok:
                    continue
                # Find a symmetric/minimal lowering pitch around the bar's Y axis
                # that clears the far side of any divider while keeping bar level.
                candidates = (tilt,) + tuple(t for t in place_tilts if abs(t - tilt) > 1e-6)
                for p_tilt in candidates:
                    td = _carry_touchdown_margin(p_tilt, half_h, dual, self.esdf is not None)
                    shift_dn = (td - rise) * _UP
                    lower_app = normalize(_DOWN + p_tilt * _X)
                    R_dn = _frame(lower_app, jaw)
                    q_dn = [q.copy() for q in q_cur]
                    dn_ok = True
                    rot_steps = 1 if abs(p_tilt - tilt) < 1e-6 else 12
                    for k in range(1, rot_steps + 1):
                        f = k / rot_steps
                        R_mid = _frame(normalize(_DOWN + (tilt + f * (p_tilt - tilt)) * _X), jaw)
                        for i in points:
                            q_n, _, _, solved = self.chains[i].inverse_kinematics(
                                Transform(base_p[i], R_mid), q_dn[i],
                                tcp_local=self.local[i], pos_tol=1e-6, rot_tol=1e-5,
                                damping=0.003, max_iters=60, restarts=0,
                            )
                            if not solved:
                                dn_ok = False
                                break
                            q_dn[i] = q_n
                        if not dn_ok or not carry_checker.is_state_safe(
                            q_dn[0], q_dn[1], self.esdf, min_inter_arm_m=self.min_inter_arm_m,
                        )[0]:
                            dn_ok = False
                            break
                    if not dn_ok:
                        continue
                    for k in range(1, 5):
                        f = k / 4
                        for i in points:
                            q_n, _, _, solved = self.chains[i].inverse_kinematics(
                                Transform(base_p[i] + f * shift_dn, R_dn), q_dn[i],
                                tcp_local=self.local[i], pos_tol=1e-6, rot_tol=1e-5,
                                damping=0.003, max_iters=60, restarts=0,
                            )
                            if not solved:
                                dn_ok = False
                                break
                            q_dn[i] = q_n
                        chk = max_checker if k == 4 else carry_checker
                        if not dn_ok or not chk.is_state_safe(
                            q_dn[0], q_dn[1], self.esdf, min_inter_arm_m=self.min_inter_arm_m,
                        )[0]:
                            dn_ok = False
                            break
                    if dn_ok:
                        return tilt, p_tilt, rise, qs
                best = (tilt, tilt, rise, qs)
        return best

    def dual_carry(self, query, target):
        obj = self.resolve(query)
        self.obstacles(obj)
        center, axis, length, width = _bar(obj, self.table)
        dual = self.trace.enable_bimanual
        points = ({0: center + 0.35 * length * axis, 1: center - 0.35 * length * axis}
                  if dual else {1: center})
        self.trace.metrics.update(bar_axis=axis.tolist(), bar_length_m=length,
                                  grasp_points_m=[p.tolist() for p in points.values()])
        for i in points:
            self.local[i] = self.morphs[i].hand.tcp_at(width)
        if dual:
            # Opposite bar ends are ~30 cm apart; pitched wide-open hands can
            # dip just under the 15 mm transit capsule padding while >80 mm apart.
            self.min_inter_arm_m = self.owner.min_inter_arm_m
        pick_tilt, lower_tilt, rise, pref_q = self._choose_carry_approach(
            points, axis, center, target, width, dual,
        )
        self.trace.metrics.update(carry_pick_tilt=pick_tilt, carry_lower_tilt=lower_tilt, carry_rise_m=rise)
        approach_axis = normalize(_DOWN + pick_tilt * _X)
        jaw = np.cross(axis, _UP)
        self.grasp(points, approach_axis, jaw, width, preferred_q=pref_q)
        if dual:
            self.separation = self.pose(1).p - self.pose(0).p
            self.trace.metrics["relative_position_m"] = self.separation.tolist()
        self.event("lift_start")
        self.shift(points, rise * _UP, spacing=0.006, rigid=dual)
        if abs(pick_tilt) > 0.1:
            # A square bar grasped at a pitch self-aligns flat between the pads
            # upon lift; refresh the held-width reference from the flat width.
            for i in points:
                self.held[i] = float(self.widths[i])
        self.event("carry_start")
        self.shift(points, np.r_[np.asarray(target) - center[:2], 0.], spacing=0.006, rigid=dual)
        if abs(lower_tilt - pick_tilt) > 1e-6:
            # Re-pitch symmetrically about the bar's long axis while hovering
            # above the divider, preserving each wrist's chosen jaw symmetry.
            a0 = np.arctan(pick_tilt)
            a1 = np.arctan(lower_tilt)
            delta_a = a0 - a1
            # Break large (> 25 deg) bar re-pitches into gentler sub-arcs with
            # brief settles so compliant pads track together without twisting the bar.
            n_arcs = max(1, ceil(abs(delta_a) / 0.35))
            for k in range(1, n_arcs + 1):
                rot_y = rodrigues(axis, delta_a / n_arcs)
                self.line({i: Transform(self.pose(i).p, rot_y @ self.pose(i).R) for i in points}, spacing=0.006)
        self.event("lower_start")
        half_h = max(0.01, float(center[2] - self.table))
        touchdown_margin = _carry_touchdown_margin(lower_tilt, half_h, dual, self.esdf is not None)
        self.shift(points, (touchdown_margin - rise) * _UP, spacing=0.005, rigid=dual)
        self.event("lowered")
        self.release(points)
        self.shift(points, 0.10 * _UP, retract=True)
        self.event("retracted")

    def _verify_socket(self, socket, rim_x, rim_y):
        """Recheck the two unoccluded (+X, -Y) edges. Left hand covers the -X/+Y corner."""
        self.obs = self.hal.observe()
        capsules = self.checker.link_capsules_world(*self.owner.arm_positions(self.obs.q))
        scene = self._perceive(capsules)

        def edges(obj):
            return np.array([
                np.quantile(obj.points @ rim_x, 0.95),
                np.quantile(obj.points @ rim_y, 0.05),
            ])

        before = edges(socket)
        shifts = [np.linalg.norm(edges(o) - before) for o in scene.objects
                  if np.linalg.norm(o.mean_rgb - socket.mean_rgb) < 75]
        if not shifts:
            raise _Stopped("socket_not_visible")
        drift = float(min(shifts))
        self.trace.metrics["press_socket_shift_m"] = drift
        if drift > 0.0085:
            raise _Stopped("socket_displaced")

    def press(self, entry, axis, socket, rim_x, rim_y):
        """Press the (-X, +Y) rim corner with the palm angled back away from the inserting arm."""
        hand = self.morphs[0].hand
        self.tick(widths={0: hand.min_aperture_m})
        self.hold(5)
        self.local[0] = hand.tcp_at(self.widths[0])
        along_y = np.quantile((socket.points - entry) @ rim_y, 0.99)
        along_x = np.quantile((socket.points - entry) @ (-rim_x), 0.99)
        corner = entry + 0.80 * along_y * rim_y - 0.50 * along_x * rim_x
        top_z = socket.points[:, 2]
        hi_z = float(np.quantile(top_z, 0.975))
        rim_z = float(np.median(top_z[top_z >= hi_z - 0.014]))
        if abs(axis[2]) > 0.99:
            corner = corner.copy()
            corner[2] = min(float(corner[2]), rim_z)
        self.trace.metrics["press_point_m"] = corner.tolist()
        pose = None
        for ly, lx in ((0.95, 0.55), (0.85, 0.55), (1.05, 0.45)):
            R = _frame(axis - ly * rim_y + lx * rim_x, rim_x)
            try:
                pose = self.approach({0: Transform(corner - 0.09 * axis, R)})[0]
                break
            except _Stopped:
                continue
        if pose is None:
            raise _Stopped("left_ik_unreachable")
        self.line({0: Transform(corner - 0.022 * axis, pose.R)}, spacing=0.005)
        # Probe in 1 mm increments down to 8 mm below the estimated rim.
        arm = self.arms[0]
        for mm in range(-21, 9):
            goal = Transform(corner + mm * 0.001 * axis, pose.R)
            self.tick({0: self.solve(0, goal)})
            lag = (goal.p - self.pose(0, measured=True).p) @ axis
            if lag <= 0.0001:
                continue
            # Let transient tracking error settle. A stalled servo still has
            # an outstanding command, unlike a free hand at its setpoint.
            stalled = True
            for _ in range(2):
                self.tick()
                previous = lag
                lag = (goal.p - self.pose(0, measured=True).p) @ axis
                jac = self.chains[0].jacobian(self.obs.q[arm], tcp_local=self.local[0])
                speed = axis @ jac[:3] @ self.obs.dq[arm]
                stalled &= lag > 0.0001 and abs(previous - lag) < 0.0001 and abs(speed) < 0.002
            if lag > 0.0003 or stalled:
                self.trace.metrics.update(press_deflection_m=float(lag),
                                          press_signal="deflection" if lag > 0.0003 else "stall")
                # Seat +1 mm deeper within the probe bound to maintain pinning load
                # without shoving the low-friction socket block sideways.
                if mm + 1 <= 8:
                    try:
                        self.tick({0: self.solve(0, Transform(corner + (mm + 1) * 0.001 * axis, pose.R))})
                    except _Stopped:
                        pass
                self.hold(2)
                self._verify_socket(socket, rim_x, rim_y)
                self.event("left_press")
                return
        raise _Stopped("rim_contact_unconfirmed")

    def stabilize_and_mate(self, peg_query, socket_query):
        peg = self.resolve(peg_query)
        socket = self.resolve(socket_query, exclude=peg.object_id)
        self.obstacles(peg, socket)
        try:
            entry, axis = estimate_socket_entry_from_cloud(socket.points, insert_axis_hint=_DOWN)
        except ValueError as exc:
            raise _Stopped(f"socket_localization: {exc}") from exc
        # A tabletop socket rests flat on the measured support plane; reject
        # small (< 8 deg) D435 plane-fit tilts that skew both press and insertion.
        if axis[2] < -float(np.cos(np.deg2rad(8.0))):
            axis = _DOWN.copy()
        rim_x, rim_y = _rim_axes(_square_axis(socket.points), axis)
        jaw = _square_axis(peg.points, trim=0.05 if len(peg.points) >= 250 else 0.01)
        center, size = _box(peg, self.table, jaw)
        self.trace.metrics["socket_entry_m"] = entry.tolist()
        if self.trace.enable_bimanual:
            self.press(entry, axis, socket, rim_x, rim_y)
        # For physical grippers with a palm cavity (non-zero TCP offset), seat
        # the peg top near the palm so axial rim contact transfers to the wrist
        # instead of slipping up through the fingers, leaving >= 39 mm exposed.
        has_cavity = float(np.linalg.norm(self.morphs[1].hand.tcp_at(size[0]))) > 0.02
        exposed = max(0.044, min(0.50 * size[2], size[2] - 0.046)) if has_cavity else 0.75 * size[2]
        center[2] = self.table + exposed
        self.grasp({1: center}, _DOWN, jaw, size[0])
        held = self.pose(1, measured=True)
        tip = held.inv().apply(np.r_[center[:2], self.table])
        self.shift([1], _UP * (entry[2] - self.table + 0.075), spacing=0.005)
        # Keep the peg vertical and open along the rim's X edge. Pick the
        # symmetry nearest the actual grasp, independent of the pressing hand.
        R = _frame(axis, rim_x if held.R[:, 1] @ rim_x >= 0 else -rim_x)
        # Offset touch reference 5 mm along axis on real grippers so recessed
        # chamfer mouths do not trip direct_depth before physical rim touchdown.
        recess_offset = 0.005 if has_cavity else 0.0
        touch = Transform(entry + recess_offset * axis - R @ tip, R)
        standoff = Transform(touch.p - STANDOFF_M * axis, R)
        try:
            self.line({1: standoff}, spacing=0.004)
        except _Stopped as exc:
            if str(exc) != "right_ik_unreachable":
                raise
            chosen = self.approach({1: standoff})[1]
            R = chosen.R
            touch = Transform(entry + recess_offset * axis - R @ tip, R)
        self.event("guarded_insertion")
        self.min_inter_arm_m = min(self.owner.min_inter_arm_m, _INSERT_GAP_M)
        # The mating servo now monitors loss, spread, contact and release. Its
        # single-arm commands still pass through both-arm collision checks.
        del self.held[1]
        servo = CompliantMatingController(self.chains[1], self.morphs[1], self.owner.max_step_rad)
        result = servo.execute(
            _RightPort(self), touch, insert_axis=axis, target_depth_m=0.032,
            search_radius_m=0.012 if abs(axis[2]) >= 0.5 else 0.015,
            enable_spiral_search=True, enable_compliance=True, release_after=True,
            max_wedge_recoveries=5,
            max_steps=max(0, self.max_steps - self.trace.steps),
        )
        self.trace.metrics.update(
            touchdown_detected=result.touchdown_detected,
            spiral_points_searched=result.spiral_points_searched,
            engagement_offset_m=result.engagement_offset_m.tolist(),
            insertion_depth_m=result.insertion_depth_m, mating_steps=result.steps,
            wedge_recoveries=result.wedge_recoveries,
        )
        if not result.success:
            raise _Stopped(result.reason)
        self.event("right_released_and_retreated")
        self.min_inter_arm_m = max(self.owner.min_inter_arm_m, _TRANSIT_GAP_M)
        if self.trace.enable_bimanual:
            # Move the open jaws back to the right side before the other
            # hand comes up through the same height and opens.
            self.shift([1], -0.09 * rim_y, retract=True)
            self.shift([0], -0.10 * axis, retract=True)
            self.release([0])
            self.event("left_retreated")


class _RightPort:
    """One-arm sensor view with one calibrated metric jaw channel for the mating servo."""

    def __init__(self, episode):
        self.episode = episode
        self._hold_width = float(episode.widths[1])
        n = episode.morphs[1].dof
        self.capabilities = RobotCapabilities(
            dof=n + 1, arms=1, action_modes=("joint_pos",), has_depth=False,
            has_effort=False, has_tactile=False, gripper_width_index=n,
        )

    def observe(self):
        ep = self.episode
        obs, arm = ep.obs, ep.arms[1]
        return RobotObservation(
            timestamp_ns=obs.timestamp_ns, q=np.r_[obs.q[arm], ep.widths[1]],
            dq=np.r_[obs.dq[arm], 0.], gripper_width_m=ep.widths[1:],
            control_hz=obs.control_hz,
        )

    def step(self, action, *, mode="joint_pos"):
        if mode != "joint_pos":
            raise ValueError("expected joint_pos")
        grip = float(action[-1])
        if grip <= self._hold_width + 0.001:
            grip = self.episode.morphs[1].hand.min_aperture_m
        self.episode.tick({1: action[:-1]}, {1: grip})
        return self.observe()
