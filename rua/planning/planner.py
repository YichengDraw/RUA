"""3D collision-free motion planning: RRT-Connect + shortcutting + CHOMP-lite + optional MPLib."""

from __future__ import annotations

import math
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from rua.types import (
    HandSpec,
    LinkCapsule,
    OccupancyESDF,
    PlannedTrajectory,
    RobotMorphology,
    Transform,
    normalize,
    rot_to_rotvec,
)

from .esdf import ESDFBuilder


def _hand_local_rotation(hand: HandSpec) -> np.ndarray:
    """Right-handed wrist-to-TCP rotation with z=approach_axis and y=closing_axis."""
    z = normalize(hand.approach_axis)
    c = np.asarray(hand.closing_axis, dtype=np.float64).reshape(3)
    y_proj = c - float(np.dot(c, z)) * z
    if float(np.linalg.norm(y_proj)) < 1e-8:
        ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        y_proj = ref - float(np.dot(ref, z)) * z
    y = normalize(y_proj)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def _segment_segment_distances(
    p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray
) -> np.ndarray:
    """Vectorized exact 3D Euclidean distances between segment pairs (N, 3)."""
    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0
    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r)
    b = np.einsum("ij,ij->i", d1, d2)

    eps = 1e-12
    denom = a * e - b * b
    # Safe general formula for non-degenerate segments, masked cleanly for edge cases.
    safe_denom = np.where(denom > eps, denom, 1.0)
    s = np.where(denom > eps, np.clip((b * f - c * e) / safe_denom, 0.0, 1.0), 0.0)
    safe_e = np.where(e > eps, e, 1.0)
    safe_a = np.where(a > eps, a, 1.0)

    t = np.where(e > eps, (b * s + f) / safe_e, 0.0)
    t_neg = t < 0.0
    t_gt1 = t > 1.0
    s = np.where(t_neg, np.clip(-c / safe_a, 0.0, 1.0), s)
    s = np.where(t_gt1, np.clip((b - c) / safe_a, 0.0, 1.0), s)
    t = np.clip(t, 0.0, 1.0)

    # Degenerate segment a <= eps (segment A is a point) or e <= eps (segment B is a point).
    a_deg = a <= eps
    e_deg = e <= eps
    s = np.where(a_deg, 0.0, np.where(e_deg, np.clip(-c / safe_a, 0.0, 1.0), s))
    t = np.where(e_deg, 0.0, np.where(a_deg, np.clip(f / safe_e, 0.0, 1.0), t))

    diff = r + s[:, None] * d1 - t[:, None] * d2
    return np.linalg.norm(diff, axis=1)


class _SerialKinematics:
    """Self-contained zero-dependency serial-chain FK, Jacobian, capsule, and IK helper."""

    def __init__(self, morphology: RobotMorphology) -> None:
        self.morphology = morphology
        self.dof = morphology.dof
        self.lower = morphology.lower_limits
        self.upper = morphology.upper_limits
        self.hand_local_R = _hand_local_rotation(morphology.hand)
        self.capsules = self._resolve_capsules(morphology)
        self._self_pairs = self._build_self_collision_pairs(self.capsules, self.dof)
        self._base_p = morphology.base_pose.p.copy()
        self._base_R = morphology.base_pose.R.copy()
        self._j_origin_p = [j.origin.p.copy() for j in morphology.arm_joints]
        self._j_origin_R = [j.origin.R.copy() for j in morphology.arm_joints]
        self._j_axes = [normalize(j.axis) for j in morphology.arm_joints]
        self._j_is_prismatic = [j.joint_type == "prismatic" for j in morphology.arm_joints]
        self._rotary = np.array([
            j.joint_type in ("revolute", "continuous") for j in morphology.arm_joints
        ], dtype=bool)
        self._j_K = [
            np.array(
                [
                    [0.0, -ax[2], ax[1]],
                    [ax[2], 0.0, -ax[0]],
                    [-ax[1], ax[0], 0.0],
                ],
                dtype=np.float64,
            )
            for ax in self._j_axes
        ]
        self._j_K2 = [K @ K for K in self._j_K]
        self._tcp_offset = np.asarray(morphology.hand.tcp_offset, dtype=np.float64).reshape(3)
        self._cap_frame_idx = np.array([
            min(self.dof, max(0, cap.link_index + 1)) for cap in self.capsules
        ])
        self._cap_p0 = np.array([cap.p0 for cap in self.capsules], dtype=np.float64)
        self._cap_p1 = np.array([cap.p1 for cap in self.capsules], dtype=np.float64)
        self._cap_r = np.array([cap.radius for cap in self.capsules], dtype=np.float64)
        # A coaxial pedestal is invariant under joint 0. An offset boom or
        # prismatic first link really moves and must still see the environment.
        self._moving_cap_indices = [
            i for i, cap in enumerate(self.capsules)
            if cap.link_index > 0 or (
                cap.link_index == 0 and (
                    self._j_is_prismatic[0]
                    or np.linalg.norm(np.cross([cap.p0, cap.p1], self._j_axes[0])) > 1e-9
                )
            )
        ]
        self._eye3 = np.eye(3, dtype=np.float64)
        self._pairs_with_object = self._self_pairs + [
            (i, len(self.capsules)) for i, frame in enumerate(self._cap_frame_idx)
            if self.dof - frame >= 2
        ]
        self._home_overlaps = self._calibrate_home_overlaps()

    def _calibrate_home_overlaps(self) -> dict[int, float]:
        """Record shallow structural overlaps by capsule pair at the nominal pose."""
        home = self.morphology.home_q
        if home is None or len(home) != self.dof or not self._self_pairs:
            return {}
        home_q = np.asarray(home, dtype=np.float64).reshape(self.dof)
        p0, p1, radii, _, _ = self.batch_capsules(home_q[None, :], 0.0)
        gaps = self._pair_clearances(p0, p1, radii)[0]
        overlaps: dict[int, float] = {}
        for k, (i, j) in enumerate(self._self_pairs):
            li, lj = self.capsules[i].link_index, self.capsules[j].link_index
            if abs(li - lj) == 2 and -0.015 <= gaps[k] < 0.0:
                # On real multi-DoF wrists (min(li, lj) >= 1, e.g. Panda link4/link6),
                # conservative bounding capsules around a short wrist housing overlap
                # structurally across normal wrist pitch/roll (matching MoveIt SRDF
                # default-collision exemption). Keep base/shoulder pairs strictly floored.
                overlaps[k] = -math.inf if min(li, lj) >= 1 else float(gaps[k])
        return overlaps

    @staticmethod
    def _resolve_capsules(morphology: RobotMorphology) -> tuple[LinkCapsule, ...]:
        if morphology.capsules:
            return morphology.capsules
        # Synthesize conservative link capsules if the morphology did not specify them.
        caps: list[LinkCapsule] = []
        joints = morphology.arm_joints
        for idx, jspec in enumerate(joints):
            end_p = joints[idx + 1].origin.p if idx + 1 < len(joints) else morphology.hand.tcp_offset
            caps.append(
                LinkCapsule(
                    link_index=idx,
                    p0=np.zeros(3, dtype=np.float64),
                    p1=np.asarray(end_p, dtype=np.float64),
                    radius=0.032,
                )
            )
        caps.append(
            LinkCapsule(
                link_index=len(joints),
                p0=np.zeros(3, dtype=np.float64),
                p1=np.asarray(morphology.hand.tcp_offset, dtype=np.float64),
                radius=float(morphology.hand.palm_radius_m),
            )
        )
        return tuple(caps)

    @staticmethod
    def _effective_link_index(link_index: int, dof: int) -> int:
        # Hand capsules (link_index >= dof) are rigidly bolted to the wrist link (dof - 1).
        if dof <= 0:
            return link_index
        return min(link_index, dof - 1)

    @classmethod
    def _build_self_collision_pairs(
        cls,
        capsules: tuple[LinkCapsule, ...],
        dof: int,
    ) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        n = len(capsules)
        for i in range(n):
            li = cls._effective_link_index(capsules[i].link_index, dof)
            for j in range(i + 1, n):
                lj = cls._effective_link_index(capsules[j].link_index, dof)
                if abs(li - lj) >= 2:
                    pairs.append((i, j))
        return pairs

    def _fk_raw(
        self, q: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Fast allocation-light FK returning (ps, Rs, origins, axes, tcp_p, tcp_R)."""
        q_arr = np.asarray(q, dtype=np.float64).reshape(self.dof)
        cur_p = self._base_p
        cur_R = self._base_R
        ps: list[np.ndarray] = [cur_p]
        Rs: list[np.ndarray] = [cur_R]
        origins = np.empty((self.dof, 3), dtype=np.float64)
        axes = np.empty((self.dof, 3), dtype=np.float64)
        eye3 = self._eye3

        for i in range(self.dof):
            jp = cur_p + cur_R @ self._j_origin_p[i]
            jR = cur_R @ self._j_origin_R[i]
            origins[i] = jp
            axes[i] = jR @ self._j_axes[i]
            qi = float(q_arr[i])
            if self._j_is_prismatic[i]:
                cur_p = jp + axes[i] * qi
                cur_R = jR
            else:
                s = math.sin(qi)
                c = math.cos(qi)
                R_mot = eye3 + s * self._j_K[i] + (1.0 - c) * self._j_K2[i]
                cur_p = jp
                cur_R = jR @ R_mot
            ps.append(cur_p)
            Rs.append(cur_R)

        tcp_p = cur_p + cur_R @ self._tcp_offset
        tcp_R = cur_R @ self.hand_local_R
        return ps, Rs, origins, axes, tcp_p, tcp_R

    def forward_kinematics_full(
        self, q: np.ndarray
    ) -> tuple[list[Transform], np.ndarray, np.ndarray, Transform]:
        """Return (link_frames, joint_origins_world, joint_axes_world, tcp_pose).

        link_frames[0] = base_pose (link_index = -1),
        link_frames[i + 1] = frame after joint i (link_index = i).
        """
        ps, Rs, origins, axes, tcp_p, tcp_R = self._fk_raw(q)
        frames = [Transform(p, R) for p, R in zip(ps, Rs)]
        return frames, origins, axes, Transform(tcp_p, tcp_R)

    def capsules_world(
        self,
        q: np.ndarray,
        *,
        attached_radius_m: float = 0.0,
        include_base: bool = True,
    ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """World-frame capsules [(p0, p1, radius), ...] plus optional carried-object sphere."""
        ps, Rs, _, _, tcp_p, _ = self._fk_raw(q)
        out: list[tuple[np.ndarray, np.ndarray, float]] = []
        for idx, cap in enumerate(self.capsules):
            if not include_base and cap.link_index < 0:
                continue
            fi = self._cap_frame_idx[idx]
            fp = ps[fi]
            fR = Rs[fi]
            out.append((fp + fR @ self._cap_p0[idx], fp + fR @ self._cap_p1[idx], self._cap_r[idx]))
        if attached_radius_m > 0.0:
            out.append((tcp_p.copy(), tcp_p.copy(), float(attached_radius_m)))
        return out

    def batch_capsules(self, q: np.ndarray, radius: float):
        """Forward kinematics on all configurations in one edge or path."""
        n = len(q)
        ps = np.empty((n, self.dof + 1, 3))
        rotations = np.empty((n, self.dof + 1, 3, 3))
        origins = np.empty((n, self.dof, 3))
        axes = np.empty_like(origins)
        ps[:, 0] = self._base_p
        rotations[:, 0] = self._base_R
        for i in range(self.dof):
            R = rotations[:, i] @ self._j_origin_R[i]
            origins[:, i] = ps[:, i] + rotations[:, i] @ self._j_origin_p[i]
            axes[:, i] = R @ self._j_axes[i]
            angle = q[:, i, None, None]
            if self._j_is_prismatic[i]:
                ps[:, i + 1] = origins[:, i] + axes[:, i] * q[:, i, None]
                rotations[:, i + 1] = R
            else:
                ps[:, i + 1] = origins[:, i]
                motion = self._eye3 + np.sin(angle) * self._j_K[i] + (1 - np.cos(angle)) * self._j_K2[i]
                rotations[:, i + 1] = R @ motion

        offsets = ps[:, self._cap_frame_idx]
        frames = rotations[:, self._cap_frame_idx]
        p0 = offsets + np.einsum("ncij,cj->nci", frames, self._cap_p0)
        p1 = offsets + np.einsum("ncij,cj->nci", frames, self._cap_p1)
        radii = self._cap_r
        if radius > 0.0:
            tcp = (ps[:, -1] + rotations[:, -1] @ self._tcp_offset)[:, None, :]
            p0 = np.concatenate((p0, tcp), axis=1)
            p1 = np.concatenate((p1, tcp), axis=1)
            radii = np.append(radii, radius)
        return p0, p1, radii, origins, axes

    def _pair_clearances(self, p0, p1, radii) -> np.ndarray:
        """Raw signed distances, with any carried-object pairs appended last."""
        pairs = self._pairs_with_object if len(radii) > len(self.capsules) else self._self_pairs
        if not pairs:
            return np.empty((len(p0), 0))
        a, b = np.asarray(pairs).T
        dists = _segment_segment_distances(
            p0[:, a].reshape(-1, 3), p1[:, a].reshape(-1, 3),
            p0[:, b].reshape(-1, 3), p1[:, b].reshape(-1, 3),
        )
        return dists.reshape(len(p0), -1) - (radii[a] + radii[b])

    def self_clearance_batch(self, p0, p1, radii) -> np.ndarray:
        """Closest active pair, including the base and any carried object."""
        gaps = self._pair_clearances(p0, p1, radii)
        for k, floor in self._home_overlaps.items():
            # Structural contact needs no free-space margin. Restore the raw
            # collision as soon as it deepens beyond FK roundoff.
            gap = gaps[:, k]
            gap[gap >= floor - 1e-9] = np.inf
        return gaps.min(axis=1, initial=np.inf)

    def tcp_jacobian(
        self,
        origins: np.ndarray,
        axes: np.ndarray,
        tcp_pos: np.ndarray,
    ) -> np.ndarray:
        """6 x dof geometric Jacobian for TCP position (rows 0..2) and angular velocity (rows 3..5)."""
        J = np.zeros((6, self.dof), dtype=np.float64)
        for i, jspec in enumerate(self.morphology.arm_joints):
            if jspec.joint_type == "prismatic":
                J[:3, i] = axes[i]
            else:
                J[:3, i] = np.cross(axes[i], tcp_pos - origins[i])
                J[3:, i] = axes[i]
        return J

    def nearest_equivalent_q(self, q: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
        """Choose an in-limit encoder branch without changing the physical pose."""
        q = np.asarray(q, dtype=np.float64).reshape(self.dof)
        ref = np.asarray(q_ref, dtype=np.float64).reshape(self.dof)
        # Constrain the integer turn count. Clipping the angle itself would
        # change the pose, and the closest unconstrained turn may be out of range.
        lo = np.ceil((self.lower - q) / math.tau)
        hi = np.floor((self.upper - q) / math.tau)
        turns = np.clip(np.rint((ref - q) / math.tau), lo, hi)
        return np.where(self._rotary & (lo <= hi), q + math.tau * turns, q)

    def solve_ik(
        self,
        target_pose: Transform,
        q_seed: np.ndarray,
        *,
        pos_tol_m: float = 0.005,
        rot_tol_rad: float = 0.05,
        position_only: bool = False,
        max_iters: int = 80,
        restarts: int = 8,
        seed: int = 0,
        validator: Any = None,
    ) -> tuple[np.ndarray, bool, float]:
        """Damped least-squares IK with seeded restarts and optional collision validator."""
        rng = np.random.default_rng(seed)
        q0 = np.clip(np.asarray(q_seed, dtype=np.float64).reshape(self.dof), self.lower, self.upper)
        candidates: list[np.ndarray] = [q0]
        if self.morphology.home_q is not None and len(self.morphology.home_q) == self.dof:
            candidates.append(np.clip(np.asarray(self.morphology.home_q, dtype=np.float64), self.lower, self.upper))
        span = self.upper - self.lower
        for k in range(max(0, restarts)):
            if k < restarts // 2:
                cand = np.clip(q0 + rng.normal(0.0, 0.35, size=self.dof), self.lower, self.upper)
            else:
                cand = self.lower + rng.random(self.dof) * span
            candidates.append(cand)

        best_q = q0.copy()
        best_err = float("inf")
        best_valid_q: np.ndarray | None = None
        best_valid_dist = float("inf")

        for init_q in candidates:
            q = init_q.copy()
            lam = 0.05
            for _ in range(max_iters):
                _, origins, axes, t_cur = self.forward_kinematics_full(q)
                ep = target_pose.p - t_cur.p
                pos_err = float(np.linalg.norm(ep))
                if position_only:
                    rot_err = 0.0
                    err_vec = ep
                    J = self.tcp_jacobian(origins, axes, t_cur.p)[:3, :]
                else:
                    er = rot_to_rotvec(target_pose.R @ t_cur.R.T)
                    rot_err = float(np.linalg.norm(er))
                    err_vec = np.concatenate([ep, er])
                    J = self.tcp_jacobian(origins, axes, t_cur.p)

                total_err = pos_err + 0.25 * rot_err
                if total_err < best_err:
                    best_err = total_err
                    best_q = q.copy()

                if pos_err <= pos_tol_m and rot_err <= rot_tol_rad:
                    candidate = self.nearest_equivalent_q(q, q0)
                    if validator is None or validator(candidate):
                        dist_to_seed = float(np.linalg.norm(candidate - q0))
                        if dist_to_seed < best_valid_dist:
                            best_valid_dist = dist_to_seed
                            best_valid_q = candidate
                        break

                rows = J.shape[0]
                A = J @ J.T + (lam * lam) * np.eye(rows, dtype=np.float64)
                dq = J.T @ np.linalg.solve(A, err_vec)
                step_norm = float(np.linalg.norm(dq))
                if step_norm > 0.35:
                    dq *= 0.35 / step_norm
                q_next = np.clip(q + dq, self.lower, self.upper)
                if float(np.linalg.norm(q_next - q)) < 1e-7:
                    break
                q = q_next
                lam = max(0.01, lam * 0.9)

            if best_valid_q is not None and best_valid_dist < 0.8:
                break

        if best_valid_q is not None:
            return best_valid_q, True, 0.0
        return self.nearest_equivalent_q(best_q, q0), False, best_err


class MotionPlanner:
    """Collision-free joint-space and Cartesian motion planner (RRT-Connect + CHOMP-lite)."""

    def __init__(
        self,
        morphology: RobotMorphology,
        esdf: OccupancyESDF | None = None,
        *,
        check_self_collision: bool = True,
        samples_per_capsule: int = 5,
    ) -> None:
        self.morphology = morphology
        self.esdf = esdf
        self.check_self_collision = bool(check_self_collision)
        self.samples_per_capsule = max(1, int(samples_per_capsule))
        self._kin = _SerialKinematics(morphology)
        self._sampling_key = None

    @property
    def dof(self) -> int:
        return self._kin.dof

    def nearest_equivalent_q(self, q: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
        """Normalize an IK result relative to the measured arm before transit."""
        return self._kin.nearest_equivalent_q(q, q_ref)

    def forward_kinematics(self, q: np.ndarray) -> Transform:
        """Compute TCP pose in world frame."""
        return self._kin.forward_kinematics_full(q)[3]

    def capsules_world(
        self,
        q: np.ndarray,
        *,
        attached_radius_m: float = 0.0,
    ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """World-frame link capsules (plus optional carried object sphere at TCP)."""
        return self._kin.capsules_world(q, attached_radius_m=attached_radius_m)

    def state_clearance(
        self,
        q: np.ndarray,
        *,
        esdf: OccupancyESDF | None = None,
        attached_radius_m: float = 0.0,
    ) -> float:
        """Signed clearance (metres) combining moving-link ESDF distance and self-collision."""
        active_esdf = self.esdf if esdf is None else esdf
        qs = np.asarray(q, dtype=np.float64).reshape(1, self.dof)
        return float(self._clearances(qs, active_esdf, attached_radius_m)[0])

    def _clearances_split(
        self, qs: np.ndarray, esdf: OccupancyESDF | None, radius: float
    ) -> tuple[np.ndarray, np.ndarray | None]:
        kin = self._kin
        p0, p1, radii, _, _ = kin.batch_capsules(qs, radius)
        self_c = (
            kin.self_clearance_batch(p0, p1, radii)
            if self.check_self_collision
            else np.full(len(qs), np.inf)
        )
        if esdf is None:
            return self_c, None
        # Sample each capsule according to its own length, and the TCP sphere once.
        h = float(esdf.voxel_size)
        key = (h, radius > 0.0, self.samples_per_capsule)
        if self._sampling_key != key:
            indices = []
            fractions = []
            for i in kin._moving_cap_indices:
                length = np.linalg.norm(kin._cap_p1[i] - kin._cap_p0[i])
                n = max(self.samples_per_capsule, 1 + math.ceil(length / h))
                indices.extend([i] * n)
                fractions.extend(np.linspace(0., 1., n))
            if radius > 0.0:
                indices.append(len(kin.capsules))
                fractions.append(0.0)
            self._sample_ids = np.asarray(indices, dtype=int)
            self._fractions = np.asarray(fractions)[:, None]
            self._sampling_key = key
        ids = self._sample_ids
        if len(ids):
            points = p0[:, ids] + (p1 - p0)[:, ids] * self._fractions
            distance = ESDFBuilder.query_trilinear(esdf, points.reshape(-1, 3))
            env_c = (distance.reshape(len(qs), -1) - radii[ids]).min(axis=1)
        else:
            env_c = np.full(len(qs), np.inf)
        return self_c, env_c

    def _clearances(self, qs, esdf, radius):
        self_c, env_c = self._clearances_split(qs, esdf, radius)
        if env_c is None:
            return self_c
        return np.minimum(self_c, env_c)

    def _check_clearances(
        self, qs: np.ndarray, esdf: OccupancyESDF | None, radius: float, min_clearance_m: float,
        *, allow_escape: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (valid_mask, signed_clearance).

        When an environment ESDF is present, apply ``min_clearance_m`` to external
        obstacles while requiring strict non-penetration (``>= 0``) for internal
        arm-to-arm link pairs (e.g., shoulder-elbow capsules 6 mm apart).
        """
        self_c, env_c = self._clearances_split(qs, esdf, radius)
        if env_c is None:
            return self_c >= min_clearance_m, self_c
        combined = np.minimum(self_c, env_c)
        self_floor = min(0.0, float(min_clearance_m))
        external_ok = env_c >= min_clearance_m
        if allow_escape and len(qs) > 1 and -0.025 < env_c[0] < 0.0:
            # Only an ordered path from the measured start may leave shallow
            # scene overlap. Every sub-margin sample must improve on its
            # predecessor, so re-entry is impossible. Keep the endpoint strict.
            external_ok[0] = True
            external_ok[1:-1] |= env_c[1:-1] > env_c[:-2]
        valid = (self_c >= self_floor) & external_ok
        return valid, combined

    def solve_ik(
        self,
        target_pose: Transform,
        q_seed: np.ndarray,
        *,
        esdf: OccupancyESDF | None = None,
        min_clearance_m: float = 0.008,
        attached_radius_m: float = 0.0,
        pos_tol_m: float = 0.005,
        rot_tol_rad: float = 0.05,
        position_only: bool = False,
        restarts: int = 8,
        seed: int = 0,
    ) -> tuple[np.ndarray, bool, float]:
        """Solve collision-aware damped least-squares inverse kinematics."""
        active_esdf = self.esdf if esdf is None else esdf

        def _valid(q: np.ndarray) -> bool:
            ok_arr, _ = self._check_clearances(
                np.asarray(q, dtype=np.float64).reshape(1, self.dof),
                active_esdf,
                attached_radius_m,
                min_clearance_m,
            )
            return bool(ok_arr[0])

        return self._kin.solve_ik(
            target_pose,
            q_seed,
            pos_tol_m=pos_tol_m,
            rot_tol_rad=rot_tol_rad,
            position_only=position_only,
            restarts=restarts,
            seed=seed,
            validator=_valid if active_esdf is not None or self.check_self_collision else None,
        )

    def _within_limits(self, q: np.ndarray) -> bool:
        return bool(np.all(q >= self._kin.lower - 1e-6) and np.all(q <= self._kin.upper + 1e-6))

    def _edge_clearance(
        self,
        q_a: np.ndarray,
        q_b: np.ndarray,
        *,
        esdf: OccupancyESDF | None,
        min_clearance_m: float,
        attached_radius_m: float,
        check_step: float,
        allow_escape: bool = False,
    ) -> tuple[bool, float]:
        length = float(np.linalg.norm(q_b - q_a))
        n = max(1, math.ceil(length / check_step))
        qs = np.linspace(q_a, q_b, n + 1)
        ok_arr, c_arr = self._check_clearances(
            qs, esdf, attached_radius_m, min_clearance_m, allow_escape=allow_escape
        )
        return bool(np.all(ok_arr)), float(c_arr.min())

    def _path_clearance(
        self,
        waypoints: np.ndarray,
        *,
        esdf: OccupancyESDF | None,
        min_clearance_m: float,
        attached_radius_m: float,
        check_step: float,
        allow_escape: bool = False,
    ) -> tuple[bool, float]:
        delta = np.diff(waypoints, axis=0)
        steps = np.maximum(1, np.ceil(np.linalg.norm(delta, axis=1) / check_step).astype(int))
        segments = np.repeat(np.arange(len(delta)), steps)
        starts = np.cumsum(steps) - steps
        fractions = (np.arange(len(segments)) - starts[segments]) / steps[segments]
        samples = waypoints[segments] + delta[segments] * fractions[:, None]
        qs = np.vstack([samples, waypoints[-1]])
        ok_arr, c_arr = self._check_clearances(
            qs, esdf, attached_radius_m, min_clearance_m, allow_escape=allow_escape
        )
        return bool(np.all(ok_arr)), float(c_arr.min())

    def _shortcut_path(
        self,
        path: list[np.ndarray],
        *,
        esdf: OccupancyESDF | None,
        min_clearance_m: float,
        attached_radius_m: float,
        check_step: float,
        rng: np.random.Generator | None = None,
        allow_escape: bool = False,
    ) -> list[np.ndarray]:
        if len(path) <= 2:
            return path
        # Deterministic greedy forward pass first.
        pruned = [path[0]]
        i = 0
        while i < len(path) - 1:
            nxt = i + 1
            j = len(path) - 1
            while j > i + 1:
                ok, _ = self._edge_clearance(
                    path[i],
                    path[j],
                    esdf=esdf,
                    min_clearance_m=min_clearance_m,
                    attached_radius_m=attached_radius_m,
                    check_step=check_step,
                    allow_escape=allow_escape and i == 0,
                )
                if ok:
                    nxt = j
                    break
                # The final path is dense. Halve a blocked span instead of
                # rechecking nearly identical chords through the same obstacle.
                j = j - 1 if rng is not None else (i + j) // 2
            pruned.append(path[nxt])
            i = nxt

        if rng is None:
            return pruned

        # Randomized segment-interior shortcutting.
        attempts = min(40, max(12, 4 * len(pruned)))
        for _ in range(attempts):
            if len(pruned) <= 2:
                break
            seg_lens = np.array(
                [float(np.linalg.norm(pruned[k + 1] - pruned[k])) for k in range(len(pruned) - 1)],
                dtype=np.float64,
            )
            total = float(np.sum(seg_lens))
            if total < 1e-6:
                break
            cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
            s1, s2 = sorted(float(x) for x in rng.uniform(0.0, total, size=2))
            if s2 - s1 < 1e-3:
                continue

            def _interp(s: float, cum=cum, seg_lens=seg_lens, pruned=pruned) -> tuple[int, np.ndarray]:
                idx = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg_lens) - 1))
                frac = (s - cum[idx]) / max(seg_lens[idx], 1e-12)
                return idx, pruned[idx] + frac * (pruned[idx + 1] - pruned[idx])

            i1, q1 = _interp(s1)
            i2, q2 = _interp(s2)
            if i1 == i2:
                continue
            direct = float(np.linalg.norm(q2 - q1))
            if direct >= (s2 - s1) - 1e-4:
                continue
            ok, _ = self._edge_clearance(
                q1,
                q2,
                esdf=esdf,
                min_clearance_m=min_clearance_m,
                attached_radius_m=attached_radius_m,
                check_step=check_step,
            )
            if ok:
                pruned = pruned[: i1 + 1] + [q1, q2] + pruned[i2 + 1 :]
        return pruned

    def _resample_polyline(
        self,
        waypoints: list[np.ndarray] | np.ndarray,
        *,
        max_step_rad: float,
        min_points: int = 2,
        max_points: int | None = None,
    ) -> np.ndarray:
        pts = np.asarray(waypoints, dtype=np.float64).reshape(-1, self.dof)
        if len(pts) == 1:
            return np.vstack([pts[0], pts[0]])
        max_vel = np.array(
            [max(float(j.max_velocity), 0.1) for j in self.morphology.arm_joints],
            dtype=np.float64,
        )
        vel_scale = max_vel / float(np.max(max_vel))
        # Velocity-weighted segment durations so slower joints limit waypoint spacing.
        diffs = np.diff(pts, axis=0)
        seg_cost = np.max(np.abs(diffs) / np.maximum(vel_scale[None, :], 1e-3), axis=1)
        seg_euclid = np.linalg.norm(diffs, axis=1)
        seg_metric = np.maximum(seg_cost, seg_euclid)
        total = float(np.sum(seg_metric))
        if total < 1e-9:
            return np.vstack([pts[0], pts[-1]])

        if max_points is None:
            # Preserve each checked bend exactly. Only the intermediate
            # optimization grid has a size cap, never the output step bound.
            steps = np.ceil(seg_metric / max_step_rad).astype(int)
            return np.vstack([
                *(np.linspace(a, b, n, endpoint=False) for a, b, n in zip(pts, pts[1:], steps)),
                pts[-1],
            ])

        n_pts = math.ceil(total / max(max_step_rad, 0.02)) + 1
        n_pts = max(min_points, min(max_points, n_pts))
        cum = np.concatenate([[0.0], np.cumsum(seg_metric)])
        samples = np.linspace(0.0, total, n_pts, dtype=np.float64)
        out = np.empty((n_pts, self.dof), dtype=np.float64)
        out[0] = pts[0]
        out[-1] = pts[-1]
        for k in range(1, n_pts - 1):
            s = float(samples[k])
            idx = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg_metric) - 1))
            denom = max(float(seg_metric[idx]), 1e-12)
            frac = (s - float(cum[idx])) / denom
            out[k] = pts[idx] + frac * diffs[idx]
        return out

    def _chomp_lite_smooth(
        self,
        waypoints: np.ndarray,
        *,
        esdf: OccupancyESDF | None,
        min_clearance_m: float,
        attached_radius_m: float,
        check_step: float,
        allow_escape: bool = False,
        iters: int = 18,
    ) -> np.ndarray:
        """Functional gradient descent balancing smoothness and ESDF obstacle repulsion."""
        n = len(waypoints)
        if n <= 2:
            return waypoints

        q_best = waypoints.copy()
        q_cur = waypoints.copy()
        margin = max(min_clearance_m + 0.035, 0.045)
        w_smooth = 0.28
        w_obs = 0.55 if esdf is not None else 0.0
        step_size = 0.16

        for _ in range(iters):
            grad = np.zeros_like(q_cur)
            # Smoothness gradient: blend of velocity (Laplacian) and acceleration smoothness.
            lap = 2.0 * q_cur[1:-1] - q_cur[:-2] - q_cur[2:]
            grad[1:-1] += w_smooth * lap
            if n >= 5:
                accel = q_cur[:-2] - 2.0 * q_cur[1:-1] + q_cur[2:]
                biharm = np.zeros_like(q_cur)
                biharm[1:-1] += 2.0 * accel
                biharm[:-2] -= accel
                biharm[2:] -= accel
                grad[1:-1] += (0.12 * w_smooth) * biharm[1:-1]

            if esdf is not None and w_obs > 0.0:
                kin = self._kin
                p0, p1, radii, origins, axes = kin.batch_capsules(q_cur[1:-1], attached_radius_m)
                ids = kin._moving_cap_indices.copy()
                frames = kin._cap_frame_idx
                if attached_radius_m > 0.0:
                    ids.append(len(kin.capsules))
                    frames = np.append(frames, self.dof)
                pts = np.stack((p0[:, ids], (p0[:, ids] + p1[:, ids]) * 0.5, p1[:, ids]), axis=2)
                dists = ESDFBuilder.query_trilinear(esdf, pts.reshape(-1, 3))
                pen = margin + radii[ids][None, :, None] - dists.reshape(pts.shape[:-1])
                t, c, u = np.where(pen > 0.)
                if len(t):
                    points = pts[t, c, u]
                    dc = -ESDFBuilder.esdf_gradient(esdf, points) * (pen[t, c, u] / margin)[:, None]
                    # Geometric position Jacobian of each active body point.
                    jac = np.cross(axes[t], points[:, None] - origins[t])
                    slide = kin._j_is_prismatic
                    jac[:, slide] = axes[t][:, slide]
                    jac[np.arange(self.dof) >= frames[np.asarray(ids)[c], None]] = 0.
                    obs = np.zeros_like(q_cur)
                    np.add.at(obs, t + 1, np.einsum("nij,nj->ni", jac, dc))
                    grad += w_obs * obs / np.maximum(1., np.linalg.norm(obs, axis=1, keepdims=True) / 2.)

            # Keep start and goal strictly fixed.
            grad[0] = 0.0
            grad[-1] = 0.0
            max_step = float(np.max(np.linalg.norm(grad, axis=1)))
            if max_step < 1e-4:
                break
            scale = step_size / max(1.0, max_step / 0.25)
            q_cand = np.clip(q_cur - scale * grad, self._kin.lower, self._kin.upper)
            q_cand[0] = waypoints[0]
            q_cand[-1] = waypoints[-1]

            ok, _ = self._path_clearance(
                q_cand,
                esdf=esdf,
                min_clearance_m=min_clearance_m,
                attached_radius_m=attached_radius_m,
                check_step=check_step,
                allow_escape=allow_escape,
            )
            if ok:
                q_cur = q_cand
                q_best = q_cand
            else:
                step_size *= 0.5
                if step_size < 0.01:
                    break
        return q_best

    def plan(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        *,
        esdf: OccupancyESDF | None = None,
        min_clearance_m: float = 0.008,
        attached_radius_m: float = 0.0,
        max_iters: int = 600,
        step_rad: float = 0.18,
        smooth: bool = True,
        seed: int = 0,
    ) -> PlannedTrajectory:
        """Plan a collision-free joint-space trajectory via direct check, RRT-Connect, and CHOMP-lite."""
        t0 = time.perf_counter()
        active_esdf = self.esdf if esdf is None else esdf
        qs = np.asarray(q_start, dtype=np.float64).reshape(self.dof)
        qg = np.asarray(q_goal, dtype=np.float64).reshape(self.dof)
        # Use the final audit resolution during search too. A coarser RRT
        # can stop on the first apparent connection across a thin obstacle.
        check_step = 0.01
        method = "rrt_connect+chomp_lite" if smooth else "rrt_connect"

        if not math.isfinite(step_rad) or step_rad <= 0.0:
            raise ValueError("step_rad must be finite and positive")
        if not (self._within_limits(qs) and self._within_limits(qg)):
            return PlannedTrajectory(
                waypoints=np.vstack([qs, qg]),
                min_clearance_m=-1.0,
                planning_s=time.perf_counter() - t0,
                planner=method,
                success=False,
                iterations=0,
            )

        min_clearance_m = max(float(min_clearance_m), 0.0)
        ok_ends, c_ends = self._check_clearances(
            np.vstack([qs, qg]), active_esdf, attached_radius_m, min_clearance_m,
            allow_escape=True,
        )
        c_start, c_goal = float(c_ends[0]), float(c_ends[1])
        if not bool(np.all(ok_ends)):
            return PlannedTrajectory(
                waypoints=np.vstack([qs, qg]),
                min_clearance_m=min(c_start, c_goal),
                planning_s=time.perf_counter() - t0,
                planner=method,
                success=False,
                iterations=0,
            )

        # Stage 1: Fast direct linear path check.
        escaping = c_start < 0.0
        output_step = min(step_rad, max(0.06, float(step_rad) * 0.5))
        traj = self._resample_polyline(
            [qs, qg], max_step_rad=output_step
        )
        direct_ok, direct_clear = self._path_clearance(
            traj,
            esdf=active_esdf,
            min_clearance_m=min_clearance_m,
            attached_radius_m=attached_radius_m,
            check_step=check_step,
            allow_escape=escaping,
        )
        if direct_ok:
            return PlannedTrajectory(
                waypoints=traj,
                min_clearance_m=min(c_start, direct_clear),
                planning_s=time.perf_counter() - t0,
                planner="direct",
                success=True,
                iterations=0,
            )

        # Stage 2: Bi-directional RRT-Connect with informed corridor + goal biasing.
        rng = np.random.default_rng(seed)
        lower, upper = self._kin.lower, self._kin.upper
        span = upper - lower
        corr_lo = np.maximum(lower, np.minimum(qs, qg) - 1.25)
        corr_hi = np.minimum(upper, np.maximum(qs, qg) + 1.25)
        corr_span = corr_hi - corr_lo

        cap_nodes = max(16, int(max_iters) * 3 + 4)
        nodes_a = np.empty((cap_nodes, self.dof), dtype=np.float64)
        nodes_b = np.empty((cap_nodes, self.dof), dtype=np.float64)
        parents_a = np.full(cap_nodes, -1, dtype=np.int64)
        parents_b = np.full(cap_nodes, -1, dtype=np.int64)
        nodes_a[0] = qs
        nodes_b[0] = qg
        start_tree = nodes_a
        count_a = 1
        count_b = 1
        swapped = False
        found_path: list[np.ndarray] | None = None
        used_iters = 0

        def _nearest(nodes: np.ndarray, count: int, target: np.ndarray) -> int:
            diffs = nodes[:count] - target
            return int(np.argmin(np.einsum("ij,ij->i", diffs, diffs)))

        def _trace(nodes: np.ndarray, parents: np.ndarray, idx: int) -> list[np.ndarray]:
            chain: list[np.ndarray] = []
            cur = idx
            while cur >= 0:
                chain.append(nodes[cur].copy())
                cur = int(parents[cur])
            chain.reverse()
            return chain

        def _extend(nodes, parents, count, target, connect, from_root):
            """Insert the collision-free prefix of an extension, in bounded steps."""
            near = 0 if from_root else _nearest(nodes, count, target)
            origin = nodes[near]
            delta = target - origin
            length = float(np.linalg.norm(delta))
            if length < 1e-9:
                return count, near, True
            n = math.ceil(length / step_rad)
            k = min(n if connect else 1, cap_nodes - count)
            if k <= 0:
                return count, near, False
            # Evaluate all substeps together. Every inserted node is also sampled.
            substeps = max(1, math.ceil((length / n) / check_step))
            leaving_start = escaping and nodes is start_tree and near == 0
            fractions = np.arange(0 if leaving_start else 1, k * substeps + 1) / (n * substeps)
            samples = origin + fractions[:, None] * delta
            valid_arr, _ = self._check_clearances(
                samples, active_esdf, attached_radius_m, min_clearance_m,
                allow_escape=leaving_start,
            )
            if leaving_start:
                samples, valid_arr = samples[1:], valid_arr[1:]
            blocked = np.flatnonzero(~valid_arr)
            if len(blocked):
                k = int(blocked[0]) // substeps
            if k == 0:
                return count, near, False
            nodes[count : count + k] = samples[substeps - 1 : k * substeps : substeps]
            parents[count : count + k] = np.arange(count - 1, count + k - 1)
            parents[count] = near
            return count + k, count + k - 1, k == n

        # Bias the first connections away from the blocked centerline, using
        # the joint with the largest transverse TCP motion. Keep partial
        # extensions in both trees for subsequent random exploration.
        mid = (qs + qg) * 0.5
        _, _, origins, axes, tcp, _ = self._kin._fk_raw(mid)
        jac = self._kin.tcp_jacobian(origins, axes, tcp)[:3]
        direction = normalize(qg - qs)
        transverse = np.eye(self.dof) - np.outer(direction, direction)
        axis = transverse[:, np.argmax(np.linalg.norm(jac @ transverse, axis=0))]
        length = max(step_rad, float(np.linalg.norm(qg - qs)))
        biases = (-0.25, 0.25, -0.60, 0.60)

        for it in range(1, max(1, int(max_iters)) + 1):
            used_iters = it
            informed = it <= len(biases)
            if informed:
                q_rand = np.clip(mid + biases[it - 1] * length * axis, lower, upper)
            else:
                u = float(rng.random())
                if u < 0.12:
                    q_rand = nodes_b[0]
                elif u < 0.56:
                    q_rand = corr_lo + rng.random(self.dof) * corr_span
                else:
                    q_rand = lower + rng.random(self.dof) * span

            before = count_a
            count_a, idx_a, reached = _extend(nodes_a, parents_a, count_a, q_rand, informed, informed)
            if count_a > before or reached:
                count_b, idx_b, joined = _extend(nodes_b, parents_b, count_b, nodes_a[idx_a], True, informed)
                if joined:
                    chain_a = _trace(nodes_a, parents_a, idx_a)
                    chain_b = _trace(nodes_b, parents_b, idx_b)
                    found_path = chain_a + chain_b[-2::-1]
                    if swapped:
                        found_path.reverse()
                    break

            # Alternate trees for balanced bidirectional expansion.
            nodes_a, nodes_b = nodes_b, nodes_a
            parents_a, parents_b = parents_b, parents_a
            count_a, count_b = count_b, count_a
            swapped = not swapped

        if found_path is None:
            return PlannedTrajectory(
                waypoints=np.vstack([qs, qg]),
                min_clearance_m=min(c_start, c_goal),
                planning_s=time.perf_counter() - t0,
                planner=method,
                success=False,
                iterations=used_iters,
            )

        # Stage 3: Shortcutting + CHOMP-lite ESDF gradient smoothing.
        if smooth:
            shortcut = self._shortcut_path(
                found_path,
                esdf=active_esdf,
                min_clearance_m=min_clearance_m,
                attached_radius_m=attached_radius_m,
                check_step=check_step,
                rng=rng,
                allow_escape=escaping,
            )
            dense = self._resample_polyline(
                shortcut,
                max_step_rad=max(0.08, float(step_rad) * 0.55),
                min_points=min(8, max(2, len(shortcut))),
                max_points=48,
            )
            smoothed = self._chomp_lite_smooth(
                dense,
                esdf=active_esdf,
                min_clearance_m=min_clearance_m,
                attached_radius_m=attached_radius_m,
                check_step=check_step,
                allow_escape=escaping,
            )
            # Smoothing introduces a small bend at almost every sample. The
            # controller has to issue at least one command per bend. Retain
            # only bends needed to carry the payload around obstacles.
            smoothed = self._shortcut_path(
                list(smoothed), esdf=active_esdf, min_clearance_m=min_clearance_m,
                attached_radius_m=attached_radius_m, check_step=check_step,
                allow_escape=escaping,
            )
        else:
            smoothed = np.asarray(found_path, dtype=np.float64)

        # Stage 4: Final velocity-bounded resampling + clearance verification.
        traj = self._resample_polyline(smoothed, max_step_rad=output_step)
        ok_final, final_clear = self._path_clearance(
            traj,
            esdf=active_esdf,
            min_clearance_m=min_clearance_m,
            attached_radius_m=attached_radius_m,
            check_step=check_step,
            allow_escape=escaping,
        )
        if not ok_final:
            # Fallback to raw collision-verified RRT-Connect waypoints if resampling drifted.
            traj = self._resample_polyline(found_path, max_step_rad=output_step)
            ok_final, final_clear = self._path_clearance(
                traj,
                esdf=active_esdf,
                min_clearance_m=min_clearance_m,
                attached_radius_m=attached_radius_m,
                check_step=check_step,
                allow_escape=escaping,
            )

        return PlannedTrajectory(
            waypoints=traj,
            min_clearance_m=final_clear,
            planning_s=time.perf_counter() - t0,
            planner=method,
            success=ok_final,
            iterations=used_iters,
        )

    def plan_cartesian_waypoints(
        self,
        poses: list[Transform] | tuple[Transform, ...],
        q_start: np.ndarray,
        *,
        esdf: OccupancyESDF | None = None,
        min_clearance_m: float = 0.008,
        attached_radius_m: float = 0.0,
        max_iters: int = 600,
        step_rad: float = 0.18,
        smooth: bool = True,
        seed: int = 0,
        pos_tol_m: float = 0.008,
        rot_tol_rad: float = 0.08,
        position_only: bool = False,
        ik_restarts: int = 10,
    ) -> PlannedTrajectory:
        """Plan a smooth collision-free joint trajectory visiting a sequence of SE(3) poses."""
        t0 = time.perf_counter()
        active_esdf = self.esdf if esdf is None else esdf
        q_curr = np.asarray(q_start, dtype=np.float64).reshape(self.dof)
        methods = []
        if not poses:
            c = self.state_clearance(
                q_curr, esdf=active_esdf, attached_radius_m=attached_radius_m
            )
            return PlannedTrajectory(
                waypoints=np.vstack([q_curr, q_curr]),
                min_clearance_m=c,
                planning_s=time.perf_counter() - t0,
                planner="+".join(["cartesian", *methods]),
                success=c >= min_clearance_m,
                iterations=0,
            )

        all_waypoints: list[np.ndarray] = [q_curr.copy()]
        min_clear = float("inf")
        total_iters = 0

        for idx, pose in enumerate(poses):
            q_goal, ik_ok, _ = self.solve_ik(
                pose,
                q_curr,
                esdf=active_esdf,
                min_clearance_m=min_clearance_m,
                attached_radius_m=attached_radius_m,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=rot_tol_rad,
                position_only=position_only,
                restarts=ik_restarts,
                seed=seed + idx * 17,
            )
            if not ik_ok:
                return PlannedTrajectory(
                    waypoints=np.asarray(all_waypoints, dtype=np.float64),
                    min_clearance_m=min(min_clear, -1.0),
                    planning_s=time.perf_counter() - t0,
                    planner="+".join(["cartesian", *methods]),
                    success=False,
                    iterations=total_iters,
                )
            seg = self.plan(
                q_curr,
                q_goal,
                esdf=active_esdf,
                min_clearance_m=min_clearance_m,
                attached_radius_m=attached_radius_m,
                max_iters=max_iters,
                step_rad=step_rad,
                smooth=smooth,
                seed=seed + idx * 31,
            )
            if seg.planner not in methods:
                methods.append(seg.planner)
            total_iters += seg.iterations
            min_clear = min(min_clear, seg.min_clearance_m)
            if not seg.success:
                return PlannedTrajectory(
                    waypoints=np.asarray(all_waypoints, dtype=np.float64),
                    min_clearance_m=min_clear,
                    planning_s=time.perf_counter() - t0,
                    planner="+".join(["cartesian", *methods]),
                    success=False,
                    iterations=total_iters,
                )
            for wp in seg.waypoints[1:]:
                all_waypoints.append(wp.copy())
            q_curr = seg.waypoints[-1].copy()

        return PlannedTrajectory(
            waypoints=np.asarray(all_waypoints, dtype=np.float64),
            min_clearance_m=min_clear,
            planning_s=time.perf_counter() - t0,
            planner="+".join(["cartesian", *methods]),
            success=True,
            iterations=total_iters,
        )


def _write_chain(kin: _SerialKinematics, folder: Path) -> tuple[str, str, str]:
    """Represent the HAL serial chain as URDF cylinders with round end caps."""
    from scipy.spatial.transform import Rotation

    def xyz(v: np.ndarray) -> str:
        return " ".join(map(str, v))

    robot = ET.Element("robot", name="serial_arm")
    srdf = ET.Element("robot", name="serial_arm")
    links = [ET.SubElement(robot, "link", name="base")]
    for i, spec in enumerate(kin.morphology.arm_joints):
        link = f"link_{i}"
        links.append(ET.SubElement(robot, "link", name=link))
        parent = links[i].get("name")
        joint = ET.SubElement(robot, "joint", name=spec.name,
                              type="prismatic" if kin._j_is_prismatic[i] else "revolute")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=link)
        rpy = Rotation.from_matrix(spec.origin.R).as_euler("xyz")
        ET.SubElement(joint, "origin", xyz=xyz(spec.origin.p), rpy=xyz(rpy))
        ET.SubElement(joint, "axis", xyz=xyz(kin._j_axes[i]))
        ET.SubElement(joint, "limit", lower=str(spec.lower), upper=str(spec.upper),
                      effort="1", velocity=str(spec.max_velocity))
        ET.SubElement(srdf, "disable_collisions", link1=parent, link2=link, reason="Adjacent")

    # The shared clearance audit also tests moving links against the fixed base.
    for i in kin._moving_cap_indices:
        cap = kin.capsules[i]
        link = links[kin._cap_frame_idx[i]]
        delta = cap.p1 - cap.p0
        length = float(np.linalg.norm(delta))
        if length > 1e-9:
            yaw = math.atan2(delta[1], delta[0])
            pitch = math.atan2(np.hypot(*delta[:2]), delta[2])
            body = ET.SubElement(link, "collision")
            ET.SubElement(body, "origin", xyz=xyz((cap.p0 + cap.p1) * 0.5), rpy=f"0 {pitch} {yaw}")
            ET.SubElement(ET.SubElement(body, "geometry"), "cylinder",
                          radius=str(cap.radius), length=str(length))
        for point in ((cap.p0, cap.p1) if length > 1e-9 else (cap.p0,)):
            body = ET.SubElement(link, "collision")
            ET.SubElement(body, "origin", xyz=xyz(point))
            ET.SubElement(ET.SubElement(body, "geometry"), "sphere", radius=str(cap.radius))

    urdf_path, srdf_path = folder / "arm.urdf", folder / "arm.srdf"
    ET.ElementTree(robot).write(urdf_path)
    ET.ElementTree(srdf).write(srdf_path)
    return str(urdf_path), str(srdf_path), links[-1].get("name")


class MPLibPlanner(MotionPlanner):
    """Optional MPLib backend with the same capsule audit as MotionPlanner.

    With no URDF, build a temporary robot description from the HAL morphology.
    Only initialization can opt into a plain RRT fallback. A failed native
    query or a rejected path stays a failed MPLib result.
    """

    def __init__(
        self,
        morphology: RobotMorphology,
        *,
        urdf_path: str | None = None,
        srdf_path: str | None = None,
        move_group: str | None = None,
        esdf: OccupancyESDF | None = None,
        allow_fallback: bool = False,
        point_cloud: np.ndarray | None = None,
        voxel_size: float = 0.015,
        **planner_kwargs: Any,
    ) -> None:
        if point_cloud is not None:
            if esdf is not None:
                raise ValueError("Specify either point_cloud or esdf")
            esdf = ESDFBuilder.build(point_cloud, voxel_size=voxel_size)
        super().__init__(morphology, esdf=esdf)
        self.last_error: str | None = None
        self._mplib = None
        try:
            import mplib
            from scipy.spatial.transform import Rotation

            # The 0.1.1 binary binding can segfault on construction with NumPy 2.
            if mplib.__version__ == "0.1.1" and np.lib.NumpyVersion(np.__version__) >= "2.0.0":
                raise RuntimeError("MPLib 0.1.1 needs a compatible NumPy 1.x environment")
            urdf = urdf_path or morphology.metadata.get("urdf_path")
            srdf = srdf_path or morphology.metadata.get("srdf_path", "")
            group = move_group or morphology.wrist_body_name or morphology.metadata.get("move_group")
            with TemporaryDirectory() as tmp:
                if not urdf:
                    urdf, srdf, group = _write_chain(self._kin, Path(tmp))
                if not group:
                    raise ValueError("An external URDF requires a move_group end link")
                if not Path(urdf).is_file() or (srdf and not Path(srdf).is_file()):
                    raise FileNotFoundError(f"Missing robot description: {urdf!s}, {srdf!s}")
                backend = mplib.Planner(urdf=str(urdf), srdf=str(srdf or ""),
                                        move_group=str(group), **planner_kwargs)
            rot = Rotation.from_matrix(morphology.base_pose.R).as_quat()
            backend.set_base_pose(np.r_[morphology.base_pose.p, rot[3], rot[:3]])
            names = list(backend.robot.get_move_group_joint_names())
            if names != [j.name for j in morphology.arm_joints]:
                raise ValueError(f"MPLib move group does not match the arm joint order: {names}")
            self._mplib = backend
        except (ImportError, OSError, ValueError, RuntimeError, AttributeError, TypeError) as exc:
            if not allow_fallback:
                raise
            self.last_error = f"{type(exc).__name__}: {exc}"

    def _sync_esdf(self, esdf: OccupancyESDF | None, margin: float) -> bool:
        if esdf is None or not np.any(esdf.occupied):
            return False
        h = float(esdf.voxel_size)
        # Encode the requested margin in the cloud itself. Increasing only the
        # native point radius can leave gaps after MPLib voxelizes the cloud.
        pts = esdf.origin + (np.argwhere(esdf.esdf_m <= margin) + 0.5) * h
        self._mplib.update_point_cloud(pts, radius=h)
        return True

    def plan(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        *,
        esdf: OccupancyESDF | None = None,
        min_clearance_m: float = 0.008,
        attached_radius_m: float = 0.0,
        max_iters: int = 600,
        step_rad: float = 0.18,
        smooth: bool = True,
        seed: int = 0,
    ) -> PlannedTrajectory:
        """Include cloud upload, TOPP, and the shared trajectory audit in planning_s.

        MPLib 0.1.1 exposes a wall-clock budget, not an iteration or RNG control.
        The seed is used only by the optional RUA fallback.
        """
        t0 = time.perf_counter()
        if self._mplib is None:
            fallback = super().plan(q_start, q_goal, esdf=esdf, min_clearance_m=min_clearance_m,
                                    attached_radius_m=attached_radius_m, max_iters=max_iters,
                                    step_rad=step_rad, smooth=False, seed=seed)
            return replace(fallback, planner=f"fallback:{fallback.planner}",
                           planning_s=time.perf_counter() - t0)

        self.last_error = None
        active_esdf = self.esdf if esdf is None else esdf
        qs = np.asarray(q_start, dtype=np.float64).reshape(self.dof)
        qg = np.asarray(q_goal, dtype=np.float64).reshape(self.dof)
        waypoints = np.vstack([qs, qg])
        ok, min_c = False, -1.0
        try:
            if not math.isfinite(step_rad) or step_rad <= 0.0:
                raise ValueError("step_rad must be finite and positive")
            if not (self._within_limits(qs) and self._within_limits(qg)):
                raise ValueError("Start or goal outside joint limits")
            cloud = self._sync_esdf(active_esdf, min_clearance_m)
            if attached_radius_m > 0.0:
                pose = np.r_[self.morphology.hand.tcp_offset, 1., 0., 0., 0.]
                self._mplib.update_attached_sphere(float(attached_radius_m), pose)
            result = self._mplib.plan_qpos_to_qpos(
                [qg.copy()], qs.copy(),
                time_step=max(0.01, float(step_rad) * 0.2),
                rrt_range=float(step_rad),
                planning_time=max(0.1, float(max_iters) * 0.002),
                no_simplification=not smooth,
                use_point_cloud=cloud,
                use_attach=attached_radius_m > 0.0,
            )
            if result.get("status") != "Success":
                raise RuntimeError(str(result.get("status", "Missing MPLib status")))
            path = np.asarray(result["position"], dtype=np.float64)
            if path.ndim != 2 or path.shape[1] != self.dof or len(path) < 2:
                raise ValueError("Invalid MPLib path dimensions")
            if not np.allclose(path[[0, -1]], waypoints, atol=1e-5, rtol=0):
                raise ValueError("MPLib path endpoints differ from request")
            if not self._within_limits(path):
                raise ValueError("MPLib path outside joint limits")
            waypoints = path
            ok, min_c = self._path_clearance(
                path, esdf=active_esdf, min_clearance_m=min_clearance_m,
                attached_radius_m=attached_radius_m, check_step=0.01,
            )
            if not ok:
                self.last_error = f"Path clearance {min_c:.6f} m below {min_clearance_m:.6f} m"
        except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, IndexError, AssertionError) as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
        return PlannedTrajectory(waypoints=waypoints, min_clearance_m=min_c,
                                 planning_s=time.perf_counter() - t0, planner="mplib",
                                 success=ok, iterations=0)
