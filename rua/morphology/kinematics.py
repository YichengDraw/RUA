"""Pure-NumPy forward kinematics, analytical Jacobian, capsules, and active-set DLS IK.

Zero simulator dependencies: operates strictly on ``RobotMorphology`` from ``rua.types``.
"""

from __future__ import annotations

import numpy as np

from rua.types import RobotMorphology, Transform, normalize, rodrigues, rot_to_rotvec


def _orthonormal_tcp_frame(approach_axis: np.ndarray, closing_axis: np.ndarray) -> np.ndarray:
    """Build a right-handed 3x3 wrist-to-TCP rotation matrix.

    Columns in wrist frame:
      col 0 (+X): binormal = closing x approach
      col 1 (+Y): closing_axis (orthogonalized against approach)
      col 2 (+Z): approach_axis
    """
    z = normalize(np.asarray(approach_axis, dtype=np.float64).reshape(3))
    c = np.asarray(closing_axis, dtype=np.float64).reshape(3)
    c_proj = c - float(np.dot(c, z)) * z
    if float(np.linalg.norm(c_proj)) < 1e-8:
        ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        c_proj = ref - float(np.dot(ref, z)) * z
    y = normalize(c_proj)
    x = normalize(np.cross(y, z))
    return np.column_stack((x, y, z))


class KinematicChain:
    """Serial kinematic chain built from ``RobotMorphology`` (pure NumPy)."""

    def __init__(self, morphology: RobotMorphology) -> None:
        self.morphology = morphology
        self.dof = morphology.dof
        self.lower = morphology.lower_limits.copy()
        self.upper = morphology.upper_limits.copy()
        self._axes = np.asarray(
            [normalize(j.axis) for j in morphology.arm_joints], dtype=np.float64
        ).reshape(self.dof, 3)
        self._prismatic = np.array(
            [j.joint_type == "prismatic" for j in morphology.arm_joints], dtype=bool
        )
        self._origins = tuple(j.origin for j in morphology.arm_joints)
        self._R_wrist_tcp = _orthonormal_tcp_frame(
            morphology.hand.approach_axis, morphology.hand.closing_axis
        )
        wrist_tf = morphology.metadata.get("wrist_transform")
        if isinstance(wrist_tf, Transform):
            self._wrist_tf = wrist_tf
        elif wrist_tf is not None:
            self._wrist_tf = Transform.from_matrix(np.asarray(wrist_tf, dtype=np.float64))
        else:
            self._wrist_tf = Transform.identity()

    def _validate_q(self, q: np.ndarray) -> np.ndarray:
        arr = np.asarray(q, dtype=np.float64).reshape(-1)
        if arr.shape != (self.dof,):
            raise ValueError(f"expected joint vector of length {self.dof}, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("joint vector must be finite")
        return arr

    def _fk_internal(
        self, q: np.ndarray, tcp_local: np.ndarray | None = None
    ) -> tuple[Transform, list[Transform], np.ndarray, np.ndarray]:
        q_arr = self._validate_q(q)
        T = self.morphology.base_pose
        link_transforms: list[Transform] = []
        joint_positions = np.empty((self.dof, 3), dtype=np.float64)
        joint_axes_world = np.empty((self.dof, 3), dtype=np.float64)

        for i in range(self.dof):
            T_origin = T @ self._origins[i]
            joint_positions[i] = T_origin.p
            axis_local = self._axes[i]
            joint_axes_world[i] = T_origin.R @ axis_local
            qi = float(q_arr[i])
            if self._prismatic[i]:
                T = Transform(T_origin.p + joint_axes_world[i] * qi, T_origin.R)
            else:
                R_motion = rodrigues(axis_local, qi)
                T = Transform(T_origin.p, T_origin.R @ R_motion)
            link_transforms.append(T)

        T_wrist = (link_transforms[-1] if self.dof else self.morphology.base_pose) @ self._wrist_tf
        offset = (
            self.morphology.hand.tcp_offset
            if tcp_local is None
            else np.asarray(tcp_local, dtype=np.float64).reshape(3)
        )
        p_tcp = T_wrist.p + T_wrist.R @ offset
        R_tcp = T_wrist.R @ self._R_wrist_tcp
        return Transform(p_tcp, R_tcp), link_transforms, joint_positions, joint_axes_world

    def forward_kinematics(
        self, q: np.ndarray, *, tcp_local: np.ndarray | None = None
    ) -> tuple[Transform, list[Transform]]:
        """Compute world-frame TCP transform and per-link transforms ``[T_0, ..., T_{dof-1}]``."""
        T_tcp, link_transforms, _, _ = self._fk_internal(q, tcp_local=tcp_local)
        return T_tcp, link_transforms

    def link_capsules_world(
        self, q: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Return world-frame ``(p0, p1, radius)`` for every ``LinkCapsule`` in the morphology."""
        _, link_transforms, _, _ = self._fk_internal(q)
        T_wrist = (link_transforms[-1] if self.dof else self.morphology.base_pose) @ self._wrist_tf
        out: list[tuple[np.ndarray, np.ndarray, float]] = []
        for cap in self.morphology.capsules:
            if cap.link_index < 0:
                T = self.morphology.base_pose
            elif cap.link_index < self.dof:
                T = link_transforms[cap.link_index]
            else:
                T = T_wrist
            out.append((T.apply(cap.p0), T.apply(cap.p1), float(cap.radius)))
        return out

    def jacobian(
        self, q: np.ndarray, tcp_local: np.ndarray | None = None
    ) -> np.ndarray:
        """Exact ``(6, dof)`` analytical world-frame geometric Jacobian ``[J_v; J_w]``."""
        T_tcp, _, joint_positions, joint_axes_world = self._fk_internal(
            q, tcp_local=tcp_local
        )
        J = np.zeros((6, self.dof), dtype=np.float64)
        p_tcp = T_tcp.p
        for i in range(self.dof):
            w = joint_axes_world[i]
            if self._prismatic[i]:
                J[:3, i] = w
            else:
                J[:3, i] = np.cross(w, p_tcp - joint_positions[i])
                J[3:, i] = w
        return J

    def _orientation_error(
        self,
        R_cur: np.ndarray,
        R_target: np.ndarray,
        J_rot: np.ndarray,
        free_yaw: bool,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        if not free_yaw:
            e_rot = rot_to_rotvec(R_target @ R_cur.T)
            return e_rot, float(np.linalg.norm(e_rot)), J_rot

        z_cur = R_cur[:, 2]
        z_des = R_target[:, 2]
        dot = float(np.clip(np.dot(z_cur, z_des), -1.0, 1.0))
        angle = float(np.arccos(dot))
        cross = np.cross(z_cur, z_des)
        cnorm = float(np.linalg.norm(cross))
        if cnorm > 1e-8:
            e_rot = (angle / cnorm) * cross
        elif dot < 0.0:
            ref = np.array([1.0, 0.0, 0.0]) if abs(z_cur[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            ortho = normalize(np.cross(z_cur, ref))
            e_rot = np.pi * ortho
        else:
            e_rot = np.zeros(3, dtype=np.float64)
        # Project out rotations around the current approach axis so yaw stays free.
        P_perp = np.eye(3, dtype=np.float64) - np.outer(z_cur, z_cur)
        return e_rot, angle, P_perp @ J_rot

    def _solve_single_start(
        self,
        target_pose: Transform,
        q_start: np.ndarray,
        *,
        pos_tol: float,
        rot_tol: float,
        max_iters: int,
        rot_weight: float,
        damping: float,
        free_yaw: bool,
        tcp_local: np.ndarray | None,
        step_limit: float,
    ) -> tuple[np.ndarray, float, float, bool]:
        q = np.clip(q_start.astype(np.float64, copy=True), self.lower, self.upper)
        eye = np.eye(self.dof, dtype=np.float64)
        best_q = q.copy()
        best_pos_err = float("inf")
        best_rot_err = float("inf")
        best_cost = float("inf")
        lam = float(max(damping, 1e-6))

        for _ in range(max_iters):
            T_tcp, _, joint_positions, joint_axes_world = self._fk_internal(
                q, tcp_local=tcp_local
            )
            e_pos = target_pose.p - T_tcp.p
            pos_err = float(np.linalg.norm(e_pos))

            J = np.zeros((6, self.dof), dtype=np.float64)
            for i in range(self.dof):
                w = joint_axes_world[i]
                if self._prismatic[i]:
                    J[:3, i] = w
                else:
                    J[:3, i] = np.cross(w, T_tcp.p - joint_positions[i])
                    J[3:, i] = w

            e_rot, rot_err, J_rot = self._orientation_error(
                T_tcp.R, target_pose.R, J[3:], free_yaw
            )
            cost = pos_err * pos_err + (rot_weight * rot_err) ** 2
            if cost < best_cost:
                best_cost = cost
                best_q = q.copy()
                best_pos_err = pos_err
                best_rot_err = rot_err
            if pos_err <= pos_tol and rot_err <= rot_tol:
                return q, pos_err, rot_err, True

            r = np.concatenate((e_pos, rot_weight * e_rot))
            Jw = np.vstack((J[:3], rot_weight * J_rot))
            g = Jw.T @ r

            # Active-set projection for joints pushing outward against their limits.
            blocked = ((q <= self.lower + 1e-6) & (g < 0.0)) | (
                (q >= self.upper - 1e-6) & (g > 0.0)
            )
            if np.any(blocked):
                Jw = Jw.copy()
                Jw[:, blocked] = 0.0
                g = g.copy()
                g[blocked] = 0.0

            if float(np.linalg.norm(g)) < 1e-10:
                break

            dq = np.linalg.solve(Jw.T @ Jw + (lam * lam) * eye, g)
            max_step = float(np.max(np.abs(dq)))
            if max_step < 1e-8:
                break
            if max_step > step_limit:
                dq = dq * (step_limit / max_step)

            # Lightweight merit check to keep Levenberg-Marquardt monotonic near singularities.
            accepted = False
            scale = 1.0
            for _ in range(3):
                q_cand = np.clip(q + scale * dq, self.lower, self.upper)
                T_cand, _, _, _ = self._fk_internal(q_cand, tcp_local=tcp_local)
                cand_pos = float(np.linalg.norm(target_pose.p - T_cand.p))
                _, cand_rot, _ = self._orientation_error(
                    T_cand.R, target_pose.R, J[3:], free_yaw
                )
                cand_cost = cand_pos * cand_pos + (rot_weight * cand_rot) ** 2
                if cand_cost <= cost * 1.02 + 1e-12:
                    q = q_cand
                    lam = max(damping * 0.5, lam * 0.7)
                    accepted = True
                    break
                scale *= 0.5
            if not accepted:
                lam = min(1.0, lam * 2.5)
                if lam >= 1.0:
                    break

        T_final, _, _, _ = self._fk_internal(best_q, tcp_local=tcp_local)
        pos_err = float(np.linalg.norm(target_pose.p - T_final.p))
        _, rot_err, _ = self._orientation_error(
            T_final.R, target_pose.R, np.zeros((3, self.dof)), free_yaw
        )
        converged = pos_err <= pos_tol and rot_err <= rot_tol
        return best_q, pos_err, rot_err, converged

    def inverse_kinematics(
        self,
        target_pose: Transform,
        q_init: np.ndarray | None = None,
        *,
        pos_tol: float = 1e-3,
        rot_tol: float = 1e-2,
        max_iters: int = 80,
        rot_weight: float = 0.35,
        damping: float = 0.02,
        free_yaw: bool = False,
        tcp_local: np.ndarray | None = None,
        restarts: int = 5,
        step_limit: float = 0.35,
    ) -> tuple[np.ndarray, float, float, bool]:
        """Active-set joint-limited damped least-squares IK with multi-start retry."""
        lo_sample = np.maximum(self.lower, -np.pi)
        hi_sample = np.minimum(self.upper, np.pi)
        mid = 0.5 * (lo_sample + hi_sample)

        if q_init is None:
            if self.morphology.home_q is not None and len(self.morphology.home_q) == self.dof:
                q0 = np.asarray(self.morphology.home_q, dtype=np.float64).copy()
            else:
                q0 = mid.copy()
        else:
            q0 = self._validate_q(q_init)

        starts: list[np.ndarray] = [q0]
        if self.dof and restarts > 0:
            if float(np.linalg.norm(q0 - mid)) > 0.05:
                starts.append(mid)
            rng = np.random.default_rng(137)
            while len(starts) < 1 + restarts:
                starts.append(rng.uniform(lo_sample, hi_sample))

        best_q = np.clip(q0, self.lower, self.upper)
        best_pos = float("inf")
        best_rot = float("inf")
        best_cost = float("inf")

        for idx, start in enumerate(starts):
            q_sol, pos_err, rot_err, ok = self._solve_single_start(
                target_pose,
                start,
                pos_tol=pos_tol,
                rot_tol=rot_tol,
                max_iters=max_iters if idx == 0 else max(40, max_iters // 2),
                rot_weight=rot_weight,
                damping=damping,
                free_yaw=free_yaw,
                tcp_local=tcp_local,
                step_limit=step_limit,
            )
            if ok:
                return q_sol, pos_err, rot_err, True
            cost = pos_err * pos_err + (rot_weight * rot_err) ** 2
            if cost < best_cost:
                best_cost = cost
                best_q, best_pos, best_rot = q_sol, pos_err, rot_err

        return best_q, best_pos, best_rot, False
