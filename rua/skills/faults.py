"""G14 S0 Atomic Skills: Blind-Body (Zero-URDF) Self-Probing & Stacked Fault Survival.

Zero simulator privileges, zero URDF/FK assumptions, pure stdlib + NumPy (Zone 1).
All skills operate causally on joint encoders, noisy end-effector/object observations,
and motor command history at 500 Hz.

Atomic skills exported:
  - probe_kinematics_blind: bidirectional 2% excitation + ridge empirical Jacobian
  - update_local_jacobian:  damped Broyden/RLS online Jacobian tracking
  - detect_fault_and_mask:  3-stage healthy -> suspect -> masked fault detector
  - reduced_dof_solve:      masked damped least-squares IK + PatchSlot
  - fist_push_to_goal:      non-prehensile closed-loop pushing with locked gripper + PatchSlot
  - fist_turn_valve:        tangential multi-stroke valve turning with locked gripper + PatchSlot
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rua.skills.card import Action, Observation, Param, PatchSlot, Port, SkillCard, SkillState


def _ridge_jacobian(dq: np.ndarray, dx: np.ndarray, lam: float = 1e-3) -> np.ndarray:
    """Compute empirical Jacobian J = dX dQ^T (dQ dQ^T + lam^2 I)^-1."""
    # dq: (n, m), dx: (3, m)
    n = dq.shape[0]
    gram = dq @ dq.T + (lam * lam) * np.eye(n, dtype=np.float64)
    return (dx @ dq.T) @ np.linalg.inv(gram)


class ProbeKinematicsBlindSkill:
    """Zero-URDF empirical Jacobian discovery via small bidirectional joint probes."""

    card = SkillCard(
        name="probe_kinematics_blind",
        revision=1,
        abi=1,
        description="Estimate 3xN end-effector Jacobian without URDF via small bidirectional joint excitation.",
        tags=("blind", "zero_urdf", "calibration", "jacobian", "g14"),
        requires=("arm_joints", "ee_pose_sensor"),
        inputs=(
            Port("q", ("nq",), unit="rad", frame="joint"),
            Port("ee_pos", (3,), unit="m", frame="world"),
        ),
        outputs=(
            Port("q_cmd", ("nq",), unit="rad", frame="joint"),
            Port("jacobian", (3, "nq"), unit="m/rad", frame="world"),
            Port("probe_done", (1,), unit="bool", frame="world"),
        ),
        state=(),
        params=(
            Param("probe_amp_rad", 0.045, 0.01, 0.12, "rad"),
            Param("settle_ticks", 38.0, 5.0, 80.0, "ticks"),
            Param("ridge_lambda", 1e-3, 1e-5, 0.1, "1"),
        ),
        resources=("arm",),
        done="probe_complete",
        budget_us=120,
        regressions=("test_blind_jacobian_probe",),
        core_bytes=1680,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        caps = capabilities or {}
        nq = int(caps.get("arm_dof", 7))
        return SkillState(
            values={
                "q0": np.zeros(nq, dtype=np.float64),
                "ee0": np.zeros(3, dtype=np.float64),
                "J": np.zeros((3, nq), dtype=np.float64),
                "dq_buf": np.zeros((nq, 2 * nq), dtype=np.float64),
                "dx_buf": np.zeros((3, 2 * nq), dtype=np.float64),
                "q_plus": np.zeros(nq, dtype=np.float64),
                "ee_plus": np.zeros(3, dtype=np.float64),
                "joint_mask": np.ones(nq, dtype=np.float64),
            },
            scalars={"nq": float(nq), "step": 0.0, "sample_idx": 0.0},
            flags={"init": False, "done": False},
        )

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        q = np.asarray(obs.values["q"], dtype=np.float64).ravel()
        ee = np.asarray(obs.values["ee_pos"], dtype=np.float64).ravel()[:3]
        nq = q.shape[0]
        amp = float(params[0])
        settle = max(4, int(round(params[1])))
        lam = float(params[2])

        if not state.flags["init"] or state.values["q0"].shape[0] != nq:
            state.values["q0"] = q.copy()
            state.values["ee0"] = ee.copy()
            state.values["J"] = np.zeros((3, nq), dtype=np.float64)
            state.values["dq_buf"] = np.zeros((nq, 2 * nq), dtype=np.float64)
            state.values["dx_buf"] = np.zeros((3, 2 * nq), dtype=np.float64)
            state.values["joint_mask"] = np.ones(nq, dtype=np.float64)
            state.scalars["step"] = 0.0
            state.scalars["sample_idx"] = 0.0
            state.flags["init"] = True
            state.flags["done"] = False

        if state.flags["done"]:
            return Action(
                values={
                    "q_cmd": q.copy(),
                    "jacobian": state.values["J"].copy(),
                    "joint_mask": state.values["joint_mask"].copy(),
                    "probe_done": np.array([1.0]),
                },
                status="done",
                reason="probe_complete",
            )

        t = int(state.scalars["step"])
        per_joint = 2 * settle
        j_idx = t // per_joint
        local = t % per_joint
        q0 = state.values["q0"]
        q_cmd = q0.copy()

        if j_idx < nq:
            if local < settle:
                q_cmd[j_idx] = q0[j_idx] + amp
                if local == settle - 1:
                    state.values["q_plus"] = q.copy()
                    state.values["ee_plus"] = ee.copy()
                    k = int(state.scalars["sample_idx"])
                    state.values["dq_buf"][:, k] = q - q0
                    state.values["dx_buf"][:, k] = ee - state.values["ee0"]
                    state.scalars["sample_idx"] = float(k + 1)
            else:
                q_cmd[j_idx] = q0[j_idx] - amp
                if local == per_joint - 1:
                    k = int(state.scalars["sample_idx"])
                    dq_bi = state.values["q_plus"] - q
                    dx_bi = state.values["ee_plus"] - ee
                    state.values["dq_buf"][:, k] = dq_bi
                    state.values["dx_buf"][:, k] = dx_bi
                    state.scalars["sample_idx"] = float(k + 1)
                    # Immediate frozen-joint detection during blind probing (only if truly immobile)
                    if abs(dq_bi[j_idx]) < 0.0012:
                        state.values["joint_mask"][j_idx] = 0.0
                        state.values["J"][:, j_idx] = 0.0
                    else:
                        state.values["J"][:, j_idx] = dx_bi / dq_bi[j_idx]
            state.scalars["step"] = float(t + 1)
            return Action(
                values={
                    "q_cmd": q_cmd,
                    "jacobian": state.values["J"].copy(),
                    "joint_mask": state.values["joint_mask"].copy(),
                    "probe_done": np.array([0.0]),
                },
                status="running",
                reason=f"probing_joint_{j_idx}",
            )

        # Final ridge refinement across all collected bidirectional pairs
        m = int(state.scalars["sample_idx"])
        if m >= nq:
            J_ridge = _ridge_jacobian(
                state.values["dq_buf"][:, :m], state.values["dx_buf"][:, :m], lam=lam
            )
            # Zero columns for any joint found frozen during probing
            J_ridge = J_ridge * state.values["joint_mask"][None, :]
            state.values["J"] = J_ridge
        state.flags["done"] = True
        return Action(
            values={
                "q_cmd": q0.copy(),
                "jacobian": state.values["J"].copy(),
                "joint_mask": state.values["joint_mask"].copy(),
                "probe_done": np.array([1.0]),
            },
            status="done",
            reason="probe_complete",
        )


class UpdateLocalJacobianSkill:
    """Online forgetting-factor RLS Jacobian tracker for zero-URDF blind manipulation."""

    card = SkillCard(
        name="update_local_jacobian",
        revision=1,
        abi=1,
        description="Recursively update empirical Jacobian from live sensor motion via forgetting-factor RLS.",
        tags=("blind", "jacobian", "adaptive", "g14"),
        requires=("arm_joints", "ee_pose_sensor"),
        inputs=(
            Port("q", ("nq",), unit="rad", frame="joint"),
            Port("ee_pos", (3,), unit="m", frame="world"),
            Port("jacobian", (3, "nq"), unit="m/rad", frame="world"),
        ),
        outputs=(Port("jacobian", (3, "nq"), unit="m/rad", frame="world"),),
        state=(),
        params=(
            Param("alpha", 0.35, 0.05, 1.0, "1"),
            Param("min_dq_norm", 2e-3, 1e-4, 5e-2, "rad"),
            Param("damping", 2e-3, 1e-6, 1e-1, "1"),
        ),
        resources=(),
        budget_us=85,
        regressions=("test_broyden_jacobian_update",),
        core_bytes=1080,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(flags={"has_prev": False})

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        q = np.asarray(obs.values["q"], dtype=np.float64).ravel()
        ee = np.asarray(obs.values["ee_pos"], dtype=np.float64).ravel()[:3]
        J = np.asarray(obs.values["jacobian"], dtype=np.float64).copy()
        mask = obs.values.get("joint_mask")
        alpha, min_dq, damp = float(params[0]), float(params[1]), float(params[2])
        nq = q.shape[0]

        if not state.flags["has_prev"] or "J" not in state.values or state.values["J"].shape != J.shape:
            state.values["q_prev"] = q.copy()
            state.values["ee_prev"] = ee.copy()
            state.values["J"] = J.copy()
            state.values["P"] = np.eye(nq, dtype=np.float64) * 0.5
            state.flags["has_prev"] = True
            return Action(values={"jacobian": J}, status="running")

        if np.linalg.norm(state.values["J"]) < 1e-9 and np.linalg.norm(J) > 1e-9:
            state.values["J"] = J.copy()
        J_cur = state.values["J"]
        P = state.values["P"]

        dq = q - state.values["q_prev"]
        if mask is not None:
            dq = dq * np.asarray(mask, dtype=np.float64).ravel()[:nq]
        dx = ee - state.values["ee_prev"]
        dq_norm = float(np.linalg.norm(dq))
        if dq_norm >= min_dq:
            pred = J_cur @ dq
            err = dx - pred
            if float(np.linalg.norm(err)) <= 1.2 * dq_norm + 0.008:
                # Forgetting-factor Recursive Least Squares (handles multi-axis rotation cleanly!)
                beta = max(0.92, 1.0 - 0.08 * alpha)
                Pdq = P @ dq
                denom = beta + float(dq @ Pdq) + damp
                gain = Pdq / denom
                J_cur = J_cur + alpha * np.outer(err, gain)
                P = (P - np.outer(gain, Pdq)) / beta
                # Keep covariance well-conditioned
                P = np.clip(P, -2.0, 2.0)
                col_norms = np.linalg.norm(J_cur, axis=0)
                too_big = col_norms > 1.4
                if np.any(too_big):
                    J_cur[:, too_big] *= 1.4 / col_norms[too_big]
                state.values["J"] = J_cur
                state.values["P"] = P
            state.values["q_prev"] = q.copy()
            state.values["ee_prev"] = ee.copy()

        return Action(values={"jacobian": state.values["J"].copy()}, status="running")


class DetectFaultAndMaskSkill:
    """Causal 3-stage fault detector (healthy -> suspect -> masked) from encoder residuals."""

    card = SkillCard(
        name="detect_fault_and_mask",
        revision=1,
        abi=1,
        description="Detect frozen joints and welded/locked grippers from command-vs-encoder residuals.",
        tags=("fault", "detection", "mask", "g12", "g14"),
        requires=("arm_joints",),
        inputs=(
            Port("q", ("nq",), unit="rad", frame="joint"),
            Port("q_cmd_prev", ("nq",), unit="rad", frame="joint"),
        ),
        outputs=(
            Port("joint_mask", ("nq",), unit="1", frame="joint"),
            Port("fault_detected", (1,), unit="bool", frame="world"),
            Port("gripper_locked", (1,), unit="bool", frame="world"),
        ),
        state=(),
        params=(
            Param("window_ticks", 30.0, 5.0, 80.0, "ticks"),
            Param("min_cmd_delta", 0.022, 0.005, 0.2, "rad"),
            Param("encoder_noise", 0.0008, 0.0001, 0.02, "rad"),
            Param("ratio_thresh", 0.08, 0.01, 0.4, "1"),
        ),
        resources=(),
        budget_us=90,
        regressions=("test_fault_detector_confirm",),
        core_bytes=1480,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        caps = capabilities or {}
        nq = int(caps.get("arm_dof", 7))
        return SkillState(
            values={
                "mask": np.ones(nq, dtype=np.float64),
                "stage": np.zeros(nq, dtype=np.float64),  # 0=healthy, 1=suspect, 2=masked
                "win_cmd": np.zeros(nq, dtype=np.float64),
                "win_act": np.zeros(nq, dtype=np.float64),
                "q_win_start": np.zeros(nq, dtype=np.float64),
                "grip_stage": np.zeros(1, dtype=np.float64),
                "grip_locked": np.zeros(1, dtype=np.float64),
                "grip_win_cmd": np.zeros(1, dtype=np.float64),
                "grip_win_start": np.zeros(1, dtype=np.float64),
            },
            scalars={"win_count": 0.0, "grip_win_count": 0.0},
            flags={"init": False},
        )

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        q = np.asarray(obs.values["q"], dtype=np.float64).ravel()
        nq = q.shape[0]
        q_cmd = np.asarray(obs.values.get("q_cmd_prev", q), dtype=np.float64).ravel()[:nq]
        prior_mask = obs.values.get("joint_mask")
        win_len = max(5, int(round(params[0])))
        min_cmd = float(params[1])
        sigma = float(params[2])
        ratio = float(params[3])

        if not state.flags["init"] or state.values["mask"].shape[0] != nq:
            state.values["mask"] = (
                np.asarray(prior_mask, dtype=np.float64).ravel()[:nq].copy()
                if prior_mask is not None
                else np.ones(nq, dtype=np.float64)
            )
            state.values["stage"] = np.where(state.values["mask"] < 0.5, 2.0, 0.0)
            state.values["win_cmd"] = np.zeros(nq, dtype=np.float64)
            state.values["win_act"] = np.zeros(nq, dtype=np.float64)
            state.values["q_win_start"] = q.copy()
            state.scalars["win_count"] = 0.0
            state.flags["init"] = True

        if prior_mask is not None:
            pm = np.asarray(prior_mask, dtype=np.float64).ravel()[:nq]
            state.values["mask"] = np.minimum(state.values["mask"], pm)
            state.values["stage"] = np.where(state.values["mask"] < 0.5, 2.0, state.values["stage"])

        # Track maximum commanded excursion from window start & actual displacement
        cmd_err = np.abs(q_cmd - state.values["q_win_start"])
        act_disp = np.abs(q - state.values["q_win_start"])
        state.values["win_cmd"] = np.maximum(state.values["win_cmd"], cmd_err)
        state.values["win_act"] = np.maximum(state.values["win_act"], act_disp)
        state.scalars["win_count"] += 1.0

        if int(state.scalars["win_count"]) >= win_len:
            for i in range(nq):
                if state.values["stage"][i] >= 2.0:
                    continue
                des = state.values["win_cmd"][i]
                act = state.values["win_act"][i]
                if des >= min_cmd:
                    thresh = min(0.0025, max(2.2 * sigma, ratio * des))
                    if act < thresh:
                        state.values["stage"][i] += 1.0
                        if state.values["stage"][i] >= 2.0:
                            state.values["mask"][i] = 0.0
                    else:
                        state.values["stage"][i] = max(0.0, state.values["stage"][i] - 1.0)
            state.values["win_cmd"].fill(0.0)
            state.values["win_act"].fill(0.0)
            state.values["q_win_start"] = q.copy()
            state.scalars["win_count"] = 0.0

        # Gripper lock detection (if gripper observations are present)
        if "gripper_width" in obs.values and "gripper_cmd_prev" in obs.values:
            gw = float(np.asarray(obs.values["gripper_width"]).ravel()[0])
            gc = float(np.asarray(obs.values["gripper_cmd_prev"]).ravel()[0])
            if state.scalars["grip_win_count"] == 0.0:
                state.values["grip_win_start"][0] = gw
                state.values["grip_win_cmd"][0] = 0.0
            state.values["grip_win_cmd"][0] = max(
                state.values["grip_win_cmd"][0], abs(gc - gw)
            )
            state.scalars["grip_win_count"] += 1.0
            if int(state.scalars["grip_win_count"]) >= win_len:
                g_des = state.values["grip_win_cmd"][0]
                g_act = abs(gw - state.values["grip_win_start"][0])
                if g_des >= 0.012:
                    if g_act < max(0.002, 0.12 * g_des):
                        state.values["grip_stage"][0] += 1.0
                        if state.values["grip_stage"][0] >= 1.0:
                            state.values["grip_locked"][0] = 1.0
                    else:
                        state.values["grip_stage"][0] = 0.0
                state.scalars["grip_win_count"] = 0.0

        mask = state.values["mask"].copy()
        grip_locked = float(state.values["grip_locked"][0])
        any_fault = float(np.any(mask < 0.5) or grip_locked > 0.5)
        return Action(
            values={
                "joint_mask": mask,
                "fault_detected": np.array([any_fault]),
                "gripper_locked": np.array([grip_locked]),
            },
            status="running",
            reason="fault_masked" if any_fault > 0.5 else "healthy",
        )


class ReducedDofSolveSkill:
    """Masked damped least-squares differential IK on surviving active joints."""

    card = SkillCard(
        name="reduced_dof_solve",
        revision=1,
        abi=1,
        description="Compute joint velocity/target via masked damped least-squares using only healthy joints.",
        tags=("ik", "reduced_dof", "fault", "blind", "g14"),
        requires=("arm_joints",),
        inputs=(
            Port("q", ("nq",), unit="rad", frame="joint"),
            Port("jacobian", (3, "nq"), unit="m/rad", frame="world"),
            Port("v_ee_des", (3,), unit="m/s", frame="world"),
        ),
        outputs=(Port("q_cmd", ("nq",), unit="rad", frame="joint"),),
        state=(),
        params=(
            Param("damping", 0.045, 0.005, 0.3, "1"),
            Param("max_qdot", 1.8, 0.2, 4.0, "rad/s"),
            Param("dt_s", 0.002, 0.0005, 0.05, "s"),
        ),
        resources=("arm",),
        patch=PatchSlot(
            name="reduced_dof_vel_bias",
            features=("v_des", "ee_err", "mask_ratio", "q_margin"),
            target="v_ee_eff",
            max_abs=(0.35, 0.35, 0.35),
            max_rate=(8.0, 8.0, 8.0),
            param_bounds=((0.0, 2.0), (0.0, 2.0), (0.0, 1.0)),
        ),
        budget_us=110,
        regressions=("test_reduced_dof_dls",),
        core_bytes=1240,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        caps = capabilities or {}
        low = caps.get("q_low")
        high = caps.get("q_high")
        vals: dict[str, np.ndarray] = {}
        if low is not None and high is not None:
            vals["q_low"] = np.asarray(low, dtype=np.float64).ravel()
            vals["q_high"] = np.asarray(high, dtype=np.float64).ravel()
        return SkillState(values=vals, flags={"init": False})

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        q = np.asarray(obs.values["q"], dtype=np.float64).ravel()
        nq = q.shape[0]
        J = np.asarray(obs.values["jacobian"], dtype=np.float64)
        v_des = np.asarray(obs.values["v_ee_des"], dtype=np.float64).ravel()[:3]
        mask = np.asarray(
            obs.values.get("joint_mask", np.ones(nq, dtype=np.float64)), dtype=np.float64
        ).ravel()[:nq]
        lam, max_qd, dt = float(params[0]), float(params[1]), float(params[2])

        if not state.flags["init"] or "q_ref" not in state.values or state.values["q_ref"].shape[0] != nq:
            state.values["q_ref"] = q.copy()
            state.values["q0"] = q.copy()
            state.flags["init"] = True

        J_active = J * mask[None, :]
        gram = J_active @ J_active.T + (lam * lam) * np.eye(3, dtype=np.float64)
        J_pinv = J_active.T @ np.linalg.inv(gram)
        qd_task = J_pinv @ v_des
        # Zero-URDF masked nullspace posture regularizer toward initial encoder posture q0
        null_proj = np.eye(nq, dtype=np.float64) - J_pinv @ J_active
        qd_null = null_proj @ (1.2 * (state.values["q0"] - q))
        qd = np.clip(qd_task + qd_null, -max_qd, max_qd) * mask

        # Integrate persistent joint reference so stiff position servos track full velocity
        # and frozen joints accumulate clear command-vs-encoder residuals for fault detection!
        q_ref = state.values["q_ref"] + qd * dt
        # Clamp tracking lead relative to actual q so contact cannot wind up or launch objects
        q_ref = q + np.clip(q_ref - q, -0.11, 0.11)
        q_ref = np.where(mask > 0.5, q_ref, q)
        if "q_low" in state.values and state.values["q_low"].shape[0] == nq:
            q_ref = np.clip(q_ref, state.values["q_low"], state.values["q_high"])
            q_ref = np.where(mask > 0.5, q_ref, q)
        state.values["q_ref"] = q_ref
        q_cmd = q_ref.copy()

        ee_err = np.asarray(obs.values.get("ee_err", np.zeros(3)), dtype=np.float64).ravel()[:3]
        ratio_vec = np.full(3, float(np.mean(mask)), dtype=np.float64)
        margin_vec = np.zeros(3, dtype=np.float64)
        feats = np.vstack([v_des, ee_err, ratio_vec, margin_vec])

        return Action(
            values={"q_cmd": q_cmd, "qd_cmd": qd, "v_ee_eff": v_des.copy()},
            status="running",
            patch_features=feats,
            patch_target_key="v_ee_eff",
        )


class FistPushToGoalSkill:
    """Non-prehensile closed-loop pushing with a welded/locked gripper."""

    card = SkillCard(
        name="fist_push_to_goal",
        revision=1,
        abi=1,
        description="Position locked gripper behind object and execute closed-loop non-prehensile push to goal.",
        tags=("push", "non_prehensile", "locked_gripper", "fault", "g14"),
        requires=("ee_pose_sensor", "object_pose_sensor"),
        inputs=(
            Port("ee_pos", (3,), unit="m", frame="world"),
            Port("obj_pos", (3,), unit="m", frame="world"),
            Port("goal_pos", (3,), unit="m", frame="world"),
        ),
        outputs=(Port("v_ee_des", (3,), unit="m/s", frame="world"),),
        state=(),
        params=(
            Param("standoff_m", 0.088, 0.04, 0.16, "m"),
            Param("push_kp", 3.2, 0.5, 8.0, "1/s"),
            Param("max_speed", 0.24, 0.1, 1.0, "m/s"),
            Param("goal_tol_m", 0.030, 0.005, 0.06, "m"),
        ),
        resources=(),
        patch=PatchSlot(
            name="fist_push_vel_patch",
            features=("obj_to_goal", "ee_to_behind", "ee_to_obj", "lateral_err"),
            target="v_ee_des",
            max_abs=(0.30, 0.30, 0.25),
            max_rate=(6.0, 6.0, 5.0),
            param_bounds=((0.0, 3.0), (0.0, 3.0), (0.0, 1.0)),
        ),
        budget_us=90,
        regressions=("test_fist_push_guidance",),
        core_bytes=1420,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(scalars={"hold_ticks": 0.0, "phase": 0.0}, flags={"aligned": False})

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        ee = np.asarray(obs.values["ee_pos"], dtype=np.float64).ravel()[:3]
        obj = np.asarray(obs.values["obj_pos"], dtype=np.float64).ravel()[:3]
        goal = np.asarray(obs.values["goal_pos"], dtype=np.float64).ravel()[:3]
        standoff, kp, vmax, tol = float(params[0]), float(params[1]), float(params[2]), float(params[3])

        d_xy = goal[:2] - obj[:2]
        dist = float(np.linalg.norm(d_xy))
        if dist <= tol:
            state.scalars["hold_ticks"] += 1.0
            v_des = np.zeros(3, dtype=np.float64)
            status = "done" if state.scalars["hold_ticks"] >= 150.0 else "running"
            return Action(
                values={"v_ee_des": v_des, "ee_err": np.zeros(3)},
                status=status,
                reason="goal_reached",
                patch_features=np.zeros((4, 3), dtype=np.float64),
                patch_target_key="v_ee_des",
            )

        state.scalars["hold_ticks"] = 0.0
        dir_xy = d_xy / max(dist, 1e-6)
        perp_xy = np.array([-dir_xy[1], dir_xy[0]], dtype=np.float64)

        push_z = float(obj[2]) + 0.004
        hover_z = push_z + 0.115
        behind_pt = np.array([obj[0] - standoff * dir_xy[0], obj[1] - standoff * dir_xy[1], push_z])
        ee_rel = ee[:2] - obj[:2]
        along = float(np.dot(ee_rel, dir_xy))
        lat = float(np.dot(ee_rel, perp_xy))
        xy_to_behind = float(np.linalg.norm(ee[:2] - behind_pt[:2]))

        # Clean 3-phase state machine: 0=hover_over_behind -> 1=descend_behind -> 2=closed_loop_push
        phase = int(state.scalars["phase"])
        if phase == 0:
            if xy_to_behind < 0.032:
                phase = 1
        elif phase == 1:
            if xy_to_behind > 0.075:
                phase = 0
            elif abs(ee[2] - push_z) < 0.022 and along < -0.035 and abs(lat) < 0.032:
                phase = 2
        else:
            if along > 0.010 or abs(lat) > 0.068:
                phase = 0
        state.scalars["phase"] = float(phase)

        # Smooth proportional push keeping fist centered squarely on object->goal line
        if phase == 0:
            target_pt = np.array([behind_pt[0], behind_pt[1], hover_z])
            err = target_pt - ee
            v_des = kp * err
        elif phase == 1:
            err = behind_pt - ee
            v_des = kp * err
        else:
            # Smoothly brake push penetration as object enters goal zone so it stops dead inside bullseye
            advance = min(0.024, 0.28 * dist + 0.003)
            contact_target = np.array(
                [obj[0] - (0.056 - advance) * dir_xy[0], obj[1] - (0.056 - advance) * dir_xy[1], push_z]
            )
            err = contact_target - ee
            lat_corr = -4.5 * lat * np.array([perp_xy[0], perp_xy[1], 0.0])
            forward_gate = max(0.20, 1.0 - abs(lat) / 0.042)
            v_push = forward_gate * min(0.18, 0.95 * dist + 0.02)
            v_des = kp * err + lat_corr + v_push * np.array([dir_xy[0], dir_xy[1], 0.0])

        speed = float(np.linalg.norm(v_des))
        if speed > vmax:
            v_des = v_des * (vmax / speed)

        # Gate patch features to zero during overhead transit so patches only assist active pushing!
        gate = 1.0 if phase == 2 else 0.0
        feats = gate * np.vstack(
            [
                np.array([d_xy[0], d_xy[1], 0.0]),
                behind_pt - ee,
                obj - ee,
                np.array([lat * perp_xy[0], lat * perp_xy[1], push_z - ee[2]]),
            ]
        )
        return Action(
            values={"v_ee_des": v_des, "ee_err": err},
            status="running",
            reason=("hover_behind", "descend_behind", "pushing")[phase],
            patch_features=feats,
            patch_target_key="v_ee_des",
        )


class FistTurnValveSkill:
    """Tangential non-prehensile valve cranking when gripper is locked/welded."""

    card = SkillCard(
        name="fist_turn_valve",
        revision=1,
        abi=1,
        description="Turn a rotary valve handle via tangential fist contact without grasping.",
        tags=("valve", "non_prehensile", "locked_gripper", "fault", "g14"),
        requires=("ee_pose_sensor", "valve_pose_sensor"),
        inputs=(
            Port("ee_pos", (3,), unit="m", frame="world"),
            Port("valve_center", (3,), unit="m", frame="world"),
            Port("valve_handle", (3,), unit="m", frame="world"),
            Port("valve_angle", (1,), unit="rad", frame="world"),
        ),
        outputs=(Port("v_ee_des", (3,), unit="m/s", frame="world"),),
        state=(),
        params=(
            Param("target_angle_rad", 1.5708, -3.14, 3.14, "rad"),
            Param("standoff_m", 0.046, 0.02, 0.12, "m"),
            Param("crank_kp", 5.2, 0.5, 8.0, "1/s"),
            Param("max_speed", 0.42, 0.1, 0.9, "m/s"),
        ),
        resources=(),
        patch=PatchSlot(
            name="fist_valve_vel_patch",
            features=("tangent_dir", "radial_vec", "ee_to_handle", "angle_err_vec"),
            target="v_ee_des",
            max_abs=(0.30, 0.30, 0.20),
            max_rate=(6.0, 6.0, 4.0),
            param_bounds=((0.0, 3.0), (0.0, 3.0), (0.0, 1.0)),
        ),
        budget_us=95,
        regressions=("test_fist_turn_valve",),
        core_bytes=1450,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(scalars={"hold_ticks": 0.0, "phase": 0.0}, flags={"engaged": False})

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        ee = np.asarray(obs.values["ee_pos"], dtype=np.float64).ravel()[:3]
        center = np.asarray(obs.values["valve_center"], dtype=np.float64).ravel()[:3]
        handle = np.asarray(obs.values["valve_handle"], dtype=np.float64).ravel()[:3]
        axis = np.asarray(obs.values.get("valve_axis", np.array([0.0, 0.0, 1.0])), dtype=np.float64).ravel()[:3]
        angle = float(np.asarray(obs.values["valve_angle"]).ravel()[0])
        target_ang, standoff, kp, vmax = (
            float(params[0]),
            float(params[1]),
            float(params[2]),
            float(params[3]),
        )

        ang_err = target_ang - angle
        if abs(ang_err) <= 0.10:
            state.scalars["hold_ticks"] += 1.0
            status = "done" if state.scalars["hold_ticks"] >= 150.0 else "running"
            return Action(
                values={"v_ee_des": np.zeros(3), "ee_err": np.zeros(3)},
                status=status,
                reason="valve_target_reached",
                patch_features=np.zeros((4, 3), dtype=np.float64),
                patch_target_key="v_ee_des",
            )

        state.scalars["hold_ticks"] = 0.0
        axis_n = axis / max(float(np.linalg.norm(axis)), 1e-6)
        radial = handle - center
        radial = radial - float(np.dot(radial, axis_n)) * axis_n
        r_norm = max(float(np.linalg.norm(radial)), 1e-4)
        tang = np.cross(axis_n, radial)
        t_norm = max(float(np.linalg.norm(tang)), 1e-6)
        sign = 1.0 if ang_err >= 0.0 else -1.0
        t_dir = sign * (tang / t_norm)

        behind_handle = handle - standoff * t_dir
        hover_behind = behind_handle + 0.10 * axis_n
        ee_rel = ee - handle
        along_t = float(np.dot(ee_rel, t_dir))
        z_err = abs(float(np.dot(ee - behind_handle, axis_n)))
        xy_to_behind = float(np.linalg.norm((ee - behind_handle) - float(np.dot(ee - behind_handle, axis_n)) * axis_n))
        lat_err = float(np.linalg.norm(ee_rel - along_t * t_dir - float(np.dot(ee_rel, axis_n)) * axis_n))

        # Clean 3-phase approach: 0=hover_behind -> 1=descend_behind -> 2=tangential_crank
        phase = int(state.scalars["phase"])
        if phase == 0:
            if xy_to_behind < 0.036:
                phase = 1
        elif phase == 1:
            if xy_to_behind > 0.085:
                phase = 0
            elif z_err < 0.030 and along_t < -0.010:
                phase = 2
        else:
            if along_t > 0.055 or lat_err > 0.080 or z_err > 0.065:
                phase = 0
        state.scalars["phase"] = float(phase)

        if phase == 0:
            err = hover_behind - ee
            v_des = kp * err
        elif phase == 1:
            err = behind_handle - ee
            v_des = kp * err
        else:
            lead = min(0.042, 0.045 * abs(ang_err) + 0.015)
            ahead = handle + lead * t_dir
            err = ahead - ee
            v_des = kp * err + min(0.22, 0.24 * abs(ang_err) + 0.06) * t_dir

        speed = float(np.linalg.norm(v_des))
        if speed > vmax:
            v_des = v_des * (vmax / speed)

        gate = 1.0 if phase == 2 else 0.0
        feats = gate * np.vstack(
            [
                t_dir,
                radial / r_norm,
                handle - ee,
                np.full(3, ang_err, dtype=np.float64),
            ]
        )
        return Action(
            values={"v_ee_des": v_des, "ee_err": err},
            status="running",
            reason=("hover_valve", "descend_valve", "turning_valve")[phase],
            patch_features=feats,
            patch_target_key="v_ee_des",
        )


def register_fault_skills(registry: Any) -> None:
    """Register all G14 blind-body & fault-survival S0 atomic skills."""
    for cls in (
        ProbeKinematicsBlindSkill,
        UpdateLocalJacobianSkill,
        DetectFaultAndMaskSkill,
        ReducedDofSolveSkill,
        FistPushToGoalSkill,
        FistTurnValveSkill,
    ):
        registry.register(cls.card, cls)
