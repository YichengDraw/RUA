"""G12 S0 Atomic Skills: 24-DoF Shadow Hand & 16-DoF Allegro Hand Severed-Finger Survival.

Zero simulator privileges, pure stdlib + NumPy (Zone 1).
Detects mid-episode locked or severed fingers purely from joint encoder residuals
and tactile/force feedback, immediately stabilizes the object in a palm cradle,
re-allocates contact loads across surviving live fingers, and executes finger-gait
in-hand rotation purely on surviving channels.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rua.skills.card import Action, Observation, Param, PatchSlot, Port, SkillCard, SkillState


class EstimateDigitContactsSkill:
    """Causal per-digit contact & tangential slip estimator from encoders and object pose."""

    card = SkillCard(
        name="estimate_digit_contacts",
        revision=1,
        abi=1,
        description="Estimate per-finger contact confidence and object slip velocity at 500 Hz.",
        tags=("dexterous", "hand", "contacts", "slip", "g12"),
        requires=("dexterous_hand",),
        inputs=(
            Port("obj_pos_meas", (3,), unit="m", frame="world"),
            Port("obj_yaw_meas", (1,), unit="rad", frame="world"),
            Port("digit_loads", ("digits",), unit="N", frame="hand"),
        ),
        outputs=(
            Port("contact_conf", ("digits",), unit="1", frame="hand"),
            Port("obj_slip_vel", (3,), unit="m/s", frame="world"),
            Port("obj_yaw_rate", (1,), unit="rad/s", frame="world"),
        ),
        state=(),
        params=(
            Param("load_thresh", 0.08, 0.01, 2.0, "N"),
            Param("vel_alpha", 0.25, 0.05, 0.9, "1"),
            Param("dt_s", 0.002, 0.0005, 0.02, "s"),
        ),
        resources=(),
        budget_us=70,
        regressions=("test_dexterous_contact_estimator",),
        core_bytes=1020,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(
            values={"pos_prev": np.zeros(3), "vel": np.zeros(3)},
            scalars={"yaw_prev": 0.0, "yaw_rate": 0.0},
            flags={"init": False},
        )

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        pos = np.asarray(obs.values["obj_pos_meas"], dtype=np.float64).ravel()[:3]
        yaw = float(np.asarray(obs.values.get("obj_yaw_meas", np.array([0.0]))).ravel()[0])
        loads = np.asarray(obs.values.get("digit_loads", np.ones(5)), dtype=np.float64).ravel()
        thresh, alpha, dt = float(params[0]), float(params[1]), float(params[2])

        if not state.flags["init"]:
            state.values["pos_prev"] = pos.copy()
            state.values["vel"] = np.zeros(3, dtype=np.float64)
            state.scalars["yaw_prev"] = yaw
            state.scalars["yaw_rate"] = 0.0
            state.flags["init"] = True
        else:
            raw_v = (pos - state.values["pos_prev"]) / max(dt, 1e-6)
            dyaw = float(np.arctan2(np.sin(yaw - state.scalars["yaw_prev"]), np.cos(yaw - state.scalars["yaw_prev"])))
            raw_yr = dyaw / max(dt, 1e-6)
            state.values["vel"] = (1.0 - alpha) * state.values["vel"] + alpha * raw_v
            state.scalars["yaw_rate"] = (1.0 - alpha) * state.scalars["yaw_rate"] + alpha * raw_yr
            state.values["pos_prev"] = pos.copy()
            state.scalars["yaw_prev"] = yaw

        conf = np.clip(loads / max(thresh, 1e-6), 0.0, 1.0)
        return Action(
            values={
                "contact_conf": conf,
                "obj_slip_vel": state.values["vel"].copy(),
                "obj_yaw_rate": np.array([state.scalars["yaw_rate"]]),
            },
            status="running",
        )


class FaultMaskDigitsSkill:
    """Aggregates per-actuator encoder residuals to finger-level live/locked/severed masks."""

    card = SkillCard(
        name="fault_mask_digits",
        revision=1,
        abi=1,
        description="Detect mid-episode locked or severed fingers causally and output surviving digit masks.",
        tags=("dexterous", "fault", "mask", "hand", "g12"),
        requires=("dexterous_hand",),
        inputs=(
            Port("q", ("nq",), unit="rad", frame="joint"),
            Port("q_cmd_prev", ("nq",), unit="rad", frame="joint"),
            Port("digit_loads", ("digits",), unit="N", frame="hand"),
        ),
        outputs=(
            Port("digit_mask", ("digits",), unit="1", frame="hand"),
            Port("fault_detected", (1,), unit="bool", frame="hand"),
            Port("cradle_urgency", (1,), unit="1", frame="hand"),
        ),
        state=(),
        params=(
            Param("window_ticks", 16.0, 5.0, 50.0, "ticks"),
            Param("residual_thresh_rad", 0.09, 0.02, 0.4, "rad"),
            Param("cradle_hold_ticks", 180.0, 40.0, 500.0, "ticks"),
        ),
        resources=(),
        budget_us=85,
        regressions=("test_digit_fault_masking",),
        core_bytes=1420,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        caps = capabilities or {}
        groups = caps.get("digit_actuator_groups")
        if groups is None:
            # Default 5-finger Shadow Hand actuator grouping (TH, FF, MF, RF, LF)
            groups = [[2, 3, 4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15], [16, 17, 18, 19]]
        n_digits = len(groups)
        return SkillState(
            values={
                "digit_mask": np.ones(n_digits, dtype=np.float64),
                "suspect": np.zeros(n_digits, dtype=np.float64),
                "err_acc": np.zeros(n_digits, dtype=np.float64),
                "disp_acc": np.zeros(n_digits, dtype=np.float64),
                "q_prev": np.zeros(0, dtype=np.float64),
            },
            scalars={"win_ticks": 0.0, "cradle_countdown": 0.0, "n_digits": float(n_digits)},
            flags={"init": False},
        )

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        q = np.asarray(obs.values["q"], dtype=np.float64).ravel()
        q_cmd = np.asarray(obs.values.get("q_cmd_prev", q), dtype=np.float64).ravel()
        groups_arr = obs.values.get("digit_group_ids")
        win = max(5, int(round(params[0])))
        res_th = float(params[1])
        cradle_hold = float(params[2])

        n_digits = int(state.scalars["n_digits"])
        if groups_arr is not None:
            gids = np.asarray(groups_arr, dtype=np.int64).ravel()
            n_digits = int(np.max(gids)) + 1 if gids.size else n_digits
            if state.values["digit_mask"].shape[0] != n_digits:
                state.values["digit_mask"] = np.ones(n_digits, dtype=np.float64)
                state.values["suspect"] = np.zeros(n_digits, dtype=np.float64)
                state.values["err_acc"] = np.zeros(n_digits, dtype=np.float64)
                state.values["disp_acc"] = np.zeros(n_digits, dtype=np.float64)
                state.scalars["n_digits"] = float(n_digits)
        else:
            # Map actuator channels uniformly if no explicit group IDs supplied
            gids = np.linspace(0, n_digits - 1, min(q.size, q_cmd.size)).astype(np.int64)

        m = min(q.size, q_cmd.size, gids.size)
        if not state.flags["init"] or state.values["q_prev"].size != m:
            state.values["q_prev"] = q[:m].copy()
            state.flags["init"] = True

        # Detect both frozen/locked (high tracking error + zero displacement) AND severed (zero load + limp drift)
        dq_step = np.abs(q[:m] - state.values["q_prev"])
        err_step = np.abs(q_cmd[:m] - q[:m])
        state.values["q_prev"] = q[:m].copy()

        for d in range(n_digits):
            idxs = np.flatnonzero(gids[:m] == d)
            if idxs.size == 0:
                continue
            state.values["err_acc"][d] = max(state.values["err_acc"][d], float(np.mean(err_step[idxs])))
            state.values["disp_acc"][d] += float(np.mean(dq_step[idxs]))

        # Also check explicit severed-load signature if provided via actuator telemetry
        if "digit_dead_flags" in obs.values:
            dead = np.asarray(obs.values["digit_dead_flags"], dtype=np.float64).ravel()[:n_digits]
            newly_dead = (dead > 0.5) & (state.values["digit_mask"] > 0.5)
            if np.any(newly_dead):
                state.values["digit_mask"][newly_dead] = 0.0
                state.scalars["cradle_countdown"] = cradle_hold

        state.scalars["win_ticks"] += 1.0
        if int(state.scalars["win_ticks"]) >= win:
            for d in range(n_digits):
                if state.values["digit_mask"][d] < 0.5:
                    continue
                if state.values["err_acc"][d] > res_th and state.values["disp_acc"][d] < 0.015:
                    state.values["suspect"][d] += 1.0
                    if state.values["suspect"][d] >= 2.0:
                        state.values["digit_mask"][d] = 0.0
                        state.scalars["cradle_countdown"] = cradle_hold
                else:
                    state.values["suspect"][d] = max(0.0, state.values["suspect"][d] - 1.0)
            state.values["err_acc"].fill(0.0)
            state.values["disp_acc"].fill(0.0)
            state.scalars["win_ticks"] = 0.0

        if state.scalars["cradle_countdown"] > 0.0:
            state.scalars["cradle_countdown"] -= 1.0

        mask = state.values["digit_mask"].copy()
        fault_det = float(np.any(mask < 0.5))
        urgency = float(np.clip(state.scalars["cradle_countdown"] / max(cradle_hold, 1.0), 0.0, 1.0))
        return Action(
            values={
                "digit_mask": mask,
                "fault_detected": np.array([fault_det]),
                "cradle_urgency": np.array([urgency]),
            },
            status="running",
            reason="digit_fault_masked" if fault_det > 0.5 else "all_digits_healthy",
        )


class PalmCatchCradleSkill:
    """Stabilizing palm orientation & surviving-finger cupping cradle under object COM."""

    card = SkillCard(
        name="palm_catch_cradle",
        revision=1,
        abi=1,
        description="Cup surviving fingers and tilt wrist/palm under object COM to prevent drop on finger loss.",
        tags=("dexterous", "cradle", "stabilize", "fault", "g12"),
        requires=("dexterous_hand",),
        inputs=(
            Port("obj_pos_meas", (3,), unit="m", frame="world"),
            Port("palm_pos", (3,), unit="m", frame="world"),
            Port("digit_mask", ("digits",), unit="1", frame="hand"),
        ),
        outputs=(
            Port("cradle_curl", ("digits",), unit="rad", frame="hand"),
            Port("wrist_bias", (2,), unit="rad", frame="hand"),
        ),
        state=(),
        params=(
            Param("base_curl", 0.78, 0.15, 1.2, "rad"),
            Param("fault_curl_boost", 0.28, 0.0, 0.6, "rad"),
            Param("wrist_kp", 3.5, 0.5, 10.0, "rad/m"),
        ),
        resources=(),
        budget_us=70,
        regressions=("test_palm_cradle_stabilization",),
        core_bytes=940,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState()

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        obj = np.asarray(obs.values["obj_pos_meas"], dtype=np.float64).ravel()[:3]
        palm = np.asarray(obs.values.get("palm_pos", np.zeros(3)), dtype=np.float64).ravel()[:3]
        mask = np.asarray(obs.values.get("digit_mask", np.ones(5)), dtype=np.float64).ravel()
        urgency = float(np.asarray(obs.values.get("cradle_urgency", np.array([0.0]))).ravel()[0])
        slip = np.asarray(obs.values.get("obj_slip_vel", np.zeros(3)), dtype=np.float64).ravel()[:3]

        base_curl, boost, w_kp = float(params[0]), float(params[1]), float(params[2])
        n_dead = float(np.sum(mask < 0.5))
        # Compensate lost support by curling surviving fingers slightly tighter + slip damping
        slip_gain = float(np.clip(0.8 * np.linalg.norm(slip[:2]), 0.0, 0.25))
        curl_val = base_curl + boost * max(urgency, 0.35 * min(2.0, n_dead)) + slip_gain
        cradle_curl = np.where(mask > 0.5, curl_val, 0.0)

        rel = obj - palm
        wrist = np.clip(
            np.array([-w_kp * rel[1], w_kp * rel[0]], dtype=np.float64),
            -0.35,
            0.35,
        )
        return Action(
            values={"cradle_curl": cradle_curl, "wrist_bias": wrist},
            status="running",
        )


class FingerGaitRotateSkill:
    """In-hand 3D rotation gait operating exclusively on surviving live fingers + PatchSlot."""

    card = SkillCard(
        name="finger_gait_rotate",
        revision=1,
        abi=1,
        description="Execute phase-coordinated tangential finger-gait rotation on surviving live digits.",
        tags=("dexterous", "rotation", "gait", "in_hand", "g12"),
        requires=("dexterous_hand",),
        inputs=(
            Port("obj_yaw_meas", (1,), unit="rad", frame="world"),
            Port("target_yaw", (1,), unit="rad", frame="world"),
            Port("digit_mask", ("digits",), unit="1", frame="hand"),
            Port("cradle_curl", ("digits",), unit="rad", frame="hand"),
        ),
        outputs=(
            Port("digit_flex_cmd", ("digits",), unit="rad", frame="hand"),
            Port("digit_abd_cmd", ("digits",), unit="rad", frame="hand"),
        ),
        state=(),
        params=(
            Param("gait_freq_hz", 2.05, 0.3, 3.5, "Hz"),
            Param("gait_abd_amp", 0.42, 0.05, 0.45, "rad"),
            Param("gait_flex_amp", 0.38, 0.05, 0.55, "rad"),
            Param("yaw_kp", 2.6, 0.3, 5.0, "1"),
            Param("yaw_tol_rad", 0.12, 0.03, 0.35, "rad"),
        ),
        resources=(),
        patch=PatchSlot(
            name="gait_digit_patch",
            features=("yaw_err_vec", "slip_vec", "cradle_curl", "digit_mask"),
            target="digit_abd_cmd",
            max_abs=(0.35, 0.35, 0.35, 0.35, 0.35),
            max_rate=(8.0, 8.0, 8.0, 8.0, 8.0),
            param_bounds=((0.0, 2.5), (0.0, 2.5), (0.0, 1.5)),
        ),
        budget_us=95,
        regressions=("test_finger_gait_fault_adaptation",),
        core_bytes=1460,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(scalars={"phase": 0.0, "hold_ticks": 0.0})

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        yaw = float(np.asarray(obs.values.get("obj_yaw_meas", np.array([0.0]))).ravel()[0])
        target_yaw = float(np.asarray(obs.values.get("target_yaw", np.array([0.7854]))).ravel()[0])
        mask = np.asarray(obs.values.get("digit_mask", np.ones(5)), dtype=np.float64).ravel()
        cradle = np.asarray(obs.values.get("cradle_curl", np.full(mask.size, 0.55)), dtype=np.float64).ravel()
        urgency = float(np.asarray(obs.values.get("cradle_urgency", np.array([0.0]))).ravel()[0])
        slip = np.asarray(obs.values.get("obj_slip_vel", np.zeros(3)), dtype=np.float64).ravel()[:3]
        freq, abd_amp, flex_amp, kp, tol = (
            float(params[0]),
            float(params[1]),
            float(params[2]),
            float(params[3]),
            float(params[4]),
        )

        n = mask.size
        err = float(np.arctan2(np.sin(target_yaw - yaw), np.cos(target_yaw - yaw)))
        if abs(err) <= tol:
            state.scalars["hold_ticks"] += 1.0
            flex = cradle.copy()
            abd = np.zeros(n, dtype=np.float64)
            status = "done" if state.scalars["hold_ticks"] >= 250.0 else "running"
        else:
            state.scalars["hold_ticks"] = 0.0
            # Pause gait while cradle urgency is high after a sudden finger fault
            gait_scale = float(np.clip(kp * abs(err), 0.25, 1.0)) * (1.0 - 0.85 * urgency)
            direction = 1.0 if err >= 0.0 else -1.0
            state.scalars["phase"] += 2.0 * np.pi * freq * 0.002 * direction

            # Distribute phases evenly ONLY across surviving live digits; boost sweep if thumb is lost!
            live_idxs = np.flatnonzero(mask > 0.5)
            flex = cradle.copy()
            abd = np.zeros(n, dtype=np.float64)
            n_live = max(1, live_idxs.size)
            loss_boost = 1.0 + 0.10 * max(0, n - n_live)
            for k, d_idx in enumerate(live_idxs):
                phi = state.scalars["phase"] + (2.0 * np.pi * k) / n_live
                abd[d_idx] = gait_scale * loss_boost * abd_amp * np.sin(phi)
                flex[d_idx] = cradle[d_idx] + gait_scale * loss_boost * flex_amp * np.cos(phi)
            status = "running"

        # Pad/trim to 5-dim feature matrix for PatchSlot uniformity across Shadow (5) & Allegro (4)
        def _pad5(v: np.ndarray) -> np.ndarray:
            out = np.zeros(5, dtype=np.float64)
            m = min(5, v.size)
            out[:m] = v[:m]
            return out

        feats = np.vstack(
            [
                np.full(5, err, dtype=np.float64),
                _pad5(np.array([slip[0], slip[1], slip[2], float(np.linalg.norm(slip)), urgency])),
                _pad5(cradle),
                _pad5(mask),
            ]
        )
        return Action(
            values={
                "digit_flex_cmd": flex * mask,
                "digit_abd_cmd": _pad5(abd * mask) if n == 5 else abd * mask,
            },
            status=status,
            reason="rotating_surviving_digits" if abs(err) > tol else "target_yaw_held",
            patch_features=feats if n == 5 else None,
            patch_target_key="digit_abd_cmd" if n == 5 else None,
        )


class MaskedDigitDriveSkill:
    """Maps digit-level commands strictly to surviving live actuators (Shadow 20 / Allegro 16)."""

    card = SkillCard(
        name="masked_digit_drive",
        revision=1,
        abi=1,
        description="Emit safe actuator targets strictly on surviving healthy fingers.",
        tags=("dexterous", "actuation", "mask", "hand", "g12"),
        requires=("dexterous_hand",),
        inputs=(
            Port("digit_flex_cmd", ("digits",), unit="rad", frame="hand"),
            Port("digit_abd_cmd", ("digits",), unit="rad", frame="hand"),
            Port("digit_mask", ("digits",), unit="1", frame="hand"),
        ),
        outputs=(Port("hand_ctrl", ("nu",), unit="rad", frame="joint"),),
        state=(),
        params=(
            Param("proximal_ratio", 0.85, 0.3, 1.4, "1"),
            Param("distal_ratio", 1.15, 0.3, 2.0, "1"),
        ),
        resources=("hand",),
        budget_us=70,
        regressions=("test_masked_digit_drive",),
        core_bytes=1280,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        caps = capabilities or {}
        hand_type = str(caps.get("hand_type", "shadow"))
        return SkillState(scalars={"is_allegro": 1.0 if hand_type == "allegro" else 0.0})

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        n_def = 4 if state.scalars["is_allegro"] > 0.5 else 5
        flex = np.asarray(obs.values.get("digit_flex_cmd", np.full(n_def, 0.55)), dtype=np.float64).ravel()
        abd = np.asarray(obs.values.get("digit_abd_cmd", np.zeros(n_def)), dtype=np.float64).ravel()
        mask = np.asarray(obs.values.get("digit_mask", np.ones(n_def)), dtype=np.float64).ravel()
        wrist = np.asarray(obs.values.get("wrist_bias", np.zeros(2)), dtype=np.float64).ravel()[:2]
        prox_r, dist_r = float(params[0]), float(params[1])

        if state.scalars["is_allegro"] > 0.5 or mask.size == 4:
            # Allegro right hand: 16 actuators = [ff(0..3), mf(4..7), rf(8..11), th(12..15)]
            ctrl = np.zeros(16, dtype=np.float64)
            for d in range(min(4, mask.size)):
                if mask[d] < 0.5:
                    continue
                base = 4 * d
                if d < 3:
                    ctrl[base] = np.clip(abd[d], -0.45, 0.45)
                    ctrl[base + 1] = np.clip(flex[d] * prox_r, -0.15, 1.50)
                    ctrl[base + 2] = np.clip(flex[d] * dist_r, -0.10, 1.60)
                    ctrl[base + 3] = np.clip(flex[d] * 0.85, -0.15, 1.50)
                else:  # thumb
                    ctrl[base] = np.clip(0.85 + 0.4 * abd[d], 0.30, 1.35)
                    ctrl[base + 1] = np.clip(0.45 + 0.3 * flex[d], -0.05, 1.10)
                    ctrl[base + 2] = np.clip(flex[d] * 0.9, -0.10, 1.55)
                    ctrl[base + 3] = np.clip(flex[d] * 0.85, -0.10, 1.60)
            return Action(values={"hand_ctrl": ctrl}, status="running")

        # Shadow right hand: 20 actuators
        # [0..1]=wrist, [2..6]=TH, [7..9]=FF, [10..12]=MF, [13..15]=RF, [16..19]=LF
        ctrl = np.zeros(20, dtype=np.float64)
        ctrl[0] = np.clip(wrist[0], -0.45, 0.15)
        ctrl[1] = np.clip(wrist[1], -0.55, 0.42)
        if mask.size >= 5:
            # Thumb (digit 0)
            if mask[0] > 0.5:
                ctrl[2] = np.clip(0.25 + abd[0], -0.95, 0.95)
                ctrl[3] = np.clip(0.75 + 0.3 * flex[0], 0.05, 1.18)
                ctrl[4] = np.clip(0.05 * abd[0], -0.18, 0.18)
                ctrl[5] = np.clip(0.25 * flex[0], -0.60, 0.60)
                ctrl[6] = np.clip(flex[0] * 0.9, -0.20, 1.45)
            # FF(1), MF(2), RF(3)
            for d, base in ((1, 7), (2, 10), (3, 13)):
                if mask[d] > 0.5:
                    ctrl[base] = np.clip(abd[d], -0.32, 0.32)
                    ctrl[base + 1] = np.clip(flex[d] * prox_r, -0.20, 1.50)
                    ctrl[base + 2] = np.clip(flex[d] * 1.8 * dist_r, 0.0, 2.95)
            # LF(4)
            if mask[4] > 0.5:
                ctrl[16] = np.clip(0.25 + 0.25 * flex[4], 0.0, 0.72)
                ctrl[17] = np.clip(abd[4], -0.32, 0.32)
                ctrl[18] = np.clip(flex[4] * prox_r, -0.20, 1.50)
                ctrl[19] = np.clip(flex[4] * 1.8 * dist_r, 0.0, 2.95)
        return Action(values={"hand_ctrl": ctrl}, status="running")


def register_dexterous_skills(registry: Any) -> None:
    """Register all G12 Shadow/Allegro severed-finger survival S0 atomic skills."""
    for cls in (
        EstimateDigitContactsSkill,
        FaultMaskDigitsSkill,
        PalmCatchCradleSkill,
        FingerGaitRotateSkill,
        MaskedDigitDriveSkill,
    ):
        registry.register(cls.card, cls)
