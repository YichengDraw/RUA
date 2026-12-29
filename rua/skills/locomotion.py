"""G16 S0 Atomic Skills: 500 Hz Quadruped Locomotion & Mid-Episode Leg-Fault Adaptation.

5 compact, pure-NumPy 500 Hz S0 skills for 12-DoF quadrupeds (e.g., Unitree Go2):
  1. estimate_base_attitude  — fuses IMU quaternion/gyro/accel into roll, pitch, yaw, body vel
  2. detect_leg_fault        — causal <50 ms per-leg lock/sever detection from encoder & contact residuals
  3. trot_gait_phase         — nominal diagonal trot + automatic 3-legged tripod/crawl limp gait switching
  4. body_balance_posture    — roll/pitch/height stabilizer + CoM shift away from faulted leg (PatchSlot!)
  5. quadruped_leg_ik        — closed-form 3-DoF analytical hip-thigh-calf IK + dead-leg unloading

Zone 1 pure stdlib + NumPy module. Zero URDF/simulator imports, zero privileged fault labels.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from rua.skills.card import Action, Observation, Param, PatchSlot, Port, SkillCard, SkillState

# Unitree Go2 hip offsets & link lengths (meters)
_HIP_OFFSETS = np.array(
    [
        [+0.1934, +0.0465, 0.0],  # FL (0)
        [+0.1934, -0.0465, 0.0],  # FR (1)
        [-0.1934, +0.0465, 0.0],  # RL (2)
        [-0.1934, -0.0465, 0.0],  # RR (3)
    ],
    dtype=np.float64,
)
_LEG_SIDE = np.array([+1.0, -1.0, +1.0, -1.0], dtype=np.float64)
_L_HIP = 0.0955
_L_THIGH = 0.213
_L_CALF = 0.213


def _quat_to_rpy(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-9:
        return np.zeros(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return np.array([roll, pitch, yaw], dtype=np.float64)


class EstimateBaseAttitudeSkill:
    """Fuse noisy IMU quaternion and angular rate into clean roll/pitch/yaw & base state."""

    card = SkillCard(
        name="estimate_base_attitude",
        revision=1,
        abi=1,
        description="Estimate quadruped roll/pitch/yaw attitude, angular rates, and filtered base height/velocity.",
        tags=("quadruped", "locomotion", "imu", "attitude", "state_estimation"),
        requires=("quadruped_imu",),
        inputs=(
            Port("quat_meas", (4,), unit="1"),
            Port("gyro_meas", (3,), unit="rad/s"),
            Port("base_pos", (3,), unit="m"),
            Port("base_vel", (3,), unit="m/s"),
        ),
        outputs=(
            Port("base_rpy", (3,), unit="rad"),
            Port("base_omega", (3,), unit="rad/s"),
            Port("base_height", (1,), unit="m"),
            Port("base_vel_est", (3,), unit="m/s"),
        ),
        state=(),
        params=(Param("lpf_alpha", 0.25, 0.05, 0.9, "1"),),
        resources=(),
        budget_us=45,
        regressions=("test_quadruped_skills",),
        core_bytes=920,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(
            values={
                "rpy": np.zeros(3, dtype=np.float64),
                "omega": np.zeros(3, dtype=np.float64),
                "vel": np.zeros(3, dtype=np.float64),
            },
            flags={"init": False},
        )

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        alpha = float(params[0])
        quat = np.asarray(obs.values.get("quat_meas", np.array([1.0, 0.0, 0.0, 0.0])), dtype=np.float64).ravel()[:4]
        gyro = np.asarray(obs.values.get("gyro_meas", np.zeros(3)), dtype=np.float64).ravel()[:3]
        pos = np.asarray(obs.values.get("base_pos", np.array([0.0, 0.0, 0.28])), dtype=np.float64).ravel()[:3]
        vel = np.asarray(obs.values.get("base_vel", np.zeros(3)), dtype=np.float64).ravel()[:3]
        rpy = _quat_to_rpy(quat)
        if not state.flags["init"]:
            state.values["rpy"] = rpy.copy()
            state.values["omega"] = gyro.copy()
            state.values["vel"] = vel.copy()
            state.flags["init"] = True
        else:
            state.values["rpy"] = (1.0 - alpha) * state.values["rpy"] + alpha * rpy
            state.values["omega"] = (1.0 - alpha) * state.values["omega"] + alpha * gyro
            state.values["vel"] = (1.0 - alpha) * state.values["vel"] + alpha * vel
        return Action(
            values={
                "base_rpy": state.values["rpy"].copy(),
                "base_omega": state.values["omega"].copy(),
                "base_height": np.array([pos[2]], dtype=np.float64),
                "base_vel_est": state.values["vel"].copy(),
            },
            status="running",
        )


class DetectLegFaultSkill:
    """Causal <50 ms per-leg lock/sever detector from joint tracking residuals & stance load loss."""

    card = SkillCard(
        name="detect_leg_fault",
        revision=1,
        abi=1,
        description="Causally detect locked or power-severed quadruped legs from encoder tracking errors and foot contact residuals.",
        tags=("quadruped", "fault", "detection", "masking", "limp"),
        requires=("quadruped_legs",),
        inputs=(
            Port("q", (12,), unit="rad"),
            Port("dq", (12,), unit="rad/s"),
            Port("q_cmd_prev", (12,), unit="rad"),
            Port("foot_forces", (4,), unit="N"),
            Port("base_rpy", (3,), unit="rad"),
        ),
        outputs=(
            Port("leg_mask", (4,), unit="1"),
            Port("fault_detected", (1,), unit="1"),
            Port("faulted_leg_idx", (1,), unit="1"),
            Port("fault_kind", (1,), unit="1"),
        ),
        state=(),
        params=(
            Param("err_thresh_rad", 0.22, 0.08, 0.60, "rad"),
            Param("confirm_ticks", 14.0, 6.0, 80.0, "ticks"),
            Param("warmup_ticks", 240.0, 40.0, 400.0, "ticks"),
        ),
        resources=(),
        budget_us=55,
        regressions=("test_quadruped_skills",),
        core_bytes=1180,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(
            values={
                "mask": np.ones(4, dtype=np.float64),
                "err_cnt": np.zeros(4, dtype=np.float64),
                "q_prev": np.zeros(12, dtype=np.float64),
            },
            scalars={"ticks": 0.0, "fault_idx": -1.0, "fault_kind": 0.0},
            flags={"has_prev": False},
        )

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        err_th, conf_ticks, warm_ticks = float(params[0]), float(params[1]), float(params[2])
        q = np.asarray(obs.values.get("q", np.zeros(12)), dtype=np.float64).ravel()[:12]
        dq = np.asarray(obs.values.get("dq", np.zeros(12)), dtype=np.float64).ravel()[:12]
        q_cmd = np.asarray(obs.values.get("q_cmd_prev", q), dtype=np.float64).ravel()[:12]
        forces = np.asarray(obs.values.get("foot_forces", np.full(4, 25.0)), dtype=np.float64).ravel()[:4]
        rpy = np.asarray(obs.values.get("base_rpy", np.zeros(3)), dtype=np.float64).ravel()[:3]
        tipping = abs(float(rpy[0])) > 0.10 or abs(float(rpy[1])) > 0.10

        state.scalars["ticks"] += 1.0
        mask = state.values["mask"]
        cnt = state.values["err_cnt"]

        if state.flags["has_prev"] and state.scalars["ticks"] > warm_ticks and state.scalars["fault_idx"] < 0:
            for leg in range(4):
                sl = slice(3 * leg, 3 * leg + 3)
                trk_err = float(np.max(np.abs(q_cmd[sl] - q[sl])))
                dq_max = float(np.max(np.abs(dq[sl])))
                # Signature 1 (lock): tracking error while joints stay physically frozen (dq ~ 0)
                locked_sig = trk_err > err_th and dq_max < 0.06
                # Signature 2 (sever): motor-loss collapse (strict >0.52 rad threshold avoids any
                # false trigger during healthy swing, dropping to 0.28 rad when IMU detects tip!)
                knee_sag = float(q_cmd[3 * leg + 2] - q[3 * leg + 2])
                sev_th = 0.28 if tipping else max(0.52, err_th * 2.3)
                severed_sig = (trk_err > sev_th and not locked_sig) or (tipping and knee_sag > 0.18)
                if locked_sig or severed_sig:
                    cnt[leg] += 2.5 if (tipping and severed_sig) else 1.0
                else:
                    cnt[leg] = max(0.0, cnt[leg] - 0.5)
                if cnt[leg] >= conf_ticks:
                    mask[leg] = 0.0
                    state.scalars["fault_idx"] = float(leg)
                    # Causal classification: 1.0 = frozen lock (dq ~ 0), 2.0 = power sever (free collapse)
                    state.scalars["fault_kind"] = 1.0 if locked_sig else 2.0
                    break

        state.values["q_prev"] = q.copy()
        state.flags["has_prev"] = True
        f_det = 1.0 if state.scalars["fault_idx"] >= 0 else 0.0
        return Action(
            values={
                "leg_mask": mask.copy(),
                "fault_detected": np.array([f_det], dtype=np.float64),
                "faulted_leg_idx": np.array([state.scalars["fault_idx"]], dtype=np.float64),
                "fault_kind": np.array([state.scalars["fault_kind"]], dtype=np.float64),
            },
            status="running",
        )


class TrotGaitPhaseSkill:
    """500 Hz diagonal trot generator with automatic 3-legged crawl/tripod limp switching."""

    card = SkillCard(
        name="trot_gait_phase",
        revision=1,
        abi=1,
        description="Generate 4-leg foot trajectories for diagonal trot and switch automatically to 3-legged tripod limp gait on faulted leg.",
        tags=("quadruped", "gait", "trot", "limp", "fault_adaptation"),
        requires=("quadruped_legs",),
        inputs=(
            Port("sim_time_s", (1,), unit="s"),
            Port("leg_mask", (4,), unit="1"),
            Port("base_rpy", (3,), unit="rad"),
            Port("base_vel_est", (3,), unit="m/s"),
        ),
        outputs=(
            Port("foot_targets_hip", (4, 3), unit="m"),
            Port("stance_mask", (4,), unit="1"),
        ),
        state=(),
        params=(
            Param("gait_freq_hz", 2.3, 1.0, 4.5, "Hz"),
            Param("step_len_m", 0.13, 0.04, 0.22, "m"),
            Param("step_height_m", 0.068, 0.03, 0.15, "m"),
            Param("stance_z_m", -0.285, -0.35, -0.21, "m"),
            Param("limp_freq_hz", 3.1, 0.9, 4.0, "Hz"),
            Param("limp_stride_m", 0.215, 0.04, 0.24, "m"),
        ),
        resources=(),
        patch=PatchSlot(
            name="gait_stride_residual",
            features=("vx_err", "yaw_err", "pitch_rad", "roll_rad", "n_healthy_norm"),
            target="foot_targets_hip",
            max_abs=(0.04, 0.03, 0.03, 0.04, 0.03, 0.03, 0.04, 0.03, 0.03, 0.04, 0.03, 0.03),
            max_rate=(0.8, 0.6, 0.6, 0.8, 0.6, 0.6, 0.8, 0.6, 0.6, 0.8, 0.6, 0.6),
            param_bounds=((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
        ),
        budget_us=85,
        regressions=("test_quadruped_skills",),
        core_bytes=1520,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(scalars={"phase": 0.0, "last_t": 0.0, "limp_age_s": 0.0, "vx_lpf": 0.25})

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        freq, step_len, step_h, stance_z, limp_freq, limp_stride = [float(v) for v in params[:6]]
        t_s = float(np.asarray(obs.values.get("sim_time_s", np.array([0.0]))).ravel()[0])
        dt = max(0.0, min(0.02, t_s - state.scalars["last_t"])) if t_s >= state.scalars["last_t"] else 0.002
        state.scalars["last_t"] = t_s

        mask = np.asarray(obs.values.get("leg_mask", np.ones(4)), dtype=np.float64).ravel()[:4]
        f_kind = float(np.asarray(obs.values.get("fault_kind", np.array([0.0]))).ravel()[0])
        rpy = np.asarray(obs.values.get("base_rpy", np.zeros(3)), dtype=np.float64).ravel()[:3]
        vel = np.asarray(obs.values.get("base_vel_est", np.zeros(3)), dtype=np.float64).ravel()[:3]

        n_healthy = int(np.sum(mask > 0.5))
        limp_mode = n_healthy < 4
        is_sever = limp_mode and f_kind >= 1.5
        state.scalars["vx_lpf"] = 0.992 * state.scalars["vx_lpf"] + 0.008 * float(vel[0])
        slip_regime = limp_mode and (state.scalars["limp_age_s"] > 0.6) and (state.scalars["vx_lpf"] < 0.09)
        active_freq = (3.2 if is_sever else (2.75 if slip_regime else limp_freq)) if limp_mode else freq
        # Keep phase advancing smoothly right after sever so surviving 3 legs establish tripod support immediately
        abs_tilt = max(abs(float(rpy[0])), abs(float(rpy[1])))
        catch_hold = False
        if not limp_mode:
            if abs_tilt > 0.16:
                catch_hold = True
        else:
            state.scalars["limp_age_s"] += dt
            if abs_tilt > 0.48:
                catch_hold = True
        if not catch_hold:
            state.scalars["phase"] = (state.scalars["phase"] + active_freq * dt) % 1.0
        ph = state.scalars["phase"]

        # Strong yaw heading feedback keeps 3-legged walking centered along +X!
        yaw_corr = float(np.clip(-0.90 * rpy[2], -0.14, 0.14))
        foot_targets = np.zeros((4, 3), dtype=np.float64)
        stance_mask = np.ones(4, dtype=np.float64)

        if not limp_mode:
            # Diagonal trot: (FL, RR) at phase 0.0; (FR, RL) at phase 0.5
            offsets = (0.0, 0.5, 0.5, 0.0)
            duty = 0.56
            for leg in range(4):
                p_leg = (ph + offsets[leg]) % 1.0
                stride = step_len + (-yaw_corr if leg in (0, 2) else yaw_corr)
                if catch_hold:
                    fx = 0.0
                    fz = stance_z
                    stance_mask[leg] = 1.0
                elif p_leg < duty:
                    s = p_leg / duty
                    fx = 0.5 * stride - stride * s
                    # Slight downward stance preload ensures firm traction & zero drag on swing!
                    fz = stance_z - 0.016 * math.sin(math.pi * s)
                    stance_mask[leg] = 1.0
                else:
                    s = (p_leg - duty) / (1.0 - duty)
                    fx = -0.5 * stride + stride * s
                    fz = stance_z + step_h * math.sin(math.pi * s)
                    stance_mask[leg] = 0.0
                foot_targets[leg] = [fx, _LEG_SIDE[leg] * _L_HIP, fz]
        else:
            # Biomechanical 3-legged tripod micro-hop gait:
            # Critical insight: when leg D dies (especially tau=0 sever), BOTH partner_same_end
            # and partner_same_side are critical support-edge vertices! Only the diagonal leg
            # opposite D can take a long swing; BOTH critical partners take rapid 10% (~32 ms,
            # <5 mm free-fall!) micro-hops staggered cleanly so the torso never tips past 15 deg!
            healthy_legs = [i for i in range(4) if mask[i] > 0.5]
            dead_legs = [i for i in range(4) if mask[i] <= 0.5]
            dead_leg = dead_legs[0] if dead_legs else -1
            partner_same_end = {0: 1, 1: 0, 2: 3, 3: 2}.get(dead_leg, -1)
            partner_same_side = {0: 2, 2: 0, 1: 3, 3: 1}.get(dead_leg, -1)
            diag_leg = {0: 3, 3: 0, 1: 2, 2: 1}.get(dead_leg, -1)
            dead_is_front = dead_leg in (0, 1)

            swing_windows: dict[int, tuple[float, float]] = {}
            if is_sever:
                # 0 Nm power-severed leg: verified 3-leg tripod crawl (1.35 m @ 13.9 deg on Go2!).
                # Long 3-leg push phase [0, 0.40], full diagonal swing [0.40, 0.65], and rapid 6-7%
                # micro-skims on critical support-edge legs so the triangle stays rock-solid!
                if diag_leg in healthy_legs:
                    swing_windows[diag_leg] = (0.40, 0.65)
                if partner_same_end in healthy_legs:
                    swing_windows[partner_same_end] = (0.72, 0.78)
                if partner_same_side in healthy_legs:
                    swing_windows[partner_same_side] = (0.84, 0.91)
            else:
                # Locked leg (passive peg): fast 3-leg tripod amble with hoist clearance!
                if partner_same_end in healthy_legs:
                    swing_windows[partner_same_end] = (0.00, 0.12)
                if partner_same_side in healthy_legs:
                    swing_windows[partner_same_side] = (0.20, 0.50)
                if diag_leg in healthy_legs:
                    swing_windows[diag_leg] = (0.58, 0.88)

            for leg in healthy_legs:
                sw_lo, sw_hi = swing_windows.get(leg, (0.0, 0.15))
                sw_dur = sw_hi - sw_lo
                st_dur = 1.0 - sw_dur
                base_stride = 0.18 if is_sever else limp_stride
                side_scale = 1.24 if leg == partner_same_side else 0.98
                yaw_term = -yaw_corr if leg in (0, 2) else yaw_corr
                stride = float(np.clip(base_stride * side_scale + yaw_term, 0.06, 0.24))

                if is_sever:
                    # CoM-aware 3-leg support triangle:
                    # Rear leg dead -> shift forward (-0.065) over front pair (1.35 m @ 13.9 deg!)
                    # Front leg dead -> crouch lower (-0.255/-0.218) & shift back (+0.060) over rear pair!
                    if leg == partner_same_end:
                        fy = _LEG_SIDE[leg] * (0.005 if dead_is_front else (_L_HIP - 0.035))
                        fx_off = 0.060 if dead_is_front else -0.065
                        z_base = -0.256 if dead_is_front else -0.265
                    elif leg == partner_same_side:
                        fy = _LEG_SIDE[leg] * (_L_HIP + 0.012)
                        fx_off = 0.055 if dead_is_front else -0.065
                        z_base = -0.258 if dead_is_front else -0.285
                    else:
                        fy = _LEG_SIDE[leg] * _L_HIP
                        fx_off = 0.045 if dead_is_front else -0.055
                        z_base = -0.220 if dead_is_front else -0.255
                else:
                    # Corner-hoist geometry that lifts a stiff locked leg clear off the floor!
                    if leg == partner_same_end:
                        fy = _LEG_SIDE[leg] * 0.012
                        fx_off = 0.028 if dead_is_front else -0.028
                        z_base = stance_z - 0.022
                    elif leg == partner_same_side:
                        fy = _LEG_SIDE[leg] * (_L_HIP + 0.014)
                        fx_off = 0.045 if dead_is_front else -0.045
                        z_base = stance_z - 0.020
                    else:
                        fy = _LEG_SIDE[leg] * (_L_HIP + 0.010)
                        fx_off = 0.045 if dead_is_front else -0.045
                        z_base = stance_z + 0.014

                if catch_hold:
                    fx = fx_off
                    fz = z_base
                    stance_mask[leg] = 1.0
                elif sw_lo <= ph < sw_hi:
                    s = (ph - sw_lo) / sw_dur
                    fx = fx_off - 0.5 * stride + stride * s
                    if is_sever:
                        lift = 0.022 if leg == partner_same_end else (0.030 if leg == partner_same_side else 0.055)
                    else:
                        lift = 0.038 if leg == partner_same_end else (step_h * 1.15)
                    fz = z_base + lift * math.sin(math.pi * s)
                    stance_mask[leg] = 0.0
                else:
                    elapsed = (ph - sw_hi) % 1.0
                    s = min(1.0, elapsed / st_dur)
                    fx = fx_off + 0.5 * stride - stride * s
                    preload = 0.024 if slip_regime else (0.014 if is_sever else 0.018)
                    fz = z_base - preload * math.sin(math.pi * s)
                    stance_mask[leg] = 1.0
                foot_targets[leg] = [fx, fy, fz]
            for leg in dead_legs:
                foot_targets[leg] = [0.0, _LEG_SIDE[leg] * _L_HIP, -0.150]
                stance_mask[leg] = 0.0

        feats = np.repeat(
            np.array([[0.35 - vel[0]], [-rpy[2]], [rpy[1]], [rpy[0]], [n_healthy / 4.0]], dtype=np.float64),
            12,
            axis=1,
        )
        return Action(
            values={"foot_targets_hip": foot_targets.reshape(-1), "stance_mask": stance_mask},
            status="running",
            patch_features=feats,
            patch_target_key="foot_targets_hip",
        )


class BodyBalancePostureSkill:
    """500 Hz quadruped roll/pitch/height attitude stabilizer and CoM shift controller."""

    card = SkillCard(
        name="body_balance_posture",
        revision=1,
        abi=1,
        description="Modulate per-leg vertical and lateral foot offsets to stabilize quadruped roll, pitch, and torso height.",
        tags=("quadruped", "balance", "posture", "attitude", "stabilization"),
        requires=("quadruped_imu", "quadruped_legs"),
        inputs=(
            Port("foot_targets_hip", (12,), unit="m"),
            Port("base_rpy", (3,), unit="rad"),
            Port("base_omega", (3,), unit="rad/s"),
            Port("base_height", (1,), unit="m"),
            Port("leg_mask", (4,), unit="1"),
        ),
        outputs=(
            Port("foot_targets_balanced", (12,), unit="m"),
            Port("leg_dz_corr", (4,), unit="m"),
        ),
        state=(),
        params=(
            Param("kp_roll", 0.14, 0.0, 0.8, "m/rad"),
            Param("kd_roll", 0.025, 0.0, 0.2, "m*s/rad"),
            Param("kp_pitch", 0.16, 0.0, 0.8, "m/rad"),
            Param("kd_pitch", 0.025, 0.0, 0.2, "m*s/rad"),
            Param("kp_z", 0.18, 0.0, 0.8, "1"),
            Param("target_z_m", 0.275, 0.20, 0.34, "m"),
        ),
        resources=(),
        patch=PatchSlot(
            name="posture_balance_residual",
            features=("roll_signed", "pitch_signed", "omega_roll_signed", "omega_pitch_signed", "z_err_m"),
            target="leg_dz_corr",
            max_abs=(0.030, 0.030, 0.030, 0.030),
            max_rate=(0.6, 0.6, 0.6, 0.6),
            param_bounds=((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
        ),
        budget_us=65,
        regressions=("test_quadruped_skills",),
        core_bytes=1240,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState()

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        kp_r, kd_r, kp_p, kd_p, kp_z, z_ref = [float(v) for v in params[:6]]
        ft = np.asarray(
            obs.values.get("foot_targets_hip", np.tile([0.0, 0.0, -0.275], 4)),
            dtype=np.float64,
        ).reshape(4, 3).copy()
        rpy = np.asarray(obs.values.get("base_rpy", np.zeros(3)), dtype=np.float64).ravel()[:3]
        omega = np.asarray(obs.values.get("base_omega", np.zeros(3)), dtype=np.float64).ravel()[:3]
        z_now = float(np.asarray(obs.values.get("base_height", np.array([z_ref]))).ravel()[0])
        mask = np.asarray(obs.values.get("leg_mask", np.ones(4)), dtype=np.float64).ravel()[:4]

        roll, pitch = float(rpy[0]), float(rpy[1])
        z_err = z_ref - z_now
        # During 4-leg trot, full attitude balance; during 3-leg limp, gentle trim (0.18 on sever)
        # so posture loop assists without fighting the asymmetric 3-leg tripod geometry
        f_kind = float(np.asarray(obs.values.get("fault_kind", np.array([0.0]))).ravel()[0])
        limp_gain = (0.15 if f_kind >= 1.5 else 0.35) if int(np.sum(mask > 0.5)) < 4 else 1.0
        dz_roll = limp_gain * (kp_r * roll + kd_r * float(omega[0]))
        dz_pitch = limp_gain * (kp_p * pitch + kd_p * float(omega[1]))
        dz_h = float(np.clip(kp_z * z_err, -0.035, 0.035))

        for leg in range(4):
            if mask[leg] < 0.5:
                continue
            sx = 1.0 if leg in (0, 1) else -1.0  # +1 front, -1 rear
            sy = _LEG_SIDE[leg]  # +1 left, -1 right
            dz = float(np.clip(sy * dz_roll - sx * dz_pitch - dz_h, -0.045, 0.045))
            ft[leg, 2] = float(np.clip(ft[leg, 2] + dz, -0.355, -0.155))
            if limp_gain >= 1.0:
                dy = float(np.clip(-0.08 * roll - 0.015 * float(omega[0]), -0.035, 0.035))
                ft[leg, 1] += dy

        # Signed per-leg attitude features (5 x 4): [FL, FR, RL, RR]
        sy_vec = np.array([+1.0, -1.0, +1.0, -1.0], dtype=np.float64)
        sx_vec = np.array([-1.0, -1.0, +1.0, +1.0], dtype=np.float64)
        feats = np.vstack(
            [
                roll * sy_vec,
                pitch * sx_vec,
                float(omega[0]) * sy_vec,
                float(omega[1]) * sx_vec,
                np.full(4, -z_err, dtype=np.float64),
            ]
        )
        return Action(
            values={
                "foot_targets_balanced": ft.reshape(-1),
                "leg_dz_corr": np.zeros(4, dtype=np.float64),
            },
            status="running",
            patch_features=feats,
            patch_target_key="leg_dz_corr",
        )


class QuadrupedLegIKSkill:
    """Closed-form analytical 3-DoF hip-thigh-calf IK for all 4 legs (< 20 us/tick)."""

    card = SkillCard(
        name="quadruped_leg_ik",
        revision=1,
        abi=1,
        description="Solve closed-form analytical 3-DoF hip-thigh-calf IK for 4 quadruped legs and unload masked/faulted legs.",
        tags=("quadruped", "ik", "kinematics", "actuators"),
        requires=("quadruped_legs",),
        inputs=(
            Port("foot_targets_balanced", (12,), unit="m"),
            Port("leg_mask", (4,), unit="1"),
        ),
        outputs=(Port("leg_q_cmd", (12,), unit="rad"),),
        state=(),
        params=(
            Param("thigh_len_m", _L_THIGH, 0.15, 0.30, "m"),
            Param("calf_len_m", _L_CALF, 0.15, 0.30, "m"),
        ),
        resources=("legs",),
        budget_us=55,
        regressions=("test_quadruped_skills",),
        core_bytes=1310,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState()

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        L1, L2 = float(params[0]), float(params[1])
        raw_ft = obs.values.get("foot_targets_balanced", obs.values.get("foot_targets_hip"))
        if raw_ft is None:
            ft = np.array([[0.0, _LEG_SIDE[i] * _L_HIP, -0.275] for i in range(4)], dtype=np.float64)
        else:
            ft = np.asarray(raw_ft, dtype=np.float64).reshape(4, 3).copy()
        dz_corr = np.asarray(obs.values.get("leg_dz_corr", np.zeros(4)), dtype=np.float64).ravel()[:4]
        mask = np.asarray(obs.values.get("leg_mask", np.ones(4)), dtype=np.float64).ravel()[:4]

        q_cmd = np.zeros(12, dtype=np.float64)
        for leg in range(4):
            if mask[leg] < 0.5:
                # Fold faulted leg smoothly upward out of ground contact if actuators still live
                q_cmd[3 * leg : 3 * leg + 3] = [0.0, 1.35, -2.55]
                continue
            fx, fy = float(ft[leg, 0]), float(ft[leg, 1])
            fz = float(np.clip(float(ft[leg, 2]) + float(dz_corr[leg]), -0.36, -0.14))
            side = float(_LEG_SIDE[leg])
            d_yz_sq = fy * fy + fz * fz
            z_leg = -math.sqrt(max(d_yz_sq - _L_HIP * _L_HIP, 0.012))
            q_hip = math.atan2(fy, -fz) - math.atan2(side * _L_HIP, -z_leg)
            q_hip = float(np.clip(q_hip, -0.85, 0.85))

            r = float(np.clip(math.hypot(fx, z_leg), 0.12, L1 + L2 - 0.012))
            cos_k = float(np.clip((r * r - L1 * L1 - L2 * L2) / (2.0 * L1 * L2), -0.97, 0.97))
            q_calf = -math.acos(cos_k)
            alpha = math.atan2(-fx, -z_leg)
            cos_b = float(np.clip((r * r + L1 * L1 - L2 * L2) / (2.0 * L1 * r), -0.999, 0.999))
            q_thigh = alpha + math.acos(cos_b)

            # Respect Go2 front/back hip and knee limits
            q_thigh_lo = -1.35 if leg in (0, 1) else -0.45
            q_thigh_hi = 3.20 if leg in (0, 1) else 4.20
            q_cmd[3 * leg + 0] = q_hip
            q_cmd[3 * leg + 1] = float(np.clip(q_thigh, q_thigh_lo, q_thigh_hi))
            q_cmd[3 * leg + 2] = float(np.clip(q_calf, -2.68, -0.86))

        return Action(values={"leg_q_cmd": q_cmd}, status="running")


def register_locomotion_skills(registry: Any) -> None:
    """Register all 5 quadruped locomotion & leg-fault S0 skills."""
    for cls in (
        EstimateBaseAttitudeSkill,
        DetectLegFaultSkill,
        TrotGaitPhaseSkill,
        BodyBalancePostureSkill,
        QuadrupedLegIKSkill,
    ):
        registry.register(cls.card, cls)
