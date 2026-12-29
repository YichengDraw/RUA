"""G13 S0 Atomic Skills: Dual-Arm 500 Hz Ballistic Toss-and-Catch & High-Speed Pole Slalom.

Zero simulator privileges, pure stdlib + NumPy (Zone 1).
Includes pure-NumPy discrete-time algebraic Riccati (DARE) solver computed once at reset()
so 500 Hz control ticks execute only a single 1x4 dot product!
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rua.skills.card import Action, Observation, Param, PatchSlot, Port, SkillCard, SkillState

GRAVITY = 9.81


def solve_dare_pure_numpy(
    A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray, *, max_iter: int = 400
) -> np.ndarray:
    """Solve discrete-time LQR gain K using pure-NumPy Riccati iteration (no SciPy)."""
    P = Q.copy()
    for _ in range(max_iter):
        BtP = B.T @ P
        K = np.linalg.solve(R + BtP @ B, BtP @ A)
        P_next = Q + A.T @ P @ (A - B @ K)
        if float(np.max(np.abs(P_next - P))) < 1e-10:
            P = P_next
            break
        P = P_next
    BtP = B.T @ P
    return np.linalg.solve(R + BtP @ B, BtP @ A)


class EstimateObjectMotionSkill:
    """Causal short-window parabolic position/velocity estimator from noisy poses."""

    card = SkillCard(
        name="estimate_object_motion",
        revision=1,
        abi=1,
        description="Estimate 3D airborne object position and velocity from noisy timestamped poses.",
        tags=("dynamic", "ballistic", "estimation", "toss", "g13"),
        requires=("object_pose_sensor",),
        inputs=(
            Port("obj_pos_meas", (3,), unit="m", frame="world"),
            Port("sim_time_s", (1,), unit="s", frame="world"),
        ),
        outputs=(
            Port("obj_pos_est", (3,), unit="m", frame="world"),
            Port("obj_vel_est", (3,), unit="m/s", frame="world"),
            Port("object_airborne", (1,), unit="bool", frame="world"),
        ),
        state=(),
        params=(
            Param("window_len", 12.0, 4.0, 40.0, "ticks"),
            Param("airborne_z_m", 0.22, 0.05, 1.0, "m"),
            Param("airborne_speed_m_s", 0.45, 0.1, 3.0, "m/s"),
        ),
        resources=(),
        budget_us=85,
        regressions=("test_ballistic_estimator",),
        core_bytes=1240,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(
            values={
                "ts": np.zeros(40, dtype=np.float64),
                "ps": np.zeros((40, 3), dtype=np.float64),
            },
            scalars={"count": 0.0},
        )

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        p = np.asarray(obs.values["obj_pos_meas"], dtype=np.float64).ravel()[:3]
        t = float(np.asarray(obs.values.get("sim_time_s", np.array([obs.tick * 0.002]))).ravel()[0])
        win = max(4, min(40, int(round(params[0]))))
        c = int(state.scalars["count"])
        ts = state.values["ts"]
        ps = state.values["ps"]

        if c < win:
            ts[c] = t
            ps[c] = p
            c += 1
            state.scalars["count"] = float(c)
        else:
            ts[: win - 1] = ts[1:win]
            ps[: win - 1] = ps[1:win]
            ts[win - 1] = t
            ps[win - 1] = p

        if c < 3:
            vel = np.zeros(3, dtype=np.float64)
            pos_est = p.copy()
        else:
            dt = ts[:c] - ts[c - 1]  # negative to 0
            # Remove known ballistic gravity on z for linear velocity fit: z - 0.5*(-g)*dt^2
            y = ps[:c].copy()
            y[:, 2] += 0.5 * GRAVITY * (dt * dt)
            # Weighted linear least squares: [1, dt] @ [p_now, v_now] = y
            X = np.column_stack([np.ones(c, dtype=np.float64), dt])
            coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            pos_est = coef[0]
            vel = coef[1]

        speed = float(np.linalg.norm(vel))
        airborne = float(pos_est[2] >= float(params[1]) and speed >= float(params[2]))
        return Action(
            values={
                "obj_pos_est": pos_est,
                "obj_vel_est": vel,
                "object_airborne": np.array([airborne]),
            },
            status="running",
        )


class LaunchBallisticSkill:
    """Compute ballistic release velocity and drive throwing arm to launch + release."""

    card = SkillCard(
        name="launch_ballistic",
        revision=1,
        abi=1,
        description="Compute ballistic release velocity v0=(rc-r0-0.5*g*T^2)/T and execute synced throw.",
        tags=("dynamic", "ballistic", "throw", "bimanual", "g13"),
        requires=("dual_arm",),
        inputs=(
            Port("left_ee_pos", (3,), unit="m", frame="world"),
            Port("catch_nominal", (3,), unit="m", frame="world"),
            Port("sim_time_s", (1,), unit="s", frame="world"),
        ),
        outputs=(
            Port("left_ee_target", (3,), unit="m", frame="world"),
            Port("left_vel_target", (3,), unit="m/s", frame="world"),
            Port("left_grip_cmd", (1,), unit="1", frame="hand"),
            Port("released_flag", (1,), unit="bool", frame="world"),
        ),
        state=(),
        params=(
            Param("flight_time_s", 0.36, 0.16, 0.70, "s"),
            Param("windup_s", 0.28, 0.10, 0.80, "s"),
            Param("accel_s", 0.22, 0.08, 0.50, "s"),
            Param("release_lead_s", 0.012, 0.0, 0.05, "s"),
            Param("v_scale", 1.18, 0.75, 1.35, "1"),
        ),
        resources=("left_arm",),
        patch=PatchSlot(
            name="launch_vel_bias",
            features=("v0_des", "release_pos", "catch_pos", "ee_vel_err"),
            target="v0_eff",
            max_abs=(0.6, 0.6, 0.6),
            max_rate=(12.0, 12.0, 12.0),
            param_bounds=((0.0, 2.0), (0.0, 2.0), (0.0, 1.0)),
        ),
        budget_us=95,
        regressions=("test_ballistic_launch_math",),
        core_bytes=1480,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(
            values={
                "p_start": np.zeros(3, dtype=np.float64),
                "p_release": np.zeros(3, dtype=np.float64),
                "v0": np.zeros(3, dtype=np.float64),
            },
            scalars={"t0": 0.0},
            flags={"init": False, "released": False},
        )

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        ee = np.asarray(obs.values["left_ee_pos"], dtype=np.float64).ravel()[:3]
        r_catch = np.asarray(obs.values["catch_nominal"], dtype=np.float64).ravel()[:3]
        r_rel = np.asarray(obs.values.get("release_nominal", ee + np.array([0.0, -0.06, 0.12])), dtype=np.float64).ravel()[:3]
        t_now = float(np.asarray(obs.values.get("sim_time_s", np.array([obs.tick * 0.002]))).ravel()[0])
        T_flight, t_wind, t_acc, t_lead, v_scale = (
            float(params[0]),
            float(params[1]),
            float(params[2]),
            float(params[3]),
            float(params[4]),
        )

        if not state.flags["init"]:
            state.values["p_start"] = ee.copy()
            state.values["p_release"] = r_rel.copy()
            g_vec = np.array([0.0, 0.0, -GRAVITY], dtype=np.float64)
            v0 = v_scale * (r_catch - r_rel - 0.5 * g_vec * (T_flight * T_flight)) / T_flight
            state.values["v0"] = v0
            state.scalars["t0"] = t_now
            state.flags["init"] = True

        t_rel = t_now - state.scalars["t0"]
        v0 = state.values["v0"]
        p_rel = state.values["p_release"]
        p_wind = p_rel - 0.5 * v0 * t_acc

        if t_rel < t_wind:
            # Smoothly wind up to launch start point
            u = float(np.clip(t_rel / t_wind, 0.0, 1.0))
            s = 3.0 * u * u - 2.0 * u * u * u
            target = state.values["p_start"] + s * (p_wind - state.values["p_start"])
            vel_t = np.zeros(3, dtype=np.float64)
            grip = 0.0  # closed
        elif t_rel < t_wind + t_acc:
            # Constant-acceleration launch stroke reaching v0 at p_rel
            tau = t_rel - t_wind
            a_stroke = v0 / t_acc
            target = p_wind + 0.5 * a_stroke * (tau * tau)
            vel_t = a_stroke * tau
            grip = 1.0 if tau >= (t_acc - t_lead) else 0.0
            if grip > 0.5:
                state.flags["released"] = True
        else:
            # Follow-through deceleration after release
            tau_post = min(0.18, t_rel - (t_wind + t_acc))
            target = p_rel + v0 * tau_post * np.exp(-6.0 * tau_post)
            vel_t = np.zeros(3, dtype=np.float64)
            grip = 1.0
            state.flags["released"] = True

        feats = np.vstack([v0, p_rel, r_catch, target - ee])
        return Action(
            values={
                "left_ee_target": target,
                "left_vel_target": vel_t,
                "left_grip_cmd": np.array([grip]),
                "v0_eff": v0.copy(),
                "released_flag": np.array([1.0 if state.flags["released"] else 0.0]),
            },
            status="done" if (state.flags["released"] and t_rel > t_wind + t_acc + 0.12) else "running",
            reason="released" if state.flags["released"] else "launching",
            patch_features=feats,
            patch_target_key="v0_eff",
        )


class PredictBallisticInterceptSkill:
    """Live parabolic predictor finding reachable intercept point & time for catching arm."""

    card = SkillCard(
        name="predict_ballistic_intercept",
        revision=1,
        abi=1,
        description="Solve parabolic intercept point & time inside receiver reachable workspace.",
        tags=("dynamic", "ballistic", "intercept", "catch", "g13"),
        requires=("dual_arm", "object_pose_sensor"),
        inputs=(
            Port("obj_pos_est", (3,), unit="m", frame="world"),
            Port("obj_vel_est", (3,), unit="m/s", frame="world"),
            Port("catch_nominal", (3,), unit="m", frame="world"),
        ),
        outputs=(
            Port("intercept_pos", (3,), unit="m", frame="world"),
            Port("intercept_vel", (3,), unit="m/s", frame="world"),
            Port("time_to_intercept", (1,), unit="s", frame="world"),
        ),
        state=(),
        params=(
            Param("catch_z_min_m", 0.24, 0.10, 0.70, "m"),
            Param("catch_z_max_m", 0.72, 0.30, 1.10, "m"),
            Param("horizon_s", 0.65, 0.15, 1.20, "s"),
        ),
        resources=(),
        budget_us=80,
        regressions=("test_ballistic_intercept_solver",),
        core_bytes=1120,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState()

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        p = np.asarray(obs.values["obj_pos_est"], dtype=np.float64).ravel()[:3]
        v = np.asarray(obs.values["obj_vel_est"], dtype=np.float64).ravel()[:3]
        c_nom = np.asarray(obs.values["catch_nominal"], dtype=np.float64).ravel()[:3]
        z_min, z_max, horizon = float(params[0]), float(params[1]), float(params[2])
        airborne = float(np.asarray(obs.values.get("object_airborne", np.array([0.0]))).ravel()[0]) > 0.5

        if not airborne:
            return Action(
                values={
                    "intercept_pos": c_nom.copy(),
                    "intercept_vel": np.zeros(3, dtype=np.float64),
                    "time_to_intercept": np.array([horizon]),
                },
                status="running",
            )

        # Sample 32 candidate future times along parabola and pick closest reachable point to c_nom
        ts = np.linspace(0.02, horizon, 32)
        g_vec = np.array([0.0, 0.0, -GRAVITY], dtype=np.float64)
        pts = p[None, :] + ts[:, None] * v[None, :] + 0.5 * (ts * ts)[:, None] * g_vec[None, :]
        valid = (pts[:, 2] >= z_min) & (pts[:, 2] <= z_max)
        dists = np.linalg.norm(pts - c_nom[None, :], axis=1)
        if np.any(valid):
            dists = np.where(valid, dists, 1e6)
        best = int(np.argmin(dists))
        t_star = float(ts[best])
        p_star = pts[best].copy()
        # Clamp intercept within 0.28 m radius of receiver nominal zone
        offset = p_star - c_nom
        off_n = float(np.linalg.norm(offset))
        if off_n > 0.28:
            p_star = c_nom + offset * (0.28 / off_n)
        v_star = v + g_vec * t_star
        return Action(
            values={
                "intercept_pos": p_star,
                "intercept_vel": v_star,
                "time_to_intercept": np.array([t_star]),
            },
            status="running",
        )


class SoftCatchDampSkill:
    """Velocity-matched interception + compliant retreat damping + secure catch hold."""

    card = SkillCard(
        name="soft_catch_damp",
        revision=1,
        abi=1,
        description="Track predicted intercept, match incoming object velocity, and damp softly on contact.",
        tags=("dynamic", "catch", "impedance", "damping", "g13"),
        requires=("dual_arm",),
        inputs=(
            Port("right_ee_pos", (3,), unit="m", frame="world"),
            Port("obj_pos_est", (3,), unit="m", frame="world"),
            Port("intercept_pos", (3,), unit="m", frame="world"),
            Port("intercept_vel", (3,), unit="m/s", frame="world"),
        ),
        outputs=(
            Port("right_ee_target", (3,), unit="m", frame="world"),
            Port("right_grip_cmd", (1,), unit="1", frame="hand"),
        ),
        state=(),
        params=(
            Param("catch_radius_m", 0.085, 0.03, 0.18, "m"),
            Param("retreat_dist_m", 0.075, 0.01, 0.20, "m"),
            Param("damp_tau_s", 0.14, 0.04, 0.40, "s"),
        ),
        resources=("right_arm",),
        patch=PatchSlot(
            name="catch_target_bias",
            features=("obj_to_ee", "intercept_err", "intercept_vel", "retreat_dir"),
            target="right_ee_target",
            max_abs=(0.12, 0.12, 0.12),
            max_rate=(3.0, 3.0, 3.0),
            param_bounds=((0.0, 2.0), (0.0, 2.0), (0.0, 1.0)),
        ),
        budget_us=90,
        regressions=("test_soft_catch_damping",),
        core_bytes=1260,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(
            values={
                "catch_pt": np.zeros(3, dtype=np.float64),
                "retreat_vec": np.zeros(3, dtype=np.float64),
            },
            scalars={"catch_ticks": 0.0},
            flags={"caught": False},
        )

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        ee = np.asarray(obs.values["right_ee_pos"], dtype=np.float64).ravel()[:3]
        obj = np.asarray(obs.values["obj_pos_est"], dtype=np.float64).ravel()[:3]
        p_int = np.asarray(obs.values["intercept_pos"], dtype=np.float64).ravel()[:3]
        v_int = np.asarray(obs.values["intercept_vel"], dtype=np.float64).ravel()[:3]
        rad, retreat_d, damp_tau = float(params[0]), float(params[1]), float(params[2])
        released = float(np.asarray(obs.values.get("released_flag", np.array([1.0]))).ravel()[0]) > 0.5

        dist_obj = float(np.linalg.norm(obj - ee))
        if not state.flags["caught"]:
            if released and dist_obj <= rad:
                state.flags["caught"] = True
                state.values["catch_pt"] = ee.copy()
                v_n = float(np.linalg.norm(v_int))
                state.values["retreat_vec"] = (
                    (v_int / v_n) * retreat_d if v_n > 0.1 else np.array([0.0, 0.0, -0.04])
                )
                state.scalars["catch_ticks"] = 0.0
            target = p_int.copy()
            grip = 1.0  # wide open cradle waiting for intercept
        else:
            state.scalars["catch_ticks"] += 1.0
            t_c = state.scalars["catch_ticks"] * 0.002
            alpha = 1.0 - float(np.exp(-t_c / max(damp_tau, 0.02)))
            target = state.values["catch_pt"] + alpha * state.values["retreat_vec"]
            grip = 0.0  # secure closed grasp

        done = state.flags["caught"] and state.scalars["catch_ticks"] >= 260.0
        feats = np.vstack([obj - ee, p_int - ee, v_int, state.values["retreat_vec"]])
        return Action(
            values={"right_ee_target": target, "right_grip_cmd": np.array([grip])},
            status="done" if done else "running",
            reason="caught_and_damped" if state.flags["caught"] else "tracking_intercept",
            patch_features=feats,
            patch_target_key="right_ee_target",
        )


class SlalomCarryProfileSkill:
    """Quintic time-scaled S-curve slalom reference for G13-B upright pole balancing."""

    card = SkillCard(
        name="slalom_carry_profile",
        revision=1,
        abi=1,
        description="Generate quintic S-curve slalom position, velocity, and acceleration references.",
        tags=("dynamic", "slalom", "balance", "pole", "g13"),
        requires=("tray_balance",),
        inputs=(Port("sim_time_s", (1,), unit="s", frame="world"),),
        outputs=(
            Port("tray_pos_ref", (3,), unit="m", frame="world"),
            Port("tray_vel_ref", (3,), unit="m/s", frame="world"),
            Port("tray_acc_ref", (3,), unit="m/s^2", frame="world"),
        ),
        state=(),
        params=(
            Param("init_s", 1.0, 0.2, 2.0, "s"),
            Param("slalom_s", 2.4, 0.8, 4.0, "s"),
            Param("x_span_m", 0.70, 0.2, 1.2, "m"),
            Param("y_amp_m", 0.075, 0.0, 0.25, "m"),
            Param("height_m", 0.48, 0.2, 0.9, "m"),
            Param("preview_s", 0.0, 0.0, 0.35, "s"),
        ),
        resources=(),
        budget_us=55,
        regressions=("test_slalom_profile_smooth",),
        core_bytes=980,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState()

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        t_raw = float(np.asarray(obs.values.get("sim_time_s", np.array([obs.tick * 0.002]))).ravel()[0])
        t_init, T, x_span, y_amp, h = (
            float(params[0]),
            float(params[1]),
            float(params[2]),
            float(params[3]),
            float(params[4]),
        )
        preview = float(params[5]) if params.size > 5 else 0.0
        t = t_raw + preview
        if t <= t_init:
            p = np.array([-0.5 * x_span, 0.0, h], dtype=np.float64)
            v = np.zeros(3, dtype=np.float64)
            a = np.zeros(3, dtype=np.float64)
            status = "running"
        elif t <= t_init + T:
            tau = (t - t_init) / T
            s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
            sd = (30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4) / T
            sdd = (60.0 * tau - 180.0 * tau**2 + 120.0 * tau**3) / (T * T)
            ang = 2.0 * np.pi * s
            p = np.array([x_span * (s - 0.5), y_amp * np.sin(ang), h], dtype=np.float64)
            v = np.array([x_span * sd, y_amp * 2.0 * np.pi * np.cos(ang) * sd, 0.0], dtype=np.float64)
            a = np.array(
                [
                    x_span * sdd,
                    y_amp * (2.0 * np.pi * np.cos(ang) * sdd - (2.0 * np.pi) ** 2 * np.sin(ang) * sd * sd),
                    0.0,
                ],
                dtype=np.float64,
            )
            status = "running"
        else:
            p = np.array([0.5 * x_span, 0.0, h], dtype=np.float64)
            v = np.zeros(3, dtype=np.float64)
            a = np.zeros(3, dtype=np.float64)
            status = "done" if t >= t_init + T + 1.0 else "running"

        return Action(
            values={"tray_pos_ref": p, "tray_vel_ref": v, "tray_acc_ref": a},
            status=status,
        )


class UprightBalanceLQRSkill:
    """500 Hz pure-NumPy discrete LQR stabilizing an unattached 2D inverted pole on a moving tray."""

    card = SkillCard(
        name="upright_balance_lqr",
        revision=1,
        abi=1,
        description="Stabilize a 2D unattached inverted pole on a fast S-curve tray via discrete LQR.",
        tags=("dynamic", "lqr", "balance", "pole", "slalom", "g13"),
        requires=("tray_balance",),
        inputs=(
            Port("tray_pos", (3,), unit="m", frame="world"),
            Port("tray_vel", (3,), unit="m/s", frame="world"),
            Port("pole_tilt_xy", (2,), unit="rad", frame="world"),
            Port("pole_omega_xy", (2,), unit="rad/s", frame="world"),
            Port("tray_pos_ref", (3,), unit="m", frame="world"),
            Port("tray_vel_ref", (3,), unit="m/s", frame="world"),
            Port("tray_acc_ref", (3,), unit="m/s^2", frame="world"),
        ),
        outputs=(Port("tray_acc_cmd", (3,), unit="m/s^2", frame="world"),),
        state=(),
        params=(
            Param("pole_eff_len_m", 0.33, 0.08, 0.80, "m"),
            Param("q_pos", 34000.0, 2.0, 50000.0, "1"),
            Param("q_vel", 2100.0, 1.0, 5000.0, "1"),
            Param("q_tilt", 580.0, 10.0, 4000.0, "1"),
            Param("q_omega", 95.0, 1.0, 800.0, "1"),
            Param("r_acc", 0.005, 0.002, 5.0, "1"),
            Param("max_acc_m_s2", 30.0, 3.0, 32.0, "m/s^2"),
        ),
        resources=("tray",),
        patch=PatchSlot(
            name="lqr_acc_patch",
            features=("pos_err", "vel_err", "tilt_vec", "omega_vec"),
            target="tray_acc_cmd",
            max_abs=(5.0, 5.0, 2.0),
            max_rate=(90.0, 90.0, 40.0),
            param_bounds=((0.0, 3.0), (0.0, 3.0), (0.0, 1.0)),
        ),
        budget_us=75,
        regressions=("test_upright_lqr_stabilizes",),
        core_bytes=1380,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(
            values={"K": np.zeros((1, 4), dtype=np.float64), "th_eq_prev": np.zeros(2, dtype=np.float64)},
            flags={"solved": False},
        )

    def _compute_K(self, params: np.ndarray, dt: float = 0.002) -> np.ndarray:
        ell = float(params[0])
        # Continuous cart-pole: x = [e_p, e_v, theta, theta_dot], u = a_tray
        # theta_ddot = (g * theta - u) / ell  (positive theta tilts in +x; +u accelerates tray under COM)
        Ac = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, GRAVITY / ell, 0.0],
            ],
            dtype=np.float64,
        )
        Bc = np.array([[0.0], [1.0], [0.0], [-1.0 / ell]], dtype=np.float64)
        Ad = np.eye(4) + Ac * dt + 0.5 * (Ac @ Ac) * (dt * dt)
        Bd = (np.eye(4) * dt + 0.5 * Ac * (dt * dt)) @ Bc
        Q = np.diag([float(params[1]), float(params[2]), float(params[3]), float(params[4])])
        R = np.array([[float(params[5])]], dtype=np.float64)
        return solve_dare_pure_numpy(Ad, Bd, Q, R)

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        if not state.flags["solved"]:
            state.values["K"] = self._compute_K(params)
            state.flags["solved"] = True

        K = state.values["K"][0]  # shape (4,)
        p = np.asarray(obs.values["tray_pos"], dtype=np.float64).ravel()[:3]
        v = np.asarray(obs.values["tray_vel"], dtype=np.float64).ravel()[:3]
        th = np.asarray(obs.values["pole_tilt_xy"], dtype=np.float64).ravel()[:2]
        om = np.asarray(obs.values["pole_omega_xy"], dtype=np.float64).ravel()[:2]
        p_ref = np.asarray(obs.values["tray_pos_ref"], dtype=np.float64).ravel()[:3]
        v_ref = np.asarray(obs.values["tray_vel_ref"], dtype=np.float64).ravel()[:3]
        a_ref = np.asarray(obs.values["tray_acc_ref"], dtype=np.float64).ravel()[:3]
        a_max = float(params[6])

        # Pure trajectory-tracking LQR with equilibrium lean feedforward
        th_eq = np.clip(a_ref[:2] / GRAVITY, -0.22, 0.22)
        a_cmd = np.zeros(3, dtype=np.float64)
        for ax in (0, 1):
            x_state = np.array([p[ax] - p_ref[ax], v[ax] - v_ref[ax], th[ax] - th_eq[ax], om[ax]])
            a_cmd[ax] = float(a_ref[ax] - np.dot(K, x_state))
        a_cmd[2] = 60.0 * (p_ref[2] - p[2]) - 14.0 * v[2]
        a_cmd = np.clip(a_cmd, -a_max, a_max)

        feats = np.vstack(
            [
                p - p_ref,
                v - v_ref,
                np.array([th[0], th[1], 0.0]),
                np.array([om[0], om[1], 0.0]),
            ]
        )
        return Action(
            values={"tray_acc_cmd": a_cmd, "pole_tilt_rad": np.array([float(np.linalg.norm(th))])},
            status="running",
            patch_features=feats,
            patch_target_key="tray_acc_cmd",
        )


def register_dynamic_skills(registry: Any) -> None:
    """Register all G13 dynamic acrobatics S0 atomic skills."""
    for cls in (
        EstimateObjectMotionSkill,
        LaunchBallisticSkill,
        PredictBallisticInterceptSkill,
        SoftCatchDampSkill,
        SlalomCarryProfileSkill,
        UprightBalanceLQRSkill,
    ):
        registry.register(cls.card, cls)
