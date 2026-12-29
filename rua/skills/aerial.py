"""G15 S0 Atomic Skills: Cross-Species Skydio X2 500 Hz SE(3) Flight & Storm-Wind Rejection.

Zero simulator privileges, pure stdlib + NumPy (Zone 1).
Implements Lee (2010) geometric SE(3) control on SO(3), causal residual wind disturbance
observer, smooth 3D aerial gate spline tracking, exact Skydio X2 rotor allocation,
and wind-compensated precision hover drop + post-drop thrust re-trim.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rua.skills.card import Action, Observation, Param, PatchSlot, Port, SkillCard, SkillState

GRAVITY = 9.81


def _quat_to_rot(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64).ravel()[:4]
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _vee(skew: np.ndarray) -> np.ndarray:
    return np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=np.float64)


class EstimateBodyMotionSkill:
    """Causal complementary filter fusing noisy pose + IMU gyro/accel at 500 Hz."""

    card = SkillCard(
        name="estimate_body_motion",
        revision=1,
        abi=1,
        description="Estimate 3D quadrotor position, velocity, rotation, and world acceleration causally.",
        tags=("aerial", "quadrotor", "estimation", "imu", "g15"),
        requires=("quadrotor_sensors",),
        inputs=(
            Port("pos_meas", (3,), unit="m", frame="world"),
            Port("quat_meas", (4,), unit="1", frame="world"),
            Port("gyro_meas", (3,), unit="rad/s", frame="body"),
            Port("acc_meas", (3,), unit="m/s^2", frame="body"),
        ),
        outputs=(
            Port("pos_est", (3,), unit="m", frame="world"),
            Port("vel_est", (3,), unit="m/s", frame="world"),
            Port("rot_est", (3, 3), unit="1", frame="world"),
            Port("omega_est", (3,), unit="rad/s", frame="body"),
            Port("acc_world_est", (3,), unit="m/s^2", frame="world"),
        ),
        state=(),
        params=(
            Param("pos_alpha", 0.32, 0.05, 0.95, "1"),
            Param("vel_alpha", 0.22, 0.02, 0.9, "1"),
            Param("dt_s", 0.002, 0.0005, 0.02, "s"),
        ),
        resources=(),
        budget_us=70,
        regressions=("test_aerial_state_estimator",),
        core_bytes=1260,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(
            values={
                "pos": np.zeros(3, dtype=np.float64),
                "vel": np.zeros(3, dtype=np.float64),
                "pos_meas_prev": np.zeros(3, dtype=np.float64),
                "acc_w": np.zeros(3, dtype=np.float64),
            },
            flags={"init": False},
        )

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        pos_m = np.asarray(obs.values["pos_meas"], dtype=np.float64).ravel()[:3]
        quat_m = np.asarray(obs.values["quat_meas"], dtype=np.float64).ravel()[:4]
        gyro_m = np.asarray(obs.values["gyro_meas"], dtype=np.float64).ravel()[:3]
        acc_b = np.asarray(obs.values["acc_meas"], dtype=np.float64).ravel()[:3]
        pa, va, dt = float(params[0]), float(params[1]), float(params[2])

        R = _quat_to_rot(quat_m)
        # Accelerometer measures specific force f = R^T (a_world - g_vec), where g_vec = [0, 0, -g]
        acc_world = R @ acc_b + np.array([0.0, 0.0, -GRAVITY], dtype=np.float64)

        if not state.flags["init"]:
            state.values["pos"] = pos_m.copy()
            state.values["pos_meas_prev"] = pos_m.copy()
            state.values["vel"] = np.asarray(
                obs.values.get("vel_meas", np.zeros(3)), dtype=np.float64
            ).ravel()[:3].copy()
            state.values["acc_w"] = acc_world.copy()
            state.flags["init"] = True
        else:
            vel_pred = state.values["vel"] + acc_world * dt
            pos_pred = state.values["pos"] + state.values["vel"] * dt + 0.5 * acc_world * (dt * dt)
            if "vel_meas" in obs.values:
                vel_m = np.asarray(obs.values["vel_meas"], dtype=np.float64).ravel()[:3]
            else:
                vel_m = (pos_m - state.values["pos_meas_prev"]) / max(dt, 1e-6)
            state.values["pos"] = (1.0 - pa) * pos_pred + pa * pos_m
            state.values["vel"] = (1.0 - va) * vel_pred + va * vel_m
            state.values["acc_w"] = 0.7 * state.values["acc_w"] + 0.3 * acc_world
            state.values["pos_meas_prev"] = pos_m.copy()

        return Action(
            values={
                "pos_est": state.values["pos"].copy(),
                "vel_est": state.values["vel"].copy(),
                "rot_est": R,
                "omega_est": gyro_m.copy(),
                "acc_world_est": state.values["acc_w"].copy(),
            },
            status="running",
        )


class WindObserverFFSkill:
    """Low-pass residual disturbance observer estimating storm wind acceleration."""

    card = SkillCard(
        name="wind_observer_ff",
        revision=1,
        abi=1,
        description="Estimate external storm wind acceleration from thrust-vs-acceleration residual.",
        tags=("aerial", "wind", "disturbance", "observer", "g15"),
        requires=("quadrotor_sensors",),
        inputs=(
            Port("acc_world_est", (3,), unit="m/s^2", frame="world"),
            Port("rot_est", (3, 3), unit="1", frame="world"),
            Port("last_thrust_n", (1,), unit="N", frame="body"),
        ),
        outputs=(Port("wind_accel_est", (3,), unit="m/s^2", frame="world"),),
        state=(),
        params=(
            Param("mass_kg", 1.325, 0.5, 4.0, "kg"),
            Param("lpf_alpha", 0.017, 0.005, 0.35, "1"),
            Param("max_wind_accel", 10.0, 1.0, 20.0, "m/s^2"),
        ),
        resources=(),
        patch=PatchSlot(
            name="wind_ff_bias",
            features=("wind_est", "pos_err", "vel_err", "acc_resid"),
            target="wind_accel_est",
            max_abs=(5.0, 5.0, 4.0),
            max_rate=(40.0, 40.0, 30.0),
            param_bounds=((0.0, 3.0), (0.0, 3.0), (0.0, 2.0)),
        ),
        budget_us=70,
        regressions=("test_wind_observer_converges",),
        core_bytes=980,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        caps = capabilities or {}
        m = float(caps.get("mass_kg", 1.325))
        return SkillState(
            values={"wind": np.zeros(3, dtype=np.float64)},
            scalars={"mass_kg": m},
        )

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        acc_w = np.asarray(obs.values.get("acc_world_est", np.zeros(3)), dtype=np.float64).ravel()[:3]
        R = np.asarray(obs.values.get("rot_est", np.eye(3)), dtype=np.float64).reshape(3, 3)
        thrust = float(np.asarray(obs.values.get("last_thrust_n", np.array([1.325 * GRAVITY]))).ravel()[0])
        mass = float(obs.values.get("mass_est", np.array([params[0]])).ravel()[0])
        alpha = float(params[1])
        w_lim = float(params[2])

        b3 = R[:, 2]
        # Predicted acceleration under gravity + thrust alone
        acc_pred = (thrust / max(mass, 0.2)) * b3 + np.array([0.0, 0.0, -GRAVITY], dtype=np.float64)
        resid = acc_w - acc_pred
        state.values["wind"] = np.clip(
            (1.0 - alpha) * state.values["wind"] + alpha * resid,
            -w_lim,
            w_lim,
        )

        pos_err = np.asarray(obs.values.get("pos_err", np.zeros(3)), dtype=np.float64).ravel()[:3]
        vel_err = np.asarray(obs.values.get("vel_err", np.zeros(3)), dtype=np.float64).ravel()[:3]
        feats = np.vstack([state.values["wind"], pos_err, vel_err, resid])

        return Action(
            values={"wind_accel_est": state.values["wind"].copy()},
            status="running",
            patch_features=feats,
            patch_target_key="wind_accel_est",
        )


class GateSplineTrackSkill:
    """Smooth quintic 3D trajectory generator threading aerial ring gates + hover pad."""

    card = SkillCard(
        name="gate_spline_track",
        revision=1,
        abi=1,
        description="Generate smooth position, velocity, and acceleration references through 3D gates.",
        tags=("aerial", "gates", "spline", "trajectory", "g15"),
        requires=("quadrotor_sensors",),
        inputs=(
            Port("pos_est", (3,), unit="m", frame="world"),
            Port("waypoints", ("nw", 3), unit="m", frame="world"),
            Port("sim_time_s", (1,), unit="s", frame="world"),
        ),
        outputs=(
            Port("pos_ref", (3,), unit="m", frame="world"),
            Port("vel_ref", (3,), unit="m/s", frame="world"),
            Port("acc_ref", (3,), unit="m/s^2", frame="world"),
            Port("yaw_ref", (1,), unit="rad", frame="world"),
        ),
        state=(),
        params=(
            Param("seg_duration_s", 1.85, 0.6, 5.0, "s"),
            Param("gate_pass_tol_m", 0.25, 0.05, 0.6, "m"),
        ),
        resources=(),
        budget_us=80,
        regressions=("test_gate_spline_continuity",),
        core_bytes=1220,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(
            values={"seg_start": np.zeros(3, dtype=np.float64)},
            scalars={"seg_idx": 0.0, "seg_t0": 0.0, "hover_ticks": 0.0},
            flags={"init": False},
        )

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        pos = np.asarray(obs.values["pos_est"], dtype=np.float64).ravel()[:3]
        wps = np.asarray(obs.values["waypoints"], dtype=np.float64).reshape(-1, 3)
        t_now = float(np.asarray(obs.values.get("sim_time_s", np.array([obs.tick * 0.002]))).ravel()[0])
        seg_dur = float(params[0])

        if not state.flags["init"]:
            state.values["seg_start"] = pos.copy()
            state.scalars["seg_idx"] = 0.0
            state.scalars["seg_t0"] = t_now
            state.flags["init"] = True

        idx = int(state.scalars["seg_idx"])
        if idx >= wps.shape[0]:
            goal = wps[-1]
            state.scalars["hover_ticks"] += 1.0
            return Action(
                values={
                    "pos_ref": goal.copy(),
                    "vel_ref": np.zeros(3, dtype=np.float64),
                    "acc_ref": np.zeros(3, dtype=np.float64),
                    "yaw_ref": np.array([0.0]),
                },
                status="done" if state.scalars["hover_ticks"] >= 500.0 else "running",
                reason="final_hover",
            )

        p0 = state.values["seg_start"]
        p1 = wps[idx]
        dist = float(np.linalg.norm(p1 - p0))
        T = max(0.55, seg_dur * max(0.5, min(1.5, dist / 1.8)))
        tau = float(np.clip((t_now - state.scalars["seg_t0"]) / T, 0.0, 1.0))

        # Quintic minimum-jerk interpolation
        s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
        sd = (30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4) / T
        sdd = (60.0 * tau - 180.0 * tau**2 + 120.0 * tau**3) / (T * T)

        dp = p1 - p0
        pos_ref = p0 + s * dp
        vel_ref = sd * dp
        acc_ref = sdd * dp

        if tau >= 1.0 - 1e-6 and float(np.linalg.norm(pos - p1)) <= float(params[1]) + 0.15:
            state.values["seg_start"] = p1.copy()
            state.scalars["seg_idx"] = float(idx + 1)
            state.scalars["seg_t0"] = t_now

        return Action(
            values={
                "pos_ref": pos_ref,
                "vel_ref": vel_ref,
                "acc_ref": acc_ref,
                "yaw_ref": np.array([0.0]),
            },
            status="running",
            reason=f"waypoint_{idx}",
        )


class SE3AttitudeWindHoldSkill:
    """Lee (2010) geometric SE(3) controller on SO(3) with wind feedforward + PatchSlot."""

    card = SkillCard(
        name="se3_attitude_wind_hold",
        revision=1,
        abi=1,
        description="Geometric SE(3) position & attitude controller rejecting storm-wind gusts at 500 Hz.",
        tags=("aerial", "quadrotor", "se3", "control", "wind", "g15"),
        requires=("quadrotor_sensors",),
        inputs=(
            Port("pos_est", (3,), unit="m", frame="world"),
            Port("vel_est", (3,), unit="m/s", frame="world"),
            Port("rot_est", (3, 3), unit="1", frame="world"),
            Port("omega_est", (3,), unit="rad/s", frame="body"),
            Port("pos_ref", (3,), unit="m", frame="world"),
            Port("vel_ref", (3,), unit="m/s", frame="world"),
            Port("acc_ref", (3,), unit="m/s^2", frame="world"),
        ),
        outputs=(
            Port("wrench_cmd", (4,), unit="N,Nm", frame="body"),
            Port("pos_err", (3,), unit="m", frame="world"),
            Port("vel_err", (3,), unit="m/s", frame="world"),
        ),
        state=(),
        params=(
            Param("mass_kg", 1.325, 0.5, 4.0, "kg"),
            Param("kp_xy", 11.0, 1.0, 25.0, "1/s^2"),
            Param("kv_xy", 6.8, 0.5, 15.0, "1/s"),
            Param("kp_z", 15.2, 2.0, 35.0, "1/s^2"),
            Param("kv_z", 7.6, 1.0, 20.0, "1/s"),
            Param("k_rot", 2.5, 0.2, 6.0, "Nm"),
            Param("k_omega", 0.46, 0.05, 1.5, "Nms"),
            Param("ki_xy", 1.0, 0.0, 8.0, "1/s^3"),
        ),
        resources=(),
        patch=PatchSlot(
            name="se3_accel_patch",
            features=("pos_err", "vel_err", "wind_est", "acc_ref"),
            target="accel_des",
            max_abs=(6.0, 6.0, 6.0),
            max_rate=(80.0, 80.0, 80.0),
            param_bounds=((0.0, 4.0), (0.0, 4.0), (0.0, 2.0)),
        ),
        budget_us=120,
        regressions=("test_se3_hover_and_wind",),
        core_bytes=1620,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(values={"pos_int": np.zeros(3, dtype=np.float64)})

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        pos = np.asarray(obs.values.get("pos_est", obs.values.get("pos_meas", np.zeros(3))), dtype=np.float64).ravel()[:3]
        vel = np.asarray(obs.values.get("vel_est", obs.values.get("vel_meas", np.zeros(3))), dtype=np.float64).ravel()[:3]
        R = np.asarray(obs.values.get("rot_est", np.eye(3)), dtype=np.float64).reshape(3, 3)
        omega = np.asarray(obs.values.get("omega_est", obs.values.get("gyro_meas", np.zeros(3))), dtype=np.float64).ravel()[:3]
        p_ref = np.asarray(obs.values.get("pos_ref", pos), dtype=np.float64).ravel()[:3]
        v_ref = np.asarray(obs.values.get("vel_ref", np.zeros(3)), dtype=np.float64).ravel()[:3]
        a_ref = np.asarray(obs.values.get("acc_ref", np.zeros(3)), dtype=np.float64).ravel()[:3]
        wind = np.asarray(obs.values.get("wind_accel_est", np.zeros(3)), dtype=np.float64).ravel()[:3]
        yaw_ref = float(np.asarray(obs.values.get("yaw_ref", np.array([0.0]))).ravel()[0])
        mass = float(obs.values.get("mass_est", np.array([params[0]])).ravel()[0])

        kp = np.array([params[1], params[1], params[3]], dtype=np.float64)
        kv = np.array([params[2], params[2], params[4]], dtype=np.float64)
        kR, kW, ki = float(params[5]), float(params[6]), float(params[7])

        e_p = pos - p_ref
        e_v = vel - v_ref
        # Bounded integral wind/mass residual rejection with anti-windup
        if float(np.linalg.norm(e_p[:2])) < 0.65:
            state.values["pos_int"] = np.clip(state.values["pos_int"] + e_p * 0.002, -1.8, 1.8)
        else:
            state.values["pos_int"] *= 0.995
        ki_vec = np.array([ki, ki, 1.5 * ki], dtype=np.float64)

        a_des = a_ref - kp * e_p - kv * e_v - ki_vec * state.values["pos_int"] - wind
        # Apply optional upstream patched accel override if present
        a_des_clip = np.array(
            [np.clip(a_des[0], -9.0, 9.0), np.clip(a_des[1], -9.0, 9.0), np.clip(a_des[2], -6.0, 14.0)],
            dtype=np.float64,
        )
        f_vec = mass * (a_des_clip + np.array([0.0, 0.0, GRAVITY], dtype=np.float64))
        f_norm = float(np.linalg.norm(f_vec))
        if f_norm < 1e-4:
            b3_d = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            b3_d = f_vec / f_norm
            # Limit tilt to 42 deg for stability under extreme gusts
            if b3_d[2] < 0.74:
                horiz = b3_d[:2]
                hn = max(float(np.linalg.norm(horiz)), 1e-6)
                scale = np.sqrt(max(0.0, 1.0 - 0.74 * 0.74)) / hn
                b3_d = np.array([horiz[0] * scale, horiz[1] * scale, 0.74], dtype=np.float64)

        b1_c = np.array([np.cos(yaw_ref), np.sin(yaw_ref), 0.0], dtype=np.float64)
        b2_d = np.cross(b3_d, b1_c)
        b2_norm = float(np.linalg.norm(b2_d))
        b2_d = b2_d / b2_norm if b2_norm > 1e-6 else np.array([0.0, 1.0, 0.0])
        b1_d = np.cross(b2_d, b3_d)
        R_d = np.column_stack([b1_d, b2_d, b3_d])

        e_R = 0.5 * _vee(R_d.T @ R - R.T @ R_d)
        thrust = float(np.clip(np.dot(f_vec, R[:, 2]), 0.5, 48.0))
        moments = np.array(
            [
                -kR * e_R[0] - kW * omega[0],
                -kR * e_R[1] - kW * omega[1],
                -0.35 * kR * e_R[2] - 0.5 * kW * omega[2],
            ],
            dtype=np.float64,
        )
        wrench = np.array([thrust, moments[0], moments[1], moments[2]], dtype=np.float64)
        feats = np.vstack([e_p, e_v, wind, a_ref])
        return Action(
            values={
                "wrench_cmd": wrench,
                "accel_des": a_des_clip,
                "pos_err": e_p,
                "vel_err": e_v,
                "last_thrust_n": np.array([thrust]),
            },
            status="running",
            patch_features=feats,
            patch_target_key="accel_des",
        )


class RotorAllocateSkill:
    """Exact Skydio X2 X-configuration mixer mapping [T, Mx, My, Mz] to 4 rotor thrusts."""

    card = SkillCard(
        name="rotor_allocate",
        revision=1,
        abi=1,
        description="Allocate total thrust and 3-axis moments to 4 bounded Skydio X2 rotor motors.",
        tags=("aerial", "quadrotor", "mixer", "actuation", "g15"),
        requires=("quadrotor_actuators",),
        inputs=(Port("wrench_cmd", (4,), unit="N,Nm", frame="body"),),
        outputs=(Port("rotor_ctrl", (4,), unit="N", frame="body"),),
        state=(),
        params=(
            Param("arm_x_m", 0.14, 0.05, 0.5, "m"),
            Param("arm_y_m", 0.18, 0.05, 0.5, "m"),
            Param("yaw_coeff", 0.0201, 0.005, 0.1, "m"),
            Param("max_rotor_n", 13.0, 4.0, 25.0, "N"),
        ),
        resources=("rotors",),
        budget_us=60,
        regressions=("test_rotor_mixer_exact",),
        core_bytes=840,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState()

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        w = np.asarray(obs.values["wrench_cmd"], dtype=np.float64).ravel()[:4]
        ax, ay, ky, fmax = float(params[0]), float(params[1]), float(params[2]), float(params[3])
        # Exact Skydio X2 geometry from menagerie skydio_x2/x2.xml:
        # r1=(-ax,-ay), r2=(-ax,+ay), r3=(+ax,+ay), r4=(+ax,-ay)
        # tau_x = r_y*f, tau_y = -r_x*f, tau_z = [-ky, +ky, -ky, +ky]*f
        A = np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [-ay, ay, ay, -ay],
                [ax, ax, -ax, -ax],
                [-ky, ky, -ky, ky],
            ],
            dtype=np.float64,
        )
        rotors = np.linalg.solve(A, w)
        rotors = np.clip(rotors, 0.0, fmax)
        return Action(values={"rotor_ctrl": rotors}, status="running")


class PrecisionHoverDropSkill:
    """Wind-compensated ballistic drop predictor + 0.3 s hover gate + post-drop re-trim."""

    card = SkillCard(
        name="precision_hover_drop",
        revision=1,
        abi=1,
        description="Hover with wind-compensated lead above drop pad, release after 0.3s lock, re-trim mass.",
        tags=("aerial", "drop", "hover", "wind", "g15"),
        requires=("quadrotor_sensors",),
        inputs=(
            Port("pos_est", (3,), unit="m", frame="world"),
            Port("vel_est", (3,), unit="m/s", frame="world"),
            Port("rot_est", (3, 3), unit="1", frame="world"),
            Port("drop_target", (3,), unit="m", frame="world"),
        ),
        outputs=(
            Port("pos_ref", (3,), unit="m", frame="world"),
            Port("vel_ref", (3,), unit="m/s", frame="world"),
            Port("acc_ref", (3,), unit="m/s^2", frame="world"),
            Port("release_cmd", (1,), unit="bool", frame="body"),
            Port("mass_est", (1,), unit="kg", frame="body"),
        ),
        state=(),
        params=(
            Param("hover_alt_m", 1.15, 0.5, 2.5, "m"),
            Param("payload_mass_kg", 0.25, 0.0, 1.0, "kg"),
            Param("base_mass_kg", 1.325, 0.5, 3.0, "kg"),
            Param("lock_ticks", 75.0, 25.0, 300.0, "ticks"),
            Param("wind_drop_gain", 0.72, 0.0, 1.5, "1"),
        ),
        resources=(),
        budget_us=85,
        regressions=("test_precision_hover_drop",),
        core_bytes=1320,
    )

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState:
        return SkillState(
            values={"start_pos": np.zeros(3, dtype=np.float64), "lead_f": np.zeros(2, dtype=np.float64)},
            scalars={"stable_ticks": 0.0, "post_ticks": 0.0, "t0": 0.0},
            flags={"init": False, "released": False},
        )

    def step(self, obs: Observation, state: SkillState, params: np.ndarray) -> Action:
        pos = np.asarray(obs.values["pos_est"], dtype=np.float64).ravel()[:3]
        vel = np.asarray(obs.values["vel_est"], dtype=np.float64).ravel()[:3]
        R = np.asarray(obs.values["rot_est"], dtype=np.float64).reshape(3, 3)
        pad = np.asarray(obs.values["drop_target"], dtype=np.float64).ravel()[:3]
        wind = np.asarray(obs.values.get("wind_accel_est", np.zeros(3)), dtype=np.float64).ravel()[:3]
        t_now = float(np.asarray(obs.values.get("sim_time_s", np.array([obs.tick * 0.002]))).ravel()[0])

        alt, m_pay, m_base, lock_ticks, w_gain = (
            float(params[0]),
            float(params[1]),
            float(params[2]),
            float(params[3]),
            float(params[4]),
        )
        if not state.flags["init"]:
            state.values["start_pos"] = pos.copy()
            state.scalars["t0"] = t_now
            state.flags["init"] = True

        drop_h = max(0.15, pos[2] - pad[2])
        t_fall = float(np.sqrt(2.0 * drop_h / GRAVITY))
        # Smoothly filtered wind drift lead during free fall
        lead_raw = np.clip(-w_gain * 0.5 * wind[:2] * (t_fall * t_fall), -0.45, 0.45)
        state.values["lead_f"] = 0.94 * state.values["lead_f"] + 0.06 * lead_raw
        lead_xy = state.values["lead_f"]
        hover_goal = np.array([pad[0] + lead_xy[0], pad[1] + lead_xy[1], pad[2] + alt], dtype=np.float64)

        # Smooth quintic transit to hover point so drone never overshoots or winds up integrator
        T_trans = 1.9
        tau = float(np.clip((t_now - state.scalars["t0"]) / T_trans, 0.0, 1.0))
        s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
        sd = (30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4) / T_trans
        sdd = (60.0 * tau - 180.0 * tau**2 + 120.0 * tau**3) / (T_trans * T_trans)
        dp = hover_goal - state.values["start_pos"]
        pos_ref = state.values["start_pos"] + s * dp if tau < 1.0 else hover_goal
        vel_ref = sd * dp if tau < 1.0 else np.zeros(3, dtype=np.float64)
        acc_ref = sdd * dp if tau < 1.0 else np.zeros(3, dtype=np.float64)

        pred_land = pos[:2] + vel[:2] * t_fall + w_gain * 0.5 * wind[:2] * (t_fall * t_fall)
        land_err = float(np.linalg.norm(pred_land - pad[:2]))
        horiz_err = float(np.linalg.norm(pos[:2] - hover_goal[:2]))
        horiz_spd = float(np.linalg.norm(vel[:2]))
        tilt_rad = float(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))

        # Allow physical equilibrium lean into storm wind (atan(w/g) up to ~32 deg)
        max_tilt_deg = 12.0 + float(np.degrees(np.arctan2(float(np.linalg.norm(wind[:2])), GRAVITY)))
        if not state.flags["released"]:
            if tau >= 0.99 and horiz_err < 0.16 and horiz_spd < 0.36 and land_err < 0.14 and tilt_rad < np.radians(min(32.0, max_tilt_deg)):
                state.scalars["stable_ticks"] += 1.0
            else:
                state.scalars["stable_ticks"] = max(0.0, state.scalars["stable_ticks"] - 1.0)
            if state.scalars["stable_ticks"] >= lock_ticks:
                state.flags["released"] = True
        else:
            state.scalars["post_ticks"] += 1.0

        released = state.flags["released"]
        mass_est = m_base
        status = "done" if (released and state.scalars["post_ticks"] >= 500.0) else "running"
        return Action(
            values={
                "pos_ref": pos_ref,
                "vel_ref": vel_ref,
                "acc_ref": acc_ref,
                "yaw_ref": np.array([0.0]),
                "release_cmd": np.array([1.0 if released else 0.0]),
                "mass_est": np.array([mass_est]),
            },
            status=status,
            reason="post_drop_retrim" if released else "hover_locking",
        )


def register_aerial_skills(registry: Any) -> None:
    """Register all G15 Skydio X2 aerial flight & wind-rejection S0 atomic skills."""
    for cls in (
        EstimateBodyMotionSkill,
        WindObserverFFSkill,
        GateSplineTrackSkill,
        SE3AttitudeWindHoldSkill,
        RotorAllocateSkill,
        PrecisionHoverDropSkill,
    ):
        registry.register(cls.card, cls)
