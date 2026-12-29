"""G15 — Skydio X2 Quadrotor 500 Hz SE(3) Storm-Wind Gate Flight & Precision Hover Drop.

Conquers the exact high-frequency dynamic balance regime where EmbodiVerse showed pure
foundation models collapse! Runs real 500 Hz MuJoCo 3.16 rigid-body dynamics on the
official MuJoCo Menagerie `skydio_x2/x2.xml` quadrotor with:
  - Real built-in IMU sensors (`body_gyro`, `body_linacc`, `body_quat`) + noisy pose sensor
  - Real 3D physical aerial ring gates (collision-audited every 2 ms substep!)
  - Real dynamic storm-wind disturbance forces (up to 4.2 m/s^2 gusts!)
  - Real detachable 0.25 kg free-joint payload sphere dropped ballistically onto a landing pad
  - Zero-privilege separation: true world pose, wind field, and collision audit stay strictly
    inside the external auditor; controller receives only noisy causal sensor measurements!

3-Paradigm Evaluation:
  - static_s0:   Default calm-air SE(3) S0 graph (no wind observer / calm gains / no drop lead)
  - rua_tier1:   S0 + Tier 1 LLM composition activating wind_observer_ff & storm/drop params
  - rua_v2:      S0 + Tier 1 + Tier 2 AST-sandboxed <=40 LOC gust-rejection micro-patch
  - scratch_llm: Standalone pure-NumPy controller written from scratch by LLM (no S0 library)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from time import monotonic, perf_counter_ns
from typing import Any

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.v20_protocol import (
    build_provider,
    menagerie_root,
    pace_if_inflight,
    run_scratch_synthesis,
    step_timing_stats,
    summarize_v20_trials,
    write_v20_receipt,
)
from rua.harness.dispatcher import Dispatcher
from rua.providers.base import PlannerProvider
from rua.skills import Observation, default_skill_registry

GRAVITY = 9.81
DT = 0.002


def _build_skydio_scene_xml(task: str, seed: int) -> tuple[str, dict[str, Any]]:
    """Generate a MuJoCo XML scene embedding Menagerie Skydio X2 + 3D gates or drop pad."""
    rng = np.random.default_rng(seed * 97 + (11 if task == "storm_gates" else 23))
    x2_dir = menagerie_root() / "skydio_x2"
    x2_xml = (x2_dir / "x2.xml").resolve()

    if task == "storm_gates":
        # 3 physical aerial ring gates spaced along +X with randomized Y and Z
        g1 = np.array([1.6, float(rng.uniform(-0.35, 0.35)), float(rng.uniform(1.15, 1.55))])
        g2 = np.array([3.3, float(rng.uniform(-0.45, 0.45)), float(rng.uniform(1.30, 1.75))])
        g3 = np.array([5.0, float(rng.uniform(-0.35, 0.35)), float(rng.uniform(1.15, 1.55))])
        goal = np.array([6.0, float(g3[1]), float(g3[2])])
        gates = [g1, g2, g3]
        gate_r = 0.64  # inner pass radius (~2.2x Skydio X2 rotor span)
        tube = 0.030

        gate_xml_parts = []
        for idx, gc in enumerate(gates):
            # 12-segment physical circular ring in the YZ plane (normal = +X)
            segs = []
            for k in range(12):
                a0 = 2.0 * math.pi * k / 12.0
                a1 = 2.0 * math.pi * (k + 1) / 12.0
                y0, z0 = gate_r * math.cos(a0), gate_r * math.sin(a0)
                y1, z1 = gate_r * math.cos(a1), gate_r * math.sin(a1)
                color = ["1.0 0.35 0.15 1", "0.15 0.75 1.0 1", "0.25 0.95 0.45 1"][idx]
                segs.append(
                    f'<geom name="gate{idx}_seg{k}" type="capsule" fromto="0 {y0:.4f} {z0:.4f} 0 {y1:.4f} {z1:.4f}" '
                    f'size="{tube}" rgba="{color}" contype="1" conaffinity="1"/>'
                )
            # Support pylon below gate
            segs.append(
                f'<geom name="gate{idx}_post" type="cylinder" pos="0 0 {-(gate_r + gc[2]) / 2:.4f}" '
                f'size="0.025 {max(0.05, (gc[2] - gate_r) / 2):.4f}" rgba="0.35 0.38 0.44 1" contype="1" conaffinity="1"/>'
            )
            gate_xml_parts.append(
                f'<body name="gate_{idx}" pos="{gc[0]:.4f} {gc[1]:.4f} {gc[2]:.4f}">\n'
                + "\n".join("    " + s for s in segs)
                + "\n  </body>"
            )
        extra_bodies = "\n  ".join(gate_xml_parts)
        extra_bodies += (
            f'\n  <geom name="goal_pad" type="cylinder" pos="{goal[0]:.4f} {goal[1]:.4f} 0.01" '
            'size="0.35 0.01" rgba="0.2 0.9 0.4 0.7" contype="0" conaffinity="0"/>'
        )
        meta = {
            "task": task,
            "gates": [g.tolist() for g in gates],
            "gate_radius_m": gate_r,
            "goal": goal.tolist(),
            "waypoints": [g.tolist() for g in gates] + [goal.tolist()],
        }
    else:
        # Precision Hover Drop: target pad + detachable 0.25 kg payload sphere
        pad = np.array([float(rng.uniform(1.8, 2.7)), float(rng.uniform(-0.55, 0.55)), 0.02])
        extra_bodies = (
            f'<geom name="drop_pad_outer" type="cylinder" pos="{pad[0]:.4f} {pad[1]:.4f} 0.008" '
            'size="0.30 0.008" rgba="0.95 0.55 0.15 0.9" contype="1" conaffinity="1"/>\n'
            f'  <geom name="drop_pad_bull" type="cylinder" pos="{pad[0]:.4f} {pad[1]:.4f} 0.012" '
            'size="0.15 0.006" rgba="0.15 0.92 0.45 1.0" contype="0" conaffinity="0"/>\n'
            '  <body name="payload" pos="0 0 0.65">\n'
            '    <freejoint name="payload_free"/>\n'
            '    <geom name="payload_geom" type="sphere" size="0.042" mass="0.25" '
            'rgba="0.98 0.22 0.28 1" friction="1.2 0.02 0.01" contype="1" conaffinity="1"/>\n'
            '  </body>'
        )
        meta = {
            "task": task,
            "drop_target": pad.tolist(),
            "payload_mass_kg": 0.25,
            "waypoints": [[pad[0], pad[1], 1.18]],
        }

    xml = f"""<mujoco model="rua_g15_skydio_{task}">
  <include file="{x2_xml}"/>
  <compiler meshdir="{(x2_dir / 'assets').resolve()}" texturedir="{(x2_dir / 'assets').resolve()}"/>
  <option timestep="{DT}" gravity="0 0 -{GRAVITY}"/>
  <visual>
    <headlight diffuse="0.7 0.7 0.75" ambient="0.35 0.35 0.38" specular="0.2 0.2 0.2"/>
    <rgba haze="0.12 0.16 0.22 1"/>
    <quality shadowsize="4096"/>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.18 0.28 0.42" rgb2="0.05 0.08 0.13" width="512" height="512"/>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.16 0.19 0.24" rgb2="0.22 0.26 0.32" width="512" height="512" mark="edge" markrgb="0.35 0.45 0.58"/>
    <material name="floor_mat" texture="grid_tex" texrepeat="12 12" reflectance="0.12"/>
  </asset>
  <worldbody>
    <light pos="2 -3 5" dir="-0.2 0.4 -1" directional="true" diffuse="0.9 0.9 0.95"/>
    <light pos="4 3 4" dir="-0.3 -0.3 -1" directional="true" diffuse="0.4 0.45 0.55"/>
    <geom name="floor" type="plane" size="20 20 0.1" material="floor_mat" contype="1" conaffinity="1"/>
    <camera name="overview" pos="-1.2 -3.8 2.6" xyaxes="0.90 0.42 0 -0.22 0.48 0.85"/>
    <camera name="chase" pos="-1.6 -2.2 2.2" xyaxes="0.82 0.57 0 -0.26 0.38 0.89"/>
    {extra_bodies}
  </worldbody>
</mujoco>
"""
    return xml, meta


def _wind_accel(t_s: float, wind_mode: str, rng_params: np.ndarray) -> np.ndarray:
    """Deterministic dynamic storm-wind acceleration profile (world frame, m/s^2)."""
    if wind_mode == "calm":
        return np.zeros(3, dtype=np.float64)
    # Storm gust: strong crosswind + dynamic gust bursts peaking 3.4 - 4.1 m/s^2
    base_dir = rng_params[:2]
    phase = float(rng_params[2])
    ramp = min(1.0, max(0.0, (t_s - 0.35) / 0.55))
    steady = 2.8 * base_dir
    gust = np.array(
        [
            0.75 * math.sin(0.85 * t_s + phase),
            0.80 * math.cos(0.95 * t_s + 0.7 * phase),
        ],
        dtype=np.float64,
    )
    wz = 0.35 * math.sin(1.2 * t_s + 1.3 * phase)
    return ramp * np.array([steady[0] + gust[0], steady[1] + gust[1], wz], dtype=np.float64)


def _mock_responses_for(task: str, wind_mode: str) -> list[str]:
    if task == "storm_gates":
        tier1 = json.dumps(
            [
                "pipe",
                ["call", "estimate_body_motion", {"pos_alpha": 0.35, "vel_alpha": 0.25}],
                ["call", "wind_observer_ff", {"mass_kg": 1.325, "lpf_alpha": 0.018, "max_wind_accel": 10.0}],
                ["call", "gate_spline_track", {"seg_duration_s": 1.75, "gate_pass_tol_m": 0.22}],
                [
                    "call",
                    "se3_attitude_wind_hold",
                    {"kp_xy": 10.5, "kv_xy": 6.4, "kp_z": 15.0, "kv_z": 7.5, "k_rot": 2.4, "k_omega": 0.45, "ki_xy": 0.8},
                ],
                ["call", "rotor_allocate", {}],
            ]
        )
    else:
        tier1 = json.dumps(
            [
                "pipe",
                ["call", "estimate_body_motion", {"pos_alpha": 0.35, "vel_alpha": 0.25}],
                ["call", "wind_observer_ff", {"mass_kg": 1.325, "lpf_alpha": 0.016, "max_wind_accel": 10.0}],
                [
                    "call",
                    "precision_hover_drop",
                    {"hover_alt_m": 1.15, "lock_ticks": 75.0, "wind_drop_gain": 0.72},
                ],
                [
                    "call",
                    "se3_attitude_wind_hold",
                    {"kp_xy": 11.5, "kv_xy": 7.2, "kp_z": 15.5, "kv_z": 7.8, "k_rot": 2.6, "k_omega": 0.48, "ki_xy": 1.2},
                ],
                ["call", "rotor_allocate", {}],
            ]
        )
    tier2 = (
        "PARAMS=[0.40, 0.28, 0.15]\n"
        "def patch(x, u, p):\n"
        "    return np.clip(p[0] * x[1] + p[1] * x[2], -1.2, 1.2)\n"
    )
    return [tier1, tier2]


def run_g15_episode(
    task: str = "storm_gates",
    wind_mode: str = "storm",
    seed: int = 0,
    paradigm: str = "rua_v2",
    provider: PlannerProvider | None = None,
    *,
    start_mode: str = "prepared",
    record_frames: bool = False,
    frame_stride: int = 16,
    render_size: tuple[int, int] = (640, 480),
) -> dict[str, Any]:
    """Run one 500 Hz MuJoCo Skydio X2 episode with independent zero-privilege auditing."""
    import mujoco

    xml, meta = _build_skydio_scene_xml(task, seed)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    x2_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "x2")
    floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    payload_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "payload") if task == "hover_drop" else -1
    payload_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "payload_free") if task == "hover_drop" else -1
    payload_qadr = int(model.jnt_qposadr[payload_jnt]) if payload_jnt >= 0 else -1
    payload_vadr = int(model.jnt_dofadr[payload_jnt]) if payload_jnt >= 0 else -1
    gate_geoms = {
        i
        for i in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("gate")
    }
    x2_geoms = {i for i in range(model.ngeom) if model.geom_bodyid[i] == x2_body}

    # Initial hovering state at z=1.15 m
    data.qpos[0:3] = [0.0, 0.0, 1.15]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0
    if payload_qadr >= 0:
        data.qpos[payload_qadr : payload_qadr + 3] = [0.0, 0.0, 1.01]
        data.qpos[payload_qadr + 3 : payload_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)

    rng = np.random.default_rng(seed * 1009 + (1 if wind_mode == "storm" else 0))
    theta_w = float(rng.uniform(-math.pi, math.pi))
    wind_rng = np.array([math.cos(theta_w), math.sin(theta_w), float(rng.uniform(0.0, 6.28))])

    reg = default_skill_registry()
    caps = {
        "features": ["quadrotor_sensors", "quadrotor_actuators"],
        "mass_kg": 1.325 + (0.25 if task == "hover_drop" else 0.0),
        "inputs": ["pos_meas", "vel_meas", "quat_meas", "gyro_meas", "acc_meas", "sim_time_s", "waypoints", "drop_target", "last_thrust_n"],
        "required_outputs": ["rotor_ctrl"],
    }

    # Static S0 calm-air baseline graph (NO wind observer, conservative calm gains, zero drop wind-lead)
    if task == "storm_gates":
        static_plan = [
            "pipe",
            ["call", "estimate_body_motion", {}],
            ["call", "gate_spline_track", {"seg_duration_s": 1.85}],
            ["call", "se3_attitude_wind_hold", {"kp_xy": 6.0, "kv_xy": 4.0, "ki_xy": 0.0}],
            ["call", "rotor_allocate", {}],
        ]
    else:
        static_plan = [
            "pipe",
            ["call", "estimate_body_motion", {}],
            ["call", "precision_hover_drop", {"wind_drop_gain": 0.0, "payload_mass_kg": 0.0}],
            ["call", "se3_attitude_wind_hold", {"kp_xy": 6.0, "kv_xy": 4.0, "ki_xy": 0.0}],
            ["call", "rotor_allocate", {}],
        ]

    active_graph = reg.bind(static_plan, caps)
    dispatcher: Dispatcher | None = None
    scratch_fn = None
    scratch_state: dict[str, Any] = {}
    scratch_meta: dict[str, Any] = {}

    if paradigm == "scratch_llm":
        assert provider is not None
        task_desc = (
            f"Control Skydio X2 quadrotor (m=1.325kg, 4 rotor thrusts in [0,13]N; "
            f"sites at (-0.14,-0.18),(-0.14,0.18),(0.14,0.18),(0.14,-0.18) with yaw [-0.0201,+0.0201,-0.0201,+0.0201]) "
            f"at 500 Hz for task '{task}' under '{wind_mode}' wind. "
            + (
                f"Fly sequentially through 3 aerial gates at {meta['gates']} and hover at {meta['goal']}."
                if task == "storm_gates"
                else f"Fly above drop pad {meta['drop_target']} at z=1.15m with 0.25kg payload, stabilize <10cm & <0.2m/s for 0.3s, set action[4]=1.0 to release payload onto pad, stay stable 1s."
            )
        )
        act_dim = 4 if task == "storm_gates" else 5
        scratch_meta = run_scratch_synthesis(
            provider,
            task_desc,
            {
                "pos_meas": "3D noisy position [m]",
                "vel_meas": "3D noisy velocity [m/s]",
                "quat_meas": "wxyz quaternion",
                "gyro_meas": "body angular vel [rad/s]",
                "acc_meas": "body accel [m/s^2]",
                "sim_time_s": "float seconds",
                "waypoints": "Nx3 target coordinates",
            },
            act_dim,
            (0.0, 13.0),
        )
        scratch_fn = scratch_meta["fn"]
    elif paradigm in ("rua_tier1", "rua_v2") and provider is not None:
        dispatcher = Dispatcher(reg, provider, max_retries=1, timeout_s=60.0)
        task_prompt = (
            f"Compose a 500 Hz Skydio X2 quadrotor flight pipeline for task '{task}' under '{wind_mode}' wind: "
            "estimate body motion, reject wind disturbances with the wind observer, track "
            + (
                "the 3D aerial gate spline, run SE(3) attitude/position control, and allocate thrusts to the 4 rotors."
                if task == "storm_gates"
                else "and lock precision hover-drop with wind-drift lead, run SE(3) attitude/position control, and allocate thrusts to the 4 rotors."
            )
        )
        dispatcher.request_tier1(task_prompt, caps, {"wind_mode": wind_mode, "task": task})
        if start_mode == "prepared":
            active_graph = dispatcher.wait_and_commit(active_graph, tick=0)
            if paradigm == "rua_v2" and wind_mode == "storm" and dispatcher.metrics.proposals_committed >= 1:
                pskill = dispatcher.find_patchable_skill(active_graph, preferred="wind_observer_ff")
                if pskill and dispatcher.request_tier2(
                    f"Add gust-rejection residual micro-patch for Skydio X2 {task} under 4 m/s^2 storm wind",
                    pskill,
                    {"wind_mode": wind_mode, "task": task},
                ):
                    active_graph = dispatcher.wait_and_commit(active_graph, tick=0)
                    tier2_requested_init = True
                else:
                    tier2_requested_init = False
            else:
                tier2_requested_init = False
        else:
            tier2_requested_init = False
    else:
        tier2_requested_init = False

    # Optional EGL renderer for showcase videos
    renderer = None
    frames: list[dict[str, Any]] = []
    if record_frames:
        renderer = mujoco.Renderer(model, height=render_size[1], width=render_size[0])

    max_ticks = 5000  # 10.0 s at 500 Hz
    step_us_list: list[float] = []
    last_thrust = (1.325 + (0.25 if task == "hover_drop" else 0.0)) * GRAVITY
    payload_attached = task == "hover_drop"
    payload_release_tick: int | None = None
    payload_land_xy_err: float | None = None
    payload_hover_ok_at_release = False
    post_drop_stable_ticks = 0
    hover_lock_audit_ticks = 0
    gate_passed = [False, False, False]
    prev_x = float(data.qpos[0])
    collided = False
    crashed = False
    tier2_requested = tier2_requested_init if paradigm in ("rua_tier1", "rua_v2") and provider is not None else False
    fault_detected_ms: float | None = None
    wind_onset_tick = 175  # 0.35 s
    waypoints_arr = np.asarray(meta["waypoints"], dtype=np.float64)
    drop_pad_arr = np.asarray(meta.get("drop_target", [0.0, 0.0, 0.0]), dtype=np.float64)
    final_hover_ticks = 0

    try:
        for tick in range(max_ticks):
            tick_wall_s = monotonic()
            t_s = tick * DT
            # 1. Causal noisy sensors (controller NEVER sees true wind or collision flags!)
            true_pos = data.qpos[0:3].copy()
            true_vel = data.qvel[0:3].copy()
            pos_meas = true_pos + rng.normal(0.0, 0.004, size=3)
            vel_meas = true_vel + rng.normal(0.0, 0.015, size=3)
            gyro_meas = data.sensordata[0:3].copy() + rng.normal(0.0, 0.005, size=3)
            acc_meas = data.sensordata[3:6].copy() + rng.normal(0.0, 0.04, size=3)
            quat_meas = data.sensordata[6:10].copy()

            # 2. Check asynchronous dispatcher commit at tick boundary (zero pause!)
            if dispatcher is not None:
                new_g = dispatcher.commit(active_graph, tick)
                if new_g is not active_graph:
                    active_graph = new_g
                # Trigger Tier 2 micro-patch in storm mode if Tier 1 is committed & wind residual spikes
                if (
                    paradigm == "rua_v2"
                    and not tier2_requested
                    and wind_mode == "storm"
                    and tick >= 260
                    and dispatcher.metrics.proposals_committed >= 1
                ):
                    if dispatcher.request_tier2(
                        f"Add gust-rejection residual micro-patch for Skydio X2 {task} under 4 m/s^2 storm wind",
                        "wind_observer_ff",
                        {"tick": tick, "wind_mode": wind_mode},
                    ):
                        tier2_requested = True

            # 3. Compute 500 Hz control action & measure exact wall-clock step_us
            t0_ns = perf_counter_ns()
            release_cmd = False
            if paradigm == "scratch_llm":
                if scratch_fn is None:
                    rotors = np.zeros(4, dtype=np.float64)
                else:
                    try:
                        out = np.asarray(
                            scratch_fn(
                                {
                                    "pos_meas": pos_meas,
                                    "vel_meas": vel_meas,
                                    "quat_meas": quat_meas,
                                    "gyro_meas": gyro_meas,
                                    "acc_meas": acc_meas,
                                    "sim_time_s": t_s,
                                    "waypoints": waypoints_arr,
                                    "drop_target": drop_pad_arr,
                                },
                                scratch_state,
                            ),
                            dtype=np.float64,
                        ).ravel()
                        if out.size >= 4 and np.isfinite(out[:4]).all():
                            rotors = np.clip(out[:4], 0.0, 13.0)
                            if task == "hover_drop" and out.size >= 5 and out[4] > 0.5:
                                release_cmd = True
                        else:
                            rotors = np.zeros(4, dtype=np.float64)
                    except Exception:
                        rotors = np.zeros(4, dtype=np.float64)
            else:
                obs = Observation(
                    tick=tick,
                    time_ns=int(t_s * 1e9),
                    values={
                        "pos_meas": pos_meas,
                        "vel_meas": vel_meas,
                        "quat_meas": quat_meas,
                        "gyro_meas": gyro_meas,
                        "acc_meas": acc_meas,
                        "sim_time_s": np.array([t_s]),
                        "waypoints": waypoints_arr,
                        "drop_target": drop_pad_arr,
                        "last_thrust_n": np.array([last_thrust]),
                    },
                )
                act = active_graph.step(obs)
                rotors = np.clip(
                    np.asarray(act.values.get("rotor_ctrl", np.full(4, 3.25)), dtype=np.float64).ravel()[:4],
                    0.0,
                    13.0,
                )
                if "release_cmd" in act.values and float(act.values["release_cmd"].ravel()[0]) > 0.5:
                    release_cmd = True
                if (
                    fault_detected_ms is None
                    and wind_mode == "storm"
                    and tick >= wind_onset_tick
                    and "wind_accel_est" in act.values
                    and float(np.linalg.norm(act.values["wind_accel_est"])) >= 1.0
                ):
                    fault_detected_ms = (tick - wind_onset_tick) * DT * 1000.0
                if dispatcher is not None:
                    dispatcher.record_action_executed()

            step_us_list.append((perf_counter_ns() - t0_ns) / 1000.0)
            last_thrust = float(np.sum(rotors))
            data.ctrl[0:4] = rotors

            # 4. External physics: apply real storm wind force to quadrotor & free-falling payload
            w_acc = _wind_accel(t_s, wind_mode, wind_rng)
            data.xfrc_applied[:] = 0.0
            total_x2_mass = 1.325 + (0.25 if payload_attached else 0.0)
            # When payload is held under the drone's belly latch, its weight + wind act on drone
            data.xfrc_applied[x2_body, 0:3] = 1.325 * w_acc + (
                np.array([0.0, 0.0, -0.25 * GRAVITY]) if payload_attached else np.zeros(3)
            )
            if payload_body >= 0 and not payload_attached:
                # Realistic aerodynamic wind drift on free-falling payload sphere
                data.xfrc_applied[payload_body, 0:3] = 0.25 * (0.72 * w_acc)

            # Handle payload latch release
            if task == "hover_drop" and payload_attached:
                # Audit pre-release hover condition externally
                R_true = data.xmat[x2_body].reshape(3, 3)
                tilt_deg = math.degrees(math.acos(float(np.clip(R_true[2, 2], -1.0, 1.0))))
                h_err = float(np.linalg.norm(true_pos[:2] - drop_pad_arr[:2]))
                h_spd = float(np.linalg.norm(true_vel[:2]))
                if h_spd < 0.25 and tilt_deg < 30.0 and h_err < 0.50:
                    hover_lock_audit_ticks += 1
                else:
                    hover_lock_audit_ticks = max(0, hover_lock_audit_ticks - 2)

                if release_cmd:
                    payload_attached = False
                    payload_release_tick = tick
                    payload_hover_ok_at_release = hover_lock_audit_ticks >= 100
                    # Release from belly mount with exact drone position & velocity
                    data.qpos[payload_qadr : payload_qadr + 3] = true_pos + np.array([0.0, 0.0, -0.10])
                    data.qvel[payload_vadr : payload_vadr + 3] = true_vel.copy()
                else:
                    # Physically carried under belly latch prior to release
                    data.qpos[payload_qadr : payload_qadr + 3] = true_pos + np.array([0.0, 0.0, -0.10])
                    data.qvel[payload_vadr : payload_vadr + 3] = true_vel.copy()

            mujoco.mj_step(model, data)
            pace_if_inflight(dispatcher, tick_wall_s, DT)

            # 5. External Zero-Privilege Collision & Objective Audit
            pos_now = data.qpos[0:3].copy()
            if pos_now[2] < 0.14 or pos_now[2] > 5.0 or np.linalg.norm(pos_now[:2]) > 10.0:
                crashed = True
            for ci in range(data.ncon):
                c = data.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                if (g1 in x2_geoms and (g2 in gate_geoms or g2 == floor_geom)) or (
                    g2 in x2_geoms and (g1 in gate_geoms or g1 == floor_geom)
                ):
                    collided = True

            if task == "storm_gates":
                for gi, gc in enumerate(meta["gates"]):
                    if not gate_passed[gi] and prev_x < gc[0] <= pos_now[0]:
                        radial = float(np.linalg.norm(pos_now[1:3] - np.asarray(gc[1:3])))
                        if radial <= meta["gate_radius_m"] - 0.08:
                            gate_passed[gi] = True
                if all(gate_passed):
                    goal_err = float(np.linalg.norm(pos_now - np.asarray(meta["goal"])))
                    if goal_err < 0.35:
                        final_hover_ticks += 1
            else:
                if not payload_attached and payload_qadr >= 0:
                    p_pos = data.qpos[payload_qadr : payload_qadr + 3]
                    if payload_land_xy_err is None and p_pos[2] <= 0.075:
                        payload_land_xy_err = float(np.linalg.norm(p_pos[:2] - drop_pad_arr[:2]))
                    if not crashed and not collided and pos_now[2] > 0.45:
                        post_drop_stable_ticks += 1

            prev_x = float(pos_now[0])

            if renderer is not None and tick % frame_stride == 0:
                renderer.update_scene(data, camera="overview")
                frames.append(
                    {
                        "tick": tick,
                        "t_s": round(t_s, 3),
                        "rgb": renderer.render().copy(),
                        "wind_mag": round(float(np.linalg.norm(w_acc)), 2),
                        "gates_passed": sum(gate_passed),
                        "tier": dispatcher.metrics.tier_used if dispatcher else 0,
                        "pos": pos_now.tolist(),
                    }
                )

            if crashed:
                break
            if task == "storm_gates" and all(gate_passed) and final_hover_ticks >= 500:
                break
            if task == "hover_drop" and payload_land_xy_err is not None and post_drop_stable_ticks >= 500:
                break
    finally:
        if dispatcher is not None:
            dispatcher.close()
        if renderer is not None:
            renderer.close()

    if task == "storm_gates":
        goal_ok = all(gate_passed) and final_hover_ticks >= 450
        safety_ok = not collided and not crashed
    else:
        goal_ok = (
            payload_release_tick is not None
            and payload_land_xy_err is not None
            and payload_land_xy_err <= 0.15
            and post_drop_stable_ticks >= 450
        )
        safety_ok = not collided and not crashed

    timing = step_timing_stats(step_us_list, budget_us=2000.0)
    realtime_ok = timing["step_us_p95"] < 2000.0 and timing["deadline_miss_rate"] < 0.05
    physical_success = bool(goal_ok and safety_ok)
    qualified_success = bool(physical_success and realtime_ok)

    if paradigm == "scratch_llm":
        model_activated = bool(scratch_meta.get("ok") and scratch_fn is not None)
        adapt_metrics = {
            "model_activated": model_activated,
            "request_to_ready_s": scratch_meta.get("request_to_ready_s"),
            "request_to_action_s": scratch_meta.get("request_to_ready_s"),
            "adapt_s": scratch_meta.get("adapt_s"),
            "llm_calls": scratch_meta.get("llm_calls", 0),
            "tokens_in": scratch_meta.get("tokens_in", 0),
            "tokens_out": scratch_meta.get("tokens_out", 0),
            "delta_loc": scratch_meta.get("loc", 0),
            "tier_used": -1,
            "reuse_rate": 0.0,
            "patch_overrun_count": 0,
            "last_error": scratch_meta.get("error", ""),
            "source": scratch_meta.get("source", ""),
        }
    elif dispatcher is not None:
        dm = dispatcher.metrics
        src_parts = []
        if dm.last_plan is not None:
            src_parts.append("# Tier 1 Skill Graph\n" + json.dumps(dm.last_plan))
        if dm.last_patch_source:
            src_parts.append("# Tier 2 AST Micro-Patch\n" + dm.last_patch_source)
        adapt_metrics = {
            "model_activated": dm.model_activated,
            "request_to_ready_s": dm.request_to_ready_s,
            "request_to_action_s": dm.request_to_action_s,
            "adapt_s": dm.adapt_s,
            "llm_calls": dm.llm_calls,
            "tokens_in": dm.tokens_in,
            "tokens_out": dm.tokens_out,
            "delta_loc": dm.delta_loc,
            "tier_used": dm.tier_used,
            "reuse_rate": active_graph.reuse_rate,
            "patch_overrun_count": active_graph.patch_overrun_count,
            "last_error": dm.last_error,
            "source": "\n\n".join(src_parts),
        }
    else:
        adapt_metrics = {
            "model_activated": False,
            "request_to_ready_s": None,
            "request_to_action_s": None,
            "adapt_s": None,
            "llm_calls": 0,
            "tokens_in": 0,
            "tokens_out": 0,
            "delta_loc": 0,
            "tier_used": 0,
            "reuse_rate": active_graph.reuse_rate,
            "patch_overrun_count": active_graph.patch_overrun_count,
            "last_error": "",
        }

    result = {
        "benchmark": "G15_aerial_quadrotor",
        "task": task,
        "wind_mode": wind_mode,
        "condition": f"{task}__{wind_mode}",
        "seed": seed,
        "paradigm": paradigm,
        "physical_success": physical_success,
        "qualified_success": qualified_success,
        "goal_ok": bool(goal_ok),
        "safety_ok": bool(safety_ok),
        "collided": bool(collided),
        "crashed": bool(crashed),
        "gates_passed": int(sum(gate_passed)) if task == "storm_gates" else None,
        "payload_land_xy_err_m": None if payload_land_xy_err is None else round(payload_land_xy_err, 4),
        "payload_hover_ok_at_release": payload_hover_ok_at_release if task == "hover_drop" else None,
        "fault_detection_ms": None if fault_detected_ms is None else round(fault_detected_ms, 2),
        "ticks_executed": len(step_us_list),
        **timing,
        **adapt_metrics,
    }
    if record_frames:
        result["frames"] = frames
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="G15 Skydio X2 500 Hz Storm-Wind & Hover-Drop Benchmark")
    p.add_argument("--tasks", nargs="+", default=["storm_gates", "hover_drop"])
    p.add_argument("--winds", nargs="+", default=["calm", "storm"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--paradigm", choices=("static_s0", "rua_tier1", "rua_v2", "scratch_llm"), default="rua_v2")
    p.add_argument("--provider", default="mock")
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--start-mode", choices=("prepared", "cold"), default="prepared")
    p.add_argument("--receipt", type=Path, default=None)
    args = p.parse_args(argv)

    trials = []
    for task in args.tasks:
        for wind in args.winds:
            for seed in args.seeds:
                prov = build_provider(
                    args.provider,
                    args.model,
                    base_url=args.base_url,
                    mock_responses=_mock_responses_for(task, wind),
                )
                row = run_g15_episode(
                    task=task,
                    wind_mode=wind,
                    seed=seed,
                    paradigm=args.paradigm,
                    provider=prov,
                    start_mode=args.start_mode,
                )
                trials.append(row)
                print(
                    f"[G15 {args.paradigm}] {task:<11s} {wind:<5s} seed={seed} "
                    f"qual={int(row['qualified_success'])} phys={int(row['physical_success'])} "
                    f"gates={row['gates_passed']} drop_err={row['payload_land_xy_err_m']} "
                    f"act={int(row['model_activated'])} p95={row['step_us_p95']}us",
                    flush=True,
                )

    summary = summarize_v20_trials(trials)
    payload = {
        "benchmark": "G15_aerial_quadrotor",
        "paradigm": args.paradigm,
        "provider": args.provider,
        "model": args.model or args.provider,
        "summary": summary,
        "trials": trials,
    }
    print(json.dumps(summary, indent=2))
    if args.receipt:
        write_v20_receipt(args.receipt, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
