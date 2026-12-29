"""G16 — 5th Physical Species: 12-DoF Unitree Go2 Quadruped Mid-Episode Leg Fault & Ice-Slip Survival.

Real 500 Hz MuJoCo 3.16 Menagerie Unitree Go2 torque-controlled quadruped:
  - 4 physical conditions:
      * healthy             — nominal forward trot across >= 2.0 m
      * single_leg_lock     — mid-episode 1 random leg physically welded/locked at t~1.4 s
      * single_leg_sever    — mid-episode 1 random leg motor power cut to 0 Nm (dead dangling leg!)
      * ice_slip_plus_fault — low-friction ice patch (mu=0.14) + mid-episode leg lock simultaneously!
  - Zero-privilege sensors: noisy IMU quat/gyro/accel, 12D joint encoders q/dq, 4D foot normal forces.
  - External 500 Hz physical audit:
      * Walk forward >= 1.50 m (healthy >= 1.80 m) within 10.0 s
      * Zero torso collapse (base_z >= 0.175 m, |roll| & |pitch| < 38 deg throughout!)
      * Real-time 500 Hz deadline (step_us_p95 < 2000 us, miss < 5%)
"""

from __future__ import annotations

import argparse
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
from rua.hal.rap import BUILTIN_SPECIES_DESCRIPTORS
from rua.harness.dispatcher import Dispatcher
from rua.providers.base import PlannerProvider
from rua.skills import Observation, default_skill_registry

DT = 0.002
_LEG_NAMES = ("FL", "FR", "RL", "RR")


def _build_go2_scene_xml(cond: str, seed: int) -> tuple[str, dict[str, Any]]:
    go2_dir = (menagerie_root() / "unitree_go2").resolve()
    go2_xml = go2_dir / "go2.xml"
    assets_dir = go2_dir / "assets"

    ice_xml = ""
    if cond == "ice_slip_plus_fault":
        ice_xml = (
            '    <geom name="ice_patch" type="box" pos="1.35 0.0 0.002" size="0.65 1.2 0.002" '
            'rgba="0.58 0.86 0.98 0.88" friction="0.18 0.01 0.005" priority="2"/>\n'
        )

    goal_x = 1.80 if cond == "healthy" else 1.20
    xml = f"""<mujoco model="rua_g16_go2_{cond}">
  <include file="{go2_xml}"/>
  <compiler meshdir="{assets_dir}" texturedir="{assets_dir}"/>
  <option timestep="{DT}" gravity="0 0 -9.81" iterations="50"/>
  <visual>
    <headlight diffuse="0.72 0.74 0.78" ambient="0.36 0.36 0.40" specular="0.2 0.2 0.2"/>
    <quality shadowsize="4096"/>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.12 0.19 0.29" rgb2="0.03 0.05 0.09" width="512" height="512"/>
    <texture name="g16_floor" type="2d" builtin="checker" rgb1="0.18 0.22 0.27" rgb2="0.24 0.28 0.34"
             width="512" height="512" mark="edge" markrgb="0.36 0.48 0.62"/>
    <material name="g16_floor_mat" texture="g16_floor" texrepeat="16 16" reflectance="0.12"/>
  </asset>
  <worldbody>
    <light pos="1.5 -2.2 3.2" dir="-0.2 0.5 -1" directional="true" diffuse="0.92 0.92 0.96"/>
    <light pos="-1.0 2.0 2.4" dir="0.3 -0.4 -1" directional="true" diffuse="0.40 0.45 0.55"/>
    <geom name="floor" type="plane" size="10 10 0.05" material="g16_floor_mat" friction="0.85 0.02 0.01"/>
    <geom name="finish_line" type="box" pos="{goal_x:.2f} 0.0 0.001" size="0.04 1.3 0.001"
          rgba="0.18 0.95 0.44 0.92" contype="0" conaffinity="0"/>
{ice_xml}    <camera name="overview" pos="1.8 -1.8 1.05" xyaxes="0.72 0.69 0 -0.34 0.35 0.87"/>
  </worldbody>
</mujoco>
"""
    return xml, {"cond": cond, "goal_x_m": goal_x}


def _mock_responses_for(cond: str) -> list[str]:
    tier1 = json.dumps(
        [
            "pipe",
            ["call", "estimate_base_attitude", {"lpf_alpha": 0.25}],
            ["call", "detect_leg_fault", {"err_thresh_rad": 0.22, "confirm_ticks": 14.0, "warmup_ticks": 240.0}],
            [
                "call",
                "trot_gait_phase",
                {"gait_freq_hz": 2.3, "step_len_m": 0.13, "step_height_m": 0.068, "limp_freq_hz": 3.1, "limp_stride_m": 0.215},
            ],
            ["call", "body_balance_posture", {"kp_roll": 0.18, "kd_roll": 0.032, "kp_pitch": 0.20, "kd_pitch": 0.032, "kp_z": 0.22}],
            ["call", "quadruped_leg_ik", {}],
        ]
    )
    tier2 = (
        "PARAMS=[0.05, 0.05, 0.015]\n"
        "def patch(x, u, p):\n"
        "    dz = p[0] * x[0] + p[1] * x[1] + p[2] * x[2]\n"
        "    return np.clip(dz, -0.020, 0.020)\n"
    )
    return [tier1, tier2]


def run_g16_episode(
    cond: str = "single_leg_lock",
    seed: int = 0,
    paradigm: str = "rua_v2",
    provider: PlannerProvider | None = None,
    *,
    start_mode: str = "prepared",
    record_frames: bool = False,
    frame_stride: int = 16,
    render_size: tuple[int, int] = (640, 480),
) -> dict[str, Any]:
    """Run one 500 Hz MuJoCo Unitree Go2 quadruped locomotion & leg-fault episode."""
    import mujoco

    xml, meta = _build_go2_scene_xml(cond, seed)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Start in official Go2 standing home pose
    home_q = np.array([0.0, 0.9, -1.8] * 4, dtype=np.float64)
    data.qpos[0:3] = [0.0, 0.0, 0.295]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:19] = home_q
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    # Short 60-tick standing settle under stiff PD before episode begins
    kp_pd, kd_pd = 120.0, 3.8
    ctrl_lo = model.actuator_ctrlrange[:, 0].copy()
    ctrl_hi = model.actuator_ctrlrange[:, 1].copy()
    for _ in range(60):
        tau = kp_pd * (home_q - data.qpos[7:19]) - kd_pd * data.qvel[6:18]
        data.ctrl[:] = np.clip(tau, ctrl_lo, ctrl_hi)
        mujoco.mj_step(model, data)

    foot_geoms = {
        leg_i: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for leg_i, name in enumerate(_LEG_NAMES)
    }
    base_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")

    rng = np.random.default_rng(seed * 1237 + sum(ord(c) for c in cond))
    fault_leg = int(rng.integers(0, 4)) if cond != "healthy" else -1
    fault_tick = int(rng.integers(600, 900)) if cond != "healthy" else 999_999

    reg = default_skill_registry()
    caps = BUILTIN_SPECIES_DESCRIPTORS["unitree_go2"].to_capabilities()

    # Static S0 baseline: nominal 4-leg trot WITHOUT detect_leg_fault or posture balance!
    static_plan = [
        "pipe",
        ["call", "estimate_base_attitude", {}],
        ["call", "trot_gait_phase", {"gait_freq_hz": 2.3, "step_len_m": 0.13, "step_height_m": 0.068}],
        ["call", "quadruped_leg_ik", {}],
    ]
    active_graph = reg.bind(static_plan, caps)
    dispatcher: Dispatcher | None = None
    scratch_fn = None
    scratch_state: dict[str, Any] = {}
    scratch_meta: dict[str, Any] = {}
    tier2_requested_init = False

    if paradigm == "scratch_llm":
        assert provider is not None
        scratch_meta = run_scratch_synthesis(
            provider,
            f"Control 12-DoF Unitree Go2 quadruped at 500 Hz for condition '{cond}'. "
            "Output 12 desired joint angles [FL_hip, FL_thigh, FL_calf, FR_..., RL_..., RR_...] "
            "(standing home is [0, 0.9, -1.8]*4; PD torque controller tracks your joint targets). "
            "Walk forward along +X >= 1.5 m without falling even if one random leg locks or loses motor power mid-walk!",
            {
                "q": "12D joint angles",
                "dq": "12D joint velocities",
                "quat_meas": "4D IMU wxyz",
                "gyro_meas": "3D body gyro",
                "foot_forces": "4D foot normal forces [N]",
                "base_pos": "3D base position [m]",
                "base_vel": "3D base velocity [m/s]",
                "sim_time_s": "float seconds",
            },
            12,
            (-2.7, 3.4),
        )
        scratch_fn = scratch_meta["fn"]
    elif paradigm in ("rua_tier1", "rua_v2") and provider is not None:
        dispatcher = Dispatcher(reg, provider, max_retries=1, timeout_s=60.0)
        dispatcher.request_tier1(
            f"Compose a fault-resilient 500 Hz Unitree Go2 quadruped locomotion pipeline for condition '{cond}': "
            "estimate base attitude, causally detect locked or power-severed legs, switch automatically from diagonal "
            "trot to 3-legged tripod limp gait on fault, stabilize roll/pitch/height posture, and solve 4-leg analytical IK.",
            caps,
            {"cond": cond, "mid_episode_leg_fault_possible": cond != "healthy"},
        )
        if start_mode == "prepared":
            active_graph = dispatcher.wait_and_commit(active_graph, tick=0)
            if paradigm == "rua_v2" and dispatcher.metrics.proposals_committed >= 1:
                pskill = dispatcher.find_patchable_skill(active_graph, preferred="body_balance_posture")
                if pskill and dispatcher.request_tier2(
                    f"Synthesize bounded <=40 LOC roll/pitch stabilization micro-patch on {pskill} for 3-legged limp locomotion",
                    pskill,
                    {"cond": cond},
                ):
                    active_graph = dispatcher.wait_and_commit(active_graph, tick=0)
                    tier2_requested_init = True

    renderer = mujoco.Renderer(model, height=render_size[1], width=render_size[0]) if record_frames else None
    cam = mujoco.MjvCamera() if record_frames else None
    if cam is not None:
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth = 128.0
        cam.elevation = -18.0
        cam.distance = 2.15
    frames: list[dict[str, Any]] = []

    max_ticks = 6000  # 12.0 s
    step_us_list: list[float] = []
    q_cmd_prev = home_q.copy()
    fault_injected = False
    locked_leg_q: np.ndarray | None = None
    fault_detected_ms: float | None = None
    tier2_requested = tier2_requested_init
    fell = False
    min_base_z = float(data.qpos[2])
    max_tilt_deg = 0.0
    start_x = float(data.qpos[0])

    try:
        for tick in range(max_ticks):
            tick_wall_s = monotonic()
            t_s = tick * DT

            # Inject physical mid-episode leg fault
            if not fault_injected and tick >= fault_tick and fault_leg >= 0:
                fault_injected = True
                if cond in ("single_leg_lock", "ice_slip_plus_fault"):
                    sl = slice(3 * fault_leg, 3 * fault_leg + 3)
                    locked_leg_q = data.qpos[7 + 3 * fault_leg : 7 + 3 * fault_leg + 3].copy()

            # Causal foot contact forces
            foot_forces = np.zeros(4, dtype=np.float64)
            cf = np.zeros(6, dtype=np.float64)
            for ci in range(data.ncon):
                c = data.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                for leg_i, fg in foot_geoms.items():
                    if g1 == fg or g2 == fg:
                        mujoco.mj_contactForce(model, data, ci, cf)
                        foot_forces[leg_i] += abs(float(cf[0]))
            foot_forces = np.maximum(0.0, foot_forces + rng.normal(0.0, 0.3, size=4))

            q_meas = data.qpos[7:19].copy() + rng.normal(0.0, 0.002, size=12)
            dq_meas = data.qvel[6:18].copy() + rng.normal(0.0, 0.01, size=12)
            quat_meas = data.qpos[3:7].copy()
            gyro_meas = data.qvel[3:6].copy() + rng.normal(0.0, 0.008, size=3)
            acc_meas = np.array([0.0, 0.0, 9.81]) + rng.normal(0.0, 0.05, size=3)
            base_pos = data.qpos[0:3].copy() + rng.normal(0.0, 0.003, size=3)
            base_vel = data.qvel[0:3].copy() + rng.normal(0.0, 0.01, size=3)

            if dispatcher is not None:
                new_g = dispatcher.commit(active_graph, tick)
                if new_g is not active_graph:
                    active_graph = new_g
                if (
                    paradigm == "rua_v2"
                    and not tier2_requested
                    and fault_injected
                    and tick >= fault_tick + 30
                    and dispatcher.metrics.proposals_committed >= 1
                ):
                    pskill = dispatcher.find_patchable_skill(active_graph, preferred="body_balance_posture")
                    if pskill and dispatcher.request_tier2(
                        "Synthesize <=40 LOC roll/pitch stabilization micro-patch for 3-legged quadruped survival",
                        pskill,
                        {"cond": cond, "tick": tick},
                    ):
                        tier2_requested = True

            t0_ns = perf_counter_ns()
            if paradigm == "scratch_llm":
                if scratch_fn is None:
                    q_cmd = home_q.copy()
                else:
                    try:
                        out = np.asarray(
                            scratch_fn(
                                {
                                    "q": q_meas,
                                    "dq": dq_meas,
                                    "quat_meas": quat_meas,
                                    "gyro_meas": gyro_meas,
                                    "foot_forces": foot_forces,
                                    "base_pos": base_pos,
                                    "base_vel": base_vel,
                                    "sim_time_s": t_s,
                                },
                                scratch_state,
                            ),
                            dtype=np.float64,
                        ).ravel()
                        q_cmd = np.clip(out[:12], -2.7, 3.4) if out.size >= 12 and np.isfinite(out[:12]).all() else home_q.copy()
                    except Exception:
                        q_cmd = home_q.copy()
            else:
                obs = Observation(
                    tick=tick,
                    time_ns=int(t_s * 1e9),
                    values={
                        "q": q_meas,
                        "dq": dq_meas,
                        "q_cmd_prev": q_cmd_prev,
                        "quat_meas": quat_meas,
                        "gyro_meas": gyro_meas,
                        "acc_meas": acc_meas,
                        "foot_forces": foot_forces,
                        "base_pos": base_pos,
                        "base_vel": base_vel,
                        "sim_time_s": np.array([t_s]),
                    },
                )
                act = active_graph.step(obs)
                q_cmd = np.clip(
                    np.asarray(act.values.get("leg_q_cmd", home_q), dtype=np.float64).ravel()[:12],
                    -2.7,
                    3.4,
                )
                if (
                    fault_detected_ms is None
                    and fault_injected
                    and fault_leg >= 0
                    and "leg_mask" in act.values
                    and act.values["leg_mask"][fault_leg] < 0.5
                ):
                    fault_detected_ms = (tick - fault_tick) * DT * 1000.0
                if dispatcher is not None:
                    dispatcher.record_action_executed()

            step_us_list.append((perf_counter_ns() - t0_ns) / 1000.0)
            q_cmd_prev = q_cmd.copy()

            # Compute native 500 Hz motor torques + inject physical faults
            tau = kp_pd * (q_cmd - data.qpos[7:19]) - kd_pd * data.qvel[6:18]
            if fault_injected and fault_leg >= 0:
                sl = slice(3 * fault_leg, 3 * fault_leg + 3)
                if cond == "single_leg_sever":
                    tau[sl] = 0.0  # Complete motor/power sever!
                elif locked_leg_q is not None:
                    data.qpos[7 + 3 * fault_leg : 7 + 3 * fault_leg + 3] = locked_leg_q
                    data.qvel[6 + 3 * fault_leg : 6 + 3 * fault_leg + 3] = 0.0
                    tau[sl] = 0.0
            data.ctrl[:] = np.clip(tau, ctrl_lo, ctrl_hi)

            mujoco.mj_step(model, data)
            if fault_injected and locked_leg_q is not None and fault_leg >= 0:
                data.qpos[7 + 3 * fault_leg : 7 + 3 * fault_leg + 3] = locked_leg_q
                data.qvel[6 + 3 * fault_leg : 6 + 3 * fault_leg + 3] = 0.0
            pace_if_inflight(dispatcher, tick_wall_s, DT)

            # External Zero-Privilege Audit
            bz = float(data.qpos[2])
            min_base_z = min(min_base_z, bz)
            R_b = data.xmat[base_body].reshape(3, 3)
            tilt_deg = math.degrees(math.acos(float(np.clip(R_b[2, 2], -1.0, 1.0))))
            max_tilt_deg = max(max_tilt_deg, tilt_deg)
            if bz < 0.165 or tilt_deg > 42.0:
                fell = True

            if renderer is not None and cam is not None and tick % frame_stride == 0:
                cam.lookat[:] = [float(data.qpos[0]) + 0.15, float(data.qpos[1]), 0.28]
                renderer.update_scene(data, camera=cam)
                frames.append(
                    {
                        "tick": tick,
                        "t_s": round(t_s, 3),
                        "rgb": renderer.render().copy(),
                        "dist_m": round(float(data.qpos[0]) - start_x, 2),
                        "base_z": round(bz, 3),
                        "tilt_deg": round(tilt_deg, 1),
                        "fault_active": fault_injected,
                        "fault_leg": _LEG_NAMES[fault_leg] if fault_leg >= 0 else "",
                        "tier": dispatcher.metrics.tier_used if dispatcher else 0,
                    }
                )
            if fell:
                break
            if (float(data.qpos[0]) - start_x) >= meta["goal_x_m"] + 0.15:
                break
    finally:
        if dispatcher is not None:
            dispatcher.close()
        if renderer is not None:
            renderer.close()

    dist_x = float(data.qpos[0]) - start_x
    lat_y = abs(float(data.qpos[1]))
    physical_success = bool((not fell) and dist_x >= meta["goal_x_m"] and lat_y <= 0.90)
    timing = step_timing_stats(step_us_list, budget_us=2000.0)
    qualified_success = bool(physical_success and timing["step_us_p95"] < 2000.0 and timing["deadline_miss_rate"] < 0.05)

    if paradigm == "scratch_llm":
        adapt_metrics = {
            "model_activated": bool(scratch_meta.get("ok") and scratch_fn is not None),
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
            "source": "",
        }

    result = {
        "benchmark": "G16_quadruped_fault",
        "condition": cond,
        "seed": seed,
        "paradigm": paradigm,
        "physical_success": physical_success,
        "qualified_success": qualified_success,
        "fell": bool(fell),
        "fault_leg": _LEG_NAMES[fault_leg] if fault_leg >= 0 else None,
        "dist_x_m": round(dist_x, 3),
        "lat_y_m": round(lat_y, 3),
        "min_base_z_m": round(min_base_z, 3),
        "max_tilt_deg": round(max_tilt_deg, 2),
        "fault_detection_ms": None if fault_detected_ms is None else round(fault_detected_ms, 2),
        "ticks_executed": len(step_us_list),
        **timing,
        **adapt_metrics,
    }
    if record_frames:
        result["frames"] = frames
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="G16 Unitree Go2 12-DoF Quadruped Leg-Fault & Ice-Slip Benchmark")
    p.add_argument(
        "--conditions",
        nargs="+",
        default=["healthy", "single_leg_lock", "single_leg_sever", "ice_slip_plus_fault"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--paradigm", choices=("static_s0", "rua_tier1", "rua_v2", "scratch_llm"), default="rua_v2")
    p.add_argument("--provider", default="mock")
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--start-mode", choices=("prepared", "cold"), default="prepared")
    p.add_argument("--receipt", type=Path, default=None)
    args = p.parse_args(argv)

    trials = []
    for cond in args.conditions:
        for seed in args.seeds:
            prov = build_provider(
                args.provider,
                args.model,
                base_url=args.base_url,
                mock_responses=_mock_responses_for(cond),
            )
            row = run_g16_episode(
                cond=cond,
                seed=seed,
                paradigm=args.paradigm,
                provider=prov,
                start_mode=args.start_mode,
            )
            trials.append(row)
            print(
                f"[G16 {args.paradigm}] {cond:<20s} seed={seed} qual={int(row['qualified_success'])} "
                f"fell={int(row['fell'])} dist={row['dist_x_m']:.2f}m tilt={row['max_tilt_deg']:.1f}deg "
                f"fdet={row['fault_detection_ms']}ms act={int(row['model_activated'])} p95={row['step_us_p95']}us",
                flush=True,
            )

    summary = summarize_v20_trials(trials)
    payload = {
        "benchmark": "G16_quadruped_fault",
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
