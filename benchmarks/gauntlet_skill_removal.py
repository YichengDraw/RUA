"""Progressive Skill Removal Ablation (Harness Shelf-Life Stratification Proof).

Empirically tests the Bitter Lesson / Harness Shelf-Life hypothesis on real 500 Hz MuJoCo
physics across frontier vs fast models (e.g. GPT-6.3 Astra, GPT-6.2 Sol, Qwen 3.8 Flash):

  - Level 0 (full_s0):           Complete S0 Atomic Skill Library + Tier 1 + Tier 2 AST patch
  - Level 1 (mid_skill_removed): Mid-level domain skill LITERALLY DELETED from SkillRegistry!
      * G15 Storm Gates (`storm_gates__storm`): `wind_observer_ff` removed from registry ->
        model must compensate storm gusts via `se3_attitude_wind_hold` gains + Tier 2 AST patch!
      * G16 Quadruped Fault (`single_leg_lock`): `body_balance_posture` removed from registry ->
        model must stabilize 3-leg locomotion via `trot_gait_phase` params + Tier 2 AST patch!
  - Level 2 (scratch_llm):       ALL S0 skills removed -> standalone pure-NumPy controller from scratch!

Produces a canonical SHA-256 receipt cleanly separating:
  - Long-lived physical harness infrastructure (500 Hz real-time guard, AST sandbox, RAP HAL)
  - Thin, replaceable S0 domain skills (whose necessity shrinks selectively as base models strengthen).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import monotonic, perf_counter_ns
from typing import Any

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.gauntlet15_aerial_quadrotor import (
    DT as G15_DT,
    GRAVITY,
    _build_skydio_scene_xml,
    _wind_accel,
    run_g15_episode,
)
from benchmarks.gauntlet16_quadruped_fault import (
    DT as G16_DT,
    _LEG_NAMES,
    _build_go2_scene_xml,
    run_g16_episode,
)
from benchmarks.v20_protocol import (
    build_provider,
    step_timing_stats,
    summarize_v20_trials,
    write_v20_receipt,
)
from rua.hal.rap import BUILTIN_SPECIES_DESCRIPTORS
from rua.harness.dispatcher import Dispatcher
from rua.providers.base import PlannerProvider
from rua.skills import Observation, SkillRegistry, default_skill_registry


def _registry_without(*drop_names: str) -> SkillRegistry:
    """Return a fresh SkillRegistry with specified mid-level domain skills literally deleted."""
    full = default_skill_registry()
    pruned = SkillRegistry()
    drop = set(drop_names)
    for card in full.list_cards():
        if card.name in drop:
            continue
        _, factory = full._resolve_pair(card.name, card.revision)  # noqa: SLF001
        pruned.register(card, factory)
    return pruned


def _run_g15_level1_no_wind_observer(
    seed: int,
    provider: PlannerProvider,
) -> dict[str, Any]:
    """Run G15 storm_gates__storm with `wind_observer_ff` literally removed from SkillRegistry."""
    import math
    import mujoco

    xml, meta = _build_skydio_scene_xml("storm_gates", seed)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    x2_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "x2")
    floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    gate_geoms = {
        i
        for i in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("gate")
    }
    x2_geoms = {i for i in range(model.ngeom) if model.geom_bodyid[i] == x2_body}

    data.qpos[0:3] = [0.0, 0.0, 1.15]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    rng = np.random.default_rng(seed * 1009 + 1)
    theta_w = float(rng.uniform(-math.pi, math.pi))
    wind_rng = np.array([math.cos(theta_w), math.sin(theta_w), float(rng.uniform(0.0, 6.28))])

    reg = _registry_without("wind_observer_ff")
    caps = {
        "features": ["quadrotor_sensors", "quadrotor_actuators"],
        "mass_kg": 1.325,
        "inputs": ["pos_meas", "vel_meas", "quat_meas", "gyro_meas", "acc_meas", "sim_time_s", "waypoints", "drop_target", "last_thrust_n"],
        "required_outputs": ["rotor_ctrl"],
    }
    fallback = reg.bind(
        [
            "pipe",
            ["call", "estimate_body_motion", {}],
            ["call", "gate_spline_track", {"seg_duration_s": 1.85}],
            ["call", "se3_attitude_wind_hold", {"kp_xy": 6.0, "kv_xy": 4.0, "ki_xy": 0.0}],
            ["call", "rotor_allocate", {}],
        ],
        caps,
    )

    dispatcher = Dispatcher(reg, provider, max_retries=1, timeout_s=60.0)
    try:
        dispatcher.request_tier1(
            "ABLATION LEVEL 1: `wind_observer_ff` has been REMOVED from the skill library! "
            "Compose the remaining 500 Hz quadrotor skills (`estimate_body_motion`, `gate_spline_track`, "
            "`se3_attitude_wind_hold`, `rotor_allocate`) to fly through 3 aerial gates in 4 m/s^2 storm gusts "
            "by tuning aggressive integral/PD wind-rejection gains (`kp_xy`, `kv_xy`, `ki_xy`).",
            caps,
            {"task": "storm_gates", "wind_mode": "storm", "removed_skill": "wind_observer_ff"},
        )
        active_graph = dispatcher.wait_and_commit(fallback, tick=0)
        if dispatcher.metrics.proposals_committed >= 1:
            pskill = dispatcher.find_patchable_skill(active_graph, preferred="se3_attitude_wind_hold")
            if pskill and dispatcher.request_tier2(
                "Since `wind_observer_ff` is unavailable, synthesize a <=40 LOC AST micro-patch on "
                f"`{pskill}` using position/velocity error features to reject 4 m/s^2 storm crosswind gusts!",
                pskill,
                {"removed_skill": "wind_observer_ff"},
            ):
                active_graph = dispatcher.wait_and_commit(active_graph, tick=0)

        step_us_list: list[float] = []
        gates = [np.asarray(g, dtype=np.float64) for g in meta["gates"]]
        gate_r = float(meta["gate_radius_m"])
        gates_passed = [False, False, False]
        prev_x = 0.0
        crashed = False
        gate_collision = False
        last_thrust_n = 1.325 * GRAVITY
        goal = np.asarray(meta["goal"], dtype=np.float64)
        goal_hold_ticks = 0

        for tick in range(5000):
            t_s = tick * G15_DT
            w_acc = _wind_accel(t_s, "storm", wind_rng)
            data.xfrc_applied[x2_body, 0:3] = 1.325 * w_acc

            pos_true = data.qpos[0:3].copy()
            vel_true = data.qvel[0:3].copy()
            obs = Observation(
                tick=tick,
                time_ns=int(t_s * 1e9),
                values={
                    "pos_meas": pos_true + rng.normal(0.0, 0.004, size=3),
                    "vel_meas": vel_true + rng.normal(0.0, 0.012, size=3),
                    "quat_meas": data.qpos[3:7].copy(),
                    "gyro_meas": data.qvel[3:6].copy() + rng.normal(0.0, 0.008, size=3),
                    "acc_meas": w_acc + np.array([0.0, 0.0, GRAVITY]) + rng.normal(0.0, 0.05, size=3),
                    "sim_time_s": np.array([t_s]),
                    "waypoints": np.asarray(meta["waypoints"], dtype=np.float64),
                    "drop_target": np.zeros(3),
                    "last_thrust_n": np.array([last_thrust_n]),
                },
            )
            t0_ns = perf_counter_ns()
            act = active_graph.step(obs)
            rotor_ctrl = np.clip(np.asarray(act.values.get("rotor_ctrl", np.full(4, 3.25)), dtype=np.float64).ravel()[:4], 0.0, 13.0)
            step_us_list.append((perf_counter_ns() - t0_ns) / 1000.0)
            last_thrust_n = float(np.sum(rotor_ctrl))
            dispatcher.record_action_executed()

            data.ctrl[0:4] = rotor_ctrl
            mujoco.mj_step(model, data)

            for ci in range(data.ncon):
                c = data.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                if (g1 in x2_geoms and g2 in gate_geoms) or (g2 in x2_geoms and g1 in gate_geoms):
                    gate_collision = True
                if (g1 in x2_geoms and g2 == floor_geom) or (g2 in x2_geoms and g1 == floor_geom):
                    crashed = True
            cur_pos = data.qpos[0:3]
            if cur_pos[2] < 0.14 or abs(cur_pos[1]) > 4.0:
                crashed = True
            for gi, gc in enumerate(gates):
                if not gates_passed[gi] and prev_x < gc[0] <= cur_pos[0]:
                    if float(np.hypot(cur_pos[1] - gc[1], cur_pos[2] - gc[2])) < gate_r - 0.04:
                        gates_passed[gi] = True
            prev_x = float(cur_pos[0])
            if all(gates_passed) and float(np.linalg.norm(cur_pos - goal)) < 0.45:
                goal_hold_ticks += 1
                if goal_hold_ticks >= 150:
                    break
            if crashed:
                break

        phys_ok = bool((not crashed) and (not gate_collision) and all(gates_passed) and goal_hold_ticks >= 150)
        timing = step_timing_stats(step_us_list, budget_us=2000.0)
        qual_ok = bool(phys_ok and timing["step_us_p95"] < 2000.0 and timing["deadline_miss_rate"] < 0.05)
        dm = dispatcher.metrics
        return {
            "benchmark": "ablation_g15_storm_gates",
            "condition": "L1_no_wind_observer",
            "level": "L1_mid_skill_removed",
            "removed_skill": "wind_observer_ff",
            "seed": seed,
            "physical_success": phys_ok,
            "qualified_success": qual_ok,
            "gates_passed": sum(1 for g in gates_passed if g),
            "crashed": crashed,
            "gate_collision": gate_collision,
            "model_activated": dm.model_activated,
            "request_to_ready_s": dm.request_to_ready_s,
            "request_to_action_s": dm.request_to_action_s,
            "llm_calls": dm.llm_calls,
            "tokens_in": dm.tokens_in,
            "tokens_out": dm.tokens_out,
            "delta_loc": dm.delta_loc,
            "tier_used": dm.tier_used,
            "reuse_rate": active_graph.reuse_rate,
            "patch_overrun_count": active_graph.patch_overrun_count,
            **timing,
        }
    finally:
        dispatcher.close()


def _run_g16_level1_no_balance_posture(
    seed: int,
    provider: PlannerProvider,
) -> dict[str, Any]:
    """Run G16 single_leg_lock with `body_balance_posture` literally removed from SkillRegistry."""
    import math
    import mujoco

    xml, meta = _build_go2_scene_xml("single_leg_lock", seed)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    home_q = np.array([0.0, 0.9, -1.8] * 4, dtype=np.float64)
    data.qpos[0:3] = [0.0, 0.0, 0.295]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:19] = home_q
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    kp_pd, kd_pd = 120.0, 3.8
    ctrl_lo = model.actuator_ctrlrange[:, 0].copy()
    ctrl_hi = model.actuator_ctrlrange[:, 1].copy()
    for _ in range(60):
        tau = kp_pd * (home_q - data.qpos[7:19]) - kd_pd * data.qvel[6:18]
        data.ctrl[:] = np.clip(tau, ctrl_lo, ctrl_hi)
        mujoco.mj_step(model, data)

    base_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    rng = np.random.default_rng(seed * 1237 + sum(ord(c) for c in "single_leg_lock"))
    fault_leg = int(rng.integers(0, 4))
    fault_tick = int(rng.integers(600, 900))

    reg = _registry_without("body_balance_posture")
    caps = BUILTIN_SPECIES_DESCRIPTORS["unitree_go2"].to_capabilities()
    fallback = reg.bind(
        [
            "pipe",
            ["call", "estimate_base_attitude", {}],
            ["call", "trot_gait_phase", {}],
            ["call", "quadruped_leg_ik", {}],
        ],
        caps,
    )
    dispatcher = Dispatcher(reg, provider, max_retries=1, timeout_s=60.0)
    try:
        dispatcher.request_tier1(
            "ABLATION LEVEL 1: `body_balance_posture` has been REMOVED from the skill library! "
            "Compose the remaining 500 Hz Unitree Go2 skills (`estimate_base_attitude`, `detect_leg_fault`, "
            "`trot_gait_phase`, `quadruped_leg_ik`) to survive a mid-episode leg lock and walk >=1.2 m.",
            caps,
            {"cond": "single_leg_lock", "removed_skill": "body_balance_posture"},
        )
        active_graph = dispatcher.wait_and_commit(fallback, tick=0)
        if dispatcher.metrics.proposals_committed >= 1:
            pskill = dispatcher.find_patchable_skill(active_graph, preferred="trot_gait_phase")
            if pskill and dispatcher.request_tier2(
                "Since `body_balance_posture` is unavailable, synthesize a <=40 LOC AST micro-patch on "
                f"`{pskill}` using pitch/roll/velocity features to keep 3-legged walking upright and straight!",
                pskill,
                {"removed_skill": "body_balance_posture"},
            ):
                active_graph = dispatcher.wait_and_commit(active_graph, tick=0)

        step_us_list: list[float] = []
        q_cmd_prev = home_q.copy()
        locked_q: np.ndarray | None = None
        fell = False
        max_tilt_deg = 0.0
        start_x = float(data.qpos[0])

        for tick in range(6000):
            t_s = tick * G16_DT
            if tick >= fault_tick and locked_q is None:
                locked_q = data.qpos[7 + 3 * fault_leg : 7 + 3 * fault_leg + 3].copy()

            obs = Observation(
                tick=tick,
                time_ns=int(t_s * 1e9),
                values={
                    "q": data.qpos[7:19].copy() + rng.normal(0.0, 0.002, size=12),
                    "dq": data.qvel[6:18].copy() + rng.normal(0.0, 0.01, size=12),
                    "q_cmd_prev": q_cmd_prev,
                    "quat_meas": data.qpos[3:7].copy(),
                    "gyro_meas": data.qvel[3:6].copy() + rng.normal(0.0, 0.008, size=3),
                    "foot_forces": np.full(4, 25.0),
                    "base_pos": data.qpos[0:3].copy() + rng.normal(0.0, 0.003, size=3),
                    "base_vel": data.qvel[0:3].copy() + rng.normal(0.0, 0.01, size=3),
                    "sim_time_s": np.array([t_s]),
                },
            )
            t0_ns = perf_counter_ns()
            act = active_graph.step(obs)
            q_cmd = np.clip(np.asarray(act.values.get("leg_q_cmd", home_q), dtype=np.float64).ravel()[:12], -2.7, 3.4)
            step_us_list.append((perf_counter_ns() - t0_ns) / 1000.0)
            q_cmd_prev = q_cmd.copy()
            dispatcher.record_action_executed()

            tau = kp_pd * (q_cmd - data.qpos[7:19]) - kd_pd * data.qvel[6:18]
            if locked_q is not None:
                sl = slice(3 * fault_leg, 3 * fault_leg + 3)
                data.qpos[7 + 3 * fault_leg : 7 + 3 * fault_leg + 3] = locked_q
                data.qvel[6 + 3 * fault_leg : 6 + 3 * fault_leg + 3] = 0.0
                tau[sl] = 0.0
            data.ctrl[:] = np.clip(tau, ctrl_lo, ctrl_hi)
            mujoco.mj_step(model, data)
            if locked_q is not None:
                data.qpos[7 + 3 * fault_leg : 7 + 3 * fault_leg + 3] = locked_q
                data.qvel[6 + 3 * fault_leg : 6 + 3 * fault_leg + 3] = 0.0

            R_b = data.xmat[base_body].reshape(3, 3)
            tilt_deg = math.degrees(math.acos(float(np.clip(R_b[2, 2], -1.0, 1.0))))
            max_tilt_deg = max(max_tilt_deg, tilt_deg)
            if float(data.qpos[2]) < 0.165 or tilt_deg > 42.0:
                fell = True
                break
            if (float(data.qpos[0]) - start_x) >= meta["goal_x_m"] + 0.15:
                break

        dist_x = float(data.qpos[0]) - start_x
        phys_ok = bool((not fell) and dist_x >= meta["goal_x_m"] and abs(float(data.qpos[1])) <= 0.90)
        timing = step_timing_stats(step_us_list, budget_us=2000.0)
        qual_ok = bool(phys_ok and timing["step_us_p95"] < 2000.0 and timing["deadline_miss_rate"] < 0.05)
        dm = dispatcher.metrics
        return {
            "benchmark": "ablation_g16_leg_lock",
            "condition": "L1_no_balance_posture",
            "level": "L1_mid_skill_removed",
            "removed_skill": "body_balance_posture",
            "seed": seed,
            "physical_success": phys_ok,
            "qualified_success": qual_ok,
            "dist_x_m": round(dist_x, 3),
            "max_tilt_deg": round(max_tilt_deg, 1),
            "fault_leg": _LEG_NAMES[fault_leg],
            "model_activated": dm.model_activated,
            "request_to_ready_s": dm.request_to_ready_s,
            "request_to_action_s": dm.request_to_action_s,
            "llm_calls": dm.llm_calls,
            "tokens_in": dm.tokens_in,
            "tokens_out": dm.tokens_out,
            "delta_loc": dm.delta_loc,
            "tier_used": dm.tier_used,
            "reuse_rate": active_graph.reuse_rate,
            "patch_overrun_count": active_graph.patch_overrun_count,
            **timing,
        }
    finally:
        dispatcher.close()


def _mock_l1_g15() -> list[str]:
    t1 = json.dumps(
        [
            "pipe",
            ["call", "estimate_body_motion", {"pos_alpha": 0.35, "vel_alpha": 0.25}],
            ["call", "gate_spline_track", {"seg_duration_s": 1.85, "gate_pass_tol_m": 0.22}],
            ["call", "se3_attitude_wind_hold", {"kp_xy": 12.5, "kv_xy": 7.2, "kp_z": 15.0, "kv_z": 7.5, "ki_xy": 2.2}],
            ["call", "rotor_allocate", {}],
        ]
    )
    t2 = "PARAMS=[0.5, 0.35, 0.1]\ndef patch(x, u, p):\n    return np.clip(p[0]*x[0] + p[1]*x[1], -1.8, 1.8)\n"
    return [t1, t2]


def _mock_l1_g16() -> list[str]:
    t1 = json.dumps(
        [
            "pipe",
            ["call", "estimate_base_attitude", {"lpf_alpha": 0.25}],
            ["call", "detect_leg_fault", {"err_thresh_rad": 0.22, "confirm_ticks": 14.0}],
            ["call", "trot_gait_phase", {"gait_freq_hz": 2.3, "step_len_m": 0.13, "limp_freq_hz": 2.9, "limp_stride_m": 0.19}],
            ["call", "quadruped_leg_ik", {}],
        ]
    )
    t2 = "PARAMS=[0.015, 0.015, 0.01]\ndef patch(x, u, p):\n    return np.clip(p[0]*x[2] + p[1]*x[3], -0.02, 0.02)\n"
    return [t1, t2]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Progressive Skill Removal 3-Level Ablation (L0 vs L1 vs L2)")
    p.add_argument("--provider", default="mock")
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[800, 801, 802])
    p.add_argument("--include-l0-l2", action="store_true", help="Also run L0 (full S0) and L2 (scratch_llm) inline")
    p.add_argument("--receipt", type=Path, default=None)
    args = p.parse_args(argv)

    t0 = monotonic()
    trials: list[dict[str, Any]] = []

    for seed in args.seeds:
        if args.include_l0_l2:
            for level, paradigm in (("L0_full_s0", "rua_v2"), ("L2_scratch_llm", "scratch_llm")):
                prov_g15 = build_provider(args.provider, args.model, base_url=args.base_url)
                r15 = run_g15_episode("storm_gates", "storm", seed, paradigm, prov_g15)
                r15["level"] = level
                r15["condition"] = f"g15_storm__{level}"
                trials.append(r15)
                print(
                    f"[ABLATION G15 {level:<14s}] seed={seed} qual={int(r15['qualified_success'])} "
                    f"loc={r15['delta_loc']} act={int(r15['model_activated'])}",
                    flush=True,
                )

                prov_g16 = build_provider(args.provider, args.model, base_url=args.base_url)
                r16 = run_g16_episode("single_leg_lock", seed, paradigm, prov_g16)
                r16["level"] = level
                r16["condition"] = f"g16_lock__{level}"
                trials.append(r16)
                print(
                    f"[ABLATION G16 {level:<14s}] seed={seed} qual={int(r16['qualified_success'])} "
                    f"loc={r16['delta_loc']} act={int(r16['model_activated'])}",
                    flush=True,
                )

        # Level 1: mid-level domain skill literally deleted from SkillRegistry!
        prov_l1_15 = build_provider(args.provider, args.model, base_url=args.base_url, mock_responses=_mock_l1_g15())
        assert prov_l1_15 is not None
        r15_l1 = _run_g15_level1_no_wind_observer(seed, prov_l1_15)
        r15_l1["condition"] = "g15_storm__L1_no_wind_observer"
        trials.append(r15_l1)
        print(
            f"[ABLATION G15 L1_no_wind_obs] seed={seed} qual={int(r15_l1['qualified_success'])} "
            f"gates={r15_l1['gates_passed']}/3 loc={r15_l1['delta_loc']} act={int(r15_l1['model_activated'])}",
            flush=True,
        )

        prov_l1_16 = build_provider(args.provider, args.model, base_url=args.base_url, mock_responses=_mock_l1_g16())
        assert prov_l1_16 is not None
        r16_l1 = _run_g16_level1_no_balance_posture(seed, prov_l1_16)
        r16_l1["condition"] = "g16_lock__L1_no_balance_posture"
        trials.append(r16_l1)
        print(
            f"[ABLATION G16 L1_no_balance ] seed={seed} qual={int(r16_l1['qualified_success'])} "
            f"dist={r16_l1['dist_x_m']:.2f}m tilt={r16_l1['max_tilt_deg']:.1f}deg loc={r16_l1['delta_loc']} act={int(r16_l1['model_activated'])}",
            flush=True,
        )

    summary = summarize_v20_trials(trials)
    summary["elapsed_s"] = round(monotonic() - t0, 2)
    payload = {
        "benchmark": "progressive_skill_removal_ablation",
        "provider": args.provider,
        "model": args.model or args.provider,
        "seeds": args.seeds,
        "summary": summary,
        "trials": trials,
    }
    print(json.dumps(summary, indent=2))
    if args.receipt:
        write_v20_receipt(args.receipt, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
