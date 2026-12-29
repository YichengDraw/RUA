"""Live 500 Hz Offline Forge Self-Evolution Benchmark (N_forgotten == 0 Proof).

Directly solves the empirical failure mode discovered in RUA v2.0 zero-shot testing:
on contact-sensitive Zero-URDF Blind-Body manipulation (G14), un-gated zero-shot Tier 2
AST micro-patches can regress previously passing conditions.

This benchmark runs the REAL `rua.harness.Forge` + `rua.skills.SkillCache` + `PatchSandbox`
evolution loop with a live frontier LLM (e.g. GPT-6.3 Astra) across multiple rounds on
DEV seeds ONLY (`0, 1`):
  1. Evaluate pinned Tier-1 incumbent (`LibraryRef v1`) across all dev cases.
  2. Cluster dev failures (`Forge.cluster_failures`) and surface physical error telemetry.
  3. Ask the LLM to synthesize candidate <=40 LOC AST micro-patches for target PatchSlots.
  4. Gate every candidate through `PatchSandbox` + full 500 Hz MuJoCo dev regression suite
     under strict `N_forgotten == 0` (`Forge.gate_and_promote`).
     - Regressing candidates are REJECTED and logged with exact `forgotten_ids`.
     - Validated non-forgetting improvements are PROMOTED to content-addressed `SkillCache`.
  5. Evaluate Incumbent (`v1`) vs Forge-Promoted (`SkillCache`) on UNTOUCHED SEALED HOLDOUT
     seeds (`800..804`), verifying both holdout gain and zero catastrophic forgetting!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import monotonic
from typing import Any

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.gauntlet14_blind_faults import _build_panda_g14_xml
from benchmarks.v20_protocol import (
    build_provider,
    step_timing_stats,
    write_v20_receipt,
)
from rua.harness.dispatcher import extract_patch_source
from rua.harness.forge import Candidate, Forge, TraceRecord, count_forgotten
from rua.harness.sandbox import PatchError, PatchSandbox
from rua.providers.base import PlannerProvider
from rua.skills import Observation, default_skill_registry
from rua.skills.cache import SkillCache

DT = 0.002
_BODY_CONDS = ("blind_only", "blind_locked_gripper", "blind_frozen_joint", "blind_stacked_dual")


def _eval_g14_case(
    task: str,
    body_cond: str,
    seed: int,
    *,
    patch_skill: str | None = None,
    patch_source: str | None = None,
    patch_params: list[float] | None = None,
) -> dict[str, Any]:
    """Deterministic 500 Hz MuJoCo G14 evaluation for a pinned Tier-1 graph + optional AST patch."""
    import mujoco

    xml, meta = _build_panda_g14_xml(task, seed)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    q_init = np.array([0.0, 0.18, 0.0, -2.18, 0.0, 2.36, 0.785], dtype=np.float64)
    data.qpos[0:7] = q_init
    locked_grip_open = seed % 2 == 1
    grip_locked_cond = body_cond in ("blind_locked_gripper", "blind_stacked_dual")
    frozen_joint_cond = body_cond in ("blind_frozen_joint", "blind_stacked_dual")
    frozen_j = 1 if (seed % 2 == 0) else 3
    init_grip_pos = 0.038 if locked_grip_open else 0.002
    data.qpos[7:9] = init_grip_pos
    data.ctrl[0:7] = q_init
    data.ctrl[7] = 255.0 if locked_grip_open else 0.0
    mujoco.mj_forward(model, data)

    lf_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_finger")
    rf_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_finger")
    box_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "box_free") if task == "push_box" else -1
    box_qadr = int(model.jnt_qposadr[box_jnt]) if box_jnt >= 0 else -1
    valve_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "valve_hinge") if task == "turn_valve" else -1
    valve_qadr = int(model.jnt_qposadr[valve_jnt]) if valve_jnt >= 0 else -1
    valve_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "valve_handle_site") if task == "turn_valve" else -1

    q_low = model.jnt_range[0:7, 0].copy()
    q_high = model.jnt_range[0:7, 1].copy()
    reg = default_skill_registry()
    caps = {
        "features": ["arm_joints", "ee_pose_sensor", "object_pose_sensor", "valve_pose_sensor"],
        "arm_dof": 7,
        "q_low": q_low.tolist(),
        "q_high": q_high.tolist(),
        "inputs": [
            "q",
            "q_cmd_prev",
            "ee_pos",
            "jacobian",
            "obj_pos",
            "goal_pos",
            "valve_center",
            "valve_handle",
            "valve_angle",
            "gripper_width",
            "gripper_cmd_prev",
        ],
        "required_outputs": ["q_cmd"],
    }

    probe_graph = reg.bind(["call", "probe_kinematics_blind", {"probe_amp_rad": 0.05, "settle_ticks": 38.0}], caps)
    if task == "push_box":
        plan = [
            "pipe",
            ["call", "update_local_jacobian", {"alpha": 0.26, "min_dq_norm": 0.002}],
            ["call", "detect_fault_and_mask", {"window_ticks": 30.0, "min_cmd_delta": 0.020, "ratio_thresh": 0.08}],
            ["call", "fist_push_to_goal", {"standoff_m": 0.088, "push_kp": 3.0, "max_speed": 0.22, "goal_tol_m": 0.030}],
            ["call", "reduced_dof_solve", {"damping": 0.038, "max_qdot": 1.8}],
        ]
    else:
        plan = [
            "pipe",
            ["call", "update_local_jacobian", {"alpha": 0.26, "min_dq_norm": 0.002}],
            ["call", "detect_fault_and_mask", {"window_ticks": 30.0, "min_cmd_delta": 0.020, "ratio_thresh": 0.08}],
            ["call", "fist_turn_valve", {"target_angle_rad": 1.5708, "standoff_m": 0.046, "crank_kp": 4.8, "max_speed": 0.38}],
            ["call", "reduced_dof_solve", {"damping": 0.038, "max_qdot": 2.0}],
        ]
    graph = reg.bind(plan, caps)

    if patch_skill and patch_source:
        sandbox = PatchSandbox()
        card = reg.resolve(patch_skill)
        assert card.patch is not None
        ir = sandbox.validate(patch_source, card.patch)
        bound = sandbox.bind(ir, card.patch)
        p_arr = np.asarray(patch_params, dtype=np.float64) if patch_params else None
        graph.attach_patch(patch_skill, bound, p_arr)

    rng = np.random.default_rng(seed * 613 + 7)
    max_ticks = 6000
    step_us_list: list[float] = []
    J_est = np.zeros((3, 7), dtype=np.float64)
    probed = False
    probe_mask = np.ones(7, dtype=np.float64)
    q_cmd_prev = q_init.copy()
    fault_inject_tick = 600
    frozen_q_val: float | None = None
    goal_hold_ticks = 0
    box_moved_dist = 0.0

    def _ee_tip_pos() -> np.ndarray:
        return 0.5 * (data.xpos[lf_body] + data.xpos[rf_body]) + np.array([0.0, 0.0, -0.018])

    from time import perf_counter_ns

    for tick in range(max_ticks):
        t_s = tick * DT
        q_true = data.qpos[0:7].copy()
        ee_true = _ee_tip_pos()
        q_meas = q_true + rng.normal(0.0, 0.0008, size=7)
        ee_meas = ee_true + rng.normal(0.0, 0.0012, size=3)

        if frozen_joint_cond and tick >= fault_inject_tick and frozen_q_val is None:
            frozen_q_val = float(data.qpos[frozen_j])

        obs_vals: dict[str, Any] = {
            "q": q_meas,
            "q_cmd_prev": q_cmd_prev,
            "ee_pos": ee_meas,
            "jacobian": J_est.copy(),
            "joint_mask": probe_mask.copy(),
            "gripper_width": np.array([float(data.qpos[7] + data.qpos[8])]),
            "gripper_cmd_prev": np.array([0.08 if not locked_grip_open else 0.0]),
        }
        if task == "push_box":
            b_true = data.qpos[box_qadr : box_qadr + 3].copy()
            obs_vals["obj_pos"] = b_true + rng.normal(0.0, 0.0015, size=3)
            obs_vals["goal_pos"] = np.asarray(meta["goal_pos"], dtype=np.float64)
            obs_vals["valve_center"] = np.zeros(3)
            obs_vals["valve_handle"] = np.zeros(3)
            obs_vals["valve_angle"] = np.array([0.0])
        else:
            v_ang = float(data.qpos[valve_qadr])
            obs_vals["obj_pos"] = np.zeros(3)
            obs_vals["goal_pos"] = np.zeros(3)
            obs_vals["valve_center"] = np.asarray(meta["valve_center"], dtype=np.float64)
            obs_vals["valve_handle"] = data.site_xpos[valve_site].copy() + rng.normal(0.0, 0.0015, size=3)
            obs_vals["valve_angle"] = np.array([v_ang + float(rng.normal(0.0, 0.004))])

        t0_ns = perf_counter_ns()
        obs = Observation(tick=tick, time_ns=int(t_s * 1e9), values=obs_vals)
        if not probed:
            act = probe_graph.step(obs)
            q_cmd = np.asarray(act.values["q_cmd"], dtype=np.float64).ravel()[:7]
            if act.status == "done":
                probed = True
                J_est = np.asarray(act.values["jacobian"], dtype=np.float64).reshape(3, 7)
                probe_mask = np.asarray(act.values["joint_mask"], dtype=np.float64).ravel()[:7]
        else:
            act = graph.step(obs)
            q_cmd = np.asarray(act.values.get("q_cmd", q_cmd_prev), dtype=np.float64).ravel()[:7]
            if "jacobian" in act.values:
                J_est = np.asarray(act.values["jacobian"], dtype=np.float64).reshape(3, 7)
        step_us_list.append((perf_counter_ns() - t0_ns) / 1000.0)
        q_cmd = np.clip(q_cmd, q_low, q_high)
        q_cmd_prev = q_cmd.copy()

        data.ctrl[0:7] = q_cmd
        data.ctrl[7] = (255.0 if locked_grip_open else 0.0) if grip_locked_cond else 0.0
        if frozen_q_val is not None:
            data.qpos[frozen_j] = frozen_q_val
            data.qvel[frozen_j] = 0.0
            data.ctrl[frozen_j] = frozen_q_val
        if grip_locked_cond:
            data.qpos[7:9] = init_grip_pos
            data.qvel[7:9] = 0.0
        mujoco.mj_step(model, data)
        if frozen_q_val is not None:
            data.qpos[frozen_j] = frozen_q_val
            data.qvel[frozen_j] = 0.0
        if grip_locked_cond:
            data.qpos[7:9] = init_grip_pos
            data.qvel[7:9] = 0.0

        if task == "push_box":
            b_true = data.qpos[box_qadr : box_qadr + 3]
            box_moved_dist = max(box_moved_dist, float(np.linalg.norm(b_true[:2] - np.asarray(meta["start_pos"])[:2])))
            err = float(np.linalg.norm(b_true[:2] - np.asarray(meta["goal_pos"])[:2]))
            if err <= 0.035:
                goal_hold_ticks += 1
            else:
                goal_hold_ticks = 0
        else:
            ang_err = abs(float(data.qpos[valve_qadr]) - float(meta["target_angle_rad"]))
            if ang_err <= np.radians(10.0):
                goal_hold_ticks += 1
            else:
                goal_hold_ticks = 0
        if goal_hold_ticks >= 250:
            break

    timing = step_timing_stats(step_us_list, budget_us=2000.0)
    if task == "push_box":
        b_true = data.qpos[box_qadr : box_qadr + 3]
        final_err = float(np.linalg.norm(b_true[:2] - np.asarray(meta["goal_pos"])[:2]))
        phys_ok = bool(goal_hold_ticks >= 250 and box_moved_dist >= 0.22)
        # Higher is better: 1.0 when err=0, smoothly drops with residual error
        cont_score = float(max(0.0, 1.0 - final_err / 0.30))
        abort_reason = "" if phys_ok else f"final_box_err_{final_err*100:.1f}cm"
    else:
        final_err = abs(float(data.qpos[valve_qadr]) - float(meta["target_angle_rad"]))
        phys_ok = bool(goal_hold_ticks >= 250)
        cont_score = float(max(0.0, 1.0 - final_err / 1.57))
        abort_reason = "" if phys_ok else f"final_valve_err_{np.degrees(final_err):.1f}deg"

    qual_ok = bool(phys_ok and timing["step_us_p95"] < 2000.0 and timing["deadline_miss_rate"] < 0.05)
    case_id = f"{task}:{body_cond}:s{seed}"
    return {
        "case_id": case_id,
        "task": task,
        "body_cond": body_cond,
        "seed": seed,
        "physical_success": phys_ok,
        "qualified_success": qual_ok,
        "final_err": round(final_err, 4),
        "cont_score": round(cont_score, 4),
        "abort_reason": abort_reason,
        "patch_overrun_count": graph.patch_overrun_count,
        **timing,
    }


def _to_traces(rows: list[dict[str, Any]]) -> list[TraceRecord]:
    return [
        TraceRecord(
            case_id=r["case_id"],
            task=r["task"],
            fault_mode=r["body_cond"],
            qualified_success=bool(r["qualified_success"]),
            abort_reason=str(r["abort_reason"]),
            metric=float(r["cont_score"]),
            max_step_us=float(r["step_us_p95"]),
        )
        for r in rows
    ]


def _score_rows(rows: list[dict[str, Any]]) -> tuple[float, float]:
    sr = float(np.mean([1.0 if r["qualified_success"] else 0.0 for r in rows])) if rows else 0.0
    # Composite target score: pass rate dominates + continuous error progress tie-breaks
    comp = sr + 0.15 * (float(np.mean([float(r["cont_score"]) for r in rows])) if rows else 0.0)
    return sr, comp


def _mock_forge_responses(task: str) -> list[str]:
    # Round 1: intentionally aggressive regressing patch (demonstrates Forge N_forgotten rejection!)
    bad = (
        "PARAMS=[1.8, -1.5, 0.9]\n"
        "def patch(x, u, p):\n"
        "    return np.clip(p[0] * x[0] + p[1] * x[1] + p[2] * x[2], -0.15, 0.15)\n"
    )
    if task == "push_box":
        good = (
            "PARAMS=[0.22, 0.16, 0.05]\n"
            "def patch(x, u, p):\n"
            "    return np.clip(p[0] * x[0] - p[1] * x[3], -0.06, 0.06)\n"
        )
    else:
        good = (
            "PARAMS=[0.18, 0.28, 0.10]\n"
            "def patch(x, u, p):\n"
            "    return np.clip(p[0] * np.tanh(2.0 * x[3]) * x[0] + p[1] * x[2], -0.10, 0.10)\n"
        )
    return [bad, good, good]


def run_forge_evolution(
    provider_kind: str,
    model: str | None,
    base_url: str | None,
    *,
    tasks: list[str],
    dev_seeds: list[int],
    holdout_seeds: list[int],
    rounds: int,
    cache_dir: Path | None,
) -> dict[str, Any]:
    reg = default_skill_registry()
    cache = SkillCache()
    forge = Forge(cache, PatchSandbox())

    t_start = monotonic()
    per_task_reports: dict[str, Any] = {}
    all_incumbent_holdout: list[dict[str, Any]] = []
    all_evolved_holdout: list[dict[str, Any]] = []
    total_candidates = 0
    total_promoted = 0
    total_rejected_forgotten = 0
    total_forgotten_cases_blocked = 0
    total_tokens_in = 0
    total_tokens_out = 0

    for task in tasks:
        target_skill = "fist_push_to_goal" if task == "push_box" else "fist_turn_valve"
        card = reg.resolve(target_skill)
        assert card.patch is not None
        slot = card.patch

        # Stage & promote v1 incumbent (identity zero patch)
        incumbent_dev = [_eval_g14_case(task, bc, s) for bc in _BODY_CONDS for s in dev_seeds]
        inc_dev_traces = _to_traces(incumbent_dev)
        inc_dev_sr, inc_dev_comp = _score_rows(incumbent_dev)
        print(
            f"\n[FORGE {task}] Incumbent dev ({len(incumbent_dev)} cases): "
            f"SR={inc_dev_sr*100:.1f}% comp={inc_dev_comp:.4f}",
            flush=True,
        )

        prov = build_provider(
            provider_kind,
            model,
            base_url=base_url,
            mock_responses=_mock_forge_responses(task),
        )
        assert prov is not None

        best_patch_source: str | None = None
        best_patch_params: list[float] | None = None
        best_dev_traces = inc_dev_traces
        best_dev_sr = inc_dev_sr
        best_dev_comp = inc_dev_comp
        best_rev = 1
        history_notes: list[dict[str, Any]] = []
        round_logs: list[dict[str, Any]] = []

        feature_map = ", ".join(f"x[{i}]={name}" for i, name in enumerate(slot.features))
        system = (
            "You are RUA Offline Forge synthesizing a bounded pure-NumPy residual micro-patch "
            "`def patch(x, u, p):` for a 500 Hz zero-URDF blind robotic manipulation skill.\n"
            "EXACT AST SANDBOX GRAMMAR (strictly enforced):\n"
            "- <= 20 LOC, <= 200 AST nodes, NO imports, NO loops, NO division (/), NO power (**), NO eval/exec.\n"
            "- Allowed ops ONLY: +, -, *, unary -, <, <=, >, >=, np.abs, np.minimum, np.maximum, np.clip, np.where, np.tanh.\n"
            "- Single-assignment ONLY: each local variable name may be assigned AT MOST ONCE.\n"
            f"- Valid feature indices ONLY: {feature_map} (do NOT index x[{len(slot.features)}] or higher!).\n"
            f"- Valid parameter indices ONLY: p[0..{len(slot.param_bounds)-1}] with bounds {[list(b) for b in slot.param_bounds]}.\n"
            f"- Output shape matches u (dim={slot.output_dim}), clipped within max_abs={list(slot.max_abs)}.\n"
            "STRICT FORGE GATE: Every previously passing dev case MUST continue to pass (N_forgotten == 0), "
            "or Forge will reject your candidate! Keep residuals clean, modest, and well-damped.\n"
            "Output ONLY a ```python ... ``` block containing `PARAMS=[p0, p1, p2]` and `def patch(x, u, p):`."
        )

        for r_idx in range(1, rounds + 1):
            total_candidates += 1
            clusters = forge.cluster_failures(best_dev_traces)
            prompt = json.dumps(
                {
                    "task": task,
                    "target_skill": target_skill,
                    "patch_slot": {
                        "name": slot.name,
                        "features": list(slot.features),
                        "target": slot.target,
                        "max_abs": list(slot.max_abs),
                        "max_rate": list(slot.max_rate),
                        "param_bounds": [list(b) for b in slot.param_bounds],
                    },
                    "incumbent_dev_sr": round(best_dev_sr, 4),
                    "incumbent_dev_comp": round(best_dev_comp, 4),
                    "failure_clusters": [
                        {"key": list(c.key), "count": c.count, "mean_score": round(c.mean_metric, 4), "cases": list(c.case_ids)}
                        for c in clusters
                    ],
                    "prior_rounds": history_notes[-3:],
                    "instruction": (
                        "Propose a clean, conservative residual micro-patch that improves failed dev cases "
                        "WITHOUT breaking ANY passing dev case (N_forgotten == 0)."
                    ),
                },
                indent=2,
            )

            t_llm = monotonic()
            try:
                resp = prov.generate(prompt, system=system, timeout_s=60.0)
                llm_s = monotonic() - t_llm
                total_tokens_in += int(resp.tokens.get("input", 0) or resp.tokens.get("prompt_tokens", 0))
                total_tokens_out += int(resp.tokens.get("output", 0) or resp.tokens.get("completion_tokens", 0))
                src, patch_params = extract_patch_source(resp.text)
            except Exception as exc:
                entry = {"round": r_idx, "promoted": False, "reason": f"llm_or_extract_error:{exc}"}
                round_logs.append(entry)
                history_notes.append(entry)
                print(f"  [Round {r_idx}] REJECTED extract error: {exc}", flush=True)
                continue

            # Validate AST before running MuJoCo
            try:
                sandbox = PatchSandbox()
                sandbox.validate(src, slot)
            except PatchError as exc:
                entry = {"round": r_idx, "promoted": False, "reason": f"ast_rejected:{exc}", "source": src}
                round_logs.append(entry)
                history_notes.append({"round": r_idx, "promoted": False, "reason": entry["reason"]})
                print(f"  [Round {r_idx}] REJECTED AST: {exc}", flush=True)
                continue

            # Run real 500 Hz MuJoCo dev suite
            cand_dev = [
                _eval_g14_case(
                    task,
                    bc,
                    s,
                    patch_skill=target_skill,
                    patch_source=src,
                    patch_params=patch_params,
                )
                for bc in _BODY_CONDS
                for s in dev_seeds
            ]
            cand_traces = _to_traces(cand_dev)
            cand_sr, cand_comp = _score_rows(cand_dev)

            cand = Candidate(
                name=f"{target_skill}.{slot.name}",
                revision=best_rev + 1,
                source=src,
                card_payload=card.to_compact_dict(),
                kind="patch",
                slot=slot,
            )
            outcome = forge.gate_and_promote(
                cand,
                incumbent_regression=best_dev_traces,
                candidate_regression=cand_traces,
                incumbent_target_score=best_dev_comp,
                candidate_target_score=cand_comp,
                suite_name=f"g14_{task}_dev_regression",
            )

            # Enforce strictly non-trivial progress if SR equal & score delta <= 1e-4
            accepted = outcome.promoted and (cand_comp > best_dev_comp + 1e-4)
            if outcome.promoted and not accepted:
                reason = "no_strict_improvement_over_incumbent"
                if len(cache.history()) >= 2:
                    cache.rollback(cache.history()[-2])
            else:
                reason = outcome.reason

            if outcome.forgotten_cases > 0:
                total_rejected_forgotten += 1
                total_forgotten_cases_blocked += outcome.forgotten_cases

            entry = {
                "round": r_idx,
                "llm_s": round(llm_s, 2),
                "cand_dev_sr": round(cand_sr, 4),
                "cand_dev_comp": round(cand_comp, 4),
                "delta_comp": round(cand_comp - best_dev_comp, 4),
                "forgotten_cases": outcome.forgotten_cases,
                "forgotten_ids": list(outcome.forgotten_ids),
                "max_step_us": round(outcome.max_step_us, 2),
                "promoted": accepted,
                "digest": outcome.digest[:16],
                "reason": reason,
                "params": patch_params,
                "source": src,
            }
            round_logs.append(entry)
            history_notes.append(
                {
                    "round": r_idx,
                    "cand_dev_sr": entry["cand_dev_sr"],
                    "delta_comp": entry["delta_comp"],
                    "forgotten_cases": entry["forgotten_cases"],
                    "forgotten_ids": entry["forgotten_ids"],
                    "promoted": accepted,
                    "reason": reason,
                }
            )
            print(
                f"  [Round {r_idx}] dev_SR={cand_sr*100:.1f}% (delta={cand_comp-best_dev_comp:+.4f}) "
                f"N_forgotten={outcome.forgotten_cases} promoted={int(accepted)} ({reason})",
                flush=True,
            )

            if accepted:
                total_promoted += 1
                best_patch_source = src
                best_patch_params = patch_params
                best_dev_traces = cand_traces
                best_dev_sr = cand_sr
                best_dev_comp = cand_comp
                best_rev += 1

        # Sealed Holdout verification (NEVER seen by Forge or LLM!)
        inc_hold = [_eval_g14_case(task, bc, s) for bc in _BODY_CONDS for s in holdout_seeds]
        evo_hold = (
            [
                _eval_g14_case(
                    task,
                    bc,
                    s,
                    patch_skill=target_skill,
                    patch_source=best_patch_source,
                    patch_params=best_patch_params,
                )
                for bc in _BODY_CONDS
                for s in holdout_seeds
            ]
            if best_patch_source is not None
            else inc_hold
        )
        all_incumbent_holdout.extend(inc_hold)
        all_evolved_holdout.extend(evo_hold)
        hold_n_forg, hold_forg_ids = count_forgotten(_to_traces(inc_hold), _to_traces(evo_hold))
        inc_h_sr, inc_h_comp = _score_rows(inc_hold)
        evo_h_sr, evo_h_comp = _score_rows(evo_hold)
        print(
            f"[FORGE {task} SEALED HOLDOUT] Incumbent={inc_h_sr*100:.1f}% -> Forge={evo_h_sr*100:.1f}% "
            f"(comp {inc_h_comp:.4f} -> {evo_h_comp:.4f}, holdout_N_forgotten={hold_n_forg})",
            flush=True,
        )

        per_task_reports[task] = {
            "target_skill": target_skill,
            "incumbent_dev_sr": round(inc_dev_sr, 4),
            "evolved_dev_sr": round(best_dev_sr, 4),
            "incumbent_dev_comp": round(inc_dev_comp, 4),
            "evolved_dev_comp": round(best_dev_comp, 4),
            "promoted_patch_source": best_patch_source,
            "rounds": round_logs,
            "incumbent_holdout_sr": round(inc_h_sr, 4),
            "evolved_holdout_sr": round(evo_h_sr, 4),
            "incumbent_holdout_comp": round(inc_h_comp, 4),
            "evolved_holdout_comp": round(evo_h_comp, 4),
            "holdout_forgotten_cases": hold_n_forg,
            "holdout_forgotten_ids": list(hold_forg_ids),
            "incumbent_holdout_trials": inc_hold,
            "evolved_holdout_trials": evo_hold,
        }

    if cache_dir is not None:
        cache.save_dir(cache_dir)

    inc_tot_sr, inc_tot_comp = _score_rows(all_incumbent_holdout)
    evo_tot_sr, evo_tot_comp = _score_rows(all_evolved_holdout)
    tot_hold_forg, tot_hold_forg_ids = count_forgotten(
        _to_traces(all_incumbent_holdout), _to_traces(all_evolved_holdout)
    )
    cur_ref = cache.current_ref()

    studio_trials = [
        {**r, "benchmark": "G14_offline_forge_evolution", "condition": f"{r['task']}__{r['body_cond']}", "paradigm": "incumbent_tier1"}
        for r in all_incumbent_holdout
    ] + [
        {**r, "benchmark": "G14_offline_forge_evolution", "condition": f"{r['task']}__{r['body_cond']}", "paradigm": "forge_evolved_v2"}
        for r in all_evolved_holdout
    ]

    return {
        "benchmark": "G14_offline_forge_evolution",
        "paradigm": "offline_forge",
        "provider": provider_kind,
        "model": model or provider_kind,
        "dev_seeds": dev_seeds,
        "holdout_seeds": holdout_seeds,
        "rounds_per_task": rounds,
        "summary": {
            "candidates_evaluated": total_candidates,
            "candidates_promoted": total_promoted,
            "regressing_candidates_blocked": total_rejected_forgotten,
            "total_forgotten_cases_blocked": total_forgotten_cases_blocked,
            "incumbent_holdout_sr": round(inc_tot_sr, 4),
            "forge_evolved_holdout_sr": round(evo_tot_sr, 4),
            "holdout_sr_delta": round(evo_tot_sr - inc_tot_sr, 4),
            "incumbent_holdout_comp": round(inc_tot_comp, 4),
            "forge_evolved_holdout_comp": round(evo_tot_comp, 4),
            "holdout_forgotten_cases": tot_hold_forg,
            "holdout_forgotten_ids": list(tot_hold_forg_ids),
            "skill_cache_ref_id": cur_ref.ref_id,
            "skill_cache_version": cur_ref.version,
            "skill_cache_entries": dict(cur_ref.entries),
            "tokens_in": total_tokens_in,
            "tokens_out": total_tokens_out,
            "elapsed_s": round(monotonic() - t_start, 2),
        },
        "tasks": per_task_reports,
        "trials": studio_trials,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Live 500 Hz Offline Forge Evolution Benchmark (N_forgotten == 0)")
    p.add_argument("--provider", default="mock")
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--tasks", nargs="+", default=["push_box", "turn_valve"])
    p.add_argument("--dev-seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--holdout-seeds", type=int, nargs="+", default=[800, 801, 802, 803, 804])
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--receipt", type=Path, default=None)
    args = p.parse_args(argv)

    payload = run_forge_evolution(
        args.provider,
        args.model,
        args.base_url,
        tasks=args.tasks,
        dev_seeds=args.dev_seeds,
        holdout_seeds=args.holdout_seeds,
        rounds=args.rounds,
        cache_dir=args.cache_dir,
    )
    print("\n=== OFFLINE FORGE SUMMARY ===")
    print(json.dumps(payload["summary"], indent=2))
    if args.receipt:
        write_v20_receipt(args.receipt, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
