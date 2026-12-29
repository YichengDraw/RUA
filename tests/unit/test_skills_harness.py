"""Comprehensive unit tests for RUA v2.0.0 S0 Atomic Skills & Two-Tier Physical Harness.

Covers:
  - SkillCard / SkillRegistry / 5 combinators (pipe, seq, par, select, recover)
  - PatchSandbox AST whitelist, non-eval/exec IR compilation, abs/rate clamping, <500us budget
  - Dispatcher async Tier 1 & Tier 2 swapping, compiler-feedback retry, stale rejection, attribution
  - SkillCache content-addressing, disk round-trip, rollback, and Forge N_forgotten == 0 gate
  - Pure-NumPy physics verification for G12 (dexterous), G13 (dynamic), G14 (faults), G15 (aerial)
"""

from __future__ import annotations

import time
import numpy as np
import pytest

import rua
from rua.harness import (
    Candidate,
    Dispatcher,
    Forge,
    PatchError,
    PatchSandbox,
    TraceRecord,
    count_forgotten,
    extract_json_plan,
    extract_patch_source,
)
from rua.providers.base import PlanResponse, Provider
from rua.providers.mock import MockProvider
from rua.skills import (
    Observation,
    PatchSlot,
    PlanValidationError,
    PromotionError,
    SkillArtifact,
    SkillCache,
    ValidationEvidence,
    default_skill_registry,
    skill_byte_summary,
    solve_dare_pure_numpy,
)


class _DelayedProvider(Provider):
    """Deterministic delayed provider to test non-blocking 500 Hz execution."""

    def __init__(self, responses: list[str], delay_s: float = 0.04) -> None:
        self._responses = list(responses)
        self._delay_s = delay_s
        self.calls = 0

    def generate(self, prompt: str, *, images=(), system=None, timeout_s: float = 120.0) -> PlanResponse:
        time.sleep(self._delay_s)
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return PlanResponse(
            text=self._responses[idx],
            provider="delayed_test",
            model="test-delay",
            ttft_s=self._delay_s * 0.5,
            stream_s=self._delay_s * 0.5,
            request_to_done_s=self._delay_s,
            tokens={"input": 120, "output": 45},
        )


def test_version_and_public_exports():
    assert rua.__version__ == "2.0.0"
    reg = rua.default_skill_registry()
    cards = reg.list_cards()
    assert len(cards) >= 20
    summary = skill_byte_summary(reg)
    assert all(0 < b < 2_000 for b in summary.values())


def test_registry_search_deterministic_and_capability_filtered():
    reg = default_skill_registry()
    res1 = reg.search("blind jacobian fault push valve", {"features": ["arm_joints", "ee_pose_sensor"]}, limit=6)
    res2 = reg.search("blind jacobian fault push valve", {"features": ["arm_joints", "ee_pose_sensor"]}, limit=6)
    assert [c.name for c in res1] == [c.name for c in res2]
    names = {c.name for c in res1}
    assert "probe_kinematics_blind" in names or "detect_fault_and_mask" in names


def test_combinators_pipe_seq_par_select_recover():
    reg = default_skill_registry()
    # 1. pipe + select
    plan = [
        "pipe",
        ["call", "detect_fault_and_mask", {}],
        [
            "select",
            "gripper_locked",
            ["call", "fist_push_to_goal", {"max_speed": 0.35}],
            ["call", "fist_turn_valve", {"max_speed": 0.30}],
        ],
        ["call", "reduced_dof_solve", {}],
    ]
    g = reg.bind(plan, {"arm_dof": 7})
    obs = Observation(
        tick=1,
        time_ns=2_000_000,
        values={
            "q": np.zeros(7),
            "q_cmd_prev": np.zeros(7),
            "jacobian": np.hstack([np.eye(3), np.zeros((3, 4))]),
            "ee_pos": np.array([0.3, 0.0, 0.05]),
            "obj_pos": np.array([0.4, 0.0, 0.05]),
            "goal_pos": np.array([0.65, 0.0, 0.05]),
            "valve_center": np.array([0.5, 0.0, 0.1]),
            "valve_handle": np.array([0.6, 0.0, 0.1]),
            "valve_angle": np.array([0.0]),
            "gripper_width": np.array([0.0]),
            "gripper_cmd_prev": np.array([0.08]),
        },
    )
    act = g.step(obs)
    assert "q_cmd" in act.values
    assert act.values["q_cmd"].shape == (7,)
    assert g.reuse_rate == 1.0

    # 2. par actuator resource conflict must be rejected
    bad_par = [
        "par",
        ["call", "reduced_dof_solve", {}],
        ["call", "probe_kinematics_blind", {}],
    ]
    with pytest.raises(PlanValidationError, match="resource conflict"):
        reg.bind(bad_par, {"arm_dof": 7})

    # 3. Max node limit (>8) rejected
    too_big = ["pipe"] + [["call", "detect_fault_and_mask", {}] for _ in range(9)]
    with pytest.raises(PlanValidationError, match="limit 8"):
        reg.bind(too_big)


def test_patch_sandbox_valid_compilation_bounds_and_speed():
    slot = PatchSlot(
        name="test_slot",
        features=("err", "vel", "wind"),
        target="u",
        max_abs=(0.5, 0.5, 0.5),
        max_rate=(25.0, 25.0, 25.0),
        param_bounds=((0.0, 2.0), (0.0, 2.0), (0.0, 1.0)),
    )
    src = """def patch(x, u, p):
    gain = p[0] * x[0] - p[1] * x[1]
    boost = np.where(np.abs(x[2]) > 0.5, p[2] * np.tanh(x[2]), 0.0)
    return np.clip(gain + boost, -0.45, 0.45)
"""
    sb = PatchSandbox()
    ir = sb.validate(src, slot)
    assert ir.loc <= 40
    assert ir.byte_size < 2_000
    assert ir.op_count <= 64

    bound = sb.bind(ir, slot)
    val = sb.dry_run(bound, timed_runs=128)
    assert val.ok, val.reason
    assert val.p95_us < 500.0

    # Verify trusted max_abs and max_rate clamps
    bound.reset()
    out1 = np.zeros(3)
    out2 = np.zeros(3)
    x_big = np.array([[10.0, 10.0, 10.0], [0.0, 0.0, 0.0], [10.0, 10.0, 10.0]])
    x_neg = -x_big
    u = np.zeros(3)
    p = np.array([1.0, 0.5, 0.5])
    bound.step(x_big, u, p, out1, dt_s=0.002)
    assert np.all(out1 <= 0.5 + 1e-12)
    bound.step(x_neg, u, p, out2, dt_s=0.002)
    # Slew rate limited to max_rate * dt = 25 * 0.002 = 0.05 per tick
    assert np.allclose(out1 - out2, 0.05, atol=1e-9)


@pytest.mark.parametrize(
    "bad_source",
    [
        "import os\ndef patch(x, u, p):\n    return u\n",
        "def patch(x, u, p):\n    for i in range(3):\n        pass\n    return u\n",
        "def patch(x, u, p):\n    return eval('u')\n",
        "def patch(x, u, p):\n    return x[0] / p[0]\n",
        "def patch(x, u, p):\n    return x[-1]\n",
        "def patch(x, u, p):\n    return x[9]\n",
        "def patch(x, u, p):\n    a = x[0]\n    a = x[1]\n    return a\n",
        "def patch(x, u, p):\n    return np.sin(x[0])\n",
        "def wrong_name(x, u, p):\n    return u\n",
        "def patch(x, u, p):\n" + "    # pad\n" * 42 + "    return u\n",
    ],
)
def test_patch_sandbox_rejects_all_unsafe_constructs(bad_source: str):
    slot = PatchSlot("s", ("f0", "f1"), "u", (1.0, 1.0), (10.0, 10.0))
    sb = PatchSandbox()
    with pytest.raises(PatchError):
        sb.validate(bad_source, slot)


def test_dispatcher_async_tier1_tier2_retry_and_stale_rejection():
    reg = default_skill_registry()
    base_plan = ["pipe", ["call", "detect_fault_and_mask", {}], ["call", "fist_push_to_goal", {}]]
    graph = reg.bind(base_plan, {"arm_dof": 7})

    # Tier 1 with 1-retry compiler feedback (first bad skill name, second valid)
    prov1 = _DelayedProvider(
        [
            '["pipe", ["call", "nonexistent_skill", {}]]',
            '["pipe", ["call", "detect_fault_and_mask", {}], ["call", "fist_push_to_goal", {"max_speed": 0.5}]]',
        ],
        delay_s=0.02,
    )
    disp = Dispatcher(reg, prov1, max_retries=1)
    assert disp.request_tier1("push cube with locked gripper", {"arm_dof": 7})

    # While LLM thinks in background, S0 graph executes continuously at 500 Hz!
    ticks_during_wait = 0
    obs = Observation(
        tick=0,
        time_ns=0,
        values={
            "q": np.zeros(7),
            "q_cmd_prev": np.zeros(7),
            "ee_pos": np.array([0.2, 0.0, 0.05]),
            "obj_pos": np.array([0.35, 0.0, 0.05]),
            "goal_pos": np.array([0.65, 0.0, 0.05]),
        },
    )
    t_end = time.monotonic() + 2.0
    while time.monotonic() < t_end:
        graph.step(obs)
        ticks_during_wait += 1
        new_g = disp.commit(graph, ticks_during_wait)
        if new_g is not graph:
            graph = new_g
            graph.step(obs)
            disp.record_action_executed()
            break
        time.sleep(0.002)

    assert ticks_during_wait >= 5
    assert disp.metrics.proposals_committed == 1
    assert disp.metrics.llm_calls == 2  # failed once + repaired once
    assert disp.metrics.model_activated is True
    assert disp.metrics.request_to_ready_s is not None
    assert disp.metrics.request_to_action_s is not None
    assert disp.metrics.request_to_action_s >= disp.metrics.request_to_ready_s
    disp.close()

    # Tier 2 micro-patch + stale capability rejection check
    patch_src = "PARAMS=[0.5, 0.2, 0.2]\ndef patch(x, u, p):\n    return np.clip(p[0] * x[0], -0.2, 0.2)\n"
    prov2 = _DelayedProvider([patch_src], delay_s=0.05)
    disp2 = Dispatcher(reg, prov2)
    assert disp2.request_tier2("boost push", "fist_push_to_goal")
    disp2.bump_capability_version()  # capability changed mid-flight -> must reject stale!
    time.sleep(0.12)
    assert disp2.poll() is None
    assert disp2.metrics.proposals_rejected_stale == 1
    assert disp2.metrics.model_activated is False

    # Now fresh Tier 2 request commits cleanly and executes patch
    assert disp2.request_tier2("boost push", "fist_push_to_goal")
    time.sleep(0.12)
    graph = disp2.commit(graph, 100)
    assert disp2.metrics.proposals_committed == 1
    assert disp2.metrics.tier_used == 2
    graph.step(obs)
    disp2.record_action_executed()
    assert disp2.metrics.model_activated is True
    assert graph.patched_reuse_execs >= 1
    disp2.close()


def test_skill_cache_and_forge_zero_forgetting_gate(tmp_path):
    cache = SkillCache()
    ref0 = cache.current_ref()
    slot = PatchSlot("slot_a", ("e", "v"), "u", (0.5, 0.5), (10.0, 10.0))
    forge = Forge(cache)

    incumbent = [
        TraceRecord("c1", "g14", "blind", True, max_step_us=120.0),
        TraceRecord("c2", "g14", "locked", True, max_step_us=130.0),
        TraceRecord("c3", "g14", "dual", False, abort_reason="stalled", max_step_us=140.0),
    ]
    clusters = forge.cluster_failures(incumbent)
    assert len(clusters) == 1 and clusters[0].key == ("g14", "dual", "stalled")

    cand_good = Candidate(
        name="fist_push_to_goal",
        revision=2,
        source="def patch(x, u, p):\n    return np.clip(0.3 * x[0], -0.3, 0.3)\n",
        card_payload={"name": "fist_push_to_goal", "rev": 2},
        kind="patch",
        slot=slot,
    )

    # 1. Candidate that fixes c3 but forgets c1 MUST BE REJECTED (N_forgotten == 1)
    regressed = [
        TraceRecord("c1", "g14", "blind", False, max_step_us=120.0),
        TraceRecord("c2", "g14", "locked", True, max_step_us=130.0),
        TraceRecord("c3", "g14", "dual", True, max_step_us=140.0),
    ]
    out_rej = forge.gate_and_promote(
        cand_good,
        incumbent_regression=incumbent,
        candidate_regression=regressed,
        incumbent_target_score=0.66,
        candidate_target_score=0.67,
    )
    assert out_rej.promoted is False
    assert out_rej.forgotten_cases == 1
    assert out_rej.forgotten_ids == ("c1",)

    # 2. Candidate with N_forgotten == 0 promotes cleanly, persists, and rolls back
    improved = [
        TraceRecord("c1", "g14", "blind", True, max_step_us=115.0),
        TraceRecord("c2", "g14", "locked", True, max_step_us=120.0),
        TraceRecord("c3", "g14", "dual", True, max_step_us=125.0),
    ]
    out_ok = forge.gate_and_promote(
        cand_good,
        incumbent_regression=incumbent,
        candidate_regression=improved,
        incumbent_target_score=0.66,
        candidate_target_score=1.0,
    )
    assert out_ok.promoted is True
    assert out_ok.forgotten_cases == 0
    assert cache.get_stable("fist_push_to_goal") is not None

    cache.save_dir(tmp_path / "cache")
    reloaded = SkillCache.load_dir(tmp_path / "cache")
    assert reloaded.get_stable("fist_push_to_goal").digest == out_ok.digest

    cache.rollback(ref0)
    assert cache.get_stable("fist_push_to_goal") is None


def test_g14_blind_jacobian_and_fault_masking_pure_numpy():
    reg = default_skill_registry()
    # Linear synthetic 4-DoF robot with joint 2 frozen!
    J_true = np.array(
        [
            [0.35, -0.10, 0.25, 0.15],
            [0.10, 0.40, -0.15, 0.20],
            [0.05, 0.08, 0.30, -0.35],
        ],
        dtype=np.float64,
    )
    q = np.zeros(4)
    g_probe = reg.bind(["call", "probe_kinematics_blind", {"settle_ticks": 6}], {"arm_dof": 4})
    J_est = None
    mask = None
    for t in range(120):
        ee = J_true @ q
        act = g_probe.step(Observation(t, t * 2_000_000, {"q": q, "ee_pos": ee}))
        q_cmd = act.values["q_cmd"]
        # Joint 2 is frozen at 0!
        q_next = q_cmd.copy()
        q_next[2] = 0.0
        q = q_next
        if act.status == "done":
            J_est = act.values["jacobian"]
            mask = act.values["joint_mask"]
            break
    assert J_est is not None and mask is not None
    assert mask[2] == 0.0
    assert np.all(mask[[0, 1, 3]] == 1.0)
    assert np.allclose(J_est[:, [0, 1, 3]], J_true[:, [0, 1, 3]], atol=1e-2)


def test_g13_pure_numpy_dare_lqr_stabilizes_inverted_pole():
    reg = default_skill_registry()
    g = reg.bind(
        ["pipe", ["call", "slalom_carry_profile", {}], ["call", "upright_balance_lqr", {}]],
        {"tray_balance": True},
    )
    # Simulate 2D cart-pole under 500 Hz LQR across the full 3.6 s slalom!
    dt = 0.002
    ell = 0.24
    p = np.array([-0.35, 0.0, 0.48])
    v = np.zeros(3)
    th = np.array([0.04, -0.03])  # initial tilt disturbance (~2.8 deg)
    om = np.zeros(2)
    max_tilt = 0.0
    tilts = []
    for k in range(2200):
        t_s = k * dt
        act = g.step(
            Observation(
                k,
                int(t_s * 1e9),
                {
                    "sim_time_s": np.array([t_s]),
                    "tray_pos": p,
                    "tray_vel": v,
                    "pole_tilt_xy": th,
                    "pole_omega_xy": om,
                },
            )
        )
        a_cmd = act.values["tray_acc_cmd"]
        # Exact inverted pendulum dynamics
        th_dd = (9.81 * th - a_cmd[:2]) / ell
        om = om + th_dd * dt
        th = th + om * dt
        v = v + a_cmd * dt
        p = p + v * dt
        tmag = float(np.linalg.norm(th))
        tilts.append(tmag)
        max_tilt = max(max_tilt, tmag)
    rms_tilt = float(np.sqrt(np.mean(np.square(tilts))))
    assert np.degrees(max_tilt) < 16.0
    assert np.degrees(rms_tilt) < 7.0
    assert abs(p[0] - 0.35) < 0.05


def test_g15_se3_wind_observer_and_rotor_mixer_exact():
    reg = default_skill_registry()
    g = reg.bind(
        [
            "pipe",
            ["call", "estimate_body_motion", {}],
            ["call", "wind_observer_ff", {}],
            ["call", "se3_attitude_wind_hold", {}],
            ["call", "rotor_allocate", {}],
        ],
        {"quadrotor_sensors": True, "quadrotor_actuators": True},
    )
    # Verify exact Skydio X2 hover allocation (m=1.325 -> T=12.99825 -> 3.2495625 per rotor)
    obs = Observation(
        tick=0,
        time_ns=0,
        values={
            "pos_meas": np.array([0.0, 0.0, 1.0]),
            "vel_meas": np.zeros(3),
            "quat_meas": np.array([1.0, 0.0, 0.0, 0.0]),
            "gyro_meas": np.zeros(3),
            "acc_meas": np.array([0.0, 0.0, 9.81]),
            "pos_ref": np.array([0.0, 0.0, 1.0]),
            "vel_ref": np.zeros(3),
            "acc_ref": np.zeros(3),
            "last_thrust_n": np.array([1.325 * 9.81]),
        },
    )
    act = g.step(obs)
    rotors = act.values["rotor_ctrl"]
    assert rotors.shape == (4,)
    assert np.allclose(rotors, 1.325 * 9.81 / 4.0, atol=1e-4)


def test_g12_dexterous_shadow_and_allegro_fault_masking():
    reg = default_skill_registry()
    plan = [
        "pipe",
        ["call", "estimate_digit_contacts", {}],
        ["call", "fault_mask_digits", {"window_ticks": 6}],
        ["call", "palm_catch_cradle", {}],
        ["call", "finger_gait_rotate", {}],
        ["call", "masked_digit_drive", {}],
    ]
    g_shadow = reg.bind(plan, {"hand_type": "shadow"})
    q = np.zeros(20)
    q_cmd_prev = np.zeros(20)
    gids = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4])
    # Simulate finger 1 (FF) and finger 3 (RF) locked at 0 while commanded to 0.6 rad
    q_cmd_prev[[7, 8, 9, 13, 14, 15]] = 0.6
    mask_final = None
    ctrl_final = None
    for t in range(20):
        act = g_shadow.step(
            Observation(
                t,
                t * 2_000_000,
                {
                    "q": q,
                    "q_cmd_prev": q_cmd_prev,
                    "digit_group_ids": gids,
                    "digit_loads": np.array([0.5, 0.0, 0.5, 0.0, 0.5]),
                    "obj_pos_meas": np.array([0.3, 0.0, 0.1]),
                    "palm_pos": np.array([0.3, 0.0, 0.07]),
                    "obj_yaw_meas": np.array([0.0]),
                    "target_yaw": np.array([0.7854]),
                },
            )
        )
        mask_final = act.values["digit_mask"]
        ctrl_final = act.values["hand_ctrl"]
    assert mask_final is not None and ctrl_final is not None
    assert mask_final[1] == 0.0 and mask_final[3] == 0.0
    assert mask_final[0] == 1.0 and mask_final[2] == 1.0 and mask_final[4] == 1.0
    assert ctrl_final.shape == (20,)
    assert np.all(ctrl_final[7:10] == 0.0) and np.all(ctrl_final[13:16] == 0.0)


def test_typed_dataflow_validation_and_param_type_repair():
    reg = default_skill_registry()
    # Compact dict exposes typed inputs and outputs
    card_dict = reg.resolve("wind_observer_ff").to_compact_dict()
    assert "acc_world_est" in card_dict["inputs"]
    assert "wind_accel_est" in card_dict["outputs"]

    # search() strictly filters out incompatible species when features are provided
    cards = reg.search("quadrotor storm gates", {"features": ["quadrotor_sensors", "quadrotor_actuators"]}, limit=8)
    assert all(set(c.requires).issubset({"quadrotor_sensors", "quadrotor_actuators"}) for c in cards)

    # par() rejects producer -> consumer dataflow dependency
    with pytest.raises(PlanValidationError, match="dataflow dependency"):
        reg.bind(
            ["par", ["call", "estimate_body_motion", {}], ["call", "wind_observer_ff", {}]],
            {"features": ["quadrotor_sensors", "quadrotor_actuators"]},
        )

    # pipe() rejects consumer placed before producer
    with pytest.raises(PlanValidationError, match="consumer before producer"):
        reg.bind(
            ["pipe", ["call", "wind_observer_ff", {}], ["call", "estimate_body_motion", {}]],
            {"features": ["quadrotor_sensors", "quadrotor_actuators"]},
        )

    # bind() rejects plans missing required_outputs
    with pytest.raises(PlanValidationError, match="required control output"):
        reg.bind(
            ["pipe", ["call", "estimate_body_motion", {}]],
            {"features": ["quadrotor_sensors", "quadrotor_actuators"], "required_outputs": ["rotor_ctrl"]},
        )

    # Non-scalar param (list/bool) triggers compiler feedback and repairs on retry 1!
    bad_plan = '["pipe", ["call", "slalom_carry_profile", {"slalom_s": [2.4]}], ["call", "upright_balance_lqr", {}]]'
    good_plan = '["pipe", ["call", "slalom_carry_profile", {"slalom_s": 2.4}], ["call", "upright_balance_lqr", {}]]'
    disp = Dispatcher(reg, MockProvider([bad_plan, good_plan]), max_retries=1)
    caps = {"features": ["tray_balance"], "required_outputs": ["tray_acc_cmd"]}
    base = reg.bind(["pipe", ["call", "slalom_carry_profile", {}], ["call", "upright_balance_lqr", {}]], caps)
    disp.request_tier1("balance pole", caps)
    repaired = disp.wait_and_commit(base, tick=0)
    assert disp.metrics.proposals_committed == 1
    assert disp.metrics.llm_calls == 2
    assert disp.metrics.last_plan is not None
    assert disp.find_patchable_skill(repaired, preferred="upright_balance_lqr") == "upright_balance_lqr"
    disp.close()


def test_causal_phase_fence_human_takeover_and_watcher():
    reg = default_skill_registry()
    caps = {"features": ["tray_balance"]}
    base = reg.bind(["pipe", ["call", "slalom_carry_profile", {}], ["call", "upright_balance_lqr", {}]], caps)
    plan = '["pipe", ["call", "slalom_carry_profile", {"y_amp_m": 0.08}], ["call", "upright_balance_lqr", {}]]'

    # 1. Watcher triggers phase_fence bump while Tier 1 proposal is in flight -> rejected as stale
    disp = Dispatcher(reg, MockProvider([plan, plan]), watcher=lambda obs, act: "phase_advanced")
    disp.request_tier1("balance", caps)
    assert disp.observe_watcher({}, {}) == "phase_advanced"
    out = disp.wait_and_commit(base, tick=1)
    assert out is base
    assert disp.metrics.proposals_rejected_stale == 1
    assert disp.metrics.proposals_committed == 0

    # 2. Human takeover blocks both dispatch and commit under the same causal fence
    disp.set_human_takeover(True)
    assert disp.request_tier1("balance", caps) is False
    disp.set_human_takeover(False)
    assert disp.request_tier1("balance", caps) is True
    out2 = disp.wait_and_commit(base, tick=2)
    assert out2 is not base and disp.metrics.proposals_committed == 1
    disp.close()


def test_trajectory_flywheel_exports_masked_sft_and_dpo_pairs(tmp_path):
    import hashlib
    import json
    from pathlib import Path
    from rua.harness import export_flywheel_jsonl

    def _seal(name: str, payload: dict) -> Path:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        rec = {**payload, "receipt_sha256": hashlib.sha256(raw).hexdigest()}
        p = tmp_path / name
        p.write_text(json.dumps(rec), encoding="utf-8")
        return p

    p_win = _seal(
        "g15_rua.json",
        {
            "benchmark": "G15_aerial_quadrotor",
            "paradigm": "rua_v2",
            "model": "qwen3.8-flash",
            "trials": [
                {
                    "condition": "storm_gates__storm",
                    "seed": 800,
                    "paradigm": "rua_v2",
                    "qualified_success": True,
                    "physical_success": True,
                    "delta_loc": 4,
                    "step_us_p95": 310.0,
                    "fault_detection_ms": 140.0,
                    "source": "# Tier 1\n[\"pipe\", [\"call\", \"wind_observer_ff\", {}]]",
                }
            ],
        },
    )
    p_lose = _seal(
        "g15_scratch.json",
        {
            "benchmark": "G15_aerial_quadrotor",
            "paradigm": "scratch_llm",
            "model": "qwen3.8-flash",
            "trials": [
                {
                    "condition": "storm_gates__storm",
                    "seed": 800,
                    "paradigm": "scratch_llm",
                    "qualified_success": False,
                    "physical_success": False,
                    "delta_loc": 120,
                    "step_us_p95": 45.0,
                    "source": "def step(obs, state):\n    return np.zeros(4)",
                }
            ],
        },
    )
    out_jsonl = tmp_path / "flywheel.jsonl"
    stats = export_flywheel_jsonl([p_win, p_lose], out_jsonl)
    assert stats["files_verified"] == 2
    assert stats["sft_records"] == 2
    assert stats["dpo_pairs"] == 1
    rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines()]
    dpo = [r for r in rows if r["record_type"] == "dpo_pair"][0]
    assert dpo["advantage"] == 1.0
    assert dpo["masked_prompt"]["mask_intermediate_repairs"] is True
    assert dpo["rejected_paradigm"] == "scratch_llm"
    assert str(tmp_path) not in out_jsonl.read_text(encoding="utf-8")


def test_g16_quadruped_analytical_ik_fault_detection_and_rap():
    from rua.hal import BUILTIN_SPECIES_DESCRIPTORS

    reg = default_skill_registry()
    assert len(reg.list_cards()) == 28
    assert set(BUILTIN_SPECIES_DESCRIPTORS) >= {
        "shadow_hand",
        "allegro_hand",
        "ballistic_dual_arm",
        "blind_franka_panda",
        "skydio_x2",
        "unitree_go2",
    }

    caps = BUILTIN_SPECIES_DESCRIPTORS["unitree_go2"].to_capabilities()
    plan = [
        "pipe",
        ["call", "estimate_base_attitude", {}],
        ["call", "detect_leg_fault", {"warmup_ticks": 40.0, "confirm_ticks": 8.0}],
        ["call", "trot_gait_phase", {}],
        ["call", "body_balance_posture", {}],
        ["call", "quadruped_leg_ik", {}],
    ]
    g = reg.bind(plan, caps)
    q_home = np.array([0.0, 0.9, -1.8] * 4, dtype=np.float64)
    q_cmd_prev = q_home.copy()
    detected_mask = None
    for t in range(80):
        q_now = q_cmd_prev.copy()
        if t >= 45:
            # Lock FR leg (indices 3..5) at home while commanded elsewhere!
            q_now[3:6] = np.array([0.0, 0.4, -1.1])
        act = g.step(
            Observation(
                t,
                t * 2_000_000,
                {
                    "q": q_now,
                    "dq": np.zeros(12),
                    "q_cmd_prev": q_cmd_prev,
                    "quat_meas": np.array([1.0, 0.0, 0.0, 0.0]),
                    "gyro_meas": np.zeros(3),
                    "acc_meas": np.array([0.0, 0.0, 9.81]),
                    "foot_forces": np.array([30.0, 0.0 if t >= 45 else 30.0, 30.0, 30.0]),
                    "base_pos": np.array([0.0, 0.0, 0.275]),
                    "base_vel": np.array([0.2, 0.0, 0.0]),
                    "sim_time_s": np.array([t * 0.002]),
                },
            )
        )
        q_cmd_prev = act.values["leg_q_cmd"]
        detected_mask = act.values["leg_mask"]
    assert detected_mask is not None
    assert detected_mask[1] == 0.0
    assert detected_mask[0] == 1.0 and detected_mask[2] == 1.0 and detected_mask[3] == 1.0
    assert q_cmd_prev.shape == (12,)
    assert np.isfinite(q_cmd_prev).all()
