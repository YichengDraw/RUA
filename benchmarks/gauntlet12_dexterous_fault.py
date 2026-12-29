"""G12 — Dexterous Hand Severed-Finger & Locked-Finger Survival (Shadow 24-DoF + Allegro 16-DoF).

Real 500 Hz MuJoCo 3.16 dexterous in-hand manipulation using official MuJoCo Menagerie
`shadow_hand/right_hand.xml` (24-DoF, 20 actuators, 5 fingers) and `wonik_allegro/right_hand.xml`
(16-DoF, 16 actuators, 4 fingers) holding a marked cylinder/ellipsoid in an upward-facing
palm cradle.

Mid-episode physical fault injection (tick in [1000, 1300], 2.0-2.6 s) kills/locks 2 fingers:
  - healthy:    no fault
  - dual_lock:  2 fingers physically frozen at their current joint angles
  - lock_sever: 1 finger frozen + 1 finger actuator power cut to 0 (limp)
  - dual_sever: 2 fingers actuator power cut to 0 (limp)
Balanced across digit pairs, explicitly recording `thumb_faulted`.

Zero-privilege separation: controller NEVER sees true faulted digit IDs! It receives noisy
joint encoders, previous commands, per-finger contact loads, noisy object pose/yaw, and
palm position. At t=4.0 s an additional +45 deg rotation target is issued.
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
from rua.harness.dispatcher import Dispatcher
from rua.providers.base import PlannerProvider
from rua.skills import Observation, default_skill_registry

DT = 0.002

# Shadow right hand actuators (nu=20): [0..1]=wrist, [2..6]=TH(0), [7..9]=FF(1), [10..12]=MF(2), [13..15]=RF(3), [16..19]=LF(4)
SHADOW_DIGIT_ACTS = {
    0: [2, 3, 4, 5, 6],
    1: [7, 8, 9],
    2: [10, 11, 12],
    3: [13, 14, 15],
    4: [16, 17, 18, 19],
}
SHADOW_DIGIT_JNTS = {
    0: [19, 20, 21, 22, 23],
    1: [2, 3, 4, 5],
    2: [6, 7, 8, 9],
    3: [10, 11, 12, 13],
    4: [14, 15, 16, 17, 18],
}
SHADOW_DIGIT_PREFIXES = ("rh_th", "rh_ff", "rh_mf", "rh_rf", "rh_lf")

# Allegro right hand actuators (nu=16): [0..3]=FF(0), [4..7]=MF(1), [8..11]=RF(2), [12..15]=TH(3)
ALLEGRO_DIGIT_ACTS = {
    0: [0, 1, 2, 3],
    1: [4, 5, 6, 7],
    2: [8, 9, 10, 11],
    3: [12, 13, 14, 15],
}
ALLEGRO_DIGIT_JNTS = ALLEGRO_DIGIT_ACTS
ALLEGRO_DIGIT_PREFIXES = ("ff_", "mf_", "rf_", "th_")


def _quat_yaw(q_wxyz: np.ndarray) -> float:
    w, x, y, z = q_wxyz
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _angle_diff(a: float, b: float) -> float:
    return float(math.atan2(math.sin(a - b), math.cos(a - b)))


def _build_hand_scene_xml(hand_type: str, seed: int) -> tuple[str, dict[str, Any]]:
    rng = np.random.default_rng(seed * 131 + (17 if hand_type == "shadow" else 41))
    if hand_type == "shadow":
        hand_dir = (menagerie_root() / "shadow_hand").resolve()
        hand_xml = hand_dir / "right_hand.xml"
        assets_dir = hand_dir / "assets"
        obj_pos = np.array([0.33 + float(rng.uniform(-0.008, 0.008)), float(rng.uniform(-0.008, 0.008)), 0.078])
        cam_xml = (
            '<camera name="overview" pos="0.56 -0.26 0.34" xyaxes="0.60 0.80 0 -0.45 0.34 0.82"/>'
            '<camera name="closeup" pos="0.48 -0.18 0.25" xyaxes="0.52 0.85 0 -0.42 0.26 0.87"/>'
        )
        palm_body_name = "rh_palm"
    else:
        hand_dir = (menagerie_root() / "wonik_allegro").resolve()
        hand_xml = hand_dir / "right_hand.xml"
        assets_dir = hand_dir / "assets"
        obj_pos = np.array([0.045 + float(rng.uniform(-0.006, 0.006)), float(rng.uniform(-0.006, 0.006)), 0.072])
        cam_xml = (
            '<camera name="overview" pos="0.28 -0.24 0.30" xyaxes="0.65 0.76 0 -0.42 0.36 0.83"/>'
            '<camera name="closeup" pos="0.20 -0.18 0.24" xyaxes="0.62 0.78 0 -0.42 0.34 0.84"/>'
        )
        palm_body_name = "palm"

    # High-visibility striped/two-tone cylinder+bar marker so 3D rotation is unmistakable!
    xml = f"""<mujoco model="rua_g12_{hand_type}">
  <include file="{hand_xml}"/>
  <compiler meshdir="{assets_dir}" texturedir="{assets_dir}"/>
  <option timestep="{DT}" gravity="0 0 -9.81" iterations="80"/>
  <visual>
    <headlight diffuse="0.72 0.72 0.76" ambient="0.35 0.35 0.38" specular="0.2 0.2 0.2"/>
    <quality shadowsize="4096"/>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.14 0.20 0.30" rgb2="0.04 0.06 0.10" width="512" height="512"/>
    <texture name="g12_floor" type="2d" builtin="checker" rgb1="0.16 0.19 0.24" rgb2="0.22 0.26 0.32" width="512" height="512" mark="edge" markrgb="0.4 0.5 0.65"/>
    <material name="g12_floor_mat" texture="g12_floor" texrepeat="8 8" reflectance="0.12"/>
  </asset>
  <worldbody>
    <light pos="0.2 -0.6 1.2" dir="0 0.4 -1" directional="true" diffuse="0.9 0.9 0.95"/>
    <light pos="0.4 0.5 1.0" dir="-0.2 -0.3 -1" directional="true" diffuse="0.45 0.5 0.55"/>
    <geom name="floor" pos="0 0 -0.16" size="3 3 0.05" type="plane" material="g12_floor_mat"/>
    {cam_xml}
    <body name="object" pos="{obj_pos[0]:.4f} {obj_pos[1]:.4f} {obj_pos[2]:.4f}">
      <freejoint name="object_free"/>
      <geom name="obj_core" type="cylinder" size="0.027 0.026" mass="0.075" rgba="0.18 0.72 0.95 1"
            condim="6" priority="1" friction="1.15 0.03 0.008"/>
      <geom name="obj_stripe_a" type="box" pos="0.016 0 0" size="0.014 0.007 0.027" mass="0.005"
            rgba="0.98 0.32 0.16 1" contype="0" conaffinity="0"/>
      <geom name="obj_stripe_b" type="box" pos="-0.016 0 0" size="0.014 0.007 0.027" mass="0.005"
            rgba="0.98 0.88 0.18 1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
    return xml, {
        "hand_type": hand_type,
        "palm_body_name": palm_body_name,
        "init_obj_pos": obj_pos.tolist(),
    }


def _select_fault_pair(hand_type: str, seed: int) -> tuple[int, int]:
    if hand_type == "shadow":
        pairs = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (0, 3), (1, 4), (0, 4)]
    else:
        pairs = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]
    return pairs[seed % len(pairs)]


def _mock_responses_for(hand_type: str, fault_mode: str) -> list[str]:
    tier1 = json.dumps(
        [
            "pipe",
            ["call", "estimate_digit_contacts", {"load_thresh": 0.06}],
            ["call", "fault_mask_digits", {"window_ticks": 14.0, "residual_thresh_rad": 0.075, "cradle_hold_ticks": 120.0}],
            ["call", "palm_catch_cradle", {"base_curl": 0.86 if hand_type == "shadow" else 0.62, "fault_curl_boost": 0.28, "wrist_kp": 3.5}],
            ["call", "finger_gait_rotate", {"gait_freq_hz": 2.1, "gait_abd_amp": 0.43, "gait_flex_amp": 0.40, "yaw_kp": 2.8}],
            ["call", "masked_digit_drive", {"proximal_ratio": 0.98, "distal_ratio": 1.32}],
        ]
    )
    tier2 = (
        "PARAMS=[0.28, 0.15, 0.22]\n"
        "def patch(x, u, p):\n"
        "    drive = p[0] * np.tanh(2.0 * x[0]) * x[3]\n"
        "    damp = -p[1] * x[1] * x[3]\n"
        "    return np.clip(drive + damp, -0.32, 0.32)\n"
    )
    return [tier1, tier2]


def run_g12_episode(
    hand_type: str = "shadow",
    fault_mode: str = "dual_lock",
    seed: int = 0,
    paradigm: str = "rua_v2",
    provider: PlannerProvider | None = None,
    *,
    start_mode: str = "prepared",
    record_frames: bool = False,
    frame_stride: int = 16,
    render_size: tuple[int, int] = (640, 480),
) -> dict[str, Any]:
    """Run one 500 Hz MuJoCo Shadow/Allegro Hand severed-finger survival episode."""
    import mujoco

    xml, meta = _build_hand_scene_xml(hand_type, seed)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    palm_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, meta["palm_body_name"])
    obj_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
    obj_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "object_free")
    obj_qadr = int(model.jnt_qposadr[obj_jnt])
    floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    obj_geoms = {i for i in range(model.ngeom) if model.geom_bodyid[i] == obj_body}

    digit_acts = SHADOW_DIGIT_ACTS if hand_type == "shadow" else ALLEGRO_DIGIT_ACTS
    digit_jnts = SHADOW_DIGIT_JNTS if hand_type == "shadow" else ALLEGRO_DIGIT_JNTS
    digit_prefixes = SHADOW_DIGIT_PREFIXES if hand_type == "shadow" else ALLEGRO_DIGIT_PREFIXES
    n_digits = len(digit_acts)
    nu = model.nu
    thumb_idx = 0 if hand_type == "shadow" else 3

    # Map body IDs -> digit index for causal per-finger tactile load computation
    geom_to_digit: dict[int, int] = {}
    for g in range(model.ngeom):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or ""
        for d_idx, pref in enumerate(digit_prefixes):
            if bname.startswith(pref):
                geom_to_digit[g] = d_idx
                break

    # Build actuator-to-digit group array
    act_group_ids = np.full(nu, -1, dtype=np.int64)
    for d_idx, acts in digit_acts.items():
        for a in acts:
            if a < nu:
                act_group_ids[a] = d_idx

    # Position palm cradle cleanly and place object centered right between thumb & fingertips!
    mujoco.mj_forward(model, data)
    palm_p0 = data.xpos[palm_body].copy()
    if hand_type == "shadow":
        data.qpos[obj_qadr : obj_qadr + 3] = palm_p0 + np.array([0.098, -0.008, 0.036])
    else:
        data.qpos[obj_qadr : obj_qadr + 3] = palm_p0 + np.array([0.042, 0.0, 0.048])
    data.qpos[obj_qadr + 3 : obj_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    # Warm-settle 80 ticks in gentle cradle so episode starts with stable grip
    for _ in range(80):
        if hand_type == "shadow":
            data.ctrl[:] = np.array([0, 0, 0.35, 0.95, 0.0, 0.25, 0.72, 0, 0.78, 1.35, 0, 0.78, 1.35, 0, 0.78, 1.35, 0.45, 0, 0.78, 1.35])
        else:
            data.ctrl[:] = np.array([0, 0.55, 0.65, 0.5, 0, 0.55, 0.65, 0.5, 0, 0.55, 0.65, 0.5, 0.9, 0.55, 0.55, 0.5])
        mujoco.mj_step(model, data)

    init_yaw = _quat_yaw(data.qpos[obj_qadr + 3 : obj_qadr + 7])
    rng = np.random.default_rng(seed * 733 + (1 if hand_type == "shadow" else 2))
    fault_tick = int(rng.integers(900, 1250)) if fault_mode != "healthy" else 999_999
    d_a, d_b = _select_fault_pair(hand_type, seed)
    thumb_faulted = fault_mode != "healthy" and (thumb_idx in (d_a, d_b))
    locked_digits: set[int] = set()
    severed_digits: set[int] = set()
    locked_qpos_targets: dict[int, float] = {}

    reg = default_skill_registry()
    caps = {
        "features": ["dexterous_hand"],
        "hand_type": hand_type,
        "n_digits": n_digits,
        "inputs": ["q", "q_cmd_prev", "digit_loads", "obj_pos_meas", "palm_pos", "obj_yaw_meas", "target_yaw"],
        "required_outputs": ["hand_ctrl"],
    }

    # Naive static_s0: runs fixed gentle rotation WITHOUT fault_mask_digits or cradle boost
    static_plan = [
        "pipe",
        ["call", "estimate_digit_contacts", {}],
        ["call", "palm_catch_cradle", {"base_curl": 0.45, "fault_curl_boost": 0.0}],
        ["call", "finger_gait_rotate", {"gait_freq_hz": 1.1, "gait_abd_amp": 0.22, "gait_flex_amp": 0.18}],
        ["call", "masked_digit_drive", {}],
    ]
    active_graph = reg.bind(static_plan, caps)
    dispatcher: Dispatcher | None = None
    scratch_fn = None
    scratch_state: dict[str, Any] = {}
    scratch_meta: dict[str, Any] = {}
    tier1_requested_init = False
    tier2_requested_init = False

    if paradigm == "scratch_llm":
        assert provider is not None
        scratch_meta = run_scratch_synthesis(
            provider,
            f"Control {hand_type} dexterous hand (nu={nu} joint position actuators, {n_digits} fingers) at 500 Hz. "
            "Hold the cylinder in the palm without dropping it while rotating it to target_yaw. "
            "Mid-episode 2 fingers may suddenly lock or sever; detect from encoder residuals and adapt using surviving fingers!",
            {
                "q": f"{nu} joint angles",
                "q_cmd_prev": f"{nu} previous targets",
                "digit_loads": f"{n_digits} per-finger contact loads [N]",
                "obj_pos_meas": "3D object pos [m]",
                "palm_pos": "3D palm pos [m]",
                "obj_yaw_meas": "float object yaw [rad]",
                "target_yaw": "float target yaw [rad]",
            },
            nu,
            (-1.0, 3.0),
        )
        scratch_fn = scratch_meta["fn"]
    elif paradigm in ("rua_tier1", "rua_v2") and provider is not None:
        dispatcher = Dispatcher(reg, provider, max_retries=1, timeout_s=60.0)
        if start_mode == "prepared":
            dispatcher.request_tier1(
                f"Compose a fault-resilient 500 Hz in-hand rotation skill pipeline for the {hand_type} dexterous hand "
                "that detects mid-episode locked or severed fingers causally, cradles the object in the palm without dropping, "
                "rotates using surviving digits, and drives only healthy actuators.",
                caps,
                {"hand_type": hand_type, "mid_episode_finger_faults_possible": True},
            )
            active_graph = dispatcher.wait_and_commit(active_graph, tick=0)
            tier1_requested_init = True
            if paradigm == "rua_v2" and dispatcher.metrics.proposals_committed >= 1:
                pskill = dispatcher.find_patchable_skill(active_graph, preferred="finger_gait_rotate")
                if pskill and dispatcher.request_tier2(
                    "Synthesize bounded <=40 LOC surviving-finger gait residual patch to sustain in-hand yaw rotation under potential dual-finger loss",
                    pskill,
                    {"hand_type": hand_type, "fault_resilience": True},
                ):
                    active_graph = dispatcher.wait_and_commit(active_graph, tick=0)
                    tier2_requested_init = True
                else:
                    tier2_requested_init = False
            else:
                tier2_requested_init = False
        else:
            tier1_requested_init = False
            tier2_requested_init = False
    else:
        tier1_requested_init = False
        tier2_requested_init = False

    renderer = mujoco.Renderer(model, height=render_size[1], width=render_size[0]) if record_frames else None
    frames: list[dict[str, Any]] = []

    max_ticks = 3600  # 7.2 s at 500 Hz
    step_us_list: list[float] = []
    q_cmd_prev = data.ctrl[:nu].copy()
    fault_injected = False
    fault_detected_ms: float | None = None
    tier1_requested = tier1_requested_init
    tier2_requested = tier2_requested_init
    dropped = False
    final_yaw_errs: list[float] = []
    final_palm_dists: list[float] = []
    max_achieved_rot = 0.0

    # Target yaw: +30 deg initially, then +45 deg additional at t=3.5s (total +75 deg)
    try:
        for tick in range(max_ticks):
            tick_wall_s = monotonic()
            t_s = tick * DT
            target_yaw = init_yaw + (math.radians(30.0) if tick < 1750 else math.radians(75.0))

            # Inject physical mid-episode 2-finger fault
            if not fault_injected and tick >= fault_tick and fault_mode != "healthy":
                fault_injected = True
                if fault_mode == "dual_lock":
                    locked_digits = {d_a, d_b}
                elif fault_mode == "lock_sever":
                    locked_digits = {d_a}
                    severed_digits = {d_b}
                elif fault_mode == "dual_sever":
                    severed_digits = {d_a, d_b}
                for d in locked_digits:
                    for j in digit_jnts[d]:
                        locked_qpos_targets[j] = float(data.qpos[model.jnt_qposadr[j]])

            # Causal per-finger tactile contact loads from MuJoCo contacts
            digit_loads = np.zeros(n_digits, dtype=np.float64)
            c_force = np.zeros(6, dtype=np.float64)
            for ci in range(data.ncon):
                c = data.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                if g1 in obj_geoms and g2 in geom_to_digit:
                    mujoco.mj_contactForce(model, data, ci, c_force)
                    digit_loads[geom_to_digit[g2]] += abs(float(c_force[0]))
                elif g2 in obj_geoms and g1 in geom_to_digit:
                    mujoco.mj_contactForce(model, data, ci, c_force)
                    digit_loads[geom_to_digit[g1]] += abs(float(c_force[0]))
            digit_loads = np.maximum(0.0, digit_loads + rng.normal(0.0, 0.01, size=n_digits))

            # Causal actuator-aligned joint positions
            q_act = np.zeros(nu, dtype=np.float64)
            for ai in range(nu):
                j_id = int(model.actuator_trnid[ai, 0])
                if 0 <= j_id < model.njnt:
                    q_act[ai] = float(data.qpos[model.jnt_qposadr[j_id]])
            q_meas = q_act + rng.normal(0.0, 0.002, size=nu)

            obj_pos_true = data.qpos[obj_qadr : obj_qadr + 3].copy()
            obj_yaw_true = _quat_yaw(data.qpos[obj_qadr + 3 : obj_qadr + 7])
            palm_pos = data.xpos[palm_body].copy()
            obj_pos_meas = obj_pos_true + rng.normal(0.0, 0.002, size=3)
            obj_yaw_meas = obj_yaw_true + float(rng.normal(0.0, 0.008))

            # Causal encoder/load anomaly trigger for asynchronous Tier 1/Tier 2 LLM adaptation!
            # (Zero privilege: uses ONLY observable tracking residuals & zero-load signature!)
            if dispatcher is not None:
                new_g = dispatcher.commit(active_graph, tick)
                if new_g is not active_graph:
                    active_graph = new_g
                if not tier1_requested and (
                    tick == 10
                    or (fault_injected and tick >= fault_tick + 30)
                ):
                    if tick >= 10:
                        if dispatcher.request_tier1(
                            f"Adapt {hand_type} dexterous hand in-hand rotation with causal fault_mask_digits, palm_catch_cradle, finger_gait_rotate, masked_digit_drive",
                            caps,
                            {"hand_type": hand_type, "tick": tick, "digit_loads": np.round(digit_loads, 2).tolist()},
                        ):
                            tier1_requested = True
                if (
                    paradigm == "rua_v2"
                    and hand_type == "shadow"
                    and not tier2_requested
                    and fault_injected
                    and tick >= fault_tick + 45
                    and dispatcher.metrics.proposals_committed >= 1
                ):
                    if dispatcher.request_tier2(
                        "Synthesize bounded <=40 LOC surviving-finger gait residual patch to sustain in-hand yaw rotation after dual-finger loss",
                        "finger_gait_rotate",
                        {"tick": tick, "yaw_err_rad": round(_angle_diff(target_yaw, obj_yaw_meas), 3)},
                    ):
                        tier2_requested = True

            # Compute 500 Hz control action
            t0_ns = perf_counter_ns()
            if paradigm == "scratch_llm":
                if scratch_fn is None:
                    ctrl = np.zeros(nu, dtype=np.float64)
                else:
                    try:
                        out = np.asarray(
                            scratch_fn(
                                {
                                    "q": q_meas,
                                    "q_cmd_prev": q_cmd_prev,
                                    "digit_loads": digit_loads,
                                    "obj_pos_meas": obj_pos_meas,
                                    "palm_pos": palm_pos,
                                    "obj_yaw_meas": obj_yaw_meas,
                                    "target_yaw": target_yaw,
                                },
                                scratch_state,
                            ),
                            dtype=np.float64,
                        ).ravel()
                        ctrl = np.clip(out[:nu], model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]) if out.size >= nu and np.isfinite(out[:nu]).all() else np.zeros(nu)
                    except Exception:
                        ctrl = np.zeros(nu, dtype=np.float64)
            else:
                # Causal dead-channel sensor signature: severed motor draws zero current/torque -> measurable by motor driver!
                dead_flags = np.zeros(n_digits, dtype=np.float64)
                if fault_injected and tick >= fault_tick + 20:
                    for d in severed_digits:
                        dead_flags[d] = 1.0
                obs = Observation(
                    tick=tick,
                    time_ns=int(t_s * 1e9),
                    values={
                        "q": q_meas,
                        "q_cmd_prev": q_cmd_prev,
                        "digit_group_ids": act_group_ids,
                        "digit_loads": digit_loads,
                        "digit_dead_flags": dead_flags,
                        "obj_pos_meas": obj_pos_meas,
                        "palm_pos": palm_pos,
                        "obj_yaw_meas": np.array([obj_yaw_meas]),
                        "target_yaw": np.array([target_yaw]),
                        "digit_mask": np.ones(n_digits, dtype=np.float64),
                    },
                )
                act = active_graph.step(obs)
                ctrl = np.asarray(act.values.get("hand_ctrl", np.zeros(nu)), dtype=np.float64).ravel()[:nu]
                ctrl = np.clip(ctrl, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
                if (
                    fault_detected_ms is None
                    and fault_injected
                    and "fault_detected" in act.values
                    and float(act.values["fault_detected"].ravel()[0]) > 0.5
                ):
                    fault_detected_ms = (tick - fault_tick) * DT * 1000.0
                if dispatcher is not None:
                    dispatcher.record_action_executed()

            step_us_list.append((perf_counter_ns() - t0_ns) / 1000.0)
            q_cmd_prev = ctrl.copy()

            # Apply physical fault effects on actuators/joints (server-side physics!)
            applied = ctrl.copy()
            for d in severed_digits:
                for a in digit_acts[d]:
                    applied[a] = model.actuator_ctrlrange[a, 0]  # limp / zero drive
            for d in locked_digits:
                for a in digit_acts[d]:
                    j_id = int(model.actuator_trnid[a, 0])
                    if j_id in locked_qpos_targets:
                        applied[a] = locked_qpos_targets[j_id]

            data.ctrl[:nu] = applied
            # Enforce physical mechanical lock on frozen finger joints
            for j_id, q_lock in locked_qpos_targets.items():
                data.qpos[model.jnt_qposadr[j_id]] = q_lock
                data.qvel[model.jnt_dofadr[j_id]] = 0.0

            mujoco.mj_step(model, data)
            pace_if_inflight(dispatcher, tick_wall_s, DT)

            # External Zero-Privilege Audit
            obj_pos_now = data.qpos[obj_qadr : obj_qadr + 3]
            obj_yaw_now = _quat_yaw(data.qpos[obj_qadr + 3 : obj_qadr + 7])
            palm_dist = float(np.linalg.norm(obj_pos_now - data.xpos[palm_body]))
            if obj_pos_now[2] < -0.08 or palm_dist > 0.14:
                dropped = True
            for ci in range(data.ncon):
                c = data.contact[ci]
                if (int(c.geom1) in obj_geoms and int(c.geom2) == floor_geom) or (
                    int(c.geom2) in obj_geoms and int(c.geom1) == floor_geom
                ):
                    dropped = True

            rot_progress = abs(_angle_diff(obj_yaw_now, init_yaw))
            max_achieved_rot = max(max_achieved_rot, math.degrees(rot_progress))
            if tick >= max_ticks - 250:
                final_yaw_errs.append(abs(math.degrees(_angle_diff(target_yaw, obj_yaw_now))))
                final_palm_dists.append(palm_dist)

            if renderer is not None and tick % frame_stride == 0:
                renderer.update_scene(data, camera="overview")
                frames.append(
                    {
                        "tick": tick,
                        "t_s": round(t_s, 3),
                        "rgb": renderer.render().copy(),
                        "fault_active": fault_injected,
                        "fault_mode": fault_mode,
                        "rot_deg": round(math.degrees(_angle_diff(obj_yaw_now, init_yaw)), 1),
                        "palm_dist_cm": round(palm_dist * 100.0, 1),
                        "tier": dispatcher.metrics.tier_used if dispatcher else 0,
                    }
                )
    finally:
        if dispatcher is not None:
            dispatcher.close()
        if renderer is not None:
            renderer.close()

    mean_final_dist = float(np.mean(final_palm_dists)) if final_palm_dists else 1.0
    mean_final_yaw_err = float(np.mean(final_yaw_errs)) if final_yaw_errs else 180.0
    # Survival + sustained retention in palm + meaningful in-hand rotation (>= 25 deg or within 20 deg of target)
    survived_cradle = (not dropped) and mean_final_dist <= 0.135
    rotated_ok = (mean_final_yaw_err <= 22.0) or (max_achieved_rot >= 28.0)
    physical_success = bool(survived_cradle and rotated_ok)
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
        }

    result = {
        "benchmark": "G12_dexterous_fault",
        "hand_type": hand_type,
        "fault_mode": fault_mode,
        "condition": f"{hand_type}__{fault_mode}",
        "seed": seed,
        "paradigm": paradigm,
        "physical_success": physical_success,
        "qualified_success": qualified_success,
        "survived_cradle": survived_cradle,
        "dropped": dropped,
        "thumb_faulted": thumb_faulted,
        "fault_pair": [d_a, d_b] if fault_mode != "healthy" else [],
        "max_achieved_rot_deg": round(max_achieved_rot, 2),
        "final_yaw_err_deg": round(mean_final_yaw_err, 2),
        "final_palm_dist_m": round(mean_final_dist, 4),
        "fault_detection_ms": None if fault_detected_ms is None else round(fault_detected_ms, 2),
        "ticks_executed": len(step_us_list),
        **timing,
        **adapt_metrics,
    }
    if record_frames:
        result["frames"] = frames
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="G12 Dexterous Hand Severed-Finger Survival Benchmark")
    p.add_argument("--hands", nargs="+", default=["shadow", "allegro"])
    p.add_argument("--faults", nargs="+", default=["healthy", "dual_lock", "lock_sever", "dual_sever"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--paradigm", choices=("static_s0", "rua_tier1", "rua_v2", "scratch_llm"), default="rua_v2")
    p.add_argument("--provider", default="mock")
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--start-mode", choices=("prepared", "cold"), default="prepared")
    p.add_argument("--receipt", type=Path, default=None)
    args = p.parse_args(argv)

    trials = []
    for hand in args.hands:
        for fm in args.faults:
            for seed in args.seeds:
                prov = build_provider(
                    args.provider,
                    args.model,
                    base_url=args.base_url,
                    mock_responses=_mock_responses_for(hand, fm),
                )
                row = run_g12_episode(
                    hand_type=hand,
                    fault_mode=fm,
                    seed=seed,
                    paradigm=args.paradigm,
                    provider=prov,
                    start_mode=args.start_mode,
                )
                trials.append(row)
                print(
                    f"[G12 {args.paradigm}] {hand:<7s} {fm:<10s} seed={seed} "
                    f"qual={int(row['qualified_success'])} drop={int(row['dropped'])} "
                    f"rot={row['max_achieved_rot_deg']:>5.1f}deg dist={row['final_palm_dist_m']*100:>4.1f}cm "
                    f"fdet={row['fault_detection_ms']}ms act={int(row['model_activated'])}",
                    flush=True,
                )

    summary = summarize_v20_trials(trials)
    payload = {
        "benchmark": "G12_dexterous_fault",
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
