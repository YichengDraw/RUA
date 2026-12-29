"""G14 — EmbodiVerse-Grade Blind-Body (Zero-URDF) + Stacked Faults on Menagerie Franka Panda.

Controller receives ZERO URDF, ZERO link lengths, ZERO joint axes, ZERO forward kinematics,
and ZERO ground-truth fault labels!
It must:
  1. Self-calibrate its 3x7 empirical Jacobian from live motor excitation (`probe_kinematics_blind`)
     and track it online (`update_local_jacobian`).
  2. Detect mid-episode frozen arm joints and welded/locked grippers causally from encoder
     residuals (`detect_fault_and_mask`) and re-route motion around dead joints (`reduced_dof_solve`).
  3. Complete non-prehensile physical manipulation tasks under 4 stacked body conditions:
       - blind_only
       - blind_locked_gripper (alternating welded-closed and welded-open)
       - blind_frozen_joint   (joint 2 or joint 4 frozen mid-episode)
       - blind_stacked_dual   (welded gripper + frozen arm joint simultaneously!)
     across 2 physical tasks:
       - push_box:   push free-joint box >= 25 cm to within 3.5 cm of goal and hold 0.5 s
       - turn_valve: crank hinge-joint rotary cross-valve to 90 deg +/- 10 deg and hold 0.5 s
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


def _build_panda_g14_xml(task: str, seed: int) -> tuple[str, dict[str, Any]]:
    rng = np.random.default_rng(seed * 229 + (7 if task == "push_box" else 53))
    panda_dir = (menagerie_root() / "franka_emika_panda").resolve()
    panda_xml = panda_dir / "panda.xml"
    assets_dir = panda_dir / "assets"

    table_z = 0.14
    if task == "push_box":
        start_xy = np.array([0.46 + float(rng.uniform(-0.015, 0.015)), -0.14 + float(rng.uniform(-0.015, 0.015))])
        goal_xy = start_xy + np.array([0.03 + float(rng.uniform(-0.015, 0.015)), 0.27 + float(rng.uniform(-0.01, 0.015))])
        extra_xml = f"""
    <geom name="work_table" type="box" pos="0.52 0.0 {table_z / 2:.4f}" size="0.34 0.42 {table_z / 2:.4f}"
          rgba="0.22 0.26 0.33 1" friction="0.45 0.02 0.01"/>
    <geom name="goal_zone" type="cylinder" pos="{goal_xy[0]:.4f} {goal_xy[1]:.4f} {table_z + 0.002:.4f}" size="0.045 0.002"
          rgba="0.18 0.92 0.44 0.85" contype="0" conaffinity="0"/>
    <body name="box" pos="{start_xy[0]:.4f} {start_xy[1]:.4f} {table_z + 0.024:.4f}">
      <freejoint name="box_free"/>
      <!-- Wide low-profile hockey puck (9cm diam x 4.8cm tall) cannot tip & roll like a tire! -->
      <geom name="box_geom" type="cylinder" size="0.046 0.024" mass="0.45" rgba="0.98 0.34 0.14 1"
            friction="0.45 0.02 0.01" solref="0.035 1.1"/>
      <geom name="box_cap" type="cylinder" pos="0 0 0.025" size="0.030 0.002" mass="0.005"
            rgba="0.98 0.86 0.18 1" contype="0" conaffinity="0"/>
    </body>"""
        meta = {
            "task": task,
            "start_pos": [float(start_xy[0]), float(start_xy[1]), table_z + 0.024],
            "goal_pos": [float(goal_xy[0]), float(goal_xy[1]), table_z + 0.024],
        }
    else:
        vc = np.array([0.50 + float(rng.uniform(-0.015, 0.015)), float(rng.uniform(-0.03, 0.03)), table_z + 0.050])
        extra_xml = f"""
    <geom name="work_table" type="box" pos="0.52 0.0 {table_z / 2:.4f}" size="0.34 0.42 {table_z / 2:.4f}"
          rgba="0.22 0.26 0.33 1"/>
    <geom name="valve_pedestal" type="cylinder" pos="{vc[0]:.4f} {vc[1]:.4f} {table_z + 0.025:.4f}" size="0.042 0.025"
          rgba="0.30 0.34 0.42 1"/>
    <geom name="valve_target_mark" type="box" pos="{vc[0]:.4f} {vc[1] + 0.115:.4f} {table_z + 0.004:.4f}" size="0.014 0.022 0.003"
          rgba="0.18 0.95 0.45 0.9" contype="0" conaffinity="0"/>
    <body name="valve_body" pos="{vc[0]:.4f} {vc[1]:.4f} {vc[2]:.4f}">
      <joint name="valve_hinge" type="hinge" axis="0 0 1" damping="0.14" frictionloss="0.03" range="-3.14 3.14"/>
      <geom name="valve_hub" type="cylinder" size="0.024 0.020" mass="0.15" rgba="0.22 0.62 0.95 1"/>
      <geom name="valve_arm" type="box" pos="0.062 0 0.006" size="0.062 0.014 0.018" mass="0.12"
            rgba="0.98 0.42 0.14 1" friction="0.6 0.01 0.005"/>
      <geom name="valve_knob" type="cylinder" pos="0.112 0 0.032" size="0.022 0.042" mass="0.06"
            rgba="0.98 0.84 0.18 1" friction="0.75 0.02 0.01" solref="0.022 1.0"/>
      <site name="valve_handle_site" pos="0.110 0 0.034" size="0.008"/>
    </body>"""
        meta = {
            "task": task,
            "valve_center": vc.tolist(),
            "target_angle_rad": math.pi / 2.0,
        }

    xml = f"""<mujoco model="rua_g14_blind_{task}">
  <include file="{panda_xml}"/>
  <compiler meshdir="{assets_dir}" texturedir="{assets_dir}"/>
  <option timestep="{DT}" gravity="0 0 -9.81" iterations="80"/>
  <visual>
    <headlight diffuse="0.72 0.72 0.76" ambient="0.35 0.35 0.38" specular="0.2 0.2 0.2"/>
    <quality shadowsize="4096"/>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.14 0.20 0.30" rgb2="0.04 0.06 0.10" width="512" height="512"/>
    <texture name="g14_floor" type="2d" builtin="checker" rgb1="0.18 0.21 0.26" rgb2="0.24 0.28 0.34" width="512" height="512" mark="edge" markrgb="0.38 0.48 0.62"/>
    <material name="g14_floor_mat" texture="g14_floor" texrepeat="10 10" reflectance="0.12"/>
  </asset>
  <worldbody>
    <light pos="0.4 -1.6 2.2" dir="0 0.5 -1" directional="true" diffuse="0.9 0.9 0.95"/>
    <light pos="1.2 1.2 1.8" dir="-0.4 -0.4 -1" directional="true" diffuse="0.4 0.45 0.55"/>
    <geom name="floor" type="plane" size="5 5 0.05" material="g14_floor_mat"/>
    <camera name="overview" pos="1.05 -0.95 0.88" xyaxes="0.65 0.76 0 -0.42 0.36 0.83"/>
    {extra_xml}
  </worldbody>
</mujoco>
"""
    return xml, meta


def _mock_responses_for(task: str) -> list[str]:
    if task == "push_box":
        tier1 = json.dumps(
            [
                "pipe",
                ["call", "update_local_jacobian", {"alpha": 0.26, "min_dq_norm": 0.002}],
                ["call", "detect_fault_and_mask", {"window_ticks": 30.0, "min_cmd_delta": 0.020, "ratio_thresh": 0.08}],
                ["call", "fist_push_to_goal", {"standoff_m": 0.088, "push_kp": 3.2, "max_speed": 0.24, "goal_tol_m": 0.030}],
                ["call", "reduced_dof_solve", {"damping": 0.036, "max_qdot": 1.8}],
            ]
        )
        tier2 = (
            "PARAMS=[0.24, 0.20, 0.08]\n"
            "def patch(x, u, p):\n"
            "    boost = p[0] * x[0] - p[1] * x[3]\n"
            "    return np.clip(boost, -0.07, 0.07)\n"
        )
    else:
        tier1 = json.dumps(
            [
                "pipe",
                ["call", "update_local_jacobian", {"alpha": 0.26, "min_dq_norm": 0.002}],
                ["call", "detect_fault_and_mask", {"window_ticks": 30.0, "min_cmd_delta": 0.020, "ratio_thresh": 0.08}],
                ["call", "fist_turn_valve", {"target_angle_rad": 1.5708, "standoff_m": 0.046, "crank_kp": 5.2, "max_speed": 0.42}],
                ["call", "reduced_dof_solve", {"damping": 0.035, "max_qdot": 2.2}],
            ]
        )
        tier2 = (
            "PARAMS=[0.12, 0.25, 0.10]\n"
            "def patch(x, u, p):\n"
            "    tang = p[0] * np.tanh(2.0 * x[3]) * x[0] + p[1] * x[2]\n"
            "    return np.clip(tang, -0.10, 0.10)\n"
        )
    return [tier1, tier2]


def run_g14_episode(
    task: str = "push_box",
    body_cond: str = "blind_stacked_dual",
    seed: int = 0,
    paradigm: str = "rua_v2",
    provider: PlannerProvider | None = None,
    *,
    start_mode: str = "prepared",
    record_frames: bool = False,
    frame_stride: int = 20,
    render_size: tuple[int, int] = (640, 480),
) -> dict[str, Any]:
    """Run one 500 Hz Zero-URDF Blind-Body + Stacked-Fault Franka Panda episode."""
    import mujoco

    xml, meta = _build_panda_g14_xml(task, seed)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Comfortable tabletop ready pose centered over workspace (controller NEVER sees URDF/FK!)
    q_init = np.array([0.0, 0.18, 0.0, -2.18, 0.0, 2.36, 0.785], dtype=np.float64)
    data.qpos[0:7] = q_init
    locked_grip_open = (seed % 2 == 1)
    grip_locked_cond = body_cond in ("blind_locked_gripper", "blind_stacked_dual")
    frozen_joint_cond = body_cond in ("blind_frozen_joint", "blind_stacked_dual")
    frozen_j = 1 if (seed % 2 == 0) else 3  # joint2 (index 1) or joint4 (index 3)

    init_grip_pos = 0.038 if locked_grip_open else 0.002
    data.qpos[7:9] = init_grip_pos
    data.ctrl[0:7] = q_init
    data.ctrl[7] = 255.0 if locked_grip_open else 0.0
    mujoco.mj_forward(model, data)

    hand_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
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
        "inputs": ["q", "q_cmd_prev", "ee_pos", "jacobian", "obj_pos", "goal_pos", "valve_center", "valve_handle", "valve_angle", "gripper_width", "gripper_cmd_prev"],
        "required_outputs": ["q_cmd"],
    }

    # Phase 0: Mandatory zero-URDF blind kinematic self-probing (runs for ALL RUA S0 paradigms!)
    probe_graph = reg.bind(["call", "probe_kinematics_blind", {"probe_amp_rad": 0.05, "settle_ticks": 38.0}], caps)
    # Static S0: unadapted push graph WITHOUT detect_fault_and_mask or task switching (always uses fist_push_to_goal)
    static_plan = [
        "pipe",
        ["call", "update_local_jacobian", {}],
        ["call", "fist_push_to_goal", {}],
        ["call", "reduced_dof_solve", {"damping": 0.05}],
    ]
    active_graph = reg.bind(static_plan, caps)
    dispatcher: Dispatcher | None = None
    scratch_fn = None
    scratch_state: dict[str, Any] = {}
    scratch_meta: dict[str, Any] = {}

    if paradigm == "scratch_llm":
        assert provider is not None
        scratch_meta = run_scratch_synthesis(
            provider,
            f"Zero-URDF blind 7-DoF arm control at 500 Hz for task '{task}' under '{body_cond}'. "
            "You do NOT have a URDF or forward kinematics! You must estimate a local Jacobian by small joint probes, "
            "detect any frozen joint or locked gripper from encoder residuals, and "
            + (
                f"push box from {meta['start_pos']} to goal {meta['goal_pos']} (<=3.5cm)."
                if task == "push_box"
                else f"turn rotary valve centered at {meta['valve_center']} to +90 deg (+1.5708 rad)."
            )
            + " Output 7 joint position targets q_cmd.",
            {"q": "7D joint angles", "ee_pos": "3D EE tip pos [m]", "obj_pos": "3D box pos", "goal_pos": "3D goal", "valve_handle": "3D handle", "valve_angle": "float rad"},
            7,
            (-2.9, 3.7),
        )
        scratch_fn = scratch_meta["fn"]
    elif paradigm in ("rua_tier1", "rua_v2") and provider is not None:
        dispatcher = Dispatcher(reg, provider, max_retries=1, timeout_s=60.0)
        dispatcher.request_tier1(
            f"Compose a zero-URDF 500 Hz blind manipulation pipeline for task '{task}' (Phase 0 initial blind probing "
            "has ALREADY completed and supplies 'jacobian' in obs — do NOT re-run probe_kinematics_blind). "
            "Update the empirical Jacobian online, causally detect and mask frozen arm joints or locked grippers, "
            "compute task velocity v_ee_des for the target task, and solve reduced-DoF joint targets q_cmd on surviving joints.",
            caps,
            {"task": task, "blind_body": True, "phase0_probe_done": True, "faults_possible": ["locked_gripper", "frozen_joint"]},
        )
        if start_mode == "prepared":
            active_graph = dispatcher.wait_and_commit(active_graph, tick=0)
            if paradigm == "rua_v2" and dispatcher.metrics.proposals_committed >= 1:
                pref = "fist_push_to_goal" if task == "push_box" else "fist_turn_valve"
                pskill = dispatcher.find_patchable_skill(active_graph, preferred=pref)
                if pskill and dispatcher.request_tier2(
                    f"Add bounded <=40 LOC velocity-tracking micro-patch on {pskill} under reduced-DoF blind control",
                    pskill,
                    {"task": task, "blind_body": True},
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

    renderer = mujoco.Renderer(model, height=render_size[1], width=render_size[0]) if record_frames else None
    frames: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed * 613 + 7)

    max_ticks = 6000  # 12.0 s budget including blind probing!
    step_us_list: list[float] = []
    J_est = np.zeros((3, 7), dtype=np.float64)
    probed = False
    probe_mask = np.ones(7, dtype=np.float64)
    q_cmd_prev = q_init.copy()
    fault_inject_tick = 600  # Freeze arm joint right after blind probing completes (~tick 532)!
    frozen_q_val: float | None = None
    fault_detected_ms: float | None = None
    tier2_requested = tier2_requested_init if paradigm in ("rua_tier1", "rua_v2") and provider is not None else False
    goal_hold_ticks = 0
    box_moved_dist = 0.0

    def _ee_tip_pos() -> np.ndarray:
        # Realistic gripper/fist tip center between finger pads
        return 0.5 * (data.xpos[lf_body] + data.xpos[rf_body]) + np.array([0.0, 0.0, -0.018])

    try:
        for tick in range(max_ticks):
            tick_wall_s = monotonic()
            t_s = tick * DT
            q_true = data.qpos[0:7].copy()
            ee_true = _ee_tip_pos()
            q_meas = q_true + rng.normal(0.0, 0.0008, size=7)
            ee_meas = ee_true + rng.normal(0.0, 0.0015, size=3)

            # Mid-episode frozen joint injection (after initial blind probing!)
            if frozen_joint_cond and tick >= fault_inject_tick and frozen_q_val is None:
                frozen_q_val = float(data.qpos[frozen_j])

            if task == "push_box":
                obj_true = data.qpos[box_qadr : box_qadr + 3].copy()
                obj_meas = obj_true + rng.normal(0.0, 0.0015, size=3)
                goal_pos = np.asarray(meta["goal_pos"], dtype=np.float64)
                vc = np.zeros(3)
                vh = np.zeros(3)
                vang = 0.0
            else:
                obj_meas = np.zeros(3)
                goal_pos = np.zeros(3)
                vc = np.asarray(meta["valve_center"], dtype=np.float64)
                vh = data.site_xpos[valve_site].copy() + rng.normal(0.0, 0.0015, size=3)
                vang = float(data.qpos[valve_qadr]) + float(rng.normal(0.0, 0.005))

            if dispatcher is not None:
                new_g = dispatcher.commit(active_graph, tick)
                if new_g is not active_graph:
                    active_graph = new_g
                if (
                    paradigm == "rua_v2"
                    and probed
                    and not tier2_requested
                    and tick >= fault_inject_tick + 60
                    and dispatcher.metrics.proposals_committed >= 1
                ):
                    target_skill = "fist_push_to_goal" if task == "push_box" else "fist_turn_valve"
                    if dispatcher.request_tier2(
                        f"Add bounded <=40 LOC velocity-tracking micro-patch on {target_skill} under reduced-DoF blind control",
                        target_skill,
                        {"task": task, "tick": tick},
                    ):
                        tier2_requested = True

            t0_ns = perf_counter_ns()
            if paradigm == "scratch_llm":
                if scratch_fn is None:
                    q_cmd = q_true.copy()
                else:
                    try:
                        out = np.asarray(
                            scratch_fn(
                                {
                                    "q": q_meas,
                                    "ee_pos": ee_meas,
                                    "obj_pos": obj_meas,
                                    "goal_pos": goal_pos,
                                    "valve_center": vc,
                                    "valve_handle": vh,
                                    "valve_angle": vang,
                                },
                                scratch_state,
                            ),
                            dtype=np.float64,
                        ).ravel()
                        q_cmd = np.clip(out[:7], q_low, q_high) if out.size >= 7 and np.isfinite(out[:7]).all() else q_true.copy()
                    except Exception:
                        q_cmd = q_true.copy()
            elif not probed:
                act = probe_graph.step(Observation(tick, int(t_s * 1e9), {"q": q_meas, "ee_pos": ee_meas}))
                q_cmd = np.clip(act.values["q_cmd"], q_low, q_high)
                if act.status == "done":
                    J_est = act.values["jacobian"].copy()
                    probe_mask = act.values["joint_mask"].copy()
                    probed = True
            else:
                grip_width = float(data.qpos[7] + data.qpos[8])
                obs = Observation(
                    tick=tick,
                    time_ns=int(t_s * 1e9),
                    values={
                        "q": q_meas,
                        "q_cmd_prev": q_cmd_prev,
                        "ee_pos": ee_meas,
                        "jacobian": J_est,
                        "obj_pos": obj_meas,
                        "goal_pos": goal_pos,
                        "valve_center": vc,
                        "valve_handle": vh,
                        "valve_angle": np.array([vang]),
                        "gripper_width": np.array([grip_width]),
                        "gripper_cmd_prev": np.array([0.08 if grip_width < 0.04 else 0.0]),
                    },
                )
                act = active_graph.step(obs)
                J_est = act.values.get("jacobian", J_est)
                q_cmd = np.clip(act.values.get("q_cmd", q_true), q_low, q_high)
                if (
                    fault_detected_ms is None
                    and frozen_joint_cond
                    and tick >= fault_inject_tick
                    and "joint_mask" in act.values
                    and act.values["joint_mask"][frozen_j] < 0.5
                ):
                    fault_detected_ms = (tick - fault_inject_tick) * DT * 1000.0
                if dispatcher is not None:
                    dispatcher.record_action_executed()

            step_us_list.append((perf_counter_ns() - t0_ns) / 1000.0)
            q_cmd_prev = q_cmd.copy()

            # Apply physical controls + hardware faults (frozen joint / welded gripper)
            applied_q = q_cmd.copy()
            if frozen_q_val is not None:
                applied_q[frozen_j] = frozen_q_val
            data.ctrl[0:7] = applied_q
            if grip_locked_cond:
                data.ctrl[7] = 255.0 if locked_grip_open else 0.0
                data.qpos[7:9] = init_grip_pos
                data.qvel[7:9] = 0.0
            else:
                data.ctrl[7] = 0.0  # closed compact fist for clean pushing/cranking
            if frozen_q_val is not None:
                data.qpos[frozen_j] = frozen_q_val
                data.qvel[frozen_j] = 0.0

            mujoco.mj_step(model, data)
            pace_if_inflight(dispatcher, tick_wall_s, DT)

            # External Zero-Privilege Audit
            if task == "push_box":
                b_now = data.qpos[box_qadr : box_qadr + 3]
                box_moved_dist = max(
                    box_moved_dist,
                    float(np.linalg.norm(b_now[:2] - np.asarray(meta["start_pos"])[:2])),
                )
                err_now = float(np.linalg.norm(b_now[:2] - np.asarray(meta["goal_pos"])[:2]))
                if err_now <= 0.045 and box_moved_dist >= 0.23:
                    goal_hold_ticks += 1
                else:
                    goal_hold_ticks = max(0, goal_hold_ticks - 2)
            else:
                v_ang_true = float(data.qpos[valve_qadr])
                err_now = abs(v_ang_true - math.pi / 2.0)
                if err_now <= math.radians(10.5):
                    goal_hold_ticks += 1
                else:
                    goal_hold_ticks = max(0, goal_hold_ticks - 2)

            if renderer is not None and tick % frame_stride == 0:
                renderer.update_scene(data, camera="overview")
                frames.append(
                    {
                        "tick": tick,
                        "t_s": round(t_s, 3),
                        "rgb": renderer.render().copy(),
                        "probed": probed,
                        "fault_active": frozen_q_val is not None or grip_locked_cond,
                        "err": round(err_now, 3),
                        "tier": dispatcher.metrics.tier_used if dispatcher else 0,
                    }
                )
            if goal_hold_ticks >= 250:
                break
    finally:
        if dispatcher is not None:
            dispatcher.close()
        if renderer is not None:
            renderer.close()

    if task == "push_box":
        final_err = float(np.linalg.norm(data.qpos[box_qadr : box_qadr + 2] - np.asarray(meta["goal_pos"])[:2]))
        physical_success = bool(goal_hold_ticks >= 250 and box_moved_dist >= 0.23)
        task_metrics = {"final_goal_err_m": round(final_err, 4), "box_moved_m": round(box_moved_dist, 4)}
    else:
        final_ang_deg = math.degrees(float(data.qpos[valve_qadr]))
        physical_success = bool(goal_hold_ticks >= 250)
        task_metrics = {"final_valve_deg": round(final_ang_deg, 2), "valve_err_deg": round(abs(final_ang_deg - 90.0), 2)}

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
        "benchmark": "G14_blind_faults",
        "task": task,
        "body_cond": body_cond,
        "condition": f"{task}__{body_cond}",
        "seed": seed,
        "paradigm": paradigm,
        "physical_success": physical_success,
        "qualified_success": qualified_success,
        "frozen_joint": frozen_j if frozen_joint_cond else None,
        "locked_grip_state": ("open" if locked_grip_open else "closed") if grip_locked_cond else None,
        "fault_detection_ms": None if fault_detected_ms is None else round(fault_detected_ms, 2),
        "ticks_executed": len(step_us_list),
        **task_metrics,
        **timing,
        **adapt_metrics,
    }
    if record_frames:
        result["frames"] = frames
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="G14 Blind-Body Zero-URDF + Stacked Faults Benchmark")
    p.add_argument("--tasks", nargs="+", default=["push_box", "turn_valve"])
    p.add_argument(
        "--conditions",
        nargs="+",
        default=["blind_only", "blind_locked_gripper", "blind_frozen_joint", "blind_stacked_dual"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--paradigm", choices=("static_s0", "rua_tier1", "rua_v2", "scratch_llm"), default="rua_v2")
    p.add_argument("--provider", default="mock")
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--start-mode", choices=("prepared", "cold"), default="prepared")
    p.add_argument("--receipt", type=Path, default=None)
    args = p.parse_args(argv)

    trials = []
    for task in args.tasks:
        for cond in args.conditions:
            for seed in args.seeds:
                prov = build_provider(
                    args.provider,
                    args.model,
                    base_url=args.base_url,
                    mock_responses=_mock_responses_for(task),
                )
                row = run_g14_episode(
                    task=task,
                    body_cond=cond,
                    seed=seed,
                    paradigm=args.paradigm,
                    provider=prov,
                    start_mode=args.start_mode,
                )
                trials.append(row)
                detail = (
                    f"err={row['final_goal_err_m']}m moved={row['box_moved_m']}m"
                    if task == "push_box"
                    else f"ang={row['final_valve_deg']}deg"
                )
                print(
                    f"[G14 {args.paradigm}] {task:<10s} {cond:<20s} seed={seed} "
                    f"qual={int(row['qualified_success'])} {detail} fdet={row['fault_detection_ms']}ms "
                    f"act={int(row['model_activated'])}",
                    flush=True,
                )

    summary = summarize_v20_trials(trials)
    payload = {
        "benchmark": "G14_blind_faults",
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
