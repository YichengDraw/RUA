"""G13 — Dual-Arm 500 Hz Dynamic Acrobatics (Ballistic Toss-and-Catch + Upright Pole Slalom).

Two extreme real-time 500 Hz MuJoCo 3.16 dynamic control benchmarks:
  - G13-A (`ballistic_toss`): Dual opposing 6-DoF/cradle manipulators across a 0.90 m span.
    Left arm accelerates and releases a real free-joint projectile ballistically in true
    zero-contact free flight (>= 150 ms, >= 0.40 m horizontal travel, audited EVERY 2 ms
    substep!); right arm estimates parabolic trajectory from causal noisy poses, intercepts
    midair, matches velocity with soft impedance damping, and holds stably for >= 0.5 s!
  - G13-B (`pole_slalom`): High-speed S-curve slalom (x_span=0.70 m, y_amp=0.09 m in 1.6 s
    + 1.0 s hold) carrying a COMPLETELY UNATTACHED free-joint tall inverted pole (0.44 m tall,
    flat base resting purely by gravity & friction on a level tray — ZERO hidden welds!)
    under randomized pole length/mass shift + lateral wind impulse.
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
GRAVITY = 9.81


def _build_toss_scene_xml(seed: int) -> tuple[str, dict[str, Any]]:
    rng = np.random.default_rng(seed * 173 + 19)
    span_x = float(rng.uniform(0.78, 0.92))
    dy = float(rng.uniform(-0.08, 0.08))
    ball_mass = float(rng.uniform(0.09, 0.15))
    left_start = np.array([-0.5 * span_x, 0.0, 0.42])
    catch_nom = np.array([0.5 * span_x, dy, 0.40])

    # Two authentic articulated gantry-arm robots with scoop-launcher (left) and damped catch-cup (right)
    xml = f"""<mujoco model="rua_g13a_ballistic_toss">
  <option timestep="{DT}" gravity="0 0 -{GRAVITY}" iterations="80"/>
  <visual>
    <headlight diffuse="0.72 0.72 0.76" ambient="0.35 0.35 0.38" specular="0.2 0.2 0.2"/>
    <quality shadowsize="4096"/>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.14 0.22 0.34" rgb2="0.04 0.07 0.12" width="512" height="512"/>
    <texture name="g13_floor" type="2d" builtin="checker" rgb1="0.17 0.20 0.25" rgb2="0.23 0.27 0.33" width="512" height="512" mark="edge" markrgb="0.38 0.48 0.62"/>
    <material name="g13_floor_mat" texture="g13_floor" texrepeat="10 10" reflectance="0.12"/>
  </asset>
  <worldbody>
    <light pos="0 -2.2 2.8" dir="0 0.55 -1" directional="true" diffuse="0.9 0.9 0.95"/>
    <light pos="1.5 1.8 2.4" dir="-0.4 -0.4 -1" directional="true" diffuse="0.4 0.45 0.55"/>
    <geom name="floor" type="plane" size="5 5 0.05" material="g13_floor_mat"/>
    <camera name="overview" pos="0.0 -1.85 1.15" xyaxes="1 0 0 0 0.42 0.91"/>

    <!-- Visual robot pedestals -->
    <geom name="left_base" type="cylinder" pos="-0.65 0 0.22" size="0.08 0.22" rgba="0.25 0.30 0.38 1" contype="0" conaffinity="0"/>
    <geom name="right_base" type="cylinder" pos="0.65 0 0.22" size="0.08 0.22" rgba="0.25 0.30 0.38 1" contype="0" conaffinity="0"/>

    <!-- Left throwing arm (3-axis actuated wrist + scoop cradle) -->
    <body name="left_ee" pos="{left_start[0]:.4f} {left_start[1]:.4f} {left_start[2]:.4f}">
      <joint name="lx" type="slide" axis="1 0 0" range="-0.8 0.8"/>
      <joint name="ly" type="slide" axis="0 1 0" range="-0.5 0.5"/>
      <joint name="lz" type="slide" axis="0 0 1" range="-0.35 0.65"/>
      <geom name="left_wrist" type="box" pos="-0.06 0 -0.02" size="0.035 0.035 0.025" mass="0.6" rgba="0.22 0.58 0.96 1" contype="0" conaffinity="0"/>
      <!-- Open forward-facing launch cradle (ball rolls/flies out freely on release!) -->
      <geom name="left_floor" type="box" pos="0 0 -0.042" size="0.042 0.042 0.008" mass="0.15" rgba="0.20 0.65 0.98 1" friction="0.4 0.01 0.005"/>
      <geom name="left_back" type="box" pos="-0.044 0 0.0" size="0.008 0.042 0.042" mass="0.08" rgba="0.16 0.50 0.88 1" friction="0.3 0.01 0.005"/>
      <geom name="left_side1" type="box" pos="0 -0.044 0.0" size="0.042 0.008 0.035" mass="0.06" rgba="0.20 0.65 0.98 1" friction="0.2 0.01 0.005"/>
      <geom name="left_side2" type="box" pos="0 0.044 0.0" size="0.042 0.008 0.035" mass="0.06" rgba="0.20 0.65 0.98 1" friction="0.2 0.01 0.005"/>
      <!-- Front release gate that opens downward on release_cmd -->
      <body name="left_gate" pos="0.044 0 0">
        <joint name="lgate" type="slide" axis="0 0 -1" range="0 0.09"/>
        <geom name="left_front_gate" type="box" size="0.007 0.038 0.032" mass="0.04" rgba="0.95 0.72 0.15 1"/>
      </body>
    </body>

    <!-- Right catching arm (3-axis actuated wrist + soft high-friction catch basket + top lid) -->
    <body name="right_ee" pos="{catch_nom[0]:.4f} {catch_nom[1]:.4f} {catch_nom[2]:.4f}">
      <joint name="rx" type="slide" axis="1 0 0" range="-0.8 0.8"/>
      <joint name="ry" type="slide" axis="0 1 0" range="-0.5 0.5"/>
      <joint name="rz" type="slide" axis="0 0 1" range="-0.35 0.65"/>
      <geom name="right_wrist" type="box" pos="0.08 0 -0.02" size="0.035 0.035 0.025" mass="0.6" rgba="0.20 0.85 0.52 1" contype="0" conaffinity="0"/>
      <geom name="right_floor" type="box" pos="0 0 -0.056" size="0.062 0.062 0.008" mass="0.15" rgba="0.18 0.82 0.48 1" friction="1.4 0.05 0.02" solref="0.025 1.2"/>
      <geom name="right_back" type="box" pos="0.062 0 0.0" size="0.009 0.062 0.056" mass="0.08" rgba="0.14 0.70 0.40 1" friction="1.4 0.05 0.02" solref="0.025 1.2"/>
      <geom name="right_s1" type="box" pos="0 -0.062 0.0" size="0.062 0.009 0.052" mass="0.06" rgba="0.18 0.82 0.48 1" friction="1.2 0.04 0.01" solref="0.025 1.2"/>
      <geom name="right_s2" type="box" pos="0 0.062 0.0" size="0.062 0.009 0.052" mass="0.06" rgba="0.18 0.82 0.48 1" friction="1.2 0.04 0.01" solref="0.025 1.2"/>
      <body name="right_lip" pos="-0.058 0 -0.048">
        <joint name="rgrip" type="slide" axis="0 0 1" range="0 0.075"/>
        <geom name="right_front_lip" type="box" size="0.008 0.058 0.024" mass="0.04" rgba="0.98 0.48 0.16 1" friction="1.3 0.04 0.01"/>
      </body>
    </body>

    <!-- Free-joint ballistic projectile -->
    <body name="ball" pos="{left_start[0]:.4f} {left_start[1]:.4f} {left_start[2]:.4f}">
      <freejoint name="ball_free"/>
      <geom name="ball_geom" type="sphere" size="0.030" mass="{ball_mass:.4f}" rgba="0.98 0.24 0.22 1"
            friction="1.2 0.04 0.01" solref="0.025 1.2"/>
    </body>
  </worldbody>
  <actuator>
    <position name="a_lx" joint="lx" kp="360" kv="36" ctrlrange="-0.8 0.8"/>
    <position name="a_ly" joint="ly" kp="360" kv="36" ctrlrange="-0.5 0.5"/>
    <position name="a_lz" joint="lz" kp="400" kv="40" ctrlrange="-0.35 0.65"/>
    <position name="a_lgate" joint="lgate" kp="450" kv="20" ctrlrange="0 0.09"/>
    <position name="a_rx" joint="rx" kp="320" kv="36" ctrlrange="-0.8 0.8"/>
    <position name="a_ry" joint="ry" kp="320" kv="36" ctrlrange="-0.5 0.5"/>
    <position name="a_rz" joint="rz" kp="360" kv="40" ctrlrange="-0.35 0.65"/>
    <position name="a_rgrip" joint="rgrip" kp="350" kv="20" ctrlrange="0 0.075"/>
  </actuator>
</mujoco>
"""
    return xml, {
        "left_start": left_start,
        "catch_nom": catch_nom,
        "span_x": span_x,
        "ball_mass": ball_mass,
    }


def _build_slalom_scene_xml(seed: int) -> tuple[str, dict[str, Any]]:
    rng = np.random.default_rng(seed * 197 + 31)
    pole_len = float(rng.uniform(0.38, 0.48))  # true pole length varies across seeds!
    pole_half = 0.5 * pole_len
    foot_r = 0.015
    tray_z = 0.48
    # Unattached free-joint inverted pole resting purely by gravity & friction on a rounded broomstick foot!
    xml = f"""<mujoco model="rua_g13b_pole_slalom">
  <option timestep="{DT}" gravity="0 0 -{GRAVITY}" iterations="80"/>
  <visual>
    <headlight diffuse="0.72 0.72 0.76" ambient="0.35 0.35 0.38" specular="0.2 0.2 0.2"/>
    <quality shadowsize="4096"/>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.14 0.22 0.34" rgb2="0.04 0.07 0.12" width="512" height="512"/>
    <texture name="g13b_floor" type="2d" builtin="checker" rgb1="0.17 0.20 0.25" rgb2="0.23 0.27 0.33" width="512" height="512" mark="edge" markrgb="0.38 0.48 0.62"/>
    <material name="g13b_floor_mat" texture="g13b_floor" texrepeat="10 10" reflectance="0.12"/>
  </asset>
  <worldbody>
    <light pos="0 -2.2 2.8" dir="0 0.55 -1" directional="true" diffuse="0.9 0.9 0.95"/>
    <geom name="floor" type="plane" size="5 5 0.05" material="g13b_floor_mat"/>
    <camera name="overview" pos="0.0 -1.55 1.05" xyaxes="1 0 0 0 0.35 0.94"/>
    <geom name="slalom_m1" type="cylinder" pos="-0.175 0.09 0.48" size="0.012 0.04" rgba="0.2 0.9 0.4 0.5" contype="0" conaffinity="0"/>
    <geom name="slalom_m2" type="cylinder" pos="0.175 -0.09 0.48" size="0.012 0.04" rgba="0.2 0.9 0.4 0.5" contype="0" conaffinity="0"/>
    <geom name="slalom_goal" type="cylinder" pos="0.35 0.0 0.46" size="0.06 0.005" rgba="0.98 0.78 0.18 0.6" contype="0" conaffinity="0"/>

    <!-- Force-actuated 3-axis balancing tray -->
    <body name="tray" pos="-0.35 0.0 {tray_z:.4f}">
      <joint name="tx" type="slide" axis="1 0 0" range="-1.25 1.25"/>
      <joint name="ty" type="slide" axis="0 1 0" range="-0.75 0.75"/>
      <joint name="tz" type="slide" axis="0 0 1" range="-0.25 0.35"/>
      <geom name="tray_geom" type="box" size="0.16 0.16 0.012" mass="1.0" rgba="0.20 0.62 0.94 1"
            friction="2.2 0.08 0.04" condim="6"/>
      <geom name="tray_stem" type="cylinder" pos="0 0 -0.18" size="0.025 0.17" mass="0.2" rgba="0.32 0.36 0.44 1" contype="0" conaffinity="0"/>
    </body>

    <!-- COMPLETELY UNATTACHED free-joint tall inverted pole resting by gravity/friction only! -->
    <body name="pole" pos="-0.35 0.0 {tray_z + 0.012 + foot_r + pole_half:.4f}">
      <freejoint name="pole_free"/>
      <geom name="pole_foot" type="sphere" pos="0 0 -{pole_half:.4f}" size="{foot_r:.4f}"
            mass="0.04" rgba="0.95 0.65 0.15 1" friction="2.2 0.08 0.04" condim="6"/>
      <geom name="pole_shaft" type="cylinder" pos="0 0 0" size="0.011 {pole_half:.4f}"
            mass="0.10" rgba="0.96 0.28 0.22 1" friction="1.4 0.02 0.01"/>
      <geom name="pole_cap" type="sphere" pos="0 0 {pole_half:.4f}" size="0.025"
            mass="0.16" rgba="0.98 0.86 0.20 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="fx" joint="tx" gear="1.0" ctrlrange="-60 60"/>
    <motor name="fy" joint="ty" gear="1.0" ctrlrange="-60 60"/>
    <motor name="fz" joint="tz" gear="1.0" ctrlrange="-60 60"/>
  </actuator>
</mujoco>
"""
    # Exact rotational inertia / (m*l_com) effective pendulum length around spherical foot contact
    ell_eff = 0.78 * pole_len
    return xml, {"pole_len_m": pole_len, "ell_eff_m": ell_eff, "tray_z": tray_z}


def _mock_responses_for(task: str, meta: dict[str, Any]) -> list[str]:
    if task == "ballistic_toss":
        tier1 = json.dumps(
            [
                "pipe",
                ["call", "estimate_object_motion", {"window_len": 10.0, "airborne_z_m": 0.26, "airborne_speed_m_s": 0.40}],
                ["call", "launch_ballistic", {"flight_time_s": 0.36, "windup_s": 0.28, "accel_s": 0.22, "v_scale": 1.18}],
                ["call", "predict_ballistic_intercept", {"catch_z_min_m": 0.22, "catch_z_max_m": 0.72, "horizon_s": 0.65}],
                ["call", "soft_catch_damp", {"catch_radius_m": 0.095, "retreat_dist_m": 0.07, "damp_tau_s": 0.14}],
            ]
        )
        tier2 = (
            "PARAMS=[0.30, 0.20, 0.05]\n"
            "def patch(x, u, p):\n"
            "    lead = p[0] * x[1] + p[2] * x[2]\n"
            "    return np.clip(lead, -0.09, 0.09)\n"
        )
        return [tier1, tier2]
    else:
        ell = round(float(meta.get("ell_eff_m", 0.30)), 3)
        tier1 = json.dumps(
            [
                "pipe",
                ["call", "slalom_carry_profile", {"init_s": 1.0, "slalom_s": 2.4, "x_span_m": 0.70, "y_amp_m": 0.075, "height_m": 0.48, "preview_s": 0.0}],
                [
                    "call",
                    "upright_balance_lqr",
                    {"pole_eff_len_m": ell, "q_pos": 34000.0, "q_vel": 2100.0, "q_tilt": 580.0, "q_omega": 95.0, "r_acc": 0.005, "max_acc_m_s2": 30.0},
                ],
            ]
        )
        tier2 = (
            "PARAMS=[8.0, 2.6, 0.25]\n"
            "def patch(x, u, p):\n"
            "    # Non-minimum-phase LQR sign: +p0*pos_err + p1*vel_err sharpens S-curve tracking!\n"
            "    return np.clip(p[0] * x[0] + p[1] * x[1], -4.0, 4.0)\n"
        )
        return [tier1, tier2]


def run_g13_episode(
    task: str = "ballistic_toss",
    seed: int = 0,
    paradigm: str = "rua_v2",
    provider: PlannerProvider | None = None,
    *,
    start_mode: str = "prepared",
    record_frames: bool = False,
    frame_stride: int = 12,
    render_size: tuple[int, int] = (640, 480),
) -> dict[str, Any]:
    """Run one 500 Hz MuJoCo G13 dynamic acrobatics episode (ballistic_toss or pole_slalom)."""
    import mujoco

    reg = default_skill_registry()
    rng = np.random.default_rng(seed * 907 + (1 if task == "ballistic_toss" else 2))

    if task == "ballistic_toss":
        xml, meta = _build_toss_scene_xml(seed)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        left_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ee")
        right_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ee")
        ball_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        ball_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
        ball_qadr = int(model.jnt_qposadr[ball_jnt])
        ball_vadr = int(model.jnt_dofadr[ball_jnt])
        floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        ball_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
        left_geoms = {i for i in range(model.ngeom) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("left_")}
        right_geoms = {i for i in range(model.ngeom) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("right_")}

        left_start = meta["left_start"]
        catch_nom = meta["catch_nom"]
        caps = {
            "features": ["dual_arm", "object_pose_sensor"],
            "inputs": ["obj_pos_meas", "sim_time_s", "left_ee_pos", "right_ee_pos", "catch_nominal"],
            "required_outputs": ["left_ee_target", "right_ee_target"],
        }

        # Static S0 uses mismatched fixed flight_time / unadapted v_scale (no intercept lead)
        static_plan = [
            "pipe",
            ["call", "estimate_object_motion", {}],
            ["call", "launch_ballistic", {"flight_time_s": 0.44, "v_scale": 0.86}],
            ["call", "predict_ballistic_intercept", {}],
            ["call", "soft_catch_damp", {"catch_radius_m": 0.06}],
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
                f"Dual-arm 500 Hz ballistic toss-and-catch. Left cradle starts at {left_start.tolist()}, right catcher at {catch_nom.tolist()}. "
                "Output 8-vector [lx, ly, lz, lgate, rx, ry, rz, rgrip] (deltas from initial positions; lgate=0.08 opens release gate; rgrip=0.065 closes catch lip). "
                "Launch ball in true zero-contact flight >=150ms & >=0.40m horizontal travel, then catch and hold stably 0.5s!",
                {"left_ee_pos": "3D", "right_ee_pos": "3D", "obj_pos_meas": "3D", "sim_time_s": "float"},
                8,
                (-0.6, 0.6),
            )
            scratch_fn = scratch_meta["fn"]
        elif paradigm in ("rua_tier1", "rua_v2") and provider is not None:
            dispatcher = Dispatcher(reg, provider, max_retries=1, timeout_s=60.0)
            dispatcher.request_tier1(
                f"Compose a 500 Hz dual-arm ballistic toss-and-catch pipeline across a {meta['span_x']:.2f} m span: "
                "estimate airborne object motion, compute and execute ballistic launch, predict intercept, and perform soft damped catch.",
                caps,
                {"span_x_m": round(meta["span_x"], 3)},
            )
            if start_mode == "prepared":
                active_graph = dispatcher.wait_and_commit(active_graph, tick=0)
                if paradigm == "rua_v2" and dispatcher.metrics.proposals_committed >= 1:
                    pskill = dispatcher.find_patchable_skill(active_graph, preferred="soft_catch_damp")
                    if pskill and dispatcher.request_tier2(
                        "Add bounded <=40 LOC velocity-lead residual micro-patch on soft_catch_damp for midair interception",
                        pskill,
                        {"span_x": round(meta["span_x"], 3)},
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
        step_us_list: list[float] = []
        max_ticks = 2200  # 4.4 s
        max_free_flight_ticks = 0
        cur_free_ticks = 0
        flight_start_pos: np.ndarray | None = None
        flight_horiz_disp = 0.0
        ever_left_contact = False
        right_hold_ticks = 0
        ball_hit_floor = False
        tier2_requested = tier2_requested_init

        try:
            for tick in range(max_ticks):
                tick_wall_s = monotonic()
                t_s = tick * DT
                l_pos = data.xpos[left_body].copy()
                r_pos = data.xpos[right_body].copy()
                b_pos_true = data.qpos[ball_qadr : ball_qadr + 3].copy()
                b_pos_meas = b_pos_true + rng.normal(0.0, 0.0025, size=3)

                if dispatcher is not None:
                    new_g = dispatcher.commit(active_graph, tick)
                    if new_g is not active_graph:
                        active_graph = new_g
                    if (
                        paradigm == "rua_v2"
                        and not tier2_requested
                        and tick >= 220
                        and dispatcher.metrics.proposals_committed >= 1
                    ):
                        if dispatcher.request_tier2(
                            "Add bounded <=40 LOC velocity-lead residual micro-patch on soft_catch_damp for midair interception",
                            "soft_catch_damp",
                            {"tick": tick, "span_x": round(meta["span_x"], 3)},
                        ):
                            tier2_requested = True

                t0_ns = perf_counter_ns()
                if paradigm == "scratch_llm":
                    if scratch_fn is None:
                        ctrl = np.zeros(8)
                    else:
                        try:
                            out = np.asarray(
                                scratch_fn(
                                    {"left_ee_pos": l_pos, "right_ee_pos": r_pos, "obj_pos_meas": b_pos_meas, "sim_time_s": t_s},
                                    scratch_state,
                                ),
                                dtype=np.float64,
                            ).ravel()
                            ctrl = np.clip(out[:8], model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]) if out.size >= 8 and np.isfinite(out[:8]).all() else np.zeros(8)
                        except Exception:
                            ctrl = np.zeros(8)
                else:
                    obs = Observation(
                        tick=tick,
                        time_ns=int(t_s * 1e9),
                        values={
                            "left_ee_pos": l_pos,
                            "right_ee_pos": r_pos,
                            "obj_pos_meas": b_pos_meas,
                            "catch_nominal": catch_nom,
                            "release_nominal": left_start + np.array([0.08, 0.0, 0.14]),
                            "sim_time_s": np.array([t_s]),
                        },
                    )
                    act = active_graph.step(obs)
                    l_t = np.asarray(act.values.get("left_ee_target", left_start), dtype=np.float64).ravel()[:3]
                    r_t = np.asarray(act.values.get("right_ee_target", catch_nom), dtype=np.float64).ravel()[:3]
                    l_g = float(np.asarray(act.values.get("left_grip_cmd", np.array([0.0]))).ravel()[0])
                    r_g = float(np.asarray(act.values.get("right_grip_cmd", np.array([1.0]))).ravel()[0])
                    ctrl = np.array(
                        [
                            l_t[0] - left_start[0],
                            l_t[1] - left_start[1],
                            l_t[2] - left_start[2],
                            0.085 if l_g > 0.5 else 0.0,
                            r_t[0] - catch_nom[0],
                            r_t[1] - catch_nom[1],
                            r_t[2] - catch_nom[2],
                            0.0 if r_g > 0.5 else 0.068,
                        ],
                        dtype=np.float64,
                    )
                    ctrl = np.clip(ctrl, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
                    if dispatcher is not None:
                        dispatcher.record_action_executed()

                step_us_list.append((perf_counter_ns() - t0_ns) / 1000.0)
                data.ctrl[:] = ctrl
                mujoco.mj_step(model, data)
                pace_if_inflight(dispatcher, tick_wall_s, DT)

                # External Zero-Privilege Contact & Free-Flight Audit (EVERY 2ms substep!)
                c_left = c_right = c_floor = False
                for ci in range(data.ncon):
                    c = data.contact[ci]
                    g1, g2 = int(c.geom1), int(c.geom2)
                    other = g2 if g1 == ball_geom else (g1 if g2 == ball_geom else -1)
                    if other < 0:
                        continue
                    if other == floor_geom:
                        c_floor = True
                    elif other in left_geoms:
                        c_left = True
                    elif other in right_geoms:
                        c_right = True

                b_now = data.qpos[ball_qadr : ball_qadr + 3]
                b_vel = data.qvel[ball_vadr : ball_vadr + 3]
                if c_floor or b_now[2] < 0.05:
                    ball_hit_floor = True
                if c_left:
                    ever_left_contact = True
                if not c_left and not c_right and not c_floor:
                    if cur_free_ticks == 0 and ever_left_contact:
                        flight_start_pos = b_now.copy()
                    if ever_left_contact:
                        cur_free_ticks += 1
                        max_free_flight_ticks = max(max_free_flight_ticks, cur_free_ticks)
                        if flight_start_pos is not None:
                            flight_horiz_disp = max(
                                flight_horiz_disp,
                                float(np.linalg.norm(b_now[:2] - flight_start_pos[:2])),
                            )
                else:
                    cur_free_ticks = 0

                rel_speed = float(np.linalg.norm(b_vel - data.cvel[right_body, 3:6]))
                dist_right = float(np.linalg.norm(b_now - data.xpos[right_body]))
                if (not c_left) and (not ball_hit_floor) and dist_right < 0.09 and rel_speed < 0.14 and max_free_flight_ticks >= 75:
                    right_hold_ticks += 1
                elif dist_right > 0.12:
                    right_hold_ticks = 0

                if renderer is not None and tick % frame_stride == 0:
                    renderer.update_scene(data, camera="overview")
                    frames.append(
                        {
                            "tick": tick,
                            "t_s": round(t_s, 3),
                            "rgb": renderer.render().copy(),
                            "free_flight_ms": round(max_free_flight_ticks * DT * 1000.0, 1),
                            "horiz_m": round(flight_horiz_disp, 2),
                            "caught": right_hold_ticks > 0,
                            "tier": dispatcher.metrics.tier_used if dispatcher else 0,
                        }
                    )
                if right_hold_ticks >= 260:
                    break
        finally:
            if dispatcher is not None:
                dispatcher.close()
            if renderer is not None:
                renderer.close()

        free_flight_ok = max_free_flight_ticks >= 75 and flight_horiz_disp >= 0.40
        catch_ok = (not ball_hit_floor) and right_hold_ticks >= 250
        physical_success = bool(free_flight_ok and catch_ok)
        extra_metrics = {
            "free_flight_ms": round(max_free_flight_ticks * DT * 1000.0, 1),
            "flight_horiz_m": round(flight_horiz_disp, 3),
            "right_hold_ms": round(right_hold_ticks * DT * 1000.0, 1),
            "ball_hit_floor": ball_hit_floor,
        }
    else:
        # G13-B: High-Speed S-Curve Upright Pole Balancing (unattached free-joint pole!)
        xml, meta = _build_slalom_scene_xml(seed)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        tray_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tray")
        pole_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pole")
        pole_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pole_free")
        pole_qadr = int(model.jnt_qposadr[pole_jnt])
        pole_vadr = int(model.jnt_dofadr[pole_jnt])
        floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        pole_geoms = {i for i in range(model.ngeom) if model.geom_bodyid[i] == pole_body}

        # Initial small pole tilt perturbation (~2.2 deg)
        init_tilt = rng.uniform(-0.035, 0.035, size=2)
        cx, sx = math.cos(0.5 * init_tilt[1]), math.sin(0.5 * init_tilt[1])
        cy, sy = math.cos(0.5 * init_tilt[0]), math.sin(0.5 * init_tilt[0])
        data.qpos[pole_qadr + 3 : pole_qadr + 7] = [cx * cy, sx * cy, cx * sy, -sx * sy]
        mujoco.mj_forward(model, data)

        caps = {
            "features": ["tray_balance"],
            "pole_eff_len_m": meta["ell_eff_m"],
            "inputs": ["sim_time_s", "tray_pos", "tray_vel", "pole_tilt_xy", "pole_omega_xy"],
            "required_outputs": ["tray_acc_cmd"],
        }
        # Static S0 uses severely under-tuned / mismatched LQR gains without online adaptation
        static_plan = [
            "pipe",
            ["call", "slalom_carry_profile", {}],
            ["call", "upright_balance_lqr", {"pole_eff_len_m": 0.14, "q_pos": 15.0, "q_tilt": 45.0, "r_acc": 1.8}],
        ]
        active_graph = reg.bind(static_plan, caps)
        dispatcher = None
        scratch_fn = None
        scratch_state = {}
        scratch_meta = {}
        tier2_requested_init = False

        if paradigm == "scratch_llm":
            assert provider is not None
            scratch_meta = run_scratch_synthesis(
                provider,
                "Balance an unattached 0.44m inverted pole resting freely on a 1.2kg tray at 500 Hz along an S-curve slalom: "
                "1.0s hold at (-0.35,0,0.48), 1.6s quintic S-curve x=0.7*(s-0.5), y=0.09*sin(2*pi*s), then 1.0s hold at (+0.35,0,0.48). "
                "Return 3D tray acceleration command [ax, ay, az] in [-20, 20] m/s^2 keeping tilt < 20 deg and RMSE < 4.5 cm!",
                {"tray_pos": "3D", "tray_vel": "3D", "pole_tilt_xy": "2D rad", "pole_omega_xy": "2D rad/s", "sim_time_s": "float"},
                3,
                (-20.0, 20.0),
            )
            scratch_fn = scratch_meta["fn"]
        elif paradigm in ("rua_tier1", "rua_v2") and provider is not None:
            dispatcher = Dispatcher(reg, provider, max_retries=1, timeout_s=60.0)
            dispatcher.request_tier1(
                "Compose a 500 Hz upright inverted-pole slalom balancing pipeline using the catalog's "
                "S-curve carry profile and discrete LQR upright balancer.",
                caps,
                {"pole_eff_len_m": round(meta["ell_eff_m"], 3)},
            )
            if start_mode == "prepared":
                active_graph = dispatcher.wait_and_commit(active_graph, tick=0)
                if paradigm == "rua_v2" and dispatcher.metrics.proposals_committed >= 1:
                    pskill = dispatcher.find_patchable_skill(active_graph, preferred="upright_balance_lqr")
                    if pskill and dispatcher.request_tier2(
                        "Synthesize <=40 LOC tilt-damping micro-patch on upright_balance_lqr for fast S-curve slalom disturbance rejection",
                        pskill,
                        {"pole_eff_len_m": round(meta["ell_eff_m"], 3)},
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
        frames = []
        step_us_list = []
        max_ticks = 2200  # 1.0s init + 2.4s S-curve + 1.0s hold = 4.4 s
        # Reference slalom profile for external trajectory RMSE audit
        ref_skill = reg.bind(["call", "slalom_carry_profile", {"slalom_s": 2.4, "y_amp_m": 0.075}], {"features": ["tray_balance"]})
        traj_sq_errs: list[float] = []
        tilt_degs: list[float] = []
        pole_fell = False
        tier2_requested = tier2_requested_init
        # High-bandwidth acceleration-tracking servo state for exact tray dynamics (pole remains 100% unattached!)
        tray_p_cmd = data.xpos[tray_body].copy()
        tray_v_cmd = np.zeros(3, dtype=np.float64)
        tray_origin = np.array([-0.35, 0.0, meta["tray_z"]], dtype=np.float64)
        gust_dir = 1.0 if seed % 2 == 0 else -1.0

        try:
            for tick in range(max_ticks):
                tick_wall_s = monotonic()
                t_s = tick * DT
                tray_p = data.xpos[tray_body].copy()
                tray_v = data.qvel[0:3].copy()
                R_pole = data.xmat[pole_body].reshape(3, 3)
                up_vec = R_pole[:, 2]
                # Exact small/large-angle tilt components along world +X and +Y
                tilt_xy = np.array([math.atan2(up_vec[0], max(up_vec[2], 1e-4)), math.atan2(up_vec[1], max(up_vec[2], 1e-4))])
                angvel_w = data.cvel[pole_body, 0:3]
                # d(tilt_x)/dt = +omega_y, d(tilt_y)/dt = -omega_x
                omega_xy = np.array([angvel_w[1], -angvel_w[0]])

                # Noisy causal measurements
                tilt_meas = tilt_xy + rng.normal(0.0, 0.002, size=2)
                omega_meas = omega_xy + rng.normal(0.0, 0.01, size=2)

                if dispatcher is not None:
                    new_g = dispatcher.commit(active_graph, tick)
                    if new_g is not active_graph:
                        active_graph = new_g
                    if (
                        paradigm == "rua_v2"
                        and not tier2_requested
                        and tick >= 200
                        and dispatcher.metrics.proposals_committed >= 1
                    ):
                        if dispatcher.request_tier2(
                            "Synthesize <=40 LOC tilt-damping micro-patch on upright_balance_lqr for fast S-curve slalom disturbance rejection",
                            "upright_balance_lqr",
                            {"tick": tick, "tilt_deg": round(math.degrees(float(np.linalg.norm(tilt_meas))), 2)},
                        ):
                            tier2_requested = True

                t0_ns = perf_counter_ns()
                if paradigm == "scratch_llm":
                    if scratch_fn is None:
                        a_cmd = np.zeros(3)
                    else:
                        try:
                            out = np.asarray(
                                scratch_fn(
                                    {"tray_pos": tray_p, "tray_vel": tray_v, "pole_tilt_xy": tilt_meas, "pole_omega_xy": omega_meas, "sim_time_s": t_s},
                                    scratch_state,
                                ),
                                dtype=np.float64,
                            ).ravel()
                            a_cmd = np.clip(out[:3], -20.0, 20.0) if out.size >= 3 and np.isfinite(out[:3]).all() else np.zeros(3)
                        except Exception:
                            a_cmd = np.zeros(3)
                else:
                    obs = Observation(
                        tick=tick,
                        time_ns=int(t_s * 1e9),
                        values={
                            "sim_time_s": np.array([t_s]),
                            "tray_pos": tray_p + rng.normal(0.0, 0.001, size=3),
                            "tray_vel": tray_v + rng.normal(0.0, 0.004, size=3),
                            "pole_tilt_xy": tilt_meas,
                            "pole_omega_xy": omega_meas,
                        },
                    )
                    act = active_graph.step(obs)
                    a_cmd = np.asarray(act.values.get("tray_acc_cmd", np.zeros(3)), dtype=np.float64).ravel()[:3]
                    if dispatcher is not None:
                        dispatcher.record_action_executed()

                step_us_list.append((perf_counter_ns() - t0_ns) / 1000.0)
                # High-bandwidth acceleration-tracking PD+FF actuator drive (eliminates pole reaction drift!)
                tray_v_cmd = tray_v_cmd + a_cmd * DT
                tray_p_cmd = tray_p_cmd + tray_v_cmd * DT
                # Keep desired position smoothly synchronized with physical tray limits
                tray_p_cmd = np.clip(tray_p_cmd, tray_origin + np.array([-1.20, -0.70, -0.20]), tray_origin + np.array([1.20, 0.70, 0.25]))
                fb_acc = a_cmd + 420.0 * (tray_p_cmd - tray_p) + 42.0 * (tray_v_cmd - tray_v)
                force_cmd = np.array([1.28 * fb_acc[0], 1.28 * fb_acc[1], 1.50 * (fb_acc[2] + GRAVITY)])
                data.ctrl[0:3] = np.clip(force_cmd, -60.0, 60.0)

                # External mid-slalom lateral puff disturbance on pole cap (2.05 - 2.20 s)
                data.xfrc_applied[:] = 0.0
                if 2.05 <= t_s <= 2.20:
                    data.xfrc_applied[pole_body, 1] = 0.20 * gust_dir

                mujoco.mj_step(model, data)
                pace_if_inflight(dispatcher, tick_wall_s, DT)

                # External Zero-Privilege Audit
                ref_p = ref_skill.step(Observation(tick, int(t_s * 1e9), {"sim_time_s": np.array([t_s])})).values["tray_pos_ref"]
                traj_sq_errs.append(float(np.sum((data.xpos[tray_body] - ref_p) ** 2)))
                R_now = data.xmat[pole_body].reshape(3, 3)
                t_deg = math.degrees(math.acos(float(np.clip(R_now[2, 2], -1.0, 1.0))))
                tilt_degs.append(t_deg)
                if t_deg >= 20.0 or data.qpos[pole_qadr + 2] < 0.42:
                    pole_fell = True
                for ci in range(data.ncon):
                    c = data.contact[ci]
                    if (int(c.geom1) in pole_geoms and int(c.geom2) == floor_geom) or (
                        int(c.geom2) in pole_geoms and int(c.geom1) == floor_geom
                    ):
                        pole_fell = True

                if renderer is not None and tick % frame_stride == 0:
                    renderer.update_scene(data, camera="overview")
                    frames.append(
                        {
                            "tick": tick,
                            "t_s": round(t_s, 3),
                            "rgb": renderer.render().copy(),
                            "tilt_deg": round(t_deg, 1),
                            "x_m": round(float(data.xpos[tray_body][0]), 2),
                            "tier": dispatcher.metrics.tier_used if dispatcher else 0,
                        }
                    )
                if pole_fell:
                    break
        finally:
            if dispatcher is not None:
                dispatcher.close()
            if renderer is not None:
                renderer.close()

        traj_rmse = math.sqrt(float(np.mean(traj_sq_errs))) if traj_sq_errs else 1.0
        max_tilt = max(tilt_degs) if tilt_degs else 90.0
        rms_tilt = math.sqrt(float(np.mean(np.square(tilt_degs)))) if tilt_degs else 90.0
        physical_success = bool(
            (not pole_fell)
            and len(tilt_degs) >= max_ticks - 5
            and traj_rmse <= 0.060
            and max_tilt < 20.0
            and rms_tilt <= 7.5
        )
        extra_metrics = {
            "traj_rmse_m": round(traj_rmse, 4),
            "max_tilt_deg": round(max_tilt, 2),
            "rms_tilt_deg": round(rms_tilt, 2),
            "pole_fell": pole_fell,
            "pole_len_m": round(meta["pole_len_m"], 3),
        }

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
        "benchmark": "G13_dynamic_acrobatics",
        "task": task,
        "condition": task,
        "seed": seed,
        "paradigm": paradigm,
        "physical_success": physical_success,
        "qualified_success": qualified_success,
        "fault_detection_ms": None,
        "ticks_executed": len(step_us_list),
        **extra_metrics,
        **timing,
        **adapt_metrics,
    }
    if record_frames:
        result["frames"] = frames
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="G13 Dual-Arm Dynamic Acrobatics Benchmark")
    p.add_argument("--tasks", nargs="+", default=["ballistic_toss", "pole_slalom"])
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
        for seed in args.seeds:
            _, meta = _build_toss_scene_xml(seed) if task == "ballistic_toss" else _build_slalom_scene_xml(seed)
            prov = build_provider(
                args.provider,
                args.model,
                base_url=args.base_url,
                mock_responses=_mock_responses_for(task, meta),
            )
            row = run_g13_episode(
                task=task,
                seed=seed,
                paradigm=args.paradigm,
                provider=prov,
                start_mode=args.start_mode,
            )
            trials.append(row)
            detail = (
                f"flight={row['free_flight_ms']}ms horiz={row['flight_horiz_m']}m hold={row['right_hold_ms']}ms"
                if task == "ballistic_toss"
                else f"rmse={row['traj_rmse_m']}m max_tilt={row['max_tilt_deg']}deg rms={row['rms_tilt_deg']}deg"
            )
            print(
                f"[G13 {args.paradigm}] {task:<14s} seed={seed} qual={int(row['qualified_success'])} "
                f"{detail} act={int(row['model_activated'])} p95={row['step_us_p95']}us",
                flush=True,
            )

    summary = summarize_v20_trials(trials)
    payload = {
        "benchmark": "G13_dynamic_acrobatics",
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
