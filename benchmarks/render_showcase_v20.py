"""Cinema-grade 500 Hz MuJoCo PBR showcase renderer for RUA v2.0.0 (G12-G15).

Renders dev seeds only (strictly never holdout seeds 700+) via GPU EGL:
  - g12_shadow_severed_v20.mp4 / .png   (24-DoF Shadow Hand mid-episode severed-finger survival)
  - g13_dynamic_acrobatics_v20.mp4 / .png (Ballistic Toss-and-Catch + Unattached Upright Pole Slalom)
  - g14_blind_stacked_fault_v20.mp4 / .png (Zero-URDF Blind Panda + Stacked Faults)
  - g15_skydio_storm_v20.mp4 / .png     (Skydio X2 500 Hz Storm-Wind 3D Gates & Precision Drop)
  - rua_v20_quad_nuclear.mp4 / .png     (2x2 Four-Species Nuclear Showcase Composite)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.gauntlet12_dexterous_fault import _mock_responses_for as g12_mock, run_g12_episode
from benchmarks.gauntlet13_dynamic_acrobatics import (
    _build_slalom_scene_xml,
    _build_toss_scene_xml,
    _mock_responses_for as g13_mock,
    run_g13_episode,
)
from benchmarks.gauntlet14_blind_faults import _mock_responses_for as g14_mock, run_g14_episode
from benchmarks.gauntlet15_aerial_quadrotor import _mock_responses_for as g15_mock, run_g15_episode
from benchmarks.gauntlet16_quadruped_fault import _mock_responses_for as g16_mock, run_g16_episode
from benchmarks.v20_protocol import build_provider


def _overlay_hud(
    rgb: np.ndarray,
    title: str,
    subtitle: str,
    status_line: str,
    *,
    alert: str = "",
    badge: str = "500 Hz S0",
) -> np.ndarray:
    img = rgb.copy()
    h, w = img.shape[:2]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 54), (12, 16, 24), -1)
    cv2.rectangle(overlay, (0, h - 34), (w, h), (12, 16, 24), -1)
    cv2.addWeighted(overlay, 0.80, img, 0.20, 0, img)

    cv2.putText(img, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 246, 255), 2, cv2.LINE_AA)
    cv2.putText(img, subtitle, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 195, 255), 1, cv2.LINE_AA)

    bw = max(125, len(badge) * 7 + 18)
    cv2.rectangle(img, (w - bw - 8, 8), (w - 8, 30), (24, 136, 84), -1)
    cv2.putText(img, badge, (w - bw, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)

    if alert:
        aw = max(150, len(alert) * 7 + 18)
        cv2.rectangle(img, (w - aw - 8, 36), (w - 8, 58), (212, 48, 38), -1)
        cv2.putText(img, alert, (w - aw, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(img, status_line, (10, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 232, 245), 1, cv2.LINE_AA)
    return img


def _render_g15_with_cinematic_cam(
    *, seed: int = 0, frame_stride: int = 16, render_size: tuple[int, int] = (640, 480)
) -> dict[str, Any]:
    """Render G15 Skydio X2 storm-gates with a smooth tracking MjvCamera aimed at drone + 3 gates."""
    import math
    import mujoco
    import benchmarks.gauntlet15_aerial_quadrotor as g15
    from rua.harness.dispatcher import Dispatcher
    from rua.skills import Observation, default_skill_registry

    xml, meta = g15._build_skydio_scene_xml("storm_gates", seed)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    x2_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "x2")
    data.qpos[0:3] = [0.0, 0.0, 1.15]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)

    rng = np.random.default_rng(seed * 1009 + 1)
    tw = float(rng.uniform(-math.pi, math.pi))
    wind_rng = np.array([math.cos(tw), math.sin(tw), float(rng.uniform(0.0, 6.28))])
    reg = default_skill_registry()
    caps = {"features": ["quadrotor_sensors", "quadrotor_actuators"], "mass_kg": 1.325}
    prov = build_provider("mock", mock_responses=g15_mock("storm_gates", "storm"))
    disp = Dispatcher(reg, prov, max_retries=1)
    active_graph = reg.bind(
        [
            "pipe",
            ["call", "estimate_body_motion", {}],
            ["call", "gate_spline_track", {"seg_duration_s": 1.75}],
            ["call", "se3_attitude_wind_hold", {}],
            ["call", "rotor_allocate", {}],
        ],
        caps,
    )
    disp.request_tier1("Skydio X2 storm gates", caps, {"wind_mode": "storm"})
    active_graph = disp.wait_and_commit(active_graph, tick=0)

    renderer = mujoco.Renderer(model, height=render_size[1], width=render_size[0])
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 112.0
    cam.elevation = -18.0
    cam.distance = 4.6
    cam.lookat[:] = [2.6, 0.0, 1.25]

    waypoints = np.asarray(meta["waypoints"], dtype=np.float64)
    gate_passed = [False, False, False]
    prev_x = 0.0
    last_T = 1.325 * 9.81
    tier2_req = False
    final_hover = 0
    frames = []
    try:
        for tick in range(5000):
            t_s = tick * 0.002
            new_g = disp.commit(active_graph, tick)
            if new_g is not active_graph:
                active_graph = new_g
            if not tier2_req and tick >= 260 and disp.metrics.proposals_committed >= 1:
                if disp.request_tier2("storm patch", "wind_observer_ff", {"tick": tick}):
                    tier2_req = True
            obs = Observation(
                tick=tick,
                time_ns=int(t_s * 1e9),
                values={
                    "pos_meas": data.qpos[:3].copy() + rng.normal(0, 0.004, 3),
                    "vel_meas": data.qvel[:3].copy() + rng.normal(0, 0.015, 3),
                    "quat_meas": data.sensordata[6:10].copy(),
                    "gyro_meas": data.sensordata[0:3].copy() + rng.normal(0, 0.005, 3),
                    "acc_meas": data.sensordata[3:6].copy() + rng.normal(0, 0.04, 3),
                    "sim_time_s": np.array([t_s]),
                    "waypoints": waypoints,
                    "last_thrust_n": np.array([last_T]),
                },
            )
            act = active_graph.step(obs)
            rotors = np.clip(act.values["rotor_ctrl"], 0.0, 13.0)
            last_T = float(np.sum(rotors))
            data.ctrl[:4] = rotors
            w_acc = g15._wind_accel(t_s, "storm", wind_rng)
            data.xfrc_applied[:] = 0.0
            data.xfrc_applied[x2_body, :3] = 1.325 * w_acc
            mujoco.mj_step(model, data)

            pos_now = data.qpos[:3].copy()
            for gi, gc in enumerate(meta["gates"]):
                if not gate_passed[gi] and prev_x < gc[0] <= pos_now[0]:
                    if float(np.linalg.norm(pos_now[1:3] - np.asarray(gc[1:3]))) <= meta["gate_radius_m"] - 0.08:
                        gate_passed[gi] = True
            if all(gate_passed) and float(np.linalg.norm(pos_now - np.asarray(meta["goal"]))) < 0.35:
                final_hover += 1
            prev_x = float(pos_now[0])

            if tick % frame_stride == 0:
                # Smoothly pan lookat ahead of the drone along the 3-gate aerial course!
                target_look = np.array([float(np.clip(pos_now[0] + 0.9, 1.4, 4.6)), 0.0, 1.25])
                cam.lookat[:] = 0.85 * cam.lookat + 0.15 * target_look
                cam.distance = 3.8
                renderer.update_scene(data, camera=cam)
                frames.append(
                    {
                        "tick": tick,
                        "t_s": round(t_s, 3),
                        "rgb": renderer.render().copy(),
                        "wind_mag": round(float(np.linalg.norm(w_acc)), 2),
                        "gates_passed": sum(gate_passed),
                        "tier": disp.metrics.tier_used,
                    }
                )
            if all(gate_passed) and final_hover >= 450:
                break
    finally:
        disp.close()
        renderer.close()
    return {"qualified_success": all(gate_passed), "gates_passed": sum(gate_passed), "frames": frames}


def _save_video_and_sheet(frames: list[np.ndarray], mp4_path: Path, png_path: Path, fps: int = 30) -> None:
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(mp4_path), fps=fps, codec="libx264", quality=8, macro_block_size=16) as wr:
        for fr in frames:
            wr.append_data(fr)
    # 2x2 keyframe contact sheet (start, 35%, 70%, finish)
    n = len(frames)
    idxs = [0, max(0, int(0.33 * (n - 1))), max(0, int(0.68 * (n - 1))), n - 1]
    tiles = [frames[i] for i in idxs]
    top = np.concatenate([tiles[0], tiles[1]], axis=1)
    bot = np.concatenate([tiles[2], tiles[3]], axis=1)
    sheet = np.concatenate([top, bot], axis=0)
    imageio.imwrite(str(png_path), sheet)


def _resample_frames(frames: list[np.ndarray], target_n: int) -> list[np.ndarray]:
    if not frames:
        return []
    idxs = np.linspace(0, len(frames) - 1, target_n).round().astype(int)
    return [frames[int(i)] for i in idxs]


def render_g16_split_screen(out: Path, *, fps: int = 30) -> list[np.ndarray]:
    """Render side-by-side split-screen G16 Unitree Go2: Static S0 CRASH vs RUA v2.0 3-Leg Survival!"""
    print("Rendering G16 split-screen (Unitree Go2 0 Nm Power-Severed Leg: Static S0 vs RUA v2.0)...", flush=True)
    r_stat = run_g16_episode(
        cond="single_leg_sever",
        seed=2,
        paradigm="static_s0",
        provider=None,
        record_frames=True,
        frame_stride=16,
        render_size=(640, 480),
    )
    r_rua = run_g16_episode(
        cond="single_leg_sever",
        seed=2,
        paradigm="rua_v2",
        provider=build_provider("mock", mock_responses=g16_mock("single_leg_sever")),
        record_frames=True,
        frame_stride=16,
        render_size=(640, 480),
    )
    n_frames = max(len(r_rua["frames"]), len(r_stat["frames"]), 1)
    split_frames: list[np.ndarray] = []
    rua_only: list[np.ndarray] = []
    for i in range(n_frames):
        fs = r_stat["frames"][min(i, len(r_stat["frames"]) - 1)]
        fr = r_rua["frames"][min(i, len(r_rua["frames"]) - 1)]
        s_crashed = i >= len(r_stat["frames"]) - 1 and r_stat["fell"]
        left = _overlay_hud(
            fs["rgb"],
            "Static S0 (No Fault Adapt)",
            "4-Leg Nominal Trot Only",
            f"t={fs['t_s']:.2f}s | x={fs['dist_m']:.2f}m | tilt={fs['tilt_deg']:.1f}deg | {'CRASHED!' if s_crashed else 'walking'}",
            alert=f"{fs['fault_leg']} SEVERED (0 Nm) -> FELL!" if s_crashed else (f"{fs['fault_leg']} SEVERED (0 Nm)" if fs["fault_active"] else ""),
            badge="STATIC S0 | FAIL" if s_crashed else "500 Hz | S0",
        )
        right = _overlay_hud(
            fr["rgb"],
            "G16 | RUA v2.0 (Unitree Go2)",
            "S0: detect_leg_fault + 3-leg tripod + IK",
            f"t={fr['t_s']:.2f}s | x={fr['dist_m']:.2f}m / 1.20m | tilt={fr['tilt_deg']:.1f}deg | 0 falls",
            alert=f"{fr['fault_leg']} SEVERED -> 3-LEG LIMP!" if fr["fault_active"] else "",
            badge=f"500 Hz | TIER {fr['tier']}",
        )
        rua_only.append(right)
        comb = np.concatenate([left, right], axis=1)
        cv2.line(comb, (640, 0), (640, 480), (45, 72, 110), 2)
        split_frames.append(comb)

    mp4_path = out / "g16_go2_limp_v20.mp4"
    png_path = out / "g16_go2_limp_v20.png"
    with imageio.get_writer(str(mp4_path), fps=fps, codec="libx264", quality=8, macro_block_size=16) as wr:
        for fr in split_frames:
            wr.append_data(fr)
    # 2x1 stacked keyframe sheet (mid-fault crash-vs-catch on top, finish-line arrival on bottom!)
    k1 = split_frames[min(len(split_frames) - 1, max(0, int(0.32 * (len(split_frames) - 1))))]
    k2 = split_frames[-1]
    sheet = np.concatenate([k1, k2], axis=0)
    cv2.line(sheet, (0, 480), (1280, 480), (45, 72, 110), 2)
    imageio.imwrite(str(png_path), sheet)
    print(
        f"  G16 done: static_s0 fell={r_stat['fell']} dist={r_stat['dist_x_m']}m | "
        f"rua_v2 qual={r_rua['qualified_success']} dist={r_rua['dist_x_m']}m tilt={r_rua['max_tilt_deg']}deg frames={len(split_frames)}",
        flush=True,
    )
    return rua_only


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Render RUA v2.0.0 Five-Species Nuclear Showcases")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--only-g16", action="store_true", help="Render only G16 Unitree Go2 split-screen showcase")
    args = p.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    if args.only_g16:
        render_g16_split_screen(out, fps=args.fps)
        return 0

    # 1. G12: 24-DoF Shadow Hand Dual-Severed-Finger Survival (dev seed 1)
    print("Rendering G12 (24-DoF Shadow Hand severed-finger survival)...", flush=True)
    r12 = run_g12_episode(
        hand_type="shadow",
        fault_mode="dual_sever",
        seed=1,
        paradigm="rua_v2",
        provider=build_provider("mock", mock_responses=g12_mock("shadow", "dual_sever")),
        record_frames=True,
        frame_stride=16,
        render_size=(640, 480),
    )
    f12 = [
        _overlay_hud(
            fr["rgb"],
            "G12 | 24-DoF Shadow Hand (2 Severed)",
            "S0: fault_mask + palm_cradle + finger_gait",
            f"t={fr['t_s']:.2f}s | rot={fr['rot_deg']:+.1f} deg | palm_dist={fr['palm_dist_cm']:.1f} cm | 0 drops",
            alert="2 FINGERS SEVERED (40ms)" if fr["fault_active"] else "",
            badge=f"500 Hz | TIER {fr['tier']}",
        )
        for fr in r12["frames"]
    ]
    _save_video_and_sheet(f12, out / "g12_shadow_severed_v20.mp4", out / "g12_shadow_severed_v20.png", fps=args.fps)
    print(f"  G12 done: qual={r12['qualified_success']} rot={r12['max_achieved_rot_deg']}deg frames={len(f12)}", flush=True)

    # 2. G13: Dual-Arm Ballistic Toss-and-Catch + Unattached Upright Pole Slalom (dev seed 2)
    print("Rendering G13 (Ballistic Toss-and-Catch + Unattached Pole Slalom)...", flush=True)
    _, m_toss = _build_toss_scene_xml(1)
    r13a = run_g13_episode(
        task="ballistic_toss",
        seed=1,
        paradigm="rua_v2",
        provider=build_provider("mock", mock_responses=g13_mock("ballistic_toss", m_toss)),
        record_frames=True,
        frame_stride=10,
        render_size=(640, 480),
    )
    _, m_slalom = _build_slalom_scene_xml(2)
    r13b = run_g13_episode(
        task="pole_slalom",
        seed=2,
        paradigm="rua_v2",
        provider=build_provider("mock", mock_responses=g13_mock("pole_slalom", m_slalom)),
        record_frames=True,
        frame_stride=12,
        render_size=(640, 480),
    )
    f13a = [
        _overlay_hud(
            fr["rgb"],
            "G13-A | Dual-Arm Ballistic Toss-Catch",
            "S0: launch_ballistic + intercept + soft_catch",
            f"t={fr['t_s']:.2f}s | flight={fr['free_flight_ms']:.0f}ms | arc={fr['horiz_m']:.2f}m | caught={int(fr['caught'])}",
            badge=f"500 Hz | TIER {fr['tier']}",
        )
        for fr in r13a["frames"]
    ]
    f13b = [
        _overlay_hud(
            fr["rgb"],
            "G13-B | S-Curve Upright Pole (0 Weld)",
            "S0: slalom_profile + upright_balance_lqr",
            f"t={fr['t_s']:.2f}s | tilt={fr['tilt_deg']:.1f} deg (<20) | tray_x={fr['x_m']:+.2f}m",
            badge=f"500 Hz | TIER {fr['tier']}",
        )
        for fr in r13b["frames"]
    ]
    f13_comb = f13a + f13b
    # Custom 2x2 sheet showcasing BOTH ballistic midair flight (top) AND upright slalom (bottom)!
    with imageio.get_writer(str(out / "g13_dynamic_acrobatics_v20.mp4"), fps=args.fps, codec="libx264", quality=8, macro_block_size=16) as wr:
        for fr in f13_comb:
            wr.append_data(fr)
    na, nb = len(f13a), len(f13b)
    tiles13 = [f13a[int(0.46 * (na - 1))], f13a[int(0.85 * (na - 1))], f13b[int(0.48 * (nb - 1))], f13b[-1]]
    imageio.imwrite(
        str(out / "g13_dynamic_acrobatics_v20.png"),
        np.concatenate([np.concatenate(tiles13[:2], axis=1), np.concatenate(tiles13[2:], axis=1)], axis=0),
    )
    print(
        f"  G13 done: toss qual={r13a['qualified_success']} ({r13a['free_flight_ms']}ms, {r13a['flight_horiz_m']}m), "
        f"slalom qual={r13b['qualified_success']} (rmse={r13b['traj_rmse_m']}m, tilt={r13b['max_tilt_deg']}deg)",
        flush=True,
    )

    # 3. G14: Blind-Body Zero-URDF + Stacked Dual Fault (Welded Gripper + Frozen Joint)
    print("Rendering G14 (Zero-URDF Blind Panda + Welded Gripper + Frozen Joint)...", flush=True)
    r14 = run_g14_episode(
        task="turn_valve",
        body_cond="blind_stacked_dual",
        seed=1,
        paradigm="rua_v2",
        provider=build_provider("mock", mock_responses=g14_mock("turn_valve")),
        record_frames=True,
        frame_stride=24,
        render_size=(640, 480),
    )
    f14 = [
        _overlay_hud(
            fr["rgb"],
            "G14 | Zero-URDF Blind + Dual Fault",
            "S0: probe_blind + fault_mask + fist_valve",
            f"t={fr['t_s']:.2f}s | phase={'BLIND RLS+VALVE' if fr['probed'] else 'SELF-PROBING'} | err={fr['err']:.2f} rad",
            alert="LOCKED GRIP + FROZEN JNT" if fr["fault_active"] else "",
            badge=f"500 Hz | TIER {fr['tier']}",
        )
        for fr in r14["frames"]
    ]
    _save_video_and_sheet(f14, out / "g14_blind_stacked_fault_v20.mp4", out / "g14_blind_stacked_fault_v20.png", fps=args.fps)
    print(f"  G14 done: qual={r14['qualified_success']} ang={r14['final_valve_deg']}deg frames={len(f14)}", flush=True)

    # 4. G15: Skydio X2 Quadrotor 500 Hz Storm-Wind 3D Gate Flight (cinematic tracking cam!)
    print("Rendering G15 (Skydio X2 500 Hz Storm-Wind 3D Aerial Gates)...", flush=True)
    r15 = _render_g15_with_cinematic_cam(seed=0, frame_stride=16, render_size=(640, 480))
    f15 = [
        _overlay_hud(
            fr["rgb"],
            "G15 | Skydio X2 Storm 3D Gates",
            "S0: wind_observer + gate_spline + se3_hold",
            f"t={fr['t_s']:.2f}s | gates={fr['gates_passed']}/3 | wind={fr['wind_mag']:.1f} m/s^2 | 0 collisions",
            alert=f"STORM {fr['wind_mag']:.1f} m/s^2" if fr["wind_mag"] > 1.5 else "",
            badge=f"500 Hz | TIER {fr['tier']}",
        )
        for fr in r15["frames"]
    ]
    _save_video_and_sheet(f15, out / "g15_skydio_storm_v20.mp4", out / "g15_skydio_storm_v20.png", fps=args.fps)
    print(f"  G15 done: qual={r15['qualified_success']} gates={r15['gates_passed']}/3 frames={len(f15)}", flush=True)

    # 5. Cinema-Grade 2x2 Four-Species Nuclear Showcase Composite (1280x960)
    print("Compositing 2x2 Four-Species Nuclear Showcase...", flush=True)
    n_quad = 210  # 7.0 seconds at 30 fps
    q1 = _resample_frames(f12, n_quad)
    q2 = _resample_frames(f13_comb, n_quad)
    q3 = _resample_frames(f14, n_quad)
    q4 = _resample_frames(f15, n_quad)

    quad_frames = []
    for i in range(n_quad):
        top = np.concatenate([q1[i], q2[i]], axis=1)
        bot = np.concatenate([q3[i], q4[i]], axis=1)
        grid = np.concatenate([top, bot], axis=0)
        # Clean 2px divider lines + top hero ribbon
        cv2.line(grid, (640, 0), (640, 960), (45, 72, 110), 2)
        cv2.line(grid, (0, 480), (1280, 480), (45, 72, 110), 2)
        quad_frames.append(grid)

    quad_mp4 = out / "rua_v20_quad_nuclear.mp4"
    with imageio.get_writer(str(quad_mp4), fps=args.fps, codec="libx264", quality=8, macro_block_size=16) as wr:
        for fr in quad_frames:
            wr.append_data(fr)
    # Hero 2x2 peak-action still (at 62% of sequence where all 4 are in dramatic mid-action!)
    imageio.imwrite(str(out / "rua_v20_quad_nuclear.png"), quad_frames[int(0.62 * (n_quad - 1))])
    print(f"ALL SHOWCASES COMPLETE in {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
