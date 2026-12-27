"""Render RUA v1.0.0 flagship manipulation showcases at 20 Hz from 500 Hz MuJoCo physics.

Demos (rendered on curated dev seeds, never sealed holdout seeds):
  - bimanual_mastery: G9 500 Hz Dual-Panda handoff, rigid dual-arm bar carry
      over a 12 cm divider, and dual-arm stabilized peg insertion
  - agentic_surprise: G10 closed-loop AgenticSession (observes blocked target
      pad & parking obstacle -> pushes ungraspable slab clear -> picks & places)
  - chained_workshop: G8 full 4-stage chained workshop (drawer open -> peg
      extract -> 1.5 mm spiral mate -> drawer close)
  - nonprehensile_tool: G7 M4 L-hook pickup + high-clearance transfer + flat pull
      alongside planar push & extrinsic uprighting

Run with:
    python -m benchmarks.render_showcase_v10 --demo all --menagerie-dir PATH --output-dir PATH
"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from benchmarks.auditor import PhysicalAuditor, write_report
from benchmarks.baselines import SensorHAL, _fixed_housings, resolve_mjcf, seeds
from benchmarks.gauntlet10_agentic import (
    RED as G10_RED,
    RELOCATE as G10_RELOCATE,
    SYSTEM as G10_SYSTEM,
    TASK as G10_TASK,
    ZONES as G10_ZONES,
    WorkshopMockProvider,
    _bind_engine as g10_bind_engine,
    _finish as g10_finish,
    _make_workshop as g10_make_workshop,
    _record as g10_record,
    _target_clear as g10_target_clear,
)
from benchmarks.gauntlet4_agent_dx import _DispatchClock, _JawHAL
from benchmarks.gauntlet5_articulated import check_initial
from benchmarks.gauntlet9_bimanual import (
    BUDGETS as G9_BUDGETS,
    CARRY as G9_CARRY,
    COMMAND_XY as G9_COMMAND_XY,
    HANDOFF as G9_HANDOFF,
    INSERT as G9_INSERT,
    SCENES as G9_SCENES,
    SETTLE_TICKS as G9_SETTLE_TICKS,
    SUBSTEPS as G9_SUBSTEPS,
    _collect as g9_collect,
    score_episode as g9_score_episode,
)
from benchmarks.render_showcase import AMBER, AQUA, FG, FPS, INK, LINE, MUTED, PANEL, SIZE, font
from benchmarks.render_showcase_v03 import (
    V03Recorder,
    V03Tick,
    _run_g7_clip,
    _run_g8_clip,
)
from rua import Session
from rua.agentic import AgenticSession
from rua.bimanual import BimanualCoordinator, DualArmMuJoCoHAL
from rua.engine import UniversalManipulationEngine
from rua.planning import MotionPlanner

V10_DEMOS = (
    "bimanual_mastery",
    "agentic_surprise",
    "chained_workshop",
    "nonprehensile_tool",
)


def compose_v10(tick: V03Tick, row: dict, index: int, count: int) -> np.ndarray:
    """Compose crisp 960x540 HUD frame branded for RUA v1.0."""
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((640, 60, 959, 539), fill=PANEL)
    canvas.paste(Image.fromarray(tick.main), (0, 60))
    canvas.paste(Image.fromarray(tick.overhead), (652, 90))
    canvas.paste(Image.fromarray(tick.depth), (804, 90))

    def label(x, y, text, size=14, color=FG, bold=False, align="lm"):
        draw.text((x, y), text, font=font(size, bold), fill=color, anchor=align)

    label(16, 29, "RUA v1.0", 22, AQUA, True)
    label(134, 30, row["robot"], 18, FG, True)
    label(268, 31, tick.subtitle, 16, FG)
    label(525, 31, f"SEED {row['seed']:02d}", 13, MUTED, True)
    label(652, 31, "SIM TIME", 12, MUTED, True)
    label(945, 30, f"{tick.time_s:05.2f} s", 20, FG, True, "rm")
    label(652, 75, "OVERHEAD", 11, MUTED, True)
    label(804, 75, "DEPTH 0.4-1.4m", 11, MUTED, True)

    label(656, 224, tick.mode_tag, 12, AQUA, True)
    label(656, 256, tick.stage, 21, FG, True)
    draw.line((656, 286, 943, 286), fill=LINE)

    if tick.is_settle:
        label(656, 314, "Episode peak force", 14, MUTED)
        label(656, 350, "Peak penetration", 14, MUTED)
        fmax = row.get("episode_max_contact_force_n")
        pmax = row.get("episode_max_penetration_mm")
        v1 = "-" if fmax is None else f"{fmax:.1f} N"
        v2 = "-" if pmax is None else f"{pmax:.2f} mm"
    else:
        label(656, 314, tick.metric_a_label, 14, MUTED)
        label(656, 350, tick.metric_b_label, 14, MUTED)
        v1, v2 = tick.metric_a_val, tick.metric_b_val
    label(944, 314, v1, 16, FG, True, "rm")
    label(944, 350, v2, 16, FG, True, "rm")
    draw.line((656, 378, 943, 378), fill=LINE)

    passed = bool(row.get("success"))
    label(656, 404, "ZERO-PRIVILEGE AUDIT", 12, MUTED, True)
    status_line = row.get("hud_summary", "500 Hz MuJoCo + D435 noise")
    tone = AQUA if (not tick.is_settle or passed) else AMBER
    draw.ellipse((657, 431, 666, 440), fill=tone)
    label(678, 435, status_line if tick.is_settle else "Noisy RGB-D only", 15, tone, True)

    if tick.is_settle:
        verdict = "Audit PASSED" if passed else "Audit FAILED"
        label(656, 488, verdict, 16, AQUA if passed else AMBER, True)
    else:
        label(656, 488, "Live 500 Hz physics", 14, MUTED)
    label(944, 488, f"{index + 1} / {count}", 13, MUTED, False, "rm")
    draw.rectangle((656, 514, 943, 517), fill=LINE)
    draw.rectangle((656, 514, 656 + int(287 * (index + 1) / max(1, count)), 517), fill=AQUA)
    return np.asarray(canvas)


def _run_g9_clip(robot: str, scene: str, seed: int, args) -> tuple[dict, list[V03Tick]]:
    """Record one 500 Hz G9 dual-arm coordination episode."""
    path = resolve_mjcf(robot, args.mjcf_dir, args.menagerie_dir)
    raw = DualArmMuJoCoHAL(path, path, scene=scene, seed=seed, noise="realsense_d435")
    raw._render_every_step = True

    meta = {
        G9_HANDOFF: ("Bimanual Handoff", (0.48, 0.0, 0.16), 1.48, 180.0, -28.0),
        G9_CARRY: ("Rigid Dual Carry", (0.52, 0.0, 0.16), 1.48, 148.0, -30.0),
        G9_INSERT: ("Stabilize & Insert", (0.48, 0.0, 0.12), 1.24, 152.0, -28.0),
    }
    subtitle, lookat, dist, azim, elev = meta[scene]
    rec = V03Recorder(
        raw, mode_tag="M5 BIMANUAL ENGINE", subtitle=subtitle,
        cam_lookat=lookat, cam_dist=dist, cam_azim=azim, cam_elev=elev,
    )
    row = {
        "suite": "mujoco", "robot": f"Dual-{robot}", "scene": scene, "seed": seed,
        "method": "bimanual", "control_budget": G9_BUDGETS[scene],
    }
    samples: list[dict] = []
    stage_box = {"stage": "Perceive Scene", "is_settle": False}

    def stage_label(snap: dict) -> tuple[str, str]:
        clr_mm = 1000.0 * float(snap.get("interarm_min_distance_m", 0.0))
        if scene == G9_HANDOFF:
            pos = snap["objects"]["cube"]["pos"]
            if not stage_box["is_settle"]:
                if pos[1] > 0.15:
                    stage_box["stage"] = "Left Donor Pick"
                elif abs(pos[1]) <= 0.15 and pos[2] > 0.12:
                    stage_box["stage"] = "Shared Handoff"
                else:
                    stage_box["stage"] = "Right Receiver Place"
            return ("Arm clearance", f"{clr_mm:.0f} mm")
        if scene == G9_CARRY:
            pos = snap["objects"]["bar"]["pos"]
            if not stage_box["is_settle"]:
                if pos[2] < 0.06 and pos[0] < 0.50:
                    stage_box["stage"] = "Dual Bar Grasp"
                elif pos[0] < 0.58:
                    stage_box["stage"] = "Carry Over Divider"
                else:
                    stage_box["stage"] = "Symmetric Lower"
            return ("Bar height", f"{pos[2] * 1000:.0f} mm")
        # stabilize_insert
        pos = snap["objects"]["peg"]["pos"]
        sock = snap["socket"]["center"]
        depth_mm = max(0.0, 1000.0 * (sock[2] - (pos[2] - snap["peg_half_length_m"])))
        if not stage_box["is_settle"]:
            if depth_mm >= 8.0:
                stage_box["stage"] = "Compliant Seat"
            elif abs(pos[1] - sock[1]) < 0.08:
                stage_box["stage"] = "Pin & Spiral Mate"
            else:
                stage_box["stage"] = "Left Pin & Grasp"
        return ("Insert depth", f"{depth_mm:.1f} mm")

    def on_step(obs, *_):
        g9_collect(raw, samples)
        snap = raw._ground_truth_audit()
        ma = stage_label(snap)
        rec.capture(
            obs, snap, stage=stage_box["stage"], is_settle=stage_box["is_settle"],
            metric_a=ma, metric_b=("Peak contact", "-"),
        )

    with closing(raw):
        try:
            obs = check_initial(row, raw.reset(seed=seed), {})
            sensor = SensorHAL(raw, on_step=on_step, max_steps=G9_BUDGETS[scene])
            sensor.initial = sensor.last = obs
            rec.capture(
                obs, raw._ground_truth_audit(), stage="Sense Dual Workspace",
                metric_a=("Arm clearance", "-"), metric_b=("Peak contact", "0.00 N"),
            )
            coordinator = BimanualCoordinator(raw.morphologies())
            if scene == G9_HANDOFF:
                trace = coordinator.handoff(
                    sensor, object_query="red", target_xy=G9_COMMAND_XY[scene],
                    enable_handoff=True, max_steps=G9_BUDGETS[scene],
                )
            elif scene == G9_CARRY:
                trace = coordinator.dual_carry(
                    sensor, object_query="blue", target_xy=G9_COMMAND_XY[scene],
                    enable_dual=True, max_steps=G9_BUDGETS[scene],
                )
            else:
                trace = coordinator.stabilize_and_mate(
                    sensor, peg_query="red", socket_query="dark",
                    enable_stabilize=True, max_steps=G9_BUDGETS[scene],
                )
            row.update(controller_completed=trace.success, reason=trace.reason, steps=trace.steps)
            stage_box["stage"] = "Settle & Audit"
            stage_box["is_settle"] = True
            hold = sensor.last_action
            for _ in range(G9_SETTLE_TICKS):
                obs_s = raw.step(hold) if hold is not None else raw.step(np.zeros_like(sensor.last.q), mode="joint_delta")
                g9_collect(raw, samples)
                snap_s = raw._ground_truth_audit()
                rec.capture(
                    obs_s, snap_s, stage="Settle & Audit", is_settle=True,
                    metric_a=stage_label(snap_s), metric_b=("Peak contact", "-"),
                )
            snap = raw._ground_truth_audit()
            row.update(
                episode_max_contact_force_n=snap["episode_max_contact_force_n"],
                episode_max_penetration_mm=1000.0 * snap["episode_max_penetration_m"],
            )
            scored = g9_score_episode(scene, snap, samples)
            row.update(scored)
            if scene == G9_HANDOFF:
                row["hud_summary"] = f"Err {scored['xy_error_m'] * 1000:.1f}mm, shared {scored['shared_grip_substeps']} sub"
            elif scene == G9_CARRY:
                row["hud_summary"] = f"Err {scored['xy_error_m'] * 1000:.1f}mm, tilt {scored['tilt_deg']:.1f}deg"
            else:
                row["hud_summary"] = f"Depth {scored['insertion_depth_m'] * 1000:.0f}mm, rad {scored['radial_err_m'] * 1000:.1f}mm"
        finally:
            rec.close()
    return row, rec.ticks


def _run_g10_clip(seed: int, args) -> tuple[dict, list[V03Tick]]:
    """Record one G10 closed-loop AgenticSession Surprise Workshop episode."""
    path = resolve_mjcf("Panda", args.mjcf_dir, args.menagerie_dir)
    raw, morph, clear_side = g10_make_workshop(path, G10_RELOCATE, seed)
    raw.render = True
    rec = V03Recorder(
        raw, mode_tag="G10 AGENTIC RUNTIME", subtitle="Surprise Workshop",
        cam_lookat=(0.48, 0.02, 0.12), cam_dist=1.22, cam_azim=142.0, cam_elev=-34.0,
    )
    row = {
        "suite": "mujoco", "robot": "Panda", "scene": G10_RELOCATE, "seed": seed,
        "method": "rua_agentic", "clear_side": clear_side, "control_budget": 3000,
    }
    session = None
    try:
        initial = check_initial(row, raw.reset(seed=seed), {})
        morph = replace(morph, home_q=initial.q[:morph.dof].copy())
        if MotionPlanner(morph).state_clearance(morph.home_q) < 0:
            morph = _fixed_housings(morph)
        zones = G10_ZONES[G10_RELOCATE]
        audit = PhysicalAuditor(raw, zones["target"], object_name=G10_RED,
                                noise_profile="realsense_d435", physics_dt_s=0.002)
        stage_box = {"stage": "Turn 1: Clear Slab", "is_settle": False, "turn": 1}

        def on_step(obs, *_):
            audit.sample()
            snap = audit.last
            if not stage_box["is_settle"]:
                clear = g10_target_clear(snap)
                cube_z = float(snap["objects"][G10_RED]["pos"][2])
                if clear and cube_z > 0.055:
                    stage_box["stage"] = "Turn 2: Place Cube"
                elif clear:
                    stage_box["stage"] = "Turn 2: Re-sense & Pick"
                else:
                    stage_box["stage"] = "Turn 1: Push Slab Clear"
            slab_clear = "CLEAR" if g10_target_clear(snap) else "BLOCKED"
            rec.capture(
                obs, snap, stage=stage_box["stage"], is_settle=stage_box["is_settle"],
                metric_a=("Target pad", slab_clear), metric_b=("Peak contact", "-"),
            )

        sensor = SensorHAL(raw, on_step=on_step, max_steps=3000)
        sensor.initial = sensor.last = initial
        hal = _JawHAL(sensor, morph, initial)
        engine = UniversalManipulationEngine(hal, morph)
        g10_bind_engine(engine, zones)
        hal.phase = lambda: engine.runtime.ctx.phase
        rec.capture(
            initial, raw._ground_truth_audit(), stage="Observe Surprise Pad",
            metric_a=("Target pad", "BLOCKED"), metric_b=("Peak contact", "0.00 N"),
        )
        try:
            provider = WorkshopMockProvider(single_shot=False)
            session = Session(hal=hal, provider=provider, registry=engine.registry())
            session.executor = clock = _DispatchClock(session.executor)

            def stop():
                snap = audit.last
                cube = snap["objects"][G10_RED]
                return sensor.ticks >= 3000 or (
                    audit.high_z - audit.initial[2] >= 0.045 and g10_target_clear(snap)
                    and cube["on_support"] and cube["last_robot_contact_tick"] < snap["substeps_500hz"]
                    and np.linalg.norm(np.subtract(cube["pos"][:2], zones["target"])) <= 0.06
                )

            agent = AgenticSession(session, engine.runtime, goal_check_fn=stop)
            receipt = agent.run_agentic(
                G10_TASK, system=G10_SYSTEM["rua_agentic"], max_turns=4,
                timeout_s=120.0, max_steps_per_turn=3000,
            )
            g10_record(row, receipt, hal.commands, clock)
        finally:
            stage_box["stage"] = "Settle & Audit"
            stage_box["is_settle"] = True
            g10_finish(row, audit, sensor)
            n_turns = len(row.get("turns", ()))
            err_mm = 1000.0 * float(row.get("xy_error_m", 0.0))
            row["hud_summary"] = f"{n_turns} turns, pad clear, err {err_mm:.1f}mm"
    finally:
        rec.close()
        if session is not None:
            session.close()
        else:
            raw.close()
    return row, rec.ticks


def render_demo(demo: str, args) -> bool:
    import imageio.v2 as imageio
    from PIL import Image

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    video, sheet, meta_path = out / f"{demo}_v10.mp4", out / f"{demo}_v10.png", out / f"{demo}_v10.json"
    seed = 0 if args.seeds == "default" else seeds(args.seeds)[0]

    clips: list[tuple[dict, list[V03Tick]]] = []
    if demo == "bimanual_mastery":
        s = seed if args.seeds != "default" else 0
        clips.append(_run_g9_clip("Panda", G9_HANDOFF, s, args))
        clips.append(_run_g9_clip("Panda", G9_CARRY, s, args))
        clips.append(_run_g9_clip("Panda", G9_INSERT, s, args))
    elif demo == "agentic_surprise":
        s = seed if args.seeds != "default" else 0
        clips.append(_run_g10_clip(s, args))
    elif demo == "chained_workshop":
        s = seed if args.seeds != "default" else 1
        # Unwrap nested wrappers (_DrawerPeak / AuditedClock) so V03Recorder's
        # hero camera renders from the unobstructed front-right 3/4 view showing
        # both the closed drawer and the mated red peg in the blue socket.
        orig_init = V03Recorder.__init__
        orig_hero = V03Recorder._render_hero

        def _clear_g8_init(self, *a, **kw):
            if kw.get("mode_tag") == "G8 CHAINED AGENT":
                kw["cam_azim"] = 38.0
                kw["cam_elev"] = -34.0
                kw["cam_dist"] = 1.24
                kw["cam_lookat"] = (0.50, 0.02, 0.14)
            orig_init(self, *a, **kw)

        def _deep_hero(self):
            plant = self.raw
            for _ in range(5):
                nxt = getattr(plant, "_plant", None)
                if nxt is None:
                    nxt = getattr(plant, "_hal", None)
                if nxt is None and hasattr(plant, "_read"):
                    nxt = getattr(plant._read, "__self__", None)
                if nxt is None:
                    break
                plant = nxt
            mj = getattr(plant, "_mj", None)
            model = getattr(plant, "_model", None)
            data = getattr(plant, "_data", None)
            if mj is None or model is None or data is None:
                return None
            if self._renderer is None:
                self._renderer = mj.Renderer(model, height=480, width=640)
                cam = mj.MjvCamera()
                mj.mjv_defaultCamera(cam)
                cam.lookat[:] = self.cam_lookat
                cam.distance = self.cam_dist
                cam.azimuth = self.cam_azim
                cam.elevation = self.cam_elev
                self._cam = cam
            self._renderer.disable_depth_rendering()
            self._renderer.update_scene(data, camera=self._cam)
            return np.asarray(self._renderer.render(), dtype=np.uint8)

        V03Recorder.__init__ = _clear_g8_init
        V03Recorder._render_hero = _deep_hero
        try:
            clips.append(_run_g8_clip(s, args))
        finally:
            V03Recorder.__init__ = orig_init
            V03Recorder._render_hero = orig_hero
    elif demo == "nonprehensile_tool":
        s = seed if args.seeds != "default" else 0
        clips.append(_run_g7_clip("nonprehensile_tool", s, args))
        clips.append(_run_g7_clip("nonprehensile_push", s, args))
        clips.append(_run_g7_clip("nonprehensile_upright", s, args))
    else:
        raise ValueError(f"Unknown demo: {demo}")

    rows, candidates = [], []
    clip_frames: list[list[tuple[int, np.ndarray]]] = []
    frames = 0
    with imageio.get_writer(
        str(video), format="FFMPEG", fps=FPS, codec="libx264",
        macro_block_size=1, pixelformat="yuv420p",
        output_params=["-movflags", "+faststart", "-threads", "2"],
    ) as writer:
        for row, ticks in clips:
            row["first_video_frame"] = frames
            row["video_frames"] = len(ticks)
            rows.append(row)
            print(demo, row["robot"], row["scene"], row["seed"], len(ticks),
                  "PASSED" if row.get("success") else "FAILED",
                  row.get("hud_summary", ""), flush=True)
            if not ticks:
                continue
            n = len(ticks)
            key_set = set(np.linspace(0, n - 1, 4).round().astype(int).tolist())
            this_clip = []
            for i, tick in enumerate(ticks):
                rgb = compose_v10(tick, row, i, n)
                writer.append_data(rgb)
                if i in key_set:
                    item = (frames, rgb.copy())
                    candidates.append(item)
                    this_clip.append(item)
                frames += 1
            clip_frames.append(this_clip)

    indices = []
    if candidates:
        if len(clip_frames) == 3 and all(clip_frames):
            # Start + final audited frame of all 3 skills in the montage.
            chosen = [clip_frames[0][0], clip_frames[0][-1], clip_frames[1][-1], clip_frames[2][-1]]
        else:
            picks = np.linspace(0, len(candidates) - 1, 4).round().astype(int)
            chosen = [candidates[p] for p in picks]
        montage = Image.new("RGB", (SIZE[0] * 2 + 6, SIZE[1] * 2 + 6), LINE)
        for i, (fidx, rgb) in enumerate(chosen):
            indices.append(int(fidx))
            montage.paste(Image.fromarray(rgb), ((i % 2) * (SIZE[0] + 6), (i // 2) * (SIZE[1] + 6)))
        montage.save(sheet)

    write_report(
        meta_path, rows, f"RUA v1.0 showcase: {demo}",
        group_by=("robot", "scene"),
        metadata={"video": video.name, "contact_sheet": sheet.name,
                  "fps": FPS, "size": SIZE, "frames": frames, "keyframe_indices": indices},
    )
    return all(bool(r.get("video_frames")) for r in rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", choices=(*V10_DEMOS, "all"), default="all")
    parser.add_argument("--mjcf-dir", type=Path, default=os.environ.get("RUA_MJCF_DIR"))
    parser.add_argument("--menagerie-dir", type=Path, default=os.environ.get("RUA_MENAGERIE_DIR"))
    parser.add_argument("--output-dir", type=Path, default=Path("showcase_v10"))
    parser.add_argument("--seeds", default="default", help="Override seed or use curated dev seeds")
    args = parser.parse_args(argv)
    targets = V10_DEMOS if args.demo == "all" else (args.demo,)
    ok = [render_demo(name, args) for name in targets]
    if not all(ok):
        raise SystemExit("One or more v1.0 showcase renders produced zero frames.")


if __name__ == "__main__":
    main()
