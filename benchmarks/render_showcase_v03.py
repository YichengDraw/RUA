"""Render v0.3.0 universal manipulation showcases at 20 Hz from 500 Hz MuJoCo physics.

Demos:
  - articulated_screw: M2 online screw-axis identification (Panda drawer/door + XArm7 valve)
  - tight_mating: M3 compliant spiral insertion (1.5 mm clearance, Panda + XArm7)
  - nonprehensile_tool: M4 planar push + extrinsic uprighting + L-hook tool use (Panda)
  - chained_workshop_agent: G8 4-stage chained workshop program (open -> grasp -> mate -> close)

Run with:
    python -m benchmarks.render_showcase_v03 --demo all --mjcf-dir PATH --output-dir PATH
"""

from __future__ import annotations

import argparse
import os
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from benchmarks.auditor import PhysicalAuditor, write_report
from benchmarks.baselines import (
    AuditedClock,
    SensorHAL,
    make_mujoco,
    resolve_mjcf,
    seeds,
)
from benchmarks.gauntlet4_agent_dx import _DispatchClock, _JawHAL
from benchmarks.gauntlet5_articulated import SCENES as G5_SCENES
from benchmarks.gauntlet5_articulated import (
    _ApproachPlanner,
    check_initial,
    settle,
)
from benchmarks.gauntlet5_articulated import _score as g5_score
from benchmarks.gauntlet6_mating import _mate, peg_metrics, peg_released, record_trace
from benchmarks.gauntlet7_nonprehensile import _episode as g7_episode
from benchmarks.gauntlet8_workshop_agent import (
    MOCK_PROGRAM,
    PEG_HALF_LENGTH_M,
    _bind_engine,
    _DrawerPeak,
    _record_session,
)
from benchmarks.gauntlet8_workshop_agent import NOISE as G8_NOISE
from benchmarks.gauntlet8_workshop_agent import SYSTEM as G8_SYSTEM
from benchmarks.gauntlet8_workshop_agent import TASK as G8_TASK
from benchmarks.gauntlet8_workshop_agent import _score as g8_score
from benchmarks.render_showcase import (
    AMBER,
    AQUA,
    FG,
    FPS,
    INK,
    LINE,
    MUTED,
    PANEL,
    SIZE,
    font,
)
from rua import Session
from rua.engine import UniversalManipulationEngine
from rua.providers import MockProvider

V03_DEMOS = (
    "articulated_screw",
    "tight_mating",
    "nonprehensile_modes",
    "chained_workshop_agent",
)


@dataclass
class V03Tick:
    main: np.ndarray
    overhead: np.ndarray
    depth: np.ndarray
    stage: str
    mode_tag: str
    subtitle: str
    metric_a_label: str
    metric_a_val: str
    metric_b_label: str
    metric_b_val: str
    time_s: float
    force_n: float | None
    is_settle: bool


class V03Recorder:
    """Capture crisp 640x480 three-quarter main view + overhead + depth at 20 Hz."""

    def __init__(self, raw, *, mode_tag: str, subtitle: str, cam_lookat=(0.50, 0.0, 0.14),
                 cam_dist=1.12, cam_azim=132.0, cam_elev=-26.0):
        self.raw = raw
        self.mode_tag = mode_tag
        self.subtitle = subtitle
        self.cam_lookat = np.asarray(cam_lookat, dtype=float)
        self.cam_dist = float(cam_dist)
        self.cam_azim = float(cam_azim)
        self.cam_elev = float(cam_elev)
        self.ticks: list[V03Tick] = []
        self._renderer = None
        self._cam = None
        self._prev_t = None

    def _render_hero(self) -> np.ndarray | None:
        plant = getattr(self.raw, "_plant", self.raw)
        if hasattr(plant, "_plant"):
            plant = plant._plant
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

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def capture(self, obs, snap, *, stage: str, is_settle: bool = False,
                metric_a=("Step wall", "-"), metric_b=("Peak contact", "-")):
        import cv2

        now = perf_counter()
        lat_ms = None if self._prev_t is None else 1000.0 * (now - self._prev_t)
        cams = {c.name: c for c in obs.cameras}
        side = cams.get("side") or obs.cameras[0]
        overhead = cams.get("overhead") or obs.cameras[-1]

        hero = self._render_hero()
        if hero is None:
            hero = side.rgb
        if hero.shape[:2] != (480, 640):
            hero = cv2.resize(hero, (640, 480), interpolation=cv2.INTER_CUBIC)

        depth = cv2.resize(side.depth_m, (144, 108), interpolation=cv2.INTER_NEAREST)
        valid = np.isfinite(depth) & (depth > 0)
        index = np.clip((1.4 - np.where(valid, depth, 1.4)) * 255, 0, 255)
        dcolor = cv2.applyColorMap(index.astype(np.uint8), cv2.COLORMAP_TURBO)
        dcolor[~valid] = 0

        force = snap.get("last_step_max_contact_force_n")
        if metric_a[1] == "-":
            metric_a = (metric_a[0], "-" if lat_ms is None else f"{lat_ms:.1f} ms")
        if metric_b[1] == "-":
            metric_b = (metric_b[0], "-" if force is None else f"{force:.2f} N")

        self.ticks.append(V03Tick(
            main=hero.copy(),
            overhead=cv2.resize(overhead.rgb, (144, 108), interpolation=cv2.INTER_AREA),
            depth=dcolor[:, :, ::-1].copy(),
            stage=stage,
            mode_tag=self.mode_tag,
            subtitle=self.subtitle,
            metric_a_label=metric_a[0],
            metric_a_val=metric_a[1],
            metric_b_label=metric_b[0],
            metric_b_val=metric_b[1],
            time_s=float(snap["sim_time_s"]),
            force_n=force,
            is_settle=is_settle,
        ))
        self._prev_t = perf_counter()


def compose_v03(tick: V03Tick, row: dict, index: int, count: int) -> np.ndarray:
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((640, 60, 959, 539), fill=PANEL)
    canvas.paste(Image.fromarray(tick.main), (0, 60))
    canvas.paste(Image.fromarray(tick.overhead), (652, 90))
    canvas.paste(Image.fromarray(tick.depth), (804, 90))

    def label(x, y, text, size=14, color=FG, bold=False, align="lm"):
        draw.text((x, y), text, font=font(size, bold), fill=color, anchor=align)

    label(16, 29, "RUA v0.3", 22, AQUA, True)
    label(134, 30, row["robot"], 19, FG, True)
    label(260, 31, tick.subtitle, 16, FG)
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


def _run_g5_clip(robot: str, scene: str, seed: int, args) -> tuple[dict, list[V03Tick]]:
    path = resolve_mjcf(robot, args.mjcf_dir, args.menagerie_dir)
    raw, morph = make_mujoco(path, scene, seed, "realsense_d435",
                             camera_width=320, camera_height=240, render_every_step=True)
    nice_name = scene.replace("articulated_", "").title()
    rec = V03Recorder(
        raw, mode_tag="M2 ONLINE SCREW-ID", subtitle=f"{nice_name} Articulation",
        cam_lookat=(0.50, 0.0, 0.16), cam_dist=1.22, cam_azim=228.0, cam_elev=-26.0,
    )
    row = {"suite": "mujoco", "robot": robot, "scene": scene, "seed": seed,
           "method": "rua_screw_id", "control_budget": 350}
    jname, _, unit = G5_SCENES[scene]
    stage_box = {"stage": "Perceive & Grasp"}

    def on_step(obs, *_):
        snap = raw._ground_truth_audit()
        qpos = float(snap["articulations"][jname]["qpos"])
        val = f"{qpos * 1000:.1f} mm" if unit == "m" else f"{np.degrees(abs(qpos)):.1f} deg"
        rec.capture(obs, snap, stage=stage_box["stage"], is_settle=(stage_box["stage"] == "Settle & Audit"),
                    metric_a=("Joint travel", val), metric_b=("Peak contact", "-"))

    with closing(raw):
        try:
            obs = check_initial(row, raw.initial, {})
            sensor = SensorHAL(raw, on_step=on_step, max_steps=350)
            sensor.last = sensor.initial = obs
            rec.capture(obs, raw._ground_truth_audit(), stage="Sense Handle",
                        metric_a=("Joint travel", "0.0"), metric_b=("Peak contact", "0.00 N"))
            engine = UniversalManipulationEngine(sensor, morph)
            engine.planner = _ApproachPlanner(engine.planner)
            stage_box["stage"] = "Screw-ID Track"
            trace = engine.articulate(
                "handle", target_displacement=0.18, mode="auto",
                enable_screw_id=True, enable_compliance=True, release_after=True, max_steps=350,
            )
            stage_box["stage"] = "Settle & Audit"
            snap = settle(raw, sensor, row, 20)
            g5_score(row, snap, trace)
            q_ach = abs(float(row["qpos_achieved"]))
            q_str = f"{q_ach * 1000:.0f}mm" if unit == "m" else f"{np.degrees(q_ach):.1f}deg"
            err = row.get("axis_angle_error_deg")
            err_s = "" if err is None else f", err {err:.2f}deg"
            row["hud_summary"] = f"{row['joint_type']}: {q_str}{err_s}"
        finally:
            rec.close()
    return row, rec.ticks


def _run_g6_clip(robot: str, seed: int, args) -> tuple[dict, list[V03Tick]]:
    path = resolve_mjcf(robot, args.mjcf_dir, args.menagerie_dir)
    raw, morph = make_mujoco(path, "mating_peg", seed, "realsense_d435",
                             mating_clearance_m=0.0015,
                             camera_width=320, camera_height=240, render_every_step=True)
    rec = V03Recorder(
        raw, mode_tag="M3 COMPLIANT MATING", subtitle="1.5mm Spiral Insertion",
        cam_lookat=(0.50, 0.02, 0.10), cam_dist=0.98, cam_azim=128.0, cam_elev=-26.0,
    )
    row = {"suite": "mujoco", "robot": robot, "scene": "mating_peg", "seed": seed,
           "method": "rua_compliant_spiral", "control_budget": 380}
    stage_box = {"stage": "Grasp & Align"}

    def on_step(obs, *_):
        snap = raw._ground_truth_audit()
        m = peg_metrics(snap, half_length_m=0.046, released=False)
        depth_mm = max(0.0, 1000.0 * m["insertion_depth_m"])
        if stage_box["stage"] != "Settle & Audit":
            if depth_mm >= 12.0:
                stage_box["stage"] = "Compliant Seat"
            elif m["radial_err_xy_m"] < 0.045:
                stage_box["stage"] = "Spiral Search"
        rec.capture(obs, snap, stage=stage_box["stage"], is_settle=(stage_box["stage"] == "Settle & Audit"),
                    metric_a=("Insert depth", f"{depth_mm:.1f} mm"), metric_b=("Peak contact", "-"))

    with closing(raw):
        try:
            obs = check_initial(row, raw.initial, {})
            sensor = SensorHAL(raw, on_step=on_step, max_steps=380)
            sensor.last = sensor.initial = obs
            rec.capture(obs, raw._ground_truth_audit(), stage="Sense Peg & Socket",
                        metric_a=("Insert depth", "0.0 mm"), metric_b=("Peak contact", "0.00 N"))
            engine = UniversalManipulationEngine(sensor, morph)
            trace = _mate(engine, row, 380)
            record_trace(row, trace)
            released = peg_released(sensor.last, engine.chain, raw._ground_truth_audit(), half_length_m=0.046)
            stage_box["stage"] = "Settle & Audit"
            snap = settle(raw, sensor, row, 40)
            released = released and peg_released(sensor.last, engine.chain, snap, half_length_m=0.046)
            row.update(peg_metrics(snap, half_length_m=0.046, released=released))
            row["success"] = row["seated"]
            row["hud_summary"] = (
                f"Depth {row['insertion_depth_m'] * 1000:.0f}mm, "
                f"tilt {row['upright_deg']:.1f}deg"
            )
        finally:
            rec.close()
    return row, rec.ticks


def _run_g7_clip(scene: str, seed: int, args) -> tuple[dict, list[V03Tick]]:
    path = resolve_mjcf("Panda", args.mjcf_dir, args.menagerie_dir)
    raw, morph = make_mujoco(path, scene, seed, "realsense_d435",
                             camera_width=320, camera_height=240, render_every_step=True)
    labels = {
        "nonprehensile_push": ("Planar Push (15cm Slab)", "Closed-Loop Push"),
        "nonprehensile_upright": ("Extrinsic Uprighting", "Pivot & Stand"),
        "nonprehensile_tool": ("L-Hook Tool Reach", "Virtual Tool-Tip"),
    }
    subtitle, active_stage = labels[scene]
    rec = V03Recorder(
        raw, mode_tag="M4 NON-PREHENSILE", subtitle=subtitle,
        cam_lookat=(0.56, 0.0, 0.10), cam_dist=1.18, cam_azim=132.0, cam_elev=-28.0,
    )
    method = {"nonprehensile_push": "rua_closed_loop",
              "nonprehensile_upright": "rua_upright",
              "nonprehensile_tool": "rua_tool_use"}[scene]
    row = {"suite": "mujoco", "robot": "Panda", "scene": scene, "seed": seed,
           "method": method, "control_budget": 380}
    stage_box = {"stage": active_stage}

    def on_step(obs, *_):
        snap = raw._ground_truth_audit()
        rec.capture(obs, snap, stage=stage_box["stage"], is_settle=(stage_box["stage"] == "Settle & Audit"),
                    metric_a=("Tick", f"{len(rec.ticks)}"), metric_b=("Peak contact", "-"))

    with closing(raw):
        try:
            obs = check_initial(row, raw.initial, {})
            sensor = SensorHAL(raw, on_step=on_step, max_steps=380)
            sensor.last = sensor.initial = obs
            rec.capture(obs, raw._ground_truth_audit(), stage="Sense Scene",
                        metric_a=("Tick", "0"), metric_b=("Peak contact", "0.00 N"))
            engine = UniversalManipulationEngine(sensor, morph)
            g7_episode(raw, sensor, engine, row)
            # Tag the final 20 ticks (the settle window run inside g7_episode) as Settle & Audit
            for t in rec.ticks[-20:]:
                t.stage = "Settle & Audit"
                t.is_settle = True
            if scene == "nonprehensile_upright":
                row["hud_summary"] = f"Final tilt {row.get('upright_deg', 0.0):.2f} deg"
            else:
                err_mm = 1000.0 * float(row.get("final_goal_err_xy_m", 0.0))
                row["hud_summary"] = f"Goal err {err_mm:.1f} mm"
        finally:
            rec.close()
    return row, rec.ticks


def _run_g8_clip(seed: int, args) -> tuple[dict, list[V03Tick]]:
    path = resolve_mjcf("Panda", args.mjcf_dir, args.menagerie_dir)
    raw, morph = make_mujoco(path, "workshop", seed, G8_NOISE,
                             camera_width=320, camera_height=240, render_every_step=True)
    rec = V03Recorder(
        raw, mode_tag="G8 CHAINED AGENT", subtitle="4-Stage Workshop",
        cam_lookat=(0.50, 0.02, 0.14), cam_dist=1.30, cam_azim=136.0, cam_elev=-33.0,
    )
    row = {"suite": "mujoco", "robot": "Panda", "scene": "workshop", "seed": seed,
           "provider": "mock", "control_budget": 10000}
    session = None
    try:
        packet = check_initial(row, raw.initial, {})
        if isinstance(raw, AuditedClock):
            drawer = _DrawerPeak(raw._plant)
            raw._plant = drawer
            source = raw
        else:
            source = drawer = _DrawerPeak(raw)
        initial = source._ground_truth_audit()
        audit = PhysicalAuditor(source, initial["socket"]["center"], object_name="obj_peg_red",
                                noise_profile=G8_NOISE, physics_dt_s=0.002)
        stage_box = {"stage": "1/4 Open Drawer", "is_settle": False}

        def on_step(obs, *_):
            audit.sample()
            snap = audit.last
            ops = engine.runtime.history
            if not stage_box["is_settle"]:
                n_art = sum(1 for o in ops if o.get("op") == "articulate")
                has_grasp = any(o.get("op") == "grasp" for o in ops)
                has_mate = any(o.get("op") == "mate" for o in ops)
                phase = engine.runtime.ctx.phase
                if has_mate:
                    stage_box["stage"] = "4/4 Close Drawer"
                elif phase in ("prealign", "touchdown", "spiral", "seat", "backoff", "release") and has_grasp:
                    stage_box["stage"] = "3/4 Spiral Mate"
                elif n_art >= 1:
                    stage_box["stage"] = "2/4 Grasp Peg"
                else:
                    stage_box["stage"] = "1/4 Open Drawer"
            slide_mm = 1000.0 * float(snap["articulations"]["art_drawer_slide"]["qpos"])
            rec.capture(obs, snap, stage=stage_box["stage"], is_settle=stage_box["is_settle"],
                        metric_a=("Drawer travel", f"{slide_mm:.0f} mm"), metric_b=("Peak contact", "-"))

        sensor = SensorHAL(raw, on_step=on_step, max_steps=10000)
        sensor.last = sensor.initial = packet
        hal = _JawHAL(sensor, morph, packet)
        engine = UniversalManipulationEngine(hal, morph)
        _bind_engine(engine)
        row["operations"] = engine.runtime.history
        hal.phase = lambda: engine.runtime.ctx.phase
        registry = engine.registry()
        rec.capture(packet, initial, stage="0/4 Sense Scene",
                    metric_a=("Drawer travel", "0 mm"), metric_b=("Peak contact", "0.00 N"))
        try:
            session = Session(hal=hal, provider=MockProvider([MOCK_PROGRAM]),
                              registry=registry, compile_retries=1)
            clock = _DispatchClock(session.executor)
            session.executor = clock
            receipt = session.run(G8_TASK, system=G8_SYSTEM, reset=False, seed=None,
                                  timeout_s=120.0, max_steps=10000)
            _record_session(row, receipt, hal.commands, clock, registry)
        finally:
            released = peg_released(sensor.last, engine.chain, audit.last, half_length_m=PEG_HALF_LENGTH_M)
            stage_box["stage"] = "Settle & Audit"
            stage_box["is_settle"] = True
            snap = settle(raw, sensor, row, 40)
            released = released and peg_released(sensor.last, engine.chain, snap, half_length_m=PEG_HALF_LENGTH_M)
            g8_score(row, audit, drawer.peak, released)
            done = sum(bool(row.get(k)) for k in (
                "stage1_drawer_opened", "stage2_peg_extracted",
                "stage3_peg_mated", "stage4_drawer_closed",
            ))
            row["hud_summary"] = f"{done}/4 stages, depth {row['insertion_depth_m'] * 1000:.0f}mm"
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
    video, sheet, meta_path = out / f"{demo}.mp4", out / f"{demo}.png", out / f"{demo}.json"
    seed = 0 if args.seeds == "default" else seeds(args.seeds)[0]

    clips: list[tuple[dict, list[V03Tick]]] = []
    if demo == "articulated_screw":
        s = seed if args.seeds != "default" else 1
        clips.append(_run_g5_clip("Panda", "articulated_drawer", s, args))
        clips.append(_run_g5_clip("Panda", "articulated_door", s, args))
        clips.append(_run_g5_clip("XArm7", "articulated_valve", s, args))
    elif demo == "tight_mating":
        s = seed if args.seeds != "default" else 0
        clips.append(_run_g6_clip("Panda", s, args))
        clips.append(_run_g6_clip("XArm7", s, args))
    elif demo == "nonprehensile_modes":
        s = seed if args.seeds != "default" else 0
        clips.append(_run_g7_clip("nonprehensile_push", s, args))
        clips.append(_run_g7_clip("nonprehensile_upright", s, args))
    elif demo == "chained_workshop_agent":
        s = seed if args.seeds != "default" else 2
        clips.append(_run_g8_clip(s, args))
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
                rgb = compose_v03(tick, row, i, n)
                writer.append_data(rgb)
                if i in key_set:
                    item = (frames, rgb.copy())
                    candidates.append(item)
                    this_clip.append(item)
                frames += 1
            clip_frames.append(this_clip)

    indices = []
    if candidates:
        if demo == "articulated_screw" and len(clip_frames) == 3 and all(clip_frames):
            # Show start + all 3 completed mechanisms (drawer open, door open, valve turned).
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
        meta_path, rows, f"RUA v0.3 showcase: {demo}",
        group_by=("robot", "scene"),
        metadata={"video": video.name, "contact_sheet": sheet.name,
                  "fps": FPS, "size": SIZE, "frames": frames, "keyframe_indices": indices},
    )
    return all(bool(r.get("video_frames")) for r in rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", choices=(*V03_DEMOS, "all"), default="all")
    parser.add_argument("--mjcf-dir", type=Path, default=os.environ.get("RUA_MJCF_DIR"))
    parser.add_argument("--menagerie-dir", type=Path, default=os.environ.get("RUA_MENAGERIE_DIR"))
    parser.add_argument("--output-dir", type=Path, default=Path("showcase_v03"))
    parser.add_argument("--seeds", default="default", help="Override seed or use curated dev seeds")
    args = parser.parse_args(argv)
    targets = V03_DEMOS if args.demo == "all" else (args.demo,)
    ok = [render_demo(name, args) for name in targets]
    if not all(ok):
        raise SystemExit("One or more showcase renders produced zero frames.")


if __name__ == "__main__":
    main()
