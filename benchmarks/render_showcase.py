"""Render complete development episodes from public RGB-D packets at 20 Hz.

Run with python -m benchmarks.render_showcase --demo all --mjcf-dir PATH
--output-dir PATH. The HUD has no connection back to the policy.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from .auditor import write_report
from .baselines import resolve_mjcf, run_mujoco, seeds


DEMOS = {
    "cross_embodiment": (("Panda", "XArm7", "Sawyer", "Jaco"), "tabletop"),
    "clutter_esdf": (("Panda",), "divider"),
    "shelf_6dof": (("Panda",), "shelf"),
    "live_recovery": (("Panda",), "tabletop"),
}
FPS = 20
SIZE = (960, 540)
INK, PANEL, LINE = "#0b131e", "#111e2c", "#2a3a4a"
FG, MUTED, AQUA, AMBER = "#f1f7ff", "#a6bace", "#53e3c6", "#ffb670"


@dataclass
class Tick:
    side: np.ndarray
    overhead: np.ndarray
    depth: np.ndarray
    phase: str
    time_s: float
    latency_ms: float | None
    force_n: float | None
    event: str


class Recorder:
    """Keep one episode's packets in memory. Encode after the independent audit."""

    def __init__(self, trial=None, scene: str = ""):
        self.trial = trial
        self.scene = scene
        self.ticks: list[Tick] = []
        self.previous = None
        self._shelf_renderer = None
        self._shelf_cam = None

    def _render_shelf_front(self, hal) -> np.ndarray | None:
        plant = getattr(hal, "_plant", hal)
        mj, model, data = getattr(plant, "_mj", None), getattr(plant, "_model", None), getattr(plant, "_data", None)
        if mj is None or model is None or data is None:
            return None
        if self._shelf_renderer is None:
            self._shelf_renderer = mj.Renderer(model, height=480, width=640)
            cam = mj.MjvCamera()
            mj.mjv_defaultCamera(cam)
            cam.lookat[:] = [0.54, -0.02, 0.16]
            cam.distance = 1.08
            cam.azimuth = 38.0
            cam.elevation = -22.0
            self._shelf_cam = cam
        self._shelf_renderer.disable_depth_rendering()
        self._shelf_renderer.update_scene(data, camera=self._shelf_cam)
        return np.asarray(self._shelf_renderer.render(), dtype=np.uint8)

    def close(self):
        if self._shelf_renderer is not None:
            self._shelf_renderer.close()
            self._shelf_renderer = None

    def capture(self, hal, frame, phase, audit_snap):
        import cv2

        now = perf_counter()
        latency = None if self.previous is None else 1000 * (now - self.previous)
        cameras = {c.name: c for c in frame.cameras}
        side, overhead = cameras["side"], cameras["overhead"]
        # A single metric range across all ticks. Zero or invalid depth is black.
        depth = cv2.resize(side.depth_m, (144, 108), interpolation=cv2.INTER_NEAREST)
        valid = np.isfinite(depth) & (depth > 0)
        index = np.clip((1.4 - np.where(valid, depth, 1.4)) * 255, 0, 255)
        colors = cv2.applyColorMap(index.astype(np.uint8), cv2.COLORMAP_TURBO)
        colors[~valid] = 0
        event = "Monitoring"
        if self.trial is not None:
            alarm = any(a["kind"] == "drop" and a["timestamp_ns"] > self.trial.onset
                        for a in self.trial.alarms) if self.trial.injected else False
            if self.trial.detected or alarm:
                event = "Drop detected"
            elif self.trial.injected:
                event = "Drop injected"
        side_rgb = self._render_shelf_front(hal) if self.scene == "shelf" else None
        if side_rgb is None:
            side_rgb = side.rgb
        if side_rgb.shape[:2] != (480, 640):
            side_rgb = cv2.resize(side_rgb, (640, 480), interpolation=cv2.INTER_CUBIC)
        self.ticks.append(Tick(
            side_rgb.copy(),
            cv2.resize(overhead.rgb, (144, 108), interpolation=cv2.INTER_AREA),
            colors[:, :, ::-1].copy(), str(phase),
            float(audit_snap["sim_time_s"]), latency,
            audit_snap.get("last_step_max_contact_force_n"), event,
        ))
        # Inter-callback wall time excludes the previous capture and all encoding.
        self.previous = perf_counter()


@lru_cache(maxsize=None)
def font(size, bold=False):
    from PIL import ImageFont

    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def compose(tick, row, index, count):
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((640, 60, 959, 539), fill=PANEL)
    canvas.paste(Image.fromarray(tick.side), (0, 60))
    canvas.paste(Image.fromarray(tick.overhead), (652, 90))
    canvas.paste(Image.fromarray(tick.depth), (804, 90))

    def label(x, y, text, size=14, color=FG, bold=False, align="lm"):
        draw.text((x, y), text, font=font(size, bold), fill=color, anchor=align)

    label(16, 29, "RUA", 24, AQUA, True)
    label(97, 30, row["robot"], 21, FG, True)
    label(248, 31, row["scene"].title(), 17)
    label(489, 31, f"SEED  {row['seed']:02d}", 13, MUTED, True)
    label(652, 31, "SIM TIME", 12, MUTED, True)
    label(945, 30, f"{tick.time_s:05.2f} s", 21, FG, True, "rm")
    label(652, 75, "OVERHEAD", 11, MUTED, True)
    label(804, 75, "DEPTH    0.4 - 1.4 m", 11, MUTED, True)
    label(656, 228, "CONTROL STAGE", 12, MUTED, True)
    label(655, 260, tick.phase.replace("_", " ").title(), 24, FG, True)
    draw.line((656, 288, 943, 288), fill=LINE)
    if tick.phase == "settle":
        label(656, 314, "Episode peak force", 14, MUTED)
        label(656, 352, "Peak penetration", 14, MUTED)
        force, pen = row.get("episode_max_contact_force_n"), row.get("episode_max_penetration_mm")
        first = "-" if force is None else f"{force:.2f} N"
        second = "-" if pen is None else f"{pen:.2f} mm"
    else:
        label(656, 314, "Step wall time", 14, MUTED)
        label(656, 352, "Peak contact", 14, MUTED)
        first = "-" if tick.latency_ms is None else f"{tick.latency_ms:.1f} ms"
        second = "-" if tick.force_n is None else f"{tick.force_n:.2f} N"
    label(944, 314, first, 16, FG, True, "rm")
    label(944, 352, second, 16, FG, True, "rm")
    draw.line((656, 380, 943, 380), fill=LINE)
    event = tick.event
    if tick.phase == "settle" and row.get("injected"):
        event = "Recovered" if row.get("recovered") else "Recovery incomplete"
    tone = AQUA if event in ("Monitoring", "Recovered") else AMBER
    label(656, 405, "DISTURBANCE / RECOVERY", 12, MUTED, True)
    draw.ellipse((657, 433, 666, 442), fill=tone)
    label(678, 437, event, 18, tone, True)
    # This retrospective verdict comes from the complete two-second audit.
    if tick.phase == "settle":
        passed = row.get("success") and row.get("stable_post_release")
        verdict = "Audit error" if row.get("error") else "Audit passed" if passed else "Audit failed"
        label(656, 489, verdict, 16, AQUA if passed else AMBER, True)
    else:
        label(656, 489, "Live physics", 14, MUTED)
    label(944, 489, f"{index+1} / {count}", 13, MUTED, False, "rm")
    draw.rectangle((656, 514, 943, 517), fill=LINE)
    draw.rectangle((656, 514, 656 + int(287 * (index+1) / count), 517), fill=AQUA)
    return np.asarray(canvas)


def keyframes(ticks):
    """Show control, interruption or carry, and the independent settling window."""
    n = len(ticks)
    control = next((i for i, tick in enumerate(ticks) if tick.phase == "settle"), n)
    carry = next((i for i, tick in enumerate(ticks) if tick.phase == "carry"), control // 2)
    event = next((i for i, tick in enumerate(ticks) if tick.event != "Monitoring"), carry)
    recover = next((i for i, tick in enumerate(ticks) if tick.phase == "recover"), None)
    return sorted({0, event, recover if recover is not None else max(0, control - 1), n - 1})


def render_demo(demo, args):
    import imageio.v2 as imageio
    from PIL import Image

    robots, scene = DEMOS[demo]
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    video, sheet = output / f"{demo}.mp4", output / f"{demo}.png"
    if any(p.exists() for p in (video, sheet, output / f"{demo}.json")):
        raise FileExistsError(f"Choose an unused output directory for {demo}")
    rows, candidates = [], []
    frames = 0
    with imageio.get_writer(str(video), format="FFMPEG", fps=FPS, codec="libx264",
                            macro_block_size=1, pixelformat="yuv420p",
                            output_params=["-movflags", "+faststart", "-threads", "2"]) as writer:
        for seed in seeds(args.seeds):
            for robot in robots:
                trial = None
                if demo == "live_recovery":
                    from .gauntlet3_recovery import LiveTrial

                    trial = LiveTrial("midair_drop", True)
                recorder = Recorder(trial, scene=scene)
                try:
                    row = run_mujoco(
                        resolve_mjcf(robot, args.mjcf_dir, args.menagerie_dir), scene, seed, recorder=recorder,
                        setup=trial.setup if trial is not None else None, driver=trial,
                        hal_options=dict(camera_width=320, camera_height=240,
                                         render_every_step=True),
                    )
                finally:
                    recorder.close()
                ticks = recorder.ticks
                row.update(robot=robot, first_video_frame=frames, video_frames=len(ticks))
                rows.append(row)
                print(demo, robot, seed, len(ticks), "passed" if row.get("success") else "failed",
                      row.get("reason"), row.get("error"), flush=True)
                if not ticks:
                    continue
                keys = keyframes(ticks)
                for i, tick in enumerate(ticks):
                    rgb = compose(tick, row, i, len(ticks))
                    writer.append_data(rgb)
                    if i in keys and seed == rows[0]["seed"]:
                        candidates.append((frames, rgb.copy()))
                    frames += 1
                del ticks, recorder
    indices = []
    if candidates:
        # Spread samples across embodiments in the first scheduled seed.
        picks = np.linspace(0, len(candidates) - 1, 4).round().astype(int)
        montage = Image.new("RGB", (SIZE[0] * 2 + 6, SIZE[1] * 2 + 6), LINE)
        for i, pick in enumerate(picks):
            frame, rgb = candidates[pick]
            indices.append(frame)
            montage.paste(Image.fromarray(rgb), ((i % 2) * (SIZE[0] + 6), (i // 2) * (SIZE[1] + 6)))
        montage.save(sheet)
    write_report(output / f"{demo}.json", rows, demo.replace("_", " ").title(),
                 group_by=("robot", "scene"),
                 metadata={"video": video.name, "contact_sheet": sheet.name, "fps": FPS,
                           "size": SIZE, "frames": frames, "keyframe_indices": indices,
                           "step_wall_ms": "Time between control callbacks excluding capture and encoding",
                           "contact": "Peak force per interval, episode maxima during the settling replay",
                           "settle_overlay": "Retrospective episode audit verdict"})
    return all(row.get("video_frames") and row.get("success") and row.get("stable_post_release")
               and (demo != "live_recovery" or (row.get("injected") and row.get("recovered")))
               for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", choices=(*DEMOS, "all"), default="all")
    parser.add_argument("--mjcf-dir", type=Path, default=os.environ.get("RUA_MJCF_DIR"))
    parser.add_argument("--menagerie-dir", type=Path, default=os.environ.get("RUA_MENAGERIE_DIR"))
    parser.add_argument("--output-dir", type=Path, default=Path("showcase"))
    parser.add_argument("--seeds", default="1", help="Count from zero or a comma-separated seed list")
    args = parser.parse_args()
    results = [render_demo(name, args) for name in (DEMOS if args.demo == "all" else [args.demo])]
    if not all(results):
        raise SystemExit("Capture or physical audit failed. See the per-demo receipts.")


if __name__ == "__main__":
    main()
