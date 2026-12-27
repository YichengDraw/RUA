"""G8 live drawer, peg and socket workshop with a 500 Hz MuJoCo physical audit."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.auditor import PhysicalAuditor, write_report
from benchmarks.baselines import AuditedClock, SensorHAL, make_mujoco, resolve_mjcf, seeds
from benchmarks.gauntlet4_agent_dx import _DispatchClock, _JawHAL, _provider
from benchmarks.gauntlet5_articulated import check_initial, settle
from benchmarks.gauntlet6_mating import peg_metrics, peg_released
from rua import Session
from rua.engine import UniversalManipulationEngine
from rua.primitives.manipulation import ManipulationRuntime
from rua.program import split_call
from rua.providers import MockProvider


NOISE = "realsense_d435"
PEG_HALF_LENGTH_M = 0.042
TRAY_HEIGHT_M = 0.070
TASK = (
    "Open the drawer by pulling its orange handle 180 mm, sense the exposed red peg inside, "
    "grasp the red peg with 3 mm squeeze, insert it into the dark socket using spiral search "
    "(15 mm radius, 32 mm depth), and then close the drawer back (-180 mm)."
)
SYSTEM = (
    "Return only a complete RUA program. Sense before the first motion. The symbolic IDs "
    "are 'handle', 'red' and 'socket'. Use positional IDs and numeric keyword arguments. "
    "Drawer travel is signed in millimetres. Release the handle and the peg after use."
)
MOCK_PROGRAM = """sense()
articulate("handle", target_mm=180)
sense()
grasp("red", squeeze_mm=3)
mate("socket", search_radius_mm=15, depth_mm=32)
articulate("handle", target_mm=-180)"""


def _split_peg(obs, wrist):
    """Separate red returns before the tray and its contents form one cluster."""
    from rua.perception.pointcloud import (
        _describe_cluster,
        camera_origin_world,
        segment_objects,
        unproject_camera,
    )

    patches = {}
    for i, frame in enumerate(obs.cameras):
        if any(a is None for a in (frame.rgb, frame.depth_m, frame.intrinsics, frame.extrinsics)):
            continue
        r, g, b = frame.rgb.astype(float).transpose(2, 0, 1)
        # Red dominates both green and blue, including specularly lit top faces;
        # the orange handle has substantially stronger green than blue.
        red = (r > 1.8 * np.maximum(g, b)) & (r > 60.0) & (g < 1.35 * b + 15.0)
        red &= (frame.depth_m >= 0.05) & (frame.depth_m <= 3.0)
        if not red.any():
            continue
        target = replace(frame, depth_m=np.where(red, frame.depth_m, 0.0))
        xyz, rgb = unproject_camera(target, wrist_pose=wrist)
        origin = camera_origin_world(frame, wrist_pose=wrist)
        patches[i] = (np.flatnonzero(red), xyz, rgb, np.broadcast_to(origin, xyz.shape))
    if not patches:
        return obs, None
    _, points, colors, origins = zip(*patches.values())
    clusters = segment_objects(np.vstack(points), np.vstack(colors), min_points=12,
                               view_origins=np.vstack(origins))
    if not clusters:
        return obs, None
    primary = clusters[0]
    # Merge any co-located red sub-clusters (e.g. bright top cap split from shaded
    # sides) so no fragment remains in the background ESDF as a phantom obstacle.
    near = [
        c for c in clusters
        if float(np.linalg.norm(c.centroid[:2] - primary.centroid[:2])) <= 0.06
    ]
    if len(near) > 1:
        merged_pts = np.vstack([c.points for c in near])
        weights = np.array([len(c.points) for c in near], dtype=np.float64)
        mean_rgb = np.average(np.vstack([c.mean_rgb for c in near]), axis=0, weights=weights)
        peg = _describe_cluster(merged_pts, mean_rgb, "red", "object")
    else:
        peg = replace(primary, object_id="red")
    # Remove all red pixels belonging to the merged peg from background cameras.
    selected = set(map(tuple, peg.points))
    cameras = list(obs.cameras)
    for index, (pixels, xyz, _, _) in patches.items():
        depth = cameras[index].depth_m.copy()
        matched = np.fromiter((tuple(point) in selected for point in xyz), dtype=bool)
        depth.flat[pixels[matched]] = 0
        cameras[index] = replace(cameras[index], depth_m=depth)
    return replace(obs, cameras=tuple(cameras)), peg


def _bind_engine(engine):
    from rua.perception import ScenePerceiver

    class WorkshopPerceiver(ScenePerceiver):
        def perceive(self, obs, **kwargs):
            # Only the program's command history selects the second view.
            # The initial handle search sees the unmodified sensor packet.
            if not any(op["op"] == "articulate" and op.get("target_mm", 0) > 0 for op in history):
                return super().perceive(obs, **kwargs)
            background, peg = _split_peg(obs, kwargs.get("wrist_pose"))
            scene = super().perceive(background, **kwargs)
            if peg is None:
                return scene
            return replace(scene, objects=(*scene.objects, peg),
                           all_scene_points=np.vstack((scene.all_scene_points, peg.points)))

    class WorkshopRuntime(ManipulationRuntime):
        def plan_grasp_sequence(self, *args, **kwargs):
            try:
                return super().plan_grasp_sequence(*args, **kwargs)
            except RuntimeError as exc:
                # The SDK keeps the exception type. Record the planning stop
                # here because the grasp primitive logs only successful plans.
                self.history.append(dict(op="grasp", object_id=kwargs["object_id"],
                                         success=False, reason=str(exc)))
                raise

    ctx = engine.runtime.ctx
    engine.runtime = WorkshopRuntime(context=ctx)
    history = engine.runtime.history
    ctx.perceiver = WorkshopPerceiver(grounder=engine.perceiver.grounder)


_MOTION_STOPS = {
    "unresolved_grasp_object", "no_feasible_grasp_sequence", "approach_stalled",
    "approach_blocked", "end_stop", "stalled",
    "release_stalled", "articulation_stalled", "hinge_unconfirmed", "slip",
    "mate_requires_held_peg", "missing_peg_geometry", "touchdown_stalled", "seating_stalled",
    "prealignment_stalled", "blocked_at_entry", "search_exhausted", "wedged", "backoff_stalled",
    "socket_not_found", "no handle cluster fits the jaw aperture",
    "insufficient returns on the socket face", "socket rim must span a plane",
    "need at least six finite socket points",
}


def _composed(program, registry):
    """Check the compiled sequence, including defaults, tune() and local overrides."""
    expected = (
        ("sense", [], {}),
        ("articulate", ["handle"], {"target_mm": 180, "release": 1}),
        ("sense", [], {}),
        ("grasp", ["red"], {"squeeze_mm": 3}),
        ("mate", ["socket"], {"search_radius_mm": 15, "depth_mm": 32, "spiral": 1, "release": 1}),
        ("articulate", ["handle"], {"target_mm": -180, "release": 1}),
    )
    steps = program.get("steps", [])
    if len(steps) != len(expected):
        return False
    for step, (op, ids, required) in zip(steps, expected):
        name, args, overrides = split_call(step)
        if name != op or args != ids:
            return False
        spec = registry.spec(name)
        tune = {k: v for k, v in program.get("tune", {}).items() if k in spec.params}
        bound = spec.validate({**tune, **overrides})
        if any(bound.get(k) != v for k, v in required.items()):
            return False
    return True


def _record_session(row, receipt, commands, clock, registry):
    requests = receipt["requests"]
    row.update(
        requests=requests, events=receipt["events"], ticks=receipt["ticks"],
        policy_steps=receipt["steps"], standby_steps=receipt["standby_steps"],
        controller_completed=receipt["completed"], session_elapsed_s=receipt["elapsed_s"],
        compile_attempts=sum(r.get("compile_attempts", 0) for r in requests),
        compile_repairs_count=sum(len(r.get("compile_repairs", ())) for r in requests),
    )
    if "error" in receipt:
        error = row["session_error"] = receipt["error"]
        last = row["operations"][-1] if row["operations"] else {}
        reason = last.get("reason", "")
        if error == "TimeoutError" and receipt.get("detail") == "control tick budget exhausted":
            row["reason"] = receipt["detail"]
        elif (last.get("success") is False and error in {"RuntimeError", "ValueError", "LookupError"}
                and (reason in _MOTION_STOPS or reason.startswith("unreachable_"))):
            row.update(reason=reason, controller_reason=reason)
        else:
            row["error"] = error
    if not requests:
        return
    first = requests[0]
    row["composition_ok"] = len(requests) == 1 and _composed(first.get("program", {}), registry)
    # The SDK counts sense() as the first policy dispatch. Time the first
    # changed setpoint at the jaw HAL, including provider and repair latency.
    first["first_policy_command_s"] = first["request_to_action_s"]
    first["request_to_action_s"] = None
    for i in range(first["standby_steps"], len(commands)):
        sent_ns, phase, moving, _ = commands[i]
        if moving:
            first.update(action_tick=i, action_phase=phase,
                         request_to_action_s=(sent_ns - clock.sent_ns[0]) * 1e-9)
            break
    for key in ("request_to_ready_s", "request_to_action_s", "request_to_done_s", "ttft_s", "adapt_s"):
        row[key] = first[key]


class _DrawerPeak:
    """Retain peak drawer travel from the clock's existing substep reads.

    This fixture sits below AuditedClock. SensorHAL exposes only observations
    from the outer 20 Hz port. The peg's substep peak is already in the clock.
    """

    def __init__(self, plant):
        self.reset, self.observe, self.step = plant.reset, plant.observe, plant.step
        self.joint_position_reference = getattr(plant, "joint_position_reference", None)
        self._read = plant._ground_truth_audit
        self.peak = 0.0

    def _ground_truth_audit(self):
        snap = self._read()
        self.peak = max(self.peak, snap["articulations"]["art_drawer_slide"]["qpos"])
        return snap


def _score(row, audit, peak_slide, released):
    snap = audit.last
    slide = snap["articulations"]["art_drawer_slide"]
    final_slide = slide["qpos"]
    # The peg starts 2 mm above the tray. Use its supported centre height.
    tray_z = slide["anchor_world"][2] + TRAY_HEIGHT_M
    rise = float(audit.high_z - (tray_z + PEG_HALF_LENGTH_M))
    peg = peg_metrics(snap, half_length_m=PEG_HALF_LENGTH_M, released=released)
    stages = {
        "stage1_drawer_opened": peak_slide >= 0.14,
        "stage2_peg_extracted": rise >= 0.045 - 1e-10,
        "stage3_peg_mated": peg["seated"],
        "stage4_drawer_closed": final_slide <= 0.05,
    }
    row.update(peg)
    row.update(stages)
    row.update(peak_drawer_qpos_m=peak_slide, final_drawer_qpos_m=final_slide,
               tray_z_m=tray_z, peak_rise_m=rise,
               control_samples=audit.samples, missing_control_ticks=audit.gaps,
               success=all(stages.values()))


def _episode(args, row):
    path = args.mjcf_path or resolve_mjcf("Panda")
    if path.is_dir():
        path = resolve_mjcf("Panda", path)
    raw, morph = make_mujoco(path, "workshop", row["seed"], noise=NOISE)
    session = None
    try:
        packet = check_initial(row, raw.initial, {})
        row.update(control_hz=raw.initial.control_hz, physics_hz=500)
        if isinstance(raw, AuditedClock):
            drawer = _DrawerPeak(raw._plant)
            raw._plant = drawer
            source = raw
            row["drawer_sample_hz"] = 500
        else:
            # A robot XML with a different source timestep uses the native
            # 20 Hz HAL port, even though the workshop advances in 2 ms steps.
            source = drawer = _DrawerPeak(raw)
            row["drawer_sample_hz"] = raw.initial.control_hz
        initial = source._ground_truth_audit()
        audit = PhysicalAuditor(source, initial["socket"]["center"], object_name="obj_peg_red",
                                noise_profile=NOISE, physics_dt_s=0.002)
        sensor = SensorHAL(raw, on_step=lambda *_: audit.sample(), max_steps=args.max_steps)
        sensor.last = sensor.initial = packet
        hal = _JawHAL(sensor, morph, packet)
        engine = UniversalManipulationEngine(hal, morph)
        _bind_engine(engine)
        row["operations"] = engine.runtime.history
        hal.phase = lambda: engine.runtime.ctx.phase
        registry = engine.registry()
        try:
            provider = (MockProvider([MOCK_PROGRAM]) if args.provider == "mock" else
                        _provider(args.provider, "workshop", args.model, args.effort))
            session = Session(hal=hal, provider=provider, registry=registry,
                              compile_retries=args.compile_retries)
            clock = _DispatchClock(session.executor)
            session.executor = clock
            receipt = session.run(TASK, system=SYSTEM, reset=False, seed=None,
                                  timeout_s=args.timeout_s, max_steps=args.max_steps)
            _record_session(row, receipt, hal.commands, clock, registry)
        finally:
            released = peg_released(sensor.last, engine.chain, audit.last, half_length_m=PEG_HALF_LENGTH_M)
            snap = settle(raw, sensor, row, 40)
            released = released and peg_released(sensor.last, engine.chain, snap, half_length_m=PEG_HALF_LENGTH_M)
            _score(row, audit, drawer.peak, released)
    finally:
        if session is not None:
            session.close()
        else:
            raw.close()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--provider", choices=("codex", "openai", "mock"), default="mock",
                        help="Live planner or a deterministic six-call program")
    parser.add_argument("--model", help="Planner model name")
    parser.add_argument("--effort", help="Reasoning effort passed to Codex")
    parser.add_argument("--compile-retries", type=int, default=1, help="Compiler-feedback retries")
    parser.add_argument("--seeds", type=seeds, default="0,1", help="Count or comma-separated seed IDs")
    parser.add_argument("--timeout-s", type=float, default=120, help="Planner deadline including retries")
    parser.add_argument("--max-steps", type=int, default=10000, help="Control budget including standby")
    parser.add_argument("--mjcf-path", type=Path, help="Panda XML path or directory")
    parser.add_argument("--output", type=Path, required=True, default=argparse.SUPPRESS,
                        help="New JSON receipt path or directory")
    args = parser.parse_args(argv)
    if args.max_steps < 1 or not np.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error("--max-steps and --timeout-s must be positive and finite")
    if args.compile_retries < 0:
        parser.error("--compile-retries must be nonnegative")
    rows = []
    for seed in args.seeds:
        row = dict(suite="mujoco", scene="workshop", robot="Panda", seed=seed, provider=args.provider,
                   noise_profile=NOISE, control_budget=args.max_steps, composition_ok=False,
                   success=False, compile_attempts=0, compile_repairs_count=0,
                   request_to_ready_s=None, request_to_action_s=None)
        try:
            _episode(args, row)
        except Exception as exc:
            # A provider exception may include credentials or a local command.
            row.update(error=type(exc).__name__, success=False, audit_status="error")
        rows.append(row)
        print(args.provider, seed, "composition", row["composition_ok"], "physical", row["success"],
              row.get("error") or row.get("reason", ""), flush=True)
    write_report(args.output, rows, "G8 long-horizon agent workshop", group_by=("provider",),
                 metadata={
                     "instruction": TASK, "system": SYSTEM, "mock": args.provider == "mock",
                     "model": args.model, "effort": args.effort, "seeds": args.seeds, "noise": NOISE,
                     "compile_retries": args.compile_retries, "timeout_s": args.timeout_s,
                     "max_steps": args.max_steps, "post_release_ticks": 40,
                     "composition": "Compiled call order, symbolic IDs and effective task parameters.",
                     "grounding": "After the opening command, separate the largest red RGB-D cluster "
                                  "from the tray. All remaining pixels feed normal scene reconstruction.",
                     "timing": "Dispatch to ready and to first changed setpoint, including all retries.",
                     "scoring": "Peak drawer travel and peg lift, then seated peg and closed drawer "
                                "after two seconds holding the last command.",
                 })
    if any(row.get("error") for row in rows):
        raise SystemExit("See error rows in receipt")


if __name__ == "__main__":
    main()
