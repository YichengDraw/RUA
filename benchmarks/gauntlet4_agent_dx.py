"""Live agent composition on a noisy tabletop. Run with python -m benchmarks.gauntlet4_agent_dx.

The SDK's Session.run owns the provider worker, Pipeline and EventPolicy. The
compatibility handle below submits amendments to that same live session.
Mock runs exercise the controller and physics, but do not measure model quality.
"""

from __future__ import annotations

import argparse
import os
import shlex
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from time import monotonic, monotonic_ns
from types import SimpleNamespace

import numpy as np

from benchmarks.auditor import PhysicalAuditor, write_report
from benchmarks.baselines import (
    OpenLoopWaypointBaseline,
    SensorHAL,
    frame_digest,
    make_mujoco,
    resolve_mjcf,
    run_mujoco,
    seeds,
)
from rua import Session, UniversalGraspPlaceEngine
from rua.primitives.manipulation import ManipulationRuntime
from rua.providers import CodexCLIProvider, MockProvider, OpenAICompatibleProvider
from rua.recovery import DisturbanceMonitor
from rua.types import rodrigues

ZONES = {"left": (0.38, 0.22), "right": (0.60, 0.22)}
SCENARIOS = ("compose", "amend", "escalate")
TASK = (
    "Pick up the red box and put it in the left zone. Sense first. "
    "Use 3 mm of squeeze and leave 18 mm of clearance during placement."
)
SYSTEM = (
    "Output only RUA program text. The red box has ID 'red'. Zone IDs are 'left' and "
    "'right'. For every request, including a destination change during approach, "
    "return a complete sequence: sense, grasp, place. Use numeric squeeze_mm on "
    "grasp and clearance_mm on place. Call sense() without arguments. Grasp takes "
    "only the object ID as a positional argument. Place takes only the zone ID "
    "as a positional argument. Use keyword arguments for all numeric parameters. "
    "A new destination supersedes the old one."
)
WATCH = (
    " Also define on_event(event, state, params). If event['kind'] == 'camera_bump', "
    "issue only hold(ticks=4). Leave all other event kinds unhandled."
)
REPLAN = (
    "Camera displacement persists after stabilization. Re-sense and retry the red box "
    "to the left zone. Increase the original 3 mm squeeze and 18 mm placement clearance."
)


def _provider(name, scenario, model, effort=None):
    if name == "codex":
        command = os.getenv("RUA_CODEX_COMMAND")
        return CodexCLIProvider(
            model=model, effort=effort, command=shlex.split(command) if command else None,
        )
    if name == "openai":
        return OpenAICompatibleProvider(
            model=model, api_key=os.environ["OPENAI_API_KEY"], base_url=os.getenv("OPENAI_BASE_URL")
        )
    primary = (
        "sense(voxel_mm=15)\n"
        "grasp('red', squeeze_mm=3, speed=0.45, lift_mm=95)\n"
        "place('left', clearance_mm=18, release_slow=1)"
    )
    if scenario == "amend":
        return MockProvider([primary, primary.replace("'left'", "'right'")])
    if scenario == "escalate":
        handler = (
            "def on_event(event, state, params):\n"
            "    if event['kind'] == 'camera_bump':\n"
            "        hold(ticks=4)\n"
        )
        return MockProvider([handler + primary, (
            "sense(voxel_mm=12)\n"
            "grasp('red', squeeze_mm=5, speed=0.35, lift_mm=110)\n"
            "place('left', clearance_mm=35, release_slow=1)"
        )])
    return MockProvider([primary])


class _LiveSession(Session):
    """Expose an amendment handle on SDKs with run/emit but no start_live."""

    def start_live(self, instruction, *, on_tick, **kwargs):
        class Run:
            def amend(run, text):
                self.emit({"kind": "amend", "instruction": text})

        run = Run()

        def monitor(obs):
            return on_tick(run, obs)

        start = monotonic()
        result = self.run(instruction, monitor=monitor, **kwargs)
        # Session.run checks the monitor *before* a policy tick. A terminal
        # local hold needs one more observation after its last command, or
        # escalation would interrupt the hold before all four ticks ran.
        if not (result["completed"] and result["events"] and result["events"][-1]["local"]):
            return result
        event = monitor(self.hal.observe())
        if not event or event.get("kind") != "escalate":
            return result
        remaining = kwargs["max_steps"] - result["ticks"]
        if remaining <= 0:
            return result
        kwargs.update(max_steps=remaining, reset=False, seed=None)
        followup = self.run(event["instruction"], monitor=monitor, **kwargs)
        for request in followup["requests"]:
            request["at_step"] += result["steps"]
        for record in followup["events"]:
            record["event"]["step"] += result["steps"]
        result["events"].append({
            "event": {**event, "step": result["steps"]},
            "local": False, "source": "post_hold_monitor",
        })
        for key in ("requests", "events", "steps", "ticks", "observations", "standby_steps"):
            followup[key] = result[key] + followup[key]
        followup["elapsed_s"] = monotonic() - start
        return followup


class _DispatchClock:
    """Stamp submission before the provider worker can start, including queue time."""

    def __init__(self, executor):
        self.executor = executor
        self.sent_ns = []

    def submit(self, *args, **kwargs):
        self.sent_ns.append(monotonic_ns())
        return self.executor.submit(*args, **kwargs)

    def shutdown(self, *args, **kwargs):
        return self.executor.shutdown(*args, **kwargs)


class _JawHAL:
    """Represent two opposed prismatic fingers as one aperture in metres."""

    def __init__(self, sensor, morph, initial):
        self.sensor = sensor
        dof = self.dof = morph.dof
        hand = morph.hand
        self.fingers = np.asarray(hand.hand_joint_indices)
        if sensor.capabilities.dof != dof + 2 or sorted(self.fingers) != [dof, dof + 1]:
            raise ValueError("The Panda scene must expose two finger joints")
        if len(hand.open_ctrl) == len(self.fingers):
            self.closed = np.asarray(hand.closed_ctrl)
            opened = np.asarray(hand.open_ctrl)
        else:
            # A single tendon command can drive both finger joints.
            sampled = morph.metadata.get("hand_q_samples")
            gaps = hand.aperture_samples_m
            if sampled is not None and gaps is not None and len(gaps) > 1:
                order = np.argsort(gaps)
                self.closed, opened = np.asarray(sampled)[order[[0, -1]]]
            else:
                self.closed = np.zeros(len(self.fingers))
                opened = np.full(len(self.fingers), hand.max_aperture_m / 2)
        travel = opened - self.closed
        self.minimum = hand.min_aperture_m
        self.sign = np.sign(travel)
        # Physical travel comes from the two slide limits, independent of the
        # conservative max grasp width estimated from the pad geometry.
        self.ratio = travel / np.abs(travel).sum()
        self.capabilities = replace(sensor.capabilities, dof=dof + 1, gripper_width_index=dof)
        self.latest = self._project(initial)
        self.commands = []
        self.released = False
        self.last_command = self.latest.q.copy()
        self.phase = lambda: "idle"

    def _project(self, obs):
        width = (obs.gripper_width_m[0] if obs.gripper_width_m is not None else
                 self.minimum + self.sign @ (obs.q[self.fingers] - self.closed))
        q = np.r_[obs.q[:self.dof], width]
        dq = np.r_[obs.dq[:self.dof], self.sign @ obs.dq[self.fingers]]
        # Preserve virtual work, tau_jaw * dwidth = tau_fingers @ dfingers.
        effort = None if obs.effort is None else np.r_[
            obs.effort[:self.dof], self.ratio @ obs.effort[self.fingers]]
        return replace(obs, q=q, dq=dq, effort=effort, gripper_width_m=np.array([width]))

    def observe(self):
        self.latest = self._project(self.sensor.observe())
        return self.latest

    def reset(self, *, seed=None):
        self.latest = self._project(self.sensor.reset(seed=seed))
        return self.latest

    def step(self, action, *, mode="joint_pos"):
        entered = monotonic_ns()
        phase = self.phase()
        target = np.asarray(action)
        delta = target - self.latest.q if mode == "joint_pos" else target
        moving = bool(np.any(np.abs(delta) > 1e-7))
        setpoint = target.copy() if mode == "joint_pos" else self.latest.q + target
        opening = phase == "place" and setpoint[-1] > self.last_command[-1] + 1e-4
        raw = np.empty(self.sensor.capabilities.dof)
        raw[:self.dof] = target[:-1]
        if mode == "joint_pos":
            raw[self.fingers] = self.closed + self.ratio * (target[-1] - self.minimum)
        else:
            raw[self.fingers] = self.ratio * target[-1]
        sent = monotonic_ns()
        obs = self.sensor.step(raw, mode=mode)
        self.commands.append((sent, phase, moving, entered))
        self.released |= bool(opening)
        self.last_command = setpoint
        self.latest = self._project(obs)
        return self.latest

    def close(self):
        self.sensor.close()


def _bind_engine(engine):
    """Bind the registry's scene/target_id protocol to the engine synthesizers."""
    ctx = engine.runtime.ctx
    elapsed = defaultdict(float)
    counts = []

    def timed(key, fn, *args, **kwargs):
        start = monotonic()
        try:
            return fn(*args, **kwargs)
        finally:
            elapsed[key] += 1000 * (monotonic() - start)

    def perceive(obs, morphology=None):
        if not obs.cameras:
            obs = engine.hal.observe()
        rotations = ctx.metadata.get("camera_rotations", {})
        if rotations:
            frames = []
            for camera in obs.cameras:
                if camera.name in rotations and camera.extrinsics is not None:
                    pose = camera.extrinsics.copy()
                    pose[:3, :3] = rotations[camera.name] @ pose[:3, :3]
                    camera = replace(camera, extrinsics=pose)
                frames.append(camera)
            obs = replace(obs, cameras=tuple(frames))
        scene, _, _ = timed("perceive_ms", engine.perceive, obs, build_esdf=False)
        # The shaded red box and a wooden obstacle can both be labeled brown.
        # Use red chromaticity, which is stable under exposure changes.
        if not scene.objects:
            return scene

        def redness(obj):
            r, g, b = map(float, obj.mean_rgb)
            return (r - max(g, b)) / max(r + g + b, 1e-8)

        box = max(scene.objects, key=redness)
        if redness(box) <= 0:
            return scene
        objects = tuple(replace(o, object_id="red") if o.object_id == box.object_id else o
                        for o in scene.objects)
        return replace(scene, objects=objects)

    def grasp(obj, scene, hand):
        result = timed("grasp_synth_ms", engine.grasp_synth.synthesize, obj, scene, hand)
        counts.append({"grasp": len(result), "object_id": obj.object_id})
        return result

    def place(target_id, scene, mode, clearance_m):
        if ctx.active_grasp is None:
            return []
        result = timed(
            "place_synth_ms", engine.place_synth.synthesize,
            scene.by_id(ctx.target_object_id), ctx.active_grasp, scene, engine._tcp_hand,
            mode=mode, target_xy=ZONES[target_id], release_clearance_m=clearance_m,
        )
        counts.append({"place": len(result), "zone": target_id})
        return result

    class TimedRuntime(ManipulationRuntime):
        def sense(self, *args, **kwargs):
            return timed("sense_ms", super().sense, *args, **kwargs)

        def plan_grasp_sequence(self, *args, **kwargs):
            return timed("sequence_ms", super().plan_grasp_sequence, *args, **kwargs)

        def plan_place_sequence(self, *args, **kwargs):
            return timed("sequence_ms", super().plan_place_sequence, *args, **kwargs)

    ctx.perceiver = SimpleNamespace(perceive=perceive)
    ctx.grasp_synthesizer = SimpleNamespace(synthesize=grasp)
    ctx.place_synthesizer = SimpleNamespace(synthesize=place)
    engine.runtime = TimedRuntime(context=ctx)
    return elapsed, counts


class _Scenario:
    def __init__(self, name, engine, perturb):
        self.name = name
        self.engine = engine
        self.perturb = perturb
        self.monitor = DisturbanceMonitor()
        self.started = None
        self.detected = None
        self.change_ns = None
        self.evidence = {}

    def _side_view(self):
        fresh = self.engine.hal.observe()
        side = tuple(c for c in fresh.cameras if c.name == "side")
        return self.engine.perceiver.perceive(replace(fresh, cameras=side))

    def on_tick(self, run, obs):
        hal = self.engine.hal
        tick = len(hal.commands)
        if self.name == "compose":
            return
        if self.started is None:
            if not tick or hal.commands[-1][1] != "approach" or not hal.commands[-1][2]:
                return
            self.started = tick
            if self.name == "amend":
                self.evidence["amend_tick"] = tick
                self.change_ns = monotonic_ns()
                run.amend("move target to the right zone")
                return
            scene = self._side_view()
            self.table_normal = scene.table_normal
            self.monitor.set_table_baseline(scene.table_normal, scene.table_z_m)
            self.perturb(rot_deg=(10, 0, 0), pos_m=(0, 0, 0), camera_name="side")
            self.evidence.update(injected=True, injection_tick=tick, tilt_x_deg=10)
            return
        if self.name != "escalate" or self.evidence.get("escalated"):
            return
        if tick <= self.started or (self.detected is not None and tick < self.detected + 4):
            return
        scene = self._side_view()
        event = self.monitor.check_camera_bump(
            scene.table_normal, scene.table_z_m, step=tick, timestamp_ns=scene.timestamp_ns
        )
        if event is None:
            return
        if self.detected is None:
            self.detected = tick
            self.evidence.update(detected=True, detection_tick=tick, first_detection=event.detail)
            self.monitor.acknowledge(event.kind)
            return {"kind": event.kind, **event.detail}
        # Register the displaced view against the pre-event table normal.
        # Only the two depth estimates enter this tilt correction.
        axis = np.cross(scene.table_normal, self.table_normal)
        angle = np.arctan2(np.linalg.norm(axis), scene.table_normal @ self.table_normal)
        if np.linalg.norm(axis) > 1e-8:
            rotation = rodrigues(axis / np.linalg.norm(axis), angle)
            self.engine.runtime.ctx.metadata["camera_rotations"] = {"side": rotation}
            self.evidence["estimated_tilt_deg"] = float(np.degrees(angle))
        self.evidence.update(escalated=True, escalation_tick=tick, repeat_detection=event.detail,
                             stabilization_ticks=tick - self.detected)
        self.change_ns = monotonic_ns()
        return {"kind": "escalate", "instruction": REPLAN, **event.detail}


def _measure(receipt, commands, sent_ns):
    """SDK at_step counts policy ticks. Insert standby ticks to index actual HAL calls."""
    requests = receipt["requests"]
    standby = 0
    for n, request in enumerate(requests):
        standby += request["standby_steps"]
        first = request["at_step"] + standby
        sdk_action = request["request_to_action_s"]
        request["first_policy_command_s"] = sdk_action
        request["request_to_action_s"] = None
        ready = request["request_to_ready_s"]
        done = request["request_to_done_s"]
        request["compile_and_install_s"] = ready - done if None not in (ready, done) else None
        if sdk_action is None:
            continue
        # Cross-check SDK policy dispatch against a direct measurement at HAL entry.
        request["sdk_clock_difference_s"] = (commands[first][3] - sent_ns[n]) / 1e9 - sdk_action
        end = min((e["event"]["step"] + standby for e in receipt["events"]
                   if e["event"]["step"] > request["at_step"]), default=len(commands))
        for index in range(first, min(end, len(commands))):
            sent, phase, moving, _ = commands[index]
            if moving and phase in {"approach", "carry", "place"}:
                request["action_tick"] = index
                request["action_phase"] = phase
                request["request_to_action_s"] = (sent - sent_ns[n]) / 1e9
                break
    for event in receipt["events"]:
        if not event.get("local") and "detected_to_action_s" in event:
            # The SDK's event timestamp covers the first policy command, including sense.
            event["detected_to_first_policy_command_s"] = event.pop("detected_to_action_s")
    return requests


def _composed(request, zone):
    steps = request.get("program", {}).get("steps", [])
    if [s[0] for s in steps] != ["sense", "grasp", "place"]:
        return None
    if steps[1][1] != "red" or steps[2][1] != zone:
        return None
    tune = request["program"]["tune"]
    params = [{**tune, **(s[-1] if isinstance(s[-1], dict) else {})} for s in steps[1:]]
    if "squeeze_mm" in params[0] and "clearance_mm" in params[1]:
        return params[0]["squeeze_mm"], params[1]["clearance_mm"]


def _episode(path, seed, scenario, args, row, shared_start=None):
    noise = "realsense_d435"
    raw, morph = make_mujoco(path, "tabletop", seed, noise=noise)
    session = None
    try:
        initial = raw.reset(seed=seed)
        if shared_start is not None:
            shared_start["obs"] = initial
        row.update(initial_rgbd_sha256=frame_digest(initial), control_budget=args.max_steps)
        goal = "right" if scenario == "amend" else "left"
        audit = PhysicalAuditor(raw, ZONES[goal], noise_profile=noise, physics_dt_s=raw.physics_dt_s)
        sensor = SensorHAL(raw, on_step=lambda *_: audit.sample(), max_steps=args.max_steps)
        sensor.last = sensor.initial = initial
        hal = _JawHAL(sensor, morph, initial)
        engine = UniversalGraspPlaceEngine(hal, morph)
        times, counts = _bind_engine(engine)
        hal.phase = lambda: engine.runtime.ctx.phase
        case = _Scenario(scenario, engine, raw.bump_camera)
        provider = _provider(args.provider, scenario, args.model, getattr(args, "effort", None))
        session_type = Session if hasattr(Session, "start_live") else _LiveSession
        session = session_type(
            hal=hal,
            provider=provider,
            registry=engine.registry(),
            compile_retries=args.compile_retries,
        )
        clock = _DispatchClock(session.executor)
        session.executor = clock
        row["candidate_counts"] = counts
        try:
            receipt = session.start_live(
                TASK + (WATCH if scenario == "escalate" else ""), system=SYSTEM,
                # The HAL already reset once for the audited RGB-D frame.
                # Passing a non-null seed to Session.run forces another reset.
                on_tick=case.on_tick, reset=False, seed=None, timeout_s=args.timeout_s,
                max_steps=args.max_steps,
            )
            requests = _measure(receipt, hal.commands, clock.sent_ns)
            row.update(requests=requests, events=receipt["events"], ticks=receipt["ticks"],
                       standby_steps=receipt["standby_steps"], completed=receipt["completed"],
                       session_elapsed_s=receipt["elapsed_s"], control_hz=receipt["control_hz"],
                       compile_attempts=sum(r.get("compile_attempts", 1) for r in requests),
                       compile_repairs_count=sum(len(r.get("compile_repairs") or ()) for r in requests))
            if "error" in receipt:
                row["error"] = receipt["error"]
            # For live changes score the new request only. Missing replans stay missing.
            expected = 1 if scenario == "compose" else 2
            if len(requests) >= expected:
                focus = requests[expected - 1]
                for key in ("request_to_ready_s", "request_to_action_s", "adapt_s", "ttft_s",
                            "request_to_done_s", "compile_and_install_s"):
                    row[key] = focus[key]
                if case.change_ns is not None and len(clock.sent_ns) >= expected:
                    delay = (clock.sent_ns[expected - 1] - case.change_ns) / 1e9
                    row["change_to_dispatch_s"] = delay
                    for state in ("ready", "action"):
                        elapsed = row["request_to_" + state + "_s"]
                        row["change_to_" + state + "_s"] = None if elapsed is None else delay + elapsed
                before = _composed(requests[0], "left")
                after = _composed(focus, goal)
                valid = bool(before == (3, 18) and after and len(requests) == expected)
                if scenario == "amend":
                    valid = valid and "amend_tick" in case.evidence
                if scenario == "escalate":
                    held = any(
                        e["local"] and e.get("program", {}).get("steps") == [["hold", {"ticks": 4}]]
                        for e in receipt["events"]
                    )
                    valid = (valid and case.evidence.get("escalated", False)
                             and held and case.evidence.get("stabilization_ticks") == 4
                             and after[0] > before[0] and after[1] > before[1])
                row["composition_ok"] = valid and all(
                    r["request_to_action_s"] is not None for r in requests
                ) and receipt["completed"]
        finally:
            row.update(case.evidence)
            row["operations"] = engine.runtime.history
            if "sense_ms" in times:
                times["esdf_ms"] = times["sense_ms"] - times.get("perceive_ms", 0)
            if "sequence_ms" in times:
                times["plan_ms"] = (times["sequence_ms"] - times.get("grasp_synth_ms", 0)
                                    - times.get("place_synth_ms", 0))
            hold = hal.last_command.copy()
            row["control_ticks"] = sensor.ticks
            sensor.max_steps = None
            row.update(audit.finish(lambda: hal.step(hold), released=hal.released, timings_ms=times))
            if "error" in row:
                row["success"] = False
    finally:
        if session is not None:
            session.close()
        else:
            raw.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("codex", "openai", "mock"), default="mock")
    parser.add_argument("--model")
    parser.add_argument("--effort", help="Reasoning effort passed to the Codex provider")
    parser.add_argument("--seeds", default="1")
    parser.add_argument("--mjcf-path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-s", type=float, default=120)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument(
        "--compile-retries",
        type=int,
        default=1,
        help="Automatic compiler-feedback repair attempts on ProgramError (0 disables repair)",
    )
    parser.add_argument("--open-loop", action="store_true",
                        help="Add D for physical placement in compose only, using identical initial RGB-D")
    args = parser.parse_args()
    path = args.mjcf_path or resolve_mjcf("Panda")
    if path.is_dir():
        path = resolve_mjcf("Panda", path)
    rows = []
    for seed in seeds(args.seeds):
        pair = {}
        for scenario in SCENARIOS:
            row = {
                "scenario": scenario, "seed": seed, "provider": args.provider,
                "composition_ok": False, "success": False, "request_to_ready_s": None,
                "request_to_action_s": None, "adapt_s": None,
            }
            rows.append(row)
            try:
                _episode(path, seed, scenario, args, row, pair if scenario == "compose" else None)
            except Exception as exc:  # noqa: BLE001 - Record every failed episode.
                # Provider and OS errors can include keys, commands or local paths.
                row.update(error=type(exc).__name__, success=False)
            print(scenario, seed, "composition", row["composition_ok"], "physical", row["success"],
                  row.get("error", ""), flush=True)
        if args.open_loop:
            baseline = run_mujoco(path, "tabletop", seed, policy=OpenLoopWaypointBaseline,
                                  shared_start=pair, max_steps=args.max_steps)
            baseline.update(scenario="compose", provider="open_loop")
            rows.append(baseline)
            print("compose", seed, "open_loop physical", baseline["success"],
                  baseline.get("error", ""), flush=True)
    write_report(args.output, rows, title="Live agent composition", group_by=("scenario", "provider"),
                 metadata={
                     "session": ("Session.start_live" if hasattr(Session, "start_live") else
                                 "Session.run + emit. A terminal local hold is followed by a monitor "
                                 "check and, if needed, a second run on the same live HAL."),
                     "open_loop": ("D compares physical placement in compose only. Fixed waypoints "
                                   "have no provider latency, live amendments or escalation."
                                   if args.open_loop else None),
                     "zones_xy_m": ZONES,
                     "mock": args.provider == "mock",
                     "compile_retries": args.compile_retries,
                     "timing": "Initial request for compose, replacement request for amend and escalate. "
                               "Action excludes standby, sensing and unchanged setpoints. "
                               "change_to_ready_s starts at amendment or escalation. adapt_s is "
                               "first token to ready and is null for non-streamed responses.",
                     "stages": "ESDF includes sensing overhead after subtracting perception. "
                               "Planning includes trajectory assembly after subtracting synthesis.",
                 })
    return int(any(row.get("error") for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
