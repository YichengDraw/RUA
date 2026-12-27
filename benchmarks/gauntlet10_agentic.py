"""G10 Surprise Workshop. Paired live RGB-D policies with a 500 Hz external audit."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.auditor import PhysicalAuditor, write_report
from rua.agentic import AgenticSession
from rua.providers import MockProvider, PlanResponse
from rua.sdk import Session


BLOCKED = "surprise_blocked_zone"
RELOCATE = "surprise_two_zone_relocate"
# Both parking options are always public. Only the RGB-D returns show which
# one contains a tall obstruction. Coordinates are fixed before the reset.
ZONES = {
    BLOCKED: {"target": (0.38, 0.22), "clear_zone": (0.38, 0.04)},
    RELOCATE: {"target": (0.39, 0.02), "clear_left": (0.39, 0.21),
               "clear_right": (0.39, -0.17)},
}
METHODS = {"rua_agentic": 4, "single_shot": 1}
NOISE = "realsense_d435"
PAD_HALF = 0.065
SLAB_HALF = (0.075, 0.040, 0.0225)
RED = "obj_box_red"
BLUE = "obj_slab_blue"
TASK = (
    "Place the red cube flat on the green 'target' pad. Leave the pad clear of "
    "other objects and keep them on the table. Use color IDs 'red' and 'blue'. "
    "Use sense() before grasp, squeeze_mm=3 and place clearance_mm=18."
)
SYSTEM = {
    "single_shot": "Make a single direct sense, grasp and place attempt in one RUA program.",
    "rua_agentic": (
        "Use the inventory to choose the next action. The blue slab can only be "
        "pushed. Use a vacant clear zone for parking and recheck the scene on "
        "the next turn after any push."
    ),
}
PICK_PLACE = 'sense()\ngrasp("red", squeeze_mm=3, lift_mm=95)\nplace("target", clearance_mm=18)'


def _inventory(prompt):
    # SDK embeds the turn prompt as a JSON string. A repair may append a
    # diagnostic and the rejected program after that first JSON line.
    for line in prompt.splitlines():
        if line.startswith('{"instruction":'):
            prompt = json.loads(line)["instruction"]
            break
    return json.loads(prompt.rsplit("\nSceneSummary: ", 1)[1].splitlines()[0])


def _overlaps(obj, xy, half):
    distance = np.abs(np.subtract(obj["centroid_m"][:2], xy))
    return bool(np.all(distance <= np.asarray(obj["size_m"][:2]) / 2 + half))


def reference_program(prompt: str, *, single_shot: bool = False) -> str:
    """Pure reference policy. The only episode-dependent input is the planner text."""
    scene = _inventory(prompt)
    zones, objects = scene["target_zones"], scene["objects"]
    target = zones["target"]
    blue = next((o for o in objects if o["color"] == "blue" and
                 _overlaps(o, target, PAD_HALF)), None)
    red = next((o for o in objects if o["color"] == "red"), None)
    if blue is not None and not single_shot:
        if scene["held_object"]:
            return "sense()"
        half = np.asarray(blue["size_m"][:2]) / 2
        free = [
            name for name, xy in zones.items() if name.startswith("clear_")
            and not any(o is not blue and _overlaps(o, xy, half) for o in objects)
        ]
        # An occluded side obstacle is a reason to reobserve, not a side hint.
        if len(free) != 1:
            return "sense()"
        return f'push("blue", "{free[0]}")'
    if scene["held_object"]:
        return 'place("target", clearance_mm=18)'
    if red is None:
        return "sense()"
    if (blue is None and np.linalg.norm(np.subtract(red["centroid_m"][:2], target)) <= 0.05
            and red["centroid_m"][2] <= scene["table_z_m"] + 0.060):
        return "hold(ticks=1) # DONE"
    return PICK_PLACE


class WorkshopMockProvider(MockProvider):
    def __init__(self, *, single_shot=False):
        super().__init__((), model="rgbd-reference")
        self.single_shot = single_shot

    def generate(self, prompt, *, images=(), system=None, timeout_s=120.0):
        self._check(images, timeout_s)
        start = monotonic()
        source = reference_program(prompt, single_shot=self.single_shot)
        return PlanResponse(source, self.model, "mock", None, None, monotonic() - start)


def _make_workshop(path, scenario, seed):
    """Extend the G7 workbench at MjSpec time, before compiling a fresh plant."""
    from benchmarks.baselines import AuditedClock, _robot_spec
    from rua.sim.mujoco_hal import (
        MuJoCoHAL, _add_box_object, _add_static_box, _attach_procedural_scene, _import_mujoco,
    )

    mj = _import_mujoco("egl")
    morph, _, _ = _robot_spec(path)
    spec = mj.MjSpec.from_file(str(path))
    _attach_procedural_scene(
        mj, spec, scene_type="nonprehensile_push", seed=None,
        table_center_xy=(0.52, 0.0), table_top_z=0.0, table_size_xy=(0.55, 0.70),
        add_wrist_camera=False, wrist_body_name=None, camera_width=320, camera_height=240,
    )
    zones = ZONES[scenario]
    target = zones["target"]
    slab = next(b for b in spec.bodies if b.name == BLUE)
    slab.pos = [*target, SLAB_HALF[2]]
    slab.geoms[0].size = list(SLAB_HALF)
    pad = next(g for g in spec.worldbody.geoms if g.name == "rua_target_zone")
    pad.pos = [*target, 0.0005]
    pad.size = [PAD_HALF, PAD_HALF, 0.0005]
    red_xy = (0.52, -0.14) if scenario == BLOCKED else (0.55, -0.09)
    _add_box_object(mj, spec, RED, [*red_xy, 0.025], [0.025] * 3,
                    [0.90, 0.12, 0.09, 1.0], mass=0.10)
    clear_side = None
    if scenario == RELOCATE:
        clear_side = str(np.random.default_rng(seed).choice(("left", "right")))
        occupied = zones["clear_right" if clear_side == "left" else "clear_left"]
        _add_static_box(mj, spec, "parking_obstacle", [*occupied, 0.06],
                        [0.040, 0.034, 0.06], [0.96, 0.73, 0.07, 1.0])

    model = spec.compile()
    if model.nkey:
        # Robot keyframes predate both appended free joints.
        for name in (RED, BLUE):
            start = model.jnt_qposadr[model.joint(name + "_freejoint").id]
            model.key_qpos[:, start:start + 7] = model.qpos0[start:start + 7]

    table = model.geom("rua_table_top").id
    props = {name: model.geom(name + "_geom").id for name in (RED, BLUE)}
    robot_geoms = set(np.flatnonzero(model.geom_bodyid)) - set(props.values())
    last_touch = {RED: -1, BLUE: -1}

    class WorkshopHAL(MuJoCoHAL):
        def _ground_truth_audit(self):
            snap = super()._ground_truth_audit()
            # Contact names, poses and velocities stay below the sensor port.
            for name, geom in props.items():
                touching = {
                    c.geom2 if c.geom1 == geom else c.geom1 for c in self._data.contact
                    if geom in (c.geom1, c.geom2)
                }
                if touching & robot_geoms:
                    last_touch[name] = snap["step_count"]
                obj = snap["objects"][name]
                obj["on_support"] = table in touching
                obj["last_robot_contact_tick"] = last_touch[name]
            rotation = self._data.xmat[model.geom_bodyid[props[BLUE]]].reshape(3, 3)
            snap["objects"][BLUE]["half_xy"] = np.abs(rotation[:2]) @ SLAB_HALF
            return snap

    plant = WorkshopHAL(
        model, scene_type=None, attach_scene=False, control_hz=500,
        camera_names=("overhead", "side"), noise=NOISE, seed=seed,
    )
    # Synchronize body kinematics and velocities after each integration step.
    plant._manipulation_scene = True
    return AuditedClock(plant), morph, clear_side


def _bind_engine(engine, zones):
    """Ground symbolic colors and declared table goals through the G4 interfaces."""
    from rua.primitives.manipulation import ManipulationRuntime

    class WorkshopRuntime(ManipulationRuntime):
        # Grasp and place normally enter history only after planning succeeds.
        def plan_grasp_sequence(self, *args, **kwargs):
            try:
                return super().plan_grasp_sequence(*args, **kwargs)
            except (RuntimeError, LookupError, ValueError) as exc:
                self.history.append(dict(op="grasp", object_id=kwargs["object_id"],
                                         success=False, reason=str(exc)))
                raise

        def plan_place_sequence(self, *args, **kwargs):
            try:
                return super().plan_place_sequence(*args, **kwargs)
            except (RuntimeError, LookupError, ValueError) as exc:
                self.history.append(dict(op="place", target_id=kwargs["target_id"],
                                         success=False, reason=str(exc)))
                raise

    ctx = engine.runtime.ctx
    engine.runtime = WorkshopRuntime(context=ctx)
    ctx.metadata["targets"] = zones

    def perceive(obs, morphology=None):
        scene, _, _ = engine.perceive(obs, build_esdf=False)
        objects = []
        assigned = set()
        for obj in scene.objects:
            r, g, b = obj.mean_rgb
            color = obj.color_name
            if r > 1.6 * max(g, b):
                color = "red"
            elif b > 1.6 * max(r, g):
                color = "blue"
            if color in ("blue", "red") and color not in assigned:
                assigned.add(color)
                obj = replace(obj, color_name=color, object_id=color)
            objects.append(obj)
        return replace(scene, objects=tuple(objects))

    def place(target_id, scene, mode, clearance_m):
        if ctx.active_grasp is None:
            return []
        return engine.place_synth.synthesize(
            scene.by_id(ctx.target_object_id), ctx.active_grasp, scene, engine._tcp_hand,
            mode=mode, target_xy=zones[target_id], release_clearance_m=clearance_m,
        )

    ctx.perceiver = SimpleNamespace(perceive=perceive)
    ctx.place_synthesizer = SimpleNamespace(synthesize=place)


def _target_clear(snap):
    slab = snap["objects"][BLUE]
    delta = np.abs(np.subtract(slab["pos"][:2], snap["target_zone"]["xy"]))
    return bool(np.any(delta > np.asarray(slab["half_xy"]) + PAD_HALF))


def _finish(row, audit, sensor):
    """Hold for 40 control ticks (1,000 physical steps), even on controller stops."""
    row["control_ticks"] = sensor.ticks
    sensor.max_steps = None
    hold = sensor.last_action if sensor.last_action is not None else sensor.last.q
    start_tick = audit.last.get("substeps_500hz", 0)
    released = audit.last["objects"][RED]["last_robot_contact_tick"] < start_tick
    row.update(audit.finish(lambda: sensor.step(hold), released=released))
    _score(row, audit.last, start_tick)


def _score(row, snap, start_tick):
    """Combine the independent placement audit with clearance and contact history."""
    cube, slab = snap["objects"][RED], snap["objects"][BLUE]
    v = float(np.linalg.norm(slab["linvel"]))
    w = float(np.linalg.norm(slab["angvel"]))
    stable = bool(slab["on_support"] and v < 0.025 and w < 0.25
                  and slab["last_robot_contact_tick"] < start_tick)
    row.update(slab_xyz_m=slab["pos"], target_clear=_target_clear(snap),
               slab_linear_m_s=v, slab_angular_rad_s=w, slab_stable=stable,
               settling_substeps=snap["substeps_500hz"] - start_tick)
    row["released"] &= cube["last_robot_contact_tick"] < start_tick
    row["stable_post_release"] &= row["released"]
    row["success"] = bool(row["lifted"] and row["placed"] and row["stable_post_release"]
                          and row["target_clear"] and stable and not row["missing_control_ticks"]
                          and row["settling_substeps"] == 1000 and not row.get("error"))


def _record(row, receipt, commands, dispatch):
    # The SDK's first command may be sense(). Report the first changed
    # setpoint on each turn, skipping all planner standby ticks.
    offset = 0
    for turn, sent in zip(receipt["turns"], dispatch.sent_ns):
        begin = offset + turn["standby_steps"]
        offset = begin + turn["steps"]
        turn["first_policy_command_s"] = turn["request_to_action_s"]
        turn["request_to_action_s"] = next(
            ((time - sent) * 1e-9 for time, _, moving, _ in commands[begin:offset] if moving), None
        )
    first, last = receipt["turns"][0], receipt["turns"][-1]
    row.update(receipt, request_to_ready_s=first["request_to_ready_s"],
               request_to_action_s=first["request_to_action_s"],
               compile_attempts=sum(t["compile_attempts"] for t in receipt["turns"]),
               controller_completed=last["stop_reason"] is None, reason=last["stop_reason"])
    motion_errors = {"RuntimeError", "LookupError", "KeyError", "ValueError", "_Blocked",
                     "TimeoutError", "BudgetExceeded"}
    if last["error"] and (last["error"] not in motion_errors or not last["program"]):
        row["error"] = last["error"]


def _episode(args, row, shared):
    from benchmarks.baselines import SensorHAL, _fixed_housings, resolve_mjcf
    from benchmarks.gauntlet4_agent_dx import _DispatchClock, _JawHAL, _provider
    from benchmarks.gauntlet5_articulated import check_initial
    from rua.engine import UniversalManipulationEngine
    from rua.planning import MotionPlanner

    path = args.mjcf_path or resolve_mjcf("Panda")
    if path.is_dir():
        path = resolve_mjcf("Panda", path)
    scenario, method, seed = row["scene"], row["method"], row["seed"]
    raw, morph, row["clear_side"] = _make_workshop(path, scenario, seed)
    session = None
    try:
        initial = check_initial(row, raw.reset(seed=seed), shared)
        morph = replace(morph, home_q=initial.q[:morph.dof].copy())
        if MotionPlanner(morph).state_clearance(morph.home_q) < 0:
            morph = _fixed_housings(morph)
        zones = ZONES[scenario]
        audit = PhysicalAuditor(raw, zones["target"], object_name=RED, noise_profile=NOISE,
                                physics_dt_s=0.002)
        sensor = SensorHAL(raw, on_step=lambda *_: audit.sample(), max_steps=args.max_steps)
        sensor.initial = sensor.last = initial
        hal = _JawHAL(sensor, morph, initial)
        engine = UniversalManipulationEngine(hal, morph)
        _bind_engine(engine, zones)
        hal.phase = lambda: engine.runtime.ctx.phase
        row.update(control_hz=initial.control_hz, physics_hz=500)
        try:
            provider = (WorkshopMockProvider(single_shot=method == "single_shot")
                        if args.provider == "mock" else
                        _provider(args.provider, scenario, args.model, args.effort))
            session = Session(hal=hal, provider=provider, registry=engine.registry())
            session.executor = clock = _DispatchClock(session.executor)

            def stop():
                # External termination only. Final scoring always runs separately.
                snap = audit.last
                cube = snap["objects"][RED]
                return sensor.ticks >= args.max_steps or (
                    audit.high_z - audit.initial[2] >= 0.045 and _target_clear(snap) and
                    cube["on_support"] and cube["last_robot_contact_tick"] < snap["substeps_500hz"] and
                    np.linalg.norm(np.subtract(cube["pos"][:2], zones["target"])) <= 0.06
                )

            agent = AgenticSession(session, engine.runtime, goal_check_fn=stop)
            receipt = agent.run_agentic(TASK, system=SYSTEM[method], max_turns=METHODS[method],
                                        timeout_s=args.timeout_s, max_steps_per_turn=args.max_steps)
            if sensor.ticks >= args.max_steps:
                receipt["termination"] = "control_budget"
            _record(row, receipt, hal.commands, clock)
        finally:
            _finish(row, audit, sensor)
    finally:
        if session is not None:
            session.close()
        else:
            raw.close()


def main(argv=None):
    from benchmarks.baselines import seeds

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("mock", "codex", "openai"), default="mock")
    parser.add_argument("--model")
    parser.add_argument("--effort")
    parser.add_argument("--seeds", type=seeds, default="0,1", help="Count or comma-separated IDs")
    parser.add_argument("--scenarios", nargs="+", default=list(ZONES))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mjcf-path", type=Path, help="Panda XML file or MJCF directory")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--max-steps", type=int, default=3000, help="Total control ticks per episode")
    args = parser.parse_args(argv)
    scenarios = [name for group in args.scenarios for name in group.split(",")]
    if not set(scenarios) <= ZONES.keys() or len(set(scenarios)) != len(scenarios):
        parser.error(f"select distinct scenarios from {tuple(ZONES)}")
    if args.max_steps < 1 or not np.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error("step and time budgets must be positive and finite")
    rows = []
    for scenario in scenarios:
        for seed in args.seeds:
            shared = {}
            for method, turns in METHODS.items():
                row = dict(suite="mujoco", scene=scenario, method=method, robot="Panda", seed=seed,
                           provider=args.provider, noise_profile=NOISE, max_turns=turns,
                           control_budget=args.max_steps, success=False)
                try:
                    _episode(args, row, shared)
                except Exception as exc:
                    row.update(error=type(exc).__name__, success=False, audit_status="error")
                rows.append(row)
                print(scenario, seed, method, row["success"], row.get("error") or row.get("reason"),
                      flush=True)
    write_report(args.output, rows, "G10 Surprise Workshop", group_by=("scene", "method"),
                 metadata={
                     "instruction": TASK, "systems": SYSTEM, "zones": ZONES, "max_turns": METHODS,
                     "provider": args.provider, "model": args.model, "effort": args.effort,
                     "seeds": args.seeds, "scenarios": scenarios, "timeout_s": args.timeout_s,
                     "noise": NOISE, "control_budget": args.max_steps, "compile_retries": 1,
                     "post_release_ticks": 40, "physics_hz": 500,
                     "comparison": "Direct single-shot pick/place vs observation-driven replanning. "
                                   "Mock uses scripted policies, each reading the current inventory.",
                     "scoring": "Lift, place on table, release, settle for two seconds, "
                                "and clear the blue slab from the pad while keeping it on the table.",
                 })
    if any(row.get("error") for row in rows):
        raise SystemExit("See error rows in receipt")


if __name__ == "__main__":
    main()
