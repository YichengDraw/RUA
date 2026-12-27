"""G7 pushing, tool use and uprighting in MuJoCo and native ManiSkill tasks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.auditor import write_report
from benchmarks.baselines import BudgetExceeded, _workspace, error_row
from benchmarks.gauntlet5_articulated import mujoco_trials, settle
from benchmarks.gauntlet6_mating import (
    add_suite_args,
    native_rows,
    parse_suite_args,
    record_trace,
)
from rua.nonprehensile import (
    ExtrinsicUprightController,
    PlanarPushingController,
    ToolFrameAdapter,
)
from rua.sim.mujoco_hal import quat_to_rotmat

PUSH = "nonprehensile_push"
TOOL = "nonprehensile_tool"
UPRIGHT = "nonprehensile_upright"
SCENES = {
    PUSH: ("rua_closed_loop", "open_loop"),
    TOOL: ("rua_tool_pull",),
    UPRIGHT: ("rua_upright",),
}
# Task instructions are fixed relative to the table centre before reset.
PAD_OFFSETS = {PUSH: (0.08, 0.12), TOOL: (0.02, 0.06)}
OBJECTS = {PUSH: "obj_slab_blue", TOOL: "obj_puck_red", UPRIGHT: "obj_peg_green"}
MANI_TASKS = {
    "PushCube-v1": "rua_push",
    "PullCube-v1": "rua_pull",
    "PullCubeTool-v1": "rua_tool_pull",
    "PokeCube-v1": "rua_tool_poke",
    "LiftPegUpright-v1": "rua_upright",
    "PushT-v1": "rua_stick_push",
}
NATIVE_STEPS = {
    task: 100 if task in ("PullCubeTool-v1", "PushT-v1") else 50 for task in MANI_TASKS
}


def _score(row, snap):
    """Evaluate final states in the fixture's frame after 40 idle control ticks."""
    scene = row["scene"]
    obj = snap["objects"][OBJECTS[scene]]
    pos = np.asarray(obj["pos"])
    linear = float(np.linalg.norm(obj["linvel"]))
    angular = float(np.linalg.norm(obj["angvel"]))
    stable = linear < 0.025 and angular < 0.25
    row.update(
        object=OBJECTS[scene],
        final_xyz_m=pos.tolist(),
        linear_m_s=linear,
        angular_rad_s=angular,
        stable_post_release=stable,
    )
    if scene == UPRIGHT:
        # The 130 x 32 x 32 mm peg is long along its local X axis. Either end
        # may rest on the table. MuJoCo gives scalar-first quaternions.
        vertical = abs(quat_to_rotmat(obj["quat"])[2, 0])
        tilt = float(np.degrees(np.arccos(np.clip(vertical, 0, 1))))
        upright = tilt <= 18.0 + 1e-10
        row.update(upright_deg=tilt, upright=upright, success=stable and upright)
        return
    goal = np.asarray(snap["target_zone"]["xy"])
    error = float(np.linalg.norm(pos[:2] - goal))
    tolerance = 0.06 if scene == PUSH else 0.07
    placed = error <= tolerance + 1e-10
    row.update(
        target_xy_m=goal.tolist(),
        xy_error_m=error,
        pos_tol_m=tolerance,
        placed=placed,
        success=placed and (scene == TOOL or stable),
    )


def _run_mujoco(engine, row, max_steps):
    scene = row["scene"]
    if scene == UPRIGHT:
        row["object_query"] = "green"
        # A compliant single tendon needs the full closing stroke under load.
        coupled = engine.morphology.metadata.get("tendon_driven", False)
        squeeze = engine.morphology.hand.max_aperture_m if coupled else 0.018
        row["squeeze_m"] = squeeze
        if coupled:
            pad_to_tcp = engine._pad_to_tcp()
            row["pad_to_tcp"] = pad_to_tcp.as_matrix().tolist()
            return ExtrinsicUprightController(engine.chain, engine.morphology).upright(
                engine.hal,
                engine.perceiver,
                lambda scene: engine._select_object(scene, "green"),
                squeeze_m=squeeze,
                max_steps=max_steps,
                pad_to_tcp=pad_to_tcp,
            )
        return engine.upright_object("green", squeeze_m=squeeze, max_steps=max_steps)
    center = _workspace(engine.morphology)["table_center_xy"]
    target_xy = np.add(center, PAD_OFFSETS[scene])
    row.update(goal_source="table_relative_pad", requested_xy_m=target_xy.tolist())
    if scene == TOOL:
        # Cover the pad distance and scene jitter with up to three sweeps.
        row.update(tool_query="yellow", object_query="red", stroke_m=0.24, max_strokes=3)
        if engine.morphology.metadata.get("tendon_driven", False):
            pad_to_tcp = engine._pad_to_tcp()
            row.update(pad_to_tcp=pad_to_tcp.as_matrix().tolist(), grip="full_tendon_closure")
            controller = PlanarPushingController(engine.chain, engine.morphology)
            return controller.push_to_goal(
                engine.hal, engine.perceiver, lambda s: engine._select_object(s, "red"),
                target_xy, mode="tool_pull", hook_selector=lambda s: engine._select_object(s, "yellow"),
                pad_to_tcp=pad_to_tcp, stroke_m=row["stroke_m"], max_strokes=row["max_strokes"],
                pos_tol_m=0.04, max_steps=max_steps,
            )
        return engine.use_tool(
            "yellow", "red", target_xy, mode="tool_pull",
            stroke_m=row["stroke_m"], max_strokes=row["max_strokes"], max_steps=max_steps,
        )
    closed_loop = row["method"] == "rua_closed_loop"
    row.update(object_query="blue", closed_loop=closed_loop, target_yaw_rad=0.0)
    return engine.push_object(
        "blue", target_xy, target_yaw=0.0, closed_loop=closed_loop, max_steps=max_steps
    )


def _episode(raw, sensor, engine, row):
    try:
        record_trace(row, _run_mujoco(engine, row, row["control_budget"]))
    except BudgetExceeded as exc:
        row["reason"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - Preserve failures and still audit final physics.
        row.update(error_row(exc))
    _score(row, settle(raw, sensor, row, 40))


def _mujoco_rows(args):
    for scene in args.scenes:
        for seed in args.seeds:
            yield from mujoco_trials(
                args, "Panda", scene, seed, SCENES[scene], _episode
            )


def _run_native(engine, row, goal_xyz, max_steps):
    """Use public destinations and visual queries for the native task objects."""
    task = row["scene"]
    max_steps = min(max_steps, NATIVE_STEPS[task])
    row.update(control_budget=max_steps, native_step_limit=NATIVE_STEPS[task])
    if task == "LiftPegUpright-v1":
        row.update(object_query="long peg", goal_source="vertical")
        return engine.upright_object("long peg", max_steps=max_steps)
    if task == "PullCubeTool-v1":
        # Pull along the observed lane. Crossing the reach line ends the
        # pull even if the block coasts past it between observations.
        def target_xy(xy):
            row.setdefault("requested_xy_m", [-0.20, float(xy[1])])
            return np.array([min(-0.20, xy[0]), xy[1]])

        row.update(
            tool_query="red",
            object_query="blue",
            goal_source="observed_lane_to_reach_line",
            hook_max_x_m=0.24,
            max_step_rad=0.48,
            max_strokes=3,
            stroke_m=0.30,
        )
        controller = PlanarPushingController(engine.chain, engine.morphology, row["max_step_rad"])
        return controller.push_to_goal(
            engine.hal,
            engine.perceiver,
            lambda s: engine._select_object(s, "blue"),
            target_xy,
            mode="tool_pull",
            hook_selector=lambda s: engine._select_object(s, "red"),
            hook_max_x_m=row["hook_max_x_m"],
            stroke_m=row["stroke_m"],
            max_strokes=row["max_strokes"],
            pos_tol_m=0.04,
            max_steps=max_steps,
        )
    if goal_xyz is None:
        raise ValueError(f"Missing task destination pad for {task}")
    target_xy = np.asarray(goal_xyz)[:2]
    row.update(goal_source="task_goal_xyz", requested_xy_m=target_xy.tolist())
    if task == "PokeCube-v1":
        row.update(tool_query="blue", object_query="red", max_strokes=2)
        engine.max_step_rad = 0.28
        # Use the whole measured gap first, then allow one observed correction.
        return engine.use_tool(
            "blue",
            "red",
            target_xy,
            mode="poke",
            max_strokes=row["max_strokes"],
            stroke_m=np.inf,
            max_steps=max_steps,
        )
    if task == "PushT-v1":
        # In the public goal frame the stem points along +Y, rotated by -60°.
        # The two rectangles have areas in the ratio 4:3. The published goal
        # origin is 37.5 mm from the bar centre, while the controller tracks
        # the area centroid, 3/7 of the 100 mm between rectangle centres.
        stick = ToolFrameAdapter.from_stick_morphology(
            engine.morphology, tip_radius_m=0.008
        )
        target_yaw = np.pi / 6
        stem = np.array([np.cos(target_yaw), np.sin(target_yaw)])
        centroid_xy = target_xy + (0.100 * 3 / 7 - 0.0375) * stem
        row.update(
            object_query="red", tool="panda_stick", target_yaw_rad=target_yaw, max_strokes=14,
            stroke_m=0.11,
            task_goal_xy_m=target_xy.tolist(), requested_xy_m=centroid_xy.tolist(),
        )
        controller = PlanarPushingController(engine.chain, engine.morphology, max_step_rad=0.38)
        return controller.push_to_goal(
            engine.hal,
            engine.perceiver,
            lambda scene: engine._select_object(scene, "red"),
            centroid_xy,
            target_yaw=target_yaw,
            tool_spec=stick,
            pos_tol_m=0.006,
            yaw_tol_rad=0.075,
            stroke_m=row["stroke_m"],
            max_strokes=row["max_strokes"],
            max_steps=max_steps,
        )
    mode = {"PushCube-v1": "push", "PullCube-v1": "pull"}[task]
    row["object_query"] = "blue"
    return engine.push_object(
        "blue",
        target_xy,
        mode=mode,
        closed_loop=True,
        stroke_m=0.145,
        max_steps=max_steps,
    )


def _mani_rows(args):
    yield from native_rows(args, lambda task: (MANI_TASKS[task],), _run_native)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_suite_args(parser, tuple(MANI_TASKS), 300)
    parser.add_argument(
        "--scenes", default=",".join(SCENES), help="Comma-separated MuJoCo scenes"
    )
    args = parse_suite_args(parser, argv)
    args.scenes = [s.strip() for s in args.scenes.split(",")]
    if len(set(args.scenes)) != len(args.scenes) or set(args.scenes).difference(SCENES):
        parser.error("Choose distinct MuJoCo scenes from " + ", ".join(SCENES))
    rows = []
    for suite, runner in (("mujoco", _mujoco_rows), ("maniskill", _mani_rows)):
        if args.suite not in (suite, "all"):
            continue
        for row in runner(args):
            rows.append(row)
            outcome = "native_success" if suite == "maniskill" else "success"
            print(
                suite,
                row["scene"],
                row["seed"],
                row["method"],
                outcome,
                row.get(outcome),
                row.get("error") or row.get("reason", ""),
                flush=True,
            )
    write_report(
        args.output,
        rows,
        "G7 pushing, tool use and uprighting",
        group_by=("suite", "scene", "method"),
        metadata={
            "suite": args.suite,
            "scenes": args.scenes,
            "mani_tasks": args.mani_tasks,
            "seeds": args.seeds,
            "noise": args.noise,
            "max_steps": args.max_steps,
            "native_step_limits": NATIVE_STEPS,
            "mujoco_scoring": "After 2 s, slab within 60 mm and stable, puck within 70 mm, "
            "or peg major axis within 18 degrees of vertical and stable.",
            "stability": "Final linear speed < 0.025 m/s and angular speed < 0.25 rad/s.",
            "maniskill_scoring": "Native success from last_eval_status().",
        },
    )
    if any(row.get("error") for row in rows):
        raise SystemExit("See error rows in receipt")


if __name__ == "__main__":
    main()
