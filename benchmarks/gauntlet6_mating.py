"""G6 paired compliant spiral and direct insertion in MuJoCo and ManiSkill 3."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.auditor import write_report
from benchmarks.baselines import BudgetExceeded, SensorHAL, error_row, seeds
from benchmarks.gauntlet2_clutter import MANI_STEP_RAD
from benchmarks.gauntlet5_articulated import check_initial, mujoco_trials, settle
from rua.engine import UniversalManipulationEngine
from rua.mating import (
    SocketEntryPose,
    estimate_socket_entry_from_cloud,
    refine_socket_entry_from_face_cameras,
)
from rua.morphology import MorphologyAnalyzer
from rua.perception import ScenePerceiver
from rua.sim import ManiSkillHAL, RealisticDepthNoise
from rua.sim.mujoco_hal import quat_to_rotmat
from rua.types import Transform

METHODS = ("rua_compliant_spiral", "open_loop_direct")
MANI_LIMITS = {"PegInsertionSide-v1": 100, "PlugCharger-v1": 200}
MANI_TASKS = tuple(MANI_LIMITS)
SIDE_TRANSIT_STEP_RAD = 0.55
PAD_TASKS = ("PushCube-v1", "PullCube-v1", "PokeCube-v1", "PushT-v1")
PANDA_BASE = (-0.615, 0.0, 0.0)


def peg_released(obs, chain, snap, *, half_length_m):
    """Verify an open gap or a retracted hand independently of controller success."""
    peg = snap["objects"]["obj_peg_red"]
    half_size = np.array([0.014, 0.014, half_length_m])
    hand = chain.morphology.hand
    width = None if obs.gripper_width_m is None else float(obs.gripper_width_m[0])
    local = hand.tcp_at(width) if width is not None else hand.tcp_offset
    tcp, _ = chain.forward_kinematics(obs.q[:chain.dof], tcp_local=local)
    # A square peg can be held on its diagonal. Project all three local
    # dimensions along the measured closing axis, including any tilt.
    projection = 2 * np.abs(quat_to_rotmat(peg["quat"]).T @ tcp.R[:, 1]) @ half_size
    reach = np.linalg.norm(half_size) + hand.pad_depth_m + hand.pad_width_m
    return bool((width is not None and width > projection) or
                np.linalg.norm(tcp.p - peg["pos"]) > reach)


def peg_metrics(snap, *, half_length_m, released):
    """Score the centre of the lower end face, including its lateral tilt offset."""
    peg, socket = snap["objects"]["obj_peg_red"], snap["socket"]
    axis = quat_to_rotmat(peg["quat"])[:, 2]
    bottom = np.asarray(peg["pos"]) - half_length_m * axis
    radial = float(np.linalg.norm(bottom[:2] - socket["center"][:2]))
    depth = float(socket["top_z_m"] - bottom[2])
    tilt = float(np.degrees(np.arccos(np.clip(axis[2], -1, 1))))
    speed = float(np.linalg.norm(peg["linvel"]))
    upright = tilt <= 15 + 1e-10
    stable = bool(released and speed < 0.025)
    seated = radial <= 0.010 + 1e-10 and depth >= 0.020 - 1e-10 and upright and stable
    return {
        "object": "obj_peg_red", "final_xyz_m": peg["pos"], "peg_bottom_xyz_m": bottom,
        "socket_center_m": socket["center"], "clearance_mm": 1000 * socket["clearance_m"],
        "radial_err_xy_m": radial, "insertion_depth_m": depth, "upright_deg": tilt, "upright": upright,
        "linear_m_s": speed, "angular_rad_s": float(np.linalg.norm(peg["angvel"])),
        "released": bool(released), "stable_post_release": stable, "seated": seated,
        "seated_at_28mm": seated and depth >= 0.028 - 1e-10,
    }


def record_trace(row, trace):
    """Keep controller estimates separate from final physical or native outcomes."""
    row.update(controller_completed=trace.success, controller_steps=trace.steps,
               reason=trace.reason, controller_reason=trace.reason, total_s=trace.total_s,
               timings_ms=trace.timings_ms)
    for key, value in trace.timings_ms.items():
        row[key if key.endswith("_ms") else key + "_ms"] = value
    if hasattr(trace, "spiral_points_searched"):
        row.update(spiral_points_searched=trace.spiral_points_searched,
                   wedge_recoveries=trace.wedge_recoveries,
                   touchdown_detected=trace.touchdown_detected,
                   max_effort_proxy=trace.max_effort_proxy,
                   controller_insertion_depth_m=trace.insertion_depth_m,
                   engagement_offset_m=trace.engagement_offset_m)
    else:
        row.update(mode=trace.mode, push_strokes=trace.push_strokes,
                   controller_initial_error_m=trace.initial_error_m,
                   controller_final_error_m=trace.final_error_m,
                   controller_final_yaw_error_rad=trace.final_yaw_error_rad)


def _mate(engine, row, max_steps, peg="red", socket="socket", axis=(0., 0., -1.), depth=0.032,
          *, scene=None, socket_entry=None):
    enabled = row["method"] == "rua_compliant_spiral"
    # The charger's 0.5 mm clearance needs a finer sweep than the side peg.
    # A 1.15 mm pitch gives 0.69 mm between turns and adjacent samples.
    pitch = 0.00115 if row.get("scene") == "PlugCharger-v1" else None
    # Keep the upright peg's probes close to the observed socket centre.
    radius = 0.010 if abs(axis[2]) >= 0.5 else 0.015
    row.update(peg_query=peg, socket_query=socket, insert_axis=axis, target_depth_m=depth,
               enable_spiral_search=enabled, enable_compliance=enabled,
               search_radius_m=radius, spiral_pitch_m=pitch)
    start = perf_counter()
    try:
        return engine.mate(peg, socket, insert_axis=axis, target_depth_m=depth,
                           scene=scene, socket_entry=socket_entry, search_radius_m=radius,
                           spiral_pitch_m=pitch,
                           enable_spiral_search=enabled, enable_compliance=enabled,
                           release_after=True, max_steps=max_steps)
    finally:
        row["mate_wall_ms"] = 1000 * (perf_counter() - start)


def _episode(raw, sensor, engine, row):
    row.update(spiral_points_searched=None, wedge_recoveries=None)
    try:
        record_trace(row, _mate(engine, row, row["control_budget"]))
    except BudgetExceeded as exc:
        row["reason"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - Audit crashes alongside physical outcomes.
        row.update(error_row(exc))
    released = peg_released(sensor.last, engine.chain, raw._ground_truth_audit(), half_length_m=0.046)
    snap = settle(raw, sensor, row, 40)
    released = released and peg_released(sensor.last, engine.chain, snap, half_length_m=0.046)
    row.update(peg_metrics(snap, half_length_m=0.046, released=released))
    row["success"] = row["seated"]


def _mujoco_rows(args):
    for robot in args.robots:
        for seed in args.seeds:
            yield from mujoco_trials(args, robot, "mating_peg", seed, METHODS, _episode,
                                     mating_clearance_m=args.clearance_mm / 1000)


def _native_morphology(task):
    from mani_skill.agents.robots.panda import Panda, PandaStick, PandaWristCam

    robot = PandaWristCam if task in MANI_TASKS else PandaStick if task == "PushT-v1" else Panda
    morph = MorphologyAnalyzer.from_urdf(
        robot.urdf_path, name=robot.__name__, base_pose=Transform(np.asarray(PANDA_BASE), np.eye(3)),
    )
    if robot is PandaStick:
        # The fingerless URDF has a fixed 107 mm flange and a further 150 mm
        # to panda_hand_tcp. The generic hand analyzer defaults to 50 mm.
        hand = replace(morph.hand, tcp_offset=np.array([0., 0., 0.107 + 0.150]))
        morph = replace(morph, hand=hand)
    return morph


class _SideMatingEngine(UniversalManipulationEngine):
    """Keep the original observed opening alongside the engine's grasp-adjusted TCP."""

    def __init__(self, sensor, morph, *, paired_slots):
        super().__init__(sensor, morph, max_step_rad=MANI_STEP_RAD)
        self.paired_slots = paired_slots

    def _insertion_pose(self, center, *args, **kwargs):
        pose = super()._insertion_pose(center, *args, **kwargs)
        return SocketEntryPose(pose.p, pose.R, center, self.paired_slots,
                               transit_step_rad=SIDE_TRANSIT_STEP_RAD)


def _native_episode(hal, morph, row, shared, run_task):
    task = row["scene"]
    obs = check_initial(row, hal.reset(seed=row["seed"]), shared)
    cameras = [c.name for c in obs.cameras if c.rgb is not None and c.depth_m is not None]
    if "base_camera" not in cameras or (task in MANI_TASKS and "hand_camera" not in cameras):
        raise ValueError(f"Missing RGB-D camera for {task}: {cameras}")
    stick = task == "PushT-v1"
    if len(obs.q) != morph.dof + (0 if stick else 2) or hal.action_dim != morph.dof + int(not stick):
        raise ValueError("ManiSkill position channels disagree with the robot description")
    row.update(live_physics=hal.capabilities.live_physics, control_hz=obs.control_hz,
               observed_joints=len(obs.q),
               action_dim=hal.action_dim, camera_names=cameras)
    goal = hal.task_goal_xyz() if task in PAD_TASKS else None

    def after_step(*_):
        status = hal.last_eval_status()
        if status["terminated"] or status["truncated"]:
            # Preserve the terminal observation for the controller's trace,
            # but refuse any further action in this native episode.
            sensor.max_steps = sensor.ticks

    sensor = SensorHAL(hal, on_step=after_step, max_steps=row["control_budget"])
    sensor.initial = sensor.last = obs
    if task in MANI_TASKS:
        # Both methods use the G2 pickup rate and a separate free alignment rate.
        engine = _SideMatingEngine(sensor, morph, paired_slots=task == "PlugCharger-v1")
        row.update(max_step_rad=engine.max_step_rad, transit_step_rad=SIDE_TRANSIT_STEP_RAD)
    else:
        engine = UniversalManipulationEngine(sensor, morph)
    start = perf_counter()
    try:
        trace = run_task(engine, row, goal, row["control_budget"])
        if trace is not None:
            record_trace(row, trace)
    except BudgetExceeded as exc:
        row["reason"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - Preserve the native terminal status on failure.
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["control_wall_ms"] = 1000 * (perf_counter() - start)
    status = hal.last_eval_status()
    row.update(native_status=status, native_success=bool(status["success"]),
               steps=sensor.ticks, control_ticks=sensor.ticks,
               audit_status="error" if row.get("error") else "native")
    if status["terminated"] or status["truncated"]:
        row["reason"] = "native task terminated" if status["terminated"] else "native time limit"
    # Only the external scorer sees the final poses and velocities. Keep them
    # with the native verdict so the end state can be checked independently.
    end = hal._ground_truth_audit()
    row.update(audit_steps=end["step_count"], sim_time_s=end["sim_time_s"],
               final_objects=end["objects"])


def native_rows(args, methods_for_task, run_task):
    """Reuse a GPU renderer per task. Each method starts with a seeded reset."""
    for task in args.mani_tasks:
        hal = None
        budget = min(args.max_steps, MANI_LIMITS.get(task, args.max_steps))
        try:
            try:
                morph = _native_morphology(task)
                hal = ManiSkillHAL(
                    task_id=task, obs_mode="rgbd", control_mode="pd_joint_pos",
                    render_backend="gpu", allow_cpu_fallback=False,
                    noise=RealisticDepthNoise(args.noise, seed=args.seeds[0]), seed=args.seeds[0],
                    camera_names=("base_camera", "hand_camera"),
                )
            except Exception as exc:  # noqa: BLE001 - Keep setup failures for every requested seed.
                setup_error = f"{type(exc).__name__}: {exc}"
            for seed in args.seeds:
                shared = {}
                for method in methods_for_task(task):
                    row = {"suite": "maniskill", "robot": "panda_stick" if task == "PushT-v1" else "Panda",
                               "scene": task, "seed": seed, "method": method, "control_budget": budget,
                               "noise_profile": args.noise, "audit_status": "unavailable"}
                    if task in MANI_TASKS:
                        row.update(spiral_points_searched=None, wedge_recoveries=None)
                    if hal is None:
                        row["error"] = setup_error
                    else:
                        try:
                            _native_episode(hal, morph, row, shared, run_task)
                        except Exception as exc:  # noqa: BLE001 - Keep failed trials in the report.
                            row.update(audit_status="error", error=f"{type(exc).__name__}: {exc}")
                    yield row
        finally:
            if hal is not None:
                hal.close()


def _run_native(engine, row, goal_xyz, max_steps):
    """Ground both parts in fused RGB-D and fit the side-facing socket rim."""
    side = row["scene"] == "PegInsertionSide-v1"
    start = perf_counter()
    scene, _, _ = engine.perceive(build_esdf=False)
    row["initial_perceive_ms"] = 1000 * (perf_counter() - start)
    # The loose part rests on the table. The receptacle is the taller face.
    # Ignore disconnected highlights on its upper edge when selecting the plug.
    low = tuple(o for o in scene.objects if o.centroid[2] - scene.table_z_m < 0.055)
    loose = "red long peg" if side else "white charger"
    fixture = "orange tall box" if side else "tall receptacle"
    start = perf_counter()
    try:
        perceiver: ScenePerceiver = engine.perceiver
        peg = perceiver.resolve_query(replace(scene, objects=low), loose)
        others = tuple(o for o in scene.objects if o.object_id != peg.object_id)
        socket = perceiver.resolve_query(replace(scene, objects=others), fixture)
        sock_pts = socket.points
        if not side and len(scene.all_scene_points):
            # Include detached upper rim returns co-located directly above the
            # receptacle cluster (split by depth dropout across the slots).
            pts = scene.all_scene_points
            near_xy = (
                (pts[:, 0] >= socket.bbox_min[0] - 0.025)
                & (pts[:, 0] <= socket.bbox_max[0] + 0.025)
                & (pts[:, 1] >= socket.bbox_min[1] - 0.025)
                & (pts[:, 1] <= socket.bbox_max[1] + 0.025)
                & (pts[:, 2] >= socket.bbox_min[2] - 0.010)
            )
            far_from_peg = (
                (pts[:, 0] < peg.bbox_min[0] - 0.020)
                | (pts[:, 0] > peg.bbox_max[0] + 0.020)
                | (pts[:, 1] < peg.bbox_min[1] - 0.020)
                | (pts[:, 1] > peg.bbox_max[1] + 0.020)
                | (pts[:, 2] > peg.bbox_max[2] + 0.020)
            )
            merged = pts[near_xy & far_from_peg]
            if len(merged) > len(sock_pts):
                sock_pts = merged
        # Only the nominal approach direction is task-defined. The fitted
        # normal and the off-centre opening come from this reset's point cloud.
        hint = np.array([0., 1., 0.] if side else [1., 0., 0.])
        entry, axis = estimate_socket_entry_from_cloud(
            sock_pts, insert_axis_hint=hint, paired_slots=not side,
        )
        if side:
            refined = refine_socket_entry_from_face_cameras(
                engine.hal.observe().cameras, entry, axis, paired_slots=False,
            )
            if refined is not None:
                entry = refined
    except (LookupError, ValueError, np.linalg.LinAlgError) as exc:
        row.update(reason=f"localization failed: {exc}", controller_completed=False,
                   spiral_points_searched=0, wedge_recoveries=0)
        return None
    finally:
        row["socket_fit_ms"] = 1000 * (perf_counter() - start)
    # The box and shaft have the same nominal length. Project the visible
    # shaft onto its own axis to avoid measuring a noisy box diagonal.
    depth = 0.016
    if side:
        _, shaft, _, _ = engine.grasp_synth._horizontal_obb_axes(peg.points)
        depth = 0.5 * float(np.ptp(np.percentile(peg.points @ shaft, [0.5, 99.5])))
    row.update(estimated_peg_xyz_m=peg.centroid, estimated_entry_xyz_m=entry,
               estimated_insert_axis=axis, goal_source="noisy_rgbd",
               object_query=loose, fixture_query=fixture)
    return _mate(engine, row, max_steps, peg.object_id, socket.object_id, hint, depth,
                 scene=scene, socket_entry=(entry, axis))


def _mani_rows(args):
    yield from native_rows(args, lambda task: METHODS, _run_native)


def add_suite_args(parser, tasks, max_steps):
    parser.add_argument("--suite", choices=("mujoco", "maniskill", "all"), default="all",
                        help="Simulator suite")
    parser.add_argument("--mjcf-dir", type=Path, help="Robot XML directory (or RUA_MJCF_DIR)")
    parser.add_argument("--menagerie-dir", type=Path, help="MuJoCo Menagerie checkout")
    parser.add_argument("--mjcf-path", type=Path, help="Single robot XML file")
    parser.add_argument("--mani-tasks", nargs="+", choices=tasks, default=tasks, metavar="TASK",
                        help="Space-separated native tasks")
    parser.add_argument("--assets-dir", type=Path, help="ManiSkill asset root (MS_ASSET_DIR)")
    parser.add_argument("--seeds", type=seeds, default="0,1,2", help="Count or comma-separated seed IDs")
    parser.add_argument("--noise", choices=("clean", "realsense_d435", "noisy_tof"),
                        default="realsense_d435", help="Depth noise profile")
    parser.add_argument("--max-steps", type=int, default=max_steps, help="Control budget before settling")
    parser.add_argument("--output", type=Path, required=True, default=argparse.SUPPRESS,
                        help="New JSON receipt path or directory")


def parse_suite_args(parser, argv):
    args = parser.parse_args(argv)
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if len(args.mani_tasks) != len(set(args.mani_tasks)):
        parser.error("Choose distinct ManiSkill tasks")
    if args.assets_dir:
        root = args.assets_dir.expanduser().resolve()
        if root.name == "data" and (root / "assets").is_dir():
            root = root.parent
        os.environ["MS_ASSET_DIR"] = str(root)
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_suite_args(parser, MANI_TASKS, 380)
    parser.add_argument("--robots", default="Panda", help="Comma-separated MuJoCo robots")
    parser.add_argument("--clearance-mm", type=float, default=1.5, help="MuJoCo socket gap on each side")
    args = parse_suite_args(parser, argv)
    args.robots = [robot.strip() for robot in args.robots.split(",")]
    if not all(args.robots) or len(args.robots) != len(set(args.robots)):
        parser.error("Choose distinct MuJoCo robots")
    if args.mjcf_path and len(args.robots) != 1:
        parser.error("--mjcf-path selects a single robot")
    if not np.isfinite(args.clearance_mm) or args.clearance_mm < 0:
        parser.error("--clearance-mm must be finite and nonnegative")
    rows = []
    for suite, runner in (("mujoco", _mujoco_rows), ("maniskill", _mani_rows)):
        if args.suite not in (suite, "all"):
            continue
        for row in runner(args):
            rows.append(row)
            print(suite, row["robot"], row["scene"], row["seed"], row["method"],
                  row.get("error") or row.get("reason"), row.get("success", row.get("native_success")),
                  flush=True)
    write_report(args.output, rows, "G6 tight-clearance assembly and mating",
                 group_by=("suite", "robot", "scene", "method"), metadata={
                     "suite": args.suite, "robots": args.robots, "mani_tasks": args.mani_tasks,
                     "seeds": args.seeds, "noise": args.noise, "max_steps": args.max_steps,
                     "maniskill_task_limits": MANI_LIMITS,
                     "clearance_mm": args.clearance_mm, "maniskill_panda_base_xyz_m": PANDA_BASE,
                     "mujoco_scoring": "After 2 s, released peg within 10 mm radially and at least "
                                       "20 mm deep, tilt at most 15 degrees, speed below 0.025 m/s. "
                                       "seated_at_28mm applies the same checks at 28 mm depth.",
                     "maniskill_scoring": "Native success from last_eval_status(). Both components "
                                          "localized from noisy base and hand RGB-D.",
                 })
    if any(row.get("error") for row in rows):
        raise SystemExit("See error rows in receipt")


if __name__ == "__main__":
    main()
