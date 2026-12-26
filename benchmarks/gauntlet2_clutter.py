"""G2 paired MuJoCo clutter evaluation and ManiSkill native task evaluation."""

from __future__ import annotations

import argparse
from copy import deepcopy
import os
from pathlib import Path

import numpy as np

from rua.morphology import MorphologyAnalyzer
from rua.perception import ScenePerceiver
from rua.sim import ManiSkillHAL, RealisticDepthNoise
from rua.types import Transform

from .auditor import STAGES, write_report
from .baselines import (
    METHODS, SCENES, BudgetExceeded, MPLibSixDoFBaseline, SensorHAL,
    TierCPrivilegedOracle, frame_digest, resolve_mjcf, run_mujoco, seeds,
)

MANI_HORIZON = 50
MANI_STEP_RAD = 0.48
MANI_CLEARANCE_M = 0.002
STACK = "StackCube-v1"
YCB = "PickSingleYCB-v1"
MANI_TASKS = ("PickCube-v1", STACK, YCB)
PANDA_BASE = (-0.615, 0.0, 0.0)


def _options(policy, args):
    if policy is MPLibSixDoFBaseline:
        return {"urdf_path": args.urdf_path, "srdf_path": args.srdf_path}
    return {}


def _mujoco_rows(args):
    path = args.mjcf_path or resolve_mjcf("Panda")
    for scene in args.scenes:
        for seed in args.seeds:
            shared = {}
            for policy in METHODS:
                yield run_mujoco(
                    path, scene, seed, policy, shared_start=shared, noise=args.noise,
                    max_steps=args.max_steps, options=_options(policy, args),
                )


def _mani_setup(task, seed, args):
    import mani_skill
    from mani_skill.agents.robots.panda import Panda

    if task == YCB:
        models = Path(mani_skill.ASSET_DIR) / "assets" / "mani_skill2_ycb" / "models"
        if not models.is_dir():
            raise FileNotFoundError("Missing YCB models. Set --assets-dir to the installed ManiSkill root")
    morph = MorphologyAnalyzer.from_urdf(
        Panda.urdf_path, name="Panda",
        base_pose=Transform(np.asarray(PANDA_BASE), np.eye(3)),
    )
    hal = ManiSkillHAL(
        task_id=task, control_mode="pd_joint_pos", obs_mode="rgbd",
        render_backend="gpu", allow_cpu_fallback=False,
        noise=RealisticDepthNoise(args.noise, seed=seed), seed=seed,
    )
    return hal, morph


class _NativeEnd(Exception):
    """The native task ended at this tick."""


class _StackSourceOracle:
    """Tier-C knows the pose of the red cube only. Localize its support in RGB-D."""

    def __init__(self, oracle):
        self.perceive = oracle.perceive
        self._source = oracle
        self._support = ScenePerceiver()

    def resolve_query(self, snapshot, query):
        resolver = self._source if query == "red" else self._support
        return resolver.resolve_query(snapshot, query)


def _mani_run(hal, morph, row, policy, args, shared):
    task = row["scene"]
    limit = min(args.max_steps, MANI_HORIZON)
    obs = hal.reset(seed=row["seed"])
    if not hal.capabilities.live_physics:
        raise ValueError("Live physics is required")
    if len(obs.q) != morph.dof + 2 or hal.action_dim != morph.dof + 1:
        raise ValueError("Expected a Panda with two sensed fingers and one coupled jaw command")
    initial = shared.setdefault("obs", obs)
    if not np.allclose(initial.q, obs.q, atol=1e-6, rtol=0):
        raise ValueError("Seeded reset changed the initial arm configuration")
    digest = frame_digest(obs)
    if digest != shared.setdefault("digest", digest):
        raise ValueError("Seeded reset changed the initial RGB-D frame")
    row.update(initial_rgbd_sha256=digest, live_physics=True,
               observed_joints=len(obs.q), action_dim=hal.action_dim,
               max_step_rad=MANI_STEP_RAD, requested_clearance_m=MANI_CLEARANCE_M)
    if task == STACK:
        goal = dict(target_query="green", place_mode="stack")
    else:
        xyz = hal.task_goal_xyz()
        if xyz is None or not np.allclose(shared.setdefault("goal", xyz), xyz, atol=1e-6, rtol=0):
            raise ValueError("Missing or inconsistent delivery instruction")
        row["target_xyz"] = xyz.tolist()
        goal = dict(target_xyz=xyz, place_mode="hold")

    # Native tasks terminate at success or truncation. Record external pose
    # diagnostics at the actual control rate without stepping past termination.
    read_audit = hal._ground_truth_audit
    snapshot = read_audit()
    actor = snapshot["object_name"]
    start = snapshot["objects"][actor]["pos"]
    if task == YCB:
        model = snapshot["model_id"]
        if model != shared.setdefault("model_id", model):
            raise ValueError("YCB reset changed the selected model")
        row["model_id"] = model
    peak_z = start[2]
    params = _options(policy, args)
    if policy is TierCPrivilegedOracle:
        params["read_pose"] = lambda: read_audit()["objects"][actor]

    def after_step(frame, action, mode):
        nonlocal peak_z
        peak_z = max(peak_z, read_audit()["objects"][actor]["pos"][2])
        status = hal.last_eval_status()
        if status.get("terminated") or status.get("truncated"):
            raise _NativeEnd("native task terminated" if status.get("terminated") else "native time limit")

    sensor = SensorHAL(hal, after_step, max_steps=limit)
    sensor.last = sensor.initial = deepcopy(initial)
    method = policy(sensor, morph, clearance=MANI_CLEARANCE_M, **params)
    engine = method.engine
    if policy is TierCPrivilegedOracle and task == STACK:
        engine.perceiver = _StackSourceOracle(engine.perceiver)
    engine.max_step_rad = MANI_STEP_RAD
    engine.min_clearance_m = MANI_CLEARANCE_M
    result = None
    try:
        result = engine.pick_and_place(row["object_query"], **goal, max_steps=limit)
        if result.success and sensor.last_action is not None:
            while sensor.ticks < limit:
                sensor.step(sensor.last_action)
    except (BudgetExceeded, _NativeEnd) as exc:
        row["reason"] = str(exc)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    status = hal.last_eval_status()
    end = read_audit()
    pos = end["objects"][actor]["pos"]
    row.update(audit_status="native", lift_m=float(peak_z - start[2]),
               final_error_m=float(np.linalg.norm(pos - end["target_xyz_m"])))
    row.update(native_status=status, control_ticks=sensor.ticks,
               planner_calls=engine.planner.calls, method_status="error" if row.get("error") else "ran")
    if "success" in status:
        row["native_success"] = bool(status["success"])
    if result is not None:
        row.update(controller_completed=bool(result.success), controller_reason=result.reason)
        row.setdefault("reason", result.reason)
    trace = engine.last_trace
    if trace is not None:
        row.update(grasp_candidates=trace.grasp_candidates, reachable_pairs_tried=trace.reachable_grasps,
                   grasp_strategy=trace.grasp_strategy, events=trace.disturbances,
                   controller_recoveries=trace.recoveries)
        row.update({k: trace.timings_ms.get(k) for k in STAGES})
    calls = engine.planner.calls
    if calls:
        row["plan_ms"] = sum(c["wall_ms"] for c in calls)
        row["min_clearance_m"] = min(
            (c["min_clearance_m"] for c in calls if c["success"]), default=None,
        )
    if policy is MPLibSixDoFBaseline and any(c["backend"].startswith("fallback:") for c in calls):
        row["method"] = "B · 6-DoF + joint RRT (fallback)"


def _mani_rows(args):
    for task in args.mani_tasks:
        # Reuse one renderer per task. Recreating it for every seed eventually
        # exhausts GPU contexts. Native reset reconfigures the YCB object.
        task_seeds = args.ycb_seeds if task == YCB else args.seeds
        if not task_seeds:
            continue
        hal = None
        try:
            try:
                hal, morph = _mani_setup(task, task_seeds[0], args)
            except Exception as exc:
                setup_error = f"{type(exc).__name__}: {exc}"
            for seed in task_seeds:
                shared = {}
                for policy in METHODS:
                    row = {
                        "suite": "maniskill", "scene": task, "seed": seed, "robot": "Panda",
                        "method": policy.name, "noise_profile": args.noise,
                        "control_budget": min(args.max_steps, MANI_HORIZON),
                        "object_query": "object" if task == YCB else "red",
                        "target_query": "green" if task == STACK else None,
                        "place_mode": "stack" if task == STACK else "hold",
                        "goal_source": "rgbd_stack_support" if task == STACK else "task_delivery_xyz",
                        "audit_status": "unavailable",
                    }
                    if hal is None:
                        row.update(method_status="unavailable", error=setup_error)
                    else:
                        try:
                            _mani_run(hal, morph, row, policy, args, shared)
                        except Exception as exc:
                            row.update(method_status="error", error=f"{type(exc).__name__}: {exc}")
                    yield row
        finally:
            if hal is not None:
                hal.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mjcf-path", type=Path)
    parser.add_argument("--urdf-path")
    parser.add_argument("--srdf-path")
    parser.add_argument("--suite", choices=("mujoco", "maniskill", "all"), default="all")
    parser.add_argument("--mani-tasks", nargs="+", choices=MANI_TASKS, default=MANI_TASKS)
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument("--seeds", type=seeds, default="10")
    parser.add_argument("--ycb-seeds", type=seeds, default="20")
    parser.add_argument("--noise", choices=("clean", "realsense_d435", "noisy_tof"), default="realsense_d435")
    parser.add_argument("--assets-dir", type=Path, help="ManiSkill asset root (MS_ASSET_DIR)")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.scenes = [s.strip() for s in args.scenes.split(",")]
    if set(args.scenes) - SCENES.keys() or len(args.scenes) != len(set(args.scenes)):
        parser.error("Choose distinct MuJoCo scenes from " + ", ".join(SCENES))
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if len(set(args.mani_tasks)) != len(args.mani_tasks):
        parser.error("Choose distinct ManiSkill tasks")
    asset_root = args.assets_dir or os.environ.get("MS_ASSET_DIR")
    if asset_root:
        directory = Path(asset_root).expanduser().resolve()
        # ManiSkill appends 'data' to MS_ASSET_DIR.
        if directory.name == "data" and (directory / "assets").is_dir():
            directory = directory.parent
        os.environ["MS_ASSET_DIR"] = str(directory)
    rows = []
    for suite, runner in (("mujoco", _mujoco_rows), ("maniskill", _mani_rows)):
        if args.suite not in (suite, "all"):
            continue
        for row in runner(args):
            rows.append(row)
            print(f"{suite} {row['scene']} #{row['seed']} {row['method']} "
                  f"{row.get('error') or row.get('reason') or row['audit_status']}", flush=True)
    write_report(args.output, rows, "G2 clutter and native task outcomes",
                 group_by=("suite", "scene", "method"), metadata={
                     "suite": args.suite, "scenes": args.scenes, "seeds": args.seeds,
                     "mani_tasks": args.mani_tasks, "ycb_seeds": args.ycb_seeds, "noise": args.noise,
                     "maniskill_panda_base_xyz_m": PANDA_BASE,
                     "maniskill_pick_goal": "Task-specified XYZ for all policies. Hold without release.",
                     "maniskill_scoring": "native_success from last_eval_status, separate from physical success",
                 })
    if any(row.get("error") for row in rows):
        raise SystemExit("See error rows in receipt")


if __name__ == "__main__":
    main()
