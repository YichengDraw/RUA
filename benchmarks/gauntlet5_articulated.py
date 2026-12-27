"""G5 paired online screw-axis identification and blind pulls in live MuJoCo."""

from __future__ import annotations

import argparse
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.auditor import write_report
from benchmarks.baselines import (
    BudgetExceeded,
    PlannerLog,
    SensorHAL,
    error_row,
    frame_digest,
    make_mujoco,
    resolve_mjcf,
    seeds,
)
from rua.engine import UniversalManipulationEngine

ROBOTS = ("Panda", "XArm7", "Sawyer", "Jaco", "agilex_piper", "i2rt_yam", "unitree_z1")
SCENES = {
    "articulated_drawer": ("art_drawer_slide", 0.14, "m"),
    "articulated_door": ("art_door_hinge", 0.70, "rad"),
    "articulated_valve": ("art_valve_hinge", 0.70, "rad"),
}
METHODS = ("rua_screw_id", "blind_pull")


def check_initial(row, obs, shared):
    """Return the packet actually presented to the policy on a seeded reset."""
    if not any(c.rgb is not None and c.depth_m is not None for c in obs.cameras):
        raise ValueError("Missing initial RGB-D observation")
    if not np.allclose(shared.setdefault("q", obs.q.copy()), obs.q, atol=1e-6, rtol=0):
        raise ValueError("Paired resets produced different initial joint configurations")
    digest = frame_digest(obs)
    row["reset_rgbd_sha256"] = digest
    if row.get("suite") == "mujoco":
        # EGL can vary by a pixel across renders. Share only the first noisy
        # camera packet of this exact fixture, as in G2. All later views are live.
        obs = replace(obs, cameras=shared.setdefault("cameras", obs.cameras))
        row["initial_rgbd_sha256"] = shared.setdefault("digest", digest)
    else:
        row["initial_rgbd_sha256"] = digest
        if shared.setdefault("digest", digest) != digest:
            raise ValueError("Paired resets produced different initial RGB-D frames")
    return obs


def mujoco_trials(args, robot, scene, seed, methods, episode, **options):
    """One fixture per condition. Reset physics, noise and controller for each method."""
    rows = [
        {
            "suite": "mujoco", "robot": robot, "scene": scene, "seed": seed,
            "method": method, "noise_profile": args.noise, "control_budget": args.max_steps,
        }
        for method in methods
    ]
    try:
        path = getattr(args, "mjcf_path", None) or resolve_mjcf(robot, args.mjcf_dir, args.menagerie_dir)
        raw, morph = make_mujoco(path, scene, seed, args.noise, **options)
    except Exception as exc:  # noqa: BLE001 - Record fixture failures for every paired method.
        for row in rows:
            row.update(error_row(exc))
        return rows
    with closing(raw):
        shared = {}
        for i, row in enumerate(rows):
            try:
                obs = raw.reset(seed=seed) if i else raw.initial
                sensor = SensorHAL(raw, max_steps=args.max_steps)
                sensor.last = sensor.initial = check_initial(row, obs, shared)
                row["control_hz"] = obs.control_hz
                engine = UniversalManipulationEngine(sensor, morph)
                episode(raw, sensor, engine, row)
                if row.get("error"):
                    row.update(success=False, audit_status="error")
            except Exception as exc:  # noqa: BLE001 - Retain failed trials in the report.
                row.update(error_row(exc))
    return rows


def settle(raw, sensor, row, ticks):
    """Hold the final command for a separately counted 20 Hz scoring window."""
    row.update(control_ticks=sensor.ticks, steps=sensor.ticks)
    hold = sensor.last_action if sensor.last_action is not None else sensor.last.q.copy()
    start = raw._ground_truth_audit()["sim_time_s"]
    budget, sensor.max_steps = sensor.max_steps, None
    try:
        for _ in range(ticks):
            sensor.step(hold)
    finally:
        sensor.max_steps = budget
    snap = raw._ground_truth_audit()
    elapsed = snap["sim_time_s"] - start
    live = bool(raw.capabilities.live_physics and abs(elapsed - ticks / 20) < 1e-6)
    row.update(
        post_release_ticks=ticks, settling_s=elapsed, live_physics=live,
        audit_status="scored" if live else "invalid_clock",
        episode_max_contact_force_n=snap["episode_max_contact_force_n"],
        episode_max_penetration_mm=1000 * snap["episode_max_penetration_m"],
        substeps_500hz=snap.get("substeps_500hz", round(snap["sim_time_s"] * 500)),
    )
    if not live:
        raise RuntimeError(f"Expected {ticks / 20:g} s of settling, measured {elapsed:g} s")
    return snap


def _score(row, snap, trace):
    name, threshold, unit = SCENES[row["scene"]]
    joint = snap["articulations"][name]
    actual = {"slide": "prismatic", "hinge": "revolute"}[joint["type"]]
    qpos = float(joint["qpos"])
    row.update(
        joint=name, joint_type=actual, qpos_unit=unit, qpos_threshold=threshold,
        qpos_achieved=qpos, success=abs(qpos) >= threshold,
        axis_angle_error_deg=None, joint_type_correct=None, regrasps=None,
    )
    if trace is None:
        return
    row.update(
        controller_completed=trace.success, reason=trace.reason, regrasps=trace.regrasps,
        controller_joint_type=trace.joint_type, joint_type_correct=trace.joint_type == actual,
        timings_ms=trace.timings_ms, total_s=trace.total_s,
    )
    if trace.axis_estimate is not None:
        # Either sign describes the same axis. Left- and right-hinged doors
        # have opposite opening directions in the fixture's joint coordinates.
        axis = np.asarray(trace.axis_estimate.axis)
        truth = np.asarray(joint["axis_world"])
        cosine = abs(axis @ truth) / (np.linalg.norm(axis) * np.linalg.norm(truth))
        row.update(axis_estimate=axis.tolist(), axis_world=truth.tolist(),
                   axis_angle_error_deg=float(np.degrees(np.arccos(np.clip(cosine, 0, 1)))))


class _ApproachPlanner(PlannerLog):
    """Use the same attainable starting margin for both approaches.

    Like the engine's transit planner, cap the nominal margin at the measured
    clearance of the starting configuration. Never allow negative clearance.
    """

    def plan(self, start, goal, **kwargs):
        clearance = self.planner.state_clearance(start)
        kwargs.setdefault("min_clearance_m", max(0., min(0.008, clearance - 1e-6)))
        return super().plan(start, goal, **kwargs)


def _episode(raw, sensor, engine, row):
    enabled = row["method"] == "rua_screw_id"
    engine.planner = _ApproachPlanner(engine.planner)
    row.update(enable_screw_id=enabled, enable_compliance=enabled)
    trace = None
    try:
        trace = engine.articulate(
            "handle", target_displacement=0.18, mode="auto",
            enable_screw_id=enabled, enable_compliance=enabled,
            release_after=True, max_steps=row["control_budget"],
        )
    except BudgetExceeded as exc:
        row["reason"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - Audit the final state even after a controller error.
        row.update(error_row(exc))
    row["planner_calls"] = engine.planner.calls
    row["min_clearance_m"] = min((call["min_clearance_m"] for call in engine.planner.calls
                                  if call["success"]), default=None)
    _score(row, settle(raw, sensor, row, 20), trace)


def _rows(args):
    for robot in args.robots:
        for scene in args.scenes:
            for seed in args.seeds:
                yield from mujoco_trials(args, robot, scene, seed, METHODS, _episode)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mjcf-dir", type=Path, help="Robot XML directory (or RUA_MJCF_DIR)")
    parser.add_argument("--menagerie-dir", type=Path, help="MuJoCo Menagerie checkout")
    parser.add_argument("--robots", default="Panda", help="Comma-separated subset of " + ", ".join(ROBOTS))
    parser.add_argument("--scenes", default=",".join(SCENES), help="Comma-separated MuJoCo scenes")
    parser.add_argument("--seeds", type=seeds, default="0,1,2", help="Count or comma-separated seed IDs")
    parser.add_argument("--noise", choices=("clean", "realsense_d435", "noisy_tof"),
                        default="realsense_d435", help="Depth noise profile")
    parser.add_argument("--max-steps", type=int, default=350, help="Control budget before settling")
    parser.add_argument("--output", type=Path, required=True, default=argparse.SUPPRESS,
                        help="New JSON receipt path or directory")
    args = parser.parse_args(argv)
    for key, options in (("robots", ROBOTS), ("scenes", SCENES)):
        values = [item.strip() for item in getattr(args, key).split(",")]
        if len(values) != len(set(values)) or set(values).difference(options):
            parser.error(f"Choose distinct {key} from " + ", ".join(options))
        setattr(args, key, values)
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    rows = []
    for row in _rows(args):
        rows.append(row)
        print(row["robot"], row["scene"], row["seed"], row["method"],
              row.get("error") or row.get("reason"), "physical", row["success"], flush=True)
    write_report(args.output, rows, "G5 online screw-axis articulation",
                 group_by=("robot", "scene", "method"), metadata={
                     "robots": args.robots, "scenes": args.scenes, "seeds": args.seeds,
                     "noise": args.noise, "max_steps": args.max_steps, "target_travel_m": 0.18,
                     "approach": "Both methods cap the 8 mm transit margin at the available "
                                 "starting clearance, with a 1 micrometre numerical tolerance.",
                     "scoring": "Absolute joint position after 20 settling ticks. Axis signs are equivalent.",
                 })
    if any(row.get("error") for row in rows):
        raise SystemExit("See error rows in receipt")


if __name__ == "__main__":
    main()
