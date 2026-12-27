"""G9 paired dual-arm coordination trials with independent 500 Hz scoring."""

from __future__ import annotations

import argparse
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.auditor import write_report

HANDOFF = "bimanual_handoff"
CARRY = "bimanual_dual_carry"
INSERT = "bimanual_stabilize_insert"
SCENES = {HANDOFF: "cube", CARRY: "bar", INSERT: "peg"}
TARGETS = {HANDOFF: (0.50, -0.40), CARRY: (0.64, 0.0)}
COMMAND_XY = dict(TARGETS)
BUDGETS = {HANDOFF: 500, CARRY: 500, INSERT: 600}
METHODS = {
    HANDOFF: ("handoff", "direct_placement"),
    CARRY: ("dual_carry", "single_carry"),
    INSERT: ("stabilized_insert", "unassisted_insert"),
}
SETTLE_TICKS = 40
SUBSTEPS = 25
LANDING_GAP_M = 0.010


def _contacts(sample):
    if "arm_contacts" in sample:
        return sample["arm_contacts"]
    return [any(fingers) for fingers in sample["finger_contacts"]]


def handoff_metrics(samples, *, target_xy=None):
    """Detect opposed finger holds and uninterrupted airborne custody."""
    left_at = right_at = None
    right_held = False
    shared = 0
    landing_error = None
    free_z = None
    fall = 0.
    landed = False
    drop_index = drop_reason = None
    for i, sample in enumerate(samples):
        airborne = sample["off_table"]
        left, right = (airborne and all(pair) for pair in sample["finger_contacts"])
        shared += int(left and right)
        right_held |= bool(right)
        if left_at is None:
            lifted = "pos" not in sample or sample["pos"][2] >= 0.055
            if left and not right and lifted:
                left_at = i
        elif right_at is None:
            # During finger exchange a single pad can stay in contact even
            # while neither hand has a complete opposed grip.
            on_table = sample.get("on_table", not airborne)
            if drop_index is None and (on_table or not any(_contacts(sample))):
                drop_index, drop_reason = i, "table_before_transfer" if on_table else "contact_gap"
            if right and not left:
                right_at = i
        elif not landed:
            # A throw that happens to land on target is still a drop. Measure
            # each unsupported descent through the first landing or recapture.
            landed = sample.get("on_table", not airborne)
            if "pos" in sample:
                z = sample["pos"][2]
                if free_z is not None:
                    fall = max(fall, free_z - z)
                    if fall > LANDING_GAP_M and drop_index is None:
                        drop_index, drop_reason = i, "unsupported_fall"
                if any(_contacts(sample)):
                    free_z = None
                elif free_z is None:
                    free_z = z
                if landed and target_xy is not None:
                    landing_error = float(np.linalg.norm(np.asarray(sample["pos"][:2]) - target_xy))
                    if landing_error > 0.065 + 1e-10 and drop_index is None:
                        drop_index, drop_reason = i, "landing_outside_zone"
    return {
        "left_held": left_at is not None, "right_held": right_held,
        "donor_hold_index": left_at, "receiver_hold_index": right_at,
        "shared_grip_substeps": shared, "dropped": drop_index is not None, "landing_xy_error_m": landing_error,
        "drop_index": drop_index, "drop_reason": drop_reason,
        "unsupported_fall_m": float(fall),
        "transfer_complete": right_at is not None and drop_index is None,
    }


def _up_axis(obj):
    """World direction of a body's local Z axis from an audited wxyz quaternion."""
    quat = np.asarray(obj["quat"], dtype=float)
    norm = np.linalg.norm(quat)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid object orientation")
    w, x, y, z = quat / norm
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def _angle_deg(cosine):
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def _insertion_clearance(samples, events, control_ticks):
    """Minimum physical gap from standoff through release, excluding later settling."""
    steps = {event["event"]: event["step"] for event in events}
    start = steps.get("guarded_insertion")
    stop = steps.get("right_released_and_retreated", control_ticks)
    if start is None or stop <= start:
        return None
    return min(s["interarm_distance_m"] for s in samples[start * SUBSTEPS:stop * SUBSTEPS])


def score_episode(scene, snap, samples):
    """Score physical state and contacts alone, regardless of the policy trace.

    samples includes every substep in chronological order, ending with the
    40-tick settling window. A release must persist through that window.
    """
    if not samples:
        raise ValueError("Missing contact audit")
    name = SCENES[scene]
    obj = snap["objects"][name]
    xyz = np.asarray(obj["pos"])
    speed = float(np.linalg.norm(obj["linvel"]))
    up = _up_axis(obj)
    tilt = _angle_deg(up[2])
    window = SETTLE_TICKS * SUBSTEPS
    release_samples = samples[-(window + 1):] if len(samples) >= window else samples[-1:]
    released = not any(any(_contacts(s)) for s in release_samples)
    stable = released and speed < 0.025
    clearance = float(snap["interarm_min_distance_m"])
    metrics = {
        "object": name, "final_xyz_m": xyz, "tilt_deg": tilt, "linear_m_s": speed,
        "angular_rad_s": float(np.linalg.norm(obj["angvel"])),
        "released": released, "stable_post_release": stable,
        "min_inter_arm_clearance_m": clearance, "collision_free": clearance > 0,
    }
    if scene == INSERT:
        # Evaluate the lower face in the moving socket frame. A tilted peg's
        # centre can be over the hole even when the tip misses the opening.
        socket = snap["socket"]
        normal = _up_axis(snap["objects"]["socket"])
        tip = xyz - snap["peg_half_length_m"] * up
        offset = tip - socket["center"]
        depth = float(-offset @ normal)
        radial = float(np.linalg.norm(offset + depth * normal))
        task = stable and radial <= 0.012 + 1e-10 and depth >= 0.020 - 1e-10 and tilt <= 15 + 1e-10
        metrics.update(
            peg_bottom_xyz_m=tip, socket_center_m=socket["center"],
            radial_err_m=radial, insertion_depth_m=depth, relative_tilt_deg=_angle_deg(up @ normal),
            socket_drift_mm=1000 * socket["max_drift_m"],
            socket_max_tilt_deg=float(np.degrees(socket["max_tilt_rad"])),
        )
    else:
        target = snap.get("target_zone", {}).get("xy", TARGETS[scene])
        error = float(np.linalg.norm(xyz[:2] - target))
        peak = float(snap["peak_z_m"][name])
        supported = samples[-1].get("on_table", not samples[-1]["off_table"])
        placed = bool(supported and error <= (0.065 if scene == HANDOFF else 0.070) + 1e-10)
        task = stable and placed
        metrics.update(placed=placed, on_support=supported, target_xy_m=target,
                       xy_error_m=error, peak_z_m=peak)
        if scene == HANDOFF:
            metrics.update(handoff_metrics(samples, target_xy=target))
        else:
            lifted = peak >= 0.14 - 1e-10
            task = task and lifted and tilt <= 15 + 1e-10
            metrics.update(lifted=lifted, shared_grip_substeps=sum(
                1 for s in samples if s["off_table"] and all(map(all, s["finger_contacts"]))
            ))
    strict = task
    if scene == HANDOFF:
        strict = task and metrics["transfer_complete"] and clearance > 0
    return {**metrics, "task_success": bool(task), "success": bool(strict)}


def _control(coordinator, sensor, row):
    scene, enabled, budget = row["scene"], row["enabled"], row["control_budget"]
    if scene == HANDOFF:
        return coordinator.handoff(sensor, object_query="red", target_xy=COMMAND_XY[scene],
                                   enable_handoff=enabled, max_steps=budget)
    if scene == CARRY:
        return coordinator.dual_carry(sensor, object_query="blue", target_xy=COMMAND_XY[scene],
                                      enable_dual=enabled, max_steps=budget)
    return coordinator.stabilize_and_mate(sensor, peg_query="red", socket_query="dark",
                                          enable_stabilize=enabled, max_steps=budget)


def _collect(raw, samples):
    frame = raw._ground_truth_audit()["last_substeps"]
    if len(frame) != SUBSTEPS:
        raise RuntimeError("Incomplete 500 Hz contact audit")
    samples.extend(frame)


def _settle(raw, sensor, samples, row):
    """Replay the final setpoint. An unopened hand stays closed during scoring."""
    before = raw._ground_truth_audit()["sim_time_s"]
    hold = sensor.last_action
    for _ in range(SETTLE_TICKS):
        if hold is None:
            raw.step(np.zeros_like(sensor.last.q), mode="joint_delta")
        else:
            raw.step(hold)
        _collect(raw, samples)
    snap = raw._ground_truth_audit()
    elapsed = snap["sim_time_s"] - before
    live = bool(raw.capabilities.live_physics and abs(elapsed - 2) < 1e-6
                and abs(snap["physics_dt_s"] - 0.002) < 1e-12 and sensor.last.control_hz == 20
                and snap["step_count"] == sensor.ticks + SETTLE_TICKS
                and len(samples) == snap["step_count"] * SUBSTEPS
                and abs(snap["sim_time_s"] - len(samples) / 500) < 1e-6)
    row.update(
        post_release_ticks=SETTLE_TICKS, settling_s=elapsed, live_physics=live,
        sim_time_s=snap["sim_time_s"], substeps_500hz=len(samples),
        episode_max_contact_force_n=snap["episode_max_contact_force_n"],
        episode_max_penetration_mm=1000 * snap["episode_max_penetration_m"],
        interarm_contact_substeps=snap["interarm_contact_substeps"],
    )
    if not live:
        raise RuntimeError("Expected 500 Hz physics and 40 settling ticks over 2 s")
    return snap


def _episode(raw, row, shared):
    from benchmarks.baselines import BudgetExceeded, SensorHAL, error_row
    from benchmarks.gauntlet5_articulated import check_initial
    from rua.bimanual import BimanualCoordinator

    obs = check_initial(row, raw.reset(seed=row["seed"]), shared)
    initial = raw._ground_truth_audit()["objects"][SCENES[row["scene"]]]
    row["initial_xyz_m"] = initial["pos"]
    row["initial_quat_wxyz"] = initial["quat"]
    samples = []

    def collect(*_):
        _collect(raw, samples)

    sensor = SensorHAL(raw, on_step=collect, max_steps=row["control_budget"])
    sensor.initial = sensor.last = obs
    coordinator = BimanualCoordinator(raw.morphologies())
    start = perf_counter()
    try:
        trace = _control(coordinator, sensor, row)
        row.update(controller_completed=trace.success, controller_steps=trace.steps,
                   reason=trace.reason, total_s=trace.total_s, events=trace.events,
                   controller_metrics=trace.metrics,
                   controller_min_inter_arm_clearance_m=trace.min_inter_arm_clearance_m)
    except BudgetExceeded as exc:
        row.update(reason=str(exc), budget_exceeded=True)
    except Exception as exc:  # noqa: BLE001 - Keep auditing a failed controller.
        row.update(error_row(exc))
    row.update(control_wall_ms=1000 * (perf_counter() - start), control_ticks=sensor.ticks,
               steps=sensor.ticks, control_hz=obs.control_hz)
    snap = _settle(raw, sensor, samples, row)
    row.update(score_episode(row["scene"], snap, samples))
    if row["scene"] == INSERT:
        socket = snap["socket"]
        row.update(
            bore_offset_mm=1000 * socket["bore_offset_m"],
            socket_mass_kg=socket["mass_kg"],
            socket_sliding_friction=socket["sliding_friction"],
            table_sliding_friction=socket["table_sliding_friction"],
            insertion_min_inter_arm_clearance_m=_insertion_clearance(
                samples, row.get("events", ()), sensor.ticks,
            ),
        )
    # Keep one measured object position per control tick for offline replay.
    # The verdict above uses the entire 500 Hz sequence.
    row.update(final_objects=snap["objects"], trajectory_hz=obs.control_hz,
               trajectory_xyz_m=[s["pos"] for s in samples[SUBSTEPS - 1::SUBSTEPS]])
    if row.get("error") or row.get("budget_exceeded"):
        row.update(success=False, task_success=False)
    row.setdefault("audit_status", "scored")


def trials(args, robot, scene, seed):
    """Run both sides of one paired trial, retaining setup and control errors."""
    from benchmarks.baselines import error_row, resolve_mjcf

    left, right = robot.split("+") if "+" in robot else (robot, robot)
    rows = [
        dict(suite="mujoco", robot=robot, left_robot=left, right_robot=right,
             scene=scene, seed=seed, method=method, enabled=i == 0,
             noise_profile=args.noise, control_budget=args.max_steps or BUDGETS[scene],
             success=False, task_success=False, controller_completed=False)
        for i, method in enumerate(METHODS[scene])
    ]
    try:
        from rua.bimanual import DualArmMuJoCoHAL

        paths = [resolve_mjcf(arm, args.mjcf_dir, args.menagerie_dir) for arm in (left, right)]
        raw = DualArmMuJoCoHAL(*paths, scene=scene, seed=seed, noise=args.noise)
    except Exception as exc:  # noqa: BLE001 - Include both arms of a failed fixture.
        for row in rows:
            row.update(error_row(exc))
    else:
        with closing(raw):
            shared = {}
            for row in rows:
                try:
                    _episode(raw, row, shared)
                except Exception as exc:  # noqa: BLE001 - Retain every scheduled trial.
                    row.update(error_row(exc))
    for row in rows:
        row["task_success_pct"] = 100.0 * row["task_success"]
    if scene == INSERT and all(r["audit_status"] == "scored" for r in rows):
        rows[0]["drift_reduction_mm"] = rows[1]["socket_drift_mm"] - rows[0]["socket_drift_mm"]
    return rows


def main(argv=None):
    from benchmarks.baselines import seeds

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--mjcf-dir", type=Path, help="Robot XML directory (or RUA_MJCF_DIR)")
    parser.add_argument("--menagerie-dir", type=Path, help="MuJoCo Menagerie checkout")
    parser.add_argument("--robots", default="Panda,XArm7", help="Comma-separated robots or left+right pairs")
    parser.add_argument("--scenes", default=",".join(SCENES), help="Comma-separated dual-arm scenes")
    parser.add_argument("--seeds", type=seeds, default="0,1,2", help="Count or comma-separated seed IDs")
    parser.add_argument("--noise", choices=("clean", "realsense_d435", "noisy_tof"), default="realsense_d435")
    parser.add_argument("--max-steps", type=int, help="Override per-scene control budget before settling")
    parser.add_argument("--output", type=Path, required=True, help="New JSON receipt path or directory")
    args = parser.parse_args(argv)
    args.robots = [r.strip() for r in args.robots.split(",")]
    args.scenes = [s.strip() for s in args.scenes.split(",")]
    if len(set(args.robots)) != len(args.robots) or any(
        r.count("+") > 1 or not all(r.split("+")) for r in args.robots
    ):
        parser.error("Choose distinct robot names or left+right pairs")
    if len(set(args.scenes)) != len(args.scenes) or set(args.scenes).difference(SCENES):
        parser.error("Choose distinct scenes from " + ", ".join(SCENES))
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    rows = []
    for robot in args.robots:
        for scene in args.scenes:
            for seed in args.seeds:
                for row in trials(args, robot, scene, seed):
                    rows.append(row)
                    print(robot, scene, seed, row["method"], row.get("error") or row.get("reason"),
                          "physical", row["success"], "task", row["task_success"], flush=True)
    write_report(args.output, rows, "G9 dual-arm coordination", group_by=("robot", "scene", "method"),
                 metadata={
                     "robots": args.robots, "scenes": args.scenes, "seeds": args.seeds, "noise": args.noise,
                     "control_budgets": {s: args.max_steps or BUDGETS[s] for s in args.scenes},
                     "command_xy_m": COMMAND_XY, "methods_on_off": METHODS,
                     "settling": "40 ticks (2 s), released throughout, final speed below 0.025 m/s.",
                     "handoff": "Task success requires a landing within 65 mm of the zone. Strict success "
                                "also requires uninterrupted airborne left-to-right opposed grips and "
                                "positive physical inter-arm clearance. After transfer, unsupported "
                                f"descent over {LANDING_GAP_M * 1000:g} mm counts as a drop.",
                     "carry": "Peak height at least 140 mm, landing within 70 mm, tilt at most 15 degrees.",
                     "insert": "Tip within 12 mm of the moving bore axis, at least 20 mm below the top "
                               "face, tilt at most 15 degrees. The 180 g socket slides on a 0.04-friction "
                               "table. The chamfered bore is offset 5–8 mm along either local X direction "
                               "under the centred entry. Paired trials share this offset. Drift reduction "
                               "is OFF minus ON. Insertion clearance covers the 500 Hz samples from "
                               "standoff through right-hand withdrawal or the last executed control tick.",
                 })
    if any(row.get("error") for row in rows):
        raise SystemExit("See error rows in receipt")


if __name__ == "__main__":
    main()
