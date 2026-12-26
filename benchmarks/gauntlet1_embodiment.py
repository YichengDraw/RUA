"""Zero-calibration embodiment tests on identical seeded MuJoCo scenes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from rua.calibration import OnlineActuatorCalibrator, SelfCalibCamera
from rua.planning import MotionPlanner

from .auditor import write_report
from .baselines import ROBOTS, error_row, resolve_mjcf, run_mujoco, seeds


def scramble(hal, arm_dof, seed):
    rng = np.random.default_rng(seed)
    perm = np.arange(hal.actuator_count)
    signs = np.ones(len(perm))
    perm[:arm_dof] = rng.permutation(arm_dof)
    signs[:arm_dof] = rng.choice([-1., 1.], arm_dof)
    if np.all(signs > 0):
        signs[perm[0]] = -1
    hal.set_wiring(perm=perm, signs=signs)
    return perm[:arm_dof], signs[:arm_dof]


def identify_arm(sensor, n):
    """Probe each channel on both sides of the reset encoder reference."""
    home = sensor.last.q.copy()
    commands = np.concatenate((np.eye(n), -np.eye(n))) * 0.025
    responses = []
    for command in commands:
        # Hold the same absolute target for 100 ms. Reintegrating a relative
        # target here would let the passive fingers drift between samples.
        target = home.copy()
        target[:n] += command
        for _ in range(2):
            sensor.step(target)
        responses.append(sensor.last.q[:n] - home[:n])
    mapping = OnlineActuatorCalibrator.identify_from_responses(
        commands, np.array(responses), max_lag=0)
    # Only permutation and polarity were perturbed. Servo response per tick
    # is a transient and must not scale absolute joint-position setpoints.
    sensor.actuator_map = replace(mapping, gains=np.ones(n))
    return mapping


def _tracking_error(sensor, morph, home):
    """Measure settled TCP error from encoders at a new setpoint and at home."""
    n = morph.dof
    probe = home.copy()
    midpoint = (morph.lower_limits + morph.upper_limits) / 2
    delta = np.where(home[:n] < midpoint, 1., -1.) * np.linspace(0.01, 0.03, n)
    probe[:n] = np.clip(home[:n] + delta, morph.lower_limits, morph.upper_limits)
    fk = MotionPlanner(morph).forward_kinematics
    errors = []
    for target in (probe, home):
        for _ in range(10):
            sensor.step(target)
        errors.append(np.linalg.norm(fk(target[:n]).p - fk(sensor.last.q[:n]).p))
    return float(max(errors))


def camera_samples(sensor, morph, name, count=4):
    home = sensor.last.q.copy()
    n = morph.dof
    planner = MotionPlanner(morph)

    def clearance(q):
        # A fixed base may extend below the worktop. Preserve at least the
        # initial clearance of low links and allow ample room for the wrist.
        return np.array([min(a[2], b[2]) - r for a, b, r in planner.capsules_world(q[:n])])

    def move(target, minimum_steps, settling):
        # Cap shoulder speed at 0.7 rad/s and wait for the measured motion
        # to settle. Record the achieved pose even on torque-limited arms.
        distance = np.max(np.abs(target[:n] - sensor.last.q[:n]))
        steps = max(minimum_steps, int(np.ceil(distance / 0.035)))
        for command in np.linspace(sensor.last.q, target, steps + 1)[1:]:
            sensor.step(command)
        for _ in range(settling):
            if np.max(np.abs(sensor.last.dq[:n])) < 0.05:
                break
            sensor.step(target)

    floor = np.minimum(clearance(home), morph.base_pose.p[2] + 0.075)
    frames, qs = [], []
    for i in range(count):
        # Two independent shoulder/elbow/wrist patterns and their opposites.
        signs = np.where(((np.arange(n) + 1) >> (i // 2)) % 2 == i % 2, 1., -1.)
        q = home.copy()
        q[:n] = np.clip(home[:n] + 0.22 * signs, morph.lower_limits, morph.upper_limits)
        for _ in range(4):
            if np.all(clearance(q) >= floor - 1e-6):
                break
            q = (q + home) / 2
        move(q, 6, 6)
        obs = sensor.observe()
        cam = next(c for c in obs.cameras if c.name == name)
        frames.append(cam.depth_m.copy())
        qs.append(obs.q[:n].copy())
    move(home, 4, 0)
    for _ in range(5):
        sensor.step(home)
    # Some torque-limited shoulders are still moving at the first home
    # crossing. Charge any additional settling time to the same episode.
    for _ in range(30):
        if (np.max(np.abs(sensor.last.q[:n] - home[:n])) < 0.01
                and np.max(np.abs(sensor.last.dq[:n])) < 0.05):
            break
        sensor.step(home)
    return dict(depth_frames=frames, q_samples=qs, intrinsics_init=cam.intrinsics,
                extrinsics_init=cam.extrinsics)


def condition(kind, calibrated, seed):
    def camera_score(hal, engine, row):
        # Only after the controller and physical audit have finished, ask
        # the fixture to publish the shifted pose without moving it again.
        name = row["camera_name"]
        hal.bump_camera(rot_deg=0., pos_m=0., camera_name=name, update_reported_extrinsics=True)
        actual = next(c.extrinsics for c in hal.observe().cameras if c.name == name)
        estimate = engine.camera_calibs[name].extrinsics
        rotation = actual[:3, :3].T @ estimate[:3, :3]
        angle = np.arccos(np.clip((np.trace(rotation) - 1.) / 2., -1., 1.))
        row.update(camera_translation_error_m=float(np.linalg.norm(actual[:3, 3] - estimate[:3, 3])),
                   camera_rotation_error_deg=float(np.degrees(angle)))

    def setup(hal, sensor, engine, row):
        m = engine.morphology
        if sensor.last.gripper_width_m is not None:
            row["initial_reported_aperture_m"] = float(sensor.last.gripper_width_m[0])
            row["aperture_in_range"] = row["initial_reported_aperture_m"] <= m.hand.max_aperture_m + 0.01
        if kind == "wiring":
            perm, signs = scramble(hal, m.dof, seed)
            if calibrated:
                home = sensor.last.q.copy()
                mapping = identify_arm(sensor, m.dof)
                error = _tracking_error(sensor, m, home)
                inverse = np.argsort(perm)
                row.update(wiring_residual=mapping.residual, probes=mapping.probes_used,
                           wiring_tcp_error_m=error,
                           wiring_exact=bool(np.array_equal(mapping.permutation, inverse)
                                             and np.array_equal(mapping.signs, signs[inverse])),
                           estimated_channels=mapping.permutation.tolist(),
                           estimated_signs=mapping.signs.tolist())
        elif kind == "camera":
            name = sensor.last.cameras[0].name
            hal.bump_camera(rot_deg=12, pos_m=0.05, camera_name=name)
            sensor.initial = None
            sensor.observe()
            if calibrated:
                samples = camera_samples(sensor, m, name)
                calib = SelfCalibCamera.calibrate_fixed_depth(morphology=m, **samples)
                engine.camera_calibs[name] = calib
                row["camera_name"] = name
                row["calibration_residual_m"] = calib.residual_m
                setup.score = camera_score
        row["calibration_ticks"] = sensor.ticks

    return setup


def _run_robot_seed(job):
    """Share one noisy initial packet and one model analysis across all five conditions."""
    robot, seed, mjcf_dir, menagerie_dir = job
    shared, rows = {}, []
    for kind in ("nominal", "wiring", "camera"):
        for enabled in ([False] if kind == "nominal" else [False, True]):
            try:
                path = resolve_mjcf(robot, mjcf_dir, menagerie_dir)
                row = run_mujoco(path, "tabletop", seed, shared_start=shared,
                                 setup=condition(kind, enabled, seed))
            except Exception as exc:
                row = error_row(exc)
            row.update(robot=robot, seed=seed, condition=kind, calibrated=enabled)
            rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mjcf-dir", type=Path)
    parser.add_argument("--menagerie-dir", type=Path)
    parser.add_argument("--robots", default=",".join(ROBOTS))
    parser.add_argument("--seeds", default="10", help="count, or comma-separated IDs")
    parser.add_argument("--workers", type=int, default=1, help="Independent EGL processes")
    parser.add_argument("--output", default="gauntlet1.json")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    jobs = [(robot.strip(), seed, args.mjcf_dir, args.menagerie_dir)
            for robot in args.robots.split(",") for seed in seeds(args.seeds)]
    if args.workers == 1:
        rows = [row for job in jobs for row in _run_robot_seed(job)]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [row for group in pool.map(_run_robot_seed, jobs) for row in group]
    write_report(args.output, rows, "Cross-embodiment calibration", ("robot", "condition", "calibrated"))
    if any(r.get("error") for r in rows):
        raise SystemExit("Some episodes failed to execute. See the sealed error rows.")


if __name__ == "__main__":
    main()
