"""Paired live recovery tests. Disturbance scheduling stays outside the detector."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from rua.calibration import (
    OnlineActuatorCalibrator,
    OnlineWiringWatcher,
    SelfCalibCamera,
)
from rua.perception import estimate_table_plane, unproject_camera
from rua.recovery import (
    DisturbanceMonitor,
    MonitorConfig,
    RecoveryStrategy,
    SkillContext,
)
from rua.types import ActuatorMap

from .auditor import write_report
from .baselines import (
    SCENES,
    OpenLoopWaypointBaseline,
    RUAFull,
    _TopDown,
    resolve_mjcf,
    run_mujoco,
    seeds,
)


def _identify_arm_live(sensor, n):
    """Probe signed relative joint_delta channels safely mid-episode without slamming absolute home."""
    commands = np.concatenate((np.eye(n), -np.eye(n))) * 0.04
    responses = []
    for command in commands:
        q0 = sensor.last.q[:n].copy()
        delta = np.zeros_like(sensor.last.q)
        delta[:n] = command
        for _ in range(2):
            sensor.step(delta, mode="joint_delta")
        delta[:] = 0.0
        for _ in range(3):
            sensor.step(delta, mode="joint_delta")
        responses.append(sensor.last.q[:n] - q0)
    mapping = OnlineActuatorCalibrator.identify_from_responses(
        commands, np.array(responses), max_lag=0
    )
    sensor.actuator_map = replace(mapping, gains=np.ones(n))
    return mapping


EVENTS = {"midair_drop": "drop", "lateral_knock": "target_moved",
          "camera_bump": "camera_bump", "live_rewire": "motor_fault"}
TILT_DEG = 12.
TRANSLATION_M = (0.05, 0., 0.)


def table_and_target(obs, reference_xy=None):
    """Measure the fixed-camera table and red target from noisy RGB-D only."""
    overhead, side = obs.cameras[:2]
    points, _ = unproject_camera(overhead, stride=3)
    crop = ((np.abs(points[:, 0] - 0.52) < 0.28) & (np.abs(points[:, 1]) < 0.35)
            & (np.abs(points[:, 2]) < 0.25))
    z, normal, _ = estimate_table_plane(points[crop], iters=50, rng=np.random.default_rng(1))
    return normal, z, red_target_xy(side, reference_xy)


def _red(rgb):
    """Red chromaticity, independent of brightness changes from arm shadows."""
    return (rgb[..., 0] > 2.0 * rgb[..., 1]) & (rgb[..., 0] > 2.0 * rgb[..., 2])


def red_target_xy(side, reference_xy):
    xyz, color = unproject_camera(side, stride=2)
    red = _red(color) & (xyz[:, 2] > 0.01) & (xyz[:, 2] < 0.12)
    if reference_xy is not None:
        red &= np.linalg.norm(xyz[:, :2] - reference_xy, axis=1) < 0.17
    return np.median(xyz[red, :2], axis=0) if red.sum() >= 12 else None


class _TrackedTarget:
    """Associate the moved RGB-D patch with the new scene even in arm shadow."""

    def __init__(self, grounder, xy):
        self.grounder = grounder
        self.xy = xy

    def ground(self, snapshot, query, **kwargs):
        if "red" in query.lower():
            nearby = [obj for obj in snapshot.objects
                      if _red(obj.mean_rgb)
                      and np.linalg.norm(obj.centroid[:2] - self.xy) < 0.05]
            if nearby:
                match = min(nearby, key=lambda obj: np.linalg.norm(obj.centroid[:2] - self.xy))
                return replace(match, color_name="red")
        return self.grounder.ground(snapshot, query, **kwargs)


def calibration_views(sensor, engine):
    """One sweep of the Panda elbow and wrist, shared by all fixed cameras."""
    home = sensor.last.q.copy()
    views = {
        c.name: {
            "depth_frames": [], "q_samples": [],
            "intrinsics_init": c.intrinsics, "extrinsics_init": c.extrinsics,
        }
        for c in sensor.initial.cameras
    }
    offsets = ((.25, .10, 0., -.16, 0., .22, 0.),
               (0., -.19, .18, .12, .21, -.13, 0.),
               (-.25, .12, -.10, -.12, -.21, .10, 0.),
               (.12, .24, -.15, .22, .15, -.24, .12),
               (0.,) * 7)
    n = engine.morphology.dof
    last = home
    for offset in offsets:
        q = home.copy()
        q[:min(n, len(offset))] += offset[:n]
        q[:n] = np.clip(q[:n], engine.chain.lower, engine.chain.upper)
        for cmd in np.linspace(last, q, 5)[1:]:
            sensor.step(cmd)
        for _ in range(3):
            sensor.step(q)
        last = q
        frame = sensor.observe()
        for cam in frame.cameras:
            views[cam.name]["depth_frames"].append(cam.depth_m)
            views[cam.name]["q_samples"].append(frame.q[:n].copy())
    return views


class _UprightRelease:
    """Keep the object's grasp orientation through a table-to-table transfer.

    RUA selects the support and release location. Constrain the closing axis
    during transport to remove wrist roll as a confound in the recovery pair.
    """

    def __init__(self, synthesizer):
        self.synthesizer = synthesizer

    def synthesize(self, obj, grasp, snapshot, hand, **kwargs):
        candidates = self.synthesizer.synthesize(obj, grasp, snapshot, hand, **kwargs)
        result = []
        for candidate in candidates:
            contact = candidate.object_pose.p + (grasp.pose.p - obj.obb_center)
            contact[2] = (grasp.pose.p[2] + candidate.support_z_m - snapshot.table_z_m
                          + kwargs.get("release_clearance_m", 0.004))

            def vertical(pose, origin=candidate.tcp_pose.p, target=contact):
                return replace(pose, R=grasp.pose.R, p=pose.p - origin + target)

            result.append(replace(candidate, tcp_pose=vertical(candidate.tcp_pose),
                                  preplace_pose=vertical(candidate.preplace_pose),
                                  retreat_pose=vertical(candidate.retreat_pose)))
        return result


class _Replan(Exception):
    pass


class LiveSensors:
    """The same monitor runs in the recovery and shadow (OFF) arms."""

    def __init__(self, sensor, morph):
        self.sensor = sensor
        n = morph.dof
        wiring = ActuatorMap(np.arange(n), np.ones(n), np.full(n, 0.4))
        self.watcher = OnlineWiringWatcher(wiring, error_threshold=1.25, min_cmd_norm=0.08,
                                           gain_drop_ratio=0.15, streak_required=2)
        # At 20 Hz a sudden 8 mm opening warrants braking before the next
        # lateral carry command. Keep the normal two-sample wiring debounce.
        cfg = MonitorConfig(arm_dof=n, min_aperture_m=morph.hand.min_aperture_m,
                            stall_error_rad=0.4, drop_opening_m=0.008, drop_debounce_ticks=1)
        self.monitor = DisturbanceMonitor(cfg, wiring_watcher=self.watcher)
        normal, z, self.xy = table_and_target(sensor.last)
        self.monitor.set_table_baseline(normal, z)
        self.monitor.set_target_baseline(self.xy)

    def check(self, obs, phase):
        normal = z = xy = None
        if ((phase == "approach" and self.sensor.ticks % 3 == 0)
                or (phase == "observe" and obs.cameras)):
            frame = obs if obs.cameras else self.sensor.observe()
            normal, z, xy = table_and_target(frame, self.xy)
        return self.monitor.update(obs, last_action=self.sensor.last_action, phase=phase,
                                   table_normal=normal, table_z_m=z, target_xy=xy)


class LiveTrial:
    """Inject once, then score the sensor response and a fresh physical attempt."""

    def __init__(self, disturbance, enabled):
        self.kind = disturbance
        self.enabled = enabled
        self.injected = self.detected = False
        self.onset = None
        self.carry_ticks = 0
        self.alarms = []
        self.receipts = []

    def setup(self, hal, sensor, engine, row):
        self.hal, self.sensor, self.engine = hal, sensor, engine
        # Isolate recovery by holding grasp geometry fixed for both arms.
        # Motion planning, IK, perception and placement are shared.
        engine.grasp_synth = _TopDown()
        engine.place_synth = _UprightRelease(engine.place_synth)
        # One tick owner. Do not run a second, unsynchronized retry loop.
        engine.enable_recovery = False
        self.signals = LiveSensors(sensor, engine.morphology)
        engine.on_control = self.control
        row.update(disturbance=self.kind, recovery_enabled=self.enabled,
                   grasp_protocol="shared vertical pinch and fixed wrist orientation",
                   detector_mode="active" if self.enabled else "shadow")

    def inject(self, obs):
        if self.kind == "midair_drop":
            self.hal.inject_drop(duration_steps=8)
        elif self.kind == "lateral_knock":
            self.hal.inject_impulse(SCENES["tabletop"][0], [-0.197, 0.0, 0.0])
        elif self.kind == "camera_bump":
            for camera in self.sensor.initial.cameras:
                self.hal.bump_camera(rot_deg=(TILT_DEG, 0., 0.), pos_m=TRANSLATION_M,
                                     camera_name=camera.name)
        elif self.kind == "live_rewire":
            # A tendon can drive both finger encoders through one actuator.
            perm = np.arange(self.hal.actuator_count)
            signs = np.ones(len(perm))
            i, j = 0, min(1, self.engine.morphology.dof - 1)
            perm[i], perm[j] = j, i
            signs[[i, j]] = -1.
            self.hal.set_wiring(perm=perm, signs=signs)
        else:
            raise ValueError(self.kind)
        self.onset = obs.timestamp_ns
        self.injected = True

    def control(self, obs, phase, width):
        event = self.signals.check(obs, phase)
        if event is not None:
            self.alarms.append({"kind": event.kind, "timestamp_ns": event.timestamp_ns,
                                "detail": event.detail})
            if self.enabled:
                raise _Replan(event)
        if phase == "carry":
            self.carry_ticks += 1
        if not self.injected and (
            (self.kind == "midair_drop" and self.carry_ticks == 10)
            or (self.kind in ("lateral_knock", "live_rewire") and self.sensor.ticks == 8)
        ):
            self.inject(obs)

    def clear_view(self, steps=None):
        """Move out of the camera frustum before reacquiring the target."""
        q0 = self.sensor.last.q.copy()
        q1 = q0.copy()
        morph = self.engine.morphology
        q1[:morph.dof] = morph.home_q
        steps = steps or max(2, int(np.ceil(np.max(abs(q1 - q0)) / 0.065)))
        for q in np.linspace(q0, q1, steps + 1)[1:]:
            self.sensor.step(q)
        return q1

    def reacquire(self, row):
        hold = self.clear_view()
        for _ in range(3):
            self.sensor.step(hold)
        previous = stamp = None
        for _ in range(12):
            self.sensor.step(hold)
            frame = self.sensor.observe()
            xy = red_target_xy(frame.cameras[1], self.signals.xy)
            if xy is not None and previous is not None and frame.timestamp_ns > stamp:
                delta = float(np.linalg.norm(xy - previous))
                if delta < 0.005:
                    row.update(settled_xy_m=xy.tolist(), settle_delta_m=delta,
                               settled_timestamp_ns=frame.timestamp_ns)
                    p = self.engine.perceiver
                    p.grounder = _TrackedTarget(p.grounder, xy)
                    return
            previous, stamp = xy, frame.timestamp_ns
        raise RuntimeError("Moved target did not stabilize in consecutive RGB-D frames")

    def recover(self, event, row):
        sensor, e = self.sensor, self.engine
        e.phase = "recover"
        if event.kind == "target_moved":
            self.reacquire(row)
            return
        if event.kind == "motor_fault":
            # Keep the last command constant until the servos stop coasting.
            # Reissuing measured positions through an unknown map can excite them.
            hold = sensor.last_action.copy()
            for _ in range(12):
                sensor.step(hold)
                if np.max(abs(sensor.last.dq[:e.morphology.dof])) < 0.1:
                    break
            # Probe both polarities via safe relative joint_delta steps mid-episode.
            mapping = _identify_arm_live(sensor, e.morphology.dof)
            row["reidentified_channels"] = mapping.permutation.tolist()
            row["reidentified_signs"] = mapping.signs.tolist()
            self.clear_view()
            return
        ctx = SkillContext(hal=sensor, morphology=e.morphology, monitor=self.signals.monitor,
                           phase="carry" if event.kind == "drop" else "approach")
        hold = None
        if event.kind == "camera_bump":
            ctx.camera_calibrator = SelfCalibCamera()
            ctx.metadata["fixed_calibration_views"] = calibration_views(sensor, e)
            hold = sensor.last_action.copy()
        strategy = RecoveryStrategy()
        strategy.start(event, sensor.last, ctx, onset_timestamp_ns=self.onset)
        while strategy.is_active:
            tick = monotonic()
            cmd = strategy.step(sensor.last, ctx)
            action = cmd.action.copy()
            if event.kind == "drop":
                hand = e.morphology.hand
                action[list(hand.hand_joint_indices)] = hand.open_ctrl
            elif hold is not None:
                action = hold
            sensor.step(action, mode=cmd.mode)
            if strategy.is_active and hold is not None:
                # Pace live hold commands at the HAL rate during background fitting.
                sleep(max(0., tick + 1 / sensor.last.control_hz - monotonic()))
        self.receipts.append(strategy.last_receipt.to_dict())
        if strategy.needs_escalation:
            raise RuntimeError(f"Local recovery failed: {strategy.last_receipt.detail}")
        if event.kind == "camera_bump":
            e.camera_calibs.update(ctx.metadata["camera_calibrations"])
        if event.kind == "drop":
            # The next perception runs only after the hand has cleared the view.
            self.clear_view(steps=23)

    def __call__(self, policy, sensor, query, target, row):
        try:
            if self.kind == "camera_bump":
                # Both policies cache their first grasp. Move the cameras after
                # the shared reference packet but before task localization.
                self.inject(sensor.last)
                sensor.step(sensor.last.q.copy())
                self.control(sensor.observe(), "observe", None)
            return policy.run(query, target, sensor.max_steps - sensor.ticks)
        except _Replan as request:
            event = request.args[0]
            start = sensor.ticks
            self.recover(event, row)
            row["recovery_steps"] = sensor.ticks - start
            self.engine.carried = self.engine.released = False
            self.engine.on_control = None
            row["retry_started"] = True
            return policy.run(query, target, sensor.max_steps - sensor.ticks)

    def finish(self, row, audit):
        expected = EVENTS.get(self.kind)
        matches = [a for a in self.alarms if a["kind"] == expected and self.injected
                   and a["timestamp_ns"] > self.onset]
        self.detected = bool(matches)
        ms = (matches[0]["timestamp_ns"] - self.onset) / 1e6 if matches else None
        row.update(injected=self.injected, detected=self.detected, detection_latency_ms=ms,
                   injection_ns=self.onset, sensor_events=self.alarms, recovery_receipts=self.receipts)
        if self.injected and self.kind in ("midair_drop", "lateral_knock"):
            metrics = audit.disturbance_metrics(self.onset)
            if self.kind == "lateral_knock":
                row["knock_shift_m"] = metrics.get("knock_shift_m", 0.)
            else:
                metrics.pop("knock_shift_m", None)
                row.update(metrics)
        if self.kind == "camera_bump" and self.engine.camera_calibs:
            # External scoring only. Compare each fit to the applied transform
            # after execution, never supplying the perturbation to the fitter.
            c, s = np.cos(np.deg2rad(TILT_DEG)), np.sin(np.deg2rad(TILT_DEG))
            tilt = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
            fits = {}
            for cam in self.sensor.initial.cameras:
                fit = self.engine.camera_calibs[cam.name]
                ref = cam.extrinsics
                delta = tilt @ ref[:3, :3] @ fit.extrinsics[:3, :3].T
                fits[cam.name] = {
                    "method": fit.method, "residual_m": fit.residual_m,
                    "translation_mm": 1000 * np.linalg.norm(
                        fit.extrinsics[:3, 3] - ref[:3, 3] - TRANSLATION_M),
                    "rotation_deg": np.degrees(np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1))),
                }
            row["camera_fits"] = fits
            row["camera_residual_m"] = max(f["residual_m"] for f in fits.values())
            row["camera_translation_mm"] = max(f["translation_mm"] for f in fits.values())
            row["camera_rotation_deg"] = max(f["rotation_deg"] for f in fits.values())

    def score(self, row):
        if self.kind == "nominal":
            row["false_positives"] = len(self.alarms)
            return
        valid = self.injected
        if self.kind == "midair_drop":
            valid &= bool(row.get("dropped_in_air"))
            row["success"] &= bool(row.get("true_relift"))
        if self.kind == "lateral_knock":
            valid &= 0.08 <= row.get("knock_shift_m", 0.) <= 0.12
        row["valid_disturbance"] = valid
        row["success"] &= valid
        row["recovered"] = bool(self.enabled and self.detected and row.get("retry_started")
                                and row["success"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mjcf-path", type=Path)
    parser.add_argument("--mjcf-dir", type=Path)
    parser.add_argument("--seeds", default="10")
    parser.add_argument("--output", default="gauntlet3.json")
    parser.add_argument("--disturbances", default=",".join(EVENTS))
    parser.add_argument("--open-loop", action="store_true", help="Also run baseline D")
    args = parser.parse_args(argv)
    path = args.mjcf_path or resolve_mjcf("Panda", args.mjcf_dir)
    rows = []
    for seed in seeds(args.seeds):
        for kind in args.disturbances.split(","):
            if kind not in (*EVENTS, "nominal"):
                parser.error(f"Unknown disturbance {kind}")
            pair = {}
            policies = [(RUAFull, True), (RUAFull, False)]
            if args.open_loop:
                policies.append((OpenLoopWaypointBaseline, False))
            for policy, enabled in policies:
                trial = LiveTrial(kind, enabled)
                row = run_mujoco(path, "tabletop", seed, policy, shared_start=pair,
                                  setup=trial.setup, driver=trial)
                if policy is RUAFull:
                    row["method"] = "RUA recovery " + ("ON" if enabled else "OFF")
                rows.append(row)
    write_report(args.output, rows, "Live disturbance recovery", ("disturbance", "method"),
                 metadata={"retry_budget": 1, "grasp": "shared vertical pinch",
                           "release": "upright table transfer with constant wrist orientation",
                           "camera_bump": {"cameras": "all fixed", "tilt_x_deg": TILT_DEG,
                                           "translation_m": TRANSLATION_M,
                                           "onset": "after reference frame, before localization",
                                           "calibration_poses": 5},
                           "knock_shift_m": "XY displacement 400 ms after the impulse",
                           "shadow": "OFF records sensor alarms without taking recovery actions",
                           "detection_latency_ms": "injection to first matching alarm, simulation clock"})
    if any(r.get("error") for r in rows):
        raise SystemExit("See error rows in receipt")


if __name__ == "__main__":
    main()
