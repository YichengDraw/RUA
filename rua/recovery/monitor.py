"""Sensor-only disturbance detection on the HAL observation clock."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from rua.hal.contract import RobotObservation
from rua.types import DisturbanceEvent, SceneSnapshot, normalize

if TYPE_CHECKING:
    from rua.calibration import OnlineWiringWatcher


@dataclass
class MonitorConfig:
    """Distances are in metres. Debounce windows count consecutive observations."""

    min_aperture_m: float = 0.004
    drop_collapse_margin_m: float = 0.004
    drop_width_drop_m: float = 0.012
    slip_width_jump_m: float = 0.004
    effort_drop_ratio: float = 0.45
    min_held_effort: float = 0.5
    drop_debounce_ticks: int = 2

    stall_error_rad: float = 0.12
    stall_vel_eps: float = 0.025  # Diagnostic only, moving joints can also be obstructed.
    effort_spike_threshold: float = 100.0  # Absolute peak on any single arm joint.
    effort_spike_ratio: float = 3.0  # Retained for existing configurations.
    stall_debounce_ticks: int = 3

    motor_min_cmd_delta: float = 0.03
    motor_min_obs_delta: float = 0.005
    motor_neg_cos_thresh: float = -0.30
    motor_fault_debounce_ticks: int = 3

    camera_bump_deg: float = 4.0
    camera_bump_dz_m: float = 0.018
    camera_bump_debounce_ticks: int = 1

    cooldown_ticks: int = 5
    arm_dof: int | None = None
    gripper_index: int | None = None
    held_margin_m: float = 0.008
    drop_opening_m: float = 0.015
    target_shift_m: float = 0.06


class DisturbanceMonitor:
    """Detect faults from sensor observations and the command that produced each one.

    Supply a calibrated wiring watcher for residual-based monitoring. Without a
    calibration, repeated motion opposite a command still signals a motor fault.
    """

    def __init__(
        self,
        config: MonitorConfig | None = None,
        *,
        wiring_watcher: OnlineWiringWatcher | None = None,
    ) -> None:
        self.config = MonitorConfig() if config is None else config
        self.wiring_watcher = wiring_watcher
        self._table_baseline_normal: np.ndarray | None = None
        self._table_baseline_z_m: float | None = None
        self._target_xy: np.ndarray | None = None
        self._step = 0
        self._phase = "idle"
        self._prev_q: np.ndarray | None = None
        self._carry_ref_width: float | None = None
        self._carry_ref_effort: float | None = None
        self._free_effort_baseline: float = 0.0
        self._streaks: dict[str, tuple[int, int]] = {}
        self._last_emitted_step: dict[str, int] = {}

    def observe_free_effort(self, obs: RobotObservation) -> None:
        """Record steady-state gravity torque during unmonitored free-space motion."""
        if obs.effort is None:
            return
        arm_idx, _ = self._resolve_channels(obs)
        effort = float(np.max(np.abs(obs.effort[arm_idx]), initial=0.0))
        if effort > 0.0:
            self._free_effort_baseline = max(self._free_effort_baseline, effort)

    def reset(self) -> None:
        """Clear transient histories, retaining the table baseline and actuator map."""
        self._step = 0
        self._phase = "idle"
        self._target_xy = None
        self.acknowledge()

    def set_target_baseline(self, xy: np.ndarray | None) -> None:
        """Arm a one-shot motion alarm for the current approach."""
        self._target_xy = None if xy is None else np.array(xy, dtype=float).reshape(2)
        self.acknowledge("target_moved")

    def set_table_baseline(self, table_normal: np.ndarray, table_z_m: float) -> None:
        """Record the calibrated table plane normal and height."""
        self._table_baseline_normal = normalize(np.asarray(table_normal, dtype=np.float64).reshape(3))
        self._table_baseline_z_m = float(table_z_m)
        self.acknowledge("camera_bump")

    def acknowledge(self, kind: str | None = None) -> None:
        """Reset the indicated detector after local recovery."""
        if kind == "stall":
            kind = "obstruction"
        if kind is None or kind in ("drop", "slip"):
            self._carry_ref_width = None
            self._carry_ref_effort = None
            for name in ("drop", "slip"):
                self._streaks.pop(name, None)
                self._last_emitted_step.pop(name, None)
        if kind is None or kind == "motor_fault":
            self._prev_q = None
            if self.wiring_watcher is not None:
                self.wiring_watcher.reset()
        if kind is None:
            self._streaks.clear()
            self._last_emitted_step.clear()
        else:
            self._streaks.pop(kind, None)
            self._last_emitted_step.pop(kind, None)

    def _detect(
        self,
        kind: str,
        active: bool,
        ticks: int,
        timestamp_ns: int,
        severity: float,
        detail: dict[str, Any],
        *,
        step: int | None = None,
    ) -> DisturbanceEvent | None:
        """Preserve first evidence through debounce, using actual sensor timestamps."""
        if not active:
            self._streaks.pop(kind, None)
            return None
        step = self._step if step is None else step
        count, onset = self._streaks.get(kind, (0, int(timestamp_ns)))
        self._streaks[kind] = (count + 1, onset)
        previous = self._last_emitted_step.get(kind)
        if count + 1 < ticks or (
            previous is not None and step - previous < self.config.cooldown_ticks
        ):
            return None
        self._last_emitted_step[kind] = step
        return DisturbanceEvent(
            kind=kind,
            severity=float(min(1.0, severity)),
            step=step,
            timestamp_ns=int(timestamp_ns),
            detail={"onset_timestamp_ns": onset, "consecutive_ticks": count + 1, **detail},
        )

    def _resolve_channels(self, obs: RobotObservation) -> tuple[np.ndarray, int | None]:
        n = len(obs.q)
        grip_idx = self.config.gripper_index
        if grip_idx is None and obs.gripper_width_m is not None and obs.gripper_width_m.size and n >= 2:
            if abs(float(obs.q[-1]) - float(obs.gripper_width_m[0])) < 1e-4:
                grip_idx = n - 1
        arm_idx = np.arange(n)
        if grip_idx is not None:
            arm_idx = arm_idx[arm_idx != grip_idx]
        return arm_idx[:self.config.arm_dof], grip_idx

    def check_camera_bump(
        self,
        table_normal: np.ndarray,
        table_z_m: float,
        *,
        step: int | None = None,
        timestamp_ns: int = 0,
    ) -> DisturbanceEvent | None:
        """Compare a newly observed table plane against the calibrated baseline."""
        if step is None:
            self._step += 1
            step = self._step
        normal = normalize(np.asarray(table_normal, dtype=np.float64).reshape(3))
        z_val = float(table_z_m)
        if self._table_baseline_normal is None or self._table_baseline_z_m is None:
            self.set_table_baseline(normal, z_val)
            return None

        dot = float(np.clip(np.dot(self._table_baseline_normal, normal), -1.0, 1.0))
        angle_deg = math.degrees(math.acos(dot))
        dz = abs(z_val - self._table_baseline_z_m)
        cfg = self.config
        return self._detect(
            "camera_bump",
            angle_deg > cfg.camera_bump_deg + 1e-12 or dz > cfg.camera_bump_dz_m + 1e-12,
            cfg.camera_bump_debounce_ticks,
            timestamp_ns,
            max(angle_deg / max(3 * cfg.camera_bump_deg, 1.0), dz / max(3 * cfg.camera_bump_dz_m, 1e-3)),
            {
                "angle_deg": round(angle_deg, 3),
                "dz_m": round(dz, 5),
                "baseline_z_m": round(self._table_baseline_z_m, 5),
                "observed_z_m": round(z_val, 5),
            },
            step=step,
        )

    def _check_motor(
        self, obs: RobotObservation, q_cmd: np.ndarray | None, arm_idx: np.ndarray
    ) -> DisturbanceEvent | None:
        if q_cmd is None or self._prev_q is None or not arm_idx.size:
            self._streaks.pop("motor_fault", None)
            return None
        cfg = self.config
        if self.wiring_watcher is not None:
            # Some calibrations include the jaw. Preserve that map's channel order.
            n = len(self.wiring_watcher.actuator_map.permutation)
            idx = np.arange(len(obs.q)) if n == len(obs.q) else arm_idx
            alarm = self.wiring_watcher.check(
                q_cmd[idx] - self._prev_q[idx],
                obs.q[idx] - self._prev_q[idx],
                step=self._step,
                timestamp_ns=obs.timestamp_ns,
            )
            # The calibrated watcher already applies its own residual debounce.
            return self._detect(
                "motor_fault", alarm is not None, 1, obs.timestamp_ns,
                alarm.severity if alarm is not None else 0.0,
                {"cause": "wiring_residual", **alarm.detail} if alarm is not None else {},
            )

        cmd = q_cmd[arm_idx] - self._prev_q[arm_idx]
        measured = obs.q[arm_idx] - self._prev_q[arm_idx]
        cmd_norm = float(np.linalg.norm(cmd))
        obs_norm = float(np.linalg.norm(measured))
        if cmd_norm < cfg.motor_min_cmd_delta or obs_norm < cfg.motor_min_obs_delta:
            self._streaks.pop("motor_fault", None)
            return None
        cosine = float(np.dot(cmd, measured) / (cmd_norm * obs_norm))
        inverted = (np.abs(cmd) > 0.02) & (np.abs(measured) > 0.003) & (cmd * measured < 0)
        return self._detect(
            "motor_fault", cosine < cfg.motor_neg_cos_thresh,
            cfg.motor_fault_debounce_ticks, obs.timestamp_ns, max(0.2, -cosine),
            {"cosine": round(cosine, 4), "inverted_joints": arm_idx[inverted].tolist()},
        )

    def _check_grip(
        self,
        obs: RobotObservation,
        q_cmd: np.ndarray | None,
        grip_idx: int | None,
        expected_width_m: float | None,
    ) -> DisturbanceEvent | None:
        cfg = self.config
        width = None
        effort = None
        if grip_idx is not None and 0 <= grip_idx < len(obs.q):
            width = float(obs.q[grip_idx])
            if obs.effort is not None and grip_idx < len(obs.effort):
                effort = float(abs(obs.effort[grip_idx]))
        if obs.gripper_width_m is not None and obs.gripper_width_m.size:
            width = float(obs.gripper_width_m[0])

        if expected_width_m is not None:
            self._carry_ref_width = float(expected_width_m)
        if self._carry_ref_width is None and width is not None:
            # Allow initial commanded closing to settle before latching the grasp.
            settling = (
                q_cmd is not None and grip_idx is not None and 0 <= grip_idx < len(q_cmd)
                and self._prev_q is not None and self._prev_q[grip_idx] > width
                and cfg.min_aperture_m + cfg.drop_collapse_margin_m < q_cmd[grip_idx] < width - 0.002
            )
            if not settling and width > cfg.min_aperture_m + cfg.held_margin_m:
                self._carry_ref_width = width

        ref = self._carry_ref_width
        holding = ref is not None and ref > cfg.min_aperture_m + cfg.held_margin_m
        kind = None
        detail: dict[str, Any] = {}
        severity = 0.0
        if holding and width is not None:
            narrowing = ref - width
            if width < cfg.min_aperture_m + cfg.drop_collapse_margin_m - 1e-12:
                kind, cause = "drop", "jaw_collapse"
            elif narrowing > cfg.drop_width_drop_m + 1e-12:
                kind, cause = "drop", "jaw_narrowing"
            elif -narrowing > cfg.drop_opening_m + 1e-12:
                kind, cause = "drop", "forced_opening"
            elif (narrowing >= cfg.slip_width_jump_m - 1e-12
                  or -narrowing > cfg.drop_width_drop_m + 1e-12):
                kind, cause = "slip", "jaw_jump"
            if kind is not None:
                severity = max(0.5 if kind == "drop" else 0.0, abs(narrowing) / max(ref, 1e-3))
                detail = {"cause": cause, "width_m": round(width, 5), "ref_width_m": round(ref, 5)}

        if effort is not None and (holding or width is None):
            ref_effort = self._carry_ref_effort
            if ref_effort is None:
                if effort >= cfg.min_held_effort:
                    self._carry_ref_effort = effort
            elif effort <= cfg.effort_drop_ratio * ref_effort:
                ratio = effort / max(ref_effort, 1e-6)
                if kind is None or (kind == "slip" and ratio < 0.25):
                    kind = "drop" if ratio < 0.25 else "slip"
                    severity = 1.0 - ratio
                    detail = {"cause": "effort_drop", "effort": effort, "ref_effort": ref_effort}
            elif effort >= 0.75 * ref_effort:
                self._carry_ref_effort = 0.9 * ref_effort + 0.1 * effort

        for name in ("drop", "slip"):
            if kind != name:
                self._streaks.pop(name, None)
        if kind is None:
            return None
        return self._detect(kind, True, cfg.drop_debounce_ticks, obs.timestamp_ns, severity, detail)

    def _check_obstruction(
        self, obs: RobotObservation, q_cmd: np.ndarray | None, arm_idx: np.ndarray
    ) -> DisturbanceEvent | None:
        cfg = self.config
        error = 0.0
        if q_cmd is not None:
            error = float(np.max(np.abs(q_cmd[arm_idx] - obs.q[arm_idx]), initial=0.0))
        effort = 0.0
        if obs.effort is not None:
            effort = float(np.max(np.abs(obs.effort[arm_idx]), initial=0.0))
        if error < 0.08 and self._phase in ("idle", "approach") and effort > 0.0:
            # Track steady-state gravity torque on heavy industrial arms without
            # letting a high-error collision raise the baseline.
            self._free_effort_baseline = max(self._free_effort_baseline, effort)
        threshold = cfg.effort_spike_threshold
        if self._free_effort_baseline > 0.78 * threshold:
            threshold = 2.2 * self._free_effort_baseline
        spike = effort > threshold
        # Reversed actuation also produces a tracking error. Let its dedicated
        # detector debounce that signature without reporting a blockage first.
        blocked = error > cfg.stall_error_rad and "motor_fault" not in self._streaks
        return self._detect(
            "obstruction", spike or blocked,
            1 if spike else cfg.stall_debounce_ticks, obs.timestamp_ns,
            1.0 if spike else error / max(cfg.stall_error_rad * 3.0, 0.1),
            {
                "cause": "effort_spike" if spike else "tracking_error",
                "pos_err_rad": round(error, 4),
                "vel_norm": round(float(np.linalg.norm(obs.dq[arm_idx])), 4),
                "effort_peak": round(effort, 4),
                "effort_spike": spike,
            },
        )

    def update_all(
        self,
        obs: RobotObservation,
        *,
        last_action: np.ndarray | None = None,
        action_mode: str = "joint_pos",
        phase: str = "idle",
        scene: SceneSnapshot | None = None,
        table_normal: np.ndarray | None = None,
        table_z_m: float | None = None,
        expected_width_m: float | None = None,
        target_xy: np.ndarray | None = None,
    ) -> list[DisturbanceEvent]:
        """Evaluate all detectors for one observation, in priority order."""
        self._step += 1
        events: list[DisturbanceEvent | None] = []
        if phase != self._phase:
            self._phase = phase
            self.acknowledge("drop")

        arm_idx, grip_idx = self._resolve_channels(obs)
        q_cmd = None
        if last_action is not None:
            act = np.asarray(last_action, dtype=np.float64).reshape(-1)
            if act.size == obs.q.size:
                base = self._prev_q if self._prev_q is not None else obs.q
                q_cmd = base + act if action_mode == "joint_delta" else act

        if scene is not None:
            table_normal, table_z_m = scene.table_normal, scene.table_z_m
        if table_normal is not None and table_z_m is not None:
            events.append(self.check_camera_bump(
                table_normal, table_z_m, step=self._step, timestamp_ns=obs.timestamp_ns
            ))
        events.append(self._check_motor(obs, q_cmd, arm_idx))
        if any(event is not None and event.kind == "camera_bump" for event in events):
            self._target_xy = None
        elif phase == "approach" and self._target_xy is not None and target_xy is not None:
            shift = float(np.linalg.norm(np.asarray(target_xy).reshape(2) - self._target_xy))
            # A changed camera frame invalidates a position comparison.
            if shift > self.config.target_shift_m and not any(events):
                events.append(self._detect("target_moved", True, 1, obs.timestamp_ns,
                                           0.8, {"xy_shift_m": shift}))
                self._target_xy = None
        if phase == "carry":
            events.append(self._check_grip(obs, q_cmd, grip_idx, expected_width_m))
        if phase in ("approach", "carry", "place"):
            events.append(self._check_obstruction(obs, q_cmd, arm_idx))
        else:
            self._streaks.pop("obstruction", None)

        self._prev_q = obs.q.copy()
        return [event for event in events if event is not None]

    def update(
        self,
        obs: RobotObservation,
        *,
        last_action: np.ndarray | None = None,
        action_mode: str = "joint_pos",
        phase: str = "idle",
        scene: SceneSnapshot | None = None,
        table_normal: np.ndarray | None = None,
        table_z_m: float | None = None,
        expected_width_m: float | None = None,
        target_xy: np.ndarray | None = None,
    ) -> DisturbanceEvent | None:
        """Return the highest-priority disturbance, if any."""
        events = self.update_all(
            obs,
            last_action=last_action,
            action_mode=action_mode,
            phase=phase,
            scene=scene,
            table_normal=table_normal,
            table_z_m=table_z_m,
            expected_width_m=expected_width_m,
            target_xy=target_xy,
        )
        return events[0] if events else None
