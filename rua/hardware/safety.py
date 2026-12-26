"""Transparent RobotHAL safety watchdog enforcing physical limits and soft E-stop.

Wraps any RobotHAL instance and enforces:
  - Hard joint position bounds (q_min, q_max)
  - Per-tick joint velocity clamping (max_joint_vel_rad_s)
  - Joint acceleration clamping (max_joint_accel_rad_s2)
  - Torque/effort saturation soft E-stop (max_effort)
  - Cartesian workspace geofence via optional FK callable (workspace_min/max)
  - Command heartbeat timeout soft E-stop (heartbeat_timeout_s)
  - Graceful smooth ramp-to-park teardown via park_and_close()
  - Full structured safety event audit log (watchdog.trips)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
from threading import Lock
import time
from typing import Any

import numpy as np

from rua.hal.contract import RobotCapabilities, RobotHAL, RobotObservation, _array


def _to_optional_vec(
    name: str, value: float | Sequence[float] | np.ndarray | None
) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a scalar or non-empty 1D array")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain finite numbers")
    return arr.copy()


def _broadcast_limit(arr: np.ndarray | None, dof: int, name: str) -> np.ndarray | None:
    if arr is None:
        return None
    if arr.size == 1:
        return np.full(dof, float(arr[0]), dtype=np.float64)
    if arr.size != dof:
        raise ValueError(f"{name} has length {arr.size}, expected scalar or {dof}")
    return arr


@dataclass(frozen=True)
class SafetyTrip:
    """Immutable audit record of a safety clamp, block, or E-stop event."""

    kind: str
    timestamp_ns: int
    severity: str  # "clamp" | "block" | "estop" | "info"
    message: str
    values: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SafetyLimits:
    """Hardware safety envelope enforced by SafetyWatchdog."""

    q_min: np.ndarray | Sequence[float] | float | None = None
    q_max: np.ndarray | Sequence[float] | float | None = None
    max_joint_vel_rad_s: float | Sequence[float] | np.ndarray | None = 1.5
    max_joint_accel_rad_s2: float | Sequence[float] | np.ndarray | None = 6.0
    max_effort: float | Sequence[float] | np.ndarray | None = None
    workspace_min: Sequence[float] | np.ndarray | None = None
    workspace_max: Sequence[float] | np.ndarray | None = None
    heartbeat_timeout_s: float | None = 0.5
    estop_on_effort: bool = True
    estop_on_geofence: bool = False
    record_clamps: bool = True

    def __post_init__(self) -> None:
        q_min = _to_optional_vec("q_min", self.q_min)
        q_max = _to_optional_vec("q_max", self.q_max)
        if q_min is not None and q_max is not None:
            if q_min.size == q_max.size and np.any(q_min > q_max):
                raise ValueError("q_min cannot exceed q_max")
        object.__setattr__(self, "q_min", q_min)
        object.__setattr__(self, "q_max", q_max)

        for fname in ("max_joint_vel_rad_s", "max_joint_accel_rad_s2", "max_effort"):
            vec = _to_optional_vec(fname, getattr(self, fname))
            if vec is not None and np.any(vec <= 0.0):
                raise ValueError(f"{fname} must be strictly positive")
            object.__setattr__(self, fname, vec)

        ws_min = _to_optional_vec("workspace_min", self.workspace_min)
        ws_max = _to_optional_vec("workspace_max", self.workspace_max)
        if ws_min is not None and ws_min.size != 3:
            raise ValueError("workspace_min must have length 3")
        if ws_max is not None and ws_max.size != 3:
            raise ValueError("workspace_max must have length 3")
        if ws_min is not None and ws_max is not None and np.any(ws_min > ws_max):
            raise ValueError("workspace_min cannot exceed workspace_max")
        object.__setattr__(self, "workspace_min", ws_min)
        object.__setattr__(self, "workspace_max", ws_max)

        if self.heartbeat_timeout_s is not None:
            hb = float(self.heartbeat_timeout_s)
            if not math.isfinite(hb) or hb <= 0.0:
                raise ValueError("heartbeat_timeout_s must be finite and positive")
            object.__setattr__(self, "heartbeat_timeout_s", hb)


def _extract_ee_xyz(fk_result: Any) -> np.ndarray:
    """Normalize FK output (3D vector, 4x4 transform matrix, or Transform) to (3,)."""
    if hasattr(fk_result, "p"):
        return np.asarray(fk_result.p, dtype=np.float64).reshape(3)
    arr = np.asarray(fk_result, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr[:3, 3].copy()
    if arr.shape == (3,):
        return arr.copy()
    raise ValueError(f"fk_fn must return (3,), (4,4), or Transform; got shape {arr.shape}")


class SafetyWatchdog:
    """Transparent RobotHAL proxy enforcing joint, dynamic, effort, geofence, and heartbeat limits."""

    def __init__(
        self,
        hal: RobotHAL,
        limits: SafetyLimits | None = None,
        *,
        fk_fn: Callable[[np.ndarray], Any] | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        control_hz: float | None = None,
    ) -> None:
        if not isinstance(hal, RobotHAL):
            raise TypeError(f"hal must satisfy RobotHAL protocol, got {type(hal).__name__}")
        self._hal = hal
        self.limits = limits if limits is not None else SafetyLimits()
        self._fk_fn = fk_fn
        self._clock_ns = clock_ns
        if control_hz is not None and (not math.isfinite(control_hz) or control_hz <= 0.0):
            raise ValueError("control_hz must be positive")
        self._control_hz = float(control_hz) if control_hz is not None else None

        self._lock = Lock()
        self._trips: list[SafetyTrip] = []
        self._last_obs: RobotObservation | None = None
        self._last_cmd_q: np.ndarray | None = None
        self._last_cmd_vel: np.ndarray | None = None
        self._last_step_ns: int | None = None
        self._estop_latched: bool = False
        self._estop_reason: str | None = None
        self._hold_q: np.ndarray | None = None

    @property
    def capabilities(self) -> RobotCapabilities:
        return self._hal.capabilities

    @property
    def watchdog(self) -> SafetyWatchdog:
        return self

    @property
    def trips(self) -> tuple[SafetyTrip, ...]:
        """Immutable audit log of all safety clamps, blocks, and E-stop events."""
        with self._lock:
            return tuple(self._trips)

    @property
    def estop_active(self) -> bool:
        with self._lock:
            return self._estop_latched

    @property
    def estop_reason(self) -> str | None:
        with self._lock:
            return self._estop_reason

    def clear_trips(self) -> None:
        with self._lock:
            self._trips.clear()

    def _record_trip(
        self,
        kind: str,
        severity: str,
        message: str,
        timestamp_ns: int,
        values: dict[str, Any] | None = None,
    ) -> None:
        self._trips.append(
            SafetyTrip(
                kind=kind,
                timestamp_ns=int(timestamp_ns),
                severity=severity,
                message=message,
                values=dict(values) if values else {},
            )
        )

    def _latch_estop(self, reason: str, hold_q: np.ndarray) -> None:
        self._estop_latched = True
        self._estop_reason = reason
        if self._hold_q is None:
            self._hold_q = hold_q.copy()

    def estop(self, reason: str = "manual_estop") -> None:
        """Manually engage soft E-stop and hold the current robot position."""
        with self._lock:
            now = int(self._clock_ns())
            hold = (
                self._last_obs.q.copy()
                if self._last_obs is not None
                else np.zeros(self.capabilities.dof, dtype=np.float64)
            )
            self._latch_estop(reason, hold)
            self._record_trip("manual_estop", "estop", f"Soft E-stop latched: {reason}", now)

    def clear_estop(self) -> None:
        """Explicitly release soft E-stop and reset velocity/heartbeat tracking."""
        with self._lock:
            self._estop_latched = False
            self._estop_reason = None
            self._hold_q = None
            self._last_step_ns = None
            if self._last_obs is not None:
                self._last_cmd_q = self._last_obs.q.copy()
                self._last_cmd_vel = np.zeros_like(self._last_obs.q)

    def _check_effort(self, obs: RobotObservation, now_ns: int) -> bool:
        if self.limits.max_effort is None or obs.effort is None:
            return False
        max_eff = _broadcast_limit(self.limits.max_effort, obs.q.size, "max_effort")
        assert max_eff is not None
        abs_eff = np.abs(obs.effort)
        over = abs_eff > max_eff
        if np.any(over):
            joints = np.flatnonzero(over).tolist()
            self._record_trip(
                "effort_limit",
                "estop" if self.limits.estop_on_effort else "block",
                f"Effort limit exceeded on joints {joints}",
                now_ns,
                {
                    "joints": joints,
                    "effort": np.round(obs.effort[over], 5).tolist(),
                    "limit": np.round(max_eff[over], 5).tolist(),
                },
            )
            if self.limits.estop_on_effort:
                self._latch_estop("effort_limit", obs.q)
            return True
        return False

    def _check_heartbeat(self, now_ns: int, fallback_q: np.ndarray) -> bool:
        hb = self.limits.heartbeat_timeout_s
        if hb is None or self._last_step_ns is None:
            return False
        elapsed_s = (now_ns - self._last_step_ns) * 1e-9
        if elapsed_s > hb:
            if not (self._estop_latched and self._estop_reason == "heartbeat_timeout"):
                self._record_trip(
                    "heartbeat_timeout",
                    "estop",
                    f"Command heartbeat expired ({elapsed_s:.4f}s > {hb:.4f}s)",
                    now_ns,
                    {"elapsed_s": elapsed_s, "timeout_s": hb},
                )
            self._latch_estop("heartbeat_timeout", fallback_q)
            return True
        return False

    def _hold_step_unlocked(self, now_ns: int) -> RobotObservation:
        dof = self.capabilities.dof
        hold_q = (
            self._hold_q.copy()
            if self._hold_q is not None
            else (
                self._last_obs.q.copy()
                if self._last_obs is not None
                else np.zeros(dof, dtype=np.float64)
            )
        )
        if "joint_pos" in self.capabilities.action_modes:
            obs = self._hal.step(hold_q, mode="joint_pos")
        elif "joint_delta" in self.capabilities.action_modes:
            obs = self._hal.step(np.zeros(dof, dtype=np.float64), mode="joint_delta")
        else:
            obs = self._hal.observe()
        self._last_obs = obs
        self._last_cmd_q = hold_q
        self._last_cmd_vel = np.zeros(dof, dtype=np.float64)
        self._last_step_ns = now_ns
        return obs

    def reset(self, *, seed: int | None = None) -> RobotObservation:
        with self._lock:
            obs = self._hal.reset(seed=seed)
            self._last_obs = obs
            self._last_cmd_q = obs.q.copy()
            self._last_cmd_vel = np.zeros_like(obs.q)
            self._last_step_ns = None
            self._estop_latched = False
            self._estop_reason = None
            self._hold_q = None
            return obs

    def observe(self) -> RobotObservation:
        with self._lock:
            now = int(self._clock_ns())
            obs = self._hal.observe()
            self._last_obs = obs
            if self._last_cmd_q is None:
                self._last_cmd_q = obs.q.copy()
                self._last_cmd_vel = np.zeros_like(obs.q)
            self._check_effort(obs, now)
            if self._check_heartbeat(now, obs.q):
                # Hold immediately if heartbeat expired while idling.
                return self._hold_step_unlocked(now)
            return obs

    def step(self, action: np.ndarray, *, mode: str = "joint_pos") -> RobotObservation:
        with self._lock:
            if mode not in self.capabilities.action_modes:
                raise ValueError(f"Unsupported action mode {mode!r}")
            dof = self.capabilities.dof
            cmd = _array("action", action, shape=(dof,)).astype(np.float64, copy=False)
            now = int(self._clock_ns())

            if self._last_obs is None:
                self._last_obs = self._hal.observe()
            last_obs = self._last_obs

            # 1. Check heartbeat staleness & current effort saturation before moving.
            self._check_heartbeat(now, last_obs.q)
            self._check_effort(last_obs, now)
            if self._estop_latched:
                return self._hold_step_unlocked(now)

            if mode not in ("joint_pos", "joint_delta"):
                obs = self._hal.step(cmd, mode=mode)
                self._last_obs = obs
                self._last_step_ns = now
                self._check_effort(obs, now)
                return obs

            prev_q = (
                self._last_cmd_q.copy()
                if self._last_cmd_q is not None
                else last_obs.q.copy()
            )
            prev_v = (
                self._last_cmd_vel.copy()
                if self._last_cmd_vel is not None
                else np.zeros(dof, dtype=np.float64)
            )
            q_des = cmd.copy() if mode == "joint_pos" else (last_obs.q + cmd)

            # 2. Hard joint position limits.
            q_min = _broadcast_limit(self.limits.q_min, dof, "q_min")
            q_max = _broadcast_limit(self.limits.q_max, dof, "q_max")
            q_bounded = q_des.copy()
            if q_min is not None:
                np.maximum(q_bounded, q_min, out=q_bounded)
            if q_max is not None:
                np.minimum(q_bounded, q_max, out=q_bounded)
            if self.limits.record_clamps and np.any(np.abs(q_bounded - q_des) > 1e-9):
                joints = np.flatnonzero(np.abs(q_bounded - q_des) > 1e-9).tolist()
                self._record_trip(
                    "position_clamped",
                    "clamp",
                    f"Joint position clamped on joints {joints}",
                    now,
                    {
                        "joints": joints,
                        "requested": np.round(q_des[joints], 5).tolist(),
                        "clamped": np.round(q_bounded[joints], 5).tolist(),
                    },
                )

            # 3. Per-tick acceleration and velocity rate limiting.
            hz = self._control_hz if self._control_hz is not None else last_obs.control_hz
            dt = 1.0 / max(float(hz), 1e-6)
            v_cmd = (q_bounded - prev_q) / dt

            max_acc = _broadcast_limit(
                self.limits.max_joint_accel_rad_s2, dof, "max_joint_accel_rad_s2"
            )
            if max_acc is not None:
                dv = v_cmd - prev_v
                max_dv = max_acc * dt
                dv_clamped = np.clip(dv, -max_dv, max_dv)
                if self.limits.record_clamps and np.any(np.abs(dv - dv_clamped) > 1e-9):
                    joints = np.flatnonzero(np.abs(dv - dv_clamped) > 1e-9).tolist()
                    self._record_trip(
                        "acceleration_clamped",
                        "clamp",
                        f"Joint acceleration clamped on joints {joints}",
                        now,
                        {"joints": joints, "dt": dt},
                    )
                v_cmd = prev_v + dv_clamped

            max_vel = _broadcast_limit(
                self.limits.max_joint_vel_rad_s, dof, "max_joint_vel_rad_s"
            )
            if max_vel is not None:
                v_clamped = np.clip(v_cmd, -max_vel, max_vel)
                if self.limits.record_clamps and np.any(np.abs(v_cmd - v_clamped) > 1e-9):
                    joints = np.flatnonzero(np.abs(v_cmd - v_clamped) > 1e-9).tolist()
                    self._record_trip(
                        "velocity_clamped",
                        "clamp",
                        f"Joint velocity clamped on joints {joints}",
                        now,
                        {
                            "joints": joints,
                            "requested_vel": np.round(v_cmd[joints], 5).tolist(),
                            "clamped_vel": np.round(v_clamped[joints], 5).tolist(),
                        },
                    )
                v_cmd = v_clamped

            q_safe = prev_q + v_cmd * dt
            if q_min is not None:
                np.maximum(q_safe, q_min, out=q_safe)
            if q_max is not None:
                np.minimum(q_safe, q_max, out=q_safe)
            v_actual = (q_safe - prev_q) / dt

            # 4. Cartesian workspace geofence check via FK callable.
            if self._fk_fn is not None and (
                self.limits.workspace_min is not None
                or self.limits.workspace_max is not None
            ):
                ee_xyz = _extract_ee_xyz(self._fk_fn(q_safe))
                violated = False
                if self.limits.workspace_min is not None and np.any(
                    ee_xyz < self.limits.workspace_min
                ):
                    violated = True
                if self.limits.workspace_max is not None and np.any(
                    ee_xyz > self.limits.workspace_max
                ):
                    violated = True
                if violated:
                    self._record_trip(
                        "geofence_violation",
                        "estop" if self.limits.estop_on_geofence else "block",
                        f"Cartesian target {np.round(ee_xyz, 4).tolist()} outside geofence",
                        now,
                        {
                            "ee_xyz": np.round(ee_xyz, 5).tolist(),
                            "workspace_min": (
                                self.limits.workspace_min.tolist()
                                if self.limits.workspace_min is not None
                                else None
                            ),
                            "workspace_max": (
                                self.limits.workspace_max.tolist()
                                if self.limits.workspace_max is not None
                                else None
                            ),
                        },
                    )
                    q_safe = prev_q.copy()
                    v_actual = np.zeros(dof, dtype=np.float64)
                    if self.limits.estop_on_geofence:
                        self._latch_estop("geofence_violation", prev_q)

            # 5. Dispatch safe command to underlying HAL.
            if mode == "joint_pos":
                obs = self._hal.step(q_safe, mode="joint_pos")
            else:
                obs = self._hal.step(q_safe - last_obs.q, mode="joint_delta")

            self._last_obs = obs
            self._last_cmd_q = q_safe.copy()
            self._last_cmd_vel = v_actual.copy()
            self._last_step_ns = now

            # 6. Post-step effort saturation check (latches E-stop for next tick).
            self._check_effort(obs, now)
            return obs

    def park_and_close(
        self,
        park_q: Sequence[float] | np.ndarray | None = None,
        *,
        steps: int = 20,
        step_sleep_s: float = 0.0,
    ) -> list[RobotObservation]:
        """Smoothly ramp joints to a safe park pose while respecting limits, then close."""
        if steps <= 0:
            raise ValueError("steps must be positive")
        history: list[RobotObservation] = []
        try:
            with self._lock:
                dof = self.capabilities.dof
                now = int(self._clock_ns())
                if self._estop_latched and self._estop_reason == "effort_limit":
                    self._record_trip(
                        "park_aborted",
                        "info",
                        "Skipped park ramp because effort E-stop is latched",
                        now,
                    )
                    return history

                # Obtain current pose cleanly without triggering heartbeat hold.
                obs = self._hal.observe()
                self._last_obs = obs
                start_q = obs.q.copy()

                q_min = _broadcast_limit(self.limits.q_min, dof, "q_min")
                q_max = _broadcast_limit(self.limits.q_max, dof, "q_max")
                if park_q is not None:
                    target_q = _array("park_q", park_q, shape=(dof,)).astype(np.float64)
                elif q_min is not None and q_max is not None:
                    target_q = 0.5 * (q_min + q_max)
                else:
                    target_q = np.zeros(dof, dtype=np.float64)
                if q_min is not None:
                    np.maximum(target_q, q_min, out=target_q)
                if q_max is not None:
                    np.minimum(target_q, q_max, out=target_q)

                hz = self._control_hz if self._control_hz is not None else obs.control_hz
                dt = 1.0 / max(float(hz), 1e-6)
                max_vel = _broadcast_limit(
                    self.limits.max_joint_vel_rad_s, dof, "max_joint_vel_rad_s"
                )

                prev_q = start_q.copy()
                for k in range(steps):
                    alpha = 0.5 * (1.0 - math.cos(math.pi * float(k + 1) / float(steps)))
                    q_wp = (1.0 - alpha) * start_q + alpha * target_q
                    if max_vel is not None:
                        max_step = max_vel * dt
                        q_wp = prev_q + np.clip(q_wp - prev_q, -max_step, max_step)
                    if q_min is not None:
                        np.maximum(q_wp, q_min, out=q_wp)
                    if q_max is not None:
                        np.minimum(q_wp, q_max, out=q_wp)

                    if "joint_pos" in self.capabilities.action_modes:
                        step_obs = self._hal.step(q_wp, mode="joint_pos")
                    else:
                        step_obs = self._hal.step(q_wp - obs.q, mode="joint_delta")
                    obs = step_obs
                    prev_q = q_wp.copy()
                    self._last_obs = obs
                    self._last_cmd_q = q_wp.copy()
                    self._last_cmd_vel = np.zeros(dof, dtype=np.float64)
                    self._last_step_ns = int(self._clock_ns())
                    history.append(obs)

                    if self._check_effort(obs, int(self._clock_ns())):
                        self._record_trip(
                            "park_aborted",
                            "estop",
                            "Aborted park ramp due to effort limit violation",
                            int(self._clock_ns()),
                        )
                        break
                    if step_sleep_s > 0.0:
                        time.sleep(step_sleep_s)
        finally:
            self.close()
        return history

    def close(self) -> None:
        with self._lock:
            self._hal.close()
