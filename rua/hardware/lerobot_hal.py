"""Drop-in LeRobot RobotHAL bridge automatically wrapped with SafetyWatchdog.

Wraps any LeRobot-compatible robot object implementing ``connect()``,
``get_observation()``, ``send_action()``, and ``disconnect()``, together with
optional camera calibration metadata. All ``lerobot`` imports are strictly lazy.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from threading import Lock
import time
from typing import Any

import numpy as np

from rua.hal.contract import CameraFrame, RobotCapabilities, RobotObservation, _array
from rua.hardware.safety import SafetyLimits, SafetyWatchdog


@dataclass(frozen=True)
class CameraMeta:
    """Optional calibration and key-mapping metadata for a LeRobot camera."""

    name: str
    intrinsics: np.ndarray | None = None
    extrinsics: np.ndarray | None = None
    frame: str = "world"
    depth_scale: float = 0.001
    rgb_key: str | None = None
    depth_key: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("CameraMeta.name must be a nonempty string")
        if self.frame not in ("world", "wrist"):
            raise ValueError("CameraMeta.frame must be 'world' or 'wrist'")
        if self.intrinsics is not None:
            K = np.asarray(self.intrinsics, dtype=np.float64).reshape(3, 3)
            object.__setattr__(self, "intrinsics", K.copy())
        if self.extrinsics is not None:
            T = np.asarray(self.extrinsics, dtype=np.float64).reshape(4, 4)
            object.__setattr__(self, "extrinsics", T.copy())
        if not math.isfinite(self.depth_scale) or self.depth_scale <= 0.0:
            raise ValueError("CameraMeta.depth_scale must be positive")


def _convert_rgb(raw: Any) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.ndim != 3 or arr.shape[-1] < 3:
        raise ValueError(f"Expected (H, W, 3+) RGB image, got shape {arr.shape}")
    rgb = arr[..., :3]
    if rgb.dtype == np.uint8:
        return rgb.copy()
    if rgb.dtype.kind == "f":
        scale = 255.0 if float(np.nanmax(rgb)) <= 1.0 + 1e-6 else 1.0
        return np.clip(np.rint(rgb * scale), 0.0, 255.0).astype(np.uint8)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _convert_depth(raw: Any, depth_scale: float) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D depth array, got shape {arr.shape}")
    if arr.dtype.kind in ("i", "u"):
        depth_m = arr.astype(np.float32) * np.float32(depth_scale)
    else:
        depth_m = arr.astype(np.float32, copy=False)
    valid = np.isfinite(depth_m) & (depth_m > 0.0)
    return np.where(valid, depth_m, np.float32(0.0)).astype(np.float32)


class _RawLeRobotHAL:
    """Internal unwrapped LeRobot RobotHAL driver."""

    def __init__(
        self,
        robot: Any | None = None,
        *,
        robot_config: Any | None = None,
        joint_names: Sequence[str] | None = None,
        camera_meta: Sequence[CameraMeta] | Mapping[str, CameraMeta] | None = None,
        control_hz: float = 20.0,
        action_key_suffix: str = ".pos",
        action_format: str = "dict",  # "dict" | "array"
        deg_to_rad: bool = False,
        gripper_index: int | None = None,
        gripper_scale: float = 1.0,
        gripper_offset: float = 0.0,
        dof_hint: int | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        if robot is None and robot_config is None:
            raise ValueError("Provide either a LeRobot-compatible `robot` or `robot_config`")
        if control_hz <= 0.0 or not math.isfinite(control_hz):
            raise ValueError("control_hz must be positive")
        if action_format not in ("dict", "array"):
            raise ValueError("action_format must be 'dict' or 'array'")

        self._robot = robot
        self._robot_config = robot_config
        self._joint_names: tuple[str, ...] | None = (
            tuple(joint_names) if joint_names is not None else None
        )
        self._control_hz = float(control_hz)
        self._action_key_suffix = action_key_suffix
        self._action_format = action_format
        self._deg_to_rad = bool(deg_to_rad)
        self._gripper_index = gripper_index
        self._gripper_scale = float(gripper_scale)
        self._gripper_offset = float(gripper_offset)
        self._clock_ns = clock_ns

        self._camera_meta: dict[str, CameraMeta] = {}
        if isinstance(camera_meta, Mapping):
            for k, v in camera_meta.items():
                self._camera_meta[str(k)] = v
        elif camera_meta is not None:
            for meta in camera_meta:
                self._camera_meta[meta.name] = meta

        self._lock = Lock()
        self._connected = False
        self._closed = False
        self._prev_q: np.ndarray | None = None
        self._prev_ns: int | None = None

        inferred_dof = (
            len(self._joint_names)
            if self._joint_names is not None
            else (int(dof_hint) if dof_hint is not None else 6)
        )
        has_depth = any(m.depth_key is not None for m in self._camera_meta.values())
        self.capabilities = RobotCapabilities(
            dof=max(1, inferred_dof),
            arms=1,
            action_modes=("joint_pos", "joint_delta"),
            has_depth=has_depth,
            has_effort=False,
            has_tactile=False,
            live_physics=True,
            gripper_width_index=(
                gripper_index
                if (gripper_index is not None and 0 <= gripper_index < inferred_dof)
                else None
            ),
        )

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("LeRobotHAL is closed")

    def _ensure_connected(self) -> Any:
        if self._robot is None:
            try:
                from lerobot.robots import make_robot_from_config  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "Creating a robot from robot_config requires the optional 'lerobot' package."
                ) from exc
            self._robot = make_robot_from_config(self._robot_config)
        if not self._connected:
            if not getattr(self._robot, "is_connected", False):
                self._robot.connect()
            self._connected = True
        return self._robot

    def _discover_joint_names(self, raw_obs: Mapping[str, Any]) -> tuple[str, ...]:
        if self._joint_names is not None:
            return self._joint_names
        pos_keys = [
            k[: -len(self._action_key_suffix)]
            for k in raw_obs.keys()
            if isinstance(k, str) and self._action_key_suffix and k.endswith(self._action_key_suffix)
        ]
        if pos_keys:
            self._joint_names = tuple(pos_keys)
            return self._joint_names
        return ()

    def _parse_observation(self, raw_obs: Mapping[str, Any], now_ns: int) -> RobotObservation:
        names = self._discover_joint_names(raw_obs)
        scale = math.pi / 180.0 if self._deg_to_rad else 1.0

        if names and all(f"{n}{self._action_key_suffix}" in raw_obs for n in names):
            q = np.array(
                [float(raw_obs[f"{n}{self._action_key_suffix}"]) * scale for n in names],
                dtype=np.float64,
            )
            vel_vals = [raw_obs.get(f"{n}.vel") for n in names]
            if all(v is not None for v in vel_vals):
                dq = np.array([float(v) * scale for v in vel_vals], dtype=np.float64)
            else:
                dq = self._estimate_dq(q, now_ns)
            eff_vals = None
            for suffix in (".effort", ".current", ".load"):
                cand = [raw_obs.get(f"{n}{suffix}") for n in names]
                if all(v is not None for v in cand):
                    eff_vals = np.array([float(v) for v in cand], dtype=np.float64)
                    break
            effort = eff_vals
        else:
            q_raw = None
            for key in ("q", "joint_pos", "observation.state", "state"):
                if key in raw_obs and raw_obs[key] is not None:
                    q_raw = np.asarray(raw_obs[key], dtype=np.float64).reshape(-1) * scale
                    break
            if q_raw is None:
                raise KeyError(
                    "LeRobot observation must provide '*.pos' keys or a state vector ('q'/'observation.state')"
                )
            q = q_raw
            dq_raw = None
            for key in ("dq", "joint_vel", "observation.velocity"):
                if key in raw_obs and raw_obs[key] is not None:
                    dq_raw = np.asarray(raw_obs[key], dtype=np.float64).reshape(-1) * scale
                    break
            dq = dq_raw if (dq_raw is not None and dq_raw.shape == q.shape) else self._estimate_dq(q, now_ns)
            effort = None
            for key in ("effort", "torque", "current"):
                if key in raw_obs and raw_obs[key] is not None:
                    cand = np.asarray(raw_obs[key], dtype=np.float64).reshape(-1)
                    if cand.shape == q.shape:
                        effort = cand
                        break

        self._prev_q = q.copy()
        self._prev_ns = now_ns

        # Resolve gripper width if configured or named 'gripper'.
        g_idx = self._gripper_index
        if g_idx is None and names:
            for i, name in enumerate(names):
                if "grip" in name.lower() or "jaw" in name.lower():
                    g_idx = i
                    break
        gripper_width: np.ndarray | None = None
        if g_idx is not None:
            resolved_idx = g_idx if g_idx >= 0 else (q.size + g_idx)
            if 0 <= resolved_idx < q.size:
                width = max(0.0, float(q[resolved_idx]) * self._gripper_scale + self._gripper_offset)
                gripper_width = np.array([width], dtype=np.float64)
                g_idx = resolved_idx
            else:
                g_idx = None

        cameras = self._extract_cameras(raw_obs, now_ns)
        has_depth = any(c.depth_m is not None for c in cameras)
        self.capabilities = RobotCapabilities(
            dof=int(q.size),
            arms=1,
            action_modes=("joint_pos", "joint_delta"),
            has_depth=has_depth,
            has_effort=effort is not None,
            has_tactile=False,
            live_physics=True,
            gripper_width_index=g_idx,
        )

        return RobotObservation(
            timestamp_ns=now_ns,
            q=q,
            dq=dq,
            effort=effort,
            gripper_width_m=gripper_width,
            tactile=None,
            cameras=cameras,
            control_hz=self._control_hz,
        )

    def _estimate_dq(self, q: np.ndarray, now_ns: int) -> np.ndarray:
        if self._prev_q is None or self._prev_ns is None or self._prev_q.shape != q.shape:
            return np.zeros_like(q)
        dt = (now_ns - self._prev_ns) * 1e-9
        if dt <= 1e-9:
            return np.zeros_like(q)
        return (q - self._prev_q) / dt

    def _extract_cameras(
        self, raw_obs: Mapping[str, Any], now_ns: int
    ) -> tuple[CameraFrame, ...]:
        frames: list[CameraFrame] = []
        handled_keys: set[str] = set()

        # 1. Explicit CameraMeta entries first.
        for cam_name, meta in self._camera_meta.items():
            rgb_val = None
            rgb_candidates = (
                [meta.rgb_key]
                if meta.rgb_key
                else [cam_name, f"observation.images.{cam_name}", f"{cam_name}_rgb"]
            )
            for k in rgb_candidates:
                if k in raw_obs and raw_obs[k] is not None:
                    rgb_val = raw_obs[k]
                    handled_keys.add(k)
                    break

            depth_val = None
            depth_candidates = (
                [meta.depth_key]
                if meta.depth_key
                else [
                    f"{cam_name}_depth",
                    f"{cam_name}.depth",
                    f"depth_{cam_name}",
                    f"observation.depths.{cam_name}",
                ]
            )
            for k in depth_candidates:
                if k in raw_obs and raw_obs[k] is not None:
                    depth_val = raw_obs[k]
                    handled_keys.add(k)
                    break

            if rgb_val is None and depth_val is None:
                continue
            frames.append(
                CameraFrame(
                    name=cam_name,
                    rgb=_convert_rgb(rgb_val) if rgb_val is not None else None,
                    depth_m=_convert_depth(depth_val, meta.depth_scale) if depth_val is not None else None,
                    intrinsics=meta.intrinsics,
                    extrinsics=meta.extrinsics,
                    frame=meta.frame,
                    timestamp_ns=now_ns,
                )
            )

        # 2. Auto-discover any remaining 3D RGB image entries in raw_obs.
        existing_names = {f.name for f in frames}
        for key, val in raw_obs.items():
            if not isinstance(key, str) or key in handled_keys or val is None:
                continue
            if isinstance(val, np.ndarray) and val.ndim == 3 and val.shape[-1] in (3, 4):
                cam_name = key.removeprefix("observation.images.")
                if cam_name in existing_names:
                    continue
                depth_val = None
                for dk in (f"{cam_name}_depth", f"{cam_name}.depth", f"depth_{cam_name}"):
                    if dk in raw_obs and raw_obs[dk] is not None:
                        depth_val = raw_obs[dk]
                        break
                frames.append(
                    CameraFrame(
                        name=cam_name,
                        rgb=_convert_rgb(val),
                        depth_m=_convert_depth(depth_val, 0.001) if depth_val is not None else None,
                        intrinsics=None,
                        extrinsics=None,
                        frame="world",
                        timestamp_ns=now_ns,
                    )
                )
                existing_names.add(cam_name)

        return tuple(frames)

    def _format_action(self, target_q: np.ndarray) -> Any:
        scale = 180.0 / math.pi if self._deg_to_rad else 1.0
        scaled = target_q * scale
        if self._action_format == "array" or not self._joint_names:
            return scaled.astype(np.float64)
        return {
            f"{name}{self._action_key_suffix}": float(val)
            for name, val in zip(self._joint_names, scaled)
        }

    def reset(self, *, seed: int | None = None) -> RobotObservation:
        del seed
        with self._lock:
            self._check_open()
            robot = self._ensure_connected()
            self._prev_q = None
            self._prev_ns = None
            now_ns = int(self._clock_ns())
            return self._parse_observation(robot.get_observation(), now_ns)

    def observe(self) -> RobotObservation:
        with self._lock:
            self._check_open()
            robot = self._ensure_connected()
            now_ns = int(self._clock_ns())
            return self._parse_observation(robot.get_observation(), now_ns)

    def step(self, action: np.ndarray, *, mode: str = "joint_pos") -> RobotObservation:
        with self._lock:
            self._check_open()
            if mode not in self.capabilities.action_modes:
                raise ValueError(f"Unsupported action mode {mode!r}")
            robot = self._ensure_connected()
            cmd = _array("action", action, shape=(self.capabilities.dof,)).astype(
                np.float64, copy=False
            )
            if mode == "joint_delta":
                if self._prev_q is None:
                    cur = self._parse_observation(robot.get_observation(), int(self._clock_ns()))
                    base_q = cur.q
                else:
                    base_q = self._prev_q
                target_q = base_q + cmd
            else:
                target_q = cmd

            robot.send_action(self._format_action(target_q))
            now_ns = int(self._clock_ns())
            return self._parse_observation(robot.get_observation(), now_ns)

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                if self._robot is not None and self._connected:
                    self._robot.disconnect()
                    self._connected = False
                self._closed = True


class LeRobotHAL(SafetyWatchdog):
    """Drop-in LeRobot RobotHAL bridge automatically guarded by SafetyWatchdog."""

    def __init__(
        self,
        robot: Any | None = None,
        *,
        robot_config: Any | None = None,
        joint_names: Sequence[str] | None = None,
        camera_meta: Sequence[CameraMeta] | Mapping[str, CameraMeta] | None = None,
        safety_limits: SafetyLimits | None = None,
        fk_fn: Callable[[np.ndarray], Any] | None = None,
        control_hz: float = 20.0,
        action_key_suffix: str = ".pos",
        action_format: str = "dict",
        deg_to_rad: bool = False,
        gripper_index: int | None = None,
        gripper_scale: float = 1.0,
        gripper_offset: float = 0.0,
        dof_hint: int | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        raw = _RawLeRobotHAL(
            robot=robot,
            robot_config=robot_config,
            joint_names=joint_names,
            camera_meta=camera_meta,
            control_hz=control_hz,
            action_key_suffix=action_key_suffix,
            action_format=action_format,
            deg_to_rad=deg_to_rad,
            gripper_index=gripper_index,
            gripper_scale=gripper_scale,
            gripper_offset=gripper_offset,
            dof_hint=dof_hint,
            clock_ns=clock_ns,
        )
        super().__init__(
            raw,
            limits=safety_limits if safety_limits is not None else SafetyLimits(),
            fk_fn=fk_fn,
            clock_ns=clock_ns,
            control_hz=control_hz,
        )
