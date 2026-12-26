"""Sensor-only snapshot types shared by robot and simulator drivers."""

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Protocol, runtime_checkable

import numpy as np


def _integer(name: str, value: int, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _number(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _array(name, value, *, shape=None, ndim=None, dtype=None):
    a = np.asarray(value)
    if not a.size or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real numbers")
    if dtype is not None and a.dtype != dtype:
        raise ValueError(f"{name} must have dtype {np.dtype(dtype)}")
    if shape is not None and a.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    # An immutable bytes owner prevents write access through aliases and setflags.
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True, slots=True, eq=False)
class CameraFrame:
    """Synchronized RGB and/or depth. Zero depth denotes a missing return.

    Extrinsics map camera coordinates to world or wrist coordinates.
    A zero timestamp indicates an unspecified acquisition time.
    """

    name: str
    rgb: np.ndarray | None
    depth_m: np.ndarray | None
    intrinsics: np.ndarray | None
    extrinsics: np.ndarray | None
    frame: str = "world"
    timestamp_ns: int = 0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Camera name must be a nonempty string")
        if self.frame not in ("world", "wrist"):
            raise ValueError("frame must be world or wrist")
        object.__setattr__(
            self, "timestamp_ns", _integer("timestamp_ns", self.timestamp_ns)
        )
        if self.rgb is None and self.depth_m is None:
            raise ValueError("A camera frame needs RGB or depth")
        if self.rgb is not None:
            rgb = _array("rgb", self.rgb, ndim=3, dtype=np.uint8)
            if rgb.shape[-1] != 3:
                raise ValueError("rgb must have three channels")
            object.__setattr__(self, "rgb", rgb)
        if self.depth_m is not None:
            depth = _array("depth_m", self.depth_m, ndim=2, dtype=np.float32)
            if np.any(depth < 0):
                raise ValueError("depth_m cannot be negative")
            if self.rgb is not None and self.rgb.shape[:2] != depth.shape:
                raise ValueError("RGB and depth resolutions must match")
            object.__setattr__(self, "depth_m", depth)
        for name, shape in (("intrinsics", (3, 3)), ("extrinsics", (4, 4))):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _array(name, value, shape=shape))


@dataclass(frozen=True, slots=True, eq=False)
class RobotObservation:
    """An immutable sensor snapshot in the HAL's monotonic clock domain."""

    timestamp_ns: int
    q: np.ndarray
    dq: np.ndarray
    effort: np.ndarray | None = None
    gripper_width_m: np.ndarray | None = None
    tactile: np.ndarray | None = None
    cameras: tuple[CameraFrame, ...] = ()
    control_hz: float = 20.0

    def __post_init__(self):
        object.__setattr__(
            self, "timestamp_ns", _integer("timestamp_ns", self.timestamp_ns)
        )
        hz = _number("control_hz", self.control_hz)
        if hz <= 0:
            raise ValueError("control_hz must be positive")
        object.__setattr__(self, "control_hz", hz)
        object.__setattr__(self, "q", _array("q", self.q, ndim=1))
        object.__setattr__(self, "dq", _array("dq", self.dq, shape=self.q.shape))
        if self.effort is not None:
            object.__setattr__(
                self, "effort", _array("effort", self.effort, shape=self.q.shape)
            )
        if self.gripper_width_m is not None:
            widths = _array("gripper_width_m", self.gripper_width_m, ndim=1)
            if np.any(widths < 0):
                raise ValueError("gripper_width_m cannot be negative")
            object.__setattr__(self, "gripper_width_m", widths)
        if self.tactile is not None:
            object.__setattr__(self, "tactile", _array("tactile", self.tactile))
        cameras = tuple(self.cameras)
        if any(type(camera) is not CameraFrame for camera in cameras):
            raise TypeError("cameras must contain CameraFrame instances")
        if any(camera.timestamp_ns > self.timestamp_ns for camera in cameras):
            raise ValueError("Camera timestamp exceeds observation timestamp")
        if len({camera.name for camera in cameras}) != len(cameras):
            raise ValueError("Camera names must be unique")
        object.__setattr__(self, "cameras", cameras)


@dataclass(frozen=True, slots=True)
class RobotCapabilities:
    dof: int
    arms: int
    action_modes: tuple[str, ...]
    has_depth: bool
    has_effort: bool
    has_tactile: bool
    live_physics: bool = True
    gripper_width_index: int | None = None

    def __post_init__(self):
        for name in ("dof", "arms"):
            object.__setattr__(self, name, _integer(name, getattr(self, name), 1))
        if self.gripper_width_index is not None:
            index = _integer("gripper_width_index", self.gripper_width_index)
            if index >= self.dof:
                raise ValueError("gripper_width_index must identify a joint")
            object.__setattr__(self, "gripper_width_index", index)
        if isinstance(self.action_modes, str):
            raise ValueError("action_modes must be a sequence of names")
        modes = tuple(self.action_modes)
        if not modes or any(not isinstance(k, str) or not k.strip() for k in modes):
            raise ValueError("action_modes must contain nonempty names")
        if len(set(modes)) != len(modes):
            raise ValueError("Duplicate action mode")
        object.__setattr__(self, "action_modes", modes)
        for name in ("has_depth", "has_effort", "has_tactile", "live_physics"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")


@runtime_checkable
class RobotHAL(Protocol):
    capabilities: RobotCapabilities

    def reset(self, *, seed: int | None = None) -> RobotObservation: ...

    def observe(self) -> RobotObservation: ...

    def step(
        self, action: np.ndarray, *, mode: str = "joint_pos"
    ) -> RobotObservation: ...

    def close(self) -> None: ...
