"""A small continuous-time test device with no simulator dependency."""

from collections.abc import Callable
import math
from threading import Lock
from time import monotonic_ns

import numpy as np

from .contract import (
    CameraFrame,
    RobotCapabilities,
    RobotObservation,
    _array,
    _integer,
    _number,
)


class DummyTableHAL:
    """Single-arm first-order position servos and a synthetic overhead camera.

    The final joint is jaw separation in metres (0 to 0.08). Other joints
    are angles in radians (-pi to pi). Commands are nonblocking. Between
    commands the exact continuous-time response advances even with no polling.
    The dummy models servo motion and sensor readout only, not grasp contacts.
    """

    def __init__(
        self,
        *,
        dof: int = 7,
        control_hz: float = 20.0,
        depth_noise_m: float = 0.0015,
        clock_ns: Callable[[], int] = monotonic_ns,
    ):
        dof = _integer("dof", dof, 1)
        self.control_hz = _number("control_hz", control_hz)
        self._noise = _number("depth_noise_m", depth_noise_m)
        if self.control_hz <= 0:
            raise ValueError("control_hz must be positive")
        if self._noise < 0:
            raise ValueError("depth_noise_m cannot be negative")
        self.capabilities = RobotCapabilities(
            dof=dof,
            arms=1,
            action_modes=("joint_pos", "joint_delta"),
            has_depth=True,
            has_effort=True,
            has_tactile=False,
            gripper_width_index=dof - 1,
        )
        self._lower = np.full(dof, -math.pi)
        self._upper = np.full(dof, math.pi)
        self._lower[-1], self._upper[-1] = 0.0, 0.08
        self._clock = clock_ns
        self._lock = Lock()
        self._closed = False
        self._time = 0
        self.reset()

    def _now(self) -> int:
        if self._closed:
            raise RuntimeError("DummyTableHAL is closed")
        now = _integer("clock_ns", self._clock())
        if now < self._time:
            raise ValueError("HAL clock must be monotonic")
        return now

    def reset(self, *, seed: int | None = None) -> RobotObservation:
        with self._lock:
            now = self._now()
            self._rng = np.random.default_rng(seed)
            self._time = now
            self._q = np.zeros(self.capabilities.dof)
            self._q[-1] = self._upper[-1]
            self._target = self._q.copy()
            self._frame = None
            return self._sample()

    def _advance(self) -> None:
        now = self._now()
        dt = (now - self._time) * 1e-9
        # Exact integration of dq/dt = rate * (target - q), even for long delays.
        self._q += -math.expm1(-3.0 * self.control_hz * dt) * (self._target - self._q)
        self._time = now

    def _camera(self) -> CameraFrame:
        rgb = np.full((48, 64, 3), (169, 145, 117), dtype=np.uint8)
        depth = np.full(rgb.shape[:2], 0.8, dtype=np.float32)
        rgb[22:30, 29:37] = (192, 75, 43)
        depth[22:30, 29:37] = 0.76
        # The first two axes move two visible fingertips over the tabletop.
        x, y = 32, 13
        if self._q.size > 1:
            x += round(14 * math.sin(self._q[0]))
        if self._q.size > 2:
            y += round(10 * math.sin(self._q[1]))
        gap = round(self._q[-1] * 100)
        for left in (x - gap - 2, x + gap):
            rgb[y - 2 : y + 3, left : left + 2] = (53, 65, 78)
            depth[y - 2 : y + 3, left : left + 2] = 0.6
        if self._noise:
            depth += self._rng.normal(0, self._noise, depth.shape)
            np.maximum(depth, 0, out=depth)
        return CameraFrame(
            name="overhead",
            rgb=rgb,
            depth_m=depth,
            intrinsics=np.array(
                [[120.0, 0.0, 31.5], [0.0, 120.0, 23.5], [0.0, 0.0, 1.0]]
            ),
            extrinsics=np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.8],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            ),
            timestamp_ns=self._time,
        )

    def _sample(self) -> RobotObservation:
        if (
            self._frame is None
            or (self._time - self._frame.timestamp_ns) * self.control_hz >= 1e9
        ):
            self._frame = self._camera()
        error = self._target - self._q
        return RobotObservation(
            timestamp_ns=self._time,
            q=self._q,
            dq=3.0 * self.control_hz * error,
            effort=error,
            gripper_width_m=self._q[-1:],
            cameras=(self._frame,),
            control_hz=self.control_hz,
        )

    def observe(self) -> RobotObservation:
        with self._lock:
            self._advance()
            return self._sample()

    def step(self, action: np.ndarray, *, mode: str = "joint_pos") -> RobotObservation:
        with self._lock:
            if mode not in self.capabilities.action_modes:
                raise ValueError(f"Unsupported action mode {mode!r}")
            command = _array("action", action, shape=(self.capabilities.dof,))
            self._advance()
            # Saturate at device limits, including commands wider than the jaw.
            target = command + self._q if mode == "joint_delta" else command
            np.clip(target, self._lower, self._upper, out=self._target)
            return self._sample()

    def close(self) -> None:
        with self._lock:
            self._closed = True
