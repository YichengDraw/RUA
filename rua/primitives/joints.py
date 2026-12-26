"""Joint-position commands. Target acquisition is deferred to the first live tick."""

from __future__ import annotations

from math import pi
from typing import Any

import numpy as np

from rua.hal import RobotCapabilities, RobotHAL, RobotObservation
from .base import ControlOutput, PrimitiveSpec


def _arm_joint(caps: RobotCapabilities, params: dict[str, float]) -> None:
    index = int(params["index"])
    if index >= caps.dof or index == caps.gripper_width_index:
        raise ValueError(f"index {index} is not an arm joint on this HAL")


class _Position:
    spec: PrimitiveSpec
    _remaining: int | None = None

    def bind(self, hal: RobotHAL, params: dict[str, float]) -> None:
        caps = hal.capabilities
        self._params = self.spec.validate(params, caps)
        self._dof = caps.dof
        self._jaw = caps.gripper_width_index
        self._remaining = int(self._params["ticks"])
        self._target: np.ndarray | None = None

    def _goal(self, q: np.ndarray) -> np.ndarray:
        return q.copy()

    def step(self, obs: RobotObservation, context: dict[str, Any]) -> ControlOutput:
        if not self._remaining:
            raise RuntimeError("bind the policy before starting a command sequence")
        q = np.asarray(obs.q, dtype=float)
        if q.shape != (self._dof,) or not np.isfinite(q).all():
            raise ValueError(f"expected {self._dof} finite joint positions")
        if self._target is None:
            self._target = self._goal(q)
        action = self._command(q)
        self._remaining -= 1
        return ControlOutput(action, done=self._remaining == 0)

    def _command(self, q: np.ndarray) -> np.ndarray:
        # Correct tracking lag using the current encoders and remaining ticks.
        if self._remaining == 1:
            return self._target.copy()
        return q + (self._target - q) / self._remaining


class Hold(_Position):
    spec = PrimitiveSpec(
        "hold", "Hold the initial joint positions.",
        {"ticks": (1, 10000, 1)}, ("joint_pos",), ("ticks",),
    )

    def _command(self, q: np.ndarray) -> np.ndarray:
        return self._target.copy()


class MoveJoint(_Position):
    spec = PrimitiveSpec(
        "move_joint", "Move one zero-based arm joint by delta in encoder units over ticks.",
        {"index": (0, 65535, 0), "delta": (-pi, pi, 0.1), "ticks": (1, 10000, 3)},
        ("joint_pos",), ("index", "ticks"), _arm_joint,
    )

    def _goal(self, q: np.ndarray) -> np.ndarray:
        goal = q.copy()
        goal[int(self._params["index"])] += self._params["delta"]
        return goal


class Grip(_Position):
    spec = PrimitiveSpec(
        "grip", "Set the absolute jaw opening in metres over ticks.",
        {"width_m": (0.0, 0.08, 0.02), "ticks": (1, 10000, 3)},
        ("joint_pos", "gripper_width_index"), ("ticks",),
    )

    def _goal(self, q: np.ndarray) -> np.ndarray:
        goal = q.copy()
        goal[self._jaw] = self._params["width_m"]
        return goal
