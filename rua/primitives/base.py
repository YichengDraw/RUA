"""Sensor-only, single-tick controllers and their local registry."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any, Callable, Iterator, Protocol, TypeVar, runtime_checkable

import numpy as np

from rua.hal import RobotCapabilities, RobotHAL, RobotObservation


@dataclass(frozen=True)
class ControlOutput:
    """One pending HAL command. Send it even when done is true.

    done marks the last command in the sequence. Physical convergence and task
    success must be checked separately from subsequent observations.
    """

    action: np.ndarray
    mode: str = "joint_pos"
    done: bool = False


@dataclass(frozen=True)
class PrimitiveSpec:
    """Public tuning ranges and requirements, plus an optional hardware check."""

    name: str
    description: str
    params: dict[str, tuple[float, float, float]]
    required_caps: tuple[str, ...] = ()
    integer_params: tuple[str, ...] = ()
    check_binding: Callable[[RobotCapabilities, dict[str, float]], None] | None = None
    arguments: tuple[str, ...] = ()

    def validate(
        self,
        params: dict[str, float] | None = None,
        capabilities: RobotCapabilities | None = None,
    ) -> dict[str, float]:
        supplied = {} if params is None else params
        if not isinstance(supplied, dict):
            raise ValueError(f"{self.name} expects a parameter dictionary")
        unknown = supplied.keys() - self.params.keys()
        if unknown:
            raise ValueError(f"{self.name}: unknown parameter {next(iter(unknown))!r}")
        values = {}
        for key, (low, high, default) in self.params.items():
            value = supplied.get(key, default)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not low <= value <= high
                or not isfinite(value)
            ):
                raise ValueError(f"{self.name}.{key} must be in [{low}, {high}]")
            if key in self.integer_params and not float(value).is_integer():
                raise ValueError(f"{self.name}.{key} must be an integer")
            values[key] = float(value)
        if capabilities is not None:
            for key in self.required_caps:
                if key == "gripper_width_index":
                    index = capabilities.gripper_width_index
                    present = index is not None and 0 <= index < capabilities.dof
                else:
                    present = (
                        key in capabilities.action_modes
                        or getattr(capabilities, key, False) is True
                    )
                if not present:
                    raise ValueError(f"{self.name} requires {key}")
            if self.check_binding is not None:
                self.check_binding(capabilities, values)
        return values

    def describe(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "arguments": list(self.arguments),
            "params": {
                key: {
                    "type": "integer" if key in self.integer_params else "number",
                    "min": lo, "max": hi, "default": default,
                }
                for key, (lo, hi, default) in self.params.items()
            },
            "required_caps": list(self.required_caps),
        }


@runtime_checkable
class MicroPolicy(Protocol):
    """Bind once per invocation, then consume observations without stepping the HAL."""

    spec: PrimitiveSpec

    def bind(self, hal: RobotHAL, params: dict[str, float]) -> None: ...

    def step(self, obs: RobotObservation, context: dict[str, Any]) -> ControlOutput: ...


P = TypeVar("P", bound=MicroPolicy)


class PrimitiveRegistry:
    """An injectable collection of no-argument policy classes, local to its owner."""

    def __init__(self) -> None:
        self._policies: dict[str, type[MicroPolicy]] = {}

    def register(self, policy: type[P]) -> type[P]:
        """Use directly or as a class decorator. Each bind creates a new instance."""
        spec = policy.spec
        if spec.name in self._policies:
            raise ValueError(f"duplicate primitive {spec.name!r}")
        spec.validate()
        self._policies[spec.name] = policy
        return policy

    def __iter__(self) -> Iterator[str]:
        return iter(self._policies)

    def spec(self, name: str) -> PrimitiveSpec:
        try:
            return self._policies[name].spec
        except KeyError:
            raise ValueError(f"unknown primitive {name!r}") from None

    def describe(self) -> dict[str, dict[str, Any]]:
        return {name: self.spec(name).describe() for name in self}

    def validate(
        self, name: str, params: dict[str, float] | None = None,
        capabilities: RobotCapabilities | None = None,
    ) -> dict[str, float]:
        return self.spec(name).validate(params, capabilities)

    def bind(
        self, name: str, hal: RobotHAL, params: dict[str, float] | None = None,
    ) -> MicroPolicy:
        values = self.validate(name, params, hal.capabilities)
        policy = self._policies[name]()
        policy.bind(hal, values)
        return policy
