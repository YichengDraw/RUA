"""Bind all commands first. Send at most one per tick. Replace a queue atomically."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from .events import EventPolicy, public_event
from .hal import RobotCapabilities, RobotHAL, RobotObservation
from .primitives import ControlOutput, MicroPolicy, PrimitiveRegistry, default_registry
from .program import ProgramError, check_plan, split_call


def robot_state(obs: RobotObservation) -> dict:
    result = {"timestamp_ns": obs.timestamp_ns, "control_hz": obs.control_hz}
    for key in ("q", "dq", "effort", "gripper_width_m", "tactile"):
        v = getattr(obs, key)
        if v is not None:
            result[key] = v.tolist()
    return result


def describe(registry: PrimitiveRegistry, scene: dict | None = None) -> dict:
    """Expose exact bounds and common tuning keys, independently of the provider."""
    ranges = {k: dict(registry.spec(k).params) for k in registry}
    tuning = {}
    for schema in ranges.values():
        for k, (lo, hi, d) in schema.items():
            if k in tuning:
                lo0, hi0, _ = tuning[k]
                lo, hi = max(lo, lo0), min(hi, hi0)
            tuning[k] = (lo, hi, max(lo, min(hi, d)))
    return dict(
        scene or {},
        skills=registry.describe(),
        parameters=ranges,
        tuning={k: v for k, v in tuning.items() if v[0] <= v[1]},
    )


def _validate_steps(
    plan: dict,
    registry: PrimitiveRegistry,
    capabilities: RobotCapabilities,
    scene: dict,
) -> list[tuple[str, tuple[str, ...], dict[str, float]]]:
    validated = []
    for call in check_plan(plan, scene)["steps"]:
        name, args, params = split_call(call)
        spec = registry.spec(name)
        if len(args) != len(spec.arguments):
            expected = ", ".join(spec.arguments) if spec.arguments else "none"
            raise ProgramError(
                f"{name} expects {len(spec.arguments)} symbolic arguments "
                f"({expected}), got {len(args)}"
            )
        values = {k: v for k, v in plan.get("tune", {}).items() if k in spec.params}
        values.update(params)
        try:
            resolved = spec.validate(values, capabilities)
        except (ValueError, TypeError) as exc:
            raise ProgramError(f"cannot bind {name}: {exc}") from exc
        validated.append((name, tuple(args), resolved))
    return validated


def validate_source(
    source: str,
    registry: PrimitiveRegistry,
    capabilities: RobotCapabilities,
    scene: dict | None = None,
) -> dict:
    """Compile and statically validate a program without touching any HAL."""
    full_scene = describe(registry, scene)
    plan, _ = EventPolicy.compile(source, full_scene)
    _validate_steps(plan, registry, capabilities, full_scene)
    return plan


@dataclass
class BoundCall:
    policy: MicroPolicy
    context: dict[str, Any]


class Pipeline:
    """Single-consumer pipeline. Calls to step() return pending commands.

    A host may pass a live event at a tick boundary. A replacement is bound
    completely before changing the cursor. No HAL I/O happens during bind.
    """

    def __init__(self, source: str, hal: RobotHAL, *, registry=None, scene=None):
        if not hal.capabilities.live_physics:
            raise ValueError("a live HAL is required")
        self.hal = hal
        self.registry = default_registry() if registry is None else registry
        self.scene = describe(self.registry, scene)
        self.steps = 0
        self.install(source)

    def install(self, source: str):
        plan, handler = EventPolicy.compile(source, self.scene)
        calls = self._bind(plan)
        self.events = handler
        self.source = source
        self.calls, self.plan, self.cursor = calls, plan, 0

    def _bind(self, plan):
        calls = []
        for name, args, resolved in _validate_steps(
            plan, self.registry, self.hal.capabilities, self.scene
        ):
            spec = self.registry.spec(name)
            try:
                policy = self.registry.bind(name, self.hal, resolved)
            except (ValueError, TypeError) as exc:
                raise ProgramError(f"cannot bind {name}: {exc}") from exc
            calls.append(
                BoundCall(
                    policy,
                    dict(
                        args=args,
                        symbols=dict(zip(spec.arguments, args, strict=True)),
                        params=resolved,
                        instruction=self.scene.get("instruction", ""),
                    ),
                )
            )
        return calls

    @property
    def done(self):
        return self.cursor >= len(self.calls)

    @property
    def current(self):
        return None if self.done else self.calls[self.cursor].policy.spec.name

    def step(self, obs: RobotObservation) -> ControlOutput:
        if self.done:
            raise StopIteration("no pending primitive")
        call = self.calls[self.cursor]
        output = call.policy.step(obs, call.context)
        if (
            not isinstance(output, ControlOutput)
            or output.mode not in self.hal.capabilities.action_modes
        ):
            raise ValueError("primitive did not return a supported ControlOutput")
        action = np.asarray(output.action)
        if (
            action.ndim != 1
            or not action.size
            or action.dtype.kind not in "fiu"
            or not np.isfinite(action).all()
            or output.mode in ("joint_pos", "joint_delta", "torque")
            and action.size != self.hal.capabilities.dof
        ):
            raise ValueError("invalid primitive action")
        self.steps += 1
        if output.done:
            self.cursor += 1
        return output

    def on_event(
        self, event: dict, obs: RobotObservation, *, state: dict | None = None
    ) -> bool:
        """Install the remaining steps from the local policy, or decline."""
        if self.events is None:
            return False
        event = public_event(event)
        event["step"] = self.steps
        current = self.calls[self.cursor].context if not self.done else {}
        fresh = dict(state or {})
        fresh.setdefault("instruction", self.events.instruction)
        fresh.update(
            robot=robot_state(obs),
            step=self.steps,
            current=self.current,
            previous=self.plan["steps"],
            remaining=self.plan["steps"][self.cursor :],
        )
        if "instruction" in event:
            fresh["instruction"] = event["instruction"]
        prior = self.events.instruction
        plan = self.events.on_event(event, fresh, current.get("params", {}))
        if plan is None:
            return False
        try:
            calls = self._bind(plan)
        except Exception:
            self.events.instruction = prior
            raise
        if "instruction" in fresh:
            self.scene["instruction"] = fresh["instruction"]
            for call in calls:
                call.context["instruction"] = fresh["instruction"]
        self.calls, self.plan, self.cursor = calls, plan, 0
        return True
