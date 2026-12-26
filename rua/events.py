"""One event interface for bounded program hooks and application policies."""

from __future__ import annotations

import ast
import math
from collections import Counter

from .program import ProgramError, _Compiler, _compile, check_plan, parse

FIELDS = frozenset(
    (
        "kind",
        "object",
        "target",
        "pad",
        "phase",
        "arm",
        "side",
        "number",
        "remaining",
        "reason",
        "value",
        "instruction",
        "step",
    )
)


def public_event(event: dict) -> dict:
    """Filter driver metadata at the boundary. Payloads are named scalar values."""
    if (
        not isinstance(event, dict)
        or type(event.get("kind")) is not str
        or not event["kind"]
    ):
        raise ProgramError("event needs a nonempty kind")
    data = {
        k: v
        for k, v in event.items()
        if k in FIELDS and type(v) in (str, int, float, bool)
    }
    if any(isinstance(v, float) and not math.isfinite(v) for v in data.values()):
        raise ProgramError("event values must be finite")
    if "instruction" in data and not isinstance(data["instruction"], str):
        raise ProgramError("instruction must be text")
    return data


class EventPolicy:
    """Compile a local on_event(event, state, params) using the same AST interpreter.

    Each notification sees a fresh instruction, a sensor-derived state, and
    the current primitive's resolved parameters. Emitting no steps declines
    local recovery. The caller then chooses whether to request another plan.
    """

    def __init__(self, source: str | None, scene: dict):
        self.counts = Counter()
        self.instruction = scene.get("instruction", "")
        self.scene = scene
        self.functions = {}
        if source is not None:
            self.install(source)

    @classmethod
    def compile(cls, source: str, scene: dict):
        plan, functions = _compile(source, scene)
        if "on_event" not in functions:
            return plan, None
        policy = cls(None, scene)
        policy.functions = functions
        return plan, policy

    def install(self, source: str):
        definitions = [
            node
            for node in parse(source, self.scene)
            if isinstance(node, ast.FunctionDef)
        ]
        engine = _Compiler(self.scene)
        engine.block(definitions, engine.scope)
        if "on_event" not in engine.functions:
            raise ProgramError("expected def on_event(event, state, params)")
        self.functions = engine.functions

    def on_event(self, event: dict, state: dict, params: dict) -> dict | None:
        if not self.functions:
            return None
        data = public_event(event)
        kind = data["kind"]
        self.counts[kind] += 1
        scene = dict(self.scene)
        for key in (
            "instruction",
            "robot",
            "objects",
            "targets",
            "obstacles",
            "limits",
        ):
            if key in state:
                scene[key] = state[key]
        scene["instruction"] = state.get("instruction", self.instruction)
        data.update(
            count=self.counts[kind],
            instruction_changed=scene["instruction"] != self.instruction,
        )
        engine = _Compiler(scene)
        engine.functions = self.functions
        names, body = engine.functions["on_event"]
        values = (data, state, params)
        try:
            engine.block(
                body, {**engine.scope, **dict(zip(names, values, strict=True))}, 1
            )
        except (
            ArithmeticError,
            KeyError,
            TypeError,
            ValueError,
            IndexError,
            RecursionError,
        ) as exc:
            raise ProgramError(f"on_event: {exc}") from exc
        if not engine.steps:
            return None
        plan = check_plan({"steps": engine.steps, "tune": engine.tune}, scene)
        self.instruction = scene["instruction"]
        return plan
