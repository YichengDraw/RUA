"""Bounded, observation-driven turns on one existing live RUA session."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math
import re
from time import monotonic
from typing import TYPE_CHECKING, Callable

import numpy as np

from .program import ProgramError, clean, compact
from .sdk import Session
from .types import SceneSnapshot

if TYPE_CHECKING:
    from .primitives.manipulation import ManipulationRuntime


_STOPS = (RuntimeError, LookupError, ValueError, TimeoutError)
_OP_FIELDS = (
    "op", "object_id", "target_id", "handle_id", "socket_id", "mode", "success",
    "reason", "joint_type", "displacement", "target_mm", "strokes", "error_m",
    "squeeze_mm", "lift_mm", "clearance_mm", "depth_mm",
)


def _operation(entry: dict) -> dict:
    """Expose only scalar fields from the manipulation log."""
    op = {}
    for key in _OP_FIELDS:
        value = entry.get(key)
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, str):
            op[key] = value[:160]
        elif isinstance(value, (int, bool)):
            op[key] = value
        elif isinstance(value, float) and math.isfinite(value):
            op[key] = round(value, 5)
    return op


def _axes(estimates, history):
    # ScrewAxisEstimate contains the fitted geometry. Signed travel is in the
    # articulation log, in metres for a slide and radians for a hinge.
    axes = {}
    for handle, estimate in (estimates or {}).items():
        if isinstance(estimate, dict):
            kind = estimate.get("joint_type")
            travel = estimate.get("travel", estimate.get("displacement"))
        else:
            kind = estimate.joint_type
            travel = getattr(estimate, "travel", None)
        axes[handle] = {"joint_type": kind, "travel": travel}
    for op in history:
        if op.get("op") == "articulate" and op.get("handle_id") and "displacement" in op:
            kind = op.get("joint_type")
            if kind in ("prismatic", "revolute"):
                axes[op["handle_id"]] = {"joint_type": kind, "travel": op["displacement"]}
    for axis in axes.values():
        travel = axis["travel"]
        axis["travel"] = round(float(travel), 4) if travel is not None and np.isfinite(travel) else None
        axis["unit"] = "rad" if axis["joint_type"] == "revolute" else "m"
    return axes


def summarize_scene(
    scene: SceneSnapshot | None,
    runtime_history: list[dict],
    *,
    held_object_id: str | None = None,
    discovered_axes: dict | None = None,
    target_zones: dict | None = None,
) -> dict:
    """Summarize perceived world-frame boxes and public task coordinates in metres."""
    objects = []
    for obj in (() if scene is None else scene.objects):
        xyz = np.asarray(obj.centroid, dtype=float)
        size = np.asarray(obj.bbox_max, dtype=float) - obj.bbox_min
        if not (np.isfinite(xyz).all() and np.isfinite(size).all()):
            continue
        width, span = sorted(size[:2])
        # For long flat slabs reserve 5 mm on each side for jaw entry. An
        # 80 mm wide slab fits the nominal 85 mm gap with only 2.5 mm per side.
        margin = 0.010 if span >= 0.14 and size[2] < width else 0.0
        objects.append({
            "id": obj.object_id, "color": obj.color_name,
            "centroid_m": xyz.round(3).tolist(), "size_m": size.round(3).tolist(),
            "graspable_hint": bool(0 < width and width + margin <= 0.085 + 1e-9),
        })
    zones = {}
    for name, coords in (target_zones or {}).items():
        point = np.asarray(coords, dtype=float)
        if point.shape not in ((2,), (3,)) or not np.isfinite(point).all():
            raise ValueError("target zones require finite XY or XYZ coordinates")
        zones[name] = point.tolist()
    z = None if scene is None else scene.table_z_m
    return {
        "table_z_m": round(float(z), 4) if z is not None and np.isfinite(z) else None,
        "objects": objects,
        "held_object": held_object_id,
        "discovered_axes": _axes(discovered_axes, runtime_history),
        "target_zones": zones,
        "recent_ops": [_operation(op) for op in runtime_history[-6:]],
    }


def format_turn_prompt(
    instruction: str, turn_index: int, summary: dict, last_outcome: dict | None,
) -> str:
    """Keep the inventory on its own JSON line, also inside SDK repair prompts."""
    previous = None if last_outcome is None else {
        key: last_outcome.get(key)
        for key in ("stop_reason", "completed_ops", "objects_newly_revealed")
    }
    guidance = (
        "The last observation failed. Call sense() before any motion. "
        if summary.get("sense_error") else ""
    )
    return (
        f"Goal: {instruction}\nTurn: {turn_index}\n"
        f"Previous turn: {compact(previous)}\n"
        f"SceneSummary: {compact(summary)}\n"
        "Use this fresh RGB-D inventory (metres) and the last outcome. The world "
        f"continues between turns. Recheck moved objects before proceeding. {guidance}"
        "Return only the next bounded RUA program using the available primitives. "
        "If the goal is already achieved, return only hold(ticks=1) # DONE."
    )


def _done(source):
    if not isinstance(source, str) or not source.strip():
        return False
    try:
        source = clean(source)
    except ProgramError:
        # Let the SDK reject and repair an oversized response.
        return False
    hold = r"hold\s*\(\s*ticks\s*=\s*1\s*\)"
    marker = r"#?\s*DONE"
    return bool(re.fullmatch(rf"(?:{hold}\s*)?{marker}|{marker}\s+{hold}", source, re.I))


class _CompletionProvider:
    """Translate a bare DONE before the SDK can request a spurious compile repair."""

    def __init__(self, provider):
        self.provider = provider

    def generate(self, prompt, **options):
        reply = self.provider.generate(prompt, **options)
        return replace(reply, text="hold(ticks=1) # DONE") if _done(reply.text) else reply

    def close(self):
        self.provider.close()


def _outcome(before, after, operations, stop):
    # A grasp/place entry records a planned sequence. A stop mid-sequence
    # leaves its last entry without a completion flag.
    completed = []
    for i, op in enumerate(operations):
        name = op.get("op")
        finished = not stop or i < len(operations) - 1 or name == "sense"
        if name == "grasp" and after["held_object"]:
            finished = True
        if name and op.get("success", finished):
            completed.append(name)
    seen = {(obj["id"], obj["color"]) for obj in before["objects"]}
    return {
        "stop_reason": stop, "completed_ops": completed,
        "objects_newly_revealed": [
            obj["id"] for obj in after["objects"] if (obj["id"], obj["color"]) not in seen
        ],
    }


class AgenticSession:
    """Borrow a Session and its registry's runtime for a sequence of live turns.

    Both optional hooks are zero-argument functions. A custom sense_fn returns
    a sensor snapshot. Only the external stopping decision uses goal_check_fn.
    The caller retains ownership of the session, HAL and provider.
    """

    def __init__(
        self, session: Session, runtime: ManipulationRuntime, *,
        sense_fn: Callable[[], SceneSnapshot | None] | None = None,
        goal_check_fn: Callable[[], bool] | None = None,
    ):
        self.session = session
        self.runtime = runtime
        self.sense_fn = sense_fn
        self.goal_check_fn = goal_check_fn

    def _observe(self):
        runtime = self.runtime
        ctx = getattr(runtime, "ctx", None)
        error = None
        try:
            if self.sense_fn is None:
                hal = self.session.hal
                scene = runtime.sense(hal.observe(), hal, mode=0, voxel_mm=15.0)
            else:
                scene = self.sense_fn()
        except _STOPS as exc:
            scene, error = None, type(exc).__name__
        # Custom sensors can bypass runtime.sense(). Keep the next primitive
        # on the same observation and discard any stale distance field.
        new_scene = self.sense_fn is not None and getattr(ctx, "scene", None) is not scene
        if ctx is not None and (error or new_scene):
            ctx.scene, ctx.esdf = scene, None
        metadata = getattr(ctx, "metadata", {})
        held = getattr(ctx, "held_object_id", None)
        if getattr(ctx, "attached_radius_m", 0.0) > 0:
            held = ctx.target_object_id
        summary = summarize_scene(
            scene, runtime.history, held_object_id=held,
            discovered_axes=metadata.get("screw_axes"), target_zones=metadata.get("targets"),
        )
        if error:
            summary["sense_error"] = error
        return summary

    def _run(self, prompt, **options):
        session = self.session
        # Session owns compilation on its planner thread. Scope the marker
        # adapter to this synchronous call and restore the original provider.
        provider = getattr(session, "provider", None)
        if isinstance(session, Session):
            session.provider = _CompletionProvider(provider)
        try:
            return session.run(prompt, reset=False, compile_retries=1, **options)
        except _STOPS as exc:
            return {"completed": False, "error": type(exc).__name__, "detail": str(exc)[:160]}
        finally:
            if isinstance(session, Session):
                session.provider = provider

    def run_agentic(
        self, instruction: str, *, system: str = "", max_turns: int = 4,
        timeout_s: float = 120.0, max_steps_per_turn: int = 3000, on_turn=None,
    ) -> dict:
        """Run bounded programs. Each gets one SDK planner deadline including repair."""
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be nonempty text")
        if (type(max_turns) is not int or max_turns < 1
                or type(max_steps_per_turn) is not int or max_steps_per_turn < 1
                or not math.isfinite(timeout_s) or timeout_s <= 0):
            raise ValueError("turn, step and time budgets must be positive and finite")

        turns = []
        summary = self._observe()
        previous = None
        adapted = False
        termination = "max_turns"
        for index in range(1, max_turns + 1):
            start = monotonic()
            prompt = format_turn_prompt(instruction, index, summary, previous)
            offset = len(self.runtime.history)
            result = self._run(prompt, system=system, timeout_s=timeout_s, max_steps=max_steps_per_turn)
            operations = [_operation(op) for op in self.runtime.history[offset:]]
            requests = result.get("requests") or [result]
            last = requests[-1]
            source = last.get("source", last.get("program", ""))
            repairs = [repair for req in requests for repair in req.get("compile_repairs") or ()]
            # LiveRun returns a partial receipt on motion stops. A primitive's
            # own reason is usually more useful than the SDK's exception class.
            error = result.get("error")
            stop = result.get("stop_reason") or error
            if error in {"RuntimeError", "LookupError", "ValueError", "TimeoutError"}:
                stop = result.get("detail") or stop
            if operations and operations[-1].get("success") is False:
                stop = operations[-1].get("reason") or stop or "motion_stopped"
            if not stop and not result.get("completed", result.get("success", True)):
                stop = "incomplete"
            after = self._observe()
            outcome = _outcome(summary, after, operations, stop)
            if not stop and after.get("sense_error"):
                outcome["stop_reason"] = f"sense: {after['sense_error']}"
            record = {
                "turn": index, "prompt_summary": summary, "program": source,
                "error": error,
                "compile_attempts": sum(req.get("compile_attempts", 0) for req in requests),
                "compile_repairs": repairs, "operations": operations, **outcome,
                "steps": result.get("steps", 0), "standby_steps": result.get("standby_steps", 0),
                "request_to_ready_s": result.get("request_to_ready_s"),
                "request_to_action_s": result.get("request_to_action_s"),
                "elapsed_s": monotonic() - start,
            }
            turns.append(record)
            if on_turn is not None:
                on_turn(deepcopy(record))
            previous, summary = outcome, after
            if self.goal_check_fn is not None and self.goal_check_fn():
                termination = "goal_check"
                break
            if not stop and _done(source):
                termination = "done"
                break
            if index < max_turns:
                motion_stop = stop and error not in ("ProgramError", "ProviderError")
                adapted |= bool(motion_stop) or any(
                    record["prompt_summary"][key] != after[key]
                    for key in ("objects", "held_object", "discovered_axes", "table_z_m")
                )
        return {
            "turns": turns, "total_turns": len(turns), "termination": termination,
            "total_steps": sum(t["steps"] for t in turns),
            "total_standby_steps": sum(t["standby_steps"] for t in turns),
            "total_compile_repairs": sum(len(t["compile_repairs"]) for t in turns),
            "final_scene_summary": summary, "adapted": adapted,
        }
