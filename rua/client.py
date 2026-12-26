"""Live control loop. Planning runs off the HAL thread, never off the clock."""

from __future__ import annotations

from collections import deque
from concurrent.futures import wait
from dataclasses import asdict
from datetime import datetime, timezone
from queue import Empty
from time import monotonic_ns, sleep
import math
import numpy as np

from .events import public_event
from .hal import RobotObservation
from .pipeline import Pipeline, robot_state, validate_source
from .primitives import ControlOutput
from .program import ProgramError, prompt, repair_prompt
from .providers import ProviderError


def _elapsed(start, finish=None):
    return ((monotonic_ns() if finish is None else finish) - start) * 1e-9


def standby(obs, capabilities):
    """Retain joint position while waiting. Other devices can inject a watchdog."""
    if "joint_pos" in capabilities.action_modes:
        return ControlOutput(obs.q)
    if "joint_delta" in capabilities.action_modes:
        return ControlOutput(np.zeros_like(obs.q), mode="joint_delta")
    return None


class _CompileRejected(Exception):
    """Carry rejected response telemetry back to LiveRun without losing receipt fields."""

    def __init__(self, error, response, sent, done, attempts, repairs, tokens):
        super().__init__(str(error))
        self.error = error
        self.response = response
        self.sent = sent
        self.done = done
        self.attempts = attempts
        self.repairs = repairs
        self.tokens = tokens


def _merge_tokens(total: dict[str, int], extra: dict[str, int]) -> dict[str, int]:
    out = dict(total)
    for k, v in extra.items():
        if type(v) is int:
            out[k] = out.get(k, 0) + v
    return out


def _generate_validated(
    provider,
    text,
    options,
    *,
    registry,
    capabilities,
    scene,
    max_retries,
    deadline_ns,
):
    current_prompt = text
    repairs = []
    total_tokens: dict[str, int] = {}
    last_rejected = None
    attempt = 0
    while True:
        attempt += 1
        remaining_s = (deadline_ns - monotonic_ns()) * 1e-9
        if remaining_s <= 0:
            raise TimeoutError("planner timed out")
        call_options = dict(options, timeout_s=min(options["timeout_s"], remaining_s))
        sent = monotonic_ns()
        try:
            response = provider.generate(current_prompt, **call_options)
        except ProviderError:
            if last_rejected is not None:
                raise last_rejected from None
            raise
        done = monotonic_ns()
        total_tokens = _merge_tokens(total_tokens, response.tokens)
        try:
            validate_source(response.text, registry, capabilities, scene)
            return response, sent, done, attempt, repairs, total_tokens
        except ProgramError as exc:
            rejected = _CompileRejected(
                exc,
                response,
                sent,
                done,
                attempt,
                list(repairs),
                dict(total_tokens),
            )
            if attempt > max_retries or (deadline_ns - monotonic_ns()) * 1e-9 <= 0.05:
                raise rejected from exc
            repairs.append(
                {
                    "attempt": attempt,
                    "error": str(exc),
                    "source": response.text,
                }
            )
            last_rejected = rejected
            current_prompt = repair_prompt(text, response.text, str(exc))


def _timing():
    return dict(
        request_to_ready_s=None,
        request_to_action_s=None,
        request_to_done_s=None,
        ttft_s=None,
        stream_s=None,
        adapt_s=None,
    )


def _dispatch(hal, cmd):
    if cmd is None:
        return False
    hal.step(cmd.action, mode=cmd.mode)
    return True


class LiveRun:
    """A single session run. No concurrent driver access from the planner."""

    def __init__(
        self,
        session,
        *,
        timeout_s,
        max_steps,
        monitor,
        verify,
        compile_retries=None,
    ):
        retries = (
            session.compile_retries
            if compile_retries is None
            else compile_retries
        )
        if (
            not math.isfinite(timeout_s)
            or timeout_s <= 0
            or type(max_steps) is not int
            or max_steps < 1
            or type(retries) is not int
            or retries < 0
        ):
            raise ValueError(
                "timeout_s, max_steps must be positive and compile_retries non-negative"
            )
        self.session = session
        self.hal = session.hal
        self.timeout = timeout_s
        self.max_steps = max_steps
        self.compile_retries = retries
        self.monitor = monitor
        self.verify = verify
        self.pipeline = None
        self.pending = deque()
        self.tick = 0
        self.result = dict(
            utc=datetime.now(timezone.utc).isoformat(),
            success=False,
            criterion="observation_check"
            if verify is not None
            else "program_completion",
            hal=type(self.hal).__name__,
            verified=None,
            completed=False,
            steps=0,
            standby_steps=0,
            observations=0,
            live_physics=self.hal.capabilities.live_physics,
            requests=[],
            events=[],
            **_timing(),
        )

    def observe(self):
        obs = self.hal.observe()
        if type(obs) is not RobotObservation or obs.q.size != self.hal.capabilities.dof:
            raise ValueError("expected a RobotObservation matching the HAL")
        r = self.result
        if r.get("last_observation_ns", 0) > obs.timestamp_ns:
            raise ValueError("HAL time moved backwards")
        r.setdefault("initial_observation_ns", obs.timestamp_ns)
        r["last_observation_ns"] = obs.timestamp_ns
        r["observations"] += 1
        return obs

    def _events(self, obs):
        if self.monitor is not None:
            notice = self.monitor(obs)
            if notice is not None:
                self.pending.append((monotonic_ns(), public_event(notice)))
        try:
            while len(self.pending) <= 256:
                self.pending.append(self.session.inbox.get_nowait())
        except Empty:
            return
        raise ValueError("event queue exceeded the live update budget")

    def _spend(self):
        if self.tick >= self.max_steps:
            raise TimeoutError("control tick budget exhausted")
        self.tick += 1

    def _record_response(self, request, start, response, sent, done, attempts, repairs, tokens):
        request.update(
            provider=response.provider,
            model=response.model,
            request_to_done_s=_elapsed(start, done),
            source=response.text,
            tokens=tokens,
            stream_s=response.stream_s,
            compile_attempts=attempts,
        )
        if repairs:
            request["compile_repairs"] = repairs
        first = response.ttft_s
        if first is not None:
            if not 0 <= first <= _elapsed(sent, done) + 1e-6:
                raise ValueError(
                    "first event time is inconsistent with the request clock"
                )
            request["ttft_s"] = _elapsed(start, sent) + first

    def _plan(self, obs, notice=None):
        public = {
            "instruction": self.instruction,
            "skills": self.session.registry.describe(),
            "robot": robot_state(obs),
            "capabilities": asdict(self.hal.capabilities),
        }
        if notice:
            public["event"] = notice
            public["remaining"] = self.pipeline.plan["steps"][self.pipeline.cursor :]
        text = prompt(public)
        validate_scene = {"instruction": self.instruction, "robot": public["robot"]}
        request = dict(
            **_timing(),
            at_step=self.result["steps"],
            standby_steps=0,
            planner=type(self.session.provider).__name__,
            instruction=self.instruction,
        )
        self.result["requests"].append(request)
        start = self.requested = monotonic_ns()
        if len(self.result["requests"]) == 1:
            self.initial_request = start
        deadline = start + round(self.timeout * 1e9)
        future = self.session.executor.submit(
            _generate_validated,
            self.session.provider,
            text,
            self.options,
            registry=self.session.registry,
            capabilities=self.hal.capabilities,
            scene=validate_scene,
            max_retries=self.compile_retries,
            deadline_ns=deadline,
        )
        next_tick = start + self.period_ns
        while not future.done():
            now = monotonic_ns()
            if now >= deadline:
                future.cancel()
                raise TimeoutError("planner timed out")
            wait([future], timeout=max(0, min(deadline, next_tick) - now) * 1e-9)
            if future.done():
                break
            if monotonic_ns() >= deadline:
                future.cancel()
                raise TimeoutError("planner timed out")
            self._spend()
            obs = self.observe()
            self._events(obs)
            action = self.session.stabilize(obs, self.hal.capabilities)
            if _dispatch(self.hal, action):
                self.result["standby_steps"] += 1
                request["standby_steps"] += 1
            next_tick = max(next_tick + self.period_ns, monotonic_ns())
        try:
            response, sent, done, attempts, repairs, tokens = future.result()
        except _CompileRejected as rejected:
            self._record_response(
                request,
                start,
                rejected.response,
                rejected.sent,
                rejected.done,
                rejected.attempts,
                rejected.repairs,
                rejected.tokens,
            )
            raise rejected.error from None
        self._record_response(
            request, start, response, sent, done, attempts, repairs, tokens
        )
        if done > deadline:
            raise TimeoutError("planner timed out")
        fresh = self.observe()
        self.pipeline = Pipeline(
            response.text,
            self.hal,
            registry=self.session.registry,
            scene={"instruction": self.instruction, "robot": robot_state(fresh)},
        )
        self.pipeline.steps = self.result["steps"]
        request["request_to_ready_s"] = _elapsed(start)
        request["program"] = self.pipeline.plan
        if request["ttft_s"] is not None:
            request["adapt_s"] = max(
                0.0, request["request_to_ready_s"] - request["ttft_s"]
            )
        return request

    def _switch(self, obs):
        stamp, event = self.pending.popleft()
        event["step"] = self.result["steps"]
        event["instruction_changed"] = (
            event.get("instruction", self.instruction) != self.instruction
        )
        record = dict(event=event, local=False)
        self.result["events"].append(record)
        if "instruction" in event:
            self.instruction = event["instruction"]
        if self.pipeline.on_event(event, obs):
            record["local"] = True
            record["program"] = self.pipeline.plan
        else:
            self.request = self._plan(obs, event)
        record["detected_to_ready_s"] = _elapsed(stamp)
        return record, stamp

    def execute(self, instruction, *, images, system, seed, reset):
        self.instruction = instruction
        self.result.update(
            instruction=instruction,
            seed=seed,
            reset=bool(reset or seed is not None),
            capabilities={
                **asdict(self.hal.capabilities),
                "action_modes": list(self.hal.capabilities.action_modes),
            },
        )
        self.options = dict(images=tuple(images), system=system, timeout_s=self.timeout)
        result = self.result
        start = monotonic_ns()
        try:
            if reset or seed is not None:
                self.hal.reset(seed=seed)
            obs = self.observe()
            result["control_hz"] = obs.control_hz
            self.period_ns = max(1, round(1e9 / obs.control_hz))
            self.request = self._plan(obs)
            due = monotonic_ns()
            while not self.pipeline.done:
                remaining = (due - monotonic_ns()) * 1e-9
                if remaining > 0:
                    sleep(remaining)
                obs = self.observe()
                self._events(obs)
                changes = []
                while self.pending:
                    changes.append(self._switch(obs))
                    obs = self.observe()
                    if len(changes) > 256:
                        raise ValueError("event queue exceeded the live update budget")
                self._spend()
                cmd = self.pipeline.step(obs)
                sent = monotonic_ns()
                _dispatch(self.hal, cmd)
                if not result["steps"]:
                    result["request_to_action_s"] = _elapsed(self.initial_request, sent)
                for record, stamp in changes:
                    record["detected_to_action_s"] = _elapsed(stamp, sent)
                result["steps"] += 1
                if self.request["request_to_action_s"] is None:
                    self.request["request_to_action_s"] = _elapsed(self.requested, sent)
                # A slow replan must not cause a burst of catch-up commands.
                due = (sent if sent - due >= self.period_ns else due) + self.period_ns
            result["completed"] = True
            if self.verify is not None:
                sleep(max(0, due - monotonic_ns()) * 1e-9)
                check = self.verify(self.observe())
                if not isinstance(check, (bool, np.bool_)):
                    raise ValueError("verification must return a boolean")
                result["verified"] = bool(check)
            result["success"] = result["verified"] is not False
        except Exception as exc:
            result["error"] = type(exc).__name__
            if isinstance(exc, (ProgramError, ProviderError, TimeoutError)):
                result["detail"] = str(exc)[:300]
        finally:
            result["elapsed_s"] = _elapsed(start)
            result["ticks"] = self.tick
            if result["requests"]:
                first = result["requests"][0]
                result.update(
                    {
                        key: first[key]
                        for key in _timing()
                        if key != "request_to_action_s"
                    }
                )
        return result
