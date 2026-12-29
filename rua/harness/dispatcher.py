"""Two-Tier Physical Harness Dispatcher: asynchronous LLM adaptation over live 500 Hz S0.

Tier 1: 1-line JSON/DSL skill composition (<= 8 nodes, <= 4 depth) bound via SkillRegistry.
Tier 2: Bounded AST-sandboxed pure-NumPy micro-patch (<= 40 LOC, < 0.5 ms) with 1-retry
        compiler feedback, dry-run validation, and atomic tick-boundary swap.

Tracks honest attribution metrics:
  - request_to_ready_s, request_to_action_s, adapt_s
  - model_activated (True ONLY if model proposal actually executed on >= 1 live tick)
  - llm_calls, tokens_in, tokens_out, delta_loc, tier_used, rejected_stale_count

Zone 1 pure stdlib + NumPy module.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import re
from time import monotonic
from typing import Any

import numpy as np

from rua.harness.sandbox import BoundPatch, PatchError, PatchIR, PatchSandbox, ValidationResult
from rua.providers.base import PlanResponse, PlannerProvider, ProviderError
from rua.skills.registry import BoundGraph, PlanValidationError, SkillRegistry

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.I)
_PY_BLOCK_RE = re.compile(r"```(?:python|py)?\s*([\s\S]*?)```", re.I)


@dataclass(frozen=True, slots=True)
class PendingGraph:
    """Validated Tier 1 or Tier 2 proposal ready for atomic tick-boundary swap."""

    tier: int  # 1 = compose, 2 = micro-patch
    graph: BoundGraph | None
    patch_skill: str | None
    bound_patch: BoundPatch | None
    patch_ir: PatchIR | None
    patch_params: np.ndarray | None
    library_ref_id: str
    capability_version: int
    phase_fence: int
    request_started_s: float
    ready_at_s: float
    adapt_s: float | None
    llm_calls: int
    tokens_in: int
    tokens_out: int
    delta_loc: int
    raw_text: str
    validation: ValidationResult | None = None


@dataclass(slots=True)
class DispatchMetrics:
    """Honest, auditable adaptation telemetry for a single episode."""

    requests_issued: int = 0
    proposals_ready: int = 0
    proposals_committed: int = 0
    proposals_rejected_stale: int = 0
    proposals_failed: int = 0
    tier_used: int = 0  # 0=static S0, 1=Tier 1 compose, 2=Tier 2 micro-patch
    model_activated: bool = False
    activated_ticks: int = 0
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    delta_loc: int = 0
    request_to_ready_s: float | None = None
    request_to_action_s: float | None = None
    adapt_s: float | None = None
    last_error: str = ""
    last_plan: list[Any] | None = None
    last_patch_source: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "requests_issued": self.requests_issued,
            "proposals_ready": self.proposals_ready,
            "proposals_committed": self.proposals_committed,
            "proposals_rejected_stale": self.proposals_rejected_stale,
            "proposals_failed": self.proposals_failed,
            "tier_used": self.tier_used,
            "model_activated": self.model_activated,
            "activated_ticks": self.activated_ticks,
            "llm_calls": self.llm_calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "delta_loc": self.delta_loc,
            "request_to_ready_s": self.request_to_ready_s,
            "request_to_action_s": self.request_to_action_s,
            "adapt_s": self.adapt_s,
            "last_error": self.last_error,
            "last_plan": self.last_plan,
            "last_patch_source": self.last_patch_source,
        }


def extract_json_plan(text: str) -> list[Any]:
    """Extract a Tier 1 JSON/DSL skill composition array from model text."""
    candidates: list[str] = []
    for match in _JSON_BLOCK_RE.finditer(text):
        candidates.append(match.group(1).strip())
    # Also scan lines containing JSON arrays
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            candidates.append(s)
    # Fallback: first '[' to last ']'
    lo, hi = text.find("["), text.rfind("]")
    if 0 <= lo < hi:
        candidates.append(text[lo : hi + 1].strip())

    last_err = "no JSON array found"
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, list) and obj:
                return obj
        except json.JSONDecodeError as exc:
            last_err = exc.msg
    raise PlanValidationError(f"Could not parse Tier 1 JSON plan: {last_err}")


def extract_patch_source(text: str) -> tuple[str, list[float] | None]:
    """Extract `def patch(x, u, p):` source and optional `PARAMS=[...]` from model text."""
    params: list[float] | None = None
    p_match = re.search(r"PARAMS\s*=\s*(\[[^\]]+\])", text)
    if p_match:
        try:
            parsed = json.loads(p_match.group(1))
            if isinstance(parsed, list) and all(isinstance(v, (int, float)) for v in parsed):
                params = [float(v) for v in parsed]
        except json.JSONDecodeError:
            pass

    blocks = [m.group(1).strip() for m in _PY_BLOCK_RE.finditer(text)]
    blocks.append(text.strip())
    for block in blocks:
        idx = block.find("def patch(")
        if idx < 0:
            continue
        lines = block[idx:].splitlines()
        out = [lines[0]]
        for ln in lines[1:]:
            if not ln.strip():
                out.append(ln)
            elif ln.startswith((" ", "\t")):
                out.append(ln)
            else:
                break
        src = "\n".join(out).rstrip() + "\n"
        return src, params
    raise PatchError("No `def patch(x, u, p):` function found in model output")


class Dispatcher:
    """Non-blocking Two-Tier LLM dispatcher preserving continuous 500 Hz S0 execution."""

    def __init__(
        self,
        registry: SkillRegistry,
        provider: PlannerProvider | None = None,
        sandbox: PatchSandbox | None = None,
        *,
        max_retries: int = 1,
        timeout_s: float = 45.0,
        watcher: Any | None = None,
    ) -> None:
        self.registry = registry
        self.provider = provider
        self.sandbox = sandbox or PatchSandbox()
        self.max_retries = max(0, int(max_retries))
        self.timeout_s = float(timeout_s)
        self.watcher = watcher
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rua-v2-dispatch")
        self._future: Future[PendingGraph] | None = None
        self._pending: PendingGraph | None = None
        self._pending_started_s: float | None = None
        self._active_commit_started_s: float | None = None
        self._awaiting_first_action = False
        self.capability_version: int = 0
        self.phase_fence: int = 0
        self.human_takeover: bool = False
        self.library_ref_id: str = "builtin-v2.0"
        self.metrics = DispatchMetrics()

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def is_inflight(self) -> bool:
        return self._future is not None and not self._future.done()

    def wait_and_commit(self, active_graph: BoundGraph, tick: int = 0, timeout_s: float | None = None) -> BoundGraph:
        """Block until the current request completes (used strictly for Prepared Start before t=0)."""
        if self._future is not None:
            try:
                self._future.result(timeout=timeout_s or self.timeout_s)
            except Exception:
                pass
        return self.commit(active_graph, tick)

    def bump_capability_version(self) -> int:
        self.capability_version += 1
        return self.capability_version

    def bump_phase_fence(self, reason: str = "") -> int:
        """Advance causal task-phase epoch, invalidating stale in-flight LLM proposals."""
        self.phase_fence += 1
        self.metrics.events.append({"event": "phase_fence_bump", "fence": self.phase_fence, "reason": reason})
        return self.phase_fence

    def set_human_takeover(self, active: bool) -> None:
        """Gate asynchronous LLM commits during manual operator takeover under the same fence."""
        active_b = bool(active)
        if active_b != self.human_takeover:
            self.human_takeover = active_b
            self.phase_fence += 1
            self.metrics.events.append(
                {"event": "human_takeover", "active": active_b, "fence": self.phase_fence}
            )

    def observe_watcher(self, obs: Any, action: Any) -> str | None:
        """Run optional non-blocking Watcher callback; bump phase_fence on phase transitions."""
        if self.watcher is None:
            return None
        transition = self.watcher(obs, action)
        if transition:
            self.bump_phase_fence(str(transition))
            return str(transition)
        return None

    def _build_tier1_prompt(
        self, task: str, capabilities: dict[str, Any], feedback: dict[str, Any]
    ) -> tuple[str, str]:
        cards = self.registry.search(task, capabilities, limit=8)
        schema = [c.to_compact_dict() for c in cards]
        system = (
            "You are RUA v2.0 Tier 1 Skill Composer. Output ONLY a single-line JSON array "
            "using combinators: pipe, seq, par, select, recover, call. "
            "Format: [\"pipe\", [\"call\", \"skill_name\", {\"param\": val}], ...]. "
            "Chain producers BEFORE consumers in pipe() matching each skill's inputs/outputs ports, "
            "and emit all capabilities.required_outputs channels if specified. "
            "Max 8 skill nodes, max nesting depth 4. Only use skill names and scalar numeric params from the catalog."
        )
        prompt = json.dumps(
            {
                "task": task,
                "capabilities": capabilities,
                "feedback": feedback,
                "skills": schema,
            },
            separators=(",", ":"),
        )
        return system, prompt

    def _build_tier2_prompt(
        self,
        task: str,
        skill_name: str,
        feedback: dict[str, Any],
    ) -> tuple[str, str]:
        card = self.registry.resolve(skill_name)
        slot = card.patch
        if slot is None:
            raise PatchError(f"Skill {skill_name!r} has no PatchSlot")
        feature_map = ", ".join(f"x[{i}]={name}" for i, name in enumerate(slot.features))
        system = (
            "You are RUA v2.0 Tier 2 Micro-Patch Synthesizer. Emit ONLY a pure-NumPy function "
            "`def patch(x, u, p):` (<= 40 LOC, < 2000 B, NO imports, NO loops, NO eval/exec, "
            "NO division; allowed ops: +, -, *, unary -, <, <=, >, >=, np.abs, np.minimum, "
            "np.maximum, np.clip, np.where, np.tanh; x[i] and p[i] non-negative integer-indexed only; "
            "each local variable assigned at most once; return a vector matching u's shape). "
            f"Feature rows: {feature_map}. Output dim={slot.output_dim}, max_abs={list(slot.max_abs)}. "
            "Optionally put `PARAMS=[p0, p1, p2]` on one line immediately before `def patch(x, u, p):`."
        )
        prompt = json.dumps(
            {
                "task": task,
                "target_skill": card.to_compact_dict(),
                "feedback": feedback,
            },
            separators=(",", ":"),
        )
        return system, prompt

    def _run_tier1_job(
        self,
        task: str,
        capabilities: dict[str, Any],
        feedback: dict[str, Any],
        lib_ref: str,
        cap_ver: int,
        phase_fence: int,
        started_s: float,
    ) -> PendingGraph:
        assert self.provider is not None
        system, prompt = self._build_tier1_prompt(task, capabilities, feedback)
        llm_calls = 0
        tok_in = 0
        tok_out = 0
        last_err = ""
        first_adapt_s: float | None = None
        cur_prompt = prompt

        for attempt in range(self.max_retries + 1):
            llm_calls += 1
            resp: PlanResponse = self.provider.generate(
                cur_prompt, system=system, timeout_s=self.timeout_s
            )
            tok_in += int(resp.tokens.get("input", 0) or resp.tokens.get("prompt_tokens", 0))
            tok_out += int(resp.tokens.get("output", 0) or resp.tokens.get("completion_tokens", 0))
            if first_adapt_s is None and resp.ttft_s is not None:
                first_adapt_s = max(0.0, monotonic() - (started_s + resp.ttft_s))
            try:
                plan = extract_json_plan(resp.text)
                graph = self.registry.bind(plan, capabilities, library_ref_id=lib_ref)
                ready_s = monotonic()
                return PendingGraph(
                    tier=1,
                    graph=graph,
                    patch_skill=None,
                    bound_patch=None,
                    patch_ir=None,
                    patch_params=None,
                    library_ref_id=lib_ref,
                    capability_version=cap_ver,
                    phase_fence=phase_fence,
                    request_started_s=started_s,
                    ready_at_s=ready_s,
                    adapt_s=resp.stream_s,
                    llm_calls=llm_calls,
                    tokens_in=tok_in,
                    tokens_out=tok_out,
                    delta_loc=1,
                    raw_text=resp.text,
                )
            except (PlanValidationError, ValueError, KeyError, TypeError) as exc:
                last_err = str(exc)
                cur_prompt = (
                    f"{prompt}\n\nPREVIOUS_ERROR: {last_err}\n"
                    "Fix the JSON plan and output ONLY the single-line JSON array."
                )

        self.metrics.llm_calls += llm_calls
        self.metrics.tokens_in += tok_in
        self.metrics.tokens_out += tok_out
        raise PlanValidationError(f"Tier 1 failed after {llm_calls} calls: {last_err}")

    def _run_tier2_job(
        self,
        task: str,
        skill_name: str,
        feedback: dict[str, Any],
        dry_run_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None,
        lib_ref: str,
        cap_ver: int,
        phase_fence: int,
        started_s: float,
    ) -> PendingGraph:
        assert self.provider is not None
        card = self.registry.resolve(skill_name)
        slot = card.patch
        if slot is None:
            raise PatchError(f"Skill {skill_name!r} has no PatchSlot")

        system, prompt = self._build_tier2_prompt(task, skill_name, feedback)
        llm_calls = 0
        tok_in = 0
        tok_out = 0
        last_err = ""
        cur_prompt = prompt

        for attempt in range(self.max_retries + 1):
            llm_calls += 1
            resp = self.provider.generate(cur_prompt, system=system, timeout_s=self.timeout_s)
            tok_in += int(resp.tokens.get("input", 0) or resp.tokens.get("prompt_tokens", 0))
            tok_out += int(resp.tokens.get("output", 0) or resp.tokens.get("completion_tokens", 0))
            try:
                src, raw_params = extract_patch_source(resp.text)
                ir = self.sandbox.validate(src, slot)
                bound = self.sandbox.bind(ir, slot)
                val = self.sandbox.dry_run(bound, dry_run_frames)
                if not val.ok:
                    raise PatchError(f"Dry-run rejected: {val.reason}")
                p_len = max(ir.max_p_idx + 1, len(slot.param_bounds), 4)
                p_vec = np.ones(p_len, dtype=np.float64)
                if raw_params:
                    for i, v in enumerate(raw_params[:p_len]):
                        if i < len(slot.param_bounds):
                            lo, hi = slot.param_bounds[i]
                            p_vec[i] = float(np.clip(v, lo, hi))
                        else:
                            p_vec[i] = float(np.clip(v, -10.0, 10.0))
                ready_s = monotonic()
                return PendingGraph(
                    tier=2,
                    graph=None,
                    patch_skill=skill_name,
                    bound_patch=bound,
                    patch_ir=ir,
                    patch_params=p_vec,
                    library_ref_id=lib_ref,
                    capability_version=cap_ver,
                    phase_fence=phase_fence,
                    request_started_s=started_s,
                    ready_at_s=ready_s,
                    adapt_s=resp.stream_s,
                    llm_calls=llm_calls,
                    tokens_in=tok_in,
                    tokens_out=tok_out,
                    delta_loc=ir.loc,
                    raw_text=resp.text,
                    validation=val,
                )
            except (PatchError, ValueError, TypeError) as exc:
                last_err = str(exc)
                cur_prompt = (
                    f"{prompt}\n\nCOMPILER_ERROR: {last_err}\n"
                    "Repair `def patch(x, u, p):` strictly following AST and numeric rules."
                )

        self.metrics.llm_calls += llm_calls
        self.metrics.tokens_in += tok_in
        self.metrics.tokens_out += tok_out
        raise PatchError(f"Tier 2 failed after {llm_calls} calls: {last_err}")

    def request_tier1(
        self,
        task: str,
        capabilities: dict[str, Any],
        feedback: dict[str, Any] | None = None,
    ) -> bool:
        """Launch a non-blocking Tier 1 composition request."""
        if self.provider is None or self.human_takeover or (self._future is not None and not self._future.done()):
            return False
        started = monotonic()
        self.metrics.requests_issued += 1
        self._pending_started_s = started
        self._future = self._executor.submit(
            self._run_tier1_job,
            task,
            dict(capabilities),
            dict(feedback or {}),
            self.library_ref_id,
            self.capability_version,
            self.phase_fence,
            started,
        )
        return True

    def request_tier2(
        self,
        task: str,
        skill_name: str,
        feedback: dict[str, Any] | None = None,
        dry_run_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    ) -> bool:
        """Launch a non-blocking Tier 2 micro-patch request."""
        if self.provider is None or self.human_takeover or (self._future is not None and not self._future.done()):
            return False
        started = monotonic()
        self.metrics.requests_issued += 1
        self._pending_started_s = started
        self._future = self._executor.submit(
            self._run_tier2_job,
            task,
            skill_name,
            dict(feedback or {}),
            dry_run_frames,
            self.library_ref_id,
            self.capability_version,
            self.phase_fence,
            started,
        )
        return True

    def poll(self) -> PendingGraph | None:
        """Non-blocking check for a completed, validated proposal (called at tick boundary)."""
        if self._pending is not None:
            return self._pending
        if self._future is None or not self._future.done():
            return None
        fut = self._future
        self._future = None
        try:
            prop = fut.result()
        except (PlanValidationError, PatchError, ProviderError, TimeoutError, Exception) as exc:
            self.metrics.proposals_failed += 1
            self.metrics.last_error = str(exc)
            return None

        self.metrics.llm_calls += prop.llm_calls
        self.metrics.tokens_in += prop.tokens_in
        self.metrics.tokens_out += prop.tokens_out

        # Reject stale proposals if library, capability version, task phase fence, or human takeover changed
        if self.human_takeover:
            self.metrics.proposals_rejected_stale += 1
            self.metrics.events.append({"event": "rejected_human_takeover", "tier": prop.tier})
            return None
        if prop.phase_fence != self.phase_fence:
            self.metrics.proposals_rejected_stale += 1
            self.metrics.events.append({"event": "rejected_phase_fence", "tier": prop.tier})
            return None
        if (
            prop.library_ref_id != self.library_ref_id
            or prop.capability_version != self.capability_version
        ):
            self.metrics.proposals_rejected_stale += 1
            self.metrics.events.append({"event": "rejected_stale", "tier": prop.tier})
            return None

        self.metrics.proposals_ready += 1
        if self.metrics.request_to_ready_s is None:
            self.metrics.request_to_ready_s = prop.ready_at_s - prop.request_started_s
        if self.metrics.adapt_s is None and prop.adapt_s is not None:
            self.metrics.adapt_s = prop.adapt_s
        self._pending = prop
        return prop

    def commit(self, active_graph: BoundGraph, tick: int) -> BoundGraph:
        """Atomically swap in a ready Tier 1 graph or Tier 2 micro-patch at tick boundary."""
        prop = self.poll()
        if prop is None:
            return active_graph
        self._pending = None

        if prop.tier == 1 and prop.graph is not None:
            new_graph = prop.graph
            self.metrics.proposals_committed += 1
            self.metrics.tier_used = max(self.metrics.tier_used, 1)
            self.metrics.delta_loc += prop.delta_loc
            self.metrics.last_plan = new_graph.plan
            self._active_commit_started_s = prop.request_started_s
            self._awaiting_first_action = True
            self.metrics.events.append({"event": "commit_tier1", "tick": tick})
            return new_graph

        if prop.tier == 2 and prop.patch_skill and prop.bound_patch is not None:
            try:
                active_graph.attach_patch(prop.patch_skill, prop.bound_patch, prop.patch_params)
                self.metrics.proposals_committed += 1
                self.metrics.tier_used = 2
                self.metrics.delta_loc += prop.delta_loc
                if prop.patch_ir is not None:
                    self.metrics.last_patch_source = prop.patch_ir.source
                self._active_commit_started_s = prop.request_started_s
                self._awaiting_first_action = True
                self.metrics.events.append(
                    {"event": "commit_tier2", "tick": tick, "skill": prop.patch_skill}
                )
            except PlanValidationError as exc:
                self.metrics.proposals_failed += 1
                self.metrics.last_error = str(exc)
        return active_graph

    def find_patchable_skill(self, graph: BoundGraph, preferred: str | None = None) -> str | None:
        """Return `preferred` if present and patchable in `graph`, else any patchable skill in `graph`."""
        skills = graph.describe().get("skills", [])
        if preferred and preferred in skills:
            try:
                if self.registry.resolve(preferred).patch is not None:
                    return preferred
            except KeyError:
                pass
        for name in skills:
            try:
                if self.registry.resolve(name).patch is not None:
                    return name
            except KeyError:
                continue
        return None

    def record_action_executed(self) -> None:
        """Call immediately after the committed graph/patch executes one live physics tick."""
        if self.metrics.proposals_committed > 0:
            self.metrics.activated_ticks += 1
            if self._awaiting_first_action and self._active_commit_started_s is not None:
                self.metrics.model_activated = True
                if self.metrics.request_to_action_s is None:
                    self.metrics.request_to_action_s = monotonic() - self._active_commit_started_s
                self._awaiting_first_action = False
