"""Unified 3-Paradigm Multi-Model Evaluation Protocol for RUA v2.0.0 (G12-G15).

Supports:
  - static_s0:   Frozen unadapted S0 skill baseline (0 LLM calls)
  - rua_tier1:   S0 Atomic Skills + asynchronous Tier 1 JSON/DSL composition
  - rua_v2:      S0 Atomic Skills + asynchronous Tier 1 + Tier 2 AST micro-patch (<=40 LOC)
  - scratch_llm: Scratch-Coding LLM (no S0 Skill Library; restricted safe Python sandbox,
                 evaluated under fair Prepared Start AND Cold Start timing!)

Provides canonical SHA-256 receipt serialization and exact Section 7.3 metrics.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
from time import monotonic, perf_counter_ns, sleep
from typing import Any, Callable

import numpy as np

from rua.harness.dispatcher import Dispatcher, extract_json_plan, extract_patch_source
from rua.harness.sandbox import PatchSandbox
from rua.providers.base import PlannerProvider, ProviderError
from rua.providers.codex import CodexCLIProvider
from rua.providers.mock import MockProvider
from rua.providers.openai_compat import OpenAICompatibleProvider

MENAGERIE_DEFAULT = Path.home() / "mujoco_menagerie"
_PY_BLOCK_RE = re.compile(r"```(?:python|py)?\s*([\s\S]*?)```", re.I)


def menagerie_root() -> Path:
    env = os.getenv("RUA_MENAGERIE_DIR")
    if env:
        return Path(env).expanduser()
    return MENAGERIE_DEFAULT


def build_provider(
    provider_kind: str,
    model: str | None = None,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    mock_responses: list[str] | None = None,
    effort: str | None = None,
) -> PlannerProvider | None:
    """Build a live or deterministic PlannerProvider for benchmark trials."""
    kind = (provider_kind or "none").lower()
    if kind in ("none", "static"):
        return None
    if kind == "mock":
        return MockProvider(mock_responses or ["[]"], model=model or "mock-v2")
    if kind in ("openai", "openai-compatible", "dashscope", "http", "bridge"):
        return OpenAICompatibleProvider(
            model=model or os.getenv("RUA_MODEL") or "gpt-6.3-astra",
            base_url=base_url or os.getenv("RUA_BASE_URL"),
            api_key=api_key if api_key is not None else os.getenv("RUA_API_KEY", ""),
            stream=False,
            include_usage=False,
        )
    if kind == "codex":
        return CodexCLIProvider(model=model, effort=effort)
    raise ValueError(f"Unsupported provider kind: {provider_kind!r}")


class ScratchControllerSandbox:
    """Isolated pure-NumPy sandbox for Paradigm A (Scratch-Coding LLM baseline).

    Allows general pure-NumPy control code (`def step(obs, state): -> np.ndarray`)
    without imports of os/sys/subprocess/mujoco/open or file/network access,
    so Scratch-Coding gets a fair, unrestricted algorithmic budget (not limited
    to 40 LOC) while remaining strictly zero-privilege and safe.
    """

    FORBIDDEN_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith)
    FORBIDDEN_NAMES = frozenset(
        {
            "open",
            "eval",
            "exec",
            "compile",
            "__import__",
            "getattr",
            "setattr",
            "delattr",
            "globals",
            "locals",
            "vars",
            "breakpoint",
            "input",
            "os",
            "sys",
            "subprocess",
            "mujoco",
        }
    )

    @classmethod
    def extract_code(cls, text: str) -> str:
        blocks = [m.group(1).strip() for m in _PY_BLOCK_RE.finditer(text)]
        blocks.append(text.strip())
        for b in blocks:
            if "def step(" in b:
                return b
        raise ValueError("No `def step(obs, state):` found in Scratch-Coding output")

    @classmethod
    def compile_step_fn(cls, raw_text: str) -> tuple[Callable[[dict[str, Any], dict[str, Any]], np.ndarray], int]:
        code = cls.extract_code(raw_text)
        # Strip harmless `import numpy as np` / `import math` lines so LLMs aren't penalized for boilerplate
        clean_lines = []
        for ln in code.splitlines():
            s = ln.strip()
            if s in ("import numpy as np", "import math", "import numpy"):
                continue
            clean_lines.append(ln)
        cleaned = "\n".join(clean_lines)
        tree = ast.parse(cleaned)
        for node in ast.walk(tree):
            if isinstance(node, cls.FORBIDDEN_NODES):
                raise ValueError(f"Disallowed syntax in scratch controller: {type(node).__name__}")
            if isinstance(node, ast.Name) and node.id in cls.FORBIDDEN_NAMES:
                raise ValueError(f"Disallowed identifier in scratch controller: {node.id}")
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                raise ValueError(f"Disallowed dunder access in scratch controller: {node.attr}")

        safe_builtins = {
            "abs": abs,
            "min": min,
            "max": max,
            "sum": sum,
            "len": len,
            "range": range,
            "enumerate": enumerate,
            "zip": zip,
            "float": float,
            "int": int,
            "bool": bool,
            "list": list,
            "tuple": tuple,
            "dict": dict,
            "round": round,
            "isinstance": isinstance,
            "all": all,
            "any": any,
            "True": True,
            "False": False,
            "None": None,
        }
        ns: dict[str, Any] = {"__builtins__": safe_builtins, "np": np, "numpy": np, "math": math}
        compiled = compile(tree, "<scratch_llm>", "exec")
        exec(compiled, ns, ns)  # noqa: S102  (benchmarks/ only, never inside rua/)
        fn = ns.get("step")
        if not callable(fn):
            raise ValueError("Scratch controller did not define callable `step(obs, state)`")
        loc = sum(1 for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#"))
        return fn, loc


def run_scratch_synthesis(
    provider: PlannerProvider,
    task_spec: str,
    obs_schema: dict[str, str],
    action_dim: int,
    action_bounds: tuple[float, float],
    *,
    max_retries: int = 1,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Ask a Scratch-Coding LLM to write a 500 Hz pure-NumPy `def step(obs, state):` controller."""
    system = (
        "You are writing a standalone 500 Hz pure-NumPy robotics controller from scratch "
        "(no external libraries other than `np` and `math`, which are pre-imported). "
        "Define `def step(obs, state):` returning a 1D numpy array of length "
        f"{action_dim} with values in [{action_bounds[0]}, {action_bounds[1]}]. "
        "`obs` is a dict of numpy arrays/floats, `state` is a persistent mutable dict across ticks. "
        "Output ONLY a ```python ... ``` code block containing `def step(obs, state):`."
    )
    prompt = json.dumps(
        {
            "task": task_spec,
            "dt_s": 0.002,
            "obs_keys": obs_schema,
            "action_dim": action_dim,
            "action_bounds": list(action_bounds),
        },
        indent=2,
    )
    t0 = monotonic()
    llm_calls = 0
    tok_in = 0
    tok_out = 0
    last_err = ""
    cur_prompt = prompt
    for _ in range(max_retries + 1):
        llm_calls += 1
        try:
            resp = provider.generate(cur_prompt, system=system, timeout_s=timeout_s)
            tok_in += int(resp.tokens.get("input", 0) or resp.tokens.get("prompt_tokens", 0))
            tok_out += int(resp.tokens.get("output", 0) or resp.tokens.get("completion_tokens", 0))
            fn, loc = ScratchControllerSandbox.compile_step_fn(resp.text)
            return {
                "ok": True,
                "fn": fn,
                "loc": loc,
                "source": ScratchControllerSandbox.extract_code(resp.text),
                "request_to_ready_s": monotonic() - t0,
                "adapt_s": resp.stream_s,
                "llm_calls": llm_calls,
                "tokens_in": tok_in,
                "tokens_out": tok_out,
                "error": "",
            }
        except Exception as exc:
            last_err = str(exc)
            cur_prompt = f"{prompt}\n\nPREVIOUS_ERROR: {last_err}\nFix `def step(obs, state):`."
    return {
        "ok": False,
        "fn": None,
        "loc": 0,
        "request_to_ready_s": monotonic() - t0,
        "adapt_s": None,
        "llm_calls": llm_calls,
        "tokens_in": tok_in,
        "tokens_out": tok_out,
        "error": last_err,
    }


def pace_if_inflight(dispatcher: Dispatcher | None, tick_start_s: float, dt_s: float = 0.002) -> None:
    """Pace simulation to true 1x real-time while a live async LLM call is in flight.

    Never pauses physics! Prevents faster-than-real-time CPU execution from ending
    a 10 s physical episode in 1.2 s before a live LLM can even finish a 2 s reply.
    """
    if dispatcher is None or not dispatcher.is_inflight():
        return
    rem = dt_s - (monotonic() - tick_start_s)
    if rem > 0.0002:
        sleep(rem)


def step_timing_stats(step_us_list: list[float], budget_us: float = 2000.0) -> dict[str, Any]:
    if not step_us_list:
        return {
            "step_us_p50": 0.0,
            "step_us_p95": 0.0,
            "step_us_p99": 0.0,
            "step_us_max": 0.0,
            "deadline_miss_rate": 0.0,
        }
    arr = np.asarray(step_us_list, dtype=np.float64)
    return {
        "step_us_p50": round(float(np.percentile(arr, 50)), 2),
        "step_us_p95": round(float(np.percentile(arr, 95)), 2),
        "step_us_p99": round(float(np.percentile(arr, 99)), 2),
        "step_us_max": round(float(np.max(arr)), 2),
        "deadline_miss_rate": round(float(np.mean(arr > budget_us)), 6),
    }


def summarize_v20_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact Section 7.2 & 7.3 aggregate metrics from episode records."""
    n = len(trials)
    if n == 0:
        return {"trials": 0, "physical_sr": 0.0, "qualified_sr": 0.0}

    def _mean(key: str) -> float | None:
        vals = [float(t[key]) for t in trials if t.get(key) is not None]
        return None if not vals else round(float(np.mean(vals)), 4)

    def _rate(key: str) -> float:
        return round(float(np.mean([1.0 if t.get(key) else 0.0 for t in trials])), 4)

    by_cond: dict[str, list[dict[str, Any]]] = {}
    for t in trials:
        by_cond.setdefault(str(t.get("condition", "default")), []).append(t)

    cond_summary = {
        cond: {
            "trials": len(rows),
            "physical_sr": round(float(np.mean([1.0 if r.get("physical_success") else 0.0 for r in rows])), 4),
            "qualified_sr": round(float(np.mean([1.0 if r.get("qualified_success") else 0.0 for r in rows])), 4),
            "model_activation_rate": round(float(np.mean([1.0 if r.get("model_activated") else 0.0 for r in rows])), 4),
        }
        for cond, rows in sorted(by_cond.items())
    }
    # Equal-weight macro average across conditions (Blueprint Section 7.2)
    macro_phys = round(float(np.mean([c["physical_sr"] for c in cond_summary.values()])), 4)
    macro_qual = round(float(np.mean([c["qualified_sr"] for c in cond_summary.values()])), 4)

    return {
        "trials": n,
        "physical_sr": _rate("physical_success"),
        "qualified_sr": _rate("qualified_success"),
        "macro_physical_sr": macro_phys,
        "macro_qualified_sr": macro_qual,
        "model_activation_rate": _rate("model_activated"),
        "mean_request_to_ready_s": _mean("request_to_ready_s"),
        "mean_request_to_action_s": _mean("request_to_action_s"),
        "mean_llm_calls": _mean("llm_calls"),
        "mean_tokens_in": _mean("tokens_in"),
        "mean_tokens_out": _mean("tokens_out"),
        "mean_delta_loc": _mean("delta_loc"),
        "mean_step_us_p95": _mean("step_us_p95"),
        "max_step_us": max((float(t.get("step_us_max", 0.0)) for t in trials), default=0.0),
        "mean_deadline_miss_rate": _mean("deadline_miss_rate"),
        "total_patch_overruns": int(sum(int(t.get("patch_overrun_count", 0)) for t in trials)),
        "mean_fault_detection_ms": _mean("fault_detection_ms"),
        "mean_reuse_rate": _mean("reuse_rate"),
        "by_condition": cond_summary,
    }


def canonical_receipt_sha256(payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_v20_receipt(path: str | Path, payload: dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    record = dict(payload)
    record["receipt_sha256"] = canonical_receipt_sha256(record)
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return out
