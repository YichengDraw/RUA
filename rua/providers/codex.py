"""Optional stdio planner. Each call gets a fresh, read-only ephemeral thread."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import shlex
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Sequence

from .base import PlanResponse, Provider, ProviderError, token_counts


def _send(process, method, params, request_id=None):
    msg = dict(method=method, params=params)
    if request_id is not None:
        msg["id"] = request_id
    process.stdin.write(json.dumps(msg).encode() + b"\n")
    process.stdin.flush()


def _receive(process):
    line = process.stdout.readline()
    at = monotonic()
    if not line:
        raise ProviderError("Planner subprocess exited before completion")
    msg = json.loads(line)
    if "error" in msg:
        raise ProviderError("Planner rejected the request")
    if "method" in msg and "id" in msg:
        raise ProviderError("Unexpected request from planner subprocess")
    return at, msg


def _rpc(process, method, params, request_id):
    _send(process, method, params, request_id)
    while True:
        _, msg = _receive(process)
        if msg.get("id") == request_id:
            return msg["result"]


def _exchange(process, start, model, effort, prompt, images, system):
    _rpc(
        process,
        "initialize",
        {"clientInfo": {"name": "rua", "title": "RUA", "version": "1"}},
        1,
    )
    _send(process, "initialized", {})
    settings = dict(ephemeral=True, sandbox="read-only", approvalPolicy="never")
    if system is not None:
        settings["baseInstructions"] = system
    if model:
        settings["model"] = model
    if effort:
        settings["config"] = {"model_reasoning_effort": effort}
    thread = _rpc(process, "thread/start", settings, 2)
    thread_id = thread["thread"]["id"]
    model = thread.get("model") or model or ""
    parts = [{"type": "text", "text": prompt}]
    parts.extend({"type": "image", "url": u} for u in images)
    turn = dict(threadId=thread_id, input=parts)
    if effort:
        turn["effort"] = effort
    _send(process, "turn/start", turn, 3)
    first = turn_id = final = None
    chunks, tokens = {}, {}
    while True:
        at, msg = _receive(process)
        if msg.get("id") == 3:
            turn_id = msg["result"]["turn"]["id"]
            continue
        method = msg.get("method")
        p = msg.get("params") or {}
        if p.get("threadId") != thread_id:
            continue
        if turn_id and p.get("turnId", turn_id) != turn_id:
            continue
        if method == "error" and not p.get("willRetry"):
            raise ProviderError("Planner turn failed")
        if method == "model/rerouted":
            model = p["toModel"]
        elif method == "thread/tokenUsage/updated":
            tokens = token_counts(p["tokenUsage"]["last"])
        elif method in (
            "item/agentMessage/delta",
            "item/reasoning/summaryTextDelta",
            "item/reasoning/textDelta",
            "item/plan/delta",
        ) and p.get("delta"):
            if first is None:
                first = at
            if method == "item/agentMessage/delta":
                chunks.setdefault(p["itemId"], []).append(p["delta"])
        elif method in ("item/started", "item/completed"):
            item = p["item"]
            if item["type"] not in ("agentMessage", "userMessage", "reasoning", "plan"):
                raise ProviderError("Planner attempted a non-text action")
            if method == "item/completed" and item["type"] == "agentMessage":
                final = item
        elif method == "turn/completed":
            if turn_id and p["turn"].get("id", turn_id) != turn_id:
                continue
            if (
                p["turn"]["status"] != "completed"
                or not final
                or not final["text"].strip()
            ):
                raise ProviderError("Planner turn did not produce a complete answer")
            stream = chunks.get(final["id"])
            if stream and "".join(stream).strip() != final["text"].strip():
                raise ProviderError("Stream and completed message disagree")
            return PlanResponse(
                text=final["text"],
                model=model,
                provider="codex",
                ttft_s=first - start if first is not None else None,
                stream_s=at - first if first is not None else None,
                request_to_done_s=at - start,
                tokens=tokens,
                raw_meta={"effort": thread.get("reasoningEffort") or effort},
            )


class CodexCLIProvider(Provider):
    """Explicitly opt in to a local CLI supporting the app-server stdio protocol.

    Supply an argument vector or set RUA_CODEX_COMMAND to the executable
    and arguments. Environment variables are inherited.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        effort: str | None = None,
        command: Sequence[str] | None = None,
    ):
        self.model = model or os.getenv("RUA_MODEL")
        self.effort = effort or os.getenv("RUA_CODEX_EFFORT")
        if command is None:
            command = shlex.split(os.getenv("RUA_CODEX_COMMAND", ""))
        if isinstance(command, str):
            raise ValueError("command must be an argument sequence")
        self.command = tuple(command)

    def generate(
        self,
        prompt: str,
        *,
        images: Sequence[str] = (),
        system: str | None = None,
        timeout_s: float = 120.0,
    ) -> PlanResponse:
        self._check(images, timeout_s)
        if not self.command:
            raise ValueError("Supply a stdio command or set RUA_CODEX_COMMAND")
        start = monotonic()
        try:
            with (
                TemporaryDirectory() as cwd,
                ThreadPoolExecutor(max_workers=1) as worker,
            ):
                with subprocess.Popen(
                    self.command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    cwd=cwd,
                ) as process:
                    try:
                        result = worker.submit(
                            _exchange,
                            process,
                            start,
                            self.model,
                            self.effort,
                            prompt,
                            images,
                            system,
                        )
                        return result.result(
                            timeout=max(0, start + timeout_s - monotonic())
                        )
                    finally:
                        if process.poll() is None:
                            process.terminate()
                            try:
                                process.wait(timeout=0.25)
                            except subprocess.TimeoutExpired:
                                process.kill()
        except TimeoutError:
            raise TimeoutError("Planner subprocess timed out") from None
        except OSError:
            raise ProviderError("Could not run planner subprocess") from None
        except (ValueError, KeyError, AttributeError, TypeError):
            raise ProviderError("Invalid planner subprocess response") from None
