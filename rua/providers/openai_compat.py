"""Chat Completions via stdlib HTTP, with SSE and ordinary JSON responses."""

from __future__ import annotations

import http.client
import json
import os
from time import monotonic
from typing import Sequence
import urllib.error
import urllib.request
from urllib.parse import urlsplit, urlunsplit

from .base import PlanResponse, Provider, ProviderError, token_counts


def _endpoint(base_url: str) -> str:
    url = urlsplit(base_url)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
    ):
        raise ValueError("Supply an HTTP(S) API root via base_url or RUA_BASE_URL")
    path = url.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return urlunsplit(url._replace(path=path, fragment=""))


def _messages(prompt, images, system):
    messages = []
    if system is not None:
        messages.append(dict(role="system", content=system))
    content = prompt
    if images:
        content = [dict(type="text", text=prompt)]
        content.extend(dict(type="image_url", image_url={"url": url}) for url in images)
    messages.append(dict(role="user", content=content))
    return messages


def _events(response, deadline):
    """Yield (event time, payload). None denotes a non-streamed reply."""
    data = []
    first = True
    for raw in response:
        at = monotonic()
        if at > deadline:
            raise TimeoutError("Planner request timed out")
        line = raw.decode("utf-8-sig").rstrip("\r\n")
        if first and line.strip():
            first = False
            if line.lstrip().startswith("{"):
                yield None, line + response.read().decode("utf-8")
                return
        if line == "data" or line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line and data:
            yield at, "\n".join(data)
            data.clear()
    if data:
        yield monotonic(), "\n".join(data)


def _parse(response, model, start, deadline):
    text, tokens = [], {}
    first = None
    finished = False
    for at, payload in _events(response, deadline):
        if not payload.strip():
            continue
        if payload.strip() == "[DONE]":
            finished = True
            break
        event = json.loads(payload)
        if not isinstance(event, dict) or event.get("error"):
            raise ProviderError("Planner returned an error event")
        if first is None:
            first = at
        if isinstance(event.get("model"), str):
            model = event["model"]
        tokens.update(token_counts(event.get("usage")))
        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                continue
            reason = choice.get("finish_reason")
            if reason in ("length", "content_filter", "tool_calls", "function_call"):
                raise ProviderError("Planner did not complete a text response")
            finished |= at is None or bool(reason)
            msg = choice.get("delta") or choice.get("message") or {}
            content = msg.get("content")
            if isinstance(content, str):
                text.append(content)
            elif isinstance(content, list):
                text.extend(p["text"] for p in content if p.get("type") == "text")
    end = monotonic()
    if end > deadline:
        raise TimeoutError("Planner request timed out")
    if not finished or not "".join(text).strip():
        raise ProviderError("Planner response was empty or incomplete")
    return PlanResponse(
        text="".join(text),
        provider="openai_compatible",
        model=model,
        ttft_s=first - start if first is not None else None,
        stream_s=end - first if first is not None else None,
        request_to_done_s=end - start,
        tokens=tokens,
        raw_meta={"streamed": first is not None},
    )


class OpenAICompatibleProvider(Provider):
    """Pass the API root including the version prefix, or the complete endpoint.

    Set api_key="" for a local anonymous endpoint even when an API key is
    present in the environment. include_usage=False omits stream_options.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        stream: bool = True,
        include_usage: bool = True,
    ):
        self.model = model or os.getenv("RUA_MODEL")
        if not self.model:
            raise ValueError("Supply model or RUA_MODEL")
        self._url = _endpoint(base_url or os.getenv("RUA_BASE_URL", ""))
        self._key = (
            api_key
            if api_key is not None
            else (os.getenv("RUA_API_KEY") or os.getenv("OPENAI_API_KEY"))
        )
        self.stream = stream
        self.include_usage = include_usage

    def generate(
        self,
        prompt: str,
        *,
        images: Sequence[str] = (),
        system: str | None = None,
        timeout_s: float = 120.0,
    ) -> PlanResponse:
        self._check(images, timeout_s)
        start = monotonic()
        body = dict(
            model=self.model,
            messages=_messages(prompt, images, system),
            stream=self.stream,
        )
        if self.stream and self.include_usage:
            body["stream_options"] = {"include_usage": True}
        req = urllib.request.Request(
            self._url,
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream, application/json"
                if self.stream
                else "application/json",
            },
        )
        if self._key:
            req.add_unredirected_header("Authorization", "Bearer " + self._key)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as response:
                return _parse(response, self.model, start, start + timeout_s)
        except urllib.error.HTTPError as exc:
            exc.close()
            raise ProviderError(f"Planner HTTP status {exc.code}") from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise TimeoutError("Planner request timed out") from None
            raise ProviderError("Could not reach planner endpoint") from None
        except TimeoutError:
            raise TimeoutError("Planner request timed out") from None
        except (OSError, http.client.HTTPException):
            raise ProviderError("Planner connection failed") from None
        except (ValueError, KeyError, AttributeError, TypeError):
            raise ProviderError("Invalid planner response") from None
