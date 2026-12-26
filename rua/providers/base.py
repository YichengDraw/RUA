"""The planning boundary has no runtime or simulator dependencies."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class PlanResponse:
    text: str
    model: str
    provider: str
    ttft_s: float | None
    stream_s: float | None
    request_to_done_s: float
    tokens: dict[str, int] = field(default_factory=dict)
    raw_meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class PlannerProvider(Protocol):
    def generate(
        self,
        prompt: str,
        *,
        images: Sequence[str] = (),
        system: str | None = None,
        timeout_s: float = 120.0,
    ) -> PlanResponse: ...

    def close(self) -> None: ...


class ProviderError(RuntimeError):
    """Generation failed. Provider payloads and credentials stay out of errors."""


class Provider:
    """Shared lifecycle for providers that hold resources only during generate()."""

    _closed = False

    def _check(self, images: Sequence[str], timeout_s: float) -> None:
        if self._closed:
            raise ProviderError("Provider is closed")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        if isinstance(images, str) or any(
            not isinstance(x, str) or not x for x in images
        ):
            raise ValueError("Expected a sequence of nonempty image URLs")

    def close(self) -> None:
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def token_counts(usage: object) -> dict[str, int]:
    if not isinstance(usage, dict):
        return {}
    return {k: v for k, v in usage.items() if type(v) is int}
