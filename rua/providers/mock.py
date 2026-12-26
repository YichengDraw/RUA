"""A finite script of planner answers for reproducible offline sessions."""

from __future__ import annotations

from time import monotonic
from typing import Iterable, Sequence

from .base import PlanResponse, Provider, ProviderError


class MockProvider(Provider):
    def __init__(self, responses: Iterable[str], *, model: str | None = None):
        self.model = model or "mock"
        self._responses = iter([responses] if isinstance(responses, str) else responses)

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
        try:
            text = next(self._responses)
        except StopIteration:
            raise ProviderError("Mock response script exhausted") from None
        if not isinstance(text, str):
            raise TypeError("Mock responses must be strings")
        return PlanResponse(text, self.model, "mock", None, None, monotonic() - start)
