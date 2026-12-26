"""Small public entry point. Driver and planner ownership stays with the session."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue
from threading import Lock
from time import monotonic_ns
from typing import Callable, Sequence

from .client import LiveRun, standby
from .events import public_event
from .hal import RobotHAL, RobotObservation
from .primitives import PrimitiveRegistry, default_registry
from .providers import PlannerProvider
from .receipts import save
from .registry import make_hal


class Session:
    """Use a dedicated planning thread and one live control loop.

    One session owns its HAL and provider. A different thread may send events
    while run() is active. The HAL only receives commands on the run thread.
    """

    def __init__(
        self,
        *,
        provider: PlannerProvider,
        hal: RobotHAL | str = "dummy",
        registry: PrimitiveRegistry | None = None,
        stabilize=standby,
        compile_retries: int = 1,
    ):
        if not isinstance(provider, PlannerProvider):
            raise TypeError("pass a PlannerProvider")
        driver = make_hal(hal) if isinstance(hal, str) else hal
        if not isinstance(driver, RobotHAL):
            raise TypeError("pass a RobotHAL or registered HAL name")
        if not driver.capabilities.live_physics:
            raise ValueError("a live HAL is required")
        if type(compile_retries) is not int or compile_retries < 0:
            raise ValueError("compile_retries must be a non-negative integer")
        self.provider = provider
        self.hal = driver
        self.registry = default_registry() if registry is None else registry
        self.stabilize = stabilize
        self.compile_retries = compile_retries
        self.inbox = None
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="rua-planning"
        )
        self._running = Lock()
        self._closed = False

    def emit(self, event: dict):
        """Queue one observation or task amendment from another thread."""
        if self._closed:
            raise RuntimeError("session closed")
        inbox = self.inbox
        if inbox is None:
            raise RuntimeError("events require an active run")
        inbox.put((monotonic_ns(), public_event(event)))

    def run(
        self,
        instruction: str,
        *,
        images: Sequence[str] = (),
        system: str | None = None,
        seed: int | None = None,
        reset: bool = False,
        timeout_s: float = 120.0,
        max_steps: int = 10000,
        monitor: Callable[[RobotObservation], dict | None] | None = None,
        verify: Callable[[RobotObservation], bool] | None = None,
        receipt: str | Path | None = None,
        compile_retries: int | None = None,
    ) -> dict:
        """Execute a program on the current state. Only reset when requested.

        Without verify, success measures program completion. With verify it
        also requires a passing check of the next live observation.
        """
        if self._closed:
            raise RuntimeError("session closed")
        if not self._running.acquire(blocking=False):
            raise RuntimeError("session already running")
        try:
            if receipt is not None and Path(receipt).exists():
                raise FileExistsError(receipt)
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("instruction must be nonempty text")
            if isinstance(images, str):
                raise ValueError("images must be a sequence of image URLs")
            if seed is not None and type(seed) is not int:
                raise ValueError("seed must be an integer")
            self.inbox = SimpleQueue()
            job = LiveRun(
                self,
                timeout_s=timeout_s,
                max_steps=max_steps,
                monitor=monitor,
                verify=verify,
                compile_retries=compile_retries,
            )
            result = job.execute(
                instruction, images=images, system=system, seed=seed, reset=reset
            )
            if receipt is not None:
                save(receipt, result)
            return result
        finally:
            self.inbox = None
            self._running.release()

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.hal.close()
        finally:
            self.executor.shutdown(wait=False, cancel_futures=True)
            self.provider.close()

    def __enter__(self):
        return self

    def __exit__(self, *errors):
        self.close()
