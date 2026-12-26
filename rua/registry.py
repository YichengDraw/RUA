"""In-process HAL registration and lazy discovery via the rua.adapters group."""

from collections.abc import Callable
from importlib import metadata
from threading import RLock
from typing import TypeVar, overload

from .hal import DummyTableHAL, RobotCapabilities, RobotHAL

_Factory = TypeVar("_Factory", bound=Callable[..., RobotHAL])
_factories: dict[str, Callable[..., RobotHAL]] = {"dummy": DummyTableHAL}
_lock = RLock()


@overload
def register_hal(name: str) -> Callable[[_Factory], _Factory]: ...


@overload
def register_hal(name: str, factory: _Factory) -> _Factory: ...


def register_hal(name, factory=None):
    """Register a factory directly or as a decorator. Never replace a driver."""
    if not isinstance(name, str) or not name or name != name.strip():
        raise ValueError("HAL name must be a nonempty string without outer spaces")

    def register(create):
        if not callable(create):
            raise TypeError("HAL factory must be callable")
        with _lock:
            if name in _factories and _factories[name] is not create:
                raise ValueError(f"HAL {name!r} already registered")
            _factories[name] = create
        return create

    return register if factory is None else register(factory)


def list_hals() -> tuple[str, ...]:
    """List names without importing plugin modules."""
    names = {ep.name for ep in metadata.entry_points(group="rua.adapters")}
    with _lock:
        return tuple(sorted(names.union(_factories)))


def make_hal(name: str, **kwargs) -> RobotHAL:
    """Prefer local registrations and load only a requested external HAL."""
    with _lock:
        factory = _factories.get(name)
    if factory is None:
        matches = [
            ep for ep in metadata.entry_points(group="rua.adapters") if ep.name == name
        ]
        if not matches:
            raise KeyError(f"Unknown HAL {name!r}")
        if len(matches) > 1:
            raise ValueError(f"Multiple rua.adapters entry points for {name!r}")
        factory = matches[0].load()
        if not callable(factory):
            raise TypeError(f"Entry point {name!r} is not a HAL factory")
    hal = factory(**kwargs)
    if not isinstance(hal, RobotHAL) or not isinstance(
        hal.capabilities, RobotCapabilities
    ):
        raise TypeError(f"Factory {name!r} did not return a RobotHAL")
    return hal
