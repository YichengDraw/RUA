"""RUA. Drop-in universal grasp and place engine with bounded agent programs."""

__version__ = "0.2.1"

__all__ = [
    "__version__",
    "Session",
    "UniversalGraspPlaceEngine",
    "compile_pipeline",
    "make_hal",
    "register_hal",
    "list_hals",
]


def __getattr__(name: str):
    if name == "Session":
        from .sdk import Session

        return Session
    if name == "UniversalGraspPlaceEngine":
        from .engine import UniversalGraspPlaceEngine

        return UniversalGraspPlaceEngine
    if name == "compile_pipeline":
        from .program import compile_pipeline

        return compile_pipeline
    if name in {"make_hal", "register_hal", "list_hals"}:
        from . import registry

        return getattr(registry, name)
    raise AttributeError(name)
