"""RUA. Drop-in universal single-arm manipulation engine with bounded agent programs."""

__version__ = "0.3.0"

__all__ = [
    "Session",
    "UniversalGraspPlaceEngine",
    "UniversalManipulationEngine",
    "__version__",
    "compile_pipeline",
    "list_hals",
    "make_hal",
    "register_hal",
]


def __getattr__(name: str):
    if name == "Session":
        from .sdk import Session

        return Session
    if name in {"UniversalGraspPlaceEngine", "UniversalManipulationEngine"}:
        from . import engine

        return getattr(engine, name)
    if name == "compile_pipeline":
        from .program import compile_pipeline

        return compile_pipeline
    if name in {"make_hal", "register_hal", "list_hals"}:
        from . import registry

        return getattr(registry, name)
    raise AttributeError(name)
