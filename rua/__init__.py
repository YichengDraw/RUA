"""RUA. Drop-in universal single- and dual-arm manipulation engine with bounded agent programs."""

__version__ = "1.3.0"

__all__ = [
    "AgenticSession",
    "BimanualCoordinator",
    "DualArmCollisionChecker",
    "Session",
    "UniversalGraspPlaceEngine",
    "UniversalManipulationEngine",
    "__version__",
    "compile_pipeline",
    "list_hals",
    "make_hal",
    "register_hal",
    "render_studio_html",
    "serve_studio",
    "summarize_scene",
]


def __getattr__(name: str):
    if name == "Session":
        from .sdk import Session

        return Session
    if name in {"AgenticSession", "summarize_scene"}:
        from . import agentic

        return getattr(agentic, name)
    if name in {"BimanualCoordinator", "DualArmCollisionChecker"}:
        from . import bimanual

        return getattr(bimanual, name)
    if name in {"render_studio_html", "serve_studio"}:
        from . import studio

        return getattr(studio, name)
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
