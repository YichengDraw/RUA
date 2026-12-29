"""RUA. Drop-in universal single- and dual-arm manipulation engine with S0 atomic skills and Two-Tier Physical Harness."""

__version__ = "2.0.0"

__all__ = [
    "AgenticSession",
    "BimanualCoordinator",
    "BoundGraph",
    "BoundPatch",
    "Dispatcher",
    "DualArmCollisionChecker",
    "Forge",
    "LibraryRef",
    "PatchSandbox",
    "Session",
    "SkillCache",
    "SkillCard",
    "SkillRegistry",
    "UniversalGraspPlaceEngine",
    "UniversalManipulationEngine",
    "__version__",
    "compile_pipeline",
    "default_skill_registry",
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
    if name in {"BoundGraph", "LibraryRef", "SkillCache", "SkillCard", "SkillRegistry", "default_skill_registry"}:
        from . import skills

        return getattr(skills, name)
    if name in {"BoundPatch", "Dispatcher", "Forge", "PatchSandbox"}:
        from . import harness

        return getattr(harness, name)
    raise AttributeError(name)
