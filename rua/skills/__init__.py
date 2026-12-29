"""RUA v2.0.0 S0 Atomic Skills Library: Code-as-S0-Atomic-Skills across 5 physical species.

Zone 1 pure stdlib + NumPy package.
"""

from __future__ import annotations

from .aerial import register_aerial_skills
from .cache import (
    LibraryRef,
    PromotionError,
    SkillArtifact,
    SkillCache,
    ValidationEvidence,
    canonical_digest,
)
from .card import Action, Observation, Param, PatchSlot, Port, S0Skill, SkillCard, SkillState
from .dexterous import register_dexterous_skills
from .dynamic import register_dynamic_skills, solve_dare_pure_numpy
from .faults import register_fault_skills
from .locomotion import register_locomotion_skills
from .registry import BoundGraph, PlanValidationError, SkillRegistry


def default_skill_registry() -> SkillRegistry:
    """Construct a SkillRegistry pre-populated with all built-in RUA v2.0 S0 atomic skills."""
    reg = SkillRegistry()
    register_fault_skills(reg)
    register_dexterous_skills(reg)
    register_dynamic_skills(reg)
    register_aerial_skills(reg)
    register_locomotion_skills(reg)
    return reg


def skill_byte_summary(registry: SkillRegistry | None = None) -> dict[str, int]:
    """Return declared core reflex byte footprint per built-in S0 atomic skill."""
    reg = default_skill_registry() if registry is None else registry
    return {card.name: int(card.core_bytes) for card in reg.list_cards()}


__all__ = [
    "Action",
    "BoundGraph",
    "LibraryRef",
    "Observation",
    "Param",
    "PatchSlot",
    "PlanValidationError",
    "Port",
    "PromotionError",
    "S0Skill",
    "SkillArtifact",
    "SkillCache",
    "SkillCard",
    "SkillRegistry",
    "SkillState",
    "ValidationEvidence",
    "canonical_digest",
    "default_skill_registry",
    "register_aerial_skills",
    "register_dexterous_skills",
    "register_dynamic_skills",
    "register_fault_skills",
    "register_locomotion_skills",
    "skill_byte_summary",
    "solve_dare_pure_numpy",
]
