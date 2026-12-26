"""Inspectable one-tick policies. Importing this module registers no global state."""

from .base import ControlOutput, MicroPolicy, PrimitiveRegistry, PrimitiveSpec
from .joints import Grip, Hold, MoveJoint


def default_registry() -> PrimitiveRegistry:
    """Create a fresh built-in set that can be extended per session."""
    registry = PrimitiveRegistry()
    for policy in (Hold, MoveJoint, Grip):
        registry.register(policy)
    return registry


__all__ = [
    "ControlOutput", "MicroPolicy", "PrimitiveRegistry", "PrimitiveSpec",
    "Grip", "Hold", "MoveJoint", "default_registry",
]
