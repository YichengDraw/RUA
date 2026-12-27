"""Paired manipulation over a sensor-only joint-position HAL."""

from .collision import DualArmCollisionChecker
from .coordinator import BimanualCoordinator, BimanualTrace

__all__ = ["BimanualCoordinator", "BimanualTrace", "DualArmCollisionChecker", "DualArmMuJoCoHAL"]


def __getattr__(name: str):
    if name == "DualArmMuJoCoHAL":
        from .dual_hal import DualArmMuJoCoHAL

        return DualArmMuJoCoHAL
    raise AttributeError(name)
