"""Zero-privilege simulator HAL bridges and realistic RGB-D noise models.

All simulator packages (MuJoCo, ManiSkill, Gymnasium) are imported lazily on use
so importing ``rua.sim`` requires only stdlib and NumPy.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "DepthNoiseConfig",
    "RealisticDepthNoise",
    "MuJoCoHAL",
    "ManiSkillHAL",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DepthNoiseConfig": (".noise", "DepthNoiseConfig"),
    "RealisticDepthNoise": (".noise", "RealisticDepthNoise"),
    "MuJoCoHAL": (".mujoco_hal", "MuJoCoHAL"),
    "ManiSkillHAL": (".maniskill_hal", "ManiSkillHAL"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
