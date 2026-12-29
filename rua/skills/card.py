"""S0 Atomic Skill contracts: typed SkillCards, observations, states, and actions.

Zone 1 pure stdlib + NumPy module. No simulator, CV, ML, or I/O dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

SkillStatus = Literal["running", "done", "failed"]


@dataclass(frozen=True, slots=True)
class Port:
    """Typed signal port declared on a SkillCard."""

    name: str
    shape: tuple[int | str, ...]
    dtype: str = "float64"
    unit: str = "1"
    frame: str = "world"
    max_age_us: int = 20_000


@dataclass(frozen=True, slots=True)
class Param:
    """Bounded scalar hyperparameter exposed for Tier 1 tuning or Forge."""

    name: str
    default: float
    low: float
    high: float
    unit: str = "1"

    def __post_init__(self) -> None:
        if not (np.isfinite(self.low) and np.isfinite(self.high) and np.isfinite(self.default)):
            raise ValueError(f"Param {self.name!r} bounds/default must be finite")
        if self.low > self.high:
            raise ValueError(f"Param {self.name!r} low > high")
        if not (self.low <= self.default <= self.high):
            raise ValueError(f"Param {self.name!r} default out of [{self.low}, {self.high}]")

    def clamp(self, value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise ValueError(f"Param {self.name!r} expects a scalar number, got {type(value).__name__}")
        val = float(value)
        if not np.isfinite(val):
            raise ValueError(f"Param {self.name!r} value must be finite")
        return float(np.clip(val, self.low, self.high))


@dataclass(frozen=True, slots=True)
class PatchSlot:
    """Explicit bounded numerical residual slot eligible for Tier 2 micro-patches.

    Trusted controller code applies:
        u = safety_filter(u0 + slew_bound(abs_bound(delta_u)))
    """

    name: str
    features: tuple[str, ...]
    target: str
    max_abs: tuple[float, ...]
    max_rate: tuple[float, ...]
    param_bounds: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        if not self.features or len(self.features) > 16:
            raise ValueError("PatchSlot must declare 1..16 features")
        if not self.max_abs or len(self.max_abs) > 32:
            raise ValueError("PatchSlot output dim must be 1..32")
        if len(self.max_abs) != len(self.max_rate):
            raise ValueError("PatchSlot max_abs and max_rate length mismatch")
        if any(not np.isfinite(v) or v <= 0.0 for v in self.max_abs):
            raise ValueError("PatchSlot max_abs entries must be finite and positive")
        if any(not np.isfinite(v) or v <= 0.0 for v in self.max_rate):
            raise ValueError("PatchSlot max_rate entries must be finite and positive")

    @property
    def num_features(self) -> int:
        return len(self.features)

    @property
    def output_dim(self) -> int:
        return len(self.max_abs)


@dataclass(frozen=True, slots=True)
class SkillCard:
    """Self-describing, immutable specification of an S0 atomic physical skill."""

    name: str
    revision: int
    abi: int
    description: str
    tags: tuple[str, ...]
    requires: tuple[str, ...]
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    state: tuple[Port, ...]
    params: tuple[Param, ...]
    resources: tuple[str, ...]
    precondition: str = "always"
    done: str = "never"
    abort: str = "never"
    fallback: str = "hold_safe"
    patch: PatchSlot | None = None
    period_us: int = 2_000
    budget_us: int = 500
    regressions: tuple[str, ...] = ()
    core_bytes: int = 0

    def __post_init__(self) -> None:
        if not self.name or not self.name.replace("_", "").isalnum():
            raise ValueError(f"Invalid skill name: {self.name!r}")
        if self.revision < 1 or self.abi < 1:
            raise ValueError("revision and abi must be >= 1")
        if self.period_us <= 0 or self.budget_us <= 0 or self.budget_us > self.period_us:
            raise ValueError("Invalid period_us/budget_us")

    def default_param_vector(self, overrides: dict[str, float] | None = None) -> np.ndarray:
        """Build a validated parameter vector applying optional name overrides."""
        overrides = overrides or {}
        known = {p.name for p in self.params}
        unknown = set(overrides) - known
        if unknown:
            raise ValueError(f"Unknown param(s) for skill {self.name!r}: {sorted(unknown)}")
        vals = [
            p.clamp(overrides[p.name]) if p.name in overrides else float(p.default)
            for p in self.params
        ]
        return np.asarray(vals, dtype=np.float64)

    def to_compact_dict(self) -> dict[str, Any]:
        """Compact schema exposed to Tier 1 / Tier 2 LLM planners."""
        out: dict[str, Any] = {
            "name": self.name,
            "rev": self.revision,
            "desc": self.description,
            "tags": list(self.tags),
            "requires": list(self.requires),
            "inputs": [p.name for p in self.inputs],
            "outputs": [p.name for p in self.outputs],
            "resources": list(self.resources),
            "params": {
                p.name: [round(p.default, 4), round(p.low, 4), round(p.high, 4), p.unit]
                for p in self.params
            },
            "budget_us": self.budget_us,
        }
        if self.patch is not None:
            out["patch_slot"] = {
                "name": self.patch.name,
                "features": list(self.patch.features),
                "target": self.patch.target,
                "dim": self.patch.output_dim,
                "max_abs": [round(v, 4) for v in self.patch.max_abs],
                "max_rate": [round(v, 4) for v in self.patch.max_rate],
            }
        return out


@dataclass(frozen=True, slots=True)
class Observation:
    """Causal, timestamped sensor observation consumed by an S0 skill graph."""

    tick: int
    time_ns: int
    values: dict[str, np.ndarray]
    ages_us: dict[str, int] = field(default_factory=dict)
    valid: dict[str, bool] = field(default_factory=dict)

    def get(self, key: str, default: np.ndarray | None = None) -> np.ndarray | None:
        return self.values.get(key, default)

    def is_fresh(self, key: str, max_age_us: int) -> bool:
        if key not in self.values:
            return False
        if not self.valid.get(key, True):
            return False
        return self.ages_us.get(key, 0) <= max_age_us


@dataclass(slots=True)
class SkillState:
    """Mutable per-instance skill memory, isolated from other skill instances."""

    values: dict[str, np.ndarray] = field(default_factory=dict)
    scalars: dict[str, float] = field(default_factory=dict)
    flags: dict[str, bool] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Action:
    """Structured output of one S0 skill or bound graph step."""

    values: dict[str, np.ndarray]
    status: SkillStatus = "running"
    reason: str = ""
    patch_features: np.ndarray | None = None
    patch_target_key: str | None = None


@runtime_checkable
class S0Skill(Protocol):
    """Protocol implemented by every 500 Hz pure-NumPy S0 atomic skill."""

    card: SkillCard

    def reset(self, capabilities: dict[str, Any] | None = None) -> SkillState: ...

    def step(
        self,
        obs: Observation,
        state: SkillState,
        params: np.ndarray,
    ) -> Action: ...
