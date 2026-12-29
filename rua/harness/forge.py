"""Offline Heuristic Learning (Forge) with strict N_forgotten == 0 regression gate.

Clusters dev failure traces, validates candidate S0 micro-patches or parameter updates
through PatchSandbox + physical dev evaluation + frozen regression comparison, and
promotes into SkillCache ONLY when zero previously passing regression cases regress.

Zone 1 pure stdlib + NumPy module.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from rua.harness.sandbox import PatchSandbox
from rua.skills.cache import (
    LibraryRef,
    PromotionError,
    SkillArtifact,
    SkillCache,
    ValidationEvidence,
)
from rua.skills.card import PatchSlot


@dataclass(frozen=True, slots=True)
class TraceRecord:
    """Single episode execution summary consumed by offline Forge."""

    case_id: str
    task: str
    fault_mode: str
    qualified_success: bool
    abort_reason: str = ""
    metric: float = 0.0
    max_step_us: float = 0.0


@dataclass(frozen=True, slots=True)
class FailureCluster:
    """Group of dev traces sharing task, fault mode, and abort signature."""

    key: tuple[str, str, str]
    case_ids: tuple[str, ...]
    count: int
    mean_metric: float


@dataclass(frozen=True, slots=True)
class Candidate:
    """Offline candidate skill or Tier 2 micro-patch ready for Forge gating."""

    name: str
    revision: int
    source: str
    card_payload: dict[str, Any]
    kind: str = "patch"  # "skill" | "patch"
    slot: PatchSlot | None = None
    dependencies: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ForgeOutcome:
    """Auditable outcome of one Forge evaluation & promotion attempt."""

    promoted: bool
    digest: str
    new_ref: LibraryRef | None
    forgotten_cases: int
    forgotten_ids: tuple[str, ...]
    target_metric_delta: float
    max_step_us: float
    reason: str


EvaluatorFn = Callable[[Candidate, tuple[str, ...]], list[TraceRecord]]


def count_forgotten(
    incumbent: list[TraceRecord], candidate: list[TraceRecord]
) -> tuple[int, tuple[str, ...]]:
    """Compute N_forgotten = sum_i 1[P_old(i)=1 and P_new(i)=0] on paired case_ids."""
    old_map = {r.case_id: bool(r.qualified_success) for r in incumbent}
    new_map = {r.case_id: bool(r.qualified_success) for r in candidate}
    forgotten = sorted(cid for cid, passed in old_map.items() if passed and not new_map.get(cid, False))
    return len(forgotten), tuple(forgotten)


class Forge:
    """Offline HL forge enforcing N_forgotten == 0 before SkillCache promotion."""

    def __init__(self, cache: SkillCache, sandbox: PatchSandbox | None = None) -> None:
        self.cache = cache
        self.sandbox = sandbox or PatchSandbox()

    def cluster_failures(self, traces: list[TraceRecord]) -> list[FailureCluster]:
        groups: dict[tuple[str, str, str], list[TraceRecord]] = defaultdict(list)
        for tr in traces:
            if not tr.qualified_success:
                groups[(tr.task, tr.fault_mode, tr.abort_reason or "unknown")].append(tr)
        clusters = [
            FailureCluster(
                key=key,
                case_ids=tuple(sorted(t.case_id for t in items)),
                count=len(items),
                mean_metric=float(np.mean([t.metric for t in items])),
            )
            for key, items in groups.items()
        ]
        clusters.sort(key=lambda c: (-c.count, c.key))
        return clusters

    def gate_and_promote(
        self,
        candidate: Candidate,
        *,
        incumbent_regression: list[TraceRecord],
        candidate_regression: list[TraceRecord],
        incumbent_target_score: float,
        candidate_target_score: float,
        tests_passed: bool = True,
        hygiene_passed: bool = True,
        suite_name: str = "frozen_regression",
    ) -> ForgeOutcome:
        """Validate candidate statically, verify N_forgotten == 0, and promote to SkillCache."""
        parent = self.cache.get_stable(candidate.name)
        artifact = SkillArtifact(
            name=candidate.name,
            revision=candidate.revision,
            abi=1,
            card_payload=candidate.card_payload,
            source=candidate.source,
            dependencies=dict(candidate.dependencies),
            kind=candidate.kind,
            parent_digest=parent.digest if parent is not None else None,
        )
        digest = self.cache.stage(artifact)

        max_step_us = max((r.max_step_us for r in candidate_regression), default=0.0)
        if candidate.kind == "patch" and candidate.slot is not None:
            ir = self.sandbox.validate(candidate.source, candidate.slot)
            bound = self.sandbox.bind(ir, candidate.slot)
            dry = self.sandbox.dry_run(bound)
            if not dry.ok:
                return ForgeOutcome(
                    promoted=False,
                    digest=digest,
                    new_ref=None,
                    forgotten_cases=0,
                    forgotten_ids=(),
                    target_metric_delta=candidate_target_score - incumbent_target_score,
                    max_step_us=dry.max_us,
                    reason=f"sandbox_dry_run_failed:{dry.reason}",
                )
            max_step_us = max(max_step_us, dry.p95_us)

        n_forgotten, forgotten_ids = count_forgotten(incumbent_regression, candidate_regression)
        old_ok = sum(1 for r in incumbent_regression if r.qualified_success)
        new_ok = sum(1 for r in candidate_regression if r.qualified_success)
        delta = float(candidate_target_score - incumbent_target_score)

        evidence = ValidationEvidence(
            suite_name=suite_name,
            tests_passed=tests_passed,
            hygiene_passed=hygiene_passed,
            old_success_count=old_ok,
            new_success_count=new_ok,
            forgotten_cases=n_forgotten,
            max_step_us=max_step_us,
            target_metric_delta=delta,
            details={"forgotten_ids": list(forgotten_ids)},
        )

        try:
            ref = self.cache.promote(digest, evidence)
            return ForgeOutcome(
                promoted=True,
                digest=digest,
                new_ref=ref,
                forgotten_cases=n_forgotten,
                forgotten_ids=forgotten_ids,
                target_metric_delta=delta,
                max_step_us=max_step_us,
                reason="promoted",
            )
        except PromotionError as exc:
            return ForgeOutcome(
                promoted=False,
                digest=digest,
                new_ref=None,
                forgotten_cases=n_forgotten,
                forgotten_ids=forgotten_ids,
                target_metric_delta=delta,
                max_step_us=max_step_us,
                reason=str(exc),
            )
