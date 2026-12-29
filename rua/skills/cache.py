"""Content-addressed Skill Cache with zero-forgetting promotion and instant rollback.

Zone 1 pure stdlib + NumPy module. Uses LibraryRef (never Snapshot) for immutable
library versioning.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any


def canonical_digest(payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 hex digest over canonical JSON."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class ValidationEvidence:
    """Immutable regression proof required before promoting any skill or micro-patch."""

    suite_name: str
    tests_passed: bool
    hygiene_passed: bool
    old_success_count: int
    new_success_count: int
    forgotten_cases: int
    max_step_us: float
    target_metric_delta: float
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def eligible_for_promotion(self) -> bool:
        return (
            self.tests_passed
            and self.hygiene_passed
            and self.forgotten_cases == 0
            and self.max_step_us < 500.0
            and self.target_metric_delta >= 0.0
        )


@dataclass(frozen=True, slots=True)
class SkillArtifact:
    """Immutable versioned artifact for an S0 skill or validated micro-patch."""

    name: str
    revision: int
    abi: int
    card_payload: dict[str, Any]
    source: str
    dependencies: dict[str, str] = field(default_factory=dict)
    kind: str = "skill"  # "skill" | "patch"
    parent_digest: str | None = None

    @property
    def byte_size(self) -> int:
        return len(self.source.encode("utf-8"))

    @property
    def digest(self) -> str:
        return canonical_digest(
            {
                "name": self.name,
                "revision": self.revision,
                "abi": self.abi,
                "kind": self.kind,
                "card": self.card_payload,
                "source": self.source,
                "dependencies": self.dependencies,
                "parent": self.parent_digest,
            }
        )


@dataclass(frozen=True, slots=True)
class LibraryRef:
    """Immutable pointer to a complete promoted SkillCache state."""

    ref_id: str
    version: int
    entries: tuple[tuple[str, str], ...]  # sorted (skill_name, artifact_digest)

    def digest_of(self, name: str) -> str | None:
        for k, v in self.entries:
            if k == name:
                return v
        return None


class PromotionError(ValueError):
    """Raised when an artifact fails zero-forgetting or validation gates."""


class SkillCache:
    """Content-addressed, rollback-safe program memory for S0 skills & micro-patches."""

    def __init__(self) -> None:
        self._objects: dict[str, SkillArtifact] = {}
        self._evidence: dict[str, ValidationEvidence] = {}
        self._staged: set[str] = set()
        self._stable_map: dict[str, str] = {}
        self._history: list[LibraryRef] = []
        self._version: int = 0
        self._record_ref()

    def _record_ref(self) -> LibraryRef:
        self._version += 1
        entries = tuple(sorted(self._stable_map.items()))
        ref_id = canonical_digest({"version": self._version, "entries": entries})[:16]
        ref = LibraryRef(ref_id=ref_id, version=self._version, entries=entries)
        self._history.append(ref)
        return ref

    def current_ref(self) -> LibraryRef:
        return self._history[-1]

    def history(self) -> tuple[LibraryRef, ...]:
        return tuple(self._history)

    def get(self, digest: str) -> SkillArtifact:
        if digest not in self._objects:
            raise KeyError(f"Unknown artifact digest: {digest}")
        return self._objects[digest]

    def evidence_of(self, digest: str) -> ValidationEvidence | None:
        return self._evidence.get(digest)

    def get_stable(self, name: str) -> SkillArtifact | None:
        digest = self._stable_map.get(name)
        return None if digest is None else self._objects[digest]

    def list_stable(self) -> dict[str, SkillArtifact]:
        return {name: self._objects[d] for name, d in sorted(self._stable_map.items())}

    def stage(self, artifact: SkillArtifact) -> str:
        """Content-address and stage a candidate without mutating the stable library."""
        digest = artifact.digest
        if digest not in self._objects:
            self._objects[digest] = artifact
        self._staged.add(digest)
        return digest

    def promote(self, digest: str, evidence: ValidationEvidence) -> LibraryRef:
        """Promote a staged artifact ONLY if zero-forgetting and all gates pass."""
        if digest not in self._objects:
            raise KeyError(f"Cannot promote unknown digest: {digest}")
        if not evidence.tests_passed:
            raise PromotionError("Promotion rejected: unit/integration tests failed")
        if not evidence.hygiene_passed:
            raise PromotionError("Promotion rejected: AST hygiene check failed")
        if evidence.forgotten_cases != 0:
            raise PromotionError(
                f"Promotion rejected: zero-forgetting violated (N_forgotten={evidence.forgotten_cases})"
            )
        if evidence.max_step_us >= 500.0:
            raise PromotionError(
                f"Promotion rejected: step latency {evidence.max_step_us:.1f} us >= 500 us budget"
            )
        if evidence.target_metric_delta < 0.0:
            raise PromotionError(
                f"Promotion rejected: negative target metric delta ({evidence.target_metric_delta:+.4f})"
            )
        artifact = self._objects[digest]
        self._evidence[digest] = evidence
        self._staged.discard(digest)
        self._stable_map[artifact.name] = digest
        return self._record_ref()

    def rollback(self, ref: LibraryRef) -> LibraryRef:
        """Restore the stable library pointer to any previously recorded LibraryRef."""
        for _, digest in ref.entries:
            if digest not in self._objects:
                raise KeyError(f"Cannot rollback: missing artifact {digest}")
        self._stable_map = dict(ref.entries)
        return self._record_ref()

    def save_dir(self, root: str | Path) -> Path:
        """Persist objects, evidence, and stable manifest to disk."""
        base = Path(root)
        objects_dir = base / "objects"
        manifests_dir = base / "manifests"
        refs_dir = base / "refs"
        objects_dir.mkdir(parents=True, exist_ok=True)
        manifests_dir.mkdir(parents=True, exist_ok=True)
        refs_dir.mkdir(parents=True, exist_ok=True)

        for digest, art in self._objects.items():
            obj_dir = objects_dir / digest
            obj_dir.mkdir(parents=True, exist_ok=True)
            (obj_dir / "card.json").write_text(
                json.dumps(art.card_payload, indent=2, sort_keys=True), encoding="utf-8"
            )
            (obj_dir / "source.py").write_text(art.source, encoding="utf-8")
            (obj_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "name": art.name,
                        "revision": art.revision,
                        "abi": art.abi,
                        "kind": art.kind,
                        "dependencies": art.dependencies,
                        "parent_digest": art.parent_digest,
                        "digest": digest,
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            if digest in self._evidence:
                (obj_dir / "validation.json").write_text(
                    json.dumps(asdict(self._evidence[digest]), indent=2, sort_keys=True),
                    encoding="utf-8",
                )

        cur = self.current_ref()
        manifest = {
            "ref_id": cur.ref_id,
            "version": cur.version,
            "entries": dict(cur.entries),
            "staged": sorted(self._staged),
        }
        (manifests_dir / f"{cur.ref_id}.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        (refs_dir / "stable.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return base

    @classmethod
    def load_dir(cls, root: str | Path) -> "SkillCache":
        """Reload a persisted SkillCache from disk."""
        base = Path(root)
        cache = cls()
        objects_dir = base / "objects"
        if objects_dir.is_dir():
            for obj_dir in sorted(objects_dir.iterdir()):
                if not obj_dir.is_dir():
                    continue
                meta = json.loads((obj_dir / "meta.json").read_text(encoding="utf-8"))
                card = json.loads((obj_dir / "card.json").read_text(encoding="utf-8"))
                src = (obj_dir / "source.py").read_text(encoding="utf-8")
                art = SkillArtifact(
                    name=meta["name"],
                    revision=int(meta["revision"]),
                    abi=int(meta["abi"]),
                    card_payload=card,
                    source=src,
                    dependencies=dict(meta.get("dependencies", {})),
                    kind=str(meta.get("kind", "skill")),
                    parent_digest=meta.get("parent_digest"),
                )
                cache._objects[art.digest] = art
                val_path = obj_dir / "validation.json"
                if val_path.is_file():
                    ev_data = json.loads(val_path.read_text(encoding="utf-8"))
                    cache._evidence[art.digest] = ValidationEvidence(**ev_data)
        stable_path = base / "refs" / "stable.json"
        if stable_path.is_file():
            manifest = json.loads(stable_path.read_text(encoding="utf-8"))
            cache._stable_map = dict(manifest.get("entries", {}))
            cache._staged = set(manifest.get("staged", []))
            cache._record_ref()
        return cache
