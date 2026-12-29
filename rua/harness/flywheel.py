"""Structured Embodied Data Flywheel: export sealed RUA receipts to SFT/DPO/RL JSONL.

Converts immutable SHA-256 verified benchmark and session receipts into clean
training trajectories with:
  - `masked_prompt`: original task + compact capability/state summary with all
    intermediate compiler-repair and retry chatter stripped out.
  - `chosen` vs `rejected` DPO preference pairs matched on identical
    `(benchmark, condition, seed)` keys.
  - `advantage` (+1.0 / -1.0) and physical 500 Hz verification telemetry
    (`step_us_p95`, `fault_detection_ms`, `delta_loc`, `receipt_sha256`).

Zone 1 pure stdlib + NumPy module. Never leaks host filesystem paths or secrets.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class FlywheelRecord:
    """One verified SFT/RL trajectory or paired DPO preference sample."""

    record_type: str  # "sft" | "dpo_pair"
    benchmark: str
    condition: str
    seed: int
    paradigm: str
    model: str
    masked_prompt: dict[str, Any]
    action_source: str
    advantage: float
    qualified_success: bool
    physical_success: bool
    delta_loc: int
    step_us_p95: float | None
    fault_detection_ms: float | None
    receipt_name: str
    receipt_sha256: str
    rejected_source: str = ""
    rejected_paradigm: str = ""
    rejected_model: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "record_type": self.record_type,
            "benchmark": self.benchmark,
            "condition": self.condition,
            "seed": self.seed,
            "paradigm": self.paradigm,
            "model": self.model,
            "masked_prompt": self.masked_prompt,
            "action_source": self.action_source,
            "advantage": self.advantage,
            "qualified_success": self.qualified_success,
            "physical_success": self.physical_success,
            "delta_loc": self.delta_loc,
            "step_us_p95": self.step_us_p95,
            "fault_detection_ms": self.fault_detection_ms,
            "receipt_name": self.receipt_name,
            "receipt_sha256": self.receipt_sha256,
        }
        if self.record_type == "dpo_pair":
            out["rejected_source"] = self.rejected_source
            out["rejected_paradigm"] = self.rejected_paradigm
            out["rejected_model"] = self.rejected_model
        return out


def _verify_v20_or_v1_receipt(raw: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Verify canonical SHA-256 digest of a v2.0 (`receipt_sha256`) or v1.x (`sha256`) receipt."""
    if isinstance(raw.get("receipt_sha256"), str):
        digest = raw["receipt_sha256"]
        clean = {k: v for k, v in raw.items() if k != "receipt_sha256"}
        canon = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(canon).hexdigest() == digest, digest, clean
    if isinstance(raw.get("sha256"), str) and isinstance(raw.get("payload"), dict):
        digest = raw["sha256"]
        payload = raw["payload"]
        canon = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(canon).hexdigest() == digest, digest, payload
    return False, "", raw


def _build_masked_prompt(benchmark: str, trial: dict[str, Any]) -> dict[str, Any]:
    """Construct clean training prompt with intermediate recovery/repair chatter masked out."""
    state_keys = (
        "task",
        "hand_type",
        "fault_mode",
        "body_cond",
        "wind_mode",
        "condition",
        "robot",
        "scene",
    )
    state = {k: trial[k] for k in state_keys if trial.get(k) is not None}
    return {
        "benchmark": benchmark,
        "state": state,
        "control_rate_hz": 500,
        "zero_privilege": True,
        "mask_intermediate_repairs": True,
    }


def _extract_action_source(trial: dict[str, Any]) -> str:
    for key in ("source", "dsl", "program_source", "generated_program", "program"):
        val = trial.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, (list, dict)):
            return json.dumps(val, separators=(",", ":"))
    reqs = trial.get("requests")
    if isinstance(reqs, list) and reqs:
        last = reqs[-1]
        if isinstance(last, dict) and isinstance(last.get("source"), str) and last["source"].strip():
            return last["source"].strip()
    return ""


def _iter_json_files(paths: list[Path | str]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for p in paths:
        root = Path(p)
        candidates = sorted(root.rglob("*.json")) if root.is_dir() else [root]
        for cand in candidates:
            if not cand.is_file():
                continue
            rp = cand.resolve()
            if rp not in seen:
                seen.add(rp)
                files.append(cand)
    return files


def extract_flywheel_records(
    receipt_paths: list[Path | str],
    *,
    verified_only: bool = True,
    include_dpo_pairs: bool = True,
) -> tuple[list[FlywheelRecord], dict[str, Any]]:
    """Extract clean SFT/RL trajectory records and matched DPO preference pairs from receipts."""
    sft_records: list[FlywheelRecord] = []
    grouped: dict[tuple[str, str, int], list[FlywheelRecord]] = {}
    files_scanned = 0
    files_verified = 0
    files_skipped = 0

    for path in _iter_json_files(receipt_paths):
        files_scanned += 1
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            files_skipped += 1
            continue
        if not isinstance(raw, dict):
            files_skipped += 1
            continue
        ok_sig, digest, payload = _verify_v20_or_v1_receipt(raw)
        if ok_sig:
            files_verified += 1
        elif verified_only:
            files_skipped += 1
            continue

        trials = payload.get("trials") or payload.get("episodes") or payload.get("rows")
        if not isinstance(trials, list):
            files_skipped += 1
            continue

        benchmark = str(payload.get("benchmark") or payload.get("title") or path.stem)
        default_paradigm = str(payload.get("paradigm") or "rua")
        default_model = str(payload.get("model") or payload.get("provider") or "unknown")

        for t in trials:
            if not isinstance(t, dict):
                continue
            src = _extract_action_source(t)
            paradigm = str(t.get("paradigm") or t.get("method") or default_paradigm)
            model = str(t.get("model") or default_model)
            condition = str(t.get("condition") or t.get("scene") or t.get("task") or "default")
            seed = int(t.get("seed", 0)) if isinstance(t.get("seed"), (int, float)) else 0
            qual = bool(t.get("qualified_success", t.get("native_success", t.get("success", False))))
            phys = bool(t.get("physical_success", qual))
            dloc = int(t.get("delta_loc", 0)) if isinstance(t.get("delta_loc"), (int, float)) else 0
            step_p95 = float(t["step_us_p95"]) if isinstance(t.get("step_us_p95"), (int, float)) else None
            fdet = float(t["fault_detection_ms"]) if isinstance(t.get("fault_detection_ms"), (int, float)) else None

            rec = FlywheelRecord(
                record_type="sft",
                benchmark=benchmark,
                condition=condition,
                seed=seed,
                paradigm=paradigm,
                model=model,
                masked_prompt=_build_masked_prompt(benchmark, t),
                action_source=src,
                advantage=1.0 if qual else -1.0,
                qualified_success=qual,
                physical_success=phys,
                delta_loc=dloc,
                step_us_p95=step_p95,
                fault_detection_ms=fdet,
                receipt_name=path.name,
                receipt_sha256=digest,
            )
            grouped.setdefault((benchmark, condition, seed), []).append(rec)
            # Only emit SFT records that carry an actual executable adapted policy/source
            if src:
                sft_records.append(rec)

    dpo_records: list[FlywheelRecord] = []
    if include_dpo_pairs:
        for (_, _, _), bucket in sorted(grouped.items()):
            winners = [r for r in bucket if r.qualified_success and r.action_source]
            losers = [r for r in bucket if not r.qualified_success and (r.action_source or r.paradigm in ("static_s0", "scratch_llm"))]
            if not winners or not losers:
                continue
            # Prefer compact, low-LOC verified RUA solutions paired against failed baselines/scratch
            winners.sort(key=lambda r: (r.delta_loc, r.model))
            losers.sort(key=lambda r: (0 if r.action_source else 1, -r.delta_loc, r.paradigm))
            winner = winners[0]
            loser = losers[0]
            dpo_records.append(
                FlywheelRecord(
                    record_type="dpo_pair",
                    benchmark=winner.benchmark,
                    condition=winner.condition,
                    seed=winner.seed,
                    paradigm=winner.paradigm,
                    model=winner.model,
                    masked_prompt=winner.masked_prompt,
                    action_source=winner.action_source,
                    advantage=1.0,
                    qualified_success=True,
                    physical_success=winner.physical_success,
                    delta_loc=winner.delta_loc,
                    step_us_p95=winner.step_us_p95,
                    fault_detection_ms=winner.fault_detection_ms,
                    receipt_name=winner.receipt_name,
                    receipt_sha256=winner.receipt_sha256,
                    rejected_source=loser.action_source or f"# {loser.paradigm} failed (no adapted source)",
                    rejected_paradigm=loser.paradigm,
                    rejected_model=loser.model,
                )
            )

    all_records = sft_records + dpo_records
    stats = {
        "files_scanned": files_scanned,
        "files_verified": files_verified,
        "files_skipped": files_skipped,
        "sft_records": len(sft_records),
        "sft_positive": sum(1 for r in sft_records if r.qualified_success),
        "sft_negative": sum(1 for r in sft_records if not r.qualified_success),
        "dpo_pairs": len(dpo_records),
        "total_records": len(all_records),
    }
    return all_records, stats


def export_flywheel_jsonl(
    receipt_paths: list[Path | str],
    out_path: Path | str,
    *,
    verified_only: bool = True,
    include_dpo_pairs: bool = True,
) -> dict[str, Any]:
    """Write extracted SFT/RL and DPO trajectories to a deterministic JSONL file."""
    records, stats = extract_flywheel_records(
        receipt_paths, verified_only=verified_only, include_dpo_pairs=include_dpo_pairs
    )
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r.to_dict(), sort_keys=True, ensure_ascii=False) for r in records]
    dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return stats
