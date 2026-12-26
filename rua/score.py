"""Aggregate every supplied receipt, including read failures and unverified runs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

from .receipts import read

PRIMARY = ("request_to_ready_s", "request_to_action_s")


def summarize(rows, *, budget_s=None):
    if budget_s is not None and (not math.isfinite(budget_s) or budget_s < 0):
        raise ValueError("budget_s must be finite and nonnegative")
    rows = list(rows)
    result = dict(
        n=len(rows), successful=0, completed=0, verified=0, unverified=0, invalid=0
    )
    # A completed command queue and a verified task have separate denominators.
    criteria = {}
    times = {k: [] for k in PRIMARY}
    if budget_s is not None:
        result.update(
            budget_s=budget_s,
            successful_ready_in_budget=0,
            successful_action_in_budget=0,
        )
    for entry in rows:
        if not isinstance(entry, dict) or type(entry.get("success")) is not bool:
            result["invalid"] += 1
            continue
        ok = entry["success"]
        kind = entry.get("criterion", "unspecified")
        if kind not in ("observation_check", "program_completion"):
            kind = "unspecified"
        group = criteria.setdefault(kind, dict(n=0, successful=0))
        group["n"] += 1
        group["successful"] += int(ok)
        result["successful"] += int(ok)
        result["completed"] += int(entry.get("completed") is True)
        result["verified"] += int(ok and entry.get("verified") is True)
        result["unverified"] += int(entry.get("verified") is None)
        for k in PRIMARY:
            t = entry.get(k)
            if type(t) in (float, int) and math.isfinite(t) and t >= 0:
                times[k].append(t)
                if ok and budget_s is not None and t <= budget_s:
                    name = "ready" if k == PRIMARY[0] else "action"
                    result[f"successful_{name}_in_budget"] += 1
    for key, v in times.items():
        result[key] = dict(
            n=len(v), median=median(v) if v else None, maximum=max(v, default=None)
        )
    result["by_criterion"] = criteria
    result["success_rate"] = result["successful"] / len(rows) if rows else None
    return result


def score_files(paths, *, budget_s=None):
    rows = []
    errors = []
    for path in paths:
        try:
            rows.append(read(path))
        except (OSError, ValueError, TypeError) as exc:
            errors.append({"path": str(path), "error": type(exc).__name__})
            rows.append(None)
    return dict(summarize(rows, budget_s=budget_s), read_errors=errors)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", type=Path, nargs="+")
    p.add_argument(
        "--budget-s",
        type=float,
        help="Optional report threshold for the two end-to-end latencies",
    )
    a = p.parse_args(argv)
    result = score_files(a.receipts, budget_s=a.budget_s)
    print(json.dumps(result, indent=2))
    return int(result["invalid"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
