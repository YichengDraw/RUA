"""External physical scoring. The controller never receives the audit channel.

AuditedClock collects a pose and contact sample every 2 ms of simulation.
A native 20 Hz HAL can also be scored at its declared observation cadence.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import platform
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

STAGES = ("perceive_ms", "esdf_ms", "grasp_synth_ms", "plan_ms", "place_synth_ms")
LATENCIES = ("request_to_ready_s", "request_to_action_s", "change_to_ready_s",
             "change_to_action_s", "adapt_s")
RATES = ("success", "native_success", "passed", "composition_ok", "controller_completed",
         "stable_post_release", "lifted", "placed", "released", "live_physics",
         "valid_disturbance", "injected", "detected", "recovered")
PHYSICAL = ("min_clearance_m", "xy_error_m", "height_error_m", "peak_rise_m",
            "episode_max_contact_force_n", "episode_max_penetration_mm")


class PhysicalAuditor:
    """Track one named object independently of controller completion status.

    target_xyz is a task specification in metres, not a position from the last
    observation. For tabletop placements the initial centre height is the
    support reference. For a shelf or stack supply the target centre height.
    """

    def __init__(self, hal, target_xyz=(0.38, 0.22), *, object_name="obj_box_red",
                 noise_profile="realsense_d435", physics_dt_s=None, upright_deg=20.0):
        self._read = hal._ground_truth_audit
        self.target = np.asarray(target_xyz, dtype=float)
        if self.target.shape not in ((2,), (3,)) or not np.isfinite(self.target).all():
            raise ValueError("Specify a finite XY or XYZ target")
        self.object_name = object_name
        self.noise = noise_profile
        self.dt = physics_dt_s
        self.min_up = math.cos(math.radians(upright_deg))
        self.force = self.penetration = None
        self.samples = 0
        self.last_tick = None
        self.gaps = 0
        self.high_z = -math.inf
        self.last = {}
        self.positions = []
        obj = self.sample()
        self.initial = np.array(obj["pos"], dtype=float)
        self.start_time = float(self.last.get("sim_time_s", 0.0))

    def sample(self):
        snap = self._read()
        obj = snap["objects"][self.object_name]
        tick = snap.get("step_count")
        if tick is None or tick != self.last_tick:
            if self.last_tick is not None and tick is not None:
                self.gaps += max(0, tick - self.last_tick - 1)
            self.samples += 1
            self.positions.append((float(snap.get("sim_time_s", 0.)), np.array(obj["pos"], dtype=float)))
        self.last_tick = tick
        self.high_z = max(self.high_z, float(obj["pos"][2]),
                          float(obj.get("peak_z_m", -math.inf)))
        for field, name in (("force", "max_contact_force_n"),
                            ("penetration", "max_penetration_m")):
            for prefix in ("episode_", "last_step_"):
                val = snap.get(prefix + name)
                if val is not None:
                    setattr(self, field, max(getattr(self, field) or 0.0, float(val)))
        self.last = snap
        return obj

    def disturbance_metrics(self, onset_ns):
        """Require a real fall followed by a second physical lift."""
        time_s = onset_ns * 1e-9
        samples = [(t - time_s, xyz) for t, xyz in self.positions if t >= time_s - 1e-6]
        if len(samples) < 2:
            return {}
        elapsed, after = map(np.asarray, zip(*samples))
        h = after[:, 2] - self.initial[2]
        landed = np.flatnonzero((elapsed <= 0.70 + 1e-6) & (h <= 0.015))
        dropped = bool(h[0] >= 0.045 and landed.size)
        at_shift = int(np.argmin(abs(elapsed - 0.4)))
        return {"height_at_injection_m": float(h[0]), "dropped_in_air": dropped,
                "true_relift": bool(dropped and np.max(h[landed[0]:]) >= 0.045),
                "knock_shift_m": float(np.linalg.norm(after[at_shift, :2] - after[0, :2]))}

    def finish(self, idle_step, *, released=True, timings_ms=None):
        """Execute forty post-command ticks with the gripper retracted/open."""
        obj = self.sample()
        before = self.last.get("sim_time_s")
        for _ in range(40):
            idle_step()
            obj = self.sample()
        snap = self.last
        now = snap.get("sim_time_s")
        elapsed = None if now is None or before is None else float(now) - float(before)
        live = elapsed is not None and elapsed >= 2.0 - 1e-6
        pos = np.asarray(obj["pos"], dtype=float)
        xy = float(np.linalg.norm(pos[:2] - self.target[:2]))
        z = abs(float(pos[2] - (self.target[2] if self.target.size == 3 else self.initial[2])))
        quat = np.asarray(obj["quat"], dtype=float)
        norm = np.linalg.norm(quat)
        up = 1 - 2 * float(np.dot(quat[1:3], quat[1:3])) / norm**2 if norm > 0 else -1
        v = float(np.linalg.norm(obj["linvel"]))
        w = float(np.linalg.norm(obj["angvel"]))
        lifted = self.high_z - float(self.initial[2]) >= 0.045 - 1e-10
        placed = xy <= 0.06 + 1e-10 and (self.target.size == 2 or z <= 0.04 + 1e-10)
        on_support = bool(obj.get("on_support", z <= (0.04 if self.target.size == 3 else 0.015)))
        stable = bool(released and live and v < 0.025 and w < 0.25 and
                      up >= self.min_up and on_support)
        dt = snap.get("physics_dt_s", self.dt)
        substeps = snap.get("substeps_500hz")
        source = "HAL" if substeps is not None else None
        if substeps is None and dt and abs(dt - 0.002) < 1e-9 and now is not None:
            substeps = round((now - self.start_time) / dt)
            source = "elapsed simulation time / model timestep"
        return {
            "audit_status": "scored" if live else "invalid_clock",
            "object": self.object_name, "initial_xyz_m": self.initial.tolist(),
            "target_xyz_m": self.target.tolist(), "final_xyz_m": pos.tolist(),
            "peak_rise_m": self.high_z - float(self.initial[2]),
            "lifted": lifted, "placed": placed, "released": bool(released),
            "stable_post_release": stable, "success": bool(lifted and placed and stable),
            "xy_error_m": xy, "height_error_m": z, "linear_m_s": v, "angular_rad_s": w,
            "upright": bool(up >= self.min_up), "on_support": on_support,
            "episode_max_contact_force_n": self.force,
            "episode_max_penetration_mm": None if self.penetration is None else self.penetration * 1e3,
            "substeps_500hz": substeps, "substep_source": source,
            "control_samples": self.samples, "missing_control_ticks": self.gaps,
            "pose_samples": substeps + 1 if source == "HAL" and "peak_z_m" in obj else self.samples,
            "post_release_ticks": 40, "settling_s": elapsed, "live_physics": live,
            "noise_profile": self.noise,
            **{k: (timings_ms or {}).get(k) for k in STAGES},
        }


def _clean(obj):
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, np.generic):
        return _clean(obj.item())
    if isinstance(obj, (list, tuple)):
        return [_clean(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def canonical_sha256(payload):
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_receipt(receipt):
    return hmac.compare_digest(receipt["sha256"], canonical_sha256(receipt["payload"]))


def summarize(rows, group_by):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(field, "-") for field in group_by)].append(row)
    for key, items in groups.items():
        result = dict(zip(group_by, key))
        result["episodes"] = len(items)
        result["scored"] = sum(r.get("audit_status") == "scored" for r in items)
        result["errors"] = sum(bool(r.get("error")) for r in items)
        if any(r.get("audit_status") == "unavailable" for r in items):
            result["unavailable"] = sum(r.get("audit_status") == "unavailable" for r in items)
        rates = list(RATES)
        if result.get("disturbance") == "midair_drop":
            rates.extend(("dropped_in_air", "true_relift"))
        for name in rates:
            if any(name in r for r in items):
                result[name + "_pct"] = 100 * sum(bool(r.get(name)) for r in items) / len(items)
        for name in ("false_positives", "missing_control_ticks"):
            if any(name in r for r in items):
                result[name] = sum(r.get(name) or 0 for r in items)
        # Keep suite-specific calibration and native metrics without assuming
        # that a missing instrument or an unavailable backend measured zero.
        extra = sorted({k for r in items for k in r
                        if k.endswith(("_mm", "_m", "_deg", "_rad", "_ms", "_s", "_pct"))
                        and k not in result})
        for name in dict.fromkeys((*LATENCIES, "detection_latency_ms", "recovery_steps",
                                   *PHYSICAL, *STAGES, *extra)):
            vals = [r[name] for r in items if isinstance(r.get(name), (float, int))
                    and not isinstance(r[name], bool) and math.isfinite(r[name])]
            if vals:
                result[name] = float(np.mean(vals))
        yield result


def summary_table(rows, group_by=("method",)):
    """Render compact Markdown tables with the group keys repeated for each metric family."""
    def cell(value):
        if value is None:
            return "–"
        if isinstance(value, float):
            return f"{value:.5g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    fields = list(dict.fromkeys(k for row in rows for k in row if k not in group_by))
    lines = []
    for title, family in (
        ("Outcomes", ("episodes", "scored", "errors", "unavailable", "success_pct",
                      "native_success_pct", "passed_pct", "composition_ok_pct", "false_positives")),
        ("Agent latency", LATENCIES),
        ("Recovery", ("valid_disturbance_pct", "injected_pct", "detected_pct", "recovered_pct",
                      "detection_latency_ms", "recovery_steps", "dropped_in_air_pct", "true_relift_pct")),
        ("Physical checks", ("controller_completed_pct", "lifted_pct", "placed_pct", "released_pct",
                             "stable_post_release_pct", "live_physics_pct", "missing_control_ticks")),
        ("Geometry and contacts", PHYSICAL),
        ("Stage latency", STAGES),
        ("Additional measurements", tuple(fields)),
    ):
        measures = [k for k in family if k in fields]
        if not measures:
            continue
        fields = [k for k in fields if k not in measures]
        labels = [*group_by, *measures]
        lines += ["### " + title, "", "| " + " | ".join(labels) + " |", "|" + "---|" * len(labels)]
        for row in rows:
            if any(k in row for k in measures):
                lines.append("| " + " | ".join(cell(row.get(k)) for k in labels) + " |")
        lines.append("")
    return "\n".join(lines)


def write_report(output, rows, title, group_by=("method",), *, metadata=None):
    """Save a sealed run and its readable summary. Existing receipts are immutable."""
    destination = Path(output)
    if destination.suffix != ".json":
        destination = destination / "receipt.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = _clean(list(rows))
    if "suite" not in group_by and len({r.get("suite") for r in rows}) > 1:
        group_by = ("suite", *group_by)
    summary = list(summarize(rows, group_by))
    runtime = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "mujoco", "mplib", "mani_skill"):
        try:
            runtime[name] = version(name)
        except PackageNotFoundError:
            continue
    aggregate_by = tuple(k for k in group_by if k not in ("robot", "scene", "disturbance"))
    aggregate = []
    if aggregate_by and len(aggregate_by) < len(group_by):
        aggregate = list(summarize([r for r in rows if r.get("disturbance") != "nominal"], aggregate_by))
    payload = {"schema": 1, "title": title, "runtime": runtime, "metadata": _clean(metadata or {}),
               "episodes": rows, "summary": summary, "aggregate": aggregate}
    receipt = {"payload": payload, "sha256": canonical_sha256(payload)}
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    lines = [f"# {title}", "", "Rates include all scheduled episodes. Continuous metrics are means "
             "over available observations. A dash indicates unavailable data.", ""]
    if aggregate:
        lines += ["## Aggregate", ""]
        if "disturbance" in group_by:
            lines += ["Disturbance trials only. See the nominal rows for false alarms.", ""]
        lines += [summary_table(aggregate, aggregate_by), ""]
    lines += ["## Breakdown", "", summary_table(summary, group_by)]
    lines += ["", f"SHA-256 `{receipt['sha256']}`", ""]
    destination.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    counts = []
    for key in ("success", "native_success", "passed"):
        available = [r for r in rows if key in r]
        if available:
            counts.append(f"{key} {sum(bool(r[key]) for r in available)}/{len(available)}")
    print(", ".join([f"{destination}  {len(rows)} rows", *counts]))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify a sealed RUA benchmark receipt")
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    if not verify_receipt(json.loads(args.receipt.read_text(encoding="utf-8"))):
        raise SystemExit("SHA-256 mismatch")
    print("SHA-256 verified")
