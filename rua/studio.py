"""Inspect sealed RUA benchmarks, showcase runs and SDK sessions offline.

    python -m rua.studio receipts/ --export report.html
    python -m rua.studio run.json other.json --no-browser

The inspector reads a snapshot once. Only measured samples are replayed. No
simulator, planner, network assets or generated program execution are involved.
"""

from __future__ import annotations

import argparse
import base64
import difflib
import hashlib
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit
import webbrowser


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _items(value):
    return value if isinstance(value, list) else []


def _first(row, *keys):
    return next((row[k] for k in keys if row.get(k) is not None), None)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _point(value):
    if isinstance(value, dict):
        value = _first(value, "pos", "xyz_m", "position_m", "position", "xyz", "p")
    if isinstance(value, list) and len(value) in (2, 3) and all(map(_number, value)):
        return value + [0] * (3 - len(value))


def _arms(row):
    """Accept named left/right frames and paired base/TCP arrays."""
    if not any(k.startswith(("arm", "left", "right", "tcp", "base", "ee", "gripper", "hand", "wrist"))
               for k in row) and not str(row.get("scene", "")).startswith("bimanual"):
        return []
    arms = row.get("arms")
    frames = []
    for i, side in enumerate(("left", "right")):
        frame = _mapping(_mapping(arms).get(side) or row.get(side + "_arm") or row.get(side))
        if i < len(_items(arms)):
            frame = _mapping(arms[i])
        arm = {}
        for kind, aliases in (("base", ("base", "arm_base", "shoulder")),
                              ("tcp", ("tcp", "ee", "eef", "gripper", "wrist", "hand", "arm"))):
            for name in aliases:
                pair = _first(row, f"arm_{name}s_xyz_m", f"{name}s_xyz_m", f"{name}_xyz_m")
                paired = _mapping(pair).get(side)
                if i < len(_items(pair)):
                    paired = pair[i]
                point = _point(paired)
                for suffix in ("_xyz_m", "_m", "_xyz", "_pos", ""):
                    key = name + suffix
                    point = point or _point(frame.get(key)) or _point(_first(
                        row, f"{side}_{key}", f"{key}_{side}", f"{name}_{side}{suffix}",
                        f"arm_{'ab'[i]}_{key}", f"arm{i + 1}_{key}",
                    ))
                if point:
                    arm[kind] = point
                    break
        # The standard G9 fixture has two fixed mounts (DualArmMuJoCoHAL).
        # Distinguish these reference markers from recorded positions in the HUD.
        if "base" not in arm and row.get("scene") in (
            "bimanual_handoff", "bimanual_dual_carry", "bimanual_stabilize_insert",
        ):
            arm.update(base=[0, 0.38 if i == 0 else -0.38, 0], fixture=True)
        if arm:
            frames.append(dict(side=side, **arm))
    return frames


def _snapshots(row):
    """Keep G10 perception snapshots separate from the physical audit."""
    snapshots = []
    observations = [(f"Turn {i}", _mapping(turn).get("prompt_summary"))
                    for i, turn in enumerate(_items(row.get("turns")), 1)]
    observations.append(("Last observation", row.get("final_scene_summary")))
    for label, observation in observations:
        scene = _mapping(observation)
        objects = []
        for obj in _items(scene.get("objects")):
            if pos := _point(_mapping(obj).get("centroid_m")):
                objects.append(dict(name=str(obj.get("id") or obj.get("color") or "Object"),
                                    pos=pos, size=_point(obj.get("size_m"))))
        pads = [{"name": k, "pos": p} for k, xy in _mapping(scene.get("target_zones")).items()
                if (p := _point(xy))]
        if objects or pads:
            snapshots.append(dict(label=label, objects=objects, pads=pads))
    return snapshots


def _geometry(row):
    def point(*keys):
        return _point(_first(row, *keys))

    axis = row.get("axis_estimate")
    socket = _mapping(row.get("socket"))
    control = _mapping(row.get("controller_metrics"))
    samples = _items(_first(row, "trajectory_xyz_m", "object_path_xyz_m", "trajectory", "frames"))
    path = []
    for sample in samples:
        p = _point(sample) or _point(_first(_mapping(sample), "object_xyz_m", "object_pos"))
        if p:
            path.append(p)
    objects = []
    for name, obj in _mapping(row.get("final_objects")).items():
        if pos := _point(obj):
            objects.append({"name": name, "pos": pos})
    if slab := point("slab_xyz_m"):
        objects.append({"name": "Slab", "pos": slab})
    return {
        "start": point("initial_xyz_m", "initial_xy_m", "initial_xyz", "start_xyz_m",
                       "object_initial_xyz_m", "initial_pos_m", "initial_pos"),
        "end": point("final_xyz_m", "final_xy_m", "final_xyz", "end_xyz_m", "object_final_xyz_m",
                     "final_pos_m", "final_pos"),
        "size": point("object_size_m", "object_dims_m", "bbox_size_m"),
        "target": point("target_xyz_m", "target_xy_m", "target_xyz", "goal_xyz_m", "goal_xy_m",
                        "requested_xy_m", "target_pos"),
        "tolerance": _first(row, "pos_tol_m", "target_radius_m"),
        "origin": point("axis_origin_m", "anchor_world", "joint_origin_m", "axis_point_m")
        or _point(_first(_mapping(axis), "origin", "point")),
        "estimate": _point(_mapping(axis).get("axis", axis)),
        "world": point("axis_world"),
        "socket": point("socket_center_m", "socket_center_xyz_m", "socket_xyz_m", "socket_center")
        or _point(socket.get("center")),
        "entry": point("estimated_entry_xyz_m", "socket_entry_xyz_m") or _point(control.get("socket_entry_m")),
        "peg": point("estimated_peg_xyz_m"),
        "tip": point("peg_bottom_xyz_m", "peg_tip_xyz_m"),
        "direction": point("estimated_insert_axis", "insert_axis") or _point(socket.get("insert_axis")),
        "moving_socket": row.get("scene") == "bimanual_stabilize_insert",
        "radius": _first(row, "socket_radius_m", "bore_radius_m"),
        "depth": _first(row, "insertion_depth_m", "insert_depth_m"),
        "radial": _first(row, "radial_err_xy_m", "radial_err_m", "radial_error_m", "radial_offset_m"),
        "arms": _arms(row),
        "handoff": point("handoff_xyz_m", "handover_xyz_m", "transfer_xyz_m") or _point(control.get("exchange_center_m")),
        "objects": objects, "path": path, "snapshots": _snapshots(row),
    }


def _outcome(row):
    # A native task's terminal verdict, physical scoring, and SDK completion
    # have different meanings. Never infer a physical pass from a compiled plan.
    if row.get("audit_status") in ("error", "unavailable", "invalid_clock"):
        return (False if row.get("audit_status") == "error" else None), row["audit_status"]
    for key in ("qualified_success", "native_success", "success", "passed", "pass", "seated", "recovered", "physical_success"):
        value = row.get(key)
        if isinstance(value, bool) or type(value) is int and value in (0, 1):
            return bool(value), str(row.get("criterion") or key)
    if row.get("error"):
        return False, "error"
    return None, "unscored"


def _labels(row):
    scene = _first(row, "scenario", "disturbance", "condition", "scene", "task", "criterion")
    robot = _first(row, "robot", "embodiment", "hal")
    parts = [scene, robot, row.get("suite")]
    if row.get("scenario"):  # The optional G4 baseline alone also records the fixture.
        parts = [scene]
    group = " · ".join(str(p) for p in parts if p) or "All episodes"
    method = _first(row, "paradigm", "method", "provider", "policy", "variant", "model")
    if row.get("paradigm") and row.get("model") and str(row["model"]) not in str(method):
        method = f"{row['paradigm']} · {row['model']}"
    enabled = _first(row, "recovery_enabled", "enable_screw_id", "enable_spiral_search",
                     "closed_loop", "rua_enabled", "enabled")
    if "calibrated" in row:
        if row.get("condition") == "nominal":
            return group, "Nominal", "reference"
        enabled = row["calibrated"]
        method = "Calibration ON" if enabled else "Calibration OFF"
    if not method and isinstance(enabled, bool):
        method = "RUA ON" if enabled else "RUA OFF"
    method = str(method or "RUA")
    name = method.lower().replace("_", " ").replace("-", " ")
    if "oracle" in name or "tier c" in name:
        role = "reference"
    elif enabled is False or re.search(
        r"\b(off|blind|baseline|open loop|direct|single shot|unassisted|static s0|scratch llm)\b", name
    ):
        role = "baseline"
    elif enabled is True or "rua" in name or "provider" in row or name == "on":
        role = "on"
    else:
        role = "baseline"
    return group, method, role


def _stages(row):
    stages = {}
    nested = row.get("stages")
    for i, (key, value) in enumerate(_mapping(nested).items(), 1):
        stages[key] = (i, value)
    for i, value in enumerate(_items(nested), 1):
        stages[str(_mapping(value).get("name") or f"S{i}")] = (i, value)
    pattern = re.compile(r"^(?:stage_?|s)(\d+)(?:_(.*))?$", re.I)
    for key, value in row.items():
        if match := pattern.match(key):
            stages[key] = (int(match[1]), value)
    result = {}
    for key, (i, value) in stages.items():
        match = pattern.match(key)
        if match:
            i = int(match[1])
        name = (match[2] or "") if match else key
        if isinstance(value, dict):
            name = value.get("name", name)
            value = _first(value, "passed", "success", "ok")
        result[i] = {"id": f"S{i}", "name": str(name).replace("_", " "),
                     "passed": bool(value) if value in (True, False) else None}
    return [result[i] for i in sorted(result)]


def _timings(row):
    # Some controllers record their own phase dictionary, others emit flat columns.
    phases = {k.removesuffix("_ms"): v for k, v in _mapping(row.get("timings_ms")).items()}
    timings = {}
    for label, keys in (("Perceive", ("perceive", "perception", "initial_perceive")),
                        ("ESDF", ("esdf",)), ("Grasp", ("grasp_synth", "grasp")),
                        ("Plan", ("plan", "planning")), ("Place", ("place_synth", "place"))):
        values = [_first(row, *(k + "_ms" for k in keys))]
        values.extend(phases.pop(k, None) for k in keys)
        for value in values:
            if _number(value) and value >= 0:
                timings[label] = value
                break
    for name, value in phases.items():
        if _number(value) and value >= 0 and name != "total":
            timings[name.replace("_", " ").capitalize()] = value
    return timings


def _programs(row):
    """Diff each rejected source against the next attempt in that same request."""
    requests = _items(row.get("turns")) or _items(row.get("requests")) or [row]
    programs = []
    for request in requests:
        request = _mapping(request)
        source = _first(request, "source", "dsl", "program_source", "generated_program", "program")
        repairs = _items(request.get("compile_repairs"))
        if source is None and not repairs and "compile_attempts" not in request:
            continue
        compiled = isinstance(source, (list, dict))
        if compiled:
            source = json.dumps(source, ensure_ascii=False, indent=2)
        diffs = []
        for i, entry in enumerate(repairs):
            entry = _mapping(entry)
            before = _first(entry, "source", "before", "old_source")
            after = _first(entry, "after", "new_source")
            if after is None:
                if i + 1 < len(repairs):
                    after = _first(_mapping(repairs[i + 1]), "source", "before")
                elif not compiled:
                    after = source
            diff = entry.get("diff")
            if isinstance(before, str) and isinstance(after, str):
                diff = "\n".join(list(difflib.unified_diff(
                    before.splitlines(), after.splitlines(), lineterm="",
                ))[2:])
            diffs.append({"attempt": entry.get("attempt", i + 1), "error": entry.get("error"),
                          "diff": diff, "rejected": before if diff is None else None})
        programs.append({
            "source": source, "compiled": compiled, "repairs": diffs,
            "attempts": request.get("compile_attempts", len(repairs) + 1),
            "instruction": request.get("instruction"), "turn": request.get("turn"),
            "stop_reason": request.get("stop_reason"),
            **{k: request.get(k) for k in ("model", "provider", "request_to_ready_s",
                                          "request_to_action_s")},
        })
    return programs


def _counts(outcomes):
    n = len(outcomes)
    passed, failed = outcomes.count(True), outcomes.count(False)
    return {"total": n, "passed": passed, "failed": failed, "unscored": n - passed - failed,
            "pass_rate": passed / n if n else None}


def _normalize(rows):
    episodes, groups, outcomes = [], {}, []
    for item in rows:
        row = item if isinstance(item, dict) else {"error": "Invalid episode", "value": item}
        fields = {}
        for key in ("metrics", "audit", "physical", "geometry"):
            fields.update(_mapping(row.get(key)))
        fields.update(row)
        passed, basis = _outcome(fields)
        group, method, role = _labels(fields)
        outcomes.append(passed)
        groups.setdefault((group, method, role), []).append(passed)
        # Keep producer fields intact (including Session.verified), with all
        # derived display data under a separate namespace.
        view = dict(group=group, method=method, role=role, passed=passed, basis=basis,
                    geometry=_geometry(fields), timings_ms=_timings(fields),
                    stages=_stages(fields), programs=_programs(fields))
        episodes.append(dict(row, studio=view))
    comparison = [dict(group=group, method=method, role=role, **_counts(values))
                  for (group, method, role), values in groups.items()]
    return episodes, comparison, _counts(outcomes)


def load_receipt(path: Path) -> dict:
    """Check the original canonical JSON before adding any display fields.

    Benchmarks sign payload alone. Session receipts sign format + result.
    Missing or mismatched signatures leave the data inspectable with verified=False.
    Each episodes[i]["studio"] holds the normalized verdict, geometry, timings,
    stages and programs. Both groups and metrics count every scheduled row.
    """
    path = Path(path)
    record = json.loads(path.read_bytes())
    if not isinstance(record, dict):
        raise ValueError(f"{path.name}: expected a RUA JSON object")
    digest = record.pop("sha256", None)
    is_v20 = False
    if digest is None and isinstance(record.get("receipt_sha256"), str):
        digest = record.pop("receipt_sha256")
        is_v20 = True
    payload = record.get("payload", record)
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name}: expected an object payload")
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=is_v20, allow_nan=False,
                           separators=(",", ":")).encode("utf-8")
    computed = hashlib.sha256(canonical).hexdigest()
    kind = str(payload.get("format") or ("v2.0 benchmark" if is_v20 else "benchmark"))
    if isinstance(payload.get("result"), dict):
        rows = [payload["result"]]
        default_title = "RUA Session"
    else:
        rows = _first(payload, "episodes", "rows", "results", "trials")
        if rows is None and any(k in payload for k in ("success", "native_success", "passed", "requests")):
            rows = [payload]
        if is_v20 and payload.get("benchmark"):
            bname = str(payload["benchmark"])
            paradigm = payload.get("paradigm") or ""
            model_name = payload.get("model") or payload.get("provider") or ""
            default_title = " · ".join(str(x) for x in (bname, paradigm, model_name) if x)
        else:
            default_title = path.stem
    if not isinstance(rows, list):
        raise ValueError(f"{path.name}: no RUA episodes or session result")
    if is_v20 and payload.get("model"):
        rows = [
            ({**r, "model": payload["model"]} if isinstance(r, dict) and "model" not in r else r)
            for r in rows
        ]
    episodes, groups, metrics = _normalize(rows)
    return {
        "name": path.name, "title": str(payload.get("title") or default_title),
        "format": kind, "schema": payload.get("schema"),
        "sha256": digest, "computed_sha256": computed,
        "verified": isinstance(digest, str) and digest == computed,
        "metadata": _mapping(payload.get("metadata")), "runtime": _mapping(payload.get("runtime")),
        "episodes": episodes, "groups": groups, "metrics": metrics,
        "summary": payload.get("summary", []), "aggregate": payload.get("aggregate", []),
    }


def _load_paths(paths):
    receipts, seen, issues = [], set(), []
    for root in map(Path, paths):
        directory = root.is_dir()
        files = sorted(root.rglob("*.json")) if directory else [root]
        for path in files:
            key = path.resolve()
            if key in seen or directory and not path.is_file():
                continue
            seen.add(key)
            try:
                receipt = load_receipt(path)
            except (OSError, ValueError) as exc:
                if not directory:
                    raise
                issues.append(f"{path.name} ({type(exc).__name__})")
                continue
            if directory:
                receipt["name"] = str(path.relative_to(root))
            receipts.append(receipt)
    if not receipts:
        raise ValueError("No RUA JSON receipts found")
    return {"receipts": receipts, "skipped": issues}


_CSS = """
:root{color-scheme:dark;--bg:#0b131e;--panel:#111e2c;--line:#263747;--fg:#e7eff7;
 --dim:#94aabe;--aqua:#53e3c6;--amber:#ffb670;--blue:#80b8ff;--violet:#bca6ff;
 --mono:ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;color:var(--fg);background:var(--bg);font:14px/1.45 system-ui,sans-serif;
 font-variant-numeric:tabular-nums;scrollbar-color:#385269 transparent}
h1,h2,p,pre{margin:0}h1{font-size:clamp(19px,2vw,26px);letter-spacing:-.035em;line-height:1.24}
h2,.section{font-size:14px;font-weight:610;letter-spacing:-.01em}
.mono,pre,code,.pill,.tag,th,.value,.over{font-family:var(--mono)}
.muted,small,summary{color:var(--dim)}small,.small{font-size:12px}
.good,.on{color:var(--aqua)}.bad,.baseline{color:var(--amber)}.reference{color:var(--violet)}
.over,th{font-size:11px;text-transform:uppercase;letter-spacing:.09em;color:var(--dim);font-weight:500}
.cut{min-width:0;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
button,input,select{font:inherit;font-size:12px;color:inherit;max-width:100%;min-width:0;
 border:1px solid #33495d;background:#0d1926;border-radius:7px;padding:7px 10px}
button,select,summary{cursor:pointer}button{font-weight:550;white-space:nowrap}
button:hover:not(:disabled),select:hover{background:#1d3142;border-color:#597486}
button[aria-pressed=true],button[aria-pressed=true]:hover{color:var(--aqua);border-color:#377c78;background:#163a3e}
button:disabled{opacity:.42;cursor:default}
:focus-visible{outline:2px solid var(--aqua);outline-offset:-2px}
input[type=search]{width:clamp(118px,17vw,250px)}
input[type=range]{accent-color:var(--aqua);padding:0;flex:1;cursor:pointer}
input::placeholder{color:#849eb4}
.row,.between,.head,.brand,.logo,.pills,.legend{display:flex;align-items:center;gap:9px;min-width:0}
.between,.head{justify-content:space-between}.pills,.legend{flex-wrap:wrap;gap:6px}
.grow{flex:1;min-width:0}.wrap{max-width:1660px;width:95%;margin:0 auto}
header{background:#0f1b28;border-bottom:1px solid var(--line)}
header .wrap{min-height:68px;gap:20px}
.brand{font-weight:650;font-size:18px;letter-spacing:-.035em;white-space:nowrap;margin-right:auto}
.logo{font-weight:800;letter-spacing:.05em;color:var(--aqua);gap:7px}
.tag,.pill{font-weight:500;font-size:11px;border-radius:5px;padding:4px 8px;line-height:1.3;display:inline-block}
.tag{border:1px solid #344758;color:var(--dim);padding:2px 6px}
.pill{border:1px solid transparent;background:#223448;white-space:nowrap}
.pill.good{background:#123835;border-color:#235752}.pill.bad{background:#392b24;border-color:#664937}
#seal{letter-spacing:.04em;font-weight:650;padding:7px 10px}
#receipt{width:clamp(190px,33vw,470px);font-size:13px;text-overflow:ellipsis}
main{padding:22px 0 28px}
.summary{display:grid;grid-template-columns:minmax(180px,2.3fr) repeat(4,minmax(103px,.68fr));
 align-items:center;gap:12px;margin-bottom:18px}
.summary h1{overflow-wrap:anywhere;margin:5px 0 4px}
.kpi{padding:13px 16px;background:linear-gradient(125deg,#142434,#101d2c);
 border-radius:10px;border:1px solid var(--line);height:100%;display:flex;flex-direction:column;justify-content:center}
.kpi strong{font-size:clamp(21px,1.85vw,28px);letter-spacing:-.04em;font-weight:590;line-height:1.35}
.dashboard{display:grid;grid-template-columns:minmax(0,1.68fr) minmax(365px,1fr);
 grid-template-rows:auto auto;gap:16px;align-items:stretch}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;
 overflow:hidden;min-width:0;box-shadow:0 6px 16px #0509141c}
.head{border-bottom:1px solid var(--line);padding:12px 16px;min-height:55px;flex-wrap:wrap}
.head h2{display:flex;align-items:center;gap:8px}.icon{color:var(--aqua);display:inline-flex}
.viewport{position:relative;background:radial-gradient(ellipse at 50% 55%,#142838,#09131f 86%)}
#world{display:block;width:100%;height:clamp(330px,42vh,515px);cursor:grab;touch-action:none}
#world:active{cursor:grabbing}
.hud{position:absolute;left:15px;right:15px;top:13px;pointer-events:none;gap:8px;
 font:11px/1.5 var(--mono);color:var(--dim);align-items:start;text-shadow:0 1px 4px #07121d}
#viewTitle{color:#d2e6f4;font-size:12px;font-weight:550}
#scale{white-space:nowrap;text-align:right}
#viewNote{position:absolute;bottom:12px;right:14px;text-align:right;color:var(--dim);
 font:11px/1.5 var(--mono);max-width:72%;pointer-events:none;text-shadow:0 1px 3px #000}
#coords{padding:10px 15px;border-top:1px solid var(--line);min-height:41px;
 gap:5px 16px;color:var(--dim);font-size:11px;font-family:var(--mono);overflow-wrap:anywhere}
#timeline{padding:9px 14px;border-top:1px solid var(--line)}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:currentColor;margin-right:6px}
#inspector{grid-column:2;grid-row:1/3;display:flex;flex-direction:column;min-height:0}
#identity{padding:15px 17px 0}#identity p{font-size:16px;font-weight:590;overflow-wrap:anywhere}
#identity small{display:block;margin-top:4px;overflow-wrap:anywhere}
#stages:not(:empty){margin:12px 0 0}#stages .pill{white-space:normal;overflow-wrap:anywhere}
.tabs{margin:8px 0 0;padding:0 17px;border-bottom:1px solid var(--line);gap:16px;flex-wrap:wrap}
.tabs button,.tabs button:hover:not(:disabled){border:none;border-radius:0;background:none;color:var(--dim);
 padding:12px 1px 10px;border-bottom:2px solid transparent;font-size:13px}
.tabs button[aria-pressed=true],.tabs button:hover:not(:disabled){color:var(--aqua);border-color:var(--aqua)}
#detail{overflow:auto;padding:0 17px 15px;flex:1 1 0;height:0;scrollbar-width:thin}
#detail .section{margin:18px 0 10px}#detail .section small{font-weight:400}
#detail .hint{line-height:1.6;margin:11px 0;color:var(--dim);font-size:12px;overflow-wrap:anywhere}
#detail .notice{border-left:2px solid var(--amber);padding:7px 10px;background:#ffb6700a;color:var(--amber)}
.measures{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));column-gap:18px}
.measure{padding:8px 0;border-bottom:1px solid var(--line);gap:5px 12px;flex-wrap:wrap;font-size:12px;
 color:#aac0d1;overflow-wrap:anywhere}
.value{color:var(--fg);font-weight:500}.measure .pill{font-size:10px;padding:2px 6px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:9px;margin:14px 0}
.pair>div{border:1px solid #294458;background:#102637;border-radius:8px;padding:9px 11px}
.pair .mono{display:block;margin-top:4px;color:var(--aqua);font-size:17px}
.water{display:grid;grid-template-columns:minmax(65px,auto) 1fr auto;align-items:center;gap:7px 10px;
 font:11px var(--mono);color:var(--dim)}
.water .value{text-align:right}.track{background:#213449;border-radius:4px;overflow:hidden;height:9px}
.track i{display:block;height:100%;border-radius:4px;background:var(--aqua)}
.track:nth-of-type(4n+2) i{background:var(--blue)}.track:nth-of-type(4n+3) i{background:var(--violet)}
.track:nth-of-type(4n+4) i{background:var(--amber)}
pre{background:#0a1520;border:1px solid var(--line);border-radius:8px;padding:12px;
 font-size:12px;line-height:1.65;white-space:pre-wrap;overflow-wrap:anywhere;tab-size:4}
.kw{color:#c7a5ff}.call{color:var(--blue)}.str{color:var(--aqua)}.num{color:var(--amber)}
.comment{color:#8199ad}.added,.deleted{display:block;color:var(--aqua);background:#153934}
.deleted{color:#ffb198;background:#3a2728}.same{display:block}
details{margin-top:14px}summary{font-size:12px;overflow-wrap:anywhere}details[open] summary{margin-bottom:8px}
.table-wrap{overflow:auto;max-height:298px;min-height:122px}
table{width:100%;text-align:left;border-spacing:0;font-size:12px}
th{position:sticky;top:0;background:#152536;z-index:1}
td,th{padding:10px 14px;border-bottom:1px solid var(--line)}
td{overflow-wrap:anywhere}td:first-child,td:nth-last-child(2){color:var(--dim);font-family:var(--mono)}
td:last-child,th:last-child{text-align:right}tbody tr{cursor:pointer}
tbody tr:hover{background:#1a3042}tbody tr[aria-selected=true]{background:#153637}
tr[aria-selected=true] td:first-child{box-shadow:inset 3px 0 var(--aqua);color:var(--aqua)}
tr small{display:block;font-size:11px;margin-top:2px}
.empty{padding:24px;text-align:center;color:var(--dim)}
.compare{margin-top:16px}.compare .legend{font-size:12px;gap:16px}
#plot{max-height:450px;overflow:auto;padding:10px 16px}#chart{display:block;width:100%;min-width:670px}
#chart text{font:12px var(--mono);fill:#c6d8e7}#chart .group{font:600 13px system-ui;fill:#eef6ff}
#fileInfo{margin:15px 0;overflow-wrap:anywhere}#fileInfo pre{max-height:340px;overflow:auto;margin-top:10px}
#issues{color:var(--amber);overflow-wrap:anywhere;margin:0 0 12px}
@media(max-width:1060px){.summary{grid-template-columns:1.9fr repeat(4,1fr);gap:8px}
 .dashboard{grid-template-columns:minmax(0,1.36fr) minmax(340px,1fr);gap:12px}
 .kpi{padding:10px}.head{padding:10px 12px}td,th{padding:9px 10px}.measures{column-gap:10px}
 .wrap{width:96%}.receipt-label{display:none}}
@media(max-width:850px){.dashboard{display:flex;flex-direction:column}.summary{grid-template-columns:repeat(4,1fr)}
 .summary>div:first-child{grid-column:1/-1;margin-bottom:5px}#detail{height:auto;flex:auto;max-height:540px}
 #episodes{order:3}.wrap{width:95%}header .wrap{padding:11px 0;flex-wrap:wrap;gap:10px}
 #receipt{flex:1;width:auto}.brand{font-size:16px}.kpi strong{font-size:21px}}
@media(max-width:560px){.brand{order:0}#receipt{order:2;flex-basis:100%;width:100%}#seal{order:1}
 .kpi{padding:8px}.kpi .over{font-size:9px;letter-spacing:.01em}.kpi strong{font-size:18px}
 .head h2{font-size:13px}.head button{font-size:11px;padding:6px 7px}.head{gap:7px}
 #world{height:320px}.summary{gap:5px}main{padding-top:14px}#search{width:135px}
 .measures{grid-template-columns:1fr}.compare .legend{gap:9px}td,th{padding:8px}}
"""

_BODY = """
<header><div class="wrap between">
 <div class="brand" aria-label="RUA v2.0 Studio"><span class="logo">
  <svg width="30" height="30" viewBox="0 0 32 32" fill="none" aria-hidden="true">
   <path d="M4 10 16 3l12 7v12l-12 7-12-7zM4 10l12 7 12-7M16 17v12" stroke="currentColor" stroke-width="2"/>
   <path d="m10 7 12 7v6l-5 3" stroke="currentColor" stroke-width="2"/>
  </svg>RUA</span> Studio <span class="tag">v2.0</span></div>
 <label class="over receipt-label" for="receipt">Receipt</label>
 <select id="receipt" aria-label="Select receipt"></select>
 <span id="seal" class="pill" role="status"></span>
</div></header>
<main class="wrap">
 <noscript>Enable JavaScript to inspect this offline receipt.</noscript>
 <div id="issues" class="small" hidden></div>
 <div class="summary">
  <div><div class="over good" id="kind"></div><h1 id="title"></h1><small id="subtitle"></small></div>
  <div class="kpi"><span class="over">Pass rate</span><strong class="good" id="rate"></strong></div>
  <div class="kpi"><span class="over">Passed</span><strong id="passed"></strong></div>
  <div class="kpi"><span class="over">Failed</span><strong id="failed"></strong></div>
  <div class="kpi"><span class="over">Unscored</span><strong id="unknown"></strong></div>
 </div>
 <div class="dashboard">
  <section class="panel">
   <div class="head"><h2><span class="icon" aria-hidden="true">◈</span> 3D workspace</h2>
    <div class="row"><button id="rotate" aria-pressed="false">Auto-rotate</button>
     <button id="reset">Reset view</button></div></div>
   <div class="viewport">
    <canvas id="world" tabindex="0" aria-label="Workspace. Drag to orbit, scroll to zoom, or use arrow keys and plus or minus."></canvas>
    <div class="hud between"><div class="grow"><div id="viewTitle" class="cut"></div>
     <div id="viewMode"></div></div><div id="scale"></div></div>
    <div id="viewNote"></div>
   </div>
   <div id="timeline" class="row" hidden><button id="play">Play</button>
    <input id="sample" type="range" min="0" aria-label="Recorded sample"><span class="mono small" id="sampleIndex"></span></div>
   <div id="coords" class="legend"></div>
  </section>
  <aside class="panel" id="inspector">
   <div class="head"><h2>Episode inspector <span id="episodeId" class="tag"></span></h2>
    <div class="row"><span id="outcome"></span>
     <button id="prev" aria-label="Previous episode">←</button>
     <button id="next" aria-label="Next episode">→</button></div></div>
   <div id="identity"><p id="name"></p><small id="byline"></small><div id="stages" class="pills"></div></div>
   <div class="tabs row"><button id="auditTab" aria-pressed="true">Physical audit</button>
    <button id="programTab" aria-pressed="false">DSL program</button>
    <button id="recordTab" aria-pressed="false">JSON</button></div>
   <div id="detail"><div id="audit"></div><div id="program" hidden></div><div id="record" hidden></div></div>
  </aside>
  <section class="panel" id="episodes">
   <div class="head"><h2>Episodes <span class="tag" id="count"></span></h2>
    <div class="row"><input id="search" type="search" placeholder="Scene, robot, seed…" aria-label="Filter episodes">
     <select id="status" aria-label="Verdict filter"><option value="">All results</option>
      <option>Pass</option><option>Fail</option><option>Unscored</option></select></div></div>
   <div class="table-wrap"><table><thead><tr><th>#</th><th>Scene / Robot</th><th>Method</th>
    <th>Seed</th><th>Result</th></tr></thead><tbody id="rows"></tbody></table>
    <div class="empty" id="noRows" hidden>No matching episodes</div></div>
  </section>
 </div>
 <section class="panel compare">
  <div class="head"><h2>Pass rate by group <small>All scheduled episodes</small></h2>
   <div class="legend"><span class="on"><i class="dot"></i>RUA ON</span>
    <span class="baseline"><i class="dot"></i>OFF / Baseline</span>
    <span class="reference"><i class="dot"></i>Reference</span></div></div>
  <div id="plot"><svg id="chart" role="img" aria-label="Grouped pass rates by scene, robot and method"></svg></div>
 </section>
 <details id="fileInfo"><summary>Receipt metadata &amp; integrity</summary><pre id="meta"></pre></details>
</main>
"""


# All data-dependent DOM text goes through textContent, even for SVG, DSL and diffs.
_APP = r"""
"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("data").textContent);
const color = {on:"#53e3c6",baseline:"#ffb670",reference:"#bca6ff",blue:"#80b8ff",dim:"#94aabe"};
const text = value => value == null ? "—" : typeof value === "object" ? JSON.stringify(value) : String(value);
const clean = s => text(s).replaceAll("_"," ");
const num = Number.isFinite;
const fmt = (n,digits=2) => num(n) ? String(+n.toFixed(digits)) : "—";
const pct = fraction => num(fraction) ? fmt(fraction*100,1)+"%" : "—";
const parts = a => a.filter(x=>x!=null && x!=="").map(text).join(" · ");
const pretty = value => JSON.stringify(value,null,2);
const verdict = ok => ok==null ? "Unscored" : ok ? "Pass" : "Fail";
const tone = ok => ok==null ? "muted" : ok ? "good" : "bad";
function add(parent,tag,cls="",value=null) {
  const el = document.createElement(tag);
  if(cls) el.className = cls;
  if(value!=null) el.textContent = text(value);
  parent.append(el);
  return el;
}
function section(parent,title,note) {
  const line = add(parent,"div","section between",title);
  if(note) add(line,"small","mono",note);
}
function pill(parent,value,label=verdict(value)){
  return add(parent,"span","pill "+tone(value),label);
}
function fold(parent,title,content){
  const d=add(parent,"details");
  add(d,"summary","",title);
  add(d,"pre","",pretty(content));
}
function latency(parent,r) {
  if(!num(r.request_to_ready_s) && !num(r.request_to_action_s)) return;
  const line=add(parent,"div","pair");
  for(const [label,v] of [["Request → ready",r.request_to_ready_s],["Request → action",r.request_to_action_s]]){
    const cell=add(line,"div");
    add(cell,"small","",label);
    add(cell,"span","mono",num(v)?fmt(v,3)+" s":"—");
  }
}
function waterfall(parent,timings) {
  const rows=Object.entries(timings), total=rows.reduce((n,item)=>n+item[1],0);
  section(parent,"Timing waterfall",rows.length?fmt(total)+" ms recorded":"");
  if(!rows.length){
    add(parent,"p","hint","No phase timings recorded.");
    return;
  }
  const water=add(parent,"div","water");
  let offset=0;
  for(const [label,value] of rows){
    add(water,"span","cut",label).title=label;
    const bar=add(add(water,"div","track"),"i");
    bar.style.marginLeft=pct(offset/(total||1));
    bar.style.width=pct(value/(total||1));
    add(water,"span","value",fmt(value,3)+" ms");
    offset+=value;
  }
}
const auditFields = [
 ["500 Hz Harness & Skills", "physical_success qualified_success model_activated tier_used delta_loc reuse_rate llm_calls tokens_in tokens_out step_us_p50 step_us_p95 step_us_p99 step_us_max deadline_miss_rate patch_overrun_count fault_detection_ms ticks_executed"],
 ["Cross-Species Telemetry", "hand_type fault_mode survived_cradle thumb_faulted max_achieved_rot_deg final_yaw_err_deg final_palm_dist_m free_flight_ms horizontal_dist_m catch_hold_ms max_tilt_deg rmse_m survived_s box_err_m box_moved_m valve_angle_deg hold_s gates_passed drop_err_m collision_count min_alt_m"],
 ["Physical checks", "lifted placed released stable_post_release on_support upright seated seated_at_28mm collision_free task_success transfer_complete left_held right_held dropped target_clear slab_stable slab_on_table composition_ok controller_completed completed verified live_physics"],
 ["Position & contact", "peak_rise_m lift_m peak_z_m xy_error_m final_error_m height_error_m pos_tol_m insertion_depth_m target_depth_m radial_err_xy_m radial_err_m radial_error_m radial_offset_m clearance_mm upright_deg tilt_deg relative_tilt_deg episode_max_contact_force_n peak_force_n episode_max_penetration_mm max_penetration_mm min_clearance_m min_inter_arm_clearance_m inter_arm_clearance_m interarm_min_distance_m interarm_contact_substeps shared_grip_substeps socket_drift_mm socket_max_tilt_deg drift_reduction_mm linear_m_s angular_rad_s settling_s substeps_500hz missing_control_ticks"],
 ["Calibration", "calibrated calibration_ticks wiring_exact wiring_residual wiring_tcp_error_m probes calibration_residual_m camera_translation_error_m camera_rotation_error_deg camera_residual_m camera_translation_mm camera_rotation_deg"],
 ["Screw axis", "joint joint_type controller_joint_type joint_type_correct axis_angle_error_deg qpos_achieved qpos_threshold regrasps"],
 ["Control & recovery", "detected injected valid_disturbance dropped_in_air true_relift recovered detection_latency_ms recovery_steps false_positives knock_shift_m spiral_points_searched spiral_pitch_m wedge_recoveries touchdown_detected controller_insertion_depth_m max_effort_proxy push_strokes controller_initial_error_m controller_final_error_m controller_final_yaw_error_rad peak_drawer_qpos_m final_drawer_qpos_m controller_min_inter_arm_clearance_m control_ticks control_budget"],
 ["Handoff", "donor_hold_index receiver_hold_index landing_xy_error_m unsupported_fall_m"],
 ["Workshop checks", "slab_linear_m_s slab_angular_rad_s settling_substeps"],
 ["Agent & execution", "compile_attempts compile_repairs_count total_compile_repairs total_turns termination adapted change_to_ready_s change_to_action_s ttft_s adapt_s request_to_done_s standby_steps steps total_steps total_standby_steps ticks elapsed_s session_elapsed_s total_s"],
 ["Showcase", "first_video_frame video_frames"]
];
const labels = new Map(Object.entries({
  episode_max_contact_force_n:"Peak force",episode_max_penetration_mm:"Penetration",
  min_inter_arm_clearance_m:"Min inter-arm gap",interarm_min_distance_m:"Min inter-arm gap",
  controller_min_inter_arm_clearance_m:"Controller inter-arm gap",stable_post_release:"Stable after release",
  upright_deg:"Tilt",radial_err_xy_m:"Radial offset",radial_err_m:"Radial offset",
  xy_error_m:"XY error",peak_rise_m:"Peak lift",true_relift:"True re-lift",wiring_tcp_error_m:"Wiring TCP error",
  qpos_achieved:"Joint travel",qpos_threshold:"Travel threshold",ttft_s:"First token",
  substeps_500hz:"500 Hz substeps",verified:"Session check",composition_ok:"Composition",
  spiral_points_searched:"Spiral points",compile_repairs_count:"Compile repairs"
}));
function measure(parent,key,v,unit) {
  const suffix = key.match(/_(m_s|rad_s|deg|rad|mm|m|ms|s|n)$/);
  let name = labels.get(key) || clean(suffix?key.slice(0,-suffix[0].length):key);
  const row=add(parent,"div","between measure");
  row.title=key;
  add(row,"span","",name.charAt(0).toUpperCase()+name.slice(1));
  if(typeof v==="boolean"){
    pill(row,key==="dropped"?!v:v,v?"Yes":"No");
    return;
  }
  if(num(v)){
    let u=key.startsWith("qpos_")?unit:suffix?.[1];
    if(u==="m"){v*=1000;u="mm";}
    const symbols={m_s:"m/s",rad_s:"rad/s",n:"N",deg:"°"};
    if(Object.hasOwn(symbols,u)) u=symbols[u];
    v=fmt(v,Math.abs(v)<0.01?6:3)+(u?(u==="°"?"":" ")+text(u):"");
  }
  add(row,"span","value",v);
}
function audit(r) {
  const parent=$("audit"),v=r.studio;
  const f={...r.metrics,...r.audit,...r.physical,...r};
  latency(parent,f);
  if(f.error || f.reason || f.detail || f.controller_reason)
    add(parent,"p",f.error?"hint notice":"hint",parts([f.error,f.detail,f.reason||f.controller_reason]));
  let count=0;
  for(const [title,keys] of auditFields){
    const present=keys.split(" ").filter(k=>f[k]!=null && typeof f[k]!=="object");
    if(!present.length) continue;
    count+=present.length;
    section(parent,title);
    const grid=add(parent,"div","measures");
    present.forEach(k=>measure(grid,k,f[k],f.qpos_unit));
    if(title==="Physical checks" && v.timings_ms && Object.keys(v.timings_ms).length)
      waterfall(parent,v.timings_ms);
  }
  if(!count) add(parent,"p","hint","No physical measurements recorded for this episode.");
  if(!parent.querySelector(".water")) waterfall(parent,v.timings_ms);
  if(v.programs.length){
    const button=add(parent,"button","","Inspect DSL & compile repairs →");
    button.style.marginTop="14px";
    button.onclick=()=>selectTab("program");
  }
  for(const key of ["operations","events","recovery_receipts","sensor_events","controller_metrics","planner_calls"]){
    const rows=r[key];
    if(rows && Object.keys(rows).length) fold(parent,clean(key)+" · "+Object.keys(rows).length,rows);
  }
}
function highlight(parent,source){
  const box=add(parent,"pre");
  const token=/(#[^\n]*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\b(?:def|if|elif|else|for|in|return|and|or|not|True|False|None|true|false|null)\b|\b[A-Za-z_]\w*(?=\s*\()|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)/g;
  text(source).split(token).forEach((s,i)=>{
    if(i%2===0){box.append(s);return;}
    const cls=s[0]==="#"?"comment":/^["']/.test(s)?"str":/^\d/.test(s)?"num":
      /^(def|if|elif|else|for|in|return|and|or|not|True|False|None|true|false|null)$/.test(s)?"kw":"call";
    add(box,"span",cls,s);
  });
}
function programs(r){
  const parent=$("program");
  r.studio.programs.forEach((p,i)=>{
    section(parent,p.turn==null?"Request "+(i+1):"Turn "+text(p.turn),parts([p.provider||r.provider,p.model]));
    if(p.instruction) add(parent,"p","hint",p.instruction);
    if(p.stop_reason) add(parent,"p","hint notice",p.stop_reason);
    latency(parent,p);
    add(parent,"p","hint",parts(["Compile attempts "+text(p.attempts),"Repairs "+p.repairs.length]));
    section(parent,p.compiled?"Compiled steps":"Generated DSL program");
    if(p.source!=null) highlight(parent,p.source);
    else add(parent,"p","hint","Source unavailable.");
    for(const repair of p.repairs){
      section(parent,"Repair diff · attempt "+text(repair.attempt));
      if(repair.error) add(parent,"p","hint notice",repair.error);
      if(repair.diff){
        const box=add(parent,"pre");
        for(const line of text(repair.diff).split("\n")){
          add(box,"span",line[0]==="+"?"added":line[0]==="-"?"deleted":"same",line||" ");
        }
      }else if(repair.rejected) highlight(parent,repair.rejected);
      else add(parent,"p","hint",repair.diff===""?"Source unchanged.":"Diff unavailable.");
    }
  });
}
let receipt,selected=-1,visible=[],tab="audit";
const tabs=["audit","program","record"];
function selectTab(name){
  tab=name;
  for(const key of tabs){
    $(key).hidden=key!==name;
    $(key+"Tab").setAttribute("aria-pressed",String(key===name));
  }
  const row=receipt.episodes[selected];
  if(row && !$(name).hasChildNodes()){
    if(name==="audit") audit(row);
    if(name==="program") programs(row);
    if(name==="record"){
      const {studio,...original}=row;
      section($("record"),"Recorded fields");
      add($("record"),"pre","",pretty(original));
    }
  }
  $("detail").scrollTop=0;
}
tabs.forEach(name=>$(name+"Tab").onclick=()=>selectTab(name));
function inspect(index,scroll=false){
  $("row"+selected)?.setAttribute("aria-selected","false");
  selected=index;
  const tr=$("row"+selected),pos=visible.indexOf(index),r=receipt.episodes[index],v=r?.studio;
  tr?.setAttribute("aria-selected","true");
  if(scroll) tr?.scrollIntoView({block:"nearest"});
  $("prev").disabled=pos<=0;
  $("next").disabled=pos<0 || pos===visible.length-1;
  for(const key of [...tabs,"outcome","stages"]) $(key).replaceChildren();
  $("episodeId").textContent=r?"#"+(index+1):"—";
  $("programTab").hidden=!v?.programs.length;
  $("name").textContent=v?clean(v.group):"No episode selected";
  $("byline").textContent=v?parts([clean(v.method),r.seed!=null?"Seed "+text(r.seed):null,clean(v.basis)]):"";
  if(v){
    pill($("outcome"),v.passed);
    for(const s of v.stages)
      pill($("stages"),s.passed,s.id+" "+s.name+(s.passed==null?" · —":s.passed?" ✓":" ×"));
    $("programTab").textContent="DSL program"+(v.programs.length>1?" ("+v.programs.length+")":"");
  }
  selectTab(tab==="program" && !v?.programs.length?"audit":tab);
  workspace.set(r);
}
$("prev").onclick=()=>inspect(visible[visible.indexOf(selected)-1],true);
$("next").onclick=()=>inspect(visible[visible.indexOf(selected)+1],true);
function filter(){
  const query=$("search").value.trim().toLowerCase().split(/\s+/),status=$("status").value;
  const body=$("rows");
  body.replaceChildren();
  visible=[];
  receipt.episodes.forEach((r,index)=>{
    const v=r.studio;
    if(status && verdict(v.passed)!==status) return;
    const label=parts([index+1,v.group,v.method,r.seed!=null?"Seed "+text(r.seed):null,r.model_id,r.object,r.error,r.reason,
      r.left_robot,r.right_robot,r.criterion,r.audit_status]).toLowerCase();
    if(!query.every(word=>label.includes(word)||clean(label).includes(word))) return;
    visible.push(index);
    const tr=add(body,"tr");
    tr.id="row"+index;
    tr.tabIndex=0;
    tr.onclick=()=>inspect(index);
    tr.onkeydown=e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();inspect(index);}};
    add(tr,"td","",index+1);
    const [scene,...rest]=v.group.split(" · ");
    const cell=add(tr,"td","",clean(scene));
    if(rest.length) add(cell,"small","",parts(rest));
    add(tr,"td",v.role,clean(v.method));
    add(tr,"td","",text(r.seed));
    pill(add(tr,"td"),v.passed);
  });
  $("noRows").hidden=visible.length!==0;
  $("count").textContent=visible.length+" / "+receipt.episodes.length;
  inspect(visible.includes(selected)?selected:(visible[0]??-1));
}
$("search").oninput=filter;
$("status").onchange=filter;
function chart(){
  const svg=$("chart");
  svg.replaceChildren();
  function draw(tag,attrs,value){
    const el=document.createElementNS(svg.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
    if(value!=null) el.textContent=value;
    svg.append(el);
    return el;
  }
  const groups=new Map();
  for(const g of receipt.groups){
    if(!groups.has(g.group)) groups.set(g.group,[]);
    groups.get(g.group).push(g);
  }
  const w=Math.max(670,svg.clientWidth),x0=Math.min(315,w*.35),width=w-x0-126;
  const h=groups.size*36+receipt.groups.length*26+34;
  svg.setAttribute("viewBox","0 0 "+w+" "+h);
  svg.setAttribute("height",h);
  for(let t=0;t<=100;t+=25){
    const x=x0+t*width/100;
    draw("line",{x1:x,x2:x,y1:25,y2:h,stroke:"#283d50","stroke-dasharray":"3 4"});
    draw("text",{x,y:15,"text-anchor":"middle"},t+"%");
  }
  let y=26;
  const rank={on:0,baseline:1,reference:2};
  for(const [group,rows] of groups){
    draw("text",{x:2,y:y+14,class:"group"},clean(group));
    y+=28;
    for(const g of rows.sort((a,b)=>rank[a.role]-rank[b.role])){
      const label=clean(g.method),max=Math.floor((x0-22)/7.3);
      const name=draw("text",{x:2,y:y+11},label.length>max?label.slice(0,max-1)+"…":label);
      const title=document.createElementNS(svg.namespaceURI,"title");
      title.textContent=label;
      name.append(title);
      draw("rect",{x:x0,y,width,height:12,rx:3,fill:"#223548"});
      draw("rect",{x:x0,y,width:width*g.pass_rate,height:12,rx:3,fill:color[g.role]});
      draw("text",{x:x0+width+10,y:y+11},pct(g.pass_rate)+"  "+g.passed+"/"+g.total);
      y+=26;
    }
    y+=8;
  }
}
function choose(){
  receipt=data.receipts[$("receipt").selectedIndex];
  const {metrics:m,verified,episodes,groups,...meta}=receipt;
  $("seal").className="pill "+tone(verified);
  $("seal").textContent=verified?"SHA-256 VERIFIED":"SHA-256 MISMATCH";
  $("seal").title="Recorded  "+text(receipt.sha256)+"\nComputed  "+receipt.computed_sha256;
  $("title").textContent=receipt.title;
  $("kind").textContent=parts([receipt.format,"Receipt "+($("receipt").selectedIndex+1)+" / "+data.receipts.length]);
  $("subtitle").textContent=parts([m.total+" episodes",groups.length+" groups",receipt.metadata.video]);
  $("rate").textContent=pct(m.pass_rate);
  $("passed").textContent=m.passed+" / "+m.total;
  $("failed").textContent=m.failed;
  $("failed").className=m.failed?"bad":"";
  $("unknown").textContent=m.unscored;
  $("meta").textContent=pretty(meta);
  $("search").value=$("status").value="";
  selected=-1;
  tab="audit";
  filter();
  chart();
}
"""


_VIEWPORT = r"""
// A right-handed Z-up perspective camera. Geometry and all grid increments are metres.
const workspace=(()=>{
  const canvas=$("world"),ctx=canvas.getContext("2d"),slider=$("sample");
  const aqua=color.on,amber=color.baseline,blue=color.blue,violet=color.reference,dim=color.dim;
  const plus=(a,b,t=1)=>a.map((x,i)=>x+t*b[i]);
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const norm=a=>Math.hypot(...a);
  const unit=a=>a && norm(a)>1e-10 ? a.map(x=>x/norm(a)) : null;
  const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
  const mm=x=>fmt(1000*x,2)+" mm";
  const vector=p=>p.map(x=>fmt(x,4)).join(", ");
  const zero=[0,0,0],up=[0,0,1];
  let g,center=zero,radius=1,yaw=-.63,pitch=.55,zoom=1,drag=null;
  let w,h,spin=false,playing=false,raf=0,previous=0,lastSample=0;
  function line(points,c,width=1,dash=[],fill=null){
    ctx.beginPath();
    points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));
    if(fill){ctx.fillStyle=fill;ctx.fill();}
    ctx.strokeStyle=c;
    ctx.setLineDash(dash);
    ctx.lineWidth=width;
    ctx.stroke();
    ctx.setLineDash([]);
  }
  function circle(x,y,r,c,fill=false){
    ctx.beginPath();
    ctx.arc(x,y,r,0,2*Math.PI);
    ctx.lineWidth=1.5;
    ctx.strokeStyle=c;
    ctx.stroke();
    if(fill){ctx.fillStyle=c;ctx.fill();}
  }
  function label(x,y,value,c,align="left"){
    ctx.textAlign=align;
    ctx.fillStyle=c;
    ctx.fillText(value,x,y);
  }
  function draw(){
    if(!ctx || !g) return;
    w=canvas.clientWidth;h=canvas.clientHeight;
    if(!w || !h) return;
    const dpr=Math.min(2,window.devicePixelRatio||1);
    if(canvas.width!==Math.round(w*dpr) || canvas.height!==Math.round(h*dpr)){
      canvas.width=Math.round(w*dpr);
      canvas.height=Math.round(h*dpr);
    }
    ctx.setTransform(dpr,0,0,dpr,0,0);
    ctx.clearRect(0,0,w,h);
    ctx.lineJoin=ctx.lineCap="round";
    ctx.font="11px ui-monospace,monospace";
    const sy=Math.sin(yaw),cy=Math.cos(yaw),sp=Math.sin(pitch),cp=Math.cos(pitch);
    const scale=Math.min(w,h)*1.24*zoom;
    function project(p){
      const [x,y,z]=plus(p,center,-1),forward=x*sy+y*cy;
      const k=scale/Math.max(.25*radius,3.65*radius+cp*forward-sp*z);
      return [w*.5+k*(x*cy-y*sy),h*.52-k*(sp*forward+cp*z)];
    }
    const edge=(a,b,...args)=>line([project(a),project(b)],...args);
    const notes=[],occupied=[];
    function note(p,s,c){
      const [x,y]=project(p);
      notes.push({x,y,s,c});
    }
    function pin(p,c){
      const [x,y]=project(p);
      circle(x,y,6,c+"44",true);
      circle(x,y,2.5,c,true);
    }
    function ring(p,r,c,axis=up,fill=null,dash=[]){
      const u=unit(cross(axis,Math.abs(axis[2])>.9?[0,1,0]:up)),v=cross(axis,u);
      const points=Array.from({length:49},(_,i)=>{
        const angle=i*Math.PI/24;
        return project(plus(plus(p,u,r*Math.cos(angle)),v,r*Math.sin(angle)));
      });
      line(points,c,1.5,dash,fill);
    }
    function arrow(p,dir,size,c,title,width){
      const end=plus(p,dir,size),a=project(p),b=project(end);
      const angle=Math.atan2(b[1]-a[1],b[0]-a[0]);
      const head=t=>[b[0]-12*Math.cos(angle+t),b[1]-12*Math.sin(angle+t)];
      line([a,b],c,width);
      line([head(-.42),b,head(.42)],c,width,c===amber?[6,2]:[],c);
      note(end,title,c);
    }
    function box(p,c,name,solid=false,size=g.size){
      const dims=size?.every(x=>x>0)?size:[radius*.145,radius*.145,radius*.145];
      const pts=Array.from({length:8},(_,i)=>p.map((x,j)=>x+(((i>>j)&1) ? .5 : -.5)*dims[j]));
      for(const face of [[0,1,3,2],[0,1,5,4],[1,3,7,5],[3,2,6,7],[2,0,4,6],[4,5,7,6]]){
        line([...face,face[0]].map(i=>project(pts[i])),c+"be",1.15,solid?[]:[4,4],solid?c+"20":null);
      }
      edge(p,[p[0],p[1],0],c+"80",1,[3,3]);
      pin(p,c);
      note(p,name,c);
    }
    // Grid subdivisions are chosen on a 1–2–5 scale, fixed to the world origin.
    const target=radius*.31/zoom,mag=10**Math.floor(Math.log10(target));
    const step=mag*[1,2,5,10].find(n=>mag*n>=target);
    const x0=Math.round(center[0]/step),y0=Math.round(center[1]/step);
    const span=12;
    for(let i=-span;i<=span;i++){
      const x=(x0+i)*step,y=(y0+i)*step;
      const paint=j=>j===0?"#496477":j%5===0?"#31495b":"#213649";
      edge([x,(y0-span)*step,0],[x,(y0+span)*step,0],paint(x0+i));
      edge([(x0-span)*step,y,0],[(x0+span)*step,y,0],paint(y0+i));
    }
    $("scale").textContent="GRID "+(step>=1?fmt(step)+" m":mm(step))+"  /  "+fmt(zoom,1)+"×";
    const sample=!g.path.length && g.snapshots[+slider.value];
    if(g.snapshots.length && !g.path.length){
      $("sampleIndex").textContent=sample?sample.label:"Overview";
      $("viewMode").textContent=sample?(sample.pads?"SENSOR ESTIMATE · m":"RECORDED POSITION · m"):"WORLD · m";
      $("coords").hidden=!!sample;
    }
    if(sample?.pads){
      for(const pad of sample.pads){
        ring(pad.pos,radius*.11,amber,up,amber+"17");
        note(pad.pos,clean(pad.name).slice(0,24),amber);
      }
    }else if(g.target){
      const p=g.target,t=num(g.tolerance)&&g.tolerance>0?g.tolerance:radius*.15;
      ring(p,t,amber,up,amber+"1a");
      ring(p,.71*t,amber+"95",up,null,[3,4]);
      for(const axis of [[1,0,0],[0,1,0]]) edge(plus(p,axis,-t),plus(p,axis,t),amber,1);
      note(p,"Target",amber);
    }
    for(const arm of g.arms){
      const c=arm.side==="left"?blue:violet,side=arm.side==="left"?"L":"R";
      if(arm.base){
        const p=arm.base,q=plus(p,up,radius*.05);
        ring(p,radius*.117,c+"88");
        ring(q,radius*.1,c,up,c+"33");
        pin(q,c);
        note(q,side+" · base",c);
        if(arm.tcp) edge(q,arm.tcp,c,1.5,[4,5]);
      }
      if(arm.tcp){pin(arm.tcp,c);note(arm.tcp,side+" · TCP",c);}
    }
    if(g.handoff){ring(g.handoff,radius*.09,violet);pin(g.handoff,violet);note(g.handoff,"Exchange",violet);}
    if(g.start && g.end && !g.path.length && !sample) edge(g.start,g.end,dim,1.4,[5,6]);
    if(g.start && (!sample || sample.label==="Initial")) box(g.start,blue,"Initial");
    if(g.end && (!sample || sample.label==="Final")) box(g.end,aqua,"Final",true);
    if(g.peg){pin(g.peg,blue);note(g.peg,"Peg estimate",blue);}
    for(const obj of sample?.objects||g.objects)
      box(obj.pos,sample?blue:aqua,obj.name.slice(0,24),true,obj.size);
    const anchor=g.origin||center,estimate=unit(g.estimate),world=unit(g.world);
    if(world || estimate){
      pin(anchor,dim);
      if(world) arrow(anchor,world,radius*.94,amber,"World",4);
      if(estimate){
        // A screw axis is undirected. Align signs for overlay, retain both raw vectors below.
        const sign=world && dot(world,estimate)<0?-1:1;
        arrow(anchor,estimate,sign*radius*.73,aqua,"Estimate",2.5);
      }
    }
    const socket=g.socket||g.entry;
    if(socket){
      const axis=unit(g.direction)||[0,0,-1];
      const knownAxis=!g.moving_socket || !!unit(g.direction);
      const r=num(g.radius)&&g.radius>0?g.radius:Math.min(.022,radius*.17);
      const floor=plus(socket,axis,Math.max(Math.min(.052,.34*radius),num(g.depth)?g.depth:0));
      const u=unit(cross(axis,Math.abs(axis[2])>.9?[0,1,0]:up)),v=cross(axis,u);
      ring(floor,r,amber+"88",axis,null,[4,4]);
      for(const a of [u,v]) for(const t of [-r,r]) edge(plus(socket,a,t),plus(floor,a,t),amber+"77");
      ring(socket,r,amber,axis,amber+"10");
      edge(socket,floor,amber,1,[4,3]);
      note(socket,!knownAxis?"Socket · schematic":g.socket?"Socket":"Entry estimate",amber);
      if(g.tip){
        const axisPoint=plus(socket,axis,dot(plus(g.tip,socket,-1),axis));
        if(knownAxis) edge(axisPoint,g.tip,violet,3);
        pin(g.tip,violet);
        if(g.end) edge(g.end,g.tip,aqua,2.5);
        note(g.tip,"Peg tip",violet);
      }
      if(knownAxis && num(g.depth)) edge(socket,plus(socket,axis,g.depth),blue,2);
      if(num(g.radial) || num(g.depth)){
        // Magnify the tip offset independently of the orbit camera. Only
        // vertical, fixed sockets report offsets in the world XY plane.
        const inset=g.tip && !g.moving_socket && Math.abs(axis[2])>.999;
        const x=w-14,y=h-75,bw=inset?202:142;
        ctx.fillStyle="#08141ef2";ctx.fillRect(x-bw,y-34,bw,68);
        occupied.push({left:x-bw,top:y-30,width:bw},{left:x-bw,top:y,width:bw});
        if(inset){
          const cx=x-bw+35,dx=g.tip[0]-socket[0],dy=g.tip[1]-socket[1];
          const span=Math.max(.001,Math.ceil(Math.hypot(dx,dy)*1000)/1000);
          const px=cx+23*dx/span,py=y-23*dy/span;
          circle(cx,y,23,dim+"80");
          line([[cx-26,y],[cx+26,y]],dim+"80");
          line([[cx,y-26],[cx,y+26]],dim+"80");
          line([[cx,y],[px,py]],violet,2);
          circle(px,py,2.5,violet,true);
          label(x-9,y-15,"XY radius  "+mm(span),dim,"right");
        }
        if(num(g.radial)) label(x-9,y+2,"Radial  "+mm(g.radial),violet,"right");
        if(num(g.depth)) label(x-9,y+21,"Depth   "+mm(g.depth),blue,"right");
      }
    }
    if(g.path.length){
      const i=+slider.value;
      line(g.path.map(project),blue+"80",1.5);
      line(g.path.slice(0,i+1).map(project),aqua,2);
      pin(g.path[i],aqua);
      note(g.path[i],"#"+(i+1),aqua);
      $("sampleIndex").textContent=(i+1)+" / "+g.path.length;
    }
    // Keep the labels readable even when estimate/world or tip/target coincide.
    for(const {x,y,s,c} of notes){
      if(x<0||x>w||y<0||y>h) continue;
      const bw=ctx.measureText(s).width+14;
      const left=clamp(x>w*.57?x-bw-19:x+19,6,w-bw-6);
      let top=clamp(y-32,49,h-47);
      for(let i=0;i<12;i++){
        if(!occupied.some(b=>Math.abs(top-b.top)<22 && left<b.left+b.width && left+bw>b.left)) break;
        top=top+23>h-45?49:top+23;
      }
      occupied.push({top,left,width:bw});
      line([[x,y],[clamp(x,left,left+bw),top+10]],c+"99");
      ctx.fillStyle="#0a1622ed";ctx.fillRect(left,top,bw,20);
      label(left+7,top+14,s,c);
    }
    if(!notes.length && !g.hasGeometry)
      label(w/2,h/2,"No workspace coordinates recorded",dim,"center");
    const o=[48,h-46];
    for(const [x,y,name,c] of [[cy,sy*sp,"X",amber],[-sy,cy*sp,"Y",aqua],[0,cp,"Z",blue]]){
      line([o,[o[0]+25*x,o[1]-25*y]],c,2);
      label(o[0]+36*x,o[1]-36*y+4,name,c,"center");
    }
    circle(...o,2,dim,true);
  }
  function schedule(){if(!raf) raf=requestAnimationFrame(frame);}
  function frame(now){
    raf=0;
    if(spin) yaw+=Math.min(now-previous,50)*.00032;
    previous=now;
    if(playing && now-lastSample>=(g.path.length?100:1200)){
      slider.value=+slider.value+1;
      lastSample=now;
      if(+slider.value>=+slider.max) play(false);
    }
    draw();
    if(spin || playing) schedule();
  }
  function rotate(on){
    spin=on;
    $("rotate").setAttribute("aria-pressed",String(on));
    schedule();
  }
  function play(on){
    playing=on;
    $("play").textContent=on?"Pause":"Play";
    if(on && +slider.value>=+slider.max) slider.value=0;
    lastSample=performance.now();
    schedule();
  }
  function reset(){yaw=-.63;pitch=.55;zoom=1;rotate(false);}
  function change(dx,dy,dz){
    yaw+=dx;pitch=clamp(pitch+dy,.06,1.54);zoom=clamp(zoom*Math.exp(dz),.45,6);
    schedule();
  }
  $("rotate").onclick=()=>rotate(!spin);
  $("reset").onclick=reset;
  $("play").onclick=()=>play(!playing);
  slider.oninput=()=>play(false);
  canvas.onpointerdown=e=>{
    if(e.button!==0) return;
    rotate(false);
    drag=[e.clientX,e.clientY];
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove=e=>{
    if(!drag || !canvas.hasPointerCapture(e.pointerId)) return;
    change((e.clientX-drag[0])*.009,(e.clientY-drag[1])*.008,0);
    drag=[e.clientX,e.clientY];
  };
  canvas.onlostpointercapture=()=>{drag=null;};
  canvas.addEventListener("wheel",e=>{
    e.preventDefault();
    change(0,0,-clamp(e.deltaY*(e.deltaMode?16:1),-160,160)*.0018);
  },{passive:false});
  canvas.onkeydown=e=>{
    const keys={ArrowLeft:[-.1,0,0],ArrowRight:[.1,0,0],ArrowUp:[0,.1,0],ArrowDown:[0,-.1,0],
                "+":[0,0,.15],"-":[0,0,-.15]};
    if(Object.hasOwn(keys,e.key)){e.preventDefault();change(...keys[e.key]);}
  };
  new ResizeObserver(schedule).observe(canvas);
  function set(row){
    const v=row?.studio;
    g=v?.geometry || {arms:[],path:[],objects:[],snapshots:[]};
    if(g.start && g.end && !g.snapshots.length && !g.path.length)
      g={...g,snapshots:[{label:"Initial"},{label:"Final"}]};
    const points=[g.start,g.end,g.target,g.origin,g.socket,g.entry,g.tip,g.peg,g.handoff,
                  ...g.arms.flatMap(a=>[a.base,a.tcp]),...g.objects.map(o=>o.pos),...g.path,
                  ...g.snapshots.flatMap(f=>[...(f.objects||[]),...(f.pads||[])].map(o=>o.pos))].filter(Boolean);
    const axis=!!(g.estimate||g.world);
    g.hasGeometry=!!points.length||axis;
    if(!points.length) points.push(zero);
    const lo=points[0].slice(),hi=lo.slice();
    for(const p of points) for(let i=0;i<3;i++){
      lo[i]=Math.min(lo[i],p[i]);hi[i]=Math.max(hi[i],p[i]);
    }
    if(!g.socket && !g.entry) lo[2]=Math.min(0,lo[2]);
    center=lo.map((x,i)=>(x+hi[i])/2);
    radius=Math.max((g.socket||g.entry) ? .073 : .13,norm(plus(hi,lo,-1))*.61,
                    g.size?norm(g.size):0,num(g.tolerance)?g.tolerance*1.7:0);
    if(points[0]===zero) radius=.32;
    $("viewTitle").textContent=v?parts(["#"+(selected+1),clean(v.group)]):"No selection";
    $("viewMode").textContent=parts([axis&&!g.origin?"AXIS DIRECTIONS":g.path.length?"SAMPLES · 10/s":"WORLD · m",
      g.arms.some(a=>a.fixture)?"G9 FIXED MOUNTS":null]);
    $("viewNote").textContent="Drag to orbit  ·  Scroll to zoom";
    $("timeline").hidden=g.path.length<2 && !g.snapshots.length;
    slider.max=g.path.length?g.path.length-1:g.snapshots.length;
    slider.value=slider.max;
    play(false);
    const coords=$("coords");
    coords.replaceChildren();
    coords.hidden=false;
    for(const [title,p,c] of [["Initial",g.start,blue],["Final",g.end,aqua],["Target",g.target,amber],
         ["Axis estimate",g.estimate,aqua],["World",g.world,amber],["Socket",g.socket||g.entry,amber],
         ["Tip",g.tip,violet],["Exchange",g.handoff,violet]]){
      if(!p) continue;
      const item=add(coords,"span");
      add(item,"i","dot").style.color=c;
      item.append(title+" ("+vector(p)+")");
    }
    for(const arm of g.arms){
      const name=arm.side==="left"?"L":"R";
      add(coords,"span","",name+" "+text(row[arm.side+"_robot"]||"arm")+" · "+
          (arm.tcp?"TCP":arm.fixture?"fixture base":"base")+" ("+vector(arm.tcp||arm.base)+")");
    }
    if(!coords.childNodes.length && g.path.length) add(coords,"span","",g.path.length+" position samples");
    if(!coords.childNodes.length) add(coords,"span","",g.hasGeometry?"Object positions · m":"No recorded poses");
    if((g.end||g.start)&&!g.size || (g.socket||g.entry)&&!num(g.radius))
      add(coords,"span","muted","Marker sizes schematic");
    zoom=1;
    schedule();
  }
  return {set};
})();

for(const r of data.receipts) add($("receipt"),"option","",parts([r.name,r.title]));
$("receipt").onchange=choose;
if(data.skipped.length){
  $("issues").hidden=false;
  $("issues").textContent="Unreadable or unrelated JSON files skipped · "+data.skipped.join(", ");
}
choose();
new ResizeObserver(chart).observe($("plot"));
"""


def _json(data):
    return json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _page(data, title):
    # A script data block is raw text in HTML. Escape markup delimiters at the
    # JSON layer, so JSON.parse still recovers the exact strings and newlines.
    payload = _json(data).translate({60: r"\u003c", 62: r"\u003e", 38: r"\u0026"})
    script = _APP + _VIEWPORT
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode("ascii")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-{digest}'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{html.escape(title)}</title>
<style>{_CSS}</style></head><body>{_BODY}
<script id="data" type="application/json">{payload}</script>
<script>{script}</script></body></html>
"""


def render_studio_html(receipt_paths: list[Path], title: str = "RUA Studio") -> str:
    """Build a self-contained HTML file, including all selected receipt data."""
    return _page(_load_paths(receipt_paths), title)


def _handler(paths):
    data = _load_paths(paths)
    page = _page(data, "RUA Studio").encode("utf-8")
    api = _json(data).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                body, mime = page, "text/html"
            elif path == "/api/data.json":
                body, mime = api, "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    return Handler


def _make_server(paths, host="127.0.0.1", port=8765):
    return ThreadingHTTPServer((host, port), _handler(paths))


def serve_studio(paths: list[Path], host: str = "127.0.0.1", port: int = 8765,
                 open_browser: bool = False):
    """Serve a read-only snapshot until interrupted. Port zero picks a free port."""
    with _make_server(paths, host, port) as server:
        url = f"http://{host}:{server.server_port}/"
        print(f"RUA Studio  {url}", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inspect RUA JSON receipts offline")
    parser.add_argument("paths", nargs="+", type=Path, help="JSON files or receipt directories")
    parser.add_argument("--export", type=Path, metavar="OUT.html", help="Write a standalone report and exit")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Serve without opening a browser")
    args = parser.parse_args(argv)
    try:
        if args.export:
            if args.export.suffix.lower() == ".json" or any(
                args.export.resolve() == path.resolve() for path in args.paths
            ):
                parser.error("Choose an HTML output path separate from the input receipts")
            page = render_studio_html(args.paths)
            args.export.parent.mkdir(parents=True, exist_ok=True)
            args.export.write_text(page, encoding="utf-8")
            print(f"Exported {args.export}")
        else:
            serve_studio(args.paths, args.host, args.port, open_browser=not args.no_browser)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
