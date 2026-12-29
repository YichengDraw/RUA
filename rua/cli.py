"""Run a live primitive program using an explicitly selected planning backend."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from .providers import MockProvider, OpenAICompatibleProvider, CodexCLIProvider
from .registry import list_hals
from .primitives import default_registry
from .sdk import Session

DEMO = """def on_event(event, state, params):
    if event['kind'] == 'slip':
        grip(width_m=.018, ticks=2)
move_joint(index=0, delta=.08, ticks=3)
grip(width_m=.03, ticks=2)
"""


def exit_code(result):
    return 0 if result["success"] else 1


def _inspect_main(argv: list[str]) -> int:
    """Inspect any MJCF (.xml) or URDF (.urdf) robot morphology from the CLI."""
    p = argparse.ArgumentParser(
        prog="rua inspect",
        description="Auto-discover arm kinematics, workspace reach, and gripper topology from MJCF or URDF.",
    )
    p.add_argument("robot_path", type=Path, help="Path to a robot MJCF (.xml) or URDF (.urdf) file")
    p.add_argument("--name", help="Optional robot display name override")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    args = p.parse_args(argv)
    path = args.robot_path.expanduser().resolve()
    if not path.is_file():
        print(f"rua inspect: file not found: {args.robot_path}", file=sys.stderr)
        return 2
    try:
        from .morphology import MorphologyAnalyzer

        suffix = path.suffix.lower()
        kw = {"name": args.name} if args.name else {}
        if suffix == ".urdf":
            raw = MorphologyAnalyzer.from_urdf(path, **kw)
            morphs = [raw]
        elif suffix in {".xml", ".mjcf"}:
            raw = MorphologyAnalyzer.from_mjcf(path)
            morphs = list(raw) if isinstance(raw, (list, tuple)) else [raw]
            if args.name and len(morphs) == 1:
                from dataclasses import replace

                morphs = [replace(morphs[0], name=args.name)]
        else:
            raise ValueError(f"unsupported robot description extension {suffix!r} (expected .urdf or .xml)")
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(f"rua inspect: {exc}", file=sys.stderr)
        return 2

    def _summarize(m) -> dict:
        hand = m.hand
        reach_m = sum(float(np.linalg.norm(j.origin.p)) for j in m.arm_joints) + float(
            np.linalg.norm(hand.tcp_offset)
        )
        return {
            "name": m.name,
            "source": str(path),
            "dof": int(m.dof),
            "workspace_reach_m": round(reach_m, 4),
            "arm_joints": [
                {
                    "name": j.name,
                    "type": j.joint_type,
                    "qpos_index": int(j.qpos_index),
                    "limits": [round(float(j.lower), 4), round(float(j.upper), 4)],
                    "max_velocity": round(float(j.max_velocity), 4),
                }
                for j in m.arm_joints
            ],
            "hand": {
                "kind": hand.kind,
                "min_aperture_m": round(float(hand.min_aperture_m), 4),
                "max_aperture_m": round(float(hand.max_aperture_m), 4),
                "pad_width_m": round(float(hand.pad_width_m), 4),
                "pad_depth_m": round(float(hand.pad_depth_m), 4),
                "tcp_offset_m": [round(float(v), 4) for v in hand.tcp_offset],
                "approach_axis": [round(float(v), 4) for v in hand.approach_axis],
                "closing_axis": [round(float(v), 4) for v in hand.closing_axis],
                "hand_joint_indices": [int(i) for i in hand.hand_joint_indices],
                "hand_actuator_indices": [int(i) for i in hand.hand_actuator_indices],
                "tendon_driven": bool(m.metadata.get("tendon_driven", False)),
                "coupled_jaws": bool(m.metadata.get("coupled_jaws", False)),
            },
            "link_capsules": len(m.capsules),
        }

    summaries = [_summarize(m) for m in morphs]
    payload = summaries[0] if len(summaries) == 1 else {"source": str(path), "arms": summaries}
    if args.as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
        return 0

    for idx, summary in enumerate(summaries):
        if idx > 0:
            print()
        h = summary["hand"]
        print(f"Robot: {summary['name']} ({summary['dof']}-DoF arm, reach {summary['workspace_reach_m']:.3f} m)")
        print(
            f"Hand:  {h['kind']} | aperture [{h['min_aperture_m']*1e3:.1f}, {h['max_aperture_m']*1e3:.1f}] mm "
            f"| pad {h['pad_width_m']*1e3:.1f} x {h['pad_depth_m']*1e3:.1f} mm"
        )
        print(
            f"TCP:   offset={h['tcp_offset_m']} m | approach={h['approach_axis']} | closing={h['closing_axis']}"
        )
        print(
            f"Capsules: {summary['link_capsules']} | tendon_driven={h['tendon_driven']} | "
            f"hand_joints={h['hand_joint_indices']} | hand_actuators={h['hand_actuator_indices']}"
        )
        print("Arm joints:")
        for j in summary["arm_joints"]:
            print(
                f"  - {j['name']:<20s} {j['type']:<10s} [{j['limits'][0]:+.3f}, {j['limits'][1]:+.3f}] "
                f"vmax={j['max_velocity']:.2f}"
            )
    return 0


def _skills_main(argv: list[str]) -> int:
    """List built-in RUA v2.0 S0 atomic skills, PatchSlots, and byte footprints."""
    from .skills import default_skill_registry

    p = argparse.ArgumentParser(
        prog="rua skills",
        description="Inspect built-in RUA v2.0 S0 atomic skills, PatchSlots, and 500 Hz budgets.",
    )
    p.add_argument("--query", default="", help="Optional capability/tag search query")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON schema")
    args = p.parse_args(argv)
    reg = default_skill_registry()
    cards = reg.search(args.query, limit=32) if args.query else reg.list_cards()
    if args.as_json:
        print(json.dumps([c.to_compact_dict() for c in cards], indent=2, ensure_ascii=False))
        return 0
    for c in cards:
        slot = f"patch={c.patch.name}({c.patch.output_dim}D)" if c.patch else "patch=none"
        print(
            f"{c.name:<28s} rev={c.revision} {c.core_bytes:>4d} B  budget={c.budget_us:>3d} us  "
            f"{slot:<28s} tags={','.join(c.tags)}"
        )
    return 0


def _flywheel_main(argv: list[str]) -> int:
    """Export sealed RUA JSON receipts to SFT/DPO/RL JSONL training trajectories."""
    from .harness.flywheel import export_flywheel_jsonl

    p = argparse.ArgumentParser(
        prog="rua flywheel",
        description="Export verified RUA receipts into masked-prompt SFT/RL and paired DPO JSONL trajectories.",
    )
    p.add_argument("paths", nargs="+", type=Path, help="Receipt JSON files or directories")
    p.add_argument("--out", required=True, type=Path, help="Destination JSONL path")
    p.add_argument("--allow-unverified", action="store_true", help="Include receipts without valid SHA-256")
    args = p.parse_args(argv)
    stats = export_flywheel_jsonl(args.paths, args.out, verified_only=not args.allow_unverified)
    print(json.dumps(stats, indent=2))
    return 0


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "studio":
        from .studio import main as studio_main

        return studio_main(raw_argv[1:])
    if raw_argv and raw_argv[0] == "inspect":
        return _inspect_main(raw_argv[1:])
    if raw_argv and raw_argv[0] == "skills":
        return _skills_main(raw_argv[1:])
    if raw_argv and raw_argv[0] == "flywheel":
        return _flywheel_main(raw_argv[1:])

    p = argparse.ArgumentParser(prog="rua", description=__doc__)
    p.add_argument(
        "instruction",
        nargs="?",
        default="Move joint 0 by .08 radians and narrow the gripper to .03 m.",
    )
    p.add_argument(
        "--provider",
        choices=("mock", "openai-compatible", "openai", "codex"),
        default="mock",
    )
    p.add_argument("--model", help="Planner model name")
    p.add_argument("--hal", default="dummy", help="Registered live HAL")
    p.add_argument("--program", type=Path, help="Scripted answer for the mock provider")
    p.add_argument("--receipt", type=Path, help="Save a write-once JSON receipt")
    p.add_argument(
        "--timeout", type=float, default=120.0, help="Per-request timeout in seconds"
    )
    p.add_argument("--max-steps", type=int, default=10000)
    p.add_argument(
        "--compile-retries",
        type=int,
        default=1,
        help="Automatic compiler-feedback repair attempts on ProgramError",
    )
    p.add_argument(
        "--describe",
        action="store_true",
        help="List HALs and available primitives, then exit",
    )
    a = p.parse_args(argv)
    if a.describe:
        print(
            json.dumps(
                {"hals": list_hals(), "primitives": default_registry().describe()},
                indent=2,
            )
        )
        return 0
    if a.program and a.provider != "mock":
        p.error("--program requires --provider mock")
    if a.provider == "mock" and a.hal != "dummy" and not a.program:
        p.error(
            "the built-in example is for the dummy device only, pass --program for your own HAL"
        )
    try:
        if a.provider == "mock":
            provider = MockProvider(
                [a.program.read_text() if a.program else DEMO], model=a.model
            )
        elif a.provider == "codex":
            provider = CodexCLIProvider(model=a.model)
        else:
            provider = OpenAICompatibleProvider(model=a.model)
        with Session(
            provider=provider, hal=a.hal, compile_retries=a.compile_retries
        ) as session:
            result = session.run(
                a.instruction,
                receipt=a.receipt,
                timeout_s=a.timeout,
                max_steps=a.max_steps,
            )
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        print(f"rua: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return exit_code(result)


if __name__ == "__main__":
    raise SystemExit(main())
