"""Run a live primitive program using an explicitly selected planning backend."""

import argparse
import json
from pathlib import Path
import sys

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


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "studio":
        from .studio import main as studio_main

        return studio_main(raw_argv[1:])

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
