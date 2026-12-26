"""Amend a moving robot's task offline. Use --receipt run.json to keep the receipt.

For --provider openai, set RUA_MODEL and OPENAI_API_KEY in the environment.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from rua import Session, receipts
from rua.hal import DummyTableHAL
from rua.primitives import Grip, MoveJoint, PrimitiveRegistry
from rua.providers import MockProvider, OpenAICompatibleProvider

# Session compiles on_event into a local EventPolicy alongside the motion plan.
PLAN = """
move_joint(index=0, delta=0.25, ticks=5)
def on_event(event, state, params):
    if event["kind"] == "amend":
        grip(width_m=event["value"], ticks=5)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("mock", "openai"), default="mock")
    parser.add_argument("--receipt", type=Path, help="New JSON file for the verified run")
    args = parser.parse_args()
    registry = PrimitiveRegistry()
    registry.register(MoveJoint)
    registry.register(Grip)
    provider = MockProvider([PLAN]) if args.provider == "mock" else OpenAICompatibleProvider()
    amended = False

    def monitor(obs):
        nonlocal amended
        if not amended and obs.q[0] > 0.06:  # Trigger on the observed joint angle.
            amended = True
            return {"kind": "amend", "instruction": "Stop and grip at 20 mm.", "value": 0.02}

    with Session(hal=DummyTableHAL(), provider=provider, registry=registry) as session:
        result = session.run(
            "Move joint 0 by +0.25 radians over 5 ticks. Include an on_event handler "
            "for kind 'amend' that calls grip with width_m from event['value'] over 5 ticks.",
            reset=True, monitor=monitor, verify=lambda obs: abs(obs.q[-1] - 0.02) < 0.003,
        )
    with TemporaryDirectory() as tmp:
        path = args.receipt or Path(tmp) / "run.json"
        digest = receipts.save(path, result)
        run = receipts.read(path)  # Reject any SHA-256 mismatch before using the result.
    if not run["success"] or not run["events"] or not run["events"][0]["local"]:
        raise SystemExit("Expected a local amendment and a verified 20 mm jaw opening.")
    print(f"EventPolicy handled the amendment at step {run['events'][0]['event']['step']}.")
    print(f"Verified jaw opening and receipt SHA-256 {digest}")


if __name__ == "__main__":
    main()
