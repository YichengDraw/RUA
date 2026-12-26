"""Change a jaw target in flight using live encoder feedback. Runs offline."""

import json

from rua import Session
from rua.hal import DummyTableHAL
from rua.providers import MockProvider

PROGRAM = """
def on_event(event, state, params):
    if event['kind'] == 'narrow' and state['current'] == 'grip':
        grip(width_m=params['width_m'] / 2, ticks=3)
        hold(ticks=2)

tune(ticks=4)
move_joint(index=0, delta=.08)
grip(width_m=.04)
"""


def main():
    changed = False

    def monitor(obs):
        nonlocal changed
        if not changed and obs.gripper_width_m[0] < 0.075:
            changed = True
            return {"kind": "narrow"}

    def verify(obs):
        return (
            abs(obs.gripper_width_m[0] - 0.02) < 0.003 and abs(obs.q[0] - 0.08) < 0.005
        )

    with Session(
        provider=MockProvider([PROGRAM]), hal=DummyTableHAL(control_hz=50)
    ) as robot:
        result = robot.run(
            "Move joint 0, start closing to 40 mm and halve the target if asked.",
            seed=7,
            monitor=monitor,
            verify=verify,
        )
    print(json.dumps(result, indent=2))
    return 0 if result["success"] and changed and result["events"][0]["local"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
