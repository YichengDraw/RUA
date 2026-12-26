"""The agent can tune and replace a queue using the public API alone."""

import numpy as np
import pytest

from rua import compile_pipeline
from rua.hal import DummyTableHAL
from rua.program import ProgramError
from rua.primitives import ControlOutput, PrimitiveSpec, default_registry
from rua.rebind import as_source


@pytest.fixture
def hal():
    device = DummyTableHAL()
    yield device
    device.close()


def test_tune_recompose_and_round_trip(hal):
    reg = default_registry()
    seen = []

    @reg.register
    class Pinch:
        spec = PrimitiveSpec(
            "pinch",
            "Close on an observed item.",
            {"width_m": (0.0, 0.08, 0.04)},
            arguments=("item",),
        )

        def bind(self, hal, params):
            self.width = params["width_m"]

        def step(self, obs, context):
            seen.append((context["args"], context["symbols"]["item"], self.width))
            q = obs.q.copy()
            q[-1] = self.width
            return ControlOutput(q, done=True)

    source = """tune(width_m=.032)
def choose(which,opening):
    pinch(which,width_m=opening)
for item in ['cup','box']:
    if item=='cup':
        choose(item,.014)
    else:
        pinch(item)
hold(ticks=1)"""
    program = compile_pipeline(source, hal, registry=reg)
    assert (
        compile_pipeline(as_source(program.plan), hal, registry=reg).plan
        == program.plan
    )
    obs = hal.reset()
    while not program.done:
        cmd = program.step(obs)
        obs = hal.step(cmd.action, mode=cmd.mode)
    assert seen == [(("cup",), "cup", 0.014), (("box",), "box", 0.032)]
    assert program.steps == 3
    with pytest.raises(StopIteration):
        program.step(obs)
    assert "pinch" not in list(default_registry())


def test_hook_replaces_remaining_queue_in_one_tick(hal):
    pipeline = compile_pipeline(
        """def on_event(event, state, params):
    if event['kind']=='slip' and state['current']=='grip':
        grip(width_m=params['width_m']/2,ticks=1)
    elif event['kind']=='stop':
        hold(ticks=1)
grip(width_m=.05,ticks=3)
move_joint(index=1,delta=.2)""",
        hal,
    )
    obs = hal.reset()
    assert not pipeline.step(obs).done
    assert not pipeline.on_event({"kind": "other"}, obs)
    assert pipeline.on_event({"kind": "slip"}, obs)
    cmd = pipeline.step(obs)
    assert cmd.done and pipeline.done
    assert cmd.action[-1] == 0.025 and cmd.action[1] == 0.0
    assert pipeline.steps == 2


def test_fresh_encoder_reading_and_failed_switch_preserves_program(hal):
    p = compile_pipeline(
        """def on_event(event, state, params):
    if event['kind']=='bad':
        move_joint(index=99)
    elif event['count']==2:
        grip(width_m=state['robot']['gripper_width_m'][0]/2,ticks=1)
hold(ticks=4)""",
        hal,
    )
    obs = hal.reset()
    with pytest.raises(ProgramError):
        p.on_event(dict(kind="bad"), obs)
    assert p.current == "hold" and p.steps == 0
    assert not p.on_event(dict(kind="miss"), obs)
    assert p.on_event(dict(kind="miss"), obs)
    assert p.step(obs).action[-1] == pytest.approx(0.04)


@pytest.mark.parametrize(
    "bad",
    [
        "hold(ticks=.2)",
        "hold(ticks=True)",
        "hold(count=1)",
        "hold('part')",
        "hold(ticks=3,ticks=1)",
        "hold(ticks=1e500)",
        "hold(ticks=0)",
        "grip(width_m=-.2)",
        "move_joint(index=6)",
        "move_joint(index=90)",
        "hold()\n__import__('os')",
        "hold()\ndef on_event(e,s,p):\n    import sys",
        "hold()\ndef on_event(e,s,p):\n    exec('x')",
        "hold()\ndef on_event(e,s,p):\n    hold(ticks=99999999)",
        "hold()\ndef on_event(e,s,p):\n    e.attr",
        "hold()\ndef on_event(e,s,p):\n    __import__('os')",
        "hold()\ndef on_event(e,s,p):\n    hold()\ndef on_event(e,s,p):\n    hold()",
        "hold()\ndef f(x):\n    while True: hold()",
        "tune(ticks=3)\nunknown()",
        "hold(ticks=2**999999999)",
        "hold(**{'ticks':1})",
        "hold()\nimport numpy",
    ],
)
def test_reject_before_motion(hal, bad):
    before = hal.observe().q
    with pytest.raises(ProgramError):
        compile_pipeline(bad, hal)
    np.testing.assert_array_equal(hal.observe().q, before)


def test_live_code_replacement_is_atomic(hal):
    p = compile_pipeline("hold(ticks=4)", hal)
    p.step(hal.observe())
    with pytest.raises(ProgramError):
        p.install("hold()\nmove_joint(index=99)")
    assert p.current == "hold" and p.steps == 1
    p.install("grip(width_m=.01,ticks=1)")
    assert p.step(hal.observe()).action[-1] == 0.01
    assert p.steps == 2 and p.done


def test_event_handler_is_a_definition_not_a_string(hal):
    p = compile_pipeline("hold()  # on_event is optional", hal)
    assert p.events is None
    p.install("label='on_event'\nhold()")
    assert not p.on_event({"kind": "test"}, hal.observe())


def test_rejected_rebind_preserves_instruction_and_queue(hal):
    p = compile_pipeline(
        """def on_event(e,s,p):
    if e['kind']=='bad':
        move_joint(index=99)
    elif s['instruction']=='start' and not e['instruction_changed']:
        hold()
hold(ticks=3)""",
        hal,
        scene={"instruction": "start"},
    )
    with pytest.raises(ProgramError):
        p.on_event({"kind": "bad", "instruction": "discarded"}, hal.observe())
    assert p.on_event({"kind": "resume"}, hal.observe())
    assert p.step(hal.observe()).done
