"""Regression coverage for the original symbolic language and pure bindings."""

import ast
import unittest

import pytest

from rua.bindings import Bindings, Pure
from rua.program import compile_program, check_plan, ProgramError

SCENE = dict(
    objects={"x1": {"color": "red"}, "x2": {"color": "blue"}},
    targets={"p1": {"color": "blue"}, "p2": {"color": "red"}},
    skills={"assign": "(item,pad)"},
    instruction="Move red and blue.",
    tuning={"gain": [0, 1, 0.2]},
)

SOURCE = """assign('x1','p2')
assign('x2','p1')
"""


class CompilerTests(unittest.TestCase):
    def test_alias_condition_and_loop(self):
        p = compile_program(
            """tune(gain=.5)
def map_item(key):
    for p in targets:
        if objects[key]['color'] == targets[p]['color']:
            assign(key,p)
for k in sorted(objects):
    map_item(k)""",
            SCENE,
        )
        self.assertEqual(
            p,
            dict(
                steps=[["assign", "x1", "p2"], ["assign", "x2", "p1"]],
                tune={"gain": 0.5},
            ),
        )

    def test_tune_before_motion(self):
        scene = dict(SCENE, skills=dict(SCENE["skills"], watch="(item)"))
        prefix = "watch('x1')\n"
        action = "assign('x1','p2')"
        self.assertEqual(
            compile_program(prefix + "tune(gain=.45)\n" + action, scene)["tune"],
            {"gain": 0.45},
        )
        with self.assertRaises(ProgramError):
            compile_program(prefix + action + "\ntune(gain=.45)", scene)

    def test_control_flow(self):
        f = Pure(
            ast.parse("""def squeeze(phase,error,width):
    if phase == 'carry':
        if -.002 <= error < .01:
            force = min(1.,width*10)
        else:
            force = 0.
        return force
    return (phase == 'close' and .25) or .1""").body[0],
            3,
        )
        self.assertEqual(f("carry", 0.002, 0.04), 0.4)
        self.assertEqual(f("carry", 0.01, 0.04), 0.0)
        self.assertEqual(f("close", 0.01, 0.04), 0.25)
        self.assertEqual(f("open", 0.02, 0.04), 0.1)

    def test_policy_language(self):
        source = """t={targets[k]['color']:k for k in targets}
order=[x for x in words(instruction) if x in t]
for i,k in enumerate(objects):
    assign(k,t[order[index(order,objects[k]['color'])]])"""
        self.assertEqual(compile_program(source, SCENE), compile_program(SOURCE, SCENE))

    def test_rejections(self):
        for source in [
            "",
            "import os",
            "x = objects.__class__",
            "reset()",
            "assign('obj',1.)",
            "tune(gain=1.01)\nassign('x1','p2')",
            "while True: assign(x1,p2)",
            "def f(): f()\nf()",
            "open('/tmp/hello','w')",
            "x=[k for k in objects for v in targets]",
        ]:
            with self.subTest(source=source), self.assertRaises(ProgramError):
                compile_program(source, SCENE)
        for v in (float("nan"), float("inf"), True):
            with self.subTest(value=v), self.assertRaises(ProgramError):
                check_plan(
                    dict(steps=[["assign", "x1", "p1"]], tune={"gain": v}), SCENE
                )

    def test_port(self):
        source = """def sense(o):
    t=o['raw']
    return [t[1]/1000,t[0]/1000,t[2]/1000],t[3:6],o['g'],2*o['jaw']
def act(d,w,closed): return [-d[1],d[0],d[2],1 if closed else -1]
assign('x1','p2')"""
        b = Bindings(source, SCENE)
        x = b.read(dict(raw=[20, 10, 30, 0.1, 0.2, 0.3], g=[0.0, 0.1, 0.5], jaw=0.02))
        self.assertEqual(
            x, ([0.01, 0.02, 0.03], [0.1, 0.2, 0.3], [0.0, 0.1, 0.5], 0.04)
        )
        self.assertEqual(
            b.write([0.02, 0.03, 0.04], 0.01, True), [-0.03, 0.02, 0.04, 1]
        )
        with self.assertRaises(ProgramError):
            Bindings(source, SCENE, bindings_only=True)


def test_guarded_dynamic_skill_calls():
    scene = dict(SCENE, skills={"pick": "item", "place": "target"})
    source = """if 'move' in words(instruction):
    for o in objects:
        for t in targets:
            if objects[o]['color']==targets[t]['color']:
                skills['pick'](o)
                skills['place'](t)"""
    assert compile_program(source, scene)["steps"] == [
        ["pick", "x1"],
        ["place", "p2"],
        ["pick", "x2"],
        ["place", "p1"],
    ]
    for bad in (
        "skills['unknown']()",
        "objects['x1']()",
        source.replace("'move'", "'absent'"),
    ):
        with pytest.raises(ProgramError):
            compile_program(bad, scene)


def test_tune_allowed_after_sense_and_clear_diagnostics():
    scene = dict(
        SCENE,
        skills={"sense": "observe", "grasp": "obj", "place": "pad", "hold": "stay"},
        parameters={
            "sense": {},
            "grasp": {"squeeze_mm": [0, 10, 3]},
            "place": {"clearance_mm": [0, 50, 18]},
            "hold": {"ticks": [1, 40, 4]},
        },
        tuning={"squeeze_mm": [0, 10, 3], "clearance_mm": [0, 50, 18]},
    )
    ok = compile_program(
        "```rua\nsense()\ntune(squeeze_mm=3, clearance_mm=18)\ngrasp('x1', squeeze_mm=3)\nplace('p1', clearance_mm=18)\n```",
        scene,
    )
    assert ok["tune"] == {"squeeze_mm": 3, "clearance_mm": 18}
    assert [s[0] for s in ok["steps"]] == ["sense", "grasp", "place"]

    with pytest.raises(ProgramError, match="before any motion skill"):
        compile_program("sense()\ngrasp('x1')\ntune(squeeze_mm=3)", scene)

    with pytest.raises(ProgramError, match="only keyword arguments"):
        compile_program("tune(3)\nsense()", scene)

    with pytest.raises(ProgramError, match="'return' is not supported"):
        compile_program(
            "def on_event(e, s, p):\n    return []\nsense()\ngrasp('x1')",
            scene,
        )

    with pytest.raises(ProgramError, match="cannot assign to Subscript"):
        compile_program(
            "def on_event(e, s, p):\n    a[0] = 'p1'\nsense()\ngrasp('x1')",
            scene,
        )

    with pytest.raises(ProgramError, match="allowed settings"):
        compile_program("grasp('x1', force=5)", scene)
