"""Original reroute and loss sequence, expressed against the unified event hook."""

import unittest

from rua.events import EventPolicy, public_event
from rua.program import ProgramError, compile_program


def scene_desc(held=None, a="lowest", b="middle"):
    return dict(
        instruction=f"Move the one with highest initial world Y to the pad with {a} world Y. Move the one with lowest initial world Y to the pad with {b} world Y. Keep the remaining part in place.",
        objects={
            k: dict(initial_xyz=[0, y, 0.02], xyz=[0, y, 0.02])
            for k, y in zip(["b", "a", "c"], [0.2, 0, -0.2])
        },
        targets={
            k: dict(xyz=[-0.4, y, 0]) for k, y in zip(["p", "r", "q"], [0, 0.3, -0.3])
        },
        robot={"holding": held},
        skills={"pick": "obj", "place": "pad"},
        tuning={},
    )


RANKED = """
# Use only the observed ranks and current hand state, including after a reroute.
def transfers():
    ranks = ['lowest', 'middle', 'highest']
    key = [index(ranks, x) for x in words(instruction) if x in ranks]
    order = sorted([[objects[o]['initial_xyz'][1], o] for o in objects])
    pads = sorted([[targets[t]['xyz'][1], t] for t in targets])
    held = robot['holding']
    wanted = [[order[key[j]][1], pads[key[j+1]][1]] for j in [0, 2]]
    for current in [1, 0]:
        for pair in wanted:
            o = pair[0]
            t = pair[1]
            if (o == held) == current:
                dx = objects[o]['xyz'][0] - targets[t]['xyz'][0]
                dy = objects[o]['xyz'][1] - targets[t]['xyz'][1]
                if o == held or dx*dx + dy*dy >= 0.000225:
                    if o != held:
                        pick(o)
                    place(t)
def on_event(event, previous, settings):
    w = words(instruction)
    if 'remaining' in w and 'part' in w and 'not' not in w and 'except' not in w and 'initial world y to the pad' in lower(instruction) and len([x for x in w if x in ['lowest','middle','highest']]) == 4:
        transfers()
transfers()
"""


class TestEvents(unittest.TestCase):
    def setUp(self):
        self.desc = scene_desc()
        self.code = RANKED

    def test_keep_finished_moves(self):
        desc = scene_desc()
        desc["objects"]["b"]["xyz"] = desc["targets"]["q"]["xyz"]
        self.assertEqual(
            compile_program(self.code, desc)["steps"], [["pick", "c"], ["place", "p"]]
        )

    def test_empty_gripper(self):
        for op in ["is", "=="]:
            code = f"if robot['holding'] {op} None:\n    pick('b')\nplace('q')"
            self.assertEqual(
                compile_program(code, self.desc)["steps"][0], ["pick", "b"]
            )
            self.assertEqual(
                compile_program(code, scene_desc("b"))["steps"], [["place", "q"]]
            )

    def test_squared_distance(self):
        code = "if (objects['b']['xyz'][1]-0.1)**2 > 0.001:\n    pick('b')"
        self.assertEqual(compile_program(code, self.desc)["steps"][0], ["pick", "b"])
        with self.assertRaises(ProgramError):
            compile_program(code.replace("**2", "**10000000"), self.desc)

    def test_rebind_without_any_model(self):
        code = EventPolicy(RANKED, self.desc)
        original = compile_program(RANKED, self.desc)
        self.assertEqual(
            original["steps"],
            [["pick", "b"], ["place", "q"], ["pick", "c"], ["place", "p"]],
        )
        event = public_event({"kind": "shift", "secret_label": 123})
        self.assertEqual(event, {"kind": "shift"})
        changed = code.on_event(event, scene_desc("b", "middle", "lowest"), {})
        self.assertEqual(
            changed["steps"], [["place", "p"], ["pick", "c"], ["place", "q"]]
        )
        lost = code.on_event({"kind": "loss"}, scene_desc(None, "middle", "lowest"), {})
        self.assertEqual(
            lost["steps"],
            [["pick", "b"], ["place", "p"], ["pick", "c"], ["place", "q"]],
        )

    def test_decline(self):
        policy = EventPolicy(self.code, self.desc)
        self.assertIsNone(
            policy.on_event(
                {"kind": "new"}, {"instruction": "Stop moving the parts"}, {}
            )
        )

    def test_bad_definition_before_motion(self):
        with self.assertRaises(ProgramError):
            compile_program("pick('c')\ndef on_event(x):\n    place('p')", self.desc)

    def test_on_event_can_be_installed_during_repair(self):
        policy = EventPolicy("def on_event(e,s,p):\n    pick('c')", self.desc)
        policy.install(RANKED)
        state = scene_desc(None, "middle", "lowest")
        repair = policy.on_event({"kind": "loss"}, state, {})
        self.assertEqual(repair["steps"][1], ["place", "p"])

    def test_edit_assignments_with_one_event_system(self):
        desc = {
            "skills": {"assign": "pair"},
            "objects": {"a": {"color": "red"}, "b": {"color": "blue"}},
        }
        policy = EventPolicy(
            """def on_event(event, state, params):
    if 'swap' in instruction:
        old=state['assignments']
        a,b=[k for k in objects if objects[k]['color'] in instruction]
        for k in old:
            assign(k,old[b if k==a else a if k==b else k])""",
            desc,
        )
        state = {
            "instruction": "swap red and blue",
            "assignments": {"a": "1", "b": "2"},
        }
        self.assertEqual(
            policy.on_event(dict(kind="edit"), state, {})["steps"],
            [["assign", "a", "2"], ["assign", "b", "1"]],
        )
        self.assertIsNone(
            policy.on_event(dict(kind="edit"), dict(state, instruction="move"), {})
        )


def test_decline_cannot_commit_an_unaccepted_instruction():
    policy = EventPolicy(
        """def on_event(e,s,p):
    if instruction == 'revised' and e['instruction_changed']:
        hold()
    elif instruction == 'revised' and not e['instruction_changed']:
        hold()
        hold()""",
        {"instruction": "original", "skills": {"hold": "stay"}},
    )
    assert policy.on_event({"kind": "edit"}, {"instruction": "other"}, {}) is None
    assert policy.instruction == "original"
    assert (
        len(policy.on_event({"kind": "edit"}, {"instruction": "revised"}, {})["steps"])
        == 1
    )
    assert len(policy.on_event({"kind": "resume"}, {}, {})["steps"]) == 2
