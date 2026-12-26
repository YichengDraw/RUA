import unittest
from rua.program import ProgramError, compile_program
from rua.library import learn_prompt


class TestRelations(unittest.TestCase):
    def setUp(self):
        self.scene = dict(
            objects={
                "r": dict(type="vase", xyz_m=[0.15, 0.3, 0.8]),
                "a": dict(type="vase", xyz_m=[-0.10, 0.08, 0.9]),
                "z": dict(type="tray", xyz_m=[-0.11, 0.09, 0.8]),
            },
            obstacles={
                "unit_8": dict(bbox_origin_xy_range_m=[[0.1, 0.28, 0.23, 0.35]]),
                "main_table": dict(
                    center_top_m=[0.0, 0.0, 0.8], rightward_xy=[0.0, -1.0]
                ),
            },
            targets={"a": dict(surface_of="a"), "c": dict(kind="front", parent="z")},
            skills={"pick": "", "place": ""},
            instruction="Put the vase next to the tray in the front of the tray.",
        )

    def test_moving(self):
        rule = "pick(near('vase',one('tray')))\nplace(site(one('tray'),'front'))"
        self.assertEqual(
            compile_program(rule, self.scene)["steps"], [["pick", "a"], ["place", "c"]]
        )
        self.scene["objects"]["z"]["xyz_m"] = [0.16, 0.31, 0.8]
        self.assertEqual(compile_program(rule, self.scene)["steps"][0], ["pick", "r"])

    def test_relative(self):
        for ref, result in [
            ("side('vase','right')", "a"),
            ("side('vase','left')", "r"),
            ("highest('vase')", "a"),
            ("many('vase')[1]", "r"),
            ("near('vase',one('unit'))", "r"),
            ("between('vase',one('main_table'),one('tray'))", "a"),
        ]:
            self.assertEqual(
                compile_program("pick(" + ref + ")", self.scene)["steps"][0][1], result
            )
        self.assertIn("near(type", learn_prompt(self.scene))

    def test_unique(self):
        for query in [
            "one('vase')",
            "one('glass')",
            "site('z','absent')",
            "side('vase','above')",
        ]:
            with self.assertRaises(ProgramError):
                compile_program("pick(" + query + ")", self.scene)

    def test_register(self):
        from copy import deepcopy
        from rua.rebind import rebind, as_source

        before = deepcopy(self.scene)
        after = deepcopy(self.scene)
        for k in ("r", "a", "z"):
            after["objects"]["new" + k] = after["objects"].pop(k)
        after["targets"] = {
            "newa": dict(surface_of="newa"),
            "newc": dict(parent="newz", kind="front"),
        }
        ex = {
            "scene": before,
            "program": compile_program("pick('r')\nplace('c')", before),
        }
        self.assertEqual(
            compile_program(as_source(rebind(ex, after)), after)["steps"],
            [["pick", "newr"], ["place", "newc"]],
        )
        after["instruction"] = "Move the tray"
        with self.assertRaises(ProgramError):
            rebind(ex, after)

    def test_other_axes(self):
        self.scene["obstacles"]["main_table"]["frontward_xy"] = [1.0, 0.0]
        for query, oid in [
            ("middle(['vase','tray'])", "a"),
            ("side('vase','front')", "r"),
            ("side('vase','back')", "a"),
            ("side(['vase','tray'],'left')", "r"),
        ]:
            self.assertEqual(
                compile_program(f"pick({query})", self.scene)["steps"], [["pick", oid]]
            )
        with self.assertRaises(ProgramError):
            compile_program("pick(middle('vase'))", self.scene)

    def test_spatial_reference_precedes_motion(self):
        rule = "pick(near('vase',one('tray')))"
        for item in self.scene["objects"].values():
            item["at_instruction_m"] = list(item["xyz_m"])
        self.scene["objects"]["z"]["xyz_m"] = [0.16, 0.31, 0.8]
        self.assertEqual(compile_program(rule, self.scene)["steps"], [["pick", "a"]])
        self.assertEqual(self.scene["objects"]["z"]["xyz_m"], [0.16, 0.31, 0.8])
