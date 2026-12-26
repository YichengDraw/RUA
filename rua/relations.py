"""Bind an instruction to entity IDs from a public observation.

The same program can denote the bowl next to a particular plate even if IDs
are reshuffled and every object has moved. No task names, scores or simulator
objects are passed to the selectors.
"""

from __future__ import annotations

import math
import re


GUIDE = """The read-only dictionaries objects, targets and obstacles describe the scene. Select symbolic IDs by these helpers instead of remembering the current IDs. Match the exact observed type strings.
one(type) returns the unique ID of that type. many(type) returns all matching IDs in ascending world X,Y,Z order. These search objects and obstacles by type (if omitted the obstacle uses its key without a trailing _number, e.g. main_table). They also search targets by kind such as 'empty zone'.
near(type, id) picks the member of that type closest in XY to that ID. between(type, id1, id2) picks the one nearest the midpoint in XY. highest(type) uses observed origin height. side(type, 'right') / side(type, 'left') gives the extreme in the public rightward direction, default +X if not specified.
Any type selector also accepts a list of observed types as a union. Use side(type,'front') or side(type,'back') for the extremes along frontward_xy. middle(type) returns the center member of an odd number of candidates on their main spread axis. For separate kinds such as different colors of book, give the list of types.
site(parent_id,kind) returns the target ID whose parent ID and kind match. To place on a movable object's surface, use its ID directly. For example pick(near('cup',one('tray'))) then place(site(one('box'),'interior')) on separate lines, if those types and target kind are present. Names are data, not callable functions.
"""

FUNCTIONS = frozenset(
    ("one", "many", "near", "between", "highest", "side", "site", "middle")
)


class Relations:
    def __init__(self, scene):
        self.scene = scene
        self.groups = {}
        self.entities = {}
        for key in ("objects", "obstacles", "targets"):
            for name, desc in scene.get(key, {}).items():
                if not isinstance(desc, dict):
                    continue
                # A surface target can share its name with the physical object.
                self.entities.setdefault(name, desc)
                typ = desc.get("type") if key != "targets" else desc.get("kind")
                if not typ and key == "obstacles":
                    typ = re.sub(r"_\d+$", "", name)
                if typ:
                    self.groups.setdefault(typ, []).append(name)

    @staticmethod
    def unique(matches, message):
        if len(matches) != 1:
            raise ValueError(f"expected one {message}, found {len(matches)}")
        return matches[0]

    def xyz(self, name):
        data = self.entities[name]
        for key in (
            "at_instruction_m",
            "xyz_m",
            "xyz",
            "nominal_origin_m",
            "center_top_m",
        ):
            v = data.get(key)
            if v is not None and len(v) >= 3:
                return tuple(float(a) for a in v[:3])
        # The geometry of a fixture may be provided as a public placement range.
        regions = data.get("bbox_origin_xy_range_m")
        if regions:
            if len(regions) != 1:
                raise ValueError(f"{name} has multiple origin ranges")
            x, y, u, v = regions[0]
            return ((x + u) / 2, (y + v) / 2, None)
        raise ValueError(f"unknown position for {name}")

    def candidates(self, kind):
        if isinstance(kind, list) and kind and all(isinstance(v, str) for v in kind):
            return list(dict.fromkeys(k for t in kind for k in self.candidates(t)))
        if not isinstance(kind, str) or kind not in self.groups:
            raise ValueError(f"no entities of type {kind!r}")
        return self.groups[kind]

    def one(self, kind):
        return self.unique(self.candidates(kind), kind)

    def many(self, kind):
        return sorted(self.candidates(kind), key=lambda k: (self.xyz(k), k))

    def site(self, parent, kind):
        matches = [
            k
            for k, t in self.scene["targets"].items()
            if t.get("kind") == kind and t.get("parent") == parent
        ]
        return self.unique(matches, f"{kind} of {parent}")

    def extreme(self, kind, score):
        ranks = sorted((score(self.xyz(k)), k) for k in self.candidates(kind))
        if len(ranks) > 1 and math.isclose(ranks[0][0], ranks[1][0], abs_tol=1e-10):
            raise ValueError(f"ambiguous position among {kind}")
        return ranks[0][1]

    def near(self, kind, reference):
        r = self.xyz(reference)
        return self.extreme(kind, lambda p: math.dist(p[:2], r[:2]))

    def between(self, kind, first, second):
        a, b = self.xyz(first), self.xyz(second)
        middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        return self.extreme(kind, lambda p: math.dist(p[:2], middle))

    def highest(self, kind):
        return self.extreme(kind, lambda p: -p[2])

    def middle(self, kind):
        group = self.candidates(kind)
        if len(group) % 2 == 0:
            raise ValueError("expected an odd number of items")
        points = [self.xyz(k) for k in group]
        axis = max(
            [0, 1], key=lambda j: max(p[j] for p in points) - min(p[j] for p in points)
        )
        ranked = sorted((p[axis], k) for p, k in zip(points, group))
        n = len(group) // 2
        if any(
            i != n and math.isclose(v, ranked[n][0], abs_tol=1e-10)
            for i, (v, _) in enumerate(ranked)
        ):
            raise ValueError("ambiguous middle item")
        return ranked[n][1]

    def side(self, kind, direction):
        table = self.scene.get("obstacles", {}).get("main_table", {})
        if direction in ("front", "back") and "frontward_xy" in table:
            x, y = table["frontward_xy"]
            sign = 1 if direction == "back" else -1
            return self.extreme(kind, lambda p: sign * (x * p[0] + y * p[1]))
        x, y = table.get("rightward_xy", (1, 0))
        if direction not in ("left", "right"):
            raise ValueError("expected left or right")
        sign = 1 if direction == "left" else -1
        return self.extreme(kind, lambda p: sign * (x * p[0] + y * p[1]))
