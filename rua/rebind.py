"""Reuse a symbolic example by registering the new public scene to it.

This is a positional baseline for reusing one demonstration of an instruction,
not a semantic parser. An explicit relational policy is preferable for crossing
objects of one type. The matcher has no simulator or scoring dependencies.
"""

from collections import defaultdict
from functools import lru_cache
from math import dist
from .program import ProgramError, check_plan, split_call
from .relations import Relations


def _match(a, b, cost):
    if len(a) != len(b) or len(a) > 12:
        raise ProgramError(
            "example and scene must have the same number of roles (up to 12 per type)"
        )
    if len(a) == 1:
        return dict(zip(a, b))
    # Exact minimum sum of Euclidean distances within a semantic type. This
    # avoids assigning two examples to the same current item.
    distances = [[cost(i, j) for j in b] for i in a]

    @lru_cache(None)
    def solve(mask):
        i = mask.bit_count()
        if i == len(a):
            return 0.0, ()

        def choose(j):
            c, tail = solve(mask | 1 << j)
            return distances[i][j] + c, (b[j],) + tail

        return min(choose(j) for j in range(len(b)) if not mask >> j & 1)

    return dict(zip(a, solve(0)[1]))


def register(before, after):
    if before["instruction"] != after["instruction"]:
        raise ProgramError("example has another instruction")
    left = Relations(before)
    right = Relations(after)
    mapping = {}

    def compare(a, b):
        x = left.xyz(a)
        y = right.xyz(b)
        return dist(x[:2], y[:2]) if x[2] is None or y[2] is None else dist(x, y)

    def groups(scene, key, original):
        by_type = defaultdict(list)
        for name, row in scene.get(key, {}).items():
            if not isinstance(row, dict):
                continue
            if (
                key == "targets"
                and name in scene["objects"]
                and row.get("surface_of") == name
            ):
                continue
            if key == "obstacles" and not row.get("type"):
                typ = name
            elif key == "targets":
                parent = row.get("parent")
                if parent and original:
                    parent = mapping[parent]
                typ = (parent, row.get("kind"), row.get("color"))
            else:
                typ = (row.get("type"), row.get("shape"), row.get("color"))
            by_type[typ].append(name)
        return by_type

    for key in ("objects", "obstacles", "targets"):
        first, second = groups(before, key, True), groups(after, key, False)
        if first.keys() != second.keys():
            raise ProgramError("different entity types in " + key)
        for kind, ids in first.items():
            assignment = _match(ids, second[kind], compare)
            for k, j in assignment.items():
                if mapping.setdefault(k, j) != j:
                    raise ProgramError(f"conflicting role for {k}")
    return mapping


def rebind(example, scene):
    mapping = register(example["scene"], scene)
    program = example["program"]
    steps = []
    for call in program["steps"]:
        op, args, params = split_call(call)
        step = [op, *(mapping.get(k, k) for k in args)]
        if params:
            step.append(params)
        steps.append(step)
    return check_plan(dict(steps=steps, tune=program.get("tune", {})), scene)


def as_source(program):
    lines = []
    if program.get("tune"):
        lines.append(
            "tune(" + ", ".join(f"{k}={v!r}" for k, v in program["tune"].items()) + ")"
        )
    for call in program["steps"]:
        op, args, params = split_call(call)
        parts = [repr(x) for x in args] + [f"{k}={v!r}" for k, v in params.items()]
        lines.append(op + "(" + ", ".join(parts) + ")")
    return "\n".join(lines)
