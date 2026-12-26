"""A tiny interpreter for model-authored observation and actuator bindings.

The two pure functions are run on every control cycle. The scene owns all OS,
import, simulator, evaluator and time facilities. Bindings see plain values only.
"""

from __future__ import annotations

import ast
import math
import re

from .program import ProgramError, _Compiler, compile_program, compact


def prompt(desc):
    return """You are porting a feedback controller to a new robot API. Output ONLY executable Python, no fences. Supply two short functions, then a skill program.
def sense(o): return tcp_xyz_m, object_xyz_m, target_xyz_m, opening_m
def act(d,w,closed): return a list of four native action values
Here o is the actual observation dictionary. d is an XYZ displacement in meters chosen by the skills, w is measured opening in meters, closed is a bool. Bind every field in the specified order and units. Do not output any poses or hardcode sensor values. Actions are clipped automatically. Allowed syntax: numbers, variables, assignment, lists/tuples, indexing, slicing, + - * /, min/max/abs, conditionals and one return per function. Use individual components for vector arithmetic. No libraries, imports, comprehensions, attributes, or other calls in functions.
After the functions use pick('part') and place('site') or the equivalent listed skills. The controller supplies feedback for approach, lift, transfer, release on support or hold in air. Optional tune(name=value) before the skills. Tuning ranges are [min,max,default].
""" + compact(desc)


class Pure:
    def __init__(self, definition, argc):
        f = definition
        a = f.args
        if (
            len(a.args) != argc
            or a.posonlyargs
            or a.vararg
            or a.kwarg
            or a.kwonlyargs
            or a.defaults
            or f.decorator_list
            or len(set(x.arg for x in a.args)) != argc
        ):
            raise ProgramError(f"{f.name} expects {argc} simple arguments")
        if any(
            isinstance(n, ast.stmt)
            and not isinstance(n, (ast.Assign, ast.If, ast.Return))
            for stmt in f.body
            for n in ast.walk(stmt)
        ):
            raise ProgramError(
                "pure functions accept only assignments, conditions and return"
            )
        self.params = [field.arg for field in a.args]
        self.block = f.body
        self.engine = _Compiler({})

    def _eval(self, block, env):
        for stmt in block:
            self.engine.spend()
            if isinstance(stmt, ast.Return):
                return True, self.engine.value(stmt.value, env)
            if isinstance(stmt, ast.If):
                branch = stmt.body if self.engine.value(stmt.test, env) else stmt.orelse
                hit, out = self._eval(branch, env)
                if hit:
                    return True, out
            else:
                value = self.engine.value(stmt.value, env)
                for target in stmt.targets:
                    self.engine.assign(target, value, env)
        return False, None

    def __call__(self, *args):
        env = dict(zip(self.params, args, strict=True))
        self.engine.budget = 1024
        hit, value = self._eval(self.block, env)
        if not hit:
            raise ProgramError("binding must return a value on every path")
        return value


class Bindings:
    def __init__(self, code, scene, *, bindings_only=False):
        if not isinstance(code, str) or len(code) > 16384:
            raise ProgramError("invalid port program")
        code = re.sub(
            r"^\x60{3}(?:python|py)?\s*\n(.*?)\n\x60{3}$",
            r"\1",
            code.strip(),
            flags=re.S,
        )
        body = ast.parse(code).body
        defs = {n.name: n for n in body if isinstance(n, ast.FunctionDef)}
        if (
            set(defs) != {"sense", "act"}
            or sum(isinstance(n, ast.FunctionDef) for n in body) != 2
        ):
            raise ProgramError("provide exactly one sense and one act function")
        self._read = Pure(defs["sense"], 1)
        self._write = Pure(defs["act"], 3)
        remainder = [n for n in body if not isinstance(n, ast.FunctionDef)]
        if bindings_only:
            if remainder:
                raise ProgramError("only the two API mappings are expected")
            self.plan = {"tune": {}}
        else:
            self.plan = compile_program(
                "\n".join(ast.unparse(n) for n in remainder), scene
            )
        self.plan["bindings"] = {k: ast.unparse(v) for k, v in defs.items()}

    @staticmethod
    def values(a, length):
        if not isinstance(a, (tuple, list)) or len(a) != length:
            raise ProgramError(f"expected a vector of length {length}")
        if not all(type(v) in (int, float) and math.isfinite(v) for v in a):
            raise ProgramError("expected finite numbers in API binding")
        return list(a)

    def read(self, raw):
        a, b, c, w = self._read(raw)
        if type(w) not in (int, float) or not 0 <= w < 0.5:
            raise ProgramError("invalid finger opening in metres")
        return self.values(a, 3), self.values(b, 3), self.values(c, 3), float(w)

    def write(self, delta, w, closed):
        raw = self._write([float(v) for v in delta], float(w), bool(closed))
        return self.values(raw, 4)
