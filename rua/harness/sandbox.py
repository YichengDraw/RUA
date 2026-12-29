"""AST-validated, non-eval/non-exec pure-NumPy micro-patch sandbox for Tier 2.

Compiles a strictly whitelisted `def patch(x, u, p):` function (<= 40 LOC,
< 2,000 bytes, <= 256 AST nodes, <= 64 numeric ops, no loops/imports/eval/exec)
into a flat typed opcode sequence (PatchIR) executed by BoundPatch.step() in
pure NumPy (< 0.5 ms hard real-time budget) with trusted amplitude and slew-rate
clamping.

Zone 1 pure stdlib + NumPy module.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any

import numpy as np

from rua.skills.card import PatchSlot

MAX_LOC = 40
MAX_BYTES = 2_000
MAX_AST_NODES = 256
MAX_OPS = 64
MAX_LOCALS = 16
MAX_FEATURES = 16
MAX_DIM = 32
MAX_STEP_US = 500.0

ALLOWED_NUMPY = frozenset({"abs", "minimum", "maximum", "clip", "where", "tanh"})
_NP_FUNCS = {
    "abs": np.abs,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "clip": np.clip,
    "where": np.where,
    "tanh": np.tanh,
}
_ARITY = {
    "abs": (1,),
    "tanh": (1,),
    "minimum": (2,),
    "maximum": (2,),
    "clip": (3,),
    "where": (3,),
}
_BINOPS = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
}
_CMPOPS = {
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
}
_RESERVED_NAMES = frozenset({"x", "u", "p", "np"})


class PatchError(ValueError):
    """Raised when a Tier 2 micro-patch violates AST, resource, or runtime bounds."""


@dataclass(frozen=True, slots=True)
class Op:
    """Single compiled opcode executed by BoundPatch."""

    kind: str  # const | load_x | load_u | load_p | load_var | unop | binop | cmp | call
    arg: Any = None
    operands: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class PatchIR:
    """Validated, immutable numerical opcode program for one PatchSlot."""

    slot_name: str
    source: str
    loc: int
    byte_size: int
    ast_nodes: int
    op_count: int
    num_locals: int
    ops: tuple[Op, ...]
    result_reg: int
    max_x_idx: int
    max_p_idx: int


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Dry-run & timing verification report for a compiled micro-patch."""

    ok: bool
    frames_checked: int
    timed_runs: int
    p50_us: float
    p95_us: float
    max_us: float
    reason: str = "ok"


class _Compiler:
    def __init__(self, slot: PatchSlot) -> None:
        self.slot = slot
        self.ops: list[Op] = []
        self.locals: dict[str, int] = {}
        self.numeric_ops = 0
        self.max_x_idx = -1
        self.max_p_idx = -1

    def _emit(self, kind: str, arg: Any = None, operands: tuple[int, ...] = (), *, count_op: bool = False) -> int:
        if count_op:
            self.numeric_ops += 1
            if self.numeric_ops > MAX_OPS:
                raise PatchError(f"Patch exceeds {MAX_OPS} numeric operations")
        reg = len(self.ops)
        self.ops.append(Op(kind=kind, arg=arg, operands=operands))
        return reg

    def compile_expr(self, node: ast.AST) -> int:
        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise PatchError(f"Disallowed constant type: {type(val).__name__}")
            fval = float(val)
            if not np.isfinite(fval):
                raise PatchError("Non-finite constant in patch")
            return self._emit("const", fval)

        if isinstance(node, ast.Name):
            if node.id == "u":
                return self._emit("load_u")
            if node.id in self.locals:
                return self.locals[node.id]
            raise PatchError(f"Undefined or disallowed name {node.id!r} (x and p must be indexed)")

        if isinstance(node, ast.Subscript):
            if not isinstance(node.value, ast.Name) or node.value.id not in ("x", "p"):
                raise PatchError("Subscript is only permitted on 'x' or 'p'")
            idx_node = node.slice
            if not isinstance(idx_node, ast.Constant) or isinstance(idx_node.value, bool) or not isinstance(idx_node.value, int):
                raise PatchError("Subscript index must be a non-negative integer literal")
            idx = idx_node.value
            if idx < 0:
                raise PatchError("Negative subscript index is forbidden")
            if node.value.id == "x":
                if idx >= self.slot.num_features:
                    raise PatchError(
                        f"x[{idx}] out of range for slot {self.slot.name!r} ({self.slot.num_features} features)"
                    )
                self.max_x_idx = max(self.max_x_idx, idx)
                return self._emit("load_x", idx)
            if self.slot.param_bounds and idx >= len(self.slot.param_bounds):
                raise PatchError(f"p[{idx}] out of range for slot param_bounds")
            if idx >= MAX_DIM:
                raise PatchError(f"p[{idx}] exceeds max parameter index {MAX_DIM - 1}")
            self.max_p_idx = max(self.max_p_idx, idx)
            return self._emit("load_p", idx)

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, ast.USub):
                raise PatchError(f"Disallowed unary operator: {type(node.op).__name__}")
            sub = self.compile_expr(node.operand)
            return self._emit("unop", "neg", (sub,), count_op=True)

        if isinstance(node, ast.BinOp):
            op_name = _BINOPS.get(type(node.op))
            if op_name is None:
                raise PatchError(f"Disallowed binary operator: {type(node.op).__name__}")
            lhs = self.compile_expr(node.left)
            rhs = self.compile_expr(node.right)
            return self._emit("binop", op_name, (lhs, rhs), count_op=True)

        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise PatchError("Chained comparisons are forbidden")
            cmp_name = _CMPOPS.get(type(node.ops[0]))
            if cmp_name is None:
                raise PatchError(f"Disallowed comparison operator: {type(node.ops[0]).__name__}")
            lhs = self.compile_expr(node.left)
            rhs = self.compile_expr(node.comparators[0])
            return self._emit("cmp", cmp_name, (lhs, rhs), count_op=True)

        if isinstance(node, ast.Call):
            if node.keywords:
                raise PatchError("Keyword arguments are not allowed in micro-patch calls")
            func = node.func
            if (
                not isinstance(func, ast.Attribute)
                or not isinstance(func.value, ast.Name)
                or func.value.id != "np"
                or func.attr not in ALLOWED_NUMPY
            ):
                raise PatchError(
                    f"Only np.{{{', '.join(sorted(ALLOWED_NUMPY))}}} calls are allowed"
                )
            fn_name = func.attr
            if len(node.args) not in _ARITY[fn_name]:
                raise PatchError(f"np.{fn_name} expects {_ARITY[fn_name]} positional args")
            regs = tuple(self.compile_expr(a) for a in node.args)
            return self._emit("call", fn_name, regs, count_op=True)

        raise PatchError(f"Disallowed AST expression node: {type(node).__name__}")


class BoundPatch:
    """Compiled, real-time pure-NumPy residual patch with trusted safety clamps."""

    def __init__(self, ir: PatchIR, slot: PatchSlot) -> None:
        self.ir = ir
        self.slot = slot
        self.dim = slot.output_dim
        self.num_features = slot.num_features
        self._max_abs = np.asarray(slot.max_abs, dtype=np.float64)
        self._max_rate = np.asarray(slot.max_rate, dtype=np.float64)
        self._prev = np.zeros(self.dim, dtype=np.float64)
        self._regs: list[Any] = [None] * len(ir.ops)
        self._has_prev = False

    def reset(self) -> None:
        self._prev.fill(0.0)
        self._has_prev = False

    def step(
        self,
        x: np.ndarray,
        u: np.ndarray,
        p: np.ndarray,
        out: np.ndarray,
        *,
        dt_s: float = 0.002,
    ) -> float:
        """Evaluate patch into pre-allocated `out`, enforcing abs + rate bounds.

        Returns step execution duration in microseconds.
        """
        t0 = perf_counter_ns()
        if x.ndim != 2 or x.shape[0] < self.num_features or x.shape[1] != self.dim:
            raise PatchError(f"Expected x shape (>={self.num_features}, {self.dim}), got {x.shape}")
        if u.shape != (self.dim,):
            raise PatchError(f"Expected u shape ({self.dim},), got {u.shape}")
        if out.shape != (self.dim,):
            raise PatchError(f"Expected out shape ({self.dim},), got {out.shape}")
        if self.ir.max_p_idx >= p.shape[0]:
            raise PatchError(f"Parameter vector len {p.shape[0]} < required {self.ir.max_p_idx + 1}")

        regs = self._regs
        for idx, op in enumerate(self.ir.ops):
            k = op.kind
            if k == "const":
                regs[idx] = op.arg
            elif k == "load_u":
                regs[idx] = u
            elif k == "load_x":
                regs[idx] = x[op.arg]
            elif k == "load_p":
                regs[idx] = float(p[op.arg])
            elif k == "unop":
                regs[idx] = -regs[op.operands[0]]
            elif k == "binop":
                a, b = regs[op.operands[0]], regs[op.operands[1]]
                if op.arg == "add":
                    regs[idx] = a + b
                elif op.arg == "sub":
                    regs[idx] = a - b
                else:
                    regs[idx] = a * b
            elif k == "cmp":
                a, b = regs[op.operands[0]], regs[op.operands[1]]
                if op.arg == "lt":
                    regs[idx] = a < b
                elif op.arg == "le":
                    regs[idx] = a <= b
                elif op.arg == "gt":
                    regs[idx] = a > b
                else:
                    regs[idx] = a >= b
            elif k == "call":
                fn = _NP_FUNCS[op.arg]
                args = [regs[r] for r in op.operands]
                regs[idx] = fn(*args)
            else:
                raise PatchError(f"Unknown opcode {k!r}")

        raw = regs[self.ir.result_reg]
        if np.ndim(raw) == 0:
            val = np.full(self.dim, float(raw), dtype=np.float64)
        else:
            val = np.asarray(raw, dtype=np.float64)
            if val.shape != (self.dim,):
                raise PatchError(f"Patch returned shape {val.shape}, expected ({self.dim},)")
        if not np.isfinite(val).all():
            raise PatchError("Patch produced non-finite output")

        bounded = np.clip(val, -self._max_abs, self._max_abs)
        if self._has_prev and dt_s > 0.0:
            max_delta = self._max_rate * float(dt_s)
            bounded = self._prev + np.clip(bounded - self._prev, -max_delta, max_delta)
        self._prev[:] = bounded
        self._has_prev = True
        out[:] = bounded
        return (perf_counter_ns() - t0) / 1000.0


class PatchSandbox:
    """Compiler and dry-run verifier for bounded Tier 2 micro-patches."""

    def validate(self, source: str, slot: PatchSlot) -> PatchIR:
        if not isinstance(source, str) or not source.strip():
            raise PatchError("Patch source must be non-empty text")
        raw_bytes = source.encode("utf-8")
        if len(raw_bytes) >= MAX_BYTES:
            raise PatchError(f"Patch size {len(raw_bytes)} B >= {MAX_BYTES} B limit")
        lines = source.splitlines()
        if len(lines) > MAX_LOC:
            raise PatchError(f"Patch has {len(lines)} lines > {MAX_LOC} LOC limit")

        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            raise PatchError(f"Syntax error in patch: {exc.msg}") from None

        node_count = sum(1 for _ in ast.walk(tree))
        if node_count > MAX_AST_NODES:
            raise PatchError(f"Patch AST has {node_count} nodes > {MAX_AST_NODES} limit")

        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            raise PatchError("Patch must contain exactly one top-level function `def patch(x, u, p):`")

        fn = tree.body[0]
        if fn.name != "patch":
            raise PatchError(f"Patch function must be named 'patch', got {fn.name!r}")
        if fn.decorator_list or fn.returns is not None:
            raise PatchError("Decorators and return annotations are forbidden in patches")
        if (
            fn.args.posonlyargs
            or fn.args.kwonlyargs
            or fn.args.vararg is not None
            or fn.args.kwarg is not None
            or fn.args.defaults
        ):
            raise PatchError("Patch signature must be strictly `def patch(x, u, p):`")
        arg_names = [a.arg for a in fn.args.args]
        if arg_names != ["x", "u", "p"]:
            raise PatchError(f"Patch arguments must be (x, u, p), got {tuple(arg_names)}")
        if any(a.annotation is not None for a in fn.args.args):
            raise PatchError("Argument annotations are forbidden in patches")

        compiler = _Compiler(slot)
        result_reg: int | None = None
        for idx, stmt in enumerate(fn.body):
            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                    raise PatchError("Only simple single-variable assignments are allowed")
                target_name = stmt.targets[0].id
                if target_name in _RESERVED_NAMES or target_name.startswith("_"):
                    raise PatchError(f"Cannot bind reserved/private name {target_name!r}")
                if target_name in compiler.locals:
                    raise PatchError(f"Single-assignment violated: variable {target_name!r} rebound")
                if len(compiler.locals) >= MAX_LOCALS:
                    raise PatchError(f"Patch exceeds {MAX_LOCALS} local variables")
                reg = compiler.compile_expr(stmt.value)
                compiler.locals[target_name] = reg
            elif isinstance(stmt, ast.Return):
                if stmt.value is None:
                    raise PatchError("Patch return statement must return a value")
                if idx != len(fn.body) - 1:
                    raise PatchError("Return must be the final statement in patch()")
                result_reg = compiler.compile_expr(stmt.value)
            else:
                raise PatchError(f"Disallowed statement in patch: {type(stmt).__name__}")

        if result_reg is None:
            raise PatchError("Patch must end with a return statement")

        return PatchIR(
            slot_name=slot.name,
            source=source,
            loc=len(lines),
            byte_size=len(raw_bytes),
            ast_nodes=node_count,
            op_count=compiler.numeric_ops,
            num_locals=len(compiler.locals),
            ops=tuple(compiler.ops),
            result_reg=result_reg,
            max_x_idx=compiler.max_x_idx,
            max_p_idx=compiler.max_p_idx,
        )

    def bind(self, ir: PatchIR, slot: PatchSlot) -> BoundPatch:
        if ir.slot_name != slot.name:
            raise PatchError(f"PatchIR slot {ir.slot_name!r} != {slot.name!r}")
        return BoundPatch(ir, slot)

    def dry_run(
        self,
        patch: BoundPatch,
        frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
        *,
        timed_runs: int = 128,
        budget_us: float = MAX_STEP_US,
    ) -> ValidationResult:
        """Execute boundary + historical frames and 128 timed runs before live swap."""
        f_rows, dim = patch.num_features, patch.dim
        p_len = max(patch.ir.max_p_idx + 1, len(patch.slot.param_bounds), 4)
        test_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if frames:
            test_frames.extend(frames)

        # Deterministic boundary & adversarial stress frames (zero, +/- large, random)
        rng = np.random.default_rng(2026)
        default_p = np.array(
            [
                0.5 * (lo + hi) if i < len(patch.slot.param_bounds) else 0.5
                for i in range(p_len)
                for lo, hi in (
                    [patch.slot.param_bounds[i]] if i < len(patch.slot.param_bounds) else [(0.0, 1.0)]
                )
            ],
            dtype=np.float64,
        )
        for scale in (0.0, 1e-6, -1e-6, 1.0, -1.0, 10.0, -10.0, 100.0):
            test_frames.append(
                (
                    np.full((f_rows, dim), scale, dtype=np.float64),
                    np.full((dim,), 0.1 * scale, dtype=np.float64),
                    default_p.copy(),
                )
            )
        while len(test_frames) < 32:
            test_frames.append(
                (
                    rng.normal(0.0, 2.0, size=(f_rows, dim)),
                    rng.normal(0.0, 0.5, size=(dim,)),
                    default_p.copy(),
                )
            )

        out = np.zeros(dim, dtype=np.float64)
        patch.reset()
        try:
            for x, u, p in test_frames:
                patch.step(x, u, p, out)
                if not np.isfinite(out).all():
                    return ValidationResult(False, len(test_frames), 0, 0.0, 0.0, 0.0, "non_finite_output")
        except PatchError as exc:
            return ValidationResult(False, len(test_frames), 0, 0.0, 0.0, 0.0, str(exc))

        # Timed latency check (128 runs)
        timings = np.empty(max(1, timed_runs), dtype=np.float64)
        sample_x, sample_u, sample_p = test_frames[-1]
        patch.reset()
        # Warm-up 4 calls so Python bytecode cache settles
        for _ in range(4):
            patch.step(sample_x, sample_u, sample_p, out)
        for i in range(len(timings)):
            timings[i] = patch.step(sample_x, sample_u, sample_p, out)

        p50 = float(np.percentile(timings, 50))
        p95 = float(np.percentile(timings, 95))
        p99 = float(np.percentile(timings, 99))
        pmax = float(np.max(timings))
        ok = p95 < budget_us and p99 < budget_us * 2.0
        reason = "ok" if ok else f"latency_budget_exceeded(p95={p95:.1f}us,p99={p99:.1f}us,max={pmax:.1f}us)"
        patch.reset()
        return ValidationResult(
            ok=ok,
            frames_checked=len(test_frames),
            timed_runs=len(timings),
            p50_us=p50,
            p95_us=p95,
            max_us=pmax,
            reason=reason,
        )
