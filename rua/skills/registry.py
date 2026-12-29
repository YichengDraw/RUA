"""S0 Skill Registry, deterministic capability retrieval, and 5-combinator BoundGraph.

Combinators:
  - pipe(A, B, ...): sequential dataflow inside a single 500 Hz tick
  - seq(A, B, ...):  stage transition when child status == "done"
  - par(A, B, ...):  parallel same-tick execution with actuator resource mutex
  - select(pred, A, B): trusted-predicate branch dispatch
  - recover(A, B):   fallback to B when A returns status == "failed"

Zone 1 pure stdlib + NumPy module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Any, Callable

import numpy as np

from rua.skills.card import Action, Observation, S0Skill, SkillCard, SkillState

PredicateFn = Callable[[Observation, dict[str, Any]], bool]
SkillFactory = Callable[[], S0Skill]

MAX_PLAN_NODES = 8
MAX_PLAN_DEPTH = 4


class PlanValidationError(ValueError):
    """Raised when a Tier 1 skill graph plan violates grammar, ports, resources, or budget."""


def _count_nodes_and_depth(plan: Any, depth: int = 1) -> tuple[int, int]:
    if not isinstance(plan, (list, tuple)) or not plan:
        raise PlanValidationError("Plan node must be a non-empty list/tuple")
    op = plan[0]
    if op == "call":
        if len(plan) not in (2, 3) or not isinstance(plan[1], str):
            raise PlanValidationError("call node must be ['call', skill_name, {params?}]")
        if len(plan) == 3 and not isinstance(plan[2], dict):
            raise PlanValidationError("call params must be a dict")
        return 1, depth
    if op in ("pipe", "seq", "par"):
        if len(plan) < 2:
            raise PlanValidationError(f"{op} requires at least 1 child")
        total = 0
        max_d = depth
        for child in plan[1:]:
            c_nodes, c_depth = _count_nodes_and_depth(child, depth + 1)
            total += c_nodes
            max_d = max(max_d, c_depth)
        return total, max_d
    if op == "select":
        if len(plan) != 4 or not isinstance(plan[1], str):
            raise PlanValidationError("select node must be ['select', predicate_name, branch_true, branch_false]")
        n1, d1 = _count_nodes_and_depth(plan[2], depth + 1)
        n2, d2 = _count_nodes_and_depth(plan[3], depth + 1)
        return n1 + n2, max(d1, d2)
    if op == "recover":
        if len(plan) != 3:
            raise PlanValidationError("recover node must be ['recover', primary, fallback]")
        n1, d1 = _count_nodes_and_depth(plan[1], depth + 1)
        n2, d2 = _count_nodes_and_depth(plan[2], depth + 1)
        return n1 + n2, max(d1, d2)
    raise PlanValidationError(f"Unknown combinator operator: {op!r}")


@dataclass(slots=True)
class _BoundLeaf:
    skill: S0Skill
    card: SkillCard
    params: np.ndarray
    state: SkillState
    param_tuned: bool = False
    patch: Any = None
    patch_params: np.ndarray | None = None
    patch_out: np.ndarray | None = None
    calls: int = 0
    patch_overruns: int = 0
    patched_calls: int = 0


@dataclass(slots=True)
class _BoundNode:
    kind: str  # call | pipe | seq | par | select | recover
    leaf: _BoundLeaf | None = None
    children: tuple["_BoundNode", ...] = ()
    predicate_name: str = ""
    predicate_fn: PredicateFn | None = None
    seq_idx: int = 0
    recovered: bool = False


class BoundGraph:
    """Compiled, pre-validated 500 Hz S0 skill execution graph."""

    def __init__(
        self,
        root: _BoundNode,
        plan: list[Any],
        capabilities: dict[str, Any],
        library_ref_id: str,
        leaves: dict[str, list[_BoundLeaf]],
        total_budget_us: int,
    ) -> None:
        self._root = root
        self.plan = plan
        self.capabilities = dict(capabilities)
        self.library_ref_id = library_ref_id
        self._leaves = leaves
        self.total_budget_us = total_budget_us
        self.step_count: int = 0
        self.total_node_execs: int = 0
        self.frozen_reuse_execs: int = 0
        self.tuned_reuse_execs: int = 0
        self.patched_reuse_execs: int = 0
        self.patch_overrun_count: int = 0
        self.last_step_us: float = 0.0
        self.max_step_us: float = 0.0
        self.step_us_history: list[float] = []
        self._active_patch_skill: str | None = None

    def reset(self) -> None:
        self.step_count = 0
        self.total_node_execs = 0
        self.frozen_reuse_execs = 0
        self.tuned_reuse_execs = 0
        self.patched_reuse_execs = 0
        self.patch_overrun_count = 0
        self.last_step_us = 0.0
        self.max_step_us = 0.0
        self.step_us_history.clear()
        self._reset_node(self._root)

    def _reset_node(self, node: _BoundNode) -> None:
        node.seq_idx = 0
        node.recovered = False
        if node.leaf is not None:
            node.leaf.state = node.leaf.skill.reset(self.capabilities)
            if node.leaf.patch is not None:
                node.leaf.patch.reset()
        for child in node.children:
            self._reset_node(child)

    def attach_patch(
        self,
        skill_name: str,
        bound_patch: Any,
        patch_params: np.ndarray | None = None,
    ) -> None:
        """Attach at most one active Tier 2 micro-patch to a skill with a matching PatchSlot."""
        if self._active_patch_skill is not None and self._active_patch_skill != skill_name:
            raise PlanValidationError(
                f"Graph already has an active micro-patch on {self._active_patch_skill!r} (max 1 per graph)"
            )
        targets = self._leaves.get(skill_name)
        if not targets:
            raise PlanValidationError(f"Skill {skill_name!r} not present in bound graph")
        for leaf in targets:
            slot = leaf.card.patch
            if slot is None:
                raise PlanValidationError(f"Skill {skill_name!r} declares no PatchSlot")
            if bound_patch.slot.name != slot.name:
                raise PlanValidationError(
                    f"Patch slot {bound_patch.slot.name!r} != {slot.name!r}"
                )
            bound_patch.reset()
            leaf.patch = bound_patch
            leaf.patch_params = (
                np.asarray(patch_params, dtype=np.float64)
                if patch_params is not None
                else np.ones(max(4, bound_patch.ir.max_p_idx + 1), dtype=np.float64)
            )
            leaf.patch_out = np.zeros(slot.output_dim, dtype=np.float64)
        self._active_patch_skill = skill_name

    def detach_patch(self) -> None:
        if self._active_patch_skill is None:
            return
        for leaf in self._leaves.get(self._active_patch_skill, ()):
            leaf.patch = None
            leaf.patch_params = None
            leaf.patch_out = None
        self._active_patch_skill = None

    def _eval_leaf(self, leaf: _BoundLeaf, obs: Observation) -> Action:
        action = leaf.skill.step(obs, leaf.state, leaf.params)
        leaf.calls += 1
        self.total_node_execs += 1
        if leaf.patch is not None and action.patch_features is not None and action.patch_target_key:
            target = action.values.get(action.patch_target_key)
            if target is not None and leaf.patch_out is not None and leaf.patch_params is not None:
                try:
                    u0 = np.asarray(target, dtype=np.float64).reshape(-1)
                    if u0.shape[0] == leaf.patch.dim:
                        dt_s = leaf.card.period_us * 1e-6
                        patch_us = leaf.patch.step(
                            action.patch_features, u0, leaf.patch_params, leaf.patch_out, dt_s=dt_s
                        )
                        if patch_us >= 500.0 or not np.isfinite(leaf.patch_out).all():
                            leaf.patch_overruns += 1
                            self.patch_overrun_count += 1
                            leaf.patch = None
                            self._active_patch_skill = None
                        else:
                            new_vals = dict(action.values)
                            new_vals[action.patch_target_key] = u0 + leaf.patch_out
                            action = Action(
                                values=new_vals,
                                status=action.status,
                                reason=action.reason,
                                patch_features=action.patch_features,
                                patch_target_key=action.patch_target_key,
                            )
                            leaf.patched_calls += 1
                            self.patched_reuse_execs += 1
                            return action
                except Exception:
                    leaf.patch_overruns += 1
                    self.patch_overrun_count += 1
                    leaf.patch = None
                    self._active_patch_skill = None
        if leaf.param_tuned:
            self.tuned_reuse_execs += 1
        else:
            self.frozen_reuse_execs += 1
        return action

    def _eval_node(self, node: _BoundNode, obs: Observation) -> Action:
        kind = node.kind
        if kind == "call":
            assert node.leaf is not None
            return self._eval_leaf(node.leaf, obs)

        if kind == "pipe":
            merged_values = dict(obs.values)
            merged_ages = dict(obs.ages_us)
            merged_valid = dict(obs.valid)
            produced_keys: set[str] = set()
            last_action = Action(values={})
            for child in node.children:
                child_obs = Observation(
                    tick=obs.tick,
                    time_ns=obs.time_ns,
                    values=merged_values,
                    ages_us=merged_ages,
                    valid=merged_valid,
                )
                last_action = self._eval_node(child, child_obs)
                for k, v in last_action.values.items():
                    merged_values[k] = v
                    merged_ages[k] = 0
                    merged_valid[k] = True
                    produced_keys.add(k)
                if last_action.status == "failed":
                    return Action(
                        values={k: merged_values[k] for k in produced_keys},
                        status="failed",
                        reason=last_action.reason,
                    )
            out_vals = {k: merged_values[k] for k in produced_keys}
            out_vals.update(last_action.values)
            return Action(values=out_vals, status=last_action.status, reason=last_action.reason)

        if kind == "seq":
            while node.seq_idx < len(node.children):
                act = self._eval_node(node.children[node.seq_idx], obs)
                if act.status == "done" and node.seq_idx < len(node.children) - 1:
                    node.seq_idx += 1
                    continue
                return act
            return Action(values={}, status="done", reason="seq_complete")

        if kind == "par":
            combined: dict[str, np.ndarray] = {}
            statuses: list[str] = []
            reasons: list[str] = []
            for child in node.children:
                act = self._eval_node(child, obs)
                combined.update(act.values)
                statuses.append(act.status)
                if act.reason:
                    reasons.append(act.reason)
            if "failed" in statuses:
                st = "failed"
            elif all(s == "done" for s in statuses):
                st = "done"
            else:
                st = "running"
            return Action(values=combined, status=st, reason=";".join(reasons))

        if kind == "select":
            assert node.predicate_fn is not None
            branch = node.children[0] if node.predicate_fn(obs, self.capabilities) else node.children[1]
            return self._eval_node(branch, obs)

        if kind == "recover":
            if not node.recovered:
                act = self._eval_node(node.children[0], obs)
                if act.status != "failed":
                    return act
                node.recovered = True
            return self._eval_node(node.children[1], obs)

        raise PlanValidationError(f"Unsupported node kind: {kind!r}")

    def step(self, obs: Observation) -> Action:
        t0 = perf_counter_ns()
        action = self._eval_node(self._root, obs)
        elapsed_us = (perf_counter_ns() - t0) / 1000.0
        self.step_count += 1
        self.last_step_us = elapsed_us
        if elapsed_us > self.max_step_us:
            self.max_step_us = elapsed_us
        self.step_us_history.append(elapsed_us)
        return action

    @property
    def reuse_rate(self) -> float:
        if self.total_node_execs == 0:
            return 1.0
        return float(
            (self.frozen_reuse_execs + self.tuned_reuse_execs + self.patched_reuse_execs)
            / self.total_node_execs
        )

    def describe(self) -> dict[str, Any]:
        return {
            "library_ref_id": self.library_ref_id,
            "plan": self.plan,
            "skills": sorted(self._leaves.keys()),
            "active_patch_skill": self._active_patch_skill,
            "total_budget_us": self.total_budget_us,
            "step_count": self.step_count,
            "max_step_us": round(self.max_step_us, 2),
            "reuse_rate": round(self.reuse_rate, 4),
            "reuse_breakdown": {
                "frozen": self.frozen_reuse_execs,
                "tuned": self.tuned_reuse_execs,
                "patched": self.patched_reuse_execs,
            },
            "patch_overrun_count": self.patch_overrun_count,
        }


class SkillRegistry:
    """Deterministic registry, capability matcher, and graph binder for S0 atomic skills."""

    def __init__(self) -> None:
        self._skills: dict[str, dict[int, tuple[SkillCard, SkillFactory]]] = {}
        self._predicates: dict[str, PredicateFn] = {
            "always": lambda obs, caps: True,
            "never": lambda obs, caps: False,
            "fault_detected": lambda obs, caps: bool(
                obs.values.get("fault_detected", np.array([0.0])).ravel()[0] > 0.5
            ),
            "gripper_locked": lambda obs, caps: bool(
                obs.values.get("gripper_locked", np.array([0.0])).ravel()[0] > 0.5
            ),
            "tilt_high": lambda obs, caps: bool(
                abs(float(obs.values.get("pole_tilt_rad", np.array([0.0])).ravel()[0])) > 0.14
            ),
            "object_airborne": lambda obs, caps: bool(
                obs.values.get("object_airborne", np.array([0.0])).ravel()[0] > 0.5
            ),
            "wind_gust": lambda obs, caps: bool(
                float(np.linalg.norm(obs.values.get("wind_accel_est", np.zeros(3)))) > 1.0
            ),
        }

    def register(self, card: SkillCard, factory: SkillFactory) -> None:
        versions = self._skills.setdefault(card.name, {})
        versions[card.revision] = (card, factory)

    def register_predicate(self, name: str, fn: PredicateFn) -> None:
        self._predicates[name] = fn

    def resolve(self, name: str, revision: int | None = None) -> SkillCard:
        versions = self._skills.get(name)
        if not versions:
            raise KeyError(f"Unknown S0 skill: {name!r}")
        if revision is None:
            rev = max(versions)
        elif revision in versions:
            rev = revision
        else:
            raise KeyError(f"Skill {name!r} has no revision {revision}")
        return versions[rev][0]

    def _resolve_pair(self, name: str, revision: int | None = None) -> tuple[SkillCard, SkillFactory]:
        versions = self._skills.get(name)
        if not versions:
            raise PlanValidationError(f"Unknown S0 skill: {name!r}")
        rev = max(versions) if revision is None else revision
        if rev not in versions:
            raise PlanValidationError(f"Skill {name!r} has no revision {rev}")
        return versions[rev]

    def list_cards(self) -> tuple[SkillCard, ...]:
        out = []
        for name in sorted(self._skills):
            rev = max(self._skills[name])
            out.append(self._skills[name][rev][0])
        return tuple(out)

    def search(
        self,
        query: str,
        capabilities: dict[str, Any] | None = None,
        *,
        limit: int = 8,
    ) -> tuple[SkillCard, ...]:
        """Deterministic ranked skill search: capability > inputs > faults > tags > name."""
        caps = capabilities or {}
        avail_caps = set(caps.get("features", ()))
        avail_inputs = set(caps.get("inputs", ()))
        tokens = {
            t.strip(".,;:!?()[]{}\"'").lower()
            for t in query.replace("-", "_").replace("/", " ").split()
            if t.strip()
        }

        scored: list[tuple[tuple[int, int, int, int, str, int], SkillCard]] = []
        compat: list[tuple[tuple[int, int, int, int, str, int], SkillCard]] = []
        for card in self.list_cards():
            cap_ok = 1 if (not avail_caps or set(card.requires).issubset(avail_caps)) else 0
            in_names = {p.name for p in card.inputs}
            input_overlap = len(in_names & avail_inputs) if avail_inputs else 0
            text_bag = (
                {card.name.lower()}
                | {t.lower() for t in card.tags}
                | {w.lower() for w in card.description.replace("-", " ").split()}
            )
            tag_hits = sum(1 for tok in tokens if any(tok in item for item in text_bag))
            verified = 1 if card.regressions else 0
            key = (-cap_ok, -tag_hits, -input_overlap, -verified, card.name, -card.revision)
            scored.append((key, card))
            if cap_ok:
                compat.append((key, card))
        pool = compat if (avail_caps and compat) else scored
        pool.sort(key=lambda pair: pair[0])
        return tuple(card for _, card in pool[: max(1, limit)])

    def _bind_node(
        self,
        plan: Any,
        capabilities: dict[str, Any],
        leaves: dict[str, list[_BoundLeaf]],
    ) -> tuple[_BoundNode, set[str], int, set[str], set[str]]:
        op = plan[0]
        if op == "call":
            skill_name = plan[1]
            overrides = dict(plan[2]) if len(plan) == 3 else {}
            card, factory = self._resolve_pair(skill_name)
            avail_caps = set(capabilities.get("features", ()))
            if avail_caps and not set(card.requires).issubset(avail_caps):
                missing = sorted(set(card.requires) - avail_caps)
                raise PlanValidationError(
                    f"Skill {skill_name!r} requires missing capabilities: {missing}"
                )
            params = card.default_param_vector(overrides)
            skill = factory()
            state = skill.reset(capabilities)
            leaf = _BoundLeaf(
                skill=skill,
                card=card,
                params=params,
                state=state,
                param_tuned=bool(overrides),
            )
            leaves.setdefault(skill_name, []).append(leaf)
            ins = {p.name for p in card.inputs}
            outs = {p.name for p in card.outputs}
            return _BoundNode(kind="call", leaf=leaf), set(card.resources), card.budget_us, ins, outs

        if op in ("pipe", "seq", "par"):
            bound_children: list[_BoundNode] = []
            child_io: list[tuple[set[str], set[str]]] = []
            used_res: set[str] = set()
            budget = 0
            for child in plan[1:]:
                c_node, c_res, c_budget, c_ins, c_outs = self._bind_node(child, capabilities, leaves)
                if op == "par":
                    conflict = used_res & c_res
                    if conflict:
                        raise PlanValidationError(
                            f"par() actuator resource conflict on {sorted(conflict)}"
                        )
                used_res |= c_res
                budget = max(budget, c_budget) if op == "seq" else (budget + c_budget)
                bound_children.append(c_node)
                child_io.append((c_ins, c_outs))
            initial_inputs = set(capabilities.get("inputs", ()))
            if op == "par":
                all_ins: set[str] = set()
                all_outs: set[str] = set()
                for i, (ins_i, outs_i) in enumerate(child_io):
                    for j, (ins_j, outs_j) in enumerate(child_io):
                        if i == j:
                            continue
                        dep = (outs_i & ins_j) - initial_inputs
                        if dep:
                            raise PlanValidationError(
                                f"par() has dataflow dependency on port(s) {sorted(dep)}; "
                                "use pipe() so producer runs before consumer"
                            )
                    all_ins |= ins_i
                    all_outs |= outs_i
                return _BoundNode(kind=op, children=tuple(bound_children)), used_res, budget, all_ins, all_outs
            if op == "pipe":
                produced_so_far: set[str] = set(initial_inputs)
                all_pipe_outs = set().union(*(o for _, o in child_io)) if child_io else set()
                ext_ins: set[str] = set()
                for idx, (ins_i, outs_i) in enumerate(child_io):
                    later_outs = set().union(*(o for _, o in child_io[idx + 1 :])) if idx + 1 < len(child_io) else set()
                    # Only flag strict reverse order where a required input is produced strictly downstream
                    # and not already available initially or from an earlier stage.
                    reverse_dep = (ins_i & later_outs) - produced_so_far
                    if reverse_dep:
                        raise PlanValidationError(
                            f"pipe() orders consumer before producer on port(s) {sorted(reverse_dep)}; "
                            "place producer earlier in pipe()"
                        )
                    ext_ins |= ins_i - produced_so_far
                    produced_so_far |= outs_i
                return _BoundNode(kind=op, children=tuple(bound_children)), used_res, budget, ext_ins, all_pipe_outs
            # seq
            all_ins = set().union(*(i for i, _ in child_io)) if child_io else set()
            all_outs = set().union(*(o for _, o in child_io)) if child_io else set()
            return _BoundNode(kind=op, children=tuple(bound_children)), used_res, budget, all_ins, all_outs

        if op == "select":
            pred_name = plan[1]
            if pred_name not in self._predicates:
                raise PlanValidationError(f"Unknown trusted predicate: {pred_name!r}")
            t_node, t_res, t_budget, t_ins, t_outs = self._bind_node(plan[2], capabilities, leaves)
            f_node, f_res, f_budget, f_ins, f_outs = self._bind_node(plan[3], capabilities, leaves)
            return (
                _BoundNode(
                    kind="select",
                    children=(t_node, f_node),
                    predicate_name=pred_name,
                    predicate_fn=self._predicates[pred_name],
                ),
                t_res | f_res,
                max(t_budget, f_budget),
                t_ins | f_ins,
                t_outs | f_outs,
            )

        if op == "recover":
            p_node, p_res, p_budget, p_ins, p_outs = self._bind_node(plan[1], capabilities, leaves)
            f_node, f_res, f_budget, f_ins, f_outs = self._bind_node(plan[2], capabilities, leaves)
            return (
                _BoundNode(kind="recover", children=(p_node, f_node)),
                p_res | f_res,
                max(p_budget, f_budget),
                p_ins | f_ins,
                p_outs | f_outs,
            )

        raise PlanValidationError(f"Unknown plan combinator: {op!r}")

    def bind(
        self,
        plan: list[Any],
        capabilities: dict[str, Any] | None = None,
        *,
        library_ref_id: str = "builtin-v2.0",
        max_budget_us: int = 2_000,
    ) -> BoundGraph:
        """Validate structure, capabilities, dataflow, resource mutexes, and budget."""
        n_nodes, depth = _count_nodes_and_depth(plan)
        if n_nodes > MAX_PLAN_NODES:
            raise PlanValidationError(f"Plan has {n_nodes} skill nodes > limit {MAX_PLAN_NODES}")
        if depth > MAX_PLAN_DEPTH:
            raise PlanValidationError(f"Plan nesting depth {depth} > limit {MAX_PLAN_DEPTH}")
        caps = dict(capabilities or {})
        leaves: dict[str, list[_BoundLeaf]] = {}
        root, _, total_budget, _, outs = self._bind_node(plan, caps, leaves)
        req_outs = set(caps.get("required_outputs", ()))
        if req_outs and not req_outs.issubset(outs):
            missing = sorted(req_outs - outs)
            raise PlanValidationError(
                f"Plan does not produce required control output port(s): {missing}"
            )
        if total_budget > max_budget_us:
            raise PlanValidationError(
                f"Plan combined budget {total_budget} us exceeds {max_budget_us} us"
            )
        return BoundGraph(
            root=root,
            plan=plan,
            capabilities=caps,
            library_ref_id=library_ref_id,
            leaves=leaves,
            total_budget_us=total_budget,
        )
