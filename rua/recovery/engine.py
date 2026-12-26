"""Live, non-paused, zero-privilege local recovery state machine and receipts."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, fields, replace
import math
from types import MappingProxyType
from typing import Any

import numpy as np

from rua.hal.contract import RobotHAL, RobotObservation
from rua.planning.esdf import ESDFBuilder
from rua.planning.planner import MotionPlanner
from rua.primitives.base import ControlOutput
from rua.types import (
    DisturbanceEvent,
    GraspCandidate,
    OccupancyESDF,
    PerceivedObject,
    PlaceCandidate,
    PlannedTrajectory,
    RobotMorphology,
    SceneSnapshot,
    Transform,
)
from .monitor import DisturbanceMonitor


_WORKERS = ThreadPoolExecutor(thread_name_prefix="rua-recovery")


def _freeze(value: Any) -> Any:
    """Detach JSON-like event evidence, including nested arrays, from the caller."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, np.ndarray):
        return _freeze(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    raise TypeError(f"unsupported recovery evidence: {type(value).__name__}")


@dataclass(frozen=True)
class RecoveryReceipt:
    """Audit one attempt. Latency is onset to detection, steps include hold commands."""

    event_kind: str
    attempt: int
    detected_step: int
    detected_timestamp_ns: int
    completed_timestamp_ns: int
    detection_latency_s: float
    recovery_steps: int
    outcome: str  # "recovered" | "escalated" | "in_progress"
    escalate_to_agent: bool
    actions_taken: tuple[str, ...] = ()
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "detail", _freeze(self.detail))
        object.__setattr__(self, "actions_taken", tuple(self.actions_taken))

    def to_dict(self) -> dict[str, Any]:
        """Return a detached, JSON-serializable record."""
        def plain(value: Any) -> Any:
            if isinstance(value, Mapping):
                return {k: plain(v) for k, v in value.items()}
            if isinstance(value, tuple):
                return [plain(v) for v in value]
            return value

        return {f.name: plain(getattr(self, f.name)) for f in fields(self)}


@dataclass
class SkillContext:
    """Injectable zero-privilege runtime state shared across planning, perception, and recovery."""

    hal: RobotHAL | None = None
    morphology: RobotMorphology | None = None
    planner: MotionPlanner | None = None
    perceiver: Any = None
    grasp_synthesizer: Any = None
    place_synthesizer: Any = None
    camera_calibrator: Any = None
    wiring_watcher: Any = None
    monitor: DisturbanceMonitor | None = None

    phase: str = "idle"
    target_object_id: str = ""
    target_place_id: str = ""
    scene: SceneSnapshot | None = None
    esdf: OccupancyESDF | None = None
    active_grasp: GraspCandidate | None = None
    alternate_grasps: list[GraspCandidate] = field(default_factory=list)
    active_place: PlaceCandidate | None = None
    active_trajectory: PlannedTrajectory | None = None
    trajectory_cursor: int = 0
    q_history: list[np.ndarray] = field(default_factory=list)
    q_goal: np.ndarray | None = None
    min_clearance_m: float = 0.008
    attached_radius_m: float = 0.0
    max_local_retries: int = 3
    retries_by_kind: dict[str, int] = field(default_factory=dict)
    receipts: list[RecoveryReceipt] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def record_q(self, q: np.ndarray, *, max_len: int = 64) -> None:
        arr = np.asarray(q, dtype=np.float64).copy()
        if not self.q_history or float(np.linalg.norm(arr - self.q_history[-1])) > 1e-4:
            self.q_history.append(arr)
            if len(self.q_history) > max_len:
                del self.q_history[: len(self.q_history) - max_len]


def _extract_depth_points(obs: RobotObservation, max_points: int = 2500) -> np.ndarray:
    """Lightweight zero-privilege depth unprojection fallback when no perceiver is injected."""
    clouds: list[np.ndarray] = []
    for cam in obs.cameras:
        if cam.depth_m is None or cam.intrinsics is None or cam.extrinsics is None:
            continue
        if cam.frame != "world":
            continue
        depth = np.asarray(cam.depth_m, dtype=np.float64)
        h, w = depth.shape
        stride = max(1, int(math.sqrt((h * w) / max(1, max_points))))
        d_sub = depth[::stride, ::stride]
        vs, us = np.nonzero(d_sub > 1e-3)
        if vs.size == 0:
            continue
        z = d_sub[vs, us]
        u = us.astype(np.float64) * stride
        v = vs.astype(np.float64) * stride
        K = np.asarray(cam.intrinsics, dtype=np.float64)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        if abs(fx) < 1e-9 or abs(fy) < 1e-9:
            continue
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        pts_cam = np.column_stack([x, y, z])
        T = np.asarray(cam.extrinsics, dtype=np.float64)
        pts_world = pts_cam @ T[:3, :3].T + T[:3, 3]
        clouds.append(pts_world)
    if not clouds:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(clouds)


def _call_perceiver(perceiver: Any, obs: RobotObservation, ctx: SkillContext) -> SceneSnapshot | None:
    if perceiver is None:
        return None
    if ctx.planner is not None and ctx.morphology is not None:
        from rua.perception import ScenePerceiver

        if isinstance(perceiver, ScenePerceiver):
            q = obs.q[:ctx.morphology.dof]
            return perceiver.perceive(
                obs, capsules_world=ctx.planner.capsules_world(q),
                wrist_pose=ctx.planner.forward_kinematics(q),
            )
    for method_name in ("perceive", "observe", "sense", "build_scene"):
        fn = getattr(perceiver, method_name, None)
        if callable(fn):
            try:
                return fn(obs, morphology=ctx.morphology)
            except TypeError:
                return fn(obs)
    if callable(perceiver):
        return perceiver(obs)
    return None


def _call_grasp_synthesizer(
    synthesizer: Any, obj: PerceivedObject, ctx: SkillContext
) -> list[GraspCandidate]:
    if synthesizer is None:
        return []
    for method_name in ("synthesize", "plan_grasps", "generate", "propose"):
        fn = getattr(synthesizer, method_name, None)
        if callable(fn):
            try:
                res = fn(obj, ctx.scene, ctx.morphology.hand if ctx.morphology else None)
            except TypeError:
                try:
                    res = fn(obj, ctx.scene)
                except TypeError:
                    res = fn(obj)
            if isinstance(res, GraspCandidate):
                return [res]
            if res is not None:
                return list(res)
    if callable(synthesizer):
        res = synthesizer(obj)
        return [res] if isinstance(res, GraspCandidate) else list(res or [])
    return []


def _call_camera_calibrator(calibrator: Any, obs: RobotObservation, ctx: SkillContext) -> Any:
    if calibrator is None:
        return None
    for method_name in ("recalibrate_wrist_camera", "recalibrate", "calibrate"):
        fn = getattr(calibrator, method_name, None)
        if callable(fn):
            try:
                return fn(obs=obs, hal=ctx.hal, morphology=ctx.morphology)
            except TypeError:
                try:
                    return fn(obs)
                except TypeError:
                    return fn()
    if callable(calibrator):
        return calibrator(obs)
    return None


def _call_wiring_watcher(watcher: Any, obs: RobotObservation, ctx: SkillContext) -> Any:
    if watcher is None:
        return None
    for method_name in ("reidentify", "identify", "calibrate"):
        fn = getattr(watcher, method_name, None)
        if callable(fn):
            try:
                return fn(hal=ctx.hal, obs=obs)
            except TypeError:
                try:
                    return fn(obs)
                except TypeError:
                    return fn()
    if callable(watcher):
        return watcher(obs)
    return None


class RecoveryStrategy:
    """Non-blocking, tick-driven local recovery state machine without physics pauses."""

    def __init__(
        self,
        *,
        open_ticks: int = 2,
        backoff_steps: int = 5,
        clearance_bump_m: float = 0.008,
        max_clearance_m: float = 0.04,
        default_retreat_m: float = 0.08,
        slip_tighten_m: float = 0.002,
    ) -> None:
        self.open_ticks = max(1, int(open_ticks))
        self.backoff_steps = max(1, int(backoff_steps))
        self.clearance_bump_m = float(clearance_bump_m)
        self.max_clearance_m = float(max_clearance_m)
        self.default_retreat_m = float(default_retreat_m)
        self.slip_tighten_m = max(0.0, float(slip_tighten_m))

        self._active: bool = False
        self._event: DisturbanceEvent | None = None
        self._attempt: int = 0
        self._stage: str = "idle"
        self._stage_ticks: int = 0
        self._recovery_steps: int = 0
        self._queue: list[np.ndarray] = []
        self._actions_taken: list[str] = []
        self._detail: dict[str, Any] = {}
        self._retreat_m: float = self.default_retreat_m
        self._speed: float = 0.4
        self._escalate: bool = False
        self._last_receipt: RecoveryReceipt | None = None
        self._pending: Future | None = None
        self._work_ctx: SkillContext | None = None
        self._probes: np.ndarray | None = None
        self._probe_q: np.ndarray | None = None
        self._responses: list[np.ndarray] = []
        self._slip_target: float | None = None
        self._resume_phase = "approach"

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def needs_escalation(self) -> bool:
        return self._escalate

    @property
    def last_receipt(self) -> RecoveryReceipt | None:
        return self._last_receipt

    @staticmethod
    def to_event_dict(
        event: DisturbanceEvent,
        *,
        phase: str = "",
        object_id: str = "",
        target_id: str = "",
    ) -> dict[str, Any]:
        """Convert DisturbanceEvent into a public_event-safe dict for Pipeline.on_event."""
        payload: dict[str, Any] = {
            "kind": str(event.kind),
            "value": float(event.severity),
            "step": int(event.step),
        }
        if phase:
            payload["phase"] = str(phase)
        if object_id:
            payload["object"] = str(object_id)
        if target_id:
            payload["target"] = str(target_id)
        cause = event.detail.get("cause")
        if isinstance(cause, str) and cause:
            payload["reason"] = cause
        return payload

    def _gripper_index(self, obs: RobotObservation, ctx: SkillContext) -> int | None:
        if ctx.hal is not None and ctx.hal.capabilities.gripper_width_index is not None:
            return int(ctx.hal.capabilities.gripper_width_index)
        if ctx.monitor is not None and ctx.monitor.config.gripper_index is not None:
            return ctx.monitor.config.gripper_index
        if ctx.morphology is not None and ctx.morphology.dof + 1 == len(obs.q):
            return ctx.morphology.dof
        if obs.gripper_width_m is not None and len(obs.q) >= 2:
            if abs(float(obs.q[-1]) - float(obs.gripper_width_m[0])) < 1e-4:
                return len(obs.q) - 1
        return None

    def _set_width(self, cmd: np.ndarray, width: float, obs: RobotObservation,
                   ctx: SkillContext) -> bool:
        index = self._gripper_index(obs, ctx)
        if index is not None:
            cmd[index] = width
            return True
        if ctx.morphology is None:
            return False
        hand = ctx.morphology.hand
        indices = list(hand.hand_joint_indices)
        if (not indices or len(indices) != len(hand.open_ctrl) or
                len(indices) != len(hand.closed_ctrl) or max(indices) >= len(cmd)):
            return False
        span = max(1e-9, hand.max_aperture_m - hand.min_aperture_m)
        fraction = np.clip((width - hand.min_aperture_m) / span, 0., 1.)
        cmd[indices] = hand.closed_ctrl + fraction * (hand.open_ctrl - hand.closed_ctrl)
        return True

    def _open_aperture(self, ctx: SkillContext) -> float:
        if ctx.morphology is not None:
            return float(ctx.morphology.hand.max_aperture_m)
        return 0.08

    def _arm_dof(self, obs: RobotObservation, ctx: SkillContext) -> int:
        if ctx.morphology is not None:
            return ctx.morphology.dof
        grip_idx = self._gripper_index(obs, ctx)
        return len(obs.q) - 1 if grip_idx == len(obs.q) - 1 else len(obs.q)

    def _finish(
        self,
        obs: RobotObservation,
        ctx: SkillContext,
        *,
        outcome: str,
        escalate: bool,
    ) -> RecoveryReceipt:
        ev = self._event
        det_ns = ev.timestamp_ns if ev is not None else obs.timestamp_ns
        latency_s = (int(det_ns) - self._detail["onset_timestamp_ns"]) / 1_000_000_000
        receipt = RecoveryReceipt(
            event_kind=ev.kind if ev is not None else "unknown",
            attempt=self._attempt,
            detected_step=ev.step if ev is not None else 0,
            detected_timestamp_ns=int(det_ns),
            completed_timestamp_ns=int(obs.timestamp_ns),
            detection_latency_s=latency_s,
            recovery_steps=self._recovery_steps,
            outcome=outcome,
            escalate_to_agent=escalate,
            actions_taken=tuple(self._actions_taken),
            detail=dict(self._detail),
        )
        ctx.receipts.append(receipt)
        self._last_receipt = receipt
        self._escalate = escalate
        self._active = False
        self._stage = "idle"
        self._queue.clear()
        self._pending = None
        self._work_ctx = None
        return receipt

    def start(
        self,
        event: DisturbanceEvent,
        obs: RobotObservation,
        ctx: SkillContext,
        *,
        retreat_m: float | None = None,
        speed: float = 0.4,
        onset_timestamp_ns: int | None = None,
    ) -> RecoveryReceipt | None:
        """Start recovery. A measured onset takes precedence over first sensor evidence."""
        if self._active:
            raise RuntimeError("recovery already active")
        if onset_timestamp_ns is None:
            onset_timestamp_ns = event.detail.get("onset_timestamp_ns", event.timestamp_ns)
        if onset_timestamp_ns > event.timestamp_ns:
            raise ValueError("disturbance onset cannot follow detection")
        self._event = event
        self._attempt = ctx.retries_by_kind.get(event.kind, 0) + 1
        ctx.retries_by_kind[event.kind] = self._attempt
        self._recovery_steps = 0
        self._stage_ticks = 0
        self._queue = []
        self._actions_taken = []
        self._detail = dict(_freeze(event.detail))
        self._detail["onset_timestamp_ns"] = int(onset_timestamp_ns)
        self._resume_phase = ctx.phase if ctx.phase in ("carry", "place") else "approach"
        self._retreat_m = self.default_retreat_m if retreat_m is None else float(retreat_m)
        self._speed = float(np.clip(speed, 0.05, 1.0))
        self._escalate = False

        if self._attempt > ctx.max_local_retries:
            self._actions_taken.append("budget_exceeded_escalate")
            self._detail["max_local_retries"] = ctx.max_local_retries
            self._active = True
            self._stage = "escalate_hold"
            return None

        ctx.phase = "recover"
        self._active = True
        kind = event.kind

        if kind == "slip":
            self._stage = "slip_tighten"
            self._resume_phase = "carry"
            self._slip_target = None
            self._actions_taken.append("tighten_gripper")
        elif kind == "drop":
            ctx.attached_radius_m = 0.0
            ctx.active_grasp = None
            ctx.alternate_grasps = []
            ctx.active_trajectory = None
            ctx.q_goal = None
            self._stage = "drop_open"
            self._stage_ticks = self.open_ticks
            self._actions_taken.append("open_gripper")
        elif kind in ("obstruction", "stall"):
            self._queue = self._build_backoff_queue(obs, ctx)
            self._stage = "stall_backoff"
            self._actions_taken.append("backoff_trajectory")
        elif kind == "camera_bump":
            self._stage = "camera_recalibrate"
            self._actions_taken.append("recalibrate_camera")
        elif kind == "motor_fault":
            self._stage = "motor_reidentify"
            self._probes = None
            self._probe_q = None
            self._responses = []
            self._actions_taken.append("reidentify_wiring")
        else:
            self._stage = "escalate_hold"
            self._actions_taken.append(f"unhandled_{kind}_escalate")
        return None

    def _build_backoff_queue(
        self, obs: RobotObservation, ctx: SkillContext
    ) -> list[np.ndarray]:
        q_now = np.asarray(obs.q, dtype=np.float64).copy()
        if len(ctx.q_history) >= 2:
            tail = ctx.q_history[-min(len(ctx.q_history), self.backoff_steps + 1) : -1]
            rev = [wp.copy() for wp in reversed(tail) if wp.shape == q_now.shape]
            if rev:
                grip_idx = self._gripper_index(obs, ctx)
                if grip_idx is not None:
                    for wp in rev:
                        wp[grip_idx] = q_now[grip_idx]
                return rev
        # Fallback: small safe retraction on first two arm joints if no history exists.
        q_back = q_now.copy()
        arm_dof = self._arm_dof(obs, ctx)
        if arm_dof >= 2:
            q_back[1] -= min(0.12, self._retreat_m)
        return [q_back]

    def _build_retract_queue(
        self, obs: RobotObservation, ctx: SkillContext
    ) -> list[np.ndarray]:
        q_now = np.asarray(obs.q, dtype=np.float64).copy()
        open_w = self._open_aperture(ctx)
        arm_dof = self._arm_dof(obs, ctx)

        if ctx.planner is not None and ctx.morphology is not None and arm_dof == ctx.morphology.dof:
            q_arm = q_now[:arm_dof]
            t_cur = ctx.planner.forward_kinematics(q_arm)
            t_retreat = Transform(
                t_cur.p + np.array([0.0, 0.0, max(0.04, self._retreat_m)], dtype=np.float64),
                t_cur.R,
            )
            q_ret_arm, ik_ok, _ = ctx.planner.solve_ik(
                t_retreat,
                q_arm,
                esdf=ctx.esdf,
                min_clearance_m=ctx.min_clearance_m,
                attached_radius_m=0.0,
                position_only=True,
                seed=self._attempt,
            )
            if ik_ok:
                traj = ctx.planner.plan(
                    q_arm,
                    q_ret_arm,
                    esdf=ctx.esdf,
                    min_clearance_m=ctx.min_clearance_m,
                    attached_radius_m=0.0,
                    step_rad=max(0.10, 0.25 * self._speed),
                    seed=self._attempt,
                )
                if traj.success and len(traj.waypoints) > 1:
                    out: list[np.ndarray] = []
                    for wp in traj.waypoints[1:]:
                        full = q_now.copy()
                        full[:arm_dof] = wp
                        self._set_width(full, open_w, obs, ctx)
                        out.append(full)
                    return out

        # Fallback: retract along reversed history or safe joint lift with gripper open.
        queue = self._build_backoff_queue(obs, ctx)
        for wp in queue:
            self._set_width(wp, open_w, obs, ctx)
        return queue

    def _refresh_scene_and_esdf(self, obs: RobotObservation, ctx: SkillContext) -> None:
        fresh_scene = _call_perceiver(ctx.perceiver, obs, ctx)
        if fresh_scene is not None:
            ctx.scene = fresh_scene
            ctx.esdf = ESDFBuilder.build(
                fresh_scene.obstacle_points,
                table_z_m=fresh_scene.table_z_m,
            )
            self._actions_taken.append("rebuild_esdf_from_scene")
            return
        pts = _extract_depth_points(obs)
        if len(pts) > 0:
            table_z = ctx.scene.table_z_m if ctx.scene is not None else None
            ctx.esdf = ESDFBuilder.build(pts, table_z_m=table_z)
            self._actions_taken.append("rebuild_esdf_from_depth")

    def _relocalize_and_resynthesize(
        self, obs: RobotObservation, ctx: SkillContext
    ) -> tuple[bool, dict[str, Any]]:
        prev_obj: PerceivedObject | None = None
        if ctx.scene is not None and ctx.target_object_id:
            try:
                prev_obj = ctx.scene.by_id(ctx.target_object_id)
            except KeyError:
                prev_obj = None

        if ctx.perceiver is not None:
            ctx.scene = None
        self._refresh_scene_and_esdf(obs, ctx)
        info: dict[str, Any] = {}

        if ctx.perceiver is not None and ctx.scene is None:
            return False, {"reason": "scene_unavailable"}
        if ctx.scene is None or (
            ctx.perceiver is None
            and not ctx.scene.objects
            and ctx.scene.metadata.get("source") == "depth_fallback"
        ):
            # No object perceiver configured (e.g., lightweight HAL / depth-only mode): allow safe retry.
            info["relocalized"] = False
            info["mode"] = "kinematic_fallback"
            return True, info

        target_obj: PerceivedObject | None = None
        if ctx.target_object_id:
            try:
                target_obj = ctx.scene.by_id(ctx.target_object_id)
            except KeyError:
                target_obj = None
        if target_obj is None and ctx.scene.objects:
            if prev_obj is not None:
                target_obj = min(
                    ctx.scene.objects,
                    key=lambda o: float(np.linalg.norm(o.centroid - prev_obj.centroid)),
                )
            else:
                target_obj = ctx.scene.objects[0]

        if target_obj is None:
            info["reason"] = "object_not_found"
            return False, info

        info["relocalized_object_id"] = target_obj.object_id
        info["centroid"] = np.round(target_obj.centroid, 4).tolist()
        if prev_obj is not None:
            prev_h = max(prev_obj.height_m, 1e-4)
            new_h = target_obj.height_m
            toppled = abs(new_h - prev_h) / prev_h > 0.25
            info["toppled"] = bool(toppled)
        else:
            info["toppled"] = False
        self._actions_taken.append("relocalize_object")

        # Check reachability & synthesize fresh 6-DoF grasp if planner/synthesizer available.
        arm_dof = self._arm_dof(obs, ctx)
        q_arm = np.asarray(obs.q[:arm_dof], dtype=np.float64)
        grasps = _call_grasp_synthesizer(ctx.grasp_synthesizer, target_obj, ctx)
        if ctx.grasp_synthesizer is not None and not grasps:
            return False, {**info, "reason": "no_grasp_candidate"}
        if grasps:
            ctx.active_grasp = grasps[0]
            ctx.alternate_grasps = grasps[1:]
            self._actions_taken.append("resynthesize_grasp")

        if ctx.planner is not None and ctx.morphology is not None and arm_dof == ctx.morphology.dof:
            target_pose = (
                ctx.active_grasp.pregrasp_pose
                if ctx.active_grasp is not None
                else Transform(
                    target_obj.centroid + np.array([0.0, 0.0, 0.08], dtype=np.float64),
                    np.eye(3, dtype=np.float64),
                )
            )
            q_goal, ik_ok, _ = ctx.planner.solve_ik(
                target_pose,
                q_arm,
                esdf=ctx.esdf,
                min_clearance_m=ctx.min_clearance_m,
                position_only=ctx.active_grasp is None,
                seed=self._attempt * 13,
            )
            if not ik_ok:
                info["reason"] = "object_unreachable"
                return False, info
            traj = ctx.planner.plan(
                q_arm,
                q_goal,
                esdf=ctx.esdf,
                min_clearance_m=ctx.min_clearance_m,
                attached_radius_m=0.0,
                seed=self._attempt * 13,
            )
            if not traj.success:
                info["reason"] = "approach_replan_failed"
                return False, info
            ctx.q_goal = q_goal
            ctx.active_trajectory = traj
            ctx.trajectory_cursor = 0
            self._actions_taken.append("replan_approach")
        return True, info

    def _replan_after_stall(
        self, obs: RobotObservation, ctx: SkillContext
    ) -> tuple[bool, dict[str, Any]]:
        self._refresh_scene_and_esdf(obs, ctx)
        new_clearance = min(self.max_clearance_m, ctx.min_clearance_m + self.clearance_bump_m)
        ctx.min_clearance_m = new_clearance
        info: dict[str, Any] = {"min_clearance_m": round(new_clearance, 4)}

        if ctx.planner is None or ctx.morphology is None:
            self._actions_taken.append("increase_clearance_margin")
            return True, info

        arm_dof = ctx.morphology.dof
        q_arm = np.asarray(obs.q[:arm_dof], dtype=np.float64)
        goals_to_try: list[tuple[str, np.ndarray]] = []
        if ctx.q_goal is not None and len(ctx.q_goal) == arm_dof:
            goals_to_try.append(("original_goal", ctx.q_goal))
        for alt_idx, alt_grasp in enumerate(ctx.alternate_grasps):
            q_alt, ok_alt, _ = ctx.planner.solve_ik(
                alt_grasp.pregrasp_pose,
                q_arm,
                esdf=ctx.esdf,
                min_clearance_m=new_clearance,
                attached_radius_m=ctx.attached_radius_m,
                seed=self._attempt * 23 + alt_idx,
            )
            if ok_alt:
                goals_to_try.append((f"alternate_grasp_{alt_idx}", q_alt))

        if not goals_to_try:
            self._actions_taken.append("rebuilt_esdf_no_goal")
            return True, info

        for label, goal_q in goals_to_try:
            traj = ctx.planner.plan(
                q_arm,
                goal_q,
                esdf=ctx.esdf,
                min_clearance_m=new_clearance,
                attached_radius_m=ctx.attached_radius_m,
                seed=self._attempt * 29 + 1,
            )
            if traj.success:
                ctx.q_goal = goal_q
                ctx.active_trajectory = traj
                ctx.trajectory_cursor = 0
                if label.startswith("alternate_grasp_"):
                    idx = int(label.split("_")[-1])
                    ctx.active_grasp = ctx.alternate_grasps[idx]
                    self._actions_taken.append("shift_alternate_grasp")
                self._actions_taken.append("replan_collision_free")
                info["replan_target"] = label
                info["waypoints"] = int(len(traj.waypoints))
                return True, info

        info["reason"] = "replan_blocked"
        return False, info

    def _recalibrate(self, obs: RobotObservation, ctx: SkillContext) -> tuple[bool, dict[str, Any]]:
        # Direct calibration uses synchronized post-bump depth_frames and q_samples
        # supplied by the sensor loop, never extra HAL ticks from a worker.
        fixed = getattr(ctx.camera_calibrator, "calibrate_fixed_depth", None)
        views = ctx.metadata.get("fixed_calibration_views")
        if views is not None:
            if not views or not callable(fixed) or ctx.morphology is None:
                return False, {"reason": "fixed_calibration_samples_required"}
            # Treat a multi-camera fit as one transaction. Never fuse a corrected
            # view with a stale one while the second registration is pending.
            fits = {name: fixed(morphology=ctx.morphology, **samples)
                    for name, samples in views.items()}
            if any(fit is None for fit in fits.values()):
                return False, {"reason": "incomplete_camera_calibration"}
            cameras = tuple(
                replace(cam, intrinsics=fits[cam.name].intrinsics,
                        extrinsics=fits[cam.name].extrinsics)
                if cam.name in fits else cam for cam in obs.cameras
            )
            self._refresh_scene_and_esdf(replace(obs, cameras=cameras), ctx)
            ctx.metadata["camera_calibrations"] = fits
            return True, {"recalibrated": True, "camera_names": list(fits)}
        if callable(fixed):
            samples = ctx.metadata.get("fixed_calibration_samples")
            if samples is None or ctx.morphology is None:
                return False, {"reason": "fixed_calibration_samples_required"}
            calibration = fixed(morphology=ctx.morphology, **samples)
        else:
            calibration = _call_camera_calibrator(ctx.camera_calibrator, obs, ctx)
        if calibration is None:
            return False, {"reason": "camera_calibrator_unavailable"}
        ctx.metadata["camera_calibration"] = calibration
        # Reproject the current observation with the new calibration before
        # updating the monitor's plane reference.
        if obs.cameras:
            name = ctx.metadata.get("camera_name")
            matches = [
                cam for cam in obs.cameras
                if cam.frame == calibration.frame and (name is None or cam.name == name)
            ]
            if len(matches) > 1:
                return False, {"reason": "camera_name_required"}
            cameras = tuple(
                replace(cam, intrinsics=calibration.intrinsics, extrinsics=calibration.extrinsics)
                if matches and cam is matches[0] else cam
                for cam in obs.cameras
            )
            obs = replace(obs, cameras=cameras)
        self._refresh_scene_and_esdf(obs, ctx)
        return True, {"recalibrated": True}

    def _submit(self, fn: Any, obs: RobotObservation, ctx: SkillContext) -> None:
        # Plan against a fixed observation. Publish results only at a tick boundary.
        self._work_ctx = replace(ctx, metadata=dict(ctx.metadata), q_history=list(ctx.q_history))
        self._pending = _WORKERS.submit(fn, obs, self._work_ctx)

    def _complete(
        self, obs: RobotObservation, ctx: SkillContext, ok: bool, **info: Any
    ) -> ControlOutput:
        self._detail.update(info)
        if ok:
            if ctx.monitor is not None:
                ctx.monitor.acknowledge(self._event.kind)
            ctx.phase = "approach" if self._event.kind == "drop" else self._resume_phase
        self._finish(obs, ctx, outcome="recovered" if ok else "escalated", escalate=not ok)
        return ControlOutput(obs.q.copy(), done=True)

    def _poll(self, obs: RobotObservation, ctx: SkillContext) -> ControlOutput:
        if not self._pending.done():
            return ControlOutput(obs.q.copy())

        try:
            result = self._pending.result()
        except Exception as exc:
            return self._complete(obs, ctx, False, reason=f"{self._stage}_failed", error=str(exc))
        self._pending = None
        work = self._work_ctx
        self._work_ctx = None
        if self._stage == "drop_open":
            self._queue = result
            self._stage = "drop_retract"
            return self._next_waypoint(obs)
        if self._stage == "motor_reidentify":
            if result is None:
                return self._complete(obs, ctx, False, reason="wiring_watcher_unavailable")
            if self._probes is not None:
                watcher = ctx.wiring_watcher or ctx.monitor.wiring_watcher
                if np.any(result.gains <= 0.0) or result.residual > watcher.error_threshold:
                    return self._complete(obs, ctx, False, reason="unreliable_actuator_map")
                if watcher is ctx.wiring_watcher:
                    watcher.reset(result)
            ctx.metadata["actuator_map"] = result
            if ctx.monitor is not None and ctx.monitor.wiring_watcher is not None:
                if ctx.monitor.wiring_watcher is not ctx.wiring_watcher:
                    ctx.monitor.wiring_watcher.reset(result)
            return self._complete(obs, ctx, True, reidentified=True)

        ok, info = result
        if work is not None:
            ctx.scene, ctx.esdf = work.scene, work.esdf
            ctx.min_clearance_m = work.min_clearance_m
            if ok and self._stage == "camera_recalibrate":
                key = ("camera_calibrations" if "camera_names" in info else "camera_calibration")
                ctx.metadata[key] = work.metadata[key]
                if ctx.monitor is not None and ctx.scene is not None:
                    ctx.monitor.set_table_baseline(ctx.scene.table_normal, ctx.scene.table_z_m)
            elif ok:
                ctx.active_grasp, ctx.alternate_grasps = work.active_grasp, work.alternate_grasps
                ctx.q_goal = work.q_goal
                ctx.active_trajectory = work.active_trajectory
                ctx.trajectory_cursor = work.trajectory_cursor
        return self._complete(obs, ctx, ok, **info)

    def _next_waypoint(self, obs: RobotObservation) -> ControlOutput:
        cmd = self._queue.pop(0) if self._queue else obs.q.copy()
        if not self._queue:
            self._stage = "drop_resense" if self._stage == "drop_retract" else "stall_replan"
        return ControlOutput(cmd)

    def _motor_step(self, obs: RobotObservation, ctx: SkillContext) -> ControlOutput:
        from rua.calibration import OnlineActuatorCalibrator, OnlineWiringWatcher

        watcher = ctx.wiring_watcher
        if watcher is None and ctx.monitor is not None:
            watcher = ctx.monitor.wiring_watcher
        if watcher is None:
            return self._complete(obs, ctx, False, reason="wiring_watcher_unavailable")
        if not isinstance(watcher, OnlineWiringWatcher):
            self._pending = _WORKERS.submit(_call_wiring_watcher, watcher, obs, ctx)
            return ControlOutput(obs.q.copy())

        # The normal control loop is the sole HAL writer, including identification.
        n = len(watcher.actuator_map.permutation)
        if n > len(obs.q):
            return self._complete(obs, ctx, False, reason="actuator_count_mismatch")
        if self._probes is None:
            self._probes = OnlineActuatorCalibrator.generate_probes(
                n, amplitude=watcher.probe_amp, n_probes=watcher.reid_probes
            )
        if self._probe_q is not None:
            self._responses.append(obs.q[:n] - self._probe_q)
        index = len(self._responses)
        if index == len(self._probes):
            self._detail["probe_count"] = index
            self._pending = _WORKERS.submit(
                OnlineActuatorCalibrator.identify_from_responses,
                self._probes, np.asarray(self._responses), max_lag=1,
            )
            return ControlOutput(obs.q.copy())

        self._probe_q = obs.q[:n].copy()
        delta = np.zeros_like(obs.q)
        delta[:n] = self._probes[index]
        if ctx.hal is not None and "joint_delta" in ctx.hal.capabilities.action_modes:
            return ControlOutput(delta, mode="joint_delta")
        return ControlOutput(obs.q + delta)

    def step(self, obs: RobotObservation, ctx: SkillContext) -> ControlOutput:
        """Issue one command, holding position while background computation is pending."""
        if not self._active:
            return ControlOutput(obs.q.copy(), done=True)
        self._recovery_steps += 1
        if self._pending is not None:
            return self._poll(obs, ctx)

        cmd = obs.q.copy()
        grip_idx = self._gripper_index(obs, ctx)
        if self._stage == "slip_tighten":
            if grip_idx is None and (obs.gripper_width_m is None or not obs.gripper_width_m.size):
                return self._complete(obs, ctx, False, reason="no_gripper_channel")
            minimum = ctx.morphology.hand.min_aperture_m if ctx.morphology else 0.0
            if ctx.monitor is not None:
                minimum = ctx.monitor.config.min_aperture_m
            width = float(obs.q[grip_idx] if grip_idx is not None else obs.gripper_width_m[0])
            if self._slip_target is None:
                self._slip_target = max(minimum, width - self.slip_tighten_m)
                if not self._set_width(cmd, self._slip_target, obs, ctx):
                    return self._complete(obs, ctx, False, reason="no_gripper_channel")
                return ControlOutput(cmd)
            if width <= minimum or width > self._slip_target + self.slip_tighten_m + 0.001:
                return self._complete(obs, ctx, False, reason="grip_unstable")
            return self._complete(obs, ctx, True, width_m=width)

        if self._stage == "drop_open":
            self._set_width(cmd, self._open_aperture(ctx), obs, ctx)
            self._stage_ticks -= 1
            if self._stage_ticks == 0:
                self._actions_taken.append("retract_corridor")
                if ctx.planner is not None and ctx.morphology is not None:
                    self._submit(self._build_retract_queue, obs, ctx)
                else:
                    self._queue = self._build_retract_queue(obs, ctx)
                    self._stage = "drop_retract"
            return ControlOutput(cmd)

        if self._stage in ("drop_retract", "stall_backoff"):
            return self._next_waypoint(obs)

        if self._stage == "drop_resense":
            if ctx.perceiver is None and ctx.planner is None and ctx.grasp_synthesizer is None:
                # A lightweight runtime delegates re-sensing and grasp to the next primitive.
                return self._complete(obs, ctx, True, relocalized=False, mode="kinematic_fallback")
            self._submit(self._relocalize_and_resynthesize, obs, ctx)
        elif self._stage == "stall_replan":
            self._submit(self._replan_after_stall, obs, ctx)
        elif self._stage == "camera_recalibrate":
            self._submit(self._recalibrate, obs, ctx)
        elif self._stage == "motor_reidentify":
            return self._motor_step(obs, ctx)
        else:
            return self._complete(obs, ctx, False)
        return ControlOutput(cmd)
