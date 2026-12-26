"""Agent-composable manipulation MicroPolicy primitives backed by a live runtime."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

import numpy as np

from rua.grasp.grasp_synth import extract_env_points
from rua.grasp.place_synth import PlaceSynthesizer
from rua.hal.contract import RobotHAL, RobotObservation
from rua.morphology.kinematics import KinematicChain
from rua.planning.esdf import ESDFBuilder
from rua.planning.planner import MotionPlanner
from rua.recovery.engine import (
    RecoveryStrategy,
    SkillContext,
    _call_camera_calibrator,
    _call_grasp_synthesizer,
    _call_perceiver,
    _call_wiring_watcher,
    _extract_depth_points,
)
from rua.recovery.monitor import DisturbanceMonitor
from rua.types import (
    DisturbanceEvent,
    GraspCandidate,
    HandSpec,
    PerceivedObject,
    PlaceCandidate,
    RobotMorphology,
    SceneSnapshot,
    Transform,
    rodrigues,
    rot_to_rotvec,
)
from .base import ControlOutput, PrimitiveRegistry, PrimitiveSpec
from .joints import Grip, Hold, MoveJoint

_PLACE_MODES = ("upright", "stack", "pack", "insert", "support")
_RECOVERY_STRATEGIES = {
    0: "auto",
    1: "drop",
    2: "stall",
    3: "camera_bump",
    4: "motor_fault",
}


def tcp_hand(morphology: RobotMorphology, chain: KinematicChain) -> HandSpec:
    """Express the last arm link's jaw axes in the tool frame targeted by IK."""
    tcp, links = chain.forward_kinematics(np.zeros(morphology.dof))
    to_tcp = tcp.R.T @ links[-1].R if links else np.eye(3)
    return replace(
        morphology.hand,
        closing_axis=to_tcp @ morphology.hand.closing_axis,
        approach_axis=to_tcp @ morphology.hand.approach_axis,
    )


def _rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    rx = rodrigues(np.array([1.0, 0.0, 0.0]), float(roll))
    ry = rodrigues(np.array([0.0, 1.0, 0.0]), float(pitch))
    rz = rodrigues(np.array([0.0, 0.0, 1.0]), float(yaw))
    return rz @ ry @ rx


def _interpolate_joint_path(
    q_start: np.ndarray, q_goal: np.ndarray, *, max_step: float
) -> list[np.ndarray]:
    dist = float(np.linalg.norm(q_goal - q_start))
    steps = max(1, int(math.ceil(dist / max(max_step, 0.02))))
    return [
        q_start + (k / steps) * (q_goal - q_start) for k in range(1, steps + 1)
    ]


def _default_grasp_from_object(
    obj: PerceivedObject,
    *,
    approach_tilt_deg: float,
    squeeze_m: float,
    max_aperture_m: float,
    min_aperture_m: float,
) -> GraspCandidate:
    tilt = math.radians(float(approach_tilt_deg))
    # Default top-down approach (z pointing -world_z) tilted around y by approach_tilt_deg.
    R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    R = rodrigues(np.array([0.0, 1.0, 0.0]), tilt) @ R_top
    approach_dir = R[:, 2]
    pose = Transform(obj.centroid.copy(), R)
    pregrasp = Transform(obj.centroid - 0.08 * approach_dir, R)
    obj_width = float(np.min(obj.obb_extents[:2])) if obj.obb_extents.size >= 2 else 0.04
    open_w = float(np.clip(obj_width + 0.025, min_aperture_m, max_aperture_m))
    close_w = float(np.clip(obj_width - squeeze_m, min_aperture_m, open_w))
    return GraspCandidate(
        pose=pose,
        pregrasp_pose=pregrasp,
        width_m=open_w,
        close_width_m=close_w,
        score=0.75,
        antipodal_score=0.75,
        clearance_score=0.75,
        com_score=0.75,
        strategy="top_pinch" if approach_tilt_deg < 15.0 else "antipodal_6dof",
        object_id=obj.object_id,
    )


def _default_place_from_target(
    target_pos: np.ndarray,
    *,
    mode_name: str,
    clearance_m: float,
    retreat_m: float,
    support_z_m: float,
) -> PlaceCandidate:
    R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    place_p = target_pos.copy()
    place_p[2] = max(place_p[2], support_z_m + max(clearance_m, 0.005))
    pre_p = place_p + np.array([0.0, 0.0, max(0.06, clearance_m + 0.05)], dtype=np.float64)
    ret_p = place_p + np.array([0.0, 0.0, max(0.04, retreat_m)], dtype=np.float64)
    tf_place = Transform(place_p, R_top)
    return PlaceCandidate(
        object_pose=tf_place,
        tcp_pose=tf_place,
        preplace_pose=Transform(pre_p, R_top),
        retreat_pose=Transform(ret_p, R_top),
        mode=mode_name,
        score=0.75,
        clearance_m=float(clearance_m),
        support_z_m=float(support_z_m),
    )


class ManipulationRuntime:
    """Injectable zero-privilege coordinator shared across manipulation MicroPolicies."""

    def __init__(
        self,
        *,
        context: SkillContext | None = None,
        morphology: RobotMorphology | None = None,
        planner: MotionPlanner | None = None,
        perceiver: Any = None,
        grasp_synthesizer: Any = None,
        place_synthesizer: Any = None,
        camera_calibrator: Any = None,
        wiring_watcher: Any = None,
        monitor: DisturbanceMonitor | None = None,
        recovery: RecoveryStrategy | None = None,
        min_clearance_m: float = 0.008,
    ) -> None:
        if context is not None:
            self.ctx = context
        else:
            resolved_planner = planner
            if resolved_planner is None and morphology is not None:
                resolved_planner = MotionPlanner(morphology)
            self.ctx = SkillContext(
                morphology=morphology,
                planner=resolved_planner,
                perceiver=perceiver,
                grasp_synthesizer=grasp_synthesizer,
                place_synthesizer=place_synthesizer,
                camera_calibrator=camera_calibrator,
                wiring_watcher=wiring_watcher,
                monitor=DisturbanceMonitor() if monitor is None else monitor,
                min_clearance_m=min_clearance_m,
            )
        self.recovery = RecoveryStrategy() if recovery is None else recovery
        self.last_event: DisturbanceEvent | None = None
        self.history: list[dict[str, Any]] = []
        self._chain = None
        self._tcp_hand = None
        if self.ctx.morphology is not None:
            self._chain = KinematicChain(self.ctx.morphology)
            self._tcp_hand = tcp_hand(self.ctx.morphology, self._chain)
            if self.ctx.planner is None:
                self.ctx.planner = MotionPlanner(self.ctx.morphology)

    def record_event(self, event: DisturbanceEvent) -> None:
        self.last_event = event

    def _gripper_index(self, hal: RobotHAL) -> int | None:
        return hal.capabilities.gripper_width_index

    def _arm_dof(self, hal: RobotHAL) -> int:
        if self.ctx.morphology is not None:
            return self.ctx.morphology.dof
        grip_idx = hal.capabilities.gripper_width_index
        if grip_idx is not None and grip_idx == hal.capabilities.dof - 1:
            return hal.capabilities.dof - 1
        return hal.capabilities.dof

    def _aperture_bounds(self) -> tuple[float, float]:
        if self.ctx.morphology is not None:
            return (
                float(self.ctx.morphology.hand.min_aperture_m),
                float(self.ctx.morphology.hand.max_aperture_m),
            )
        return (0.0, 0.08)

    def _pack_arm_waypoints(
        self,
        q_template: np.ndarray,
        arm_waypoints: list[np.ndarray],
        *,
        arm_dof: int,
        grip_idx: int | None,
        grip_width: float | None = None,
    ) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for wp in arm_waypoints:
            full = q_template.copy()
            full[:arm_dof] = wp
            if grip_width is not None:
                self._command_grip(full, grip_idx, grip_width)
            out.append(full)
        return out

    def _command_grip(self, cmd: np.ndarray, index: int | None, width: float) -> None:
        if index is not None:
            cmd[index] = width
        elif self._tcp_hand is not None:
            hand = self._tcp_hand
            for idx, value in zip(hand.hand_joint_indices, hand.command_for_width(width)):
                if 0 <= idx < len(cmd):
                    cmd[idx] = value

    def sense(
        self,
        obs: RobotObservation,
        hal: RobotHAL,
        *,
        mode: int,
        voxel_mm: float,
    ) -> SceneSnapshot | None:
        self.ctx.hal = hal
        self.ctx.record_q(obs.q)
        voxel_size = float(voxel_mm) * 1e-3
        fresh = _call_perceiver(self.ctx.perceiver, obs, self.ctx)
        if fresh is not None:
            self.ctx.scene = fresh
            if mode in (0, 1):
                self.ctx.esdf = ESDFBuilder.build(
                    np.vstack([fresh.obstacle_points, *(o.points for o in fresh.objects)]),
                    table_z_m=fresh.table_z_m,
                    voxel_size=voxel_size,
                )
            if self.ctx.monitor is not None:
                ev = self.ctx.monitor.check_camera_bump(
                    fresh.table_normal,
                    fresh.table_z_m,
                    timestamp_ns=obs.timestamp_ns,
                )
                if ev is not None:
                    self.last_event = ev
        else:
            pts = _extract_depth_points(obs)
            if len(pts) > 0:
                table_z = float(np.percentile(pts[:, 2], 15))
                obstacle_pts = pts[pts[:, 2] > table_z + 0.015]
                self.ctx.esdf = ESDFBuilder.build(
                    obstacle_pts, table_z_m=table_z, voxel_size=voxel_size
                )
                self.ctx.scene = SceneSnapshot(
                    timestamp_ns=obs.timestamp_ns,
                    table_z_m=table_z,
                    table_normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
                    objects=self.ctx.scene.objects if self.ctx.scene is not None else (),
                    obstacle_points=obstacle_pts,
                    all_scene_points=pts,
                    metadata={"source": "depth_fallback"},
                )
        self.history.append({"op": "sense", "mode": mode, "voxel_mm": voxel_mm})
        return self.ctx.scene

    def calibrate(
        self,
        obs: RobotObservation,
        hal: RobotHAL,
        *,
        target_mode: int,
    ) -> dict[str, Any]:
        self.ctx.hal = hal
        self.ctx.record_q(obs.q)
        result: dict[str, Any] = {"target_mode": target_mode}
        if target_mode in (0, 1):
            amap = _call_wiring_watcher(self.ctx.wiring_watcher, obs, self.ctx)
            if amap is not None:
                self.ctx.metadata["actuator_map"] = amap
                result["actuators"] = "calibrated"
        if target_mode in (0, 2):
            calib = _call_camera_calibrator(self.ctx.camera_calibrator, obs, self.ctx)
            if calib is not None:
                self.ctx.metadata["camera_calibration"] = calib
                result["camera"] = "calibrated"
        self.history.append({"op": "calibrate", **result})
        return result

    def plan_pose_move(
        self,
        obs: RobotObservation,
        hal: RobotHAL,
        *,
        pose: Transform,
        clearance_m: float,
        speed: float,
        safe: bool,
    ) -> list[np.ndarray]:
        self.ctx.hal = hal
        q_now = np.asarray(obs.q, dtype=np.float64).copy()
        arm_dof = self._arm_dof(hal)
        grip_idx = self._gripper_index(hal)
        step_rad = max(0.06, 0.28 * float(speed))

        if self.ctx.morphology is not None:
            q_arm = q_now[:arm_dof]
            q_goal = self._solve(pose, q_arm)
            if q_goal is None:
                raise RuntimeError("unreachable_pose")
            if safe:
                arm_wps = self._transit(
                    q_arm, q_goal, step_rad, self.ctx.attached_radius_m, clearance_m=clearance_m
                )
                if arm_wps is None:
                    raise RuntimeError("no_safe_pose_path")
            else:
                arm_wps = _interpolate_joint_path(q_arm, q_goal, max_step=step_rad)
            self.ctx.q_goal = q_goal
            return self._pack_arm_waypoints(
                q_now, arm_wps, arm_dof=arm_dof, grip_idx=grip_idx
            )

        # Lightweight fallback when running without full morphology (e.g., DummyTableHAL).
        q_target = q_now.copy()
        if arm_dof >= 1:
            q_target[0] = float(np.clip(pose.p[0] * 1.2, -1.5, 1.5))
        if arm_dof >= 2:
            q_target[1] = float(np.clip(pose.p[1] * 1.2, -1.5, 1.5))
        if arm_dof >= 3:
            q_target[2] = float(np.clip(pose.p[2] - 0.25, -1.2, 1.2))
        return _interpolate_joint_path(q_now, q_target, max_step=step_rad)

    def _resolve_object(self, object_id: str) -> PerceivedObject | None:
        if self.ctx.scene is None:
            return None
        try:
            return self.ctx.scene.by_id(object_id)
        except KeyError:
            for obj in self.ctx.scene.objects:
                if obj.label == object_id:
                    return obj
        return None

    def _solve(self, pose: Transform, seed: np.ndarray) -> np.ndarray | None:
        q, pos_err, rot_err, ok = self._chain.inverse_kinematics(
            pose, seed, pos_tol=0.0015, rot_tol=0.04, max_iters=90,
            rot_weight=0.30, damping=0.02, restarts=4,
        )
        return q if ok or (pos_err < 0.005 and rot_err < 0.08) else None

    def _transit(
        self, start: np.ndarray, goal: np.ndarray, step: float, radius: float = 0.0,
        *, clearance_m: float | None = None,
    ) -> list[np.ndarray] | None:
        """Plan the free-space portion with the payload and all remaining obstacles."""
        planner = self.ctx.planner
        endpoint = min(
            planner.state_clearance(q, esdf=self.ctx.esdf, attached_radius_m=radius)
            for q in (start, goal)
        )
        if endpoint < 0:
            return None
        margin = self.ctx.min_clearance_m if clearance_m is None else clearance_m
        traj = planner.plan(
            start, goal, esdf=self.ctx.esdf, attached_radius_m=radius,
            min_clearance_m=max(0.0, min(margin, endpoint - 1e-6)),
            step_rad=step,
        )
        if not traj.success:
            return None
        self.ctx.active_trajectory = traj
        path = []
        for a, b in zip(traj.waypoints, traj.waypoints[1:]):
            path.extend(_interpolate_joint_path(a, b, max_step=step))
        return path + [goal] * 4

    def _contact_path(
        self, q: np.ndarray, start: Transform, end: Transform, step: float
    ) -> list[np.ndarray] | None:
        """Track the synthesizer's straight contact sweep, including its final pose."""
        delta = rot_to_rotvec(end.R @ start.R.T)
        angle = float(np.linalg.norm(delta))
        steps = max(2, math.ceil(np.linalg.norm(end.p - start.p) / 0.015),
                    math.ceil(angle / 0.1))
        path = []
        for k in range(1, steps + 1):
            t = k / steps
            rot = rodrigues(delta / angle, t * angle) @ start.R if angle > 1e-8 else start.R
            next_q = self._solve(Transform(start.p + t * (end.p - start.p), rot), q)
            if next_q is None:
                return None
            path.extend(_interpolate_joint_path(q, next_q, max_step=step))
            q = next_q
        return path + [q] * 5

    def _jaw_orientations(self, candidate: GraspCandidate, q: np.ndarray):
        hand = self._tcp_hand
        if hand.kind != "parallel_jaw":
            return (candidate,)
        # For symmetric jaws exchange the fingers to avoid a needless wrist flip.
        turn = rodrigues(hand.approach_axis, math.pi)
        reverse = replace(
            candidate,
            pose=Transform(candidate.pose.p, candidate.pose.R @ turn),
            pregrasp_pose=Transform(candidate.pregrasp_pose.p, candidate.pregrasp_pose.R @ turn),
        )
        wrist = self._chain.forward_kinematics(q)[0].R
        return sorted((candidate, reverse), key=lambda g: -np.trace(wrist.T @ g.pose.R))

    def plan_grasp_sequence(
        self,
        obs: RobotObservation,
        hal: RobotHAL,
        *,
        object_id: str,
        approach_tilt_deg: float,
        squeeze_m: float,
        lift_m: float,
        speed: float,
        retries: int,
    ) -> dict[str, Any]:
        self.ctx.hal = hal
        self.ctx.target_object_id = object_id
        q_now = np.asarray(obs.q, dtype=np.float64).copy()
        arm_dof = self._arm_dof(hal)
        grip_idx = self._gripper_index(hal)
        min_ap, max_ap = self._aperture_bounds()
        step_rad = max(0.06, 0.28 * float(speed))

        obj = self._resolve_object(object_id)
        if self.ctx.morphology is not None:
            if obj is None:
                raise RuntimeError("unresolved_grasp_object")
            scene = self.ctx.scene
            self.ctx.target_object_id = obj.object_id
            # Reuse this exact observation for both grasp synthesis and transit.
            voxel = self.ctx.esdf.voxel_size if self.ctx.esdf is not None else 0.015
            self.ctx.esdf = ESDFBuilder.build(
                extract_env_points(obj, scene), table_z_m=scene.table_z_m, voxel_size=voxel,
            )
            # The synthesizer needs TCP axes, while the planner still uses the
            # original link-frame morphology. Keep those two conventions local.
            synth_ctx = replace(
                self.ctx, morphology=replace(self.ctx.morphology, hand=self._tcp_hand)
            )
            cands = _call_grasp_synthesizer(self.ctx.grasp_synthesizer, obj, synth_ctx)
            if self.ctx.grasp_synthesizer is None:
                cands = [_default_grasp_from_object(
                    obj, approach_tilt_deg=approach_tilt_deg, squeeze_m=0.0,
                    max_aperture_m=max_ap, min_aperture_m=min_ap,
                )]
            previous = self.ctx.active_grasp
            if previous is not None and previous.object_id == obj.object_id:
                # Keep a replan from turning the wrist 90 degrees when depth
                # noise swaps the ranking of near-identical grasp scores.
                axis = self._tcp_hand.closing_axis
                before = previous.pose.R @ axis
                cands = sorted(
                    cands, key=lambda g: g.score + 0.01 * abs(before @ (g.pose.R @ axis)),
                    reverse=True,
                )
            q_arm = q_now[:arm_dof]
            lo, hi = (np.percentile(obj.points, [5, 95], axis=0) if len(obj.points)
                      else (obj.bbox_min.copy(), obj.bbox_max))
            lo[2] = min(lo[2], scene.table_z_m)
            for index, candidate in enumerate(cands):
                for grasp in self._jaw_orientations(candidate, q_arm):
                    q_contact = self._solve(grasp.pose, q_arm)
                    if q_contact is None:
                        continue
                    q_pre = self._solve(grasp.pregrasp_pose, q_contact)
                    if q_pre is None:
                        continue
                    down = self._contact_path(q_pre, grasp.pregrasp_pose, grasp.pose, step_rad)
                    if down is None:
                        continue
                    lift = Transform(grasp.pose.p + [0, 0, lift_m], grasp.pose.R)
                    up = self._contact_path(down[-1], grasp.pose, lift, step_rad * 0.6)
                    if up is None:
                        continue
                    approach = self._transit(q_arm, q_pre, step_rad)
                    if approach is None:
                        continue
                    # Squeeze is additional jaw travel beyond the synthesized
                    # closure. Maintain that same setpoint throughout transport.
                    close_w = float(np.clip(grasp.close_width_m - squeeze_m, min_ap, grasp.width_m))
                    self.ctx.active_grasp = replace(grasp, close_width_m=close_w)
                    self.ctx.alternate_grasps = cands[:index] + cands[index + 1:]
                    extent = np.maximum(abs(lo - grasp.pose.p), abs(hi - grasp.pose.p))
                    return {
                        "approach": self._pack_arm_waypoints(
                            q_now, approach + down, arm_dof=arm_dof, grip_idx=grip_idx,
                            grip_width=grasp.width_m,
                        ),
                        "close_width_m": close_w,
                        "open_width_m": grasp.width_m,
                        "lift": self._pack_arm_waypoints(
                            q_now, up, arm_dof=arm_dof, grip_idx=grip_idx, grip_width=close_w,
                        ),
                        "attached_radius_m": float(np.linalg.norm(extent)),
                        "retries": retries,
                    }
            raise RuntimeError("no_feasible_grasp_sequence")

        # Lightweight kinematic / DummyTableHAL fallback.
        seed_hash = sum((i + 1) * ord(ch) for i, ch in enumerate(object_id))
        q_pre = q_now.copy()
        if arm_dof >= 1:
            q_pre[0] = float(np.clip(((seed_hash % 7) - 3) * 0.12, -1.0, 1.0))
        if arm_dof >= 2:
            q_pre[1] = float(np.clip(0.20 + math.radians(approach_tilt_deg) * 0.15, -1.0, 1.0))
        open_w = min(max_ap, max(min_ap + 0.02, 0.06))
        close_w = float(np.clip(0.035 - squeeze_m, min_ap, open_w))
        if grip_idx is not None:
            q_pre[grip_idx] = open_w

        q_lift = q_pre.copy()
        if arm_dof >= 2:
            q_lift[1] = float(np.clip(q_pre[1] - min(0.35, lift_m * 1.5), -1.2, 1.2))
        if grip_idx is not None:
            q_lift[grip_idx] = close_w

        return {
            "approach": _interpolate_joint_path(q_now, q_pre, max_step=step_rad),
            "close_width_m": close_w,
            "open_width_m": open_w,
            "lift": _interpolate_joint_path(q_pre, q_lift, max_step=step_rad),
            "attached_radius_m": 0.03,
            "retries": retries,
        }

    def plan_place_sequence(
        self,
        obs: RobotObservation,
        hal: RobotHAL,
        *,
        target_id: str,
        mode_id: int,
        clearance_m: float,
        release_slow: bool,
        retreat_m: float,
        speed: float,
    ) -> dict[str, Any]:
        self.ctx.hal = hal
        self.ctx.target_place_id = target_id
        mode_name = _PLACE_MODES[int(np.clip(mode_id, 0, len(_PLACE_MODES) - 1))]
        q_now = np.asarray(obs.q, dtype=np.float64).copy()
        arm_dof = self._arm_dof(hal)
        grip_idx = self._gripper_index(hal)
        _, max_ap = self._aperture_bounds()
        step_rad = max(0.06, 0.28 * float(speed))
        held_w = float(q_now[grip_idx]) if grip_idx is not None else 0.02

        if self.ctx.morphology is not None:
            grasp = self.ctx.active_grasp
            if grasp is not None:
                held_w = grasp.close_width_m
            target_obj = self._resolve_object(target_id)
            synth = self.ctx.place_synthesizer
            scene = self.ctx.scene
            places = []
            if isinstance(synth, PlaceSynthesizer):
                obj = self._resolve_object(self.ctx.target_object_id)
                if grasp is not None and obj is not None and target_obj is not None:
                    places = synth.synthesize(
                        obj, grasp, scene, self._tcp_hand, mode=mode_name,
                        target_xy=target_obj.centroid[:2], target_object=target_obj,
                        release_clearance_m=clearance_m, retreat_dist_m=retreat_m,
                    )
            elif callable(getattr(synth, "synthesize", None)):
                result = synth.synthesize(
                    target_id=target_id, scene=scene, mode=mode_name, clearance_m=clearance_m,
                )
                places = [result] if isinstance(result, PlaceCandidate) else list(result or ())
            elif target_obj is not None:
                support_z = (float(target_obj.bbox_max[2]) if mode_name in ("stack", "support")
                             else scene.table_z_m)
                places = [_default_place_from_target(
                    target_obj.centroid, mode_name=mode_name, clearance_m=clearance_m,
                    retreat_m=retreat_m, support_z_m=support_z,
                )]
            q_arm = q_now[:arm_dof]
            for place in places:
                q_pre = self._solve(place.preplace_pose, q_arm)
                if q_pre is None:
                    continue
                down = self._contact_path(q_pre, place.preplace_pose, place.tcp_pose, step_rad * 0.6)
                if down is None:
                    continue
                retreat = self._contact_path(down[-1], place.tcp_pose, place.retreat_pose, step_rad)
                if retreat is None:
                    continue
                transport = self._transit(q_arm, q_pre, step_rad * 0.6, self.ctx.attached_radius_m)
                if transport is None:
                    continue
                self.ctx.active_place = place
                return {
                    "transport": self._pack_arm_waypoints(
                        q_now, transport + down, arm_dof=arm_dof, grip_idx=grip_idx, grip_width=held_w,
                    ),
                    "open_width_m": max_ap,
                    "release_ticks": 4 if release_slow else 1,
                    "retreat": self._pack_arm_waypoints(
                        q_now, retreat, arm_dof=arm_dof, grip_idx=grip_idx, grip_width=max_ap,
                    ),
                    "mode": mode_name,
                }
            raise RuntimeError("no_feasible_place_sequence")

        # Lightweight kinematic / DummyTableHAL fallback.
        seed_hash = sum((i + 1) * ord(ch) for i, ch in enumerate(target_id))
        q_place = q_now.copy()
        if arm_dof >= 1:
            q_place[0] = float(np.clip(-0.25 + (seed_hash % 5) * 0.12, -1.2, 1.2))
        if arm_dof >= 2:
            q_place[1] = float(np.clip(0.25 - clearance_m * 0.5, -1.0, 1.0))
        if grip_idx is not None:
            q_place[grip_idx] = held_w

        q_ret = q_place.copy()
        if arm_dof >= 2:
            q_ret[1] = float(np.clip(q_place[1] - min(0.35, retreat_m * 1.5), -1.2, 1.2))
        if grip_idx is not None:
            q_ret[grip_idx] = max_ap

        return {
            "transport": _interpolate_joint_path(q_now, q_place, max_step=step_rad),
            "open_width_m": max_ap,
            "release_ticks": 4 if release_slow else 1,
            "retreat": _interpolate_joint_path(q_place, q_ret, max_step=step_rad),
            "mode": mode_name,
        }

    def start_recovery(
        self,
        obs: RobotObservation,
        hal: RobotHAL,
        *,
        strategy_id: int,
        retreat_m: float,
        speed: float,
    ) -> RecoveryStrategy:
        self.ctx.hal = hal
        kind = _RECOVERY_STRATEGIES.get(int(strategy_id), "drop")
        if kind == "auto" and self.last_event is not None:
            event = self.last_event
        else:
            resolved_kind = "drop" if kind == "auto" else kind
            event = DisturbanceEvent(
                kind=resolved_kind,
                severity=0.8,
                step=len(self.history),
                timestamp_ns=obs.timestamp_ns,
                detail={"source": "recover_primitive", "strategy_id": int(strategy_id)},
            )
        self.recovery.start(event, obs, self.ctx, retreat_m=retreat_m, speed=speed)
        self.history.append(
            {
                "op": "recover",
                "event_kind": event.kind,
                "strategy_id": int(strategy_id),
                "retreat_m": retreat_m,
                "speed": speed,
            }
        )
        return self.recovery


def manipulation_registry(
    controller: ManipulationRuntime | SkillContext | None = None,
    *,
    include_base: bool = True,
) -> PrimitiveRegistry:
    """Build a fresh PrimitiveRegistry exposing RUA's tunable manipulation MicroPolicies."""
    if isinstance(controller, ManipulationRuntime):
        runtime = controller
    elif isinstance(controller, SkillContext):
        runtime = ManipulationRuntime(context=controller)
    elif controller is None:
        runtime = ManipulationRuntime()
    else:
        raise TypeError(
            "controller must be a ManipulationRuntime, SkillContext, or None"
        )

    registry = PrimitiveRegistry()
    if include_base:
        for base_policy in (Hold, MoveJoint, Grip):
            registry.register(base_policy)

    @registry.register
    class Sense:
        spec = PrimitiveSpec(
            "sense",
            "Refresh sensor-only 3D scene snapshot and occupancy ESDF.",
            {"mode": (0, 2, 0), "voxel_mm": (5.0, 50.0, 15.0)},
            required_caps=("joint_pos",),
            integer_params=("mode",),
        )

        def bind(self, hal: RobotHAL, params: dict[str, float]) -> None:
            self._hal = hal
            self._params = self.spec.validate(params, hal.capabilities)

        def step(self, obs: RobotObservation, context: dict[str, Any]) -> ControlOutput:
            runtime.sense(
                obs,
                self._hal,
                mode=int(self._params["mode"]),
                voxel_mm=float(self._params["voxel_mm"]),
            )
            return ControlOutput(np.asarray(obs.q, dtype=np.float64).copy(), done=True)

    @registry.register
    class Calibrate:
        spec = PrimitiveSpec(
            "calibrate",
            "Run online actuator wiring or markerless camera self-calibration.",
            {"target_mode": (0, 2, 0)},
            required_caps=("joint_pos",),
            integer_params=("target_mode",),
        )

        def bind(self, hal: RobotHAL, params: dict[str, float]) -> None:
            self._hal = hal
            self._params = self.spec.validate(params, hal.capabilities)

        def step(self, obs: RobotObservation, context: dict[str, Any]) -> ControlOutput:
            runtime.calibrate(
                obs, self._hal, target_mode=int(self._params["target_mode"])
            )
            return ControlOutput(np.asarray(obs.q, dtype=np.float64).copy(), done=True)

    @registry.register
    class MovePose:
        spec = PrimitiveSpec(
            "move_pose",
            "Plan and execute a 3D SE(3) end-effector motion with optional ESDF collision avoidance.",
            {
                "x": (-2.0, 2.0, 0.0),
                "y": (-2.0, 2.0, 0.0),
                "z": (-0.5, 2.0, 0.25),
                "roll": (-math.pi, math.pi, 0.0),
                "pitch": (-math.pi, math.pi, 0.0),
                "yaw": (-math.pi, math.pi, 0.0),
                "clearance_mm": (0.0, 100.0, 10.0),
                "speed": (0.05, 1.0, 0.5),
                "safe": (0, 1, 1),
            },
            required_caps=("joint_pos",),
            integer_params=("safe",),
        )

        def bind(self, hal: RobotHAL, params: dict[str, float]) -> None:
            self._hal = hal
            self._params = self.spec.validate(params, hal.capabilities)
            self._queue: list[np.ndarray] | None = None

        def step(self, obs: RobotObservation, context: dict[str, Any]) -> ControlOutput:
            runtime.ctx.record_q(obs.q)
            if self._queue is None:
                p = self._params
                pose = Transform(
                    np.array([p["x"], p["y"], p["z"]], dtype=np.float64),
                    _rpy_to_matrix(p["roll"], p["pitch"], p["yaw"]),
                )
                runtime.ctx.phase = "approach"
                self._queue = runtime.plan_pose_move(
                    obs,
                    self._hal,
                    pose=pose,
                    clearance_m=float(p["clearance_mm"]) * 1e-3,
                    speed=float(p["speed"]),
                    safe=bool(int(p["safe"])),
                )
                runtime.history.append(
                    {"op": "move_pose", "xyz": [p["x"], p["y"], p["z"]], "safe": int(p["safe"])}
                )
            if not self._queue:
                return ControlOutput(np.asarray(obs.q, dtype=np.float64).copy(), done=True)
            wp = self._queue.pop(0)
            return ControlOutput(wp, done=len(self._queue) == 0)

    @registry.register
    class Grasp:
        spec = PrimitiveSpec(
            "grasp",
            "Approach a 6-DoF grasp, add squeeze_mm to the synthesized closure, and lift.",
            {
                "approach_tilt_deg": (0.0, 90.0, 0.0),
                "squeeze_mm": (0.0, 25.0, 4.0),
                "lift_mm": (0.0, 400.0, 100.0),
                "speed": (0.05, 1.0, 0.5),
                "retries": (0, 5, 2),
            },
            required_caps=("joint_pos",),
            integer_params=("retries",),
            arguments=("object_id",),
        )

        def bind(self, hal: RobotHAL, params: dict[str, float]) -> None:
            self._hal = hal
            self._params = self.spec.validate(params, hal.capabilities)
            self._stage = "init"
            self._approach: list[np.ndarray] = []
            self._lift: list[np.ndarray] = []
            self._close_ticks = 0
            self._close_width = 0.02
            self._attached_radius = 0.03

        def step(self, obs: RobotObservation, context: dict[str, Any]) -> ControlOutput:
            runtime.ctx.record_q(obs.q)
            q_now = np.asarray(obs.q, dtype=np.float64).copy()
            grip_idx = self._hal.capabilities.gripper_width_index

            if self._stage == "init":
                object_id = str(context["symbols"]["object_id"])
                p = self._params
                plan = runtime.plan_grasp_sequence(
                    obs,
                    self._hal,
                    object_id=object_id,
                    approach_tilt_deg=float(p["approach_tilt_deg"]),
                    squeeze_m=float(p["squeeze_mm"]) * 1e-3,
                    lift_m=float(p["lift_mm"]) * 1e-3,
                    speed=float(p["speed"]),
                    retries=int(p["retries"]),
                )
                self._approach = list(plan["approach"])
                self._lift = list(plan["lift"])
                self._at_grasp = self._approach[-1] if self._approach else q_now
                self._close_width = float(plan["close_width_m"])
                self._attached_radius = float(plan["attached_radius_m"])
                self._close_ticks = 12
                self._stage = "approach"
                runtime.ctx.phase = "approach"
                runtime.history.append(
                    {
                        "op": "grasp",
                        "object_id": object_id,
                        "approach_tilt_deg": float(p["approach_tilt_deg"]),
                        "squeeze_mm": float(p["squeeze_mm"]),
                        "close_width_m": self._close_width,
                        "lift_mm": float(p["lift_mm"]),
                    }
                )

            if self._stage == "approach":
                if self._approach:
                    wp = self._approach.pop(0)
                    if not self._approach:
                        self._stage = "close"
                    return ControlOutput(wp, done=False)
                self._stage = "close"

            if self._stage == "close":
                cmd = self._at_grasp.copy()
                runtime._command_grip(cmd, grip_idx, self._close_width)
                self._close_ticks -= 1
                if self._close_ticks <= 0:
                    runtime.ctx.phase = "carry"
                    runtime.ctx.attached_radius_m = self._attached_radius
                    self._stage = "lift"
                return ControlOutput(cmd, done=False)

            if self._stage == "lift":
                if self._lift:
                    wp = self._lift.pop(0)
                    done = len(self._lift) == 0
                    return ControlOutput(wp, done=done)
                return ControlOutput(q_now, done=True)

            return ControlOutput(q_now, done=True)

    @registry.register
    class Place:
        spec = PrimitiveSpec(
            "place",
            "Transport carried object collision-free, lower, release, and retreat.",
            {
                "mode_id": (0, 4, 0),
                "clearance_mm": (0.0, 150.0, 15.0),
                "release_slow": (0, 1, 1),
                "retreat_mm": (0.0, 300.0, 80.0),
                "speed": (0.05, 1.0, 0.5),
            },
            required_caps=("joint_pos",),
            integer_params=("mode_id", "release_slow"),
            arguments=("target_id",),
        )

        def bind(self, hal: RobotHAL, params: dict[str, float]) -> None:
            self._hal = hal
            self._params = self.spec.validate(params, hal.capabilities)
            self._stage = "init"
            self._transport: list[np.ndarray] = []
            self._retreat: list[np.ndarray] = []
            self._release_total = 1
            self._release_done = 0
            self._release_start_w = 0.02
            self._open_w = 0.08

        def step(self, obs: RobotObservation, context: dict[str, Any]) -> ControlOutput:
            runtime.ctx.record_q(obs.q)
            q_now = np.asarray(obs.q, dtype=np.float64).copy()
            grip_idx = self._hal.capabilities.gripper_width_index

            if self._stage == "init":
                target_id = str(context["symbols"]["target_id"])
                p = self._params
                plan = runtime.plan_place_sequence(
                    obs,
                    self._hal,
                    target_id=target_id,
                    mode_id=int(p["mode_id"]),
                    clearance_m=float(p["clearance_mm"]) * 1e-3,
                    release_slow=bool(int(p["release_slow"])),
                    retreat_m=float(p["retreat_mm"]) * 1e-3,
                    speed=float(p["speed"]),
                )
                self._transport = list(plan["transport"])
                self._retreat = list(plan["retreat"])
                self._at_release = self._transport[-1] if self._transport else q_now
                self._open_w = float(plan["open_width_m"])
                self._release_total = max(1, int(plan["release_ticks"]))
                self._release_done = 0
                self._stage = "transport"
                runtime.ctx.phase = "place"
                place = runtime.ctx.active_place
                runtime.history.append({
                    "op": "place",
                    "target_id": target_id,
                    "mode": plan["mode"],
                    "clearance_mm": float(p["clearance_mm"]),
                    "release_tcp_m": place.tcp_pose.p.tolist() if place is not None else None,
                })

            if self._stage == "transport":
                if self._transport:
                    wp = self._transport.pop(0)
                    if not self._transport:
                        self._stage = "release"
                        self._release_start_w = (
                            float(wp[grip_idx]) if grip_idx is not None else
                            (runtime.ctx.active_grasp.close_width_m if runtime.ctx.active_grasp else 0.02)
                        )
                    return ControlOutput(wp, done=False)
                self._stage = "release"
                self._release_start_w = (
                    float(q_now[grip_idx]) if grip_idx is not None else 0.02
                )

            if self._stage == "release":
                self._release_done += 1
                frac = min(1.0, self._release_done / self._release_total)
                cmd = self._at_release.copy()
                width = self._release_start_w + frac * (self._open_w - self._release_start_w)
                runtime._command_grip(cmd, grip_idx, width)
                if self._release_done >= self._release_total + 7:
                    runtime.ctx.attached_radius_m = 0.0
                    self._stage = "retreat"
                return ControlOutput(cmd, done=False)

            if self._stage == "retreat":
                if self._retreat:
                    wp = self._retreat.pop(0)
                    done = len(self._retreat) == 0
                    if done:
                        runtime.ctx.phase = "idle"
                    return ControlOutput(wp, done=done)
                runtime.ctx.phase = "idle"
                return ControlOutput(q_now, done=True)

            return ControlOutput(q_now, done=True)

    @registry.register
    class Recover:
        spec = PrimitiveSpec(
            "recover",
            "Execute non-blocking zero-privilege local disturbance recovery.",
            {
                "strategy_id": (0, 4, 0),
                "retreat_mm": (0.0, 300.0, 80.0),
                "speed": (0.05, 1.0, 0.5),
            },
            required_caps=("joint_pos",),
            integer_params=("strategy_id",),
        )

        def bind(self, hal: RobotHAL, params: dict[str, float]) -> None:
            self._hal = hal
            self._params = self.spec.validate(params, hal.capabilities)
            self._started = False

        def step(self, obs: RobotObservation, context: dict[str, Any]) -> ControlOutput:
            if not self._started:
                self._started = True
                p = self._params
                runtime.start_recovery(
                    obs,
                    self._hal,
                    strategy_id=int(p["strategy_id"]),
                    retreat_m=float(p["retreat_mm"]) * 1e-3,
                    speed=float(p["speed"]),
                )
            return runtime.recovery.step(obs, runtime.ctx)

    return registry


__all__ = [
    "ManipulationRuntime",
    "manipulation_registry",
]
