"""Agent-composable manipulation MicroPolicy primitives backed by a live runtime."""

from __future__ import annotations

import math
from collections.abc import Iterator
from copy import copy
from dataclasses import replace
from typing import Any

import numpy as np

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
    ScrewAxisEstimate,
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
    steps = max(1, math.ceil(dist / max(max_step, 0.02)))
    return [
        q_start + (k / steps) * (q_goal - q_start) for k in range(1, steps + 1)
    ]


def _transit_margin(requested: float, start_clearance: float, goal_clearance: float) -> float:
    """Allow 0.1 mm of variation as the arm leaves a closely spaced posture."""
    return max(0.0, min(requested, start_clearance - 1e-4, goal_clearance - 1e-6))


def _vertical_pinch(grasp: GraspCandidate) -> bool:
    offset = grasp.pregrasp_pose.p - grasp.pose.p
    return grasp.strategy == "top_pinch" and offset[2] > 0 and np.linalg.norm(offset[:2]) < 0.002


def _dark_rim(obj: PerceivedObject) -> bool:
    r, g, b = obj.mean_rgb
    return obj.color_name in {"gray", "black", "slate"} or (
        r <= b and g <= 1.2 * b and np.mean(obj.mean_rgb) < 150
    )


def _match_socket_views(
    scene: SceneSnapshot, previous: tuple[PerceivedObject, ...],
) -> dict[str, PerceivedObject]:
    """Keep complete tabletop rims for mating only. Cluster IDs are frame-local."""
    views = {}
    for obj in scene.objects:
        name = f"{obj.label} {obj.object_id}".casefold()
        if any(word in name for word in ("handle", "peg", "plug")):
            continue
        if not len(obj.points) or ("socket" not in name and not _dark_rim(obj)):
            continue
        matches = []
        for old in previous:
            if (np.linalg.norm(old.centroid[:2] - obj.centroid[:2]) > .040
                    or abs(old.bbox_max[2] - obj.bbox_max[2]) > .008
                    or np.linalg.norm(np.asarray(old.mean_rgb, dtype=float) - obj.mean_rgb) > 60):
                continue
            # A clipped observation stays within the old footprint and
            # shares an outer edge in each direction, up to depth noise.
            inset = np.stack((obj.bbox_min[:2] - old.bbox_min[:2],
                              old.bbox_max[:2] - obj.bbox_max[:2]))
            if np.min(inset) < -.010 or np.any(np.min(inset, axis=0) > .012):
                continue
            if (len(old.points) > 1.05 * len(obj.points)
                    or np.prod(old.footprint_xy) > 1.05 * np.prod(obj.footprint_xy)):
                matches.append(old)
        if len(matches) == 1:
            views[obj.object_id] = matches[0]
        else:
            short, long = sorted(obj.footprint_xy)
            if (0 < short <= long <= .18 and long <= 1.5 * short
                    and obj.height_m <= short and obj.bbox_min[2] <= scene.table_z_m + .025):
                views[obj.object_id] = obj
    return views


def _default_grasp_from_object(
    obj: PerceivedObject,
    *,
    approach_tilt_deg: float,
    squeeze_m: float,
    max_aperture_m: float,
    min_aperture_m: float,
    back_xy: np.ndarray | None = None,
) -> GraspCandidate:
    tilt = math.radians(float(approach_tilt_deg))
    # Point the fingers toward the obstruction so the wrist leans away.
    R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    if back_xy is not None:
        yaw = math.atan2(back_xy[1], back_xy[0])
        R_top = rodrigues(np.array([0., 0., 1.]), yaw) @ R_top
        tilt = -tilt
    R = rodrigues(-R_top[:, 1], tilt) @ R_top
    approach_dir = R[:, 2]
    # Center between the observed faces, even if one face has more returns.
    if len(obj.points):
        lo, hi = np.percentile(obj.points @ R_top, [4, 96], axis=0)
        center = R_top @ (0.5 * (lo + hi))
        obj_width = float(hi[1] - lo[1])
    else:
        center = obj.obb_center
        obj_width = float(abs(R_top[:, 1] @ obj.obb_axes) @ obj.obb_extents)
    pose = Transform(center, R)
    pregrasp = Transform(center - 0.08 * approach_dir, R)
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
        self._socket_views: dict[str, PerceivedObject] = {}
        self._chain = None
        self._tcp_hand = None
        if self.ctx.morphology is not None:
            self._chain = KinematicChain(self.ctx.morphology)
            self._tcp_hand = tcp_hand(self.ctx.morphology, self._chain)
            if self.ctx.planner is None:
                self.ctx.planner = MotionPlanner(self.ctx.morphology)

    def record_event(self, event: DisturbanceEvent) -> None:
        self.last_event = event
        self._socket_views.clear()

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
        previous = self.ctx.scene
        views = self._socket_views
        self._socket_views = {}
        same_hal = self.ctx.hal is hal
        self.ctx.hal = hal
        self.ctx.record_q(obs.q)
        voxel_size = float(voxel_mm) * 1e-3
        fresh = _call_perceiver(self.ctx.perceiver, obs, self.ctx)
        if fresh is not None:
            # Keep occupancy, grasp targets and handle geometry on the live frame.
            if (not same_hal or previous is None or fresh.timestamp_ns <= previous.timestamp_ns
                    or abs(fresh.table_z_m - previous.table_z_m) > .006
                    or self.ctx.active_grasp is not None):
                views = {}
            self._socket_views = _match_socket_views(fresh, tuple(views.values()))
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
                    self.record_event(ev)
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
            self._socket_views.clear()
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
        if not safe:
            self._socket_views.clear()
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
            # RGB-D assigns cluster IDs afresh. A color can survive a new sense().
            for obj in self.ctx.scene.objects:
                if obj.color_name == object_id and object_id != "unknown":
                    return obj
        return None

    def _solve(self, pose: Transform, seed: np.ndarray, *, restarts: int = 4) -> np.ndarray | None:
        q, pos_err, rot_err, ok = self._chain.inverse_kinematics(
            pose, seed, pos_tol=0.0015, rot_tol=0.04, max_iters=90,
            rot_weight=0.30, damping=0.02, restarts=restarts,
        )
        return q if ok or (pos_err < 0.005 and rot_err < 0.08) else None

    def _transit(
        self, start: np.ndarray, goal: np.ndarray, step: float, radius: float = 0.0,
        *, clearance_m: float | None = None,
    ) -> list[np.ndarray] | None:
        """Plan the free-space portion with the payload and all remaining obstacles."""
        planner = self.ctx.planner
        start_clearance, goal_clearance = (
            planner.state_clearance(q, esdf=self.ctx.esdf, attached_radius_m=radius)
            for q in (start, goal)
        )
        if min(start_clearance, goal_clearance) < 0:
            return None
        margin = self.ctx.min_clearance_m if clearance_m is None else clearance_m
        traj = planner.plan(
            start, goal, esdf=self.ctx.esdf, attached_radius_m=radius,
            min_clearance_m=_transit_margin(margin, start_clearance, goal_clearance),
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
        self, q: np.ndarray, start: Transform, end: Transform, step: float,
        *, clearance_m: float | None = None,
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
            pose = Transform(start.p + t * (end.p - start.p), rot)
            # Keep a confined vertical sweep on one continuous IK branch.
            next_q = self._solve(pose, q, restarts=0 if clearance_m is not None else 4)
            if next_q is None:
                return None
            segment = _interpolate_joint_path(q, next_q, max_step=step)
            if clearance_m is not None and any(
                self.ctx.planner.state_clearance(wp, esdf=self.ctx.esdf) < clearance_m
                for wp in segment
            ):
                return None
            path.extend(segment)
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
        if obj is not None:
            self._socket_views.pop(obj.object_id, None)
        if self.ctx.morphology is not None:
            from rua.grasp.grasp_synth import GraspSynthesizer, extract_env_points

            if obj is None:
                raise RuntimeError("unresolved_grasp_object")
            scene = self.ctx.scene
            self.ctx.target_object_id = obj.object_id
            # Reuse this exact observation for both grasp synthesis and transit.
            voxel = self.ctx.esdf.voxel_size if self.ctx.esdf is not None else 0.015
            env = extract_env_points(obj, scene)
            self.ctx.esdf = ESDFBuilder.build(
                env, table_z_m=scene.table_z_m, voxel_size=voxel,
            )
            # Overhead returns constrain the wrist but do not set the tray height.
            reach = self._tcp_hand.palm_radius_m + 0.5 * max_ap
            nearby = np.linalg.norm(env[:, :2] - obj.obb_center[:2], axis=1) < reach
            surrounding = env[nearby & (env[:, 2] > obj.bbox_min[2] + voxel)]
            confined = len(surrounding) > 0
            ceiling = obj.bbox_max[2] + 0.05
            walls = surrounding[surrounding[:, 2] < ceiling]
            rim_z = float(np.percentile(walls[:, 2], 98)) if len(walls) else None
            contact_margin = min(self.ctx.min_clearance_m, 0.002)
            # The synthesizer needs TCP axes, while the planner still uses the
            # original link-frame morphology. Keep those two conventions local.
            synth_ctx = replace(
                self.ctx, morphology=replace(self.ctx.morphology, hand=self._tcp_hand)
            )
            cands = _call_grasp_synthesizer(self.ctx.grasp_synthesizer, obj, synth_ctx)
            if (confined and not any(map(_vertical_pinch, cands))
                    and isinstance(self.ctx.grasp_synthesizer, GraspSynthesizer)):
                # The swept-finger check can prune the vertical option before
                # IK. Retry that sweep with the same margin as the local ESDF.
                synth = copy(self.ctx.grasp_synthesizer)
                synth.collision_margin_m = min(synth.collision_margin_m, contact_margin)
                top = synth.synthesize(obj, scene, self._tcp_hand, strategy_filter="top_pinch")
                cands.extend(g for g in top if _vertical_pinch(g))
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
            if confined:
                cands.sort(key=_vertical_pinch, reverse=True)
            # Try the center pinches after synthesized vertical candidates,
            # including when those candidates fail IK or the contact sweep.
            fallback = []
            if self.ctx.grasp_synthesizer is None or (
                self._tcp_hand.kind == "parallel_jaw" and (confined or not cands)
            ):
                high = surrounding[surrounding[:, 2] >= ceiling]
                rear = high if len(high) else walls
                back_xy = (np.mean(rear[:, :2], axis=0) - obj.obb_center[:2]
                           if len(rear) else None)
                tilts = (0., 12.) if confined else (approach_tilt_deg,)
                for tilt in tilts:
                    pinch = _default_grasp_from_object(
                        obj, approach_tilt_deg=tilt, squeeze_m=0.,
                        max_aperture_m=max_ap, min_aperture_m=min_ap, back_xy=back_xy,
                    )
                    if pinch.width_m >= pinch.close_width_m + 0.003:
                        fallback.append(pinch)
                first = sum(map(_vertical_pinch, cands)) if confined else len(cands)
                cands[first:first] = fallback
            q_arm = q_now[:arm_dof]
            lo, hi = (np.percentile(obj.points, [5, 95], axis=0) if len(obj.points)
                      else (obj.bbox_min.copy(), obj.bbox_max))
            lo[2] = min(lo[2], scene.table_z_m)
            for index, candidate in enumerate(cands):
                centered = any(candidate is g for g in fallback)
                for grasp in self._jaw_orientations(candidate, q_arm):
                    clearance = contact_margin if confined or centered else None
                    transit_clearance = None
                    rise = lift_m
                    if confined and (_vertical_pinch(grasp) or centered):
                        transit_clearance = min(self.ctx.min_clearance_m, 0.004)
                        # Keep transit well above the tray lip and object top so
                        # the arm never bumps an open drawer shut during approach.
                        pre_z = max(
                            grasp.pregrasp_pose.p[2],
                            (rim_z if rim_z is not None else obj.bbox_max[2]) + 0.075,
                            obj.bbox_max[2] + 0.065,
                        )
                        delta = grasp.pregrasp_pose.p - grasp.pose.p
                        scale = (pre_z - grasp.pose.p[2]) / delta[2]
                        pre = Transform(grasp.pose.p + scale * delta, grasp.pose.R)
                        grasp = replace(grasp, pregrasp_pose=pre)
                        if lift_m > 0:
                            clear_z = rim_z + 0.05 if rim_z is not None else pre_z
                            rise = max(lift_m, clear_z - obj.bbox_min[2])
                    q_contact = self._solve(grasp.pose, q_arm)
                    if q_contact is None:
                        continue
                    q_pre = self._solve(grasp.pregrasp_pose, q_contact)
                    if q_pre is None:
                        continue
                    down = self._contact_path(
                        q_pre, grasp.pregrasp_pose, grasp.pose, step_rad, clearance_m=clearance,
                    )
                    if down is None:
                        continue
                    lift = Transform(grasp.pose.p + [0, 0, rise], grasp.pose.R)
                    up = self._contact_path(
                        down[-1], grasp.pose, lift, step_rad * 0.6, clearance_m=clearance,
                    )
                    if up is None:
                        continue
                    approach = self._transit(
                        q_arm, q_pre, step_rad, clearance_m=transit_clearance,
                    )
                    if approach is None:
                        continue
                    # Squeeze is additional jaw travel beyond the synthesized
                    # closure. Maintain that same setpoint throughout transport.
                    squeeze = squeeze_m
                    if squeeze > 0 and (centered or self.ctx.morphology.metadata.get("tendon_driven")):
                        # The center pinch starts at the measured shaft width.
                        # Tendon drives also need travel to load their spring.
                        squeeze = max(squeeze, 0.014)
                    limit = grasp.width_m - (0.014 if squeeze > 0 else 0.)
                    close_w = float(max(min_ap, min(grasp.close_width_m - squeeze, limit)))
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
        self._socket_views.clear()
        mode_name = _PLACE_MODES[int(np.clip(mode_id, 0, len(_PLACE_MODES) - 1))]
        q_now = np.asarray(obs.q, dtype=np.float64).copy()
        arm_dof = self._arm_dof(hal)
        grip_idx = self._gripper_index(hal)
        _, max_ap = self._aperture_bounds()
        step_rad = max(0.06, 0.28 * float(speed))
        held_w = float(q_now[grip_idx]) if grip_idx is not None else 0.02

        if self.ctx.morphology is not None:
            from rua.grasp.place_synth import PlaceSynthesizer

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
        self._socket_views.clear()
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


def _directed_axis(
    axis: ScrewAxisEstimate, pose: Transform, sign: int
) -> ScrewAxisEstimate:
    """Cache opening axes only. Orient a temporary copy at the current handle."""
    from rua.articulation import ScrewAxisIdentifier

    return replace(
        axis, axis=sign * axis.axis,
        probe_direction=sign * ScrewAxisIdentifier.tangent_at(axis, pose),
    )


def _find_handle(controller, scene: SceneSnapshot, query: str,
                 obs: RobotObservation, wrist: Transform) -> tuple[Transform, float]:
    """Prefer an explicit match, then the projecting bar ahead of the cabinet."""
    name = query.casefold().strip()
    candidates = [o for o in scene.objects if o.object_id.casefold() == name]
    if not candidates:
        candidates = [o for o in scene.objects if o.label.casefold() == name]
    if not candidates and name != "handle":
        candidates = [o for o in scene.objects if o.color_name in name.split()]
        if not candidates:
            resolve = getattr(controller.perceiver, "resolve_query", None)
            if resolve and scene.objects:
                candidates = [resolve(scene, query)]
    if not candidates and name == "handle":
        candidates = [o for o in scene.objects if "handle" in o.object_id.casefold()]
    # The scene stores one mean colour per object. Keep the original RGB at
    # depth returns so a shaded handle can be separated from its own mounts.
    if candidates:
        scene = replace(scene, objects=tuple(candidates), obstacle_points=np.empty((0, 3)))
    clouds = []
    for frame in obs.cameras:
        if any(x is None for x in (frame.rgb, frame.depth_m, frame.intrinsics, frame.extrinsics)):
            continue
        from rua.perception.pointcloud import unproject_camera

        points, colors = unproject_camera(frame, wrist_pose=wrist)
        keep = points[:, 2] > scene.table_z_m + .005
        clouds.append((points[keep], colors[keep]))
    rgbd = tuple(np.vstack(items) for items in zip(*clouds)) if clouds else None
    return controller.find_handle_pose(scene, query=query, rgbd=rgbd)


def _socket_object(
    scene: SceneSnapshot, query: str, peg_id: str, perceiver: Any
) -> PerceivedObject:
    """Keep the peg out of both explicit grounding and generic rim selection."""
    objects = tuple(o for o in scene.objects if o.object_id != peg_id)
    for obj in objects:
        if obj.object_id == query or obj.label == query:
            return obj
    if query.strip().casefold() != "socket":
        if callable(getattr(perceiver, "resolve_query", None)):
            return perceiver.resolve_query(replace(scene, objects=objects), query)
        matches = [o for o in objects if o.color_name == query]
        if matches:
            return matches[0]
        raise LookupError("socket_not_found")
    if scene.metadata.get("containers"):
        from rua.perception.scene import detected_containers

        objects += tuple(detected_containers(scene))
    if not objects:
        raise LookupError("socket_not_found")

    def rank(o):
        supported = o.bbox_min[2] <= scene.table_z_m + 0.025
        height = float(o.bbox_max[2] - scene.table_z_m)
        compact = height <= 0.15 and float(max(o.footprint_xy)) <= 0.18
        return _dark_rim(o), supported, compact, float(np.prod(o.footprint_xy))

    return max(objects, key=rank)


def _insertion_pose(
    center: np.ndarray, axis: np.ndarray, grasp: Transform, peg: PerceivedObject | None,
) -> Transform:
    """Put the bottom tip of a vertical peg on the measured rim plane."""
    if peg is None:
        # An external TCP defined at the tip is already oriented for insertion.
        return Transform(center, grasp.R)
    tip_below_tcp_m = float(grasp.p[2] - peg.bbox_min[2])
    down = np.array([0., 0., -1.])
    cross = np.cross(down, axis)
    turn = math.acos(float(np.clip(down @ axis, -1., 1.)))
    rotation = rodrigues(cross if np.linalg.norm(cross) > 1e-9 else [1, 0, 0], turn)
    return Transform(center - tip_below_tcp_m * axis, rotation @ grasp.R)


class _TickMotion:
    """A resumable motion. Each yield hands one joint command back to the session."""

    uses_tool = False

    def __init__(self, runtime, hal, params, obs):
        from rua.mating.controller import _joint_layout

        self.runtime = runtime
        self.ctx = runtime.ctx
        self.chain = runtime._chain
        if self.chain is None:
            raise RuntimeError("manipulation requires a robot morphology")
        self.ctx.hal = hal
        self.obs = obs
        self.params = params
        self.speed = params["speed"]
        self.hand = self.ctx.morphology.hand
        self.arm, self.fingers, self.closed, self.opened = _joint_layout(hal, self.ctx.morphology)
        self.held = obs.q[self.fingers]
        self.tool = self.ctx.metadata.get("active_tool") if self.uses_tool else None
        rates = np.array([joint.max_velocity for joint in self.ctx.morphology.arm_joints])
        self.limits = np.minimum(0.14, rates / obs.control_hz) * self.speed
        self.result = {}
        self.ctx.phase = "init"
        if self.ctx.scene is None:
            self.refresh()

    @property
    def tcp_local(self):
        widths = self.obs.gripper_width_m
        return self.hand.tcp_offset if widths is None else self.hand.tcp_at(float(widths[0]))

    @property
    def tcp(self) -> Transform:
        return self.chain.forward_kinematics(self.obs.q[self.arm], tcp_local=self.tcp_local)[0]

    @property
    def tip(self) -> Transform:
        if self.tool is None:
            return self.tcp
        from rua.nonprehensile import ToolFrameAdapter

        return ToolFrameAdapter.tcp_to_tip(self.tcp, self.tool)

    def refresh(self):
        from rua.perception import ScenePerceiver

        if isinstance(self.ctx.perceiver, ScenePerceiver):
            tcp = self.tcp
            capsules = self.chain.link_capsules_world(self.obs.q[self.arm])
            if self.tool is not None:
                tip = self.tip.p
                elbow = tip - tcp.R @ self.tool.hook_offset_tcp
                for a, b in ((tcp.p, elbow), (elbow, tip)):
                    if np.linalg.norm(b - a) > 1e-6:
                        capsules.append((a, b, self.tool.tip_radius_m))
            scene = self.ctx.perceiver.perceive(self.obs, capsules_world=capsules, wrist_pose=tcp)
        else:
            scene = _call_perceiver(self.ctx.perceiver, self.obs, self.ctx)
        if scene is None:
            raise RuntimeError("missing_scene")
        self.runtime._socket_views.clear()
        self.ctx.scene = scene
        self.ctx.esdf = None

    def object(self, query: str) -> PerceivedObject:
        obj = self.runtime._resolve_object(query)
        if obj is not None:
            return obj
        resolve = getattr(self.ctx.perceiver, "resolve_query", None)
        if resolve is None:
            raise LookupError(query)
        return resolve(self.ctx.scene, query)

    def target(self, target_id: str) -> np.ndarray:
        coords = self.ctx.metadata.get("targets", {}).get(target_id)
        self.marker_id = None
        if coords is None:
            marker = self.runtime._resolve_object(target_id)
            if marker is None:
                raise LookupError(f"unknown target {target_id!r}")
            self.marker_id = marker.object_id
            coords = marker.centroid
        xy = np.asarray(coords, dtype=float)[:2].copy()
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("expected finite target coordinates")
        return xy

    def command(self, joints: np.ndarray, width: float | None) -> np.ndarray:
        action = self.obs.q.astype(float, copy=True)
        action[self.arm] = joints
        if width is None:
            action[self.fingers] = self.held
        elif self.fingers:
            span = self.hand.max_aperture_m - self.hand.min_aperture_m
            fraction = np.clip((width - self.hand.min_aperture_m) / max(span, 1e-9), 0, 1)
            action[self.fingers] = self.closed + fraction * (self.opened - self.closed)
        return action

    def move(self, pose: Transform, width: float | None) -> Iterator[np.ndarray]:
        """Solve just the next waypoint and distribute its joint travel over ticks."""
        if self.tool is not None:
            from rua.nonprehensile import ToolFrameAdapter

            pose = ToolFrameAdapter.tip_to_tcp(pose, self.tool)
        start = self.obs.q[self.arm]
        goal, _, _, ok = self.chain.inverse_kinematics(
            pose, start, tcp_local=self.tcp_local, restarts=0, max_iters=40,
            pos_tol=2e-5, rot_tol=0.002, damping=0.003,
        )
        if not ok and self.ctx.phase == "retreat" and self.tool is None:
            # After release, let the empty wrist roll while preserving the
            # withdrawal direction and staying on the current IK branch.
            goal, _, _, ok = self.chain.inverse_kinematics(
                pose, start, tcp_local=self.tcp_local, restarts=0, max_iters=80,
                pos_tol=0.001, rot_tol=0.02, damping=0.01, free_yaw=True,
            )
        if not ok:
            raise RuntimeError(f"unreachable_{self.ctx.phase}")
        count = max(1, math.ceil(float(np.max(abs(goal - start) / self.limits))))
        for k in range(1, count + 1):
            yield self.command(start + (goal - start) * (k / count), width)

    def release(self, axis: np.ndarray) -> Iterator[np.ndarray]:
        self.ctx.phase = "release"
        joints = self.obs.q[self.arm]
        start = self.obs.q[self.fingers]
        for fraction in np.linspace(0.2, 1., 5):
            action = self.command(joints, None)
            action[self.fingers] = start + fraction * (self.opened - start)
            yield action
        for _ in range(3):
            yield self.command(joints, self.hand.max_aperture_m)
        if np.any(abs(self.obs.q[self.fingers] - self.opened) > 0.5 * abs(self.opened - start) + 1e-5):
            raise RuntimeError("release_stalled")
        self.ctx.active_grasp = None
        self.ctx.attached_radius_m = 0.
        self.ctx.metadata.pop("active_tool", None)
        self.ctx.phase = "retreat"
        start_pose = self.tcp
        for distance in np.linspace(0.006, 0.060, 10):
            pose = Transform(start_pose.p - distance * axis, start_pose.R)
            yield from self.move(pose, self.hand.max_aperture_m)


class _Articulate(_TickMotion):
    def run(self, handle_id: str):
        from rua.articulation import ArticulationController

        p = self.params
        target_mm = p["target_mm"]
        sign = -1 if target_mm < 0 else 1
        mode = ("auto", "prismatic", "revolute")[int(p["mode_id"])]
        self.result.update(target_mm=target_mm, joint_type=mode, displacement=0.)
        if target_mm == 0:
            return
        if not self.fingers:
            raise RuntimeError("no_gripper")

        controller = ArticulationController(
            self.chain, self.ctx.morphology, self.ctx.planner, self.ctx.perceiver,
        )
        # After opening, the old handle location can be a full stroke away.
        if (target_mm < 0 and self.obs.cameras and self.ctx.perceiver is not None
                and self.ctx.scene.timestamp_ns < self.obs.timestamp_ns):
            self.refresh()
        pose, width = _find_handle(controller, self.ctx.scene, handle_id, self.obs, self.tcp)
        # The visual handle may be a subregion of an unnamed panel cluster.
        for key, obj in tuple(self.runtime._socket_views.items()):
            gap = pose.p - np.clip(pose.p, obj.bbox_min, obj.bbox_max)
            if key == handle_id or np.linalg.norm(gap) <= width:
                del self.runtime._socket_views[key]
        axes = self.ctx.metadata.setdefault("screw_axes", {})
        prior = axes.get(handle_id) if p["enable_screw_id"] else None
        if prior is not None and mode not in ("auto", prior.joint_type):
            prior = None
        # A negative travel is an inward push. Only the temporary estimate
        # reverses direction, so the cache always describes opening motion.
        hint = -sign * pose.R[:, 2]
        if prior is not None:
            prior = _directed_axis(prior, pose, sign)
            if prior.joint_type == "revolute":
                hint = prior.probe_direction
        self.ctx.phase = "articulate"
        # DSL targets are always arc lengths in millimetres, even for hinges.
        commands = controller.commands(
            self.ctx.hal, pose, initial_obs=self.obs, prior=prior,
            target_displacement=abs(target_mm) / 1000., initial_direction_hint=hint,
            mode="prismatic" if mode == "prismatic" else "auto", handle_width_m=width,
            enable_screw_id=bool(p["enable_screw_id"]), enable_compliance=bool(p["compliance"]),
            max_steps=math.inf, release_after=bool(p["release"]), speed=self.speed,
        )
        try:
            action = next(commands)
            while True:
                yield action
                action = commands.send(self.obs)
        except StopIteration as done:
            trace = done.value
        self.result.update(joint_type=trace.joint_type,
                           displacement=sign * trace.displacement_achieved)
        closed_stop = (
            sign < 0
            and trace.reason == "end_stop"
            and trace.displacement_achieved >= controller.CLOSED_STOP_FRACTION * abs(target_mm) / 1000.0
        )
        if not trace.success and not closed_stop:
            raise RuntimeError(trace.reason)
        if mode == "revolute" and p["enable_screw_id"] and trace.joint_type != mode:
            raise RuntimeError("hinge_unconfirmed")
        if trace.axis_estimate is not None and (prior is None or sign > 0):
            axes[handle_id] = _directed_axis(trace.axis_estimate, pose, sign)
        if p["release"]:
            self.ctx.phase = "retreat"
            start = self.tcp
            opening = self.obs.gripper_width_m
            open_width = self.hand.max_aperture_m if opening is None else float(opening[0])
            # Once clear of a pulled bar, rise cleanly above the drawer front
            # before unfolding toward home_q so the wrist never nudges the
            # handle back inward.
            back = 0.060
            pulled = sign > 0 and trace.joint_type == "prismatic"
            if pulled and abs(start.R[2, 2]) < 0.5:
                back = min(back, 0.5 * width + max(0.025, self.hand.pad_depth_m))
            for distance in np.linspace(.006, .060, 10):
                point = start.p - min(distance, back) * start.R[:, 2]
                point[2] += max(0.0, distance - back)
                yield from self.move(Transform(point, start.R), open_width)
            # Unfold the elbow and clear the view before the next sense().
            # The pulled posture itself can have negative capsule clearance,
            # so start this withdrawal directly from the measured joints.
            home = self.ctx.morphology.home_q
            if pulled and home is not None and self.ctx.planner.state_clearance(
                home, esdf=self.ctx.esdf,
            ) > 0:
                home_tcp, _ = self.chain.forward_kinematics(home, tcp_local=self.tcp_local)
                cur_tcp = self.tcp
                lift_z = min(float(start.p[2]) + 0.16, float(home_tcp.p[2]))
                if lift_z > float(cur_tcp.p[2]) + 0.01:
                    for z_step in np.linspace(float(cur_tcp.p[2]) + 0.02, lift_z, 8):
                        try:
                            yield from self.move(
                                Transform(np.array([cur_tcp.p[0], cur_tcp.p[1], z_step]), cur_tcp.R),
                                self.hand.max_aperture_m,
                            )
                        except RuntimeError:
                            break
                q = self.obs.q[self.arm]
                delta = home - q
                ticks = max(14, math.ceil(float(np.max(abs(delta) / self.limits))))
                for k in range(1, ticks + 1):
                    yield self.command(q + delta * (k / ticks), self.hand.max_aperture_m)
                for _ in range(2):
                    yield self.command(home, self.hand.max_aperture_m)
            elif self.ctx.planner and self.ctx.planner.state_clearance(self.obs.q[self.arm]) < 0:
                tcp = self.tcp
                axis = np.cross(tcp.R[:, 2], -self.ctx.scene.table_normal)
                if np.linalg.norm(axis) > .1:
                    raised = Transform(tcp.p, rodrigues(axis, .16) @ tcp.R)
                    yield from self.move(raised, self.hand.max_aperture_m)
            self.ctx.active_grasp = None
            self.ctx.attached_radius_m = 0.
            self.ctx.metadata.pop("active_tool", None)


class _Mate(_TickMotion):
    # Spring jaws may briefly flex against the rim. Beyond capture the
    # reference is the same shaft, even when the wrist continues to travel.
    _TENDON_GRACE_TICKS = 3
    _MAX_CAPTURE_DRIFT_M = .010

    def _gap(self) -> float | None:
        if self.obs.gripper_width_m is not None:
            return float(self.obs.gripper_width_m[0])
        jaw = self.ctx.hal.capabilities.gripper_width_index
        return float(self.obs.q[jaw]) if jaw is not None else None

    def _loaded_move(self, pose):
        """Check each encoder packet, including holds inside a guarded step."""
        from rua.mating.controller import JAW_SPREAD_LIMIT_M

        for action in self.move(pose, self.width):
            yield action
            gap = self._gap()
            if self.held_gap is None or gap is None:
                continue
            change = gap - self.held_gap
            min_held = max(
                self.hand.min_aperture_m + .004,
                0.70 * self.initial_gap if self.initial_gap is not None else 0.0,
            )
            # Narrowing while still holding the shaft means the square peg rotated
            # flat between the pads (stronger grip), NOT a drop; only collapse below
            # 70% of initial held gap or empty pads, or excessive jaw spread, is a slip.
            if change < 0 and gap > min_held:
                self.held_gap = gap
                self.flex_ticks = 0
                continue
            loaded_tendon = self.tendon and self.ctx.phase in ("spiral", "seat")
            spread_limit = .007 if loaded_tendon else (.006 if self.tendon else JAW_SPREAD_LIMIT_M)
            flex_thresh = .0045 if loaded_tendon else JAW_SPREAD_LIMIT_M
            self.flex_ticks = self.flex_ticks + 1 if change > flex_thresh else 0
            grace = 10 if loaded_tendon else (4 if self.tendon else 0)
            if (gap <= min_held
                    or change > spread_limit or self.flex_ticks > grace):
                self.result["gap_change_mm"] = 1000 * change
                raise RuntimeError("slip")

    def advance(self, goal, *, guarded=False):
        """Compare the next encoder packet with the pending axial command."""
        before = self.tcp.p
        self.demand = float((goal - before) @ self.n)
        pose = Transform(goal, self.entry.R)
        yield from self._loaded_move(pose)
        if guarded:
            # A slow servo can lag its setpoint. Confirm a stall on later ticks.
            for _ in range(2):
                if (self.tcp.p - before) @ self.n >= 0.5 * self.demand:
                    break
                yield from self._loaded_move(pose)
                if np.linalg.norm(self.obs.dq[self.arm]) < 1e-6:
                    break
        actual = self.tcp.p
        self.observed = float((actual - before) @ self.n)
        self.error = goal - actual
        self.effort = (float(np.linalg.norm(self.obs.effort[self.arm]))
                       if self.obs.effort is not None else None)
        self.depth = self.monitor.axial_progress(actual, self.origin, self.n)

    def engaged(self):
        return self.monitor.detect_hole_engagement(
            round(self.depth, 6), 0., float(np.linalg.norm(self.plane.T @ self.error)),
        )

    def _check_visible_peg(self, peg, grasp):
        """Check for axial slip at unchanged aperture using visible shaft returns."""
        if not self.obs.cameras or peg.color_name == "unknown":
            return
        # A fresh view is evidence for this check only. Preserve the pickup
        # geometry and the fixture and handle IDs used by the rest of the plan.
        scene = _call_perceiver(self.ctx.perceiver, self.obs, self.ctx)
        if scene is None:
            return
        tcp = self.tcp.p
        radius = .5 * np.linalg.norm(peg.footprint_xy)
        nearby = [o for o in scene.objects if o.color_name == peg.color_name
                  and len(o.points) >= 12 and np.linalg.norm(o.centroid[:2] - tcp[:2]) < 2 * radius]
        if len(nearby) != 1:
            return
        delta = nearby[0].points - tcp
        above = np.percentile(delta @ -self.n, 90)
        sideways = np.percentile(np.linalg.norm(delta @ self.plane, axis=1), 90)
        if above > peg.bbox_max[2] - grasp.pose.p[2] + .012 or sideways > radius + .012:
            raise RuntimeError("slip")

    def run(self, socket_id: str):
        from rua.mating import (
            ContactMonitor,
            SpiralSearchPolicy,
            estimate_socket_entry_from_cloud,
            orthonormal_basis,
        )

        p = self.params
        self.result.update(touchdown=False, spiral_points=0, wedge_recoveries=0, depth_mm=0.)
        grasp = self.ctx.active_grasp
        if grasp is None:
            raise RuntimeError("mate_requires_held_peg")
        peg = self.runtime._resolve_object(grasp.object_id or self.ctx.target_object_id)
        if peg is None:
            raise RuntimeError("missing_peg_geometry")
        socket = _socket_object(self.ctx.scene, socket_id, peg.object_id, self.ctx.perceiver)
        rim = self.runtime._socket_views.pop(socket.object_id, socket)
        center, axis = estimate_socket_entry_from_cloud(rim.points)
        self.result.update(rim_points=len(rim.points), rim_reused=rim is not socket)
        # A top pinch centres the shaft. A poorly supported rim normal can
        # turn the vertical tip-to-pad distance into a spurious lateral shift.
        lever = grasp.pose.p[2] - peg.bbox_min[2]
        upright = grasp.pose.R[2, 2] < -.95 and peg.height_m > max(peg.footprint_xy)
        if upright and axis[2] < -.85 and lever * np.linalg.norm(axis[:2]) > .006:
            axis = np.array([0., 0., -1.])
        u, v, self.n = orthonormal_basis(axis)
        self.plane = np.column_stack((u, v))
        self.entry = _insertion_pose(center, self.n, grasp.pose, peg)
        # Align the held square shaft's jaw closing axis (already clamped flat
        # onto opposite peg faces, avoiding noisy OBB yaw on occluded drawer pegs)
        # to the closest equivalent socket rim face before loading the rim.
        fit = getattr(self.ctx.grasp_synthesizer, "_horizontal_obb_axes", None)
        if (callable(fit) and self.n[2] < -.95 and upright
                and min(len(peg.points), len(rim.points)) >= 8):
            _, _, narrow, wide = fit(peg.points)
            _, face, short, long = fit(rim.points)
            if 0 < wide <= 1.3 * narrow and 0 < long <= 1.3 * short:
                edge = np.array([grasp.pose.R[0, 1], grasp.pose.R[1, 1], 0.])
                edge_n = float(np.linalg.norm(edge))
                if edge_n > 0.5:
                    edge /= edge_n
                    yaw = math.atan2(np.cross(edge, face)[2], edge @ face)
                    yaw = math.remainder(yaw, math.pi / 2)
                    self.entry = Transform(self.entry.p, rodrigues(-self.n, yaw) @ self.entry.R)
        self.origin = self.entry.p
        self.tendon = self.ctx.morphology.metadata.get("tendon_driven", False)
        self.width = self.hand.min_aperture_m if self.tendon else grasp.close_width_m
        self.result["close_width_m"] = self.width
        self.held_gap = None
        self.initial_gap = None
        self.flex_ticks = 0
        target = 0.001 * p["depth_mm"]
        step = 0.006 * self.speed
        self.monitor = ContactMonitor(wedge_residual_m=min(0.001, step * 0.75))
        self.ctx.phase = "prealign"
        standoff = self.entry.p - 0.045 * self.n
        current = self.tcp
        transit_z = max(float(current.p[2]), float(standoff[2]))
        horiz = float(np.linalg.norm(current.p[:2] - standoff[:2]))
        if current.p[2] < standoff[2]:
            yield from self.move(Transform(np.r_[current.p[:2], transit_z], current.R), self.width)
            current = self.tcp
        if horiz > 0.025:
            # Transit horizontally at transit_z above obstacles (e.g. cabinet roof)
            # before descending vertically to socket standoff.
            yield from self.move(Transform(np.r_[current.p[:2], transit_z], self.entry.R), self.width)
            n_xy = max(1, math.ceil(horiz / 0.045))
            for k in range(1, n_xy + 1):
                xy = current.p[:2] + (standoff[:2] - current.p[:2]) * (k / n_xy)
                yield from self.move(Transform(np.r_[xy, transit_z], self.entry.R), self.width)
            dz = transit_z - float(standoff[2])
            if dz > 0.015:
                n_z = max(1, math.ceil(dz / 0.035))
                for k in range(1, n_z + 1):
                    z = transit_z - dz * (k / n_z)
                    yield from self.move(Transform(np.r_[standoff[:2], z], self.entry.R), self.width)
        for _ in range(8):
            yield from self.advance(standoff)
            if np.linalg.norm(self.error) < 0.004:
                break
        else:
            if np.linalg.norm(self.error) > 0.025:
                raise RuntimeError("prealignment_stalled")

        # Measure after the spring has loaded, independently of the setpoint.
        self.held_gap = self._gap()
        self.initial_gap = self.held_gap
        if self.held_gap is not None and self.held_gap <= self.hand.min_aperture_m + .002:
            raise RuntimeError("slip")
        self.ctx.phase = "touchdown"
        offset = np.zeros(2)
        # A free advance must achieve at least 30% of the commanded travel
        # (the monitor's stall criterion), otherwise it is a contact.
        # Do not skip touchdown early due to noisy D435 rim/peg-tip height;
        # only bypass spiral search if the peg descends unimpeded to target depth.
        touch_limit = target + 0.018
        for _ in range(math.ceil((0.045 + touch_limit) / (0.30 * step)) + 2):
            yield from self.advance(self.origin + min(touch_limit, self.depth + step) * self.n,
                                    guarded=True)
            if self.monitor.detect_touchdown(
                self.demand, self.observed, float(self.error @ self.n), self.effort,
            ):
                self.result["touchdown"] = True
                self.origin = self.origin + self.depth * self.n
                self.depth = 0.
                break
            if self.depth >= target - 0.0005 and self.engaged():
                break
        else:
            raise RuntimeError("touchdown_stalled")

        if self.result["touchdown"]:
            if not p["spiral"]:
                raise RuntimeError("blocked_at_entry")
            self.ctx.phase = "spiral"
            preload = self.origin + min(0.004, target) * self.n
            lift = 0.0018 if self.tendon else 0.0015
            hover = self.origin - lift * self.n
            search_r = p["search_radius_mm"] * 0.001
            if upright and self.result.get("rim_reused"):
                # With an unoccluded rim centre, keep spiral probes inside the
                # socket lip so the peg never walks off the outer edge.
                search_r = min(search_r, 0.010)
            search = SpiralSearchPolicy(search_r, p["pitch_mm"] * 0.001)
            prev_offset = np.zeros(2)
            for idx, point in enumerate(search):
                self.result["spiral_points"] += 1
                offset = np.array(point)
                if idx > 0:
                    # Lift straight off the rim before shifting laterally so the
                    # held peg never drags, snags, or pivots across the socket face.
                    if self.tendon or self.depth > 0.0002:
                        yield from self.advance(hover + self.plane @ prev_offset)
                    yield from self.advance(hover + self.plane @ offset)
                if self.tendon:
                    # Probe lightly first on compliant tendon jaws; only push to
                    # full preload once the peg starts dropping into the bore.
                    light = self.origin + self.plane @ offset + 0.0012 * self.n
                    yield from self.advance(light)
                    if self.depth < 0.0 and self.observed > 0.00025:
                        yield from self.advance(light)
                    if self.depth <= 0.00035:
                        prev_offset = offset
                        continue
                goal = preload + self.plane @ offset
                yield from self.advance(goal, guarded=True)
                while not self.engaged() and self.observed > 0.0002:
                    yield from self.advance(goal)
                prev_offset = offset
                if self.engaged():
                    break
            else:
                raise RuntimeError("search_exhausted")

        self.ctx.phase = "seat"
        captured = self.origin + self.plane @ offset
        # Include up to five 3 mm unloads in the axial travel budget.
        for _ in range(math.ceil((target + 0.015) / (0.30 * step)) + 8):
            if self.depth >= target - 0.001:
                break
            if p["compliance"]:
                offset -= 0.6 * (self.plane.T @ self.error)
            goal = self.origin + self.plane @ offset + min(target, self.depth + step) * self.n
            yield from self.advance(goal, guarded=True)
            self.result["depth_mm"] = 1000 * self.depth
            if self.depth >= 0.7 * target and self.observed < 0.3 * self.demand and (
                np.linalg.norm(self.plane.T @ self.error) < 0.002
            ):
                break
            if not self.monitor.detect_wedge(
                self.observed, self.demand, float(np.linalg.norm(self.error)), self.effort,
            ):
                continue
            if not p["compliance"] or self.result["wedge_recoveries"] >= 5:
                raise RuntimeError("wedged")
            # Center on the observed shaft and back out 3 mm before retrying.
            self.ctx.phase = "backoff"
            offset -= self.plane.T @ self.error
            start_depth = self.depth
            backoff = start_depth - 0.003
            for bt in range(6):
                if self.depth <= backoff + 0.0008:
                    break
                yield from self.advance(self.origin + self.plane @ offset + backoff * self.n)
                if self.observed >= -1e-6:
                    if start_depth - self.depth >= 0.0012:
                        break
                    raise RuntimeError("backoff_stalled")
            self.result["wedge_recoveries"] += 1
            self.ctx.phase = "seat"
        else:
            raise RuntimeError("seating_stalled")
        # Unload the arm at the measured pose, still clamping the shaft.
        # A clean direct insertion can reach depth without touching the rim.
        yield from self.advance(self.tcp.p)
        drift = np.linalg.norm(self.plane.T @ (self.tcp.p - captured))
        if drift >= self._MAX_CAPTURE_DRIFT_M or not self.engaged() or self.depth < .7 * target:
            raise RuntimeError("slip")
        if not self.result["touchdown"]:
            self._check_visible_peg(peg, grasp)
        self.result["depth_mm"] = 1000 * self.depth
        if not p["release"] and self.tendon:
            self.ctx.active_grasp = replace(grasp, close_width_m=self.width)
        if p["release"]:
            yield from self.release(self.n)
            home = self.ctx.morphology.home_q
            if home is not None and self.ctx.planner and self.ctx.planner.state_clearance(
                home, esdf=self.ctx.esdf,
            ) > 0:
                q = self.obs.q[self.arm]
                delta = home - q
                ticks = max(10, math.ceil(float(np.max(abs(delta) / self.limits))))
                for k in range(1, ticks + 1):
                    yield self.command(q + delta * (k / ticks), self.hand.max_aperture_m)


class _Push(_TickMotion):
    uses_tool = True

    def run(self, object_id: str, target_id: str):
        from rua.nonprehensile.pushing import (
            _contact_rotation,
            _stroke,
            compute_push_contact_pose,
            extract_object_xy_yaw,
        )

        mode = ("push", "pull", "poke", "tool_pull")[int(self.params["mode_id"])]
        radius = self.tool.tip_radius_m if self.tool else max(0.02, 0.5 * self.hand.pad_width_m)
        width = None if self.tool else self.hand.min_aperture_m
        goal = self.target(target_id)
        self.result.update(strokes=0, mode=mode)
        for stroke in range(int(self.params["strokes"]) + 1):
            if stroke:
                self.ctx.phase = "sense"
                self.refresh()
            obj = self.object(object_id)
            xy, yaw, half = extract_object_xy_yaw(obj)
            distance = float(np.linalg.norm(goal - xy))
            self.result["error_m"] = distance
            if distance <= self.params["tol_mm"] * 0.001:
                return
            if stroke == self.params["strokes"]:
                raise RuntimeError("stroke_budget")
            self.ctx.phase = "push"
            scene = self.ctx.scene
            start, end, _ = compute_push_contact_pose(
                xy, yaw, half, xy + (goal - xy) * min(1., 0.09 / distance),
                mode=mode, pusher_radius_m=radius, table_z_m=scene.table_z_m,
                obj_height_m=float(obj.bbox_max[2] - scene.table_z_m),
            )
            rotation = _contact_rotation(self, start.R[:, 0], mode)
            # The goal marker and carried tool do not obstruct their own sweep.
            omit = {self.marker_id}
            if self.tool:
                omit.add(self.tool.tool_id)
            scene = replace(scene, objects=tuple(o for o in scene.objects if o.object_id not in omit))
            path = _stroke(self, scene, obj, Transform(start.p, rotation),
                           Transform(end.p, rotation), radius)
            for pose in path:
                yield from self.move(pose, width)
            self.result["strokes"] = stroke + 1
            if self.tip.p[2] <= obj.bbox_max[2]:
                raise RuntimeError("withdrawal_blocked")


class _Upright(_TickMotion):
    def run(self, object_id: str):
        from rua.nonprehensile.upright import (
            _axis_geometry,
            _upright_path,
            extract_object_xy_yaw,
        )

        obj = self.object(object_id)
        if math.cos(_axis_geometry(obj)[1]) > 0.96:
            return
        table = self.ctx.scene.table_z_m
        _, yaw, half = extract_object_xy_yaw(obj)
        length, width = 2 * half
        height = float(obj.bbox_max[2]) - table
        if height <= 0 or max(height, width) >= 0.65 * length:
            raise RuntimeError("not_fallen_bar")
        opened = min(self.hand.max_aperture_m, width + 0.025)
        closed = max(self.hand.min_aperture_m, width - self.params["squeeze_mm"] * 0.001)
        if not self.fingers or opened < width + 0.003 or width < self.hand.min_aperture_m:
            raise RuntimeError("aperture_mismatch")
        axis = np.array([math.cos(yaw), math.sin(yaw), 0.])
        up = np.array([0., 0., 1.])
        pitch = np.cross(axis, up)
        basis = np.column_stack((axis[:2], pitch[:2]))
        bounds = np.percentile(obj.points[:, :2] @ basis, [0.5, 99.5], axis=0)
        xy = basis @ bounds.mean(axis=0)
        closing = pitch if self.tcp.R[:, 1] @ pitch >= 0 else -pitch
        grasp = Transform(np.r_[xy, table + 0.5 * height],
                          np.column_stack((np.cross(closing, -up), closing, -up)))
        self.ctx.phase = "upright"
        for pose, gap in _upright_path(self.tcp, grasp, pitch, length, table, opened, closed):
            yield from self.move(pose, gap)
        self.ctx.phase = "sense"
        self.refresh()
        seen_length, tilt = _axis_geometry(self.object(object_id))
        if seen_length < 0.65 * length or math.cos(tilt) <= 0.96:
            raise RuntimeError("upright_unconfirmed")


class _TraceSurface(_TickMotion):
    uses_tool = True

    def run(self, target_id: str):
        from rua.nonprehensile.pushing import _approach, _at_z, _contact_rotation, _line

        width = None if self.tool else self.hand.min_aperture_m
        rotation = _contact_rotation(self, np.array([1., 0., 0.]), "trace_surface")
        center = self.target(target_id)
        half = self.params["span_mm"] * 0.0005
        passes = int(self.params["passes"])
        rows = np.linspace(center[1] - half, center[1] + half, passes) if passes > 1 else [center[1]]
        preload = self.params["preload_mm"] * 0.001
        table = self.ctx.scene.table_z_m
        hover = table + 0.05
        xy = np.array([center[0] - half, rows[0]])
        z = table + 0.012
        entry = Transform(np.r_[xy, z], rotation)
        self.ctx.phase = "approach"
        self.result.update(passes=0, touchdown=False)
        for pose in _approach(self.tip, entry, hover):
            yield from self.move(pose, width)

        self.ctx.phase = "touchdown"
        # A zero-preload request still needs a small probe to locate the plane.
        probe = max(0.0005, preload)
        floor = table - 2 * probe
        reason = ""
        while z > floor:
            z = max(floor, z - min(0.002, probe))
            pose = Transform(np.r_[xy, z], rotation)
            yield from self.move(pose, width)
            if self.tip.p[2] - z >= 0.25 * probe:
                yield from self.move(pose, width)
                residual = self.tip.p[2] - z
                if residual >= 0.25 * probe:
                    self.result["touchdown"] = True
                    break
        else:
            reason = "touchdown_not_detected"

        self.ctx.phase = "sweep"
        for row, y in enumerate(rows):
            if reason:
                break
            x = center[0] + (half if row % 2 == 0 else -half)
            for corner in (np.array([xy[0], y]), np.array([x, y])):
                count = math.ceil(float(np.linalg.norm(corner - xy)) / 0.005)
                for i in range(1, count + 1):
                    point = xy + (corner - xy) * (i / count)
                    z = float(np.clip(z + 0.8 * (residual - preload), floor, entry.p[2]))
                    yield from self.move(Transform(np.r_[point, z], rotation), width)
                    actual = self.tip.p
                    residual = actual[2] - z
                    if np.linalg.norm(actual[:2] - point) > 0.01:
                        reason = "lateral_tracking_error"
                    elif residual < 0.1 * preload or residual > 2 * probe:
                        reason = "preload_lost"
                    if reason:
                        break
                if reason:
                    break
                xy = corner
            if not reason:
                self.result["passes"] += 1
        self.ctx.phase = "retreat"
        for pose in _line(self.tip, _at_z(self.tip, hover), 0.008):
            yield from self.move(pose, width)
        if reason:
            raise RuntimeError(reason)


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
            self._last_width = None
            self._closing_seen = False
            self._stable_ticks = 0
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
                # Compare only post-command readings. Without visible jaw
                # travel, keep the full dwell instead of assuming contact.
                if self._close_ticks and obs.gripper_width_m is not None:
                    width = float(obs.gripper_width_m[0])
                    if self._last_width is not None:
                        change = self._last_width - width
                        self._closing_seen |= change >= 0.0005
                        self._stable_ticks = self._stable_ticks + 1 if abs(change) < 0.0005 else 0
                    self._last_width = width
                else:
                    self._last_width = None
                    self._stable_ticks = 0
                settled = self._closing_seen and self._stable_ticks >= 2
                if self._close_ticks < 10 or (not settled and self._close_ticks < 12):
                    cmd = self._at_grasp.copy()
                    runtime._command_grip(cmd, grip_idx, self._close_width)
                    self._close_ticks += 1
                    return ControlOutput(cmd, done=False)
                runtime.ctx.phase = "carry"
                runtime.ctx.attached_radius_m = self._attached_radius
                self._stage = "lift"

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

    class SingleTick:
        """Bind without I/O. Resume only from the observation supplied by Pipeline."""

        spec: PrimitiveSpec
        motion_type: type[_TickMotion]

        def bind(self, hal: RobotHAL, params: dict[str, float]) -> None:
            self._hal = hal
            self._params = self.spec.validate(params, hal.capabilities)
            self._path = None

        def step(self, obs: RobotObservation, context: dict[str, Any]) -> ControlOutput:
            runtime.ctx.record_q(obs.q)
            symbols = context["symbols"]
            if self._path is None:
                if self.motion_type not in (_Articulate, _Mate):
                    runtime._socket_views.clear()
                self._motion = self.motion_type(runtime, self._hal, self._params, obs)
                self._path = self._motion.run(**symbols)
                self._last = obs.q.astype(float, copy=True)
            self._motion.obs = obs
            try:
                self._last = next(self._path)
            except StopIteration:
                runtime.history.append({
                    "op": self.spec.name, **symbols, **self._motion.result, "success": True,
                })
                runtime.ctx.phase = "idle" if self._params.get("release", 1) else "carry"
                return ControlOutput(self._last.copy(), mode="joint_pos", done=True)
            except (LookupError, ValueError, RuntimeError) as exc:
                runtime.history.append({
                    "op": self.spec.name, **symbols, **self._motion.result,
                    "success": False, "reason": str(exc),
                })
                raise
            return ControlOutput(self._last.copy(), mode="joint_pos", done=False)

    @registry.register
    class Articulate(SingleTick):
        motion_type = _Articulate
        spec = PrimitiveSpec(
            "articulate",
            "Pull (+mm) or close (-mm) a handle. mode_id 0 auto, 1 slider, 2 hinge.",
            {
                "target_mm": (-240.0, 240.0, 180.0),
                "mode_id": (0, 2, 0),
                "enable_screw_id": (0, 1, 1),
                "compliance": (0, 1, 1),
                "release": (0, 1, 1),
                "speed": (0.05, 1.0, 0.5),
            },
            required_caps=("joint_pos",),
            integer_params=("mode_id", "enable_screw_id", "compliance", "release"),
            arguments=("handle_id",),
        )

    @registry.register
    class Mate(SingleTick):
        motion_type = _Mate
        spec = PrimitiveSpec(
            "mate",
            "Insert a grasped peg using guarded contact, spiral search and compliant seating.",
            {
                "search_radius_mm": (0.0, 30.0, 15.0),
                "depth_mm": (5.0, 80.0, 32.0),
                "pitch_mm": (1.0, 6.0, 1.6),
                "spiral": (0, 1, 1),
                "compliance": (0, 1, 1),
                "release": (0, 1, 1),
                "speed": (0.05, 1.0, 0.5),
            },
            required_caps=("joint_pos",),
            integer_params=("spiral", "compliance", "release"),
            arguments=("socket_id",),
        )

    @registry.register
    class Push(SingleTick):
        motion_type = _Push
        spec = PrimitiveSpec(
            "push",
            "Move an object toward a target. mode_id 0 push, 1 pull, 2 poke, 3 tool_pull.",
            {
                "mode_id": (0, 3, 0),
                "strokes": (1, 10, 4),
                "tol_mm": (5.0, 100.0, 35.0),
                "speed": (0.05, 1.0, 0.5),
            },
            required_caps=("joint_pos",),
            integer_params=("mode_id", "strokes"),
            arguments=("object_id", "target_id"),
        )

    @registry.register
    class Upright(SingleTick):
        motion_type = _Upright
        spec = PrimitiveSpec(
            "upright",
            "Pinch and stand a fallen object with a quarter turn, then recheck visually.",
            {"squeeze_mm": (0.0, 15.0, 5.0), "speed": (0.05, 1.0, 0.5)},
            required_caps=("joint_pos",),
            arguments=("object_id",),
        )

    @registry.register
    class TraceSurface(SingleTick):
        motion_type = _TraceSurface
        spec = PrimitiveSpec(
            "trace_surface",
            "Touch down and sweep alternating rows centered on the target.",
            {
                "span_mm": (20.0, 300.0, 140.0),
                "passes": (1, 10, 3),
                "preload_mm": (0.0, 15.0, 4.0),
                "speed": (0.05, 1.0, 0.5),
            },
            required_caps=("joint_pos",),
            integer_params=("passes",),
            arguments=("target_id",),
        )

    return registry


__all__ = [
    "ManipulationRuntime",
    "manipulation_registry",
]
