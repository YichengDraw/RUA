"""Drop-in zero-privilege Universal Grasp & Place Engine.

Connects RobotHAL, auto-discovered RobotMorphology, online actuator/camera
self-calibration, real-noise RGB-D perception, 6-DoF grasp & stable placement
synthesis, 3D ESDF collision-free motion planning, live non-privileged recovery,
and Agent-composable MicroPolicies behind one lightweight facade.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from itertools import chain, pairwise
from time import monotonic_ns
from typing import Any

import numpy as np

from rua.calibration.actuators import OnlineActuatorCalibrator, OnlineWiringWatcher
from rua.calibration.camera import SelfCalibCamera
from rua.hal.contract import CameraFrame, RobotHAL, RobotObservation
from rua.morphology.kinematics import KinematicChain
from rua.planning.esdf import ESDFBuilder
from rua.planning.planner import MotionPlanner
from rua.primitives.base import PrimitiveRegistry
from rua.primitives.manipulation import (
    ManipulationRuntime,
    _directed_axis,
    _find_handle,
    _socket_object,
    _transit_margin,
    manipulation_registry,
    tcp_hand,
)
from rua.primitives.manipulation import _insertion_pose as _vertical_insertion_pose
from rua.recovery.engine import RecoveryStrategy
from rua.recovery.monitor import DisturbanceMonitor, MonitorConfig
from rua.types import (
    ActuatorMap,
    ArticulationTrace,
    CameraCalibration,
    GraspCandidate,
    MatingTrace,
    OccupancyESDF,
    PerceivedObject,
    PlaceCandidate,
    PushTrace,
    RobotMorphology,
    SceneSnapshot,
    Transform,
    normalize,
    rodrigues,
    rot_to_rotvec,
)


def _ms(start_ns: int) -> float:
    return (monotonic_ns() - start_ns) * 1e-6


_COLORS = frozenset({
    "black", "white", "gray", "red", "orange", "brown", "yellow",
    "green", "cyan", "blue", "purple", "pink", "magenta",
})


def _query_colors(query: str) -> set[str]:
    return set(re.findall(r"[a-z]+", query.lower().replace("grey", "gray"))) & _COLORS


def _query_matches(query: str, obj: PerceivedObject) -> bool:
    colors = _query_colors(query)
    return obj.confidence >= 0.5 and (not colors or obj.color_name in colors)


def _retry_cluster(
    scene: SceneSnapshot, query: str, previous: PerceivedObject, expected_xy: np.ndarray,
) -> PerceivedObject | None:
    """Match a partial view by its last measured hue, size and likely landing point."""
    if _query_colors(query) != {previous.color_name}:
        return None
    # Removing the gray component preserves hue under changing illumination.
    ref = previous.mean_rgb - np.mean(previous.mean_rgb)
    chroma = np.linalg.norm(ref)
    if chroma < 15:
        return None
    diameter = float(np.linalg.norm(previous.bbox_max - previous.bbox_min))
    nearest, distance = None, 2 * diameter
    for part in scene.objects:
        if len(part.points) < 6 or part.label in ("obstacle", "container"):
            continue
        if np.linalg.norm(part.bbox_max - part.bbox_min) > 1.5 * diameter:
            continue
        tint = part.mean_rgb - np.mean(part.mean_rgb)
        strength = np.linalg.norm(tint)
        if strength < 15 or tint @ ref < math.cos(math.radians(20)) * chroma * strength:
            continue
        delta = np.linalg.norm(part.obb_center[:2] - expected_xy)
        if delta < distance:
            nearest, distance = part, delta
    return nearest


class _MotionBlocked(RuntimeError):
    """No valid motion to the next waypoint."""


@dataclass
class EpisodeTrace:
    """Zero-privilege execution report with transparent stage timings and events."""

    success: bool
    steps: int
    total_s: float
    timings_ms: dict[str, float] = field(default_factory=dict)
    grasp_strategy: str = ""
    place_mode: str = ""
    grasp_score: float = 0.0
    place_clearance_m: float = 0.0
    min_plan_clearance_m: float = 0.0
    perceived_objects: int = 0
    grasp_candidates: int = 0
    reachable_grasps: int = 0
    disturbances: list[dict[str, Any]] = field(default_factory=list)
    recoveries: int = 0
    reason: str = ""
    request_to_ready_s: float | None = None
    request_to_action_s: float | None = None


class UniversalGraspPlaceEngine:
    """Sensor-only, live-physics universal grasp and place coordinator."""

    def __init__(
        self,
        hal: RobotHAL,
        morphology: RobotMorphology,
        *,
        enable_vfm: bool = False,
        enable_collision_planning: bool = True,
        enable_recovery: bool = True,
        grasp_strategy: str = "auto",
        esdf_voxel_m: float = 0.015,
        min_clearance_m: float = 0.008,
        max_step_rad: float = 0.14,
        max_recovery_attempts: int = 3,
        workspace_bounds: tuple[np.ndarray, np.ndarray] | None = None,
        monitor_config: MonitorConfig | None = None,
    ) -> None:
        if not hal.capabilities.live_physics:
            raise ValueError("UniversalGraspPlaceEngine requires a live_physics=True HAL")
        from rua.grasp import GraspSynthesizer, PlaceSynthesizer
        from rua.perception.scene import ScenePerceiver
        from rua.perception.vfm import OpenVocabGrounder

        self.hal = hal
        self.morphology = morphology
        self.chain = KinematicChain(morphology)
        self._tcp_hand = tcp_hand(morphology, self.chain)
        self.perceiver = ScenePerceiver(
            grounder=OpenVocabGrounder(enable_vfm=enable_vfm)
        )
        self.grasp_synth = GraspSynthesizer()
        self.place_synth = PlaceSynthesizer()
        self.planner = MotionPlanner(morphology)
        self.monitor = DisturbanceMonitor(
            monitor_config
            or MonitorConfig(
                effort_spike_threshold=150.0,
                stall_error_rad=0.25,
                stall_debounce_ticks=5,
                arm_dof=morphology.dof,
            )
        )
        self.recovery = RecoveryStrategy()
        self.actuator_map = ActuatorMap(
            permutation=np.arange(morphology.dof, dtype=int),
            signs=np.ones(morphology.dof, dtype=np.float64),
            gains=np.ones(morphology.dof, dtype=np.float64),
        )
        self.watcher = OnlineWiringWatcher(self.actuator_map)
        self._has_custom_wiring = False
        self.camera_calibs: dict[str, CameraCalibration] = {}

        self.enable_collision_planning = bool(enable_collision_planning)
        self.enable_recovery = bool(enable_recovery)
        self.grasp_strategy = grasp_strategy
        self.esdf_voxel_m = float(esdf_voxel_m)
        self.min_clearance_m = float(min_clearance_m)
        self.max_step_rad = max_step_rad
        self.max_recovery_attempts = int(max_recovery_attempts)
        self.workspace_bounds = workspace_bounds

        self.scene: SceneSnapshot | None = None
        self.esdf: OccupancyESDF | None = None
        self._steps = 0
        self._last_obs: RobotObservation | None = None
        self._last_cmd_arm: np.ndarray | None = None
        self._jaw_reversed: bool | None = None
        self._approach_path: np.ndarray | None = None
        self._preplace_q: np.ndarray | None = None
        self._step_limit: int | None = None
        self._first_action_ns: int | None = None
        self.last_trace: EpisodeTrace | None = None

        self.runtime = ManipulationRuntime(
            morphology=morphology,
            planner=self.planner,
            perceiver=self.perceiver,
            grasp_synthesizer=self.grasp_synth,
            place_synthesizer=self.place_synth,
            camera_calibrator=SelfCalibCamera,
            wiring_watcher=self.watcher,
            monitor=self.monitor,
            recovery=self.recovery,
            min_clearance_m=self.min_clearance_m,
        )

    @property
    def max_step_rad(self) -> float:
        return self._max_step_rad

    @max_step_rad.setter
    def max_step_rad(self, value: float) -> None:
        """Keep contact interpolation and settling in sync with joint speed."""
        self._max_step_rad = max(0.02, float(value))
        self._tick_scale = min(1.0, 0.14 / self._max_step_rad)

    def registry(self) -> PrimitiveRegistry:
        """Return an Agent-composable PrimitiveRegistry backed by this live engine."""
        return manipulation_registry(self.runtime)

    def _arm_q(self, obs: RobotObservation) -> np.ndarray:
        return np.asarray(obs.q[: self.morphology.dof], dtype=np.float64)

    def _pack_action(
        self,
        obs: RobotObservation,
        arm_q: np.ndarray,
        grip_width_m: float | None = None,
    ) -> np.ndarray:
        full = np.asarray(obs.q, dtype=np.float64).copy()
        n_arm = self.morphology.dof
        arm_target = np.clip(
            np.asarray(arm_q, dtype=np.float64).reshape(n_arm),
            self.morphology.lower_limits,
            self.morphology.upper_limits,
        )
        if self._has_custom_wiring and len(self.actuator_map.permutation) == n_arm:
            q_cur = self._arm_q(obs)
            logical_delta = arm_target - q_cur
            phys_delta = self.actuator_map.to_physical(logical_delta)
            full[:n_arm] = q_cur + phys_delta
        else:
            full[:n_arm] = arm_target

        if grip_width_m is not None:
            hand = self.morphology.hand
            jaw_idx = self.hal.capabilities.gripper_width_index
            indices = hand.hand_joint_indices
            samples = hand.aperture_samples_m
            joints = self.morphology.metadata.get("hand_q_samples")
            # A single encoder may be the physical hinge (radians), even
            # when the HAL also reports a separate gap measurement (metres).
            joint_channel = indices == (jaw_idx,) and (
                hand.kind == "hinge_jaw" or (joints is not None and samples is not None)
            )
            if jaw_idx is not None and 0 <= jaw_idx < len(full) and not joint_channel:
                full[jaw_idx] = float(
                    np.clip(grip_width_m, hand.min_aperture_m, hand.max_aperture_m)
                )
            elif indices and len(hand.open_ctrl):
                if self._jaw_reversed is None:
                    self._jaw_reversed = self._check_jaw_direction(obs)
                if self._jaw_reversed:
                    grip_width_m = hand.min_aperture_m + hand.max_aperture_m - grip_width_m
                if (joints is not None and samples is not None
                        and (joint_channel or len(hand.open_ctrl) != len(indices))):
                    # Joint-position commands include the passive linkage.
                    # Deduplicate repeated closed-zero samples (keeping full
                    # closure at order[0]) so interpolation is continuous with
                    # no step jump at zero aperture on 4-bar Robotiq hands.
                    order = np.argsort(samples, kind="stable")
                    s_sorted = np.asarray(samples)[order]
                    cal_sorted = np.asarray(joints)[order]
                    keep = np.r_[True, s_sorted[1:] > s_sorted[:-1] + 1e-9]
                    s_uniq = s_sorted[keep]
                    cal_uniq = cal_sorted[keep]
                    if grip_width_m <= s_uniq[0]:
                        cmd = cal_uniq[0]
                    else:
                        cmd = [np.interp(grip_width_m, s_uniq, column)
                               for column in cal_uniq.T]
                elif (hand.kind == "hinge_jaw" and samples is not None
                        and len(samples) > 1 and np.all(np.diff(samples) >= 0)):
                    # A hinged finger does not move linearly with aperture.
                    # Use its measured sweep between closed and open commands.
                    fraction = 0. if grip_width_m <= samples[0] else np.interp(
                        grip_width_m, samples, np.linspace(0., 1., len(samples))
                    )
                    cmd = hand.closed_ctrl + fraction * (hand.open_ctrl - hand.closed_ctrl)
                else:
                    cmd = hand.command_for_width(grip_width_m)
                if len(cmd) != len(indices):
                    indices = self.morphology.metadata.get("hand_channels", indices)
                for idx, val in zip(indices, cmd):
                    if 0 <= idx < len(full):
                        full[idx] = float(val)
            elif len(full) > n_arm:
                # Generic fallback: map normalized aperture fraction across remaining hand DoFs.
                span = max(hand.max_aperture_m - hand.min_aperture_m, 1e-6)
                frac = float(np.clip((grip_width_m - hand.min_aperture_m) / span, 0.0, 1.0))
                if len(hand.open_ctrl) == len(full) - n_arm:
                    full[n_arm:] = hand.closed_ctrl + frac * (hand.open_ctrl - hand.closed_ctrl)
                else:
                    full[n_arm:] = grip_width_m
        return full

    def _check_jaw_direction(self, obs: RobotObservation) -> bool:
        """Resolve opposing slide signs from the initial measured gap and encoders."""
        hand = self.morphology.hand
        indices = hand.hand_joint_indices
        if (hand.kind != "parallel_jaw" or obs.gripper_width_m is None
                or not np.size(obs.gripper_width_m) or len(indices) != len(hand.open_ctrl)
                or max(indices, default=-1) >= len(obs.q)):
            return False
        travel = hand.open_ctrl - hand.closed_ctrl
        span = hand.max_aperture_m - hand.min_aperture_m
        if span <= 0 or travel @ travel < 1e-12:
            return False
        sensed = (float(np.ravel(obs.gripper_width_m)[0]) - hand.min_aperture_m) / span
        joints = (obs.q[list(indices)] - hand.closed_ctrl) @ travel / (travel @ travel)
        # Require opposite ends of travel, not small calibration discrepancies.
        return abs(sensed - joints) > 0.7 and abs(sensed + joints - 1.0) < 0.15

    def _apply_camera_calibs(self, obs: RobotObservation) -> RobotObservation:
        if not self.camera_calibs or not obs.cameras:
            return obs
        updated = []
        changed = False
        for cam in obs.cameras:
            cal = self.camera_calibs.get(cam.name)
            if cal is not None:
                updated.append(
                    CameraFrame(
                        name=cam.name,
                        rgb=cam.rgb,
                        depth_m=cam.depth_m,
                        intrinsics=cal.intrinsics,
                        extrinsics=cal.extrinsics,
                        frame=cal.frame,
                        timestamp_ns=cam.timestamp_ns,
                    )
                )
                changed = True
            else:
                updated.append(cam)
        if not changed:
            return obs
        return RobotObservation(
            timestamp_ns=obs.timestamp_ns,
            q=obs.q,
            dq=obs.dq,
            effort=obs.effort,
            gripper_width_m=obs.gripper_width_m,
            tactile=obs.tactile,
            cameras=tuple(updated),
            control_hz=obs.control_hz,
        )

    def step_hal(
        self,
        obs: RobotObservation,
        arm_q: np.ndarray,
        *,
        grip_width_m: float | None = None,
        phase: str = "idle",
        check_monitor: bool = False,
    ) -> tuple[RobotObservation, Any]:
        if self._step_limit is not None and self._steps >= self._step_limit:
            raise _MotionBlocked("step_budget_exhausted")
        action = self._pack_action(obs, arm_q, grip_width_m)
        if self._steps == 0:
            self._first_action_ns = monotonic_ns()
        next_obs = self.hal.step(action, mode="joint_pos")
        self._steps += 1
        self._last_obs = next_obs
        self._last_cmd_arm = np.asarray(arm_q, dtype=np.float64).copy()
        event = None
        if check_monitor and self.enable_recovery:
            event = self.monitor.update(
                next_obs,
                last_action=action,
                action_mode="joint_pos",
                phase=phase,
                expected_width_m=None,
            )
        elif self.enable_recovery and phase in ("idle", "approach"):
            self.monitor.observe_free_effort(next_obs)
        return next_obs, event

    def calibrate_actuators(self, probe_amp: float = 0.04) -> ActuatorMap:
        """Identify scrambled or inverted actuator channels online via zero-mean probes."""
        t0 = monotonic_ns()
        amap = OnlineActuatorCalibrator.identify_from_hal(
            self.hal,
            n_channels=self.morphology.dof,
            probe_amp=probe_amp,
        )
        self.actuator_map = amap
        self._has_custom_wiring = True
        self.watcher = OnlineWiringWatcher(amap)
        self._steps += int(amap.probes_used)
        self.runtime.history.append(
            {"op": "calibrate_actuators", "ms": _ms(t0), "residual": amap.residual}
        )
        return amap

    def calibrate_fixed_camera(
        self,
        camera_name: str,
        *,
        n_poses: int = 4,
        extrinsics_init: np.ndarray | None = None,
    ) -> CameraCalibration:
        """Markerless self-calibration of an unknown fixed depth camera from robot motion."""
        obs = self.hal.observe()
        q0 = self._arm_q(obs)
        depth_frames = []
        q_samples = []
        intrinsics_init = None
        offsets = [
            np.zeros(self.morphology.dof),
            np.array([0.22 if i == 0 else (-0.15 if i == 1 else 0.0) for i in range(self.morphology.dof)]),
            np.array([-0.22 if i == 0 else (0.12 if i == 2 else 0.0) for i in range(self.morphology.dof)]),
            np.array([0.10 if i == 0 else (0.18 if i == 1 else -0.15 if i == 2 else 0.0) for i in range(self.morphology.dof)]),
        ][: max(2, n_poses)]
        for delta in offsets:
            q_tgt = np.clip(
                q0 + delta,
                self.morphology.lower_limits + 0.05,
                self.morphology.upper_limits - 0.05,
            )
            obs, _ = self._move_joint_linear(obs, q_tgt, grip_width_m=self.morphology.hand.max_aperture_m)
            for cam in obs.cameras:
                if cam.name == camera_name and cam.depth_m is not None:
                    depth_frames.append(cam.depth_m)
                    q_samples.append(self._arm_q(obs))
                    if intrinsics_init is None:
                        intrinsics_init = cam.intrinsics
                    if extrinsics_init is None:
                        extrinsics_init = cam.extrinsics
                    break
        # Return smoothly to starting posture
        obs, _ = self._move_joint_linear(obs, q0, grip_width_m=self.morphology.hand.max_aperture_m)
        calib = SelfCalibCamera.calibrate_fixed_depth(
            depth_frames,
            q_samples,
            self.morphology,
            intrinsics_init=intrinsics_init,
            extrinsics_init=extrinsics_init,
        )
        self.camera_calibs[camera_name] = calib
        return calib

    def perceive(
        self,
        obs: RobotObservation | None = None,
        *,
        build_esdf: bool = True,
        exclude_object_id: str | None = None,
        partial_view: bool = False,
    ) -> tuple[SceneSnapshot, float, float]:
        """Reconstruct zero-privilege 3D scene and optional ESDF from live RGB-D."""
        raw = self.hal.observe() if (obs is None or not obs.cameras) else obs
        obs = self._apply_camera_calibs(raw)
        q = self._arm_q(obs)
        t0 = monotonic_ns()
        tcp_tf, _ = self.chain.forward_kinematics(q)
        capsules = list(self.chain.link_capsules_world(q))
        # Sparse collision primitives can leave the joint housing between
        # consecutive arm links visible. Mask that connector in RGB-D only.
        links = self.morphology.capsules
        for i, (left, right) in enumerate(pairwise(links)):
            if not (0 <= left.link_index < right.link_index < self.morphology.dof):
                continue
            a, b, r = capsules[i]
            c, d, s = capsules[i + 1]
            start, end = min(
                ((x, y) for x in (a, b) for y in (c, d)),
                key=lambda pair: np.linalg.norm(pair[0] - pair[1]),
            )
            if np.linalg.norm(start - end) > min(r, s):
                capsules.append((start, end, min(r, s)))
        perceiver = self.perceiver
        if partial_view and hasattr(perceiver, "min_object_points"):
            # Keep the ordinary scene filter unchanged on subsequent requests.
            perceiver = copy(perceiver)
            perceiver.min_object_points = min(6, perceiver.min_object_points)
        snapshot = perceiver.perceive(
            obs,
            capsules_world=capsules,
            wrist_pose=tcp_tf,
            tool_axis_world=tcp_tf.R @ self._tcp_hand.approach_axis,
            workspace_bounds=self.workspace_bounds,
            **({"voxel_size": 0.002} if partial_view else {}),
        )
        perceive_ms = _ms(t0)

        esdf_ms = self._build_esdf(snapshot, exclude_object_id) if build_esdf else 0.0
        self.scene = snapshot
        self.monitor.set_table_baseline(snapshot.table_normal, snapshot.table_z_m)
        return snapshot, perceive_ms, esdf_ms

    def _build_esdf(self, snapshot: SceneSnapshot, exclude_object_id: str | None) -> float:
        """Build the distance field from the exact observation used for grounding."""
        start = monotonic_ns()
        parts = [snapshot.obstacle_points]
        parts.extend(o.points for o in snapshot.objects if o.object_id != exclude_object_id)
        self.esdf = ESDFBuilder.build(
            np.vstack(parts),
            table_z_m=snapshot.table_z_m,
            voxel_size=self.esdf_voxel_m,
            bounds=self.workspace_bounds,
        )
        return _ms(start)

    def _move_joint_linear(
        self,
        obs: RobotObservation,
        q_goal: np.ndarray,
        *,
        grip_width_m: float | None = None,
        phase: str = "approach",
        check_monitor: bool = False,
        settle_ticks: int = 3,
    ) -> tuple[RobotObservation, Any]:
        q_start = self._arm_q(obs)
        dist = float(np.linalg.norm(q_goal - q_start))
        step = self.max_step_rad * (0.6 if phase == "carry" else 1)
        n = max(1, math.ceil(dist / max(step, 0.02)))
        lag_limit = 0.6 * self.monitor.config.stall_error_rad if (phase == "carry" and check_monitor) else 0.0
        for k in range(1, n + 1):
            alpha = k / n
            q_cmd = q_start + alpha * (q_goal - q_start)
            obs, ev = self.step_hal(
                obs, q_cmd, grip_width_m=grip_width_m, phase=phase, check_monitor=check_monitor,
            )
            if ev is not None:
                return obs, ev
            if lag_limit > 0.0:
                waited = 0
                while float(np.max(np.abs(q_cmd - self._arm_q(obs)))) > lag_limit and waited < max(1, settle_ticks):
                    prev_q = self._arm_q(obs)
                    obs, ev = self.step_hal(
                        obs, q_cmd, grip_width_m=grip_width_m, phase=phase, check_monitor=check_monitor,
                    )
                    if ev is not None:
                        return obs, ev
                    waited += 1
                    if float(np.max(np.abs(self._arm_q(obs) - prev_q))) < 1e-4:
                        break
        if settle_ticks:
            settle_ticks = max(2, math.ceil(settle_ticks * self._tick_scale))
        for _ in range(settle_ticks):
            if np.max(np.abs(q_goal - self._arm_q(obs))) < 0.002:
                break
            obs, ev = self.step_hal(
                obs,
                q_goal,
                grip_width_m=grip_width_m,
                phase=phase,
                check_monitor=check_monitor,
            )
            if ev is not None:
                return obs, ev
        return obs, None

    def _execute_waypoints(
        self,
        obs: RobotObservation,
        waypoints: np.ndarray,
        *,
        grip_width_m: float | None = None,
        phase: str = "approach",
        check_monitor: bool = False,
        settle_ticks: int = 4,
    ) -> tuple[RobotObservation, Any]:
        # A direct plan also contains dense collision-check samples. Issue
        # commands at the controller's step size on each straight segment.
        if len(waypoints) > 2:
            steps = np.diff(waypoints, axis=0)
            directions = steps / np.maximum(np.linalg.norm(steps, axis=1, keepdims=True), 1e-10)
            bends = np.linalg.norm(np.diff(directions, axis=0), axis=1) > 1e-6
            waypoints = waypoints[np.r_[True, bends, True]]
        if len(waypoints) > 1 and np.allclose(waypoints[0], self._arm_q(obs)):
            waypoints = waypoints[1:]
        for idx, wp in enumerate(waypoints):
            is_last = idx == len(waypoints) - 1
            obs, ev = self._move_joint_linear(
                obs,
                wp,
                grip_width_m=grip_width_m,
                phase=phase,
                check_monitor=check_monitor,
                settle_ticks=settle_ticks if is_last else 0,
            )
            if ev is not None:
                return obs, ev
        return obs, None

    def _solve_ik_for_pose(
        self,
        pose: Transform,
        q_seed: np.ndarray,
        *,
        free_yaw: bool = False,
    ) -> tuple[np.ndarray, float, bool]:
        q_sol, pos_err, rot_err, ok = self.chain.inverse_kinematics(
            pose,
            q_seed,
            pos_tol=0.0015,
            rot_tol=0.04,
            max_iters=90,
            rot_weight=0.30,
            damping=0.02,
            free_yaw=free_yaw,
            restarts=4,
        )
        q_sol = self.planner.nearest_equivalent_q(q_sol, q_seed)
        if free_yaw:
            # A small translation error alone says nothing about tool tilt.
            actual = self.chain.forward_kinematics(q_sol)[0]
            axis = self._tcp_hand.approach_axis
            aligned = (actual.R @ axis) @ (pose.R @ axis) >= math.cos(0.04)
            return q_sol, pos_err, bool(pos_err < 0.005 and aligned)
        return q_sol, pos_err, bool(ok or (pos_err < 0.005 and rot_err < 0.08))

    def _plan_and_move(
        self,
        obs: RobotObservation,
        q_goal: np.ndarray,
        *,
        grip_width_m: float | None = None,
        phase: str = "approach",
        attached_radius_m: float = 0.0,
        check_monitor: bool = False,
        timings_ms: dict[str, float] | None = None,
    ) -> tuple[RobotObservation, float, Any]:
        q_start = self._arm_q(obs)
        # The IK seed can be a neutral posture or the grasp configuration.
        # Choose the branch for the actual start before checking any edges.
        if phase in ("approach", "carry"):
            q_goal = self.planner.nearest_equivalent_q(q_goal, q_start)
        min_clear = 1.0
        if self.enable_collision_planning and self.esdf is not None:
            t0 = monotonic_ns()
            start_clearance, goal_clearance = (self.planner.state_clearance(
                q, esdf=self.esdf, attached_radius_m=attached_radius_m
            ) for q in (q_start, q_goal))
            # A shallow graze may only relax the initial, receding samples.
            # Restore the requested scene margin for the rest of the path.
            margin = _transit_margin(
                self.min_clearance_m, math.inf if start_clearance < 0 else start_clearance,
                goal_clearance,
            )
            if phase == "idle" and start_clearance < 0 and (
                start_clearance < -0.004 or goal_clearance <= 0 or attached_radius_m > 0
                or grip_width_m is None or grip_width_m < self._tcp_hand.max_aperture_m - 0.001
            ):
                raise _MotionBlocked("no_safe_idle_path")
            traj = self.planner.plan(
                q_start,
                q_goal,
                esdf=self.esdf,
                min_clearance_m=margin,
                attached_radius_m=attached_radius_m,
                max_iters=450,
                step_rad=0.18,
                smooth=True,
            )
            min_clear = float(traj.min_clearance_m)
            waypoints = traj.waypoints if traj.success else None
            if phase == "approach":
                self._approach_path = waypoints
            elif (phase == "idle" and waypoints is None and self._approach_path is not None
                  and self.planner._within_limits(q_start) and self.planner._within_limits(q_goal)):
                # The return search can miss the corridor found on approach.
                # Check both new connections and the reversed path together.
                back = np.vstack((q_start, self._approach_path[::-1], q_goal))
                valid, min_clear = self.planner._path_clearance(
                    back, esdf=self.esdf, min_clearance_m=margin,
                    attached_radius_m=attached_radius_m, check_step=0.01, allow_escape=True,
                )
                if valid:
                    waypoints = back
            if timings_ms is not None:
                timings_ms["plan_ms"] = timings_ms.get("plan_ms", 0.0) + _ms(t0)
            if waypoints is None:
                raise _MotionBlocked(f"no_safe_{phase}_path")
        else:
            waypoints = np.vstack([q_start, q_goal])
        obs, ev = self._execute_waypoints(
            obs,
            waypoints,
            grip_width_m=grip_width_m,
            phase=phase,
            check_monitor=check_monitor,
        )
        return obs, min_clear, ev

    def _move_cartesian_linear(
        self,
        obs: RobotObservation,
        start_pose: Transform,
        goal_pose: Transform,
        *,
        n_waypoints: int = 5,
        grip_width_m: float | None = None,
        phase: str = "approach",
        check_monitor: bool = False,
        settle_ticks: int = 5,
    ) -> tuple[RobotObservation, Any]:
        """Track a straight SE(3) Cartesian segment (prevents curved joint arcs clipping object corners)."""
        drot = rot_to_rotvec(goal_pose.R @ start_pose.R.T)
        angle = float(np.linalg.norm(drot))
        axis = drot / angle if angle > 1e-8 else np.array([0.0, 0.0, 1.0])
        q_seed = self._arm_q(obs)
        # Scale Cartesian sampling together with the configured joint rate.
        n_waypoints = max(2, math.ceil(n_waypoints * self._tick_scale))
        # Solve the segment before issuing any commands. A failed lift can
        # then be shortened from the same measured pose, with the jaws loaded.
        targets = []
        for k in range(1, n_waypoints + 1):
            alpha = k / n_waypoints
            p_k = start_pose.p + alpha * (goal_pose.p - start_pose.p)
            R_k = (rodrigues(axis, alpha * angle) @ start_pose.R) if angle > 1e-8 else start_pose.R
            q_k, _, ok_k = self._solve_ik_for_pose(Transform(p_k, R_k), q_seed)
            if ok_k and phase == "carry" and np.max(np.abs(q_k - q_seed)) > 0.5:
                # Two accurate endpoints can straddle an elbow branch change.
                # Reject a large joint arc that leaves the straight lift.
                midpoint = self.chain.forward_kinematics((q_seed + q_k) * 0.5)[0]
                prev = targets[-1][0] if targets else start_pose.p
                ok_k = np.linalg.norm(midpoint.p - 0.5 * (prev + p_k)) <= 0.01
            if not ok_k:
                raise _MotionBlocked(f"unreachable_{phase}_waypoint")
            targets.append((p_k, q_k))
            q_seed = q_k
        for k, (p_k, q_k) in enumerate(targets, 1):
            is_last = k == n_waypoints
            obs, ev = self._move_joint_linear(
                obs,
                q_k,
                grip_width_m=grip_width_m,
                phase=phase,
                check_monitor=check_monitor,
                settle_ticks=settle_ticks if is_last else 0,
            )
            if ev is not None:
                return obs, ev
            if phase in ("approach", "place") and not is_last:
                # Lag bends a descent sideways even when commanded FK is
                # perfectly straight. Let the arm catch up before contact.
                for _ in range(int(4 * self._tick_scale)):
                    measured = self.chain.forward_kinematics(self._arm_q(obs))[0].p
                    if np.linalg.norm(measured - p_k) < 0.005:
                        break
                    obs, _ = self.step_hal(obs, q_k, grip_width_m=grip_width_m, phase=phase)
        return obs, None

    def _hold_grip(
        self,
        obs: RobotObservation,
        width_m: float,
        *,
        ticks: int = 10,
        phase: str = "approach",
    ) -> RobotObservation:
        q = self._arm_q(obs)
        if self._last_cmd_arm is not None and phase in ("place", "approach"):
            q = self._last_cmd_arm
        if phase == "place":
            ticks = max(3, math.ceil(ticks * self._tick_scale))
        previous = None
        stable = 0
        hand = self._tcp_hand
        cur_w = (float(np.ravel(obs.gripper_width_m)[0])
                 if obs.gripper_width_m is not None and np.size(obs.gripper_width_m) else None)
        if self._deadband_linkage and phase == "place" and cur_w is not None and width_m > cur_w + 0.005:
            # Dead-band 4-bar fingers sweep a wide arc; ramp smoothly from the
            # active holding command so curved pads peel away instead of flicking objects.
            start_w = min(cur_w, float(getattr(self, "_last_grip_cmd", cur_w)))
            ramp_steps = 5
            for gap in np.linspace(start_w, width_m, ramp_steps + 1)[1:]:
                obs, _ = self.step_hal(obs, q, grip_width_m=float(gap), phase=phase, check_monitor=False)
            self._last_grip_cmd = width_m
            for _ in range(max(3, ticks - ramp_steps)):
                obs, _ = self.step_hal(obs, q, grip_width_m=width_m, phase=phase, check_monitor=False)
                if obs.gripper_width_m is not None and np.size(obs.gripper_width_m):
                    width = float(np.ravel(obs.gripper_width_m)[0])
                    if abs(width - width_m) < 0.002:
                        break
                    stable = stable + 1 if previous is not None and abs(width - previous) < 0.0005 else 0
                    if stable >= 2 and width >= cur_w + 0.6 * (width_m - cur_w):
                        break
                    previous = width
            return obs
        closing_linkage = self._pivoting_jaw and width_m <= hand.min_aperture_m
        opening = (phase == "approach" and obs.gripper_width_m is not None
                   and obs.gripper_width_m.size and obs.gripper_width_m[0] < width_m)
        command = width_m
        if closing_linkage and obs.gripper_width_m is not None and obs.gripper_width_m.size:
            command = float(obs.gripper_width_m[0])
            ticks = max(ticks, math.ceil((command - width_m) * obs.control_hz / 0.5) + 2)
        if self._pivoting_jaw and not opening:
            # Closed-loop aperture guard: if open-loop linkage calibration leaves
            # the measured jaw >> requested gap (e.g., 4-bar 140mm Robotiq), trim
            # the internal command smoothly until the pads actually engage.
            cmd_floor = width_m
            for _ in range(ticks):
                command = max(cmd_floor, command - 0.5 / obs.control_hz)
                obs, _ = self.step_hal(obs, q, grip_width_m=command, phase=phase, check_monitor=False)
                if obs.gripper_width_m is not None and np.size(obs.gripper_width_m):
                    width = float(np.ravel(obs.gripper_width_m)[0])
                    if command > cmd_floor:
                        continue
                    if abs(width - width_m) < 0.001:
                        break
                    stable = stable + 1 if previous is not None and abs(width - previous) < 0.0005 else 0
                    not_closing = previous is not None and width >= previous - 0.002
                    tol = 0.006 if self._deadband_linkage else 0.035
                    if not_closing and width > width_m + tol and cmd_floor > hand.min_aperture_m:
                        cmd_floor = max(hand.min_aperture_m, cmd_floor - 0.008)
                        stable = 0
                        previous = width
                        continue
                    still_closed = width_m > hand.min_aperture_m and width <= hand.min_aperture_m + 0.001
                    if not still_closed and stable >= 2:
                        break
                    previous = width
            self._last_grip_cmd = cmd_floor
            return obs
        self._last_grip_cmd = width_m
        for _ in range(ticks):
            # Ramp the requested gap through contact, then hold the final
            # setpoint. A stationary pad during the ramp is not yet clamped.
            command = max(width_m, command - 0.5 / obs.control_hz)
            obs, _ = self.step_hal(obs, q, grip_width_m=command, phase=phase, check_monitor=False)
            if obs.gripper_width_m is not None and np.size(obs.gripper_width_m):
                width = float(np.ravel(obs.gripper_width_m)[0])
                if command > width_m:
                    continue
                if abs(width - width_m) < 0.001 or (opening and width >= 0.85 * width_m):
                    break
                stable = stable + 1 if previous is not None and abs(width - previous) < 0.0005 else 0
                still_closed = width_m > hand.min_aperture_m and width <= hand.min_aperture_m + 0.001
                if not still_closed and stable >= 2:
                    break
                previous = width
        return obs

    @property
    def _linked_jaw(self) -> bool:
        """Opposed drives with passive links or a pair of closing rotary drives."""
        hand = self._tcp_hand
        if hand.kind not in ("parallel_jaw", "hinge_jaw") or len(hand.open_ctrl) < 2:
            return False
        return len(hand.hand_joint_indices) > len(hand.open_ctrl) or (
            len(hand.closed_ctrl) == 2 and np.allclose(hand.open_ctrl, 0.)
            and np.all(hand.closed_ctrl != 0.)
        )

    @property
    def _pivoting_jaw(self) -> bool:
        return self._tcp_hand.kind == "hinge_jaw" or self._linked_jaw

    @property
    def _deadband_linkage(self) -> bool:
        """Linkage whose calibrated aperture saturates at min_aperture over multiple samples."""
        samples = self._tcp_hand.aperture_samples_m
        return (
            self._pivoting_jaw
            and samples is not None
            and int(np.count_nonzero(np.asarray(samples) <= self._tcp_hand.min_aperture_m + 1e-6)) >= 2
        )

    def _close_grasp(
        self, obs: RobotObservation, grasp: GraspCandidate, obj: PerceivedObject,
    ) -> tuple[RobotObservation, GraspCandidate]:
        """Ramp from the approach opening, then keep one gap for holding and loss detection."""
        from rua.grasp.grasp_synth import _span

        hand = self._tcp_hand
        if self._pivoting_jaw:
            floor = hand.min_aperture_m if self._deadband_linkage else hand.min_aperture_m + 0.005
            squeeze = 0.040 if self._deadband_linkage else 0.012
            ticks, hold_ticks = 5, 22
        elif hand.kind == "parallel_jaw" and hand.max_aperture_m <= 0.075:
            floor, squeeze, ticks, hold_ticks = hand.min_aperture_m, 0.060, 3, 22
        else:
            return self._hold_grip(obs, grasp.close_width_m, ticks=12), grasp

        axis = grasp.pose.R @ hand.closing_axis
        if grasp.strategy == "rim_pinch" and grasp.contact_points is not None:
            width = float(np.ptp(grasp.contact_points @ axis))
        else:
            width = _span(obj.points @ axis)
        target = min(grasp.width_m, max(floor, width - squeeze))
        q = self._last_cmd_arm if self._last_cmd_arm is not None else self._arm_q(obs)
        # Only the final setpoint can satisfy the stable-gap stopping test.
        for gap in np.linspace(grasp.width_m, target, ticks + 1)[1:-1]:
            obs, _ = self.step_hal(obs, q, grip_width_m=float(gap), phase="approach")
        obs = self._hold_grip(obs, target, ticks=hold_ticks)
        final_target = min(target, getattr(self, "_last_grip_cmd", target))
        return obs, replace(grasp, close_width_m=final_target)

    def _look_aside(
        self,
        obs: RobotObservation,
        start: Transform,
        angle: float,
        timings: dict[str, float],
    ) -> RobotObservation:
        """Move the tool laterally about the base to expose the work surface."""
        base = self.morphology.base_pose.p
        turn = rodrigues(np.array([0.0, 0.0, 1.0]), angle)
        p = base + turn @ (start.p - base)
        p[2] += self._tcp_hand.palm_radius_m
        q, _, ok = self._solve_ik_for_pose(Transform(p, turn @ start.R), self._arm_q(obs))
        if not ok:
            return obs
        try:
            obs, _, _ = self._plan_and_move(
                obs, q, grip_width_m=self._tcp_hand.max_aperture_m,
                phase="observe", timings_ms=timings,
            )
        except _MotionBlocked as error:
            if str(error) != "no_safe_observe_path":
                raise
        return obs

    def _locate(
        self,
        obs: RobotObservation,
        query: str,
        target_query: str | None,
        mode: str,
        timings: dict[str, float],
        retry: tuple[PerceivedObject, np.ndarray] | None = None,
    ) -> tuple[RobotObservation, SceneSnapshot, PerceivedObject, PerceivedObject | None]:
        """Require a distinct, color-consistent source and destination in one view."""
        start = self.chain.forward_kinematics(self._arm_q(obs))[0]
        views = (0.0, -0.36, 0.36)
        for index, angle in enumerate(views):
            if angle:
                t0 = monotonic_ns()
                obs = self._look_aside(obs, start, angle, timings)
                timings["active_look_ms"] = timings.get("active_look_ms", 0.0) + _ms(t0)
            # Retain more returns from a small exposed patch after a drop.
            snapshot, ms, _ = self.perceive(
                obs, build_esdf=False, partial_view=retry is not None,
            )
            timings["perceive_ms"] = timings.get("perceive_ms", 0.0) + ms
            obj = target = None
            if snapshot.objects:
                obj = self.perceiver.resolve_query(snapshot, query)
                if target_query:
                    target = self.perceiver.resolve_query(snapshot, target_query)
            if obj is None or not _query_matches(query, obj):
                obj = _retry_cluster(snapshot, query, *retry) if retry is not None else None
            found = (
                obj is not None
                and (mode != "stack" or len(snapshot.objects) >= 2)
                and (not target_query or (
                    target is not None and target.object_id != obj.object_id
                    and _query_matches(target_query, target)
                ))
            )
            if self.enable_collision_planning and (found or index + 1 < len(views)):
                ms = self._build_esdf(snapshot, obj.object_id if found else None)
                timings["esdf_ms"] = timings.get("esdf_ms", 0.0) + ms
            if found:
                return obs, snapshot, obj, target
        raise _MotionBlocked("unresolved_query" if snapshot.objects else "no_objects_perceived")

    def _arm_clearance(self, q: np.ndarray) -> float:
        """Check arm links during contact. The grasp sweep handles the fingers."""
        if not self.enable_collision_planning or self.esdf is None:
            return math.inf
        capsules = self.chain.link_capsules_world(q)
        arm = [cap for link, cap in zip(self.morphology.capsules, capsules)
               if 0 <= link.link_index < self.morphology.dof]
        if not arm:
            return math.inf
        a, b, r = map(np.asarray, zip(*arm))
        pts = np.linspace(a, b, 9).reshape(-1, 3)
        return float(np.min(ESDFBuilder.query_trilinear(self.esdf, pts).reshape(9, -1) - r))

    def _grasp_ik(
        self, grasp: GraspCandidate, q_cur: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        # For redundant arms, perturb the posture along a direction that
        # initially leaves the tool pose unchanged to swing the elbow clear.
        seeds = [q_cur]
        if len(q_cur) > 6 and self.enable_collision_planning:
            null = np.linalg.svd(self.chain.jacobian(q_cur))[2][-1]
            seeds.extend((q_cur + 1.4 * null, q_cur - 1.4 * null))
        elif len(q_cur) == 6:
            # The closest elbow branch can put the forearm below the table.
            # A neutral seed lets a non-redundant arm try the other branch.
            seeds.append((self.morphology.lower_limits + self.morphology.upper_limits) * 0.5)
        best = None
        best_travel = math.inf
        for seed in seeds:
            q, _, ok = self._solve_ik_for_pose(grasp.pose, seed)
            if not ok or self._arm_clearance(q) < 0:
                continue
            q_pre, _, ok = self._solve_ik_for_pose(grasp.pregrasp_pose, q)
            if not ok:
                continue
            if (self.enable_collision_planning and self.esdf is not None
                    and self.planner.state_clearance(q_pre, esdf=self.esdf) < 0):
                continue
            q_pre = self.planner.nearest_equivalent_q(q_pre, q_cur)
            q = self.planner.nearest_equivalent_q(q, q_pre)
            travel = np.linalg.norm(q_pre - q_cur) + np.linalg.norm(q - q_pre)
            if travel < best_travel:
                best, best_travel = (q_pre, q), travel
            # Only pay for another elbow branch on a long six-axis approach.
            if len(q_cur) != 6 or travel < math.pi:
                break
        return best

    @staticmethod
    def _hold_goal(
        shape: PerceivedObject, grasp: GraspCandidate, xyz: np.ndarray,
        table_z: float, radius: float,
    ) -> PlaceCandidate:
        """Translate the sensed object centre, preserving the grasp transform."""
        goal = Transform(xyz, shape.obb_axes)
        tcp = Transform(xyz + (grasp.pose.p - shape.obb_center), grasp.pose.R)
        # Approach a low goal from above so the swept payload clears the table.
        pre = tcp.p.copy()
        pre[2] = max(pre[2], table_z + radius + 0.02)
        return PlaceCandidate(
            object_pose=goal, tcp_pose=tcp, preplace_pose=Transform(pre, tcp.R),
            retreat_pose=tcp, mode="hold", score=1.0,
            clearance_m=float(xyz[2] - (shape.obb_center[2] - shape.bbox_min[2]) - table_z),
            support_z_m=table_z,
        )

    def _placement_options(
        self, places: list[PlaceCandidate], q_grasp: np.ndarray,
        *, target_yaw: float | None = None, support_normal: np.ndarray | None = None,
    ) -> Iterator[PlaceCandidate]:
        """Prefer synthesized poses. Relax only yaw on an unconstrained vertical delivery."""
        yield from places
        if target_yaw is not None or self.morphology.dof > 6:
            return
        axis = np.array([0., 0., 1.]) if support_normal is None else normalize(support_normal)
        tried = set()
        for place in places:
            if place.mode not in ("upright", "stack", "hold"):
                continue
            tcp = place.tcp_pose
            approach = tcp.R @ self._tcp_hand.approach_axis
            if abs(approach @ axis) < math.cos(0.04):
                continue
            # Get a feasible yaw at the limiting endpoint. Rotate the entire
            # transfer about the object, then recheck all waypoints with exact IK.
            for goal in (tcp, place.preplace_pose):
                # With a centred grasp, all twelve yaws give the same
                # position and tool axis to the yaw-free solver.
                key = tuple(np.round(np.r_[goal.p, goal.R @ self._tcp_hand.approach_axis], 6))
                if key in tried:
                    continue
                tried.add(key)
                q, _, ok = self._solve_ik_for_pose(goal, q_grasp, free_yaw=True)
                if not ok:
                    continue
                delta = self.chain.forward_kinematics(q)[0].R @ goal.R.T
                yaw = math.atan2(delta[1, 0] - delta[0, 1], delta[0, 0] + delta[1, 1])
                if abs(yaw) < 1e-4:
                    continue
                rot = rodrigues(axis, yaw)
                center = place.object_pose.p
                turn = Transform(center - rot @ center, rot)
                yield replace(
                    place, object_pose=turn @ place.object_pose, tcp_pose=turn @ tcp,
                    preplace_pose=turn @ place.preplace_pose,
                    retreat_pose=turn @ place.retreat_pose,
                )

    def _upright_options(
        self, places: list[PlaceCandidate], obj: PerceivedObject, grasp: GraspCandidate,
        snapshot: SceneSnapshot, q_grasp: np.ndarray, target_xy: np.ndarray | list[float] | None,
        target_yaw: float | None,
    ) -> Iterator[PlaceCandidate]:
        """Try checked upright poses, then recheck any off-grid yaw."""
        options = self._placement_options(
            places, q_grasp, target_yaw=target_yaw, support_normal=snapshot.table_normal,
        )
        for index, place in enumerate(options):
            if index < len(places):
                yield place
                continue
            # Free yaw rotates the footprint, including any off-centre grasp.
            turn = place.tcp_pose.R @ grasp.pose.R.T
            yaw = float(rot_to_rotvec(turn) @ normalize(snapshot.table_normal))
            matches = self.place_synth.synthesize(
                obj, grasp, snapshot, self._tcp_hand, mode="upright",
                target_xy=target_xy, target_yaw=yaw,
            )
            for candidate in matches:
                if (np.linalg.norm(candidate.object_pose.p - place.object_pose.p) < 0.001
                        and np.linalg.norm(rot_to_rotvec(
                            candidate.object_pose.R @ place.object_pose.R.T
                        )) < 0.04):
                    yield candidate
                    break

    def _loaded_placements(
        self, options: Iterator[PlaceCandidate], snapshot: SceneSnapshot,
        grasp: GraspCandidate, shape: PerceivedObject, radius: float, lift: float,
    ) -> Iterator[PlaceCandidate]:
        """Use the same arrival height for IK and execution, trying yaw before a lower lift."""
        lower = []
        for place in options:
            pre = place.preplace_pose
            if pre.p[2] <= place.tcp_pose.p[2] + 0.025:
                yield place  # Keep a low-ceiling lateral approach intact.
                continue
            z = self._carry_height(
                snapshot, grasp.pose.p, pre.p, radius, lift, shape.object_id,
                object_height_m=shape.height_m,
            )
            place = replace(place, preplace_pose=Transform(np.r_[pre.p[:2], z], pre.R))
            yield place
            alternative = self._lower_preplace(place, grasp, snapshot, radius)
            if alternative is not None:
                lower.append(alternative)
        yield from lower

    def _upright_transfers(
        self, places: list[PlaceCandidate], obj: PerceivedObject, grasp: GraspCandidate,
        snapshot: SceneSnapshot, q_grasp: np.ndarray, target_xy: np.ndarray | list[float] | None,
        target_yaw: float | None, shape: PerceivedObject, radius: float, lift: float,
    ) -> Iterator[PlaceCandidate]:
        straight = self._upright_options(places, obj, grasp, snapshot, q_grasp, target_xy, target_yaw)
        yield from self._loaded_placements(straight, snapshot, grasp, shape, radius, lift)
        if self.morphology.dof == 6 and target_yaw is None and places:
            synth = self.place_synth
            if not hasattr(synth, "tilted_upright"):
                return
            tilted = synth.tilted_upright(
                obj, grasp, snapshot, self._tcp_hand, places,
                base_xy=self.morphology.base_pose.p[:2],
            )
            yield from self._loaded_placements(iter(tilted), snapshot, grasp, shape, radius, lift)

    def _lower_preplace(
        self, place: PlaceCandidate, grasp: GraspCandidate, snapshot: SceneSnapshot, radius: float,
    ) -> PlaceCandidate | None:
        """Shorten a vertical transfer by 3 cm, leaving room for the payload."""
        pre = place.preplace_pose
        z = pre.p[2] - 0.03
        if (place.mode != "upright" or z < max(grasp.pose.p[2], place.tcp_pose.p[2]) + 0.03
                or z < place.support_z_m + radius + self.min_clearance_m + self.esdf_voxel_m):
            return None
        if not self.enable_collision_planning and z < self._crossing_height(
            snapshot, grasp.pose.p, pre.p, radius, grasp.object_id,
        ):
            return None
        lowered = Transform(np.r_[pre.p[:2], z], pre.R)
        retreat = place.retreat_pose
        if retreat.p[2] > z and np.allclose(retreat.p[:2], pre.p[:2]):
            retreat = Transform(lowered.p, retreat.R)
        return replace(place, preplace_pose=lowered, retreat_pose=retreat)

    def _placement_ik(
        self, place: PlaceCandidate, q_seed: np.ndarray, radius: float,
    ) -> np.ndarray | None:
        """Check loaded arrival, contact and withdrawal on the same IK branch."""
        q_pre, _, ok = self._solve_ik_for_pose(place.preplace_pose, q_seed)
        if not ok:
            return None
        if (self.enable_collision_planning and self.esdf is not None
                and self.planner.state_clearance(
                    q_pre, esdf=self.esdf, attached_radius_m=radius
                ) < 0):
            return None
        q_place, _, ok = self._solve_ik_for_pose(place.tcp_pose, q_pre)
        if not ok or self._arm_clearance(q_place) < 0:
            return None
        if place.mode != "hold" and not self._solve_ik_for_pose(place.retreat_pose, q_place)[2]:
            return None
        return q_pre

    def _carry_retries(
        self, place: PlaceCandidate, grasp: GraspCandidate, obj: PerceivedObject,
        snapshot: SceneSnapshot, radius: float, *, allow_yaw: bool, lift_failed: bool,
    ) -> Iterator[PlaceCandidate]:
        """Reuse the held grasp. Only a failed lift requires a lower source height."""
        lower = self._lower_preplace(place, grasp, snapshot, radius)
        if lower is not None:
            yield lower
        if not allow_yaw or (lift_failed and lower is None):
            return
        # A different wrist yaw can open an elbow corridor during transit.
        # Keep the same support face, object centre and grasp transform.
        normal = normalize(snapshot.table_normal)
        for other in self.place_synth.synthesize(
            obj, grasp, snapshot, self._tcp_hand, mode="upright", target_xy=place.object_pose.p[:2],
        ):
            turn = other.object_pose.R @ place.object_pose.R.T
            if (np.linalg.norm(turn @ normal - normal) > 1e-4 or np.allclose(turn, np.eye(3))
                    or other.preplace_pose.p[2] <= other.tcp_pose.p[2] + 0.025):
                continue
            pre = other.preplace_pose
            z = place.preplace_pose.p[2]
            other = replace(other, preplace_pose=Transform(np.r_[pre.p[:2], z], pre.R))
            if lift_failed:
                other = self._lower_preplace(other, grasp, snapshot, radius)
                if other is None:
                    continue
            yield other

    def _select_transfer(
        self,
        obj: PerceivedObject,
        snapshot: SceneSnapshot,
        q_cur: np.ndarray,
        *,
        mode: str,
        target_xy: np.ndarray | list[float] | None,
        target_xyz: np.ndarray | None = None,
        target_yaw: float | None = None,
        lift_height_m: float = 0.09,
        target: PerceivedObject | None,
        region_bounds: tuple[np.ndarray, np.ndarray] | None,
        timings: dict[str, float],
        attempt: int,
    ) -> tuple[GraspCandidate, np.ndarray, PlaceCandidate, float]:
        """Choose a reachable grasp together with its release and withdrawal."""
        from rua.grasp.grasp_synth import _grasp_geometry
        from rua.grasp.place_synth import UPRIGHT_YAW_COUNT

        hand = self._tcp_hand
        start = monotonic_ns()
        tcp = self.chain.forward_kinematics(q_cur)[0]
        strategy = self.grasp_strategy
        filters = [strategy]
        if mode == "support" and strategy in ("auto", "all"):
            filters = ["side_pinch", "antipodal_6dof", "top_pinch"]
        reason = "no_ik_feasible_grasp"
        trace = self.last_trace
        if trace is not None:
            trace.grasp_candidates = trace.reachable_grasps = 0
        for strategy_filter in filters:
            candidates = self.grasp_synth.synthesize(
                obj, snapshot, hand, strategy_filter=strategy_filter,
                max_candidates=24, standoff_m=0.075 if mode == "support" else 0.105,
            )
            if trace is not None:
                trace.grasp_candidates += len(candidates)
            # Parallel jaws can exchange fingers. Start with the smaller
            # rotation so the wrist stays away from joint limits.
            if hand.kind == "parallel_jaw":
                half_turn = rodrigues(hand.approach_axis, math.pi)
                pairs = []
                for g in candidates:
                    other = replace(
                        g, pose=Transform(g.pose.p, g.pose.R @ half_turn),
                        pregrasp_pose=Transform(g.pregrasp_pose.p, g.pregrasp_pose.R @ half_turn),
                    )
                    pairs.extend(sorted((g, other), key=lambda v: -np.trace(tcp.R.T @ v.pose.R)))
                candidates = pairs
            if candidates and attempt:
                offset = (2 if hand.kind == "parallel_jaw" else 1) * attempt % len(candidates)
                candidates = candidates[offset:] + candidates[:offset]
            pair_size = 2 if hand.kind == "parallel_jaw" else 1
            for i in range(0, len(candidates), pair_size):
                reachable = []
                for candidate in candidates[i:i + pair_size]:
                    ik = self._grasp_ik(candidate, q_cur)
                    if ik is not None:
                        travel = np.linalg.norm(ik[0] - q_cur) + np.linalg.norm(ik[1] - ik[0])
                        reachable.append((travel, candidate, *ik))
                        if travel < 2.0:
                            break
                if not reachable:
                    continue
                if trace is not None:
                    trace.reachable_grasps += 1
                _, g, q_pre, q_grasp = min(reachable, key=lambda item: item[0])
                timings["grasp_synth_ms"] = timings.get("grasp_synth_ms", 0.0) + _ms(start)
                start = monotonic_ns()
                shape = _grasp_geometry(obj, snapshot.table_z_m)
                if mode == "hold" and shape.bbox_min[2] > snapshot.table_z_m:
                    # A camera above a tall object may see only the cap. Extend
                    # the payload down to its observed support for transport,
                    # without moving the grasp off the visible contact patch.
                    bottom = shape.bbox_min.copy()
                    bottom[2] = max((
                        other.bbox_max[2] for other in snapshot.objects
                        if other.object_id != obj.object_id and other.bbox_max[2] <= bottom[2]
                        and np.all(other.bbox_min[:2] <= shape.obb_center[:2])
                        and np.all(other.bbox_max[:2] >= shape.obb_center[:2])
                    ), default=snapshot.table_z_m)
                    shape = replace(shape, bbox_min=bottom, obb_center=(bottom + shape.bbox_max) * 0.5)
                extent = np.maximum(abs(shape.bbox_min - g.pose.p), abs(shape.bbox_max - g.pose.p))
                radius = float(np.linalg.norm(extent))
                if mode == "hold":
                    places = [self._hold_goal(shape, g, target_xyz, snapshot.table_z_m, radius)]
                else:
                    places = self.place_synth.synthesize(
                        obj, g, snapshot, hand, mode=mode, target_xy=target_xy,
                        target_object=target, region_bounds=region_bounds,
                        max_candidates=UPRIGHT_YAW_COUNT if mode == "upright" else 8,
                        **({"target_yaw": target_yaw} if target_yaw is not None else {}),
                    )
                reason = "no_ik_feasible_placement" if places else "no_stable_placement"
                if mode == "upright":
                    options = self._upright_transfers(
                        places, obj, g, snapshot, q_grasp, target_xy, target_yaw,
                        shape, radius, lift_height_m,
                    )
                else:
                    options = self._placement_options(places, q_grasp, target_yaw=target_yaw)
                for p in options:
                    if self.enable_collision_planning and self.esdf is not None and mode == "support":
                        lift = Transform(np.array([*g.pose.p[:2], p.preplace_pose.p[2]]), g.pose.R)
                        q_lift, _, ok = self._solve_ik_for_pose(lift, q_grasp)
                        if not ok or self.planner.state_clearance(
                            q_lift, esdf=self.esdf, attached_radius_m=radius
                        ) < 0:
                            continue
                    q_pp = self._placement_ik(p, q_grasp, radius)
                    if q_pp is None:
                        continue
                    # Redundant arms can reach the same pose with a different
                    # elbow configuration. Retain the one checked with payload.
                    self._preplace_q = q_pp
                    timings["place_synth_ms"] = timings.get("place_synth_ms", 0.0) + _ms(start)
                    return g, q_pre, p, radius
                timings["place_synth_ms"] = timings.get("place_synth_ms", 0.0) + _ms(start)
                start = monotonic_ns()
        timings["grasp_synth_ms"] = timings.get("grasp_synth_ms", 0.0) + _ms(start)
        raise _MotionBlocked(reason)

    def _carry_height(
        self,
        snapshot: SceneSnapshot,
        start: np.ndarray,
        end: np.ndarray,
        radius: float,
        lift: float,
        carried_id: str,
        *,
        object_height_m: float | None = None,
        tabletop: bool = True,
    ) -> float:
        """Bound tabletop lifts. The loaded planner routes around taller obstacles."""
        if object_height_m is None:
            object_height_m = next((
                o.height_m for o in snapshot.objects if o.object_id == carried_id
            ), 0.0) if self.enable_collision_planning else 0.0
        floor = snapshot.table_z_m + max(0.11, object_height_m + radius + 0.03)
        height = max(start[2] + lift, end[2], floor)
        ceiling = snapshot.table_z_m + min(0.22, max(0.11, object_height_m + 0.08))
        if tabletop:
            height = min(height, ceiling)
            if self.enable_collision_planning and height == ceiling:
                return float(max(start[2], height))
        over = self._crossing_height(snapshot, start, end, radius, carried_id)
        # Without a planner the straight sweep must clear obstacles vertically.
        if tabletop and self.enable_collision_planning:
            over = min(over, ceiling)
        return float(max(start[2], height, over))

    def _crossing_height(
        self, snapshot: SceneSnapshot, start: np.ndarray, end: np.ndarray,
        radius: float, carried_id: str,
    ) -> float:
        """Height needed to cross the sensed objects and static points in a straight line."""
        pts = np.vstack([snapshot.obstacle_points] + [
            obj.points for obj in snapshot.objects if obj.object_id != carried_id
        ])
        delta = end[:2] - start[:2]
        if len(pts) and delta @ delta > 1e-8:
            t = np.clip((pts[:, :2] - start[:2]) @ delta / (delta @ delta), 0, 1)
            dist = np.linalg.norm(pts[:, :2] - start[:2] - t[:, None] * delta, axis=1)
            margin = radius + self.min_clearance_m + self.esdf_voxel_m
            crossing = pts[(dist <= margin) & (t > 0) & (t < 1)]
            if len(crossing):
                return float(np.max(crossing[:, 2])) + margin
        return snapshot.table_z_m

    def _empty_grasp(self, obs: RobotObservation, grasp: GraspCandidate) -> bool:
        width = obs.gripper_width_m
        if width is None or not np.size(width) or self._tcp_hand.kind not in ("parallel_jaw", "hinge_jaw"):
            return False
        # An unobstructed jaw can also settle at a nonzero commanded gap.
        limit = max(self._tcp_hand.min_aperture_m, grasp.close_width_m)
        gap = float(np.ravel(width)[0])
        return gap <= limit + 0.003 or (self._pivoting_jaw and gap >= grasp.width_m - 0.001)

    def _lift_payload(
        self, obs: RobotObservation, start: Transform, height: float, grip: float,
    ) -> tuple[RobotObservation, Any]:
        lift = Transform(np.r_[start.p[:2], height], start.R)
        return self._move_cartesian_linear(
            obs, start, lift, n_waypoints=max(5, math.ceil((height - start.p[2]) / 0.018)),
            grip_width_m=grip, phase="carry", check_monitor=True, settle_ticks=5,
        )

    def pick_and_place(
        self,
        object_query: str = "object",
        *,
        target_xy: np.ndarray | list[float] | None = None,
        target_xyz: np.ndarray | list[float] | None = None,
        target_yaw: float | None = None,
        target_query: str | None = None,
        place_mode: str = "upright",
        region_bounds: tuple[np.ndarray, np.ndarray] | None = None,
        lift_height_m: float = 0.09,
        max_steps: int = 400,
    ) -> EpisodeTrace:
        """Pick and release, or hold the sensed object centre at world-frame target_xyz.

        For upright placement, target_yaw specifies a rotation in radians
        about the support normal. Omit it to let the arm choose a reachable yaw.
        Readiness measures time to the first feasible grasp and placement.
        A viewpoint adjustment can dispatch an action before that pair is ready.
        """
        started = monotonic_ns()
        self._steps = 0
        self._first_action_ns = None
        self._last_cmd_arm = None
        self._approach_path = None
        self._step_limit = max_steps
        mode = place_mode.strip().lower()
        if target_yaw is not None and (mode == "hold" or not math.isfinite(target_yaw)):
            raise ValueError("target_yaw requires a finite placement angle in radians")
        if mode == "hold":
            target_xyz = np.asarray(target_xyz, dtype=np.float64)
            if target_xyz.shape != (3,) or not np.isfinite(target_xyz).all():
                raise ValueError("hold requires a finite target_xyz in metres")
            if target_query is not None or target_xy is not None:
                raise ValueError("hold takes a single destination, target_xyz")
        elif target_xyz is not None:
            raise ValueError("target_xyz requires place_mode='hold'")
        hand = self._tcp_hand
        trace = EpisodeTrace(False, 0, 0.0, place_mode=mode)
        # A native task may stop inside hal.step as soon as it succeeds.
        # Retain the partial sensor-side trace for that external scorer.
        self.last_trace = trace
        timings = trace.timings_ms
        budget = self.max_recovery_attempts if self.enable_recovery else 0
        clearances: list[float] = []

        def record(key: str, start: int) -> None:
            timings[key] = timings.get(key, 0.0) + _ms(start)

        def tcp_pose() -> Transform:
            return self.chain.forward_kinematics(self._arm_q(obs))[0]

        try:
            obs = self.hal.observe()
            retry = None
            for attempt in range(budget + 1):
                trace.recoveries = attempt
                obs, snapshot, obj, target = self._locate(
                    obs, object_query, target_query, mode, timings, retry
                )
                trace.perceived_objects = len(snapshot.objects)
                q_view = self._arm_q(obs).copy()
                self._preplace_q = None
                grasp, q_pre, place, radius = self._select_transfer(
                    obj, snapshot, q_view, mode=mode, target_xy=target_xy, target_xyz=target_xyz,
                    target_yaw=target_yaw, lift_height_m=lift_height_m,
                    target=target, region_bounds=region_bounds, timings=timings, attempt=attempt,
                )
                if trace.request_to_ready_s is None:
                    trace.request_to_ready_s = _ms(started) * 1e-3
                trace.grasp_strategy = grasp.strategy
                trace.grasp_score = float(grasp.score)
                trace.place_clearance_m = float(place.clearance_m)
                t = monotonic_ns()
                approach_w = hand.max_aperture_m if self._pivoting_jaw else grasp.width_m
                width = obs.gripper_width_m
                if width is not None and np.size(width) and width[0] <= hand.min_aperture_m + 0.001:
                    obs = self._hold_grip(obs, hand.max_aperture_m, ticks=8)
                elif width is None or not np.size(width) or np.min(width) < 0.85 * grasp.width_m:
                    obs = self._hold_grip(obs, approach_w, ticks=5)
                obs, clr, _ = self._plan_and_move(
                    obs, q_pre, grip_width_m=approach_w, timings_ms=timings
                )
                clearances.append(clr)
                obs, _ = self._move_cartesian_linear(
                    obs, tcp_pose(), grasp.pose, n_waypoints=7,
                    grip_width_m=approach_w, settle_ticks=6,
                )
                record("approach_ms", t)
                t = monotonic_ns()
                obs, grasp = self._close_grasp(obs, grasp, obj)
                grip = grasp.close_width_m
                # With one pad higher than the other, the object can still
                # rotate into alignment after the first stationary jaw reading.
                if abs((grasp.pose.R @ hand.closing_axis)[2]) > 0.2:
                    for _ in range(math.ceil(5 * self._tick_scale)):
                        obs, _ = self.step_hal(
                            obs, self._last_cmd_arm, grip_width_m=grip, phase="approach",
                        )
                record("close_ms", t)
                failure = "empty_grasp" if self._empty_grasp(obs, grasp) else ""
                phase = "close"
                ev = None
                if not failure:
                    self.monitor.reset()
                    self.monitor.set_table_baseline(snapshot.table_normal, snapshot.table_z_m)
                    phase = "lift"
                    t = monotonic_ns()
                    start = tcp_pose()
                    pre = place.preplace_pose
                    vertical = mode == "upright" and pre.p[2] > place.tcp_pose.p[2] + 0.025
                    height = pre.p[2] if vertical else self._carry_height(
                        snapshot, start.p, pre.p, radius, lift_height_m, obj.object_id,
                        object_height_m=obj.height_m, tabletop=mode == "upright",
                    )
                    try:
                        obs, ev = self._lift_payload(obs, start, height, grip)
                    except _MotionBlocked as error:
                        if not vertical or str(error) != "unreachable_carry_waypoint":
                            raise
                        for lower in self._carry_retries(
                            place, grasp, obj, snapshot, radius,
                            allow_yaw=target_yaw is None, lift_failed=True,
                        ):
                            self._preplace_q = self._placement_ik(lower, self._arm_q(obs), radius)
                            if self._preplace_q is not None:
                                break
                        else:
                            raise
                        place, height = lower, lower.preplace_pose.p[2]
                        obs, ev = self._lift_payload(obs, start, height, grip)
                    record("lift_ms", t)
                    if ev is not None:
                        failure = ev.kind
                    elif self._empty_grasp(obs, grasp):
                        failure = "lost_grasp"
                if not failure:
                    phase = "carry"
                    t = monotonic_ns()
                    pre = place.preplace_pose
                    if mode == "upright" and self._preplace_q is not None:
                        q_dest = self._preplace_q
                    else:
                        if height > pre.p[2] and pre.p[2] > place.tcp_pose.p[2] + 0.025:
                            pre = Transform(np.array([*pre.p[:2], height]), pre.R)
                        q_dest, _, ok = self._solve_ik_for_pose(pre, self._arm_q(obs))
                        if not ok:
                            raise _MotionBlocked("unreachable_transport")
                    alternatives = self._carry_retries(
                        place, grasp, obj, snapshot, radius,
                        allow_yaw=target_yaw is None, lift_failed=False,
                    ) if vertical else ()
                    for other in chain((place,), alternatives):
                        if other is not place:
                            q_dest = self._placement_ik(other, self._arm_q(obs), radius)
                            if q_dest is None:
                                continue
                        try:
                            obs, clr, ev = self._plan_and_move(
                                obs, q_dest, grip_width_m=grip, phase=phase, attached_radius_m=radius,
                                check_monitor=True, timings_ms=timings,
                            )
                        except _MotionBlocked as error:
                            if str(error) != "no_safe_carry_path":
                                raise
                            continue
                        place = other
                        break
                    else:
                        raise _MotionBlocked("no_safe_carry_path")
                    trace.place_clearance_m = float(place.clearance_m)
                    clearances.append(clr)
                    record("carry_ms", t)
                    if ev is not None:
                        failure = ev.kind
                    elif self._empty_grasp(obs, grasp):
                        failure = "lost_grasp"
                if failure:
                    event = {"kind": failure, "step": self._steps, "phase": phase,
                             "command_width_m": float(grip)}
                    if ev is not None:
                        event["detail"] = ev.detail
                    if obs.gripper_width_m is not None and obs.gripper_width_m.size:
                        event["width_m"] = float(obs.gripper_width_m[0])
                    if phase != "close":
                        estimate = (tcp_pose() @ grasp.pose.inv()).apply(obj.obb_center)
                        event["estimated_xy_m"] = estimate[:2].tolist()
                        retry = (obj, estimate[:2])
                    else:
                        retry = None
                    trace.disturbances.append(event)
                    t = monotonic_ns()
                    obs = self._hold_grip(obs, hand.max_aperture_m, ticks=6, phase="idle")
                    q_idle = q_view
                    if getattr(self.morphology, "hand", self._tcp_hand).approach_axis[2] < -0.9:
                        # The wrist's local -Z can point down. Clear the table
                        # in world +Z before starting the open-jaw return plan.
                        start = tcp_pose()
                        up = Transform(start.p + [0., 0., 0.06], start.R)
                        obs, _ = self._move_cartesian_linear(
                            obs, start, up, grip_width_m=hand.max_aperture_m, phase="idle",
                        )
                        if self.morphology.home_q is not None:
                            q_idle = self.morphology.home_q
                    elif phase == "close":
                        obs, _ = self._move_cartesian_linear(
                            obs, tcp_pose(), grasp.pregrasp_pose,
                            grip_width_m=hand.max_aperture_m, phase="idle",
                        )
                    if attempt == budget:
                        trace.reason = failure if phase == "close" else f"disturbance_{failure}_during_{phase}"
                        record("recover_ms", t)
                        break
                    obs, _, _ = self._plan_and_move(
                        obs, q_idle, grip_width_m=hand.max_aperture_m,
                        phase="idle", timings_ms=timings,
                    )
                    record("recover_ms", t)
                    continue

                if mode == "hold":
                    t = monotonic_ns()
                    if np.linalg.norm(tcp_pose().p - place.tcp_pose.p) > 0.003:
                        obs, _ = self._move_cartesian_linear(
                            obs, tcp_pose(), place.tcp_pose, grip_width_m=grip, phase="carry",
                        )
                    # Keep the last Cartesian target and grip active while the
                    # arm settles. Only encoders determine controller completion.
                    for _ in range(5):
                        obs, _ = self.step_hal(obs, self._last_cmd_arm, grip_width_m=grip, phase="carry")
                        if np.linalg.norm(obs.dq[: self.morphology.dof]) < 0.05:
                            break
                    record("hold_ms", t)
                    if self._empty_grasp(obs, grasp):
                        trace.reason = "lost_grasp"
                    elif np.linalg.norm(tcp_pose().p - place.tcp_pose.p) > 0.01:
                        trace.reason = "hold_position_error"
                    else:
                        trace.success = True
                        trace.reason = "holding"
                    break

                # Lower or insert with the selected orientation and withdraw
                # along the same opening, keeping the release stationary.
                t = monotonic_ns()
                start = tcp_pose()
                obs, _ = self._move_cartesian_linear(
                    obs, start, place.tcp_pose, grip_width_m=grip, phase="place",
                    n_waypoints=max(6, math.ceil(np.linalg.norm(start.p - place.tcp_pose.p) / 0.016)),
                    settle_ticks=5,
                )
                obs = self._hold_grip(obs, hand.max_aperture_m, ticks=10, phase="place")
                record("place_ms", t)
                t = monotonic_ns()
                obs, _ = self._move_cartesian_linear(
                    obs, tcp_pose(), place.retreat_pose, grip_width_m=hand.max_aperture_m,
                    phase="idle", settle_ticks=5,
                )
                record("retreat_ms", t)
                trace.success = True
                trace.reason = "completed"
                break
        except _MotionBlocked as error:
            trace.reason = str(error)
        finally:
            self._step_limit = None
        trace.steps = self._steps
        if self._first_action_ns is not None:
            trace.request_to_action_s = (self._first_action_ns - started) * 1e-9
        trace.total_s = _ms(started) * 1e-3
        trace.min_plan_clearance_m = min(clearances, default=0.0)
        if self.scene is not None:
            trace.perceived_objects = len(self.scene.objects)
        return trace

    def articulate(
        self,
        handle_query: str = "handle",
        target_displacement: float = 0.18,
        *,
        mode: str = "auto",
        direction_hint: np.ndarray | None = None,
        approach_and_grasp: bool = True,
        enable_screw_id: bool = True,
        enable_compliance: bool = True,
        release_after: bool = True,
        max_steps: int = 260,
    ) -> ArticulationTrace:
        """Pull (+) or push (-) in metres, or radians for explicit revolute targets."""
        from rua.articulation import ArticulationController, ScrewAxisIdentifier

        started = monotonic_ns()
        axes = self.runtime.ctx.metadata.setdefault("screw_axes", {})
        prior = axes.get(handle_query)
        if prior is not None and mode not in ("auto", prior.joint_type):
            prior = None
        sign = -1 if target_displacement < 0 else 1
        controller_type = ArticulationController
        if prior is not None and enable_screw_id:
            # execute() accepts positive travel. Reuse the measured screw at
            # the new grasp, then allow its normal three-tick online refits.
            class SeededIdentifier(ScrewAxisIdentifier):
                @staticmethod
                def fit(poses, **kwargs):
                    if len(poses) == 1:
                        return _directed_axis(prior, poses[0], sign)
                    return ScrewAxisIdentifier.fit(poses, **kwargs)

            class KnownAxisController(ArticulationController):
                def _probe(self, servo, hint, close):
                    return hint, [servo.pose]

            controller_type = KnownAxisController

        controller = controller_type(
            self.chain, self.morphology, planner=self.planner if self.enable_collision_planning else None,
            perceiver=self.perceiver,
        )
        obs = self.hal.observe()
        scene, ms, _ = self.perceive(obs, build_esdf=False)
        wrist = self.chain.forward_kinematics(self._arm_q(obs))[0]
        try:
            pose, width = _find_handle(
                controller, scene, handle_query, self._apply_camera_calibs(obs), wrist,
            )
        except (ValueError, LookupError) as exc:
            return ArticulationTrace(
                False, 0, _ms(started) * 1e-3, mode, prior, 0., target_displacement,
                reason=str(exc), timings_ms={"perceive": ms},
            )
        if prior is not None:
            direction_hint = ScrewAxisIdentifier.tangent_at(prior, pose)
            if enable_screw_id:
                controller.identifier = SeededIdentifier()
        direction = -pose.R[:, 2] if direction_hint is None else np.asarray(direction_hint)
        trace = controller.execute(
            self.hal, pose, target_displacement=abs(target_displacement), mode=mode,
            initial_direction_hint=sign * direction, approach_and_grasp=approach_and_grasp,
            handle_width_m=width, enable_screw_id=enable_screw_id,
            enable_compliance=enable_compliance, release_after=release_after, max_steps=max_steps,
        )
        estimate = trace.axis_estimate
        if estimate is not None:
            if sign < 0:
                estimate = prior or _directed_axis(estimate, pose, sign)
            if trace.success or estimate.confidence > 0:
                axes[handle_query] = estimate
        return replace(
            trace, target_displacement=sign * trace.target_displacement,
            displacement_achieved=sign * trace.displacement_achieved,
            axis_estimate=estimate,
            total_s=_ms(started) * 1e-3, timings_ms={"perceive": ms, **trace.timings_ms},
        )

    def _select_object(self, scene: SceneSnapshot, query: str) -> PerceivedObject:
        try:
            return scene.by_id(query)
        except KeyError:
            obj = self.perceiver.resolve_query(scene, query)
            if obj is None or not _query_matches(query, obj):
                raise LookupError(f"unresolved object {query!r}")
            return obj

    @property
    def _coupled_jaw(self) -> bool:
        hand = self.morphology.hand
        meta = self.morphology.metadata
        return hand.kind == "parallel_jaw" and (
            meta.get("tendon_driven", False)
            or (len(hand.open_ctrl) == 1 and len(hand.hand_joint_indices) > 1
                and "hand_q_samples" in meta)
        )

    def _pad_to_tcp(self) -> Transform:
        """Center a coupled jaw whose calibrated TCP lies on one of several pads."""
        if not self._coupled_jaw:
            return Transform.identity()
        q = np.zeros(self.chain.dof)
        tcp = self.chain.forward_kinematics(q)[0]
        wrist = self.chain.forward_kinematics(q, tcp_local=np.zeros(3))[0].p
        caps = self.chain.link_capsules_world(q)
        pads = np.array([(a + b) / 2 for c, (a, b, _) in zip(self.morphology.capsules, caps)
                         if c.link_index == self.chain.dof])
        if len(pads) < 2:
            return Transform.identity()
        projection = (pads - wrist) @ tcp.R[:, 2]
        faces = pads[projection >= projection.max() - 0.25 * self.morphology.hand.pad_depth_m]
        if len(faces) < 2:
            return Transform.identity()
        center = faces.mean(axis=0)
        if (center - wrist) @ tcp.R[:, 2] <= 0:
            return Transform.identity()
        z = normalize(center - wrist)
        x = normalize(np.cross(tcp.R[:, 1], z))
        pad = Transform(center, np.column_stack((x, np.cross(z, x), z)))
        return pad.inv() @ tcp

    def _pinch_and_lift(
        self, obs: RobotObservation, scene: SceneSnapshot, obj: PerceivedObject,
        *, tool: bool, squeeze_m: float, clearance_z: float, max_steps: int,
        insert_axis: np.ndarray | None = None,
    ) -> Transform:
        """Pinch the shaft or upper peg. Return the measured TCP *before* lifting."""
        hand = self._tcp_hand
        points = obj.points
        horizontal = insert_axis is not None and abs(insert_axis[2]) < 0.5
        coupled = not tool and self._coupled_jaw
        q = self._arm_q(obs)
        if len(points) < 3:
            raise _MotionBlocked("insufficient_grasp_points")
        # Select the straight end of a bent tool. Refit the shaft without
        # the hook, then measure width locally at the grasp section.
        if tool:
            xy = points[:, :2] - obj.centroid[:2]
            shaft = np.linalg.eigh(xy.T @ xy)[1][:, -1]
            along = xy @ shaft
            across = xy @ np.array([-shaft[1], shaft[0]])
            lo, hi = np.percentile(along, [1, 99])
            band = 0.25 * (hi - lo)
            if np.ptp(across[along <= lo + band]) > np.ptp(across[along >= hi - band]):
                along, lo, hi = -along, -hi, -lo
                shaft = -shaft
            body = xy[along <= hi - band]
            if np.ptp(body @ shaft) > band:
                body = body - body.mean(axis=0)
                refined = np.linalg.eigh(body.T @ body)[1][:, -1]
                shaft = refined if refined @ shaft >= 0 else -refined
                along = xy @ shaft
                lo, hi = np.percentile(along, [1, 99])
                band = 0.25 * (hi - lo)
            handle = lo + band
            section = points[abs(along - handle) <= 0.45 * band]
            points = section if len(section) >= 3 else points[along <= handle]
            height = 0.5 * (scene.table_z_m + obj.bbox_max[2])
        else:
            # Pinch across the two observed faces, including rotated square pegs.
            minor, major, w_min, w_max = self.grasp_synth._horizontal_obb_axes(points)
            if not horizontal and w_max < 1.1 * w_min:
                wrist = self.chain.forward_kinematics(q)[0]
                major = max((minor, major), key=lambda axis: abs(axis @ wrist.R[:, 0]))
            if horizontal and major @ insert_axis < 0:
                major = -major
            shaft = major[:2]
            height = obj.bbox_min[2] + 0.70 * obj.height_m
            if horizontal:
                height = 0.5 * (scene.table_z_m + np.percentile(points[:, 2], 98))
            elif coupled:
                # A compliant transmission needs enough overlap to keep
                # the peg between the pads throughout the lift.
                top = np.percentile(points[:, 2], 98)
                height = max(top - 0.75 * hand.pad_depth_m,
                             scene.table_z_m + 0.55 * (top - scene.table_z_m))
        x = np.r_[shaft, 0.]
        down = np.array([0., 0., -1.])
        rotation = np.column_stack((x, np.cross(down, x), down))
        lo, hi = np.percentile(points @ rotation, [2, 98], axis=0)
        center = rotation @ ((lo + hi) / 2)
        if tool:
            center[:2] += shaft * (handle - (center[:2] - obj.centroid[:2]) @ shaft)
        elif horizontal:
            # Leave the entering end exposed beyond the fingers while staying
            # close enough to the shaft COM to prevent cantilever droop on lift.
            length = hi[0] - lo[0]
            center -= x * length * (0.08 if length > 2 * (hi[1] - lo[1]) else 0.13)
        center[2] = height
        if not tool:
            local = points[np.abs((points - center) @ x) <= 0.025]
            # Some views return only the two end faces.
            section = local if len(local) >= 3 else points
            jaw = rotation[:, 1]
            lo[1], hi[1] = np.percentile(section @ jaw, [5, 95])
            center += jaw * (0.5 * (hi[1] + lo[1]) - center @ jaw)
        width = float(hi[1] - lo[1])
        if not hand.min_aperture_m < width <= hand.max_aperture_m:
            raise _MotionBlocked("aperture_mismatch")
        opened = min(width + 0.025, hand.max_aperture_m)
        squeeze = max(squeeze_m, 0.014) if squeeze_m > 0 else 0.0
        closed = max(hand.min_aperture_m, width - squeeze)
        pregrasp_z = max(float(center[2]) + 0.08, float(obj.bbox_max[2]) + 0.075)
        pregrasp_p = np.array([center[0], center[1], pregrasp_z], dtype=np.float64)
        grasp = GraspCandidate(
            Transform(center, rotation), Transform(pregrasp_p, rotation),
            opened, closed, 0., 0., 0., 0., "top_pinch", object_id=obj.object_id,
        )
        if self.enable_collision_planning:
            self._build_esdf(scene, obj.object_id)
        pad_to_tcp = self._pad_to_tcp() if coupled else Transform.identity()
        for candidate in self.runtime._jaw_orientations(grasp, q):
            if coupled:
                candidate = replace(candidate, pose=candidate.pose @ pad_to_tcp,
                                    pregrasp_pose=candidate.pregrasp_pose @ pad_to_tcp)
            ik = self._grasp_ik(candidate, q)
            if ik is not None:
                grasp = candidate
                break
        else:
            raise _MotionBlocked("unreachable_grasp")

        self._step_limit = max_steps
        self._last_cmd_arm = None
        ctx = self.runtime.ctx
        previous_step = self.max_step_rad
        try:
            # Open in transit without sweeping through tall standing objects.
            self.max_step_rad = max(previous_step, 0.24)
            ctx.active_grasp = None
            ctx.metadata.pop("active_tool", None)
            if self.enable_collision_planning and float(obj.bbox_max[2] - scene.table_z_m) > 0.06:
                self._build_esdf(scene, None)
                if self.planner.state_clearance(ik[0], esdf=self.esdf) < 0.002:
                    self._build_esdf(scene, obj.object_id)
            obs, _, _ = self._plan_and_move(obs, ik[0], grip_width_m=opened)
            if self.enable_collision_planning:
                self._build_esdf(scene, obj.object_id)
            if obs.gripper_width_m is not None and obs.gripper_width_m[0] < opened - 0.001:
                obs = self._hold_grip(obs, opened, ticks=3)
            obs, _ = self._move_cartesian_linear(
                obs, grasp.pregrasp_pose, grasp.pose, grip_width_m=opened, n_waypoints=8,
            )
            obs = self._hold_grip(obs, closed)
            gap = float(obs.gripper_width_m[0]) if obs.gripper_width_m is not None else closed
            if obs.gripper_width_m is not None and gap <= closed + 0.0003:
                # A free gripper can also reach a nonzero setpoint exactly.
                # Test for physical opposition before lifting the workpiece.
                obs = self._hold_grip(obs, hand.min_aperture_m, ticks=4)
                gap = float(obs.gripper_width_m[0])
                if gap <= hand.min_aperture_m + 0.002:
                    raise _MotionBlocked("lost_grasp")
                closed = min(closed, gap - 0.002)
            tcp = self.chain.forward_kinematics(self._arm_q(obs), tcp_local=hand.tcp_at(gap))[0]
            if np.linalg.norm(tcp.p - grasp.pose.p) > 0.015:
                raise _MotionBlocked("grasp_stalled")
            tip_below_tcp_m = tcp.p[2] - obj.bbox_min[2]
            lift_z = max(tcp.p[2] + 0.08, clearance_z + tip_below_tcp_m)
            lift = Transform(np.r_[tcp.p[:2], lift_z], tcp.R)
            obs, _ = self._move_cartesian_linear(
                obs, tcp, lift, grip_width_m=closed, phase="carry",
                n_waypoints=math.ceil((lift.p[2] - tcp.p[2]) / 0.015),
                settle_ticks=3,
            )
            if self.chain.forward_kinematics(self._arm_q(obs))[0].p[2] < lift.p[2] - 0.025:
                raise _MotionBlocked("lift_stalled")
            # A fully closed, unloaded jaw can otherwise mimic a perfect insertion.
            if (obs.gripper_width_m is not None
                    and obs.gripper_width_m[0] <= hand.min_aperture_m + 0.002):
                raise _MotionBlocked("lost_grasp")
        finally:
            self.max_step_rad = previous_step
            self._step_limit = None
        ctx.active_grasp = replace(grasp, pose=tcp, close_width_m=closed)
        ctx.target_object_id = obj.object_id
        ctx.scene = scene
        return tcp

    def _insertion_pose(
        self, center: np.ndarray, n_axis: np.ndarray, tcp: Transform,
        peg: PerceivedObject | None, *, socket: PerceivedObject | None = None,
        obs: RobotObservation | None = None, target_depth_m: float = 0.,
        table_z_m: float | None = None,
    ) -> Transform:
        """Carry the tool's measured tip and shaft through each candidate wrist rotation."""
        from rua.mating.controller import STANDOFF_M, _joint_layout, _mating_ik

        n = normalize(n_axis)
        if peg is None or abs(n[2]) >= 0.5:
            pad_to_tcp = self._pad_to_tcp() if peg is not None else Transform.identity()
            pad = tcp @ pad_to_tcp.inv()
            pose = _vertical_insertion_pose(center, n, pad, peg)
            if peg is None or socket is None:
                return pose @ pad_to_tcp
            # Even a small yaw error can block a square peg at a square rim.
            # Match the nearest equivalent pair of faces before touching down.
            _, edge, narrow, wide = self.grasp_synth._horizontal_obb_axes(peg.points)
            _, rim, short, long = self.grasp_synth._horizontal_obb_axes(socket.points)
            if wide <= 1.3 * narrow and long <= 1.3 * short:
                yaw = math.atan2(np.cross(edge, rim)[2], edge @ rim)
                yaw = math.remainder(yaw, math.pi / 2)
                turn = rodrigues(n, math.copysign(1., n[2]) * yaw)
                pose = Transform(pose.p, turn @ pose.R)
            return pose @ pad_to_tcp

        # The object was lying on the table. The jaw may have been reversed
        # by the grasp IK, so derive the tool frame from the observed shaft.
        down = np.array([0., 0., -1.])
        _, shaft, _, _ = self.grasp_synth._horizontal_obb_axes(peg.points)
        lo, hi = np.percentile(peg.points @ shaft, [0.5, 99.5])
        along = (lo + hi) / 2 - tcp.p @ shaft
        forward = along if abs(along) > 0.04 * (hi - lo) else shaft @ n
        if forward < 0:
            shaft, hi = -shaft, -lo
        side = np.cross(down, shaft)
        source = np.column_stack((shaft, side, down))
        transverse = np.percentile(peg.points @ source[:, 1:], [5, 95], axis=0).mean(axis=0)
        if table_z_m is not None:
            # A tabletop camera often misses the underside entirely.
            transverse[1] = -0.5 * (table_z_m + np.percentile(peg.points[:, 2], 98))
        tip_tcp = tcp.inv().apply(source @ np.r_[hi, transverse])
        jaw = normalize(np.cross(down, n))
        aligned = np.column_stack((n, jaw, np.cross(n, jaw))) @ source.T @ tcp.R

        if obs is None:
            obs = self.hal.observe()
        arm = _joint_layout(self.hal, self.morphology)[0]
        width = obs.gripper_width_m
        local = self.morphology.hand.tcp_at(float(width[0])) if width is not None else None
        # Keep the first choice upright. Try the square symmetries before
        # smaller rolls. Each candidate must work on one continuous IK branch.
        for tilt in (0, 15, -15):
            for roll in (0, 90, 180, 270):
                rotation = rodrigues(n, math.radians(roll + tilt)) @ aligned
                pose = Transform(center - rotation @ tip_tcp, rotation)
                standoff = Transform(pose.p - STANDOFF_M * n, rotation)
                q = _mating_ik(self.chain, standoff, obs.q[arm], local, restarts=3)
                if q is None:
                    continue
                q = _mating_ik(self.chain, pose, q, local)
                if q is None:
                    continue
                if target_depth_m > 0:
                    seated = Transform(pose.p + target_depth_m * n, rotation)
                    if _mating_ik(self.chain, seated, q, local) is None:
                        continue
                return pose
        raise _MotionBlocked("ik_unreachable")

    def _carry_peg(self, obs: RobotObservation, target: Transform, max_steps: int) -> None:
        """Limit loaded transit speed for compliant tendon drives before settling."""
        from rua.mating.controller import _mating_ik

        hand = self.morphology.hand
        gap = obs.gripper_width_m
        local = hand.tcp_at(float(gap[0])) if gap is not None else None
        start = self._arm_q(obs)
        goal = _mating_ik(self.chain, target, start, local, restarts=3)
        if goal is None:
            raise _MotionBlocked("ik_unreachable")
        tcp = self.chain.forward_kinematics(start, tcp_local=local)[0]
        distance = float(np.linalg.norm(tcp.p - target.p))
        limits = np.array([j.max_velocity for j in self.morphology.arm_joints]) / obs.control_hz
        ticks = max(1, math.ceil(distance * obs.control_hz / 0.070),
                    math.ceil(np.max(np.abs(goal - start) / np.minimum(limits, self.max_step_rad))))
        for i in range(1, ticks + 1):
            if self._steps >= max_steps:
                raise _MotionBlocked("step_budget_exhausted")
            obs, _ = self.step_hal(obs, start + (goal - start) * (i / ticks),
                                   grip_width_m=hand.min_aperture_m, phase="carry")
            if obs.gripper_width_m is not None and obs.gripper_width_m[0] <= hand.min_aperture_m + 0.002:
                self.runtime.ctx.active_grasp = None
                raise _MotionBlocked("lost_grasp")

    def mate(
        self,
        peg_query: str = "red",
        socket_query: str = "socket",
        *,
        insert_axis: Sequence[float] = (0.0, 0.0, -1.0),
        target_depth_m: float = 0.032,
        search_radius_m: float = 0.015,
        spiral_pitch_m: float | None = None,
        preload_m: float = 0.006,
        chamfer_tilt_deg: float = 0.0,
        squeeze_m: float = 0.004,
        enable_spiral_search: bool = True,
        enable_compliance: bool = True,
        already_grasped: bool = False,
        release_after: bool = True,
        max_steps: int = 320,
        scene: SceneSnapshot | None = None,
        socket_entry: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> MatingTrace:
        """Align the held peg tip with the observed rim and seat it under feedback.

        For an externally held peg with no visible shaft or saved grasp, the
        supplied robot TCP must already be at the tip in insertion orientation.
        Pass the current RGB-D scene and its fitted (center, axis) when the
        caller already resolved both IDs and localized the rim in that frame.
        """
        from rua.mating import (
            CompliantMatingController,
            estimate_socket_entry_from_cloud,
        )
        from rua.mating.controller import STANDOFF_M, _joint_layout

        started = monotonic_ns()
        self._steps = 0
        obs = self.hal.observe()
        ms = 0.
        if scene is None:
            scene, ms, _ = self.perceive(obs, build_esdf=False)
        ctx = self.runtime.ctx
        try:
            peg_id = ""
            if already_grasped:
                held = ctx.active_grasp
                if held is not None:
                    # IDs can be reassigned on the next RGB-D reconstruction.
                    # Retain the original object solely for the grasp offset.
                    peg = self.runtime._resolve_object(held.object_id or ctx.target_object_id)
                    tcp = held.pose
                else:
                    arm = _joint_layout(self.hal, self.morphology)[0]
                    widths = obs.gripper_width_m
                    local = self.morphology.hand.tcp_at(float(widths[0])) if widths is not None else None
                    tcp = self.chain.forward_kinematics(obs.q[arm], tcp_local=local)[0]
                    # Externally held tools may expose a TCP at the tip.
                    peg = None
                    if len(scene.objects) > 1:
                        try:
                            peg = self._select_object(scene, peg_query)
                            peg_id = peg.object_id
                        except LookupError:
                            pass
            else:
                peg = self._select_object(scene, peg_query)
                peg_id = peg.object_id
            socket = _socket_object(scene, socket_query, peg_id, self.perceiver)
            if socket_entry is None:
                center, n_axis = estimate_socket_entry_from_cloud(
                    socket.points, insert_axis_hint=np.asarray(insert_axis, dtype=float),
                )
                if abs(n_axis[2]) < 0.35 and obs.cameras:
                    from rua.mating.spiral_search import refine_socket_entry_from_face_cameras

                    refined = refine_socket_entry_from_face_cameras(
                        obs.cameras, center, n_axis, paired_slots=False,
                    )
                    if refined is not None:
                        center = refined
            else:
                center, n_axis = np.asarray(socket_entry[0]), normalize(socket_entry[1])
            if not already_grasped:
                side = abs(n_axis[2]) < 0.5
                eff_squeeze = (
                    max(squeeze_m, self.morphology.hand.max_aperture_m)
                    if (side and target_depth_m > 0.05)
                    else squeeze_m
                )
                tcp = self._pinch_and_lift(
                    obs, scene, peg, tool=False, squeeze_m=eff_squeeze,
                    clearance_z=center[2] if side else socket.bbox_max[2] + 0.045,
                    max_steps=max_steps, insert_axis=normalize(np.asarray(insert_axis)),
                )
                obs = self._last_obs
            if self._steps >= max_steps:
                raise _MotionBlocked("step_budget_exhausted")
            entry_pose = self._insertion_pose(
                center, n_axis, tcp, peg, socket=socket, obs=obs, target_depth_m=target_depth_m,
                table_z_m=None if already_grasped else scene.table_z_m,
            )
            if not already_grasped and self._coupled_jaw:
                standoff = Transform(entry_pose.p - STANDOFF_M * n_axis, entry_pose.R)
                self._carry_peg(obs, standoff, max_steps)
        except (LookupError, _MotionBlocked, ValueError) as exc:
            return MatingTrace(
                False, self._steps, _ms(started) * 1e-3, False, 0, np.zeros(2), 0.,
                reason=str(exc), timings_ms={"perceive": ms},
            )
        setup_ms = _ms(started)
        trace = CompliantMatingController(self.chain, self.morphology).execute(
            self.hal, entry_pose, insert_axis=n_axis, target_depth_m=target_depth_m,
            search_radius_m=search_radius_m, spiral_pitch_m=spiral_pitch_m, preload_m=preload_m,
            chamfer_tilt_deg=chamfer_tilt_deg, enable_spiral_search=enable_spiral_search,
            enable_compliance=enable_compliance, release_after=release_after,
            max_steps=max_steps - self._steps,
        )
        if (trace.success and release_after) or trace.reason == "lost_grasp":
            ctx.active_grasp = None
            ctx.attached_radius_m = 0.
        return replace(
            trace, steps=self._steps + trace.steps, total_s=_ms(started) * 1e-3,
            timings_ms={"perceive": ms, "prepare": setup_ms - ms, **trace.timings_ms},
        )

    def push_object(
        self,
        object_query: str,
        target_xy: Sequence[float],
        *,
        target_yaw: float | None = None,
        mode: str = "push",
        closed_loop: bool = True,
        max_strokes: int = 6,
        stroke_m: float = 0.09,
        pos_tol_m: float = 0.035,
        yaw_tol_rad: float = 0.25,
        max_steps: int = 260,
    ) -> PushTrace:
        """Reacquire the requested object between planar strokes."""
        from rua.nonprehensile import PlanarPushingController

        return PlanarPushingController(self.chain, self.morphology).push_to_goal(
            self.hal, self.perceiver, lambda scene: self._select_object(scene, object_query),
            np.asarray(target_xy), target_yaw=target_yaw, mode=mode, closed_loop=closed_loop,
            max_strokes=max_strokes, stroke_m=stroke_m, pos_tol_m=pos_tol_m,
            yaw_tol_rad=yaw_tol_rad, max_steps=max_steps,
        )

    def use_tool(
        self,
        tool_query: str,
        object_query: str,
        target_xy: Sequence[float],
        *,
        mode: str = "tool_pull",
        max_strokes: int = 6,
        stroke_m: float = 0.09,
        pos_tol_m: float = 0.04,
        max_steps: int = 320,
    ) -> PushTrace:
        """Calibrate an observed tool in the grasp frame and move its tip."""
        from rua.nonprehensile import PlanarPushingController, ToolFrameAdapter

        started = monotonic_ns()
        self._steps = 0
        obs = self.hal.observe()
        scene, ms, _ = self.perceive(obs, build_esdf=False)
        try:
            tool = self._select_object(scene, tool_query)
            grasp = self._pinch_and_lift(
                obs, scene, tool, tool=True, squeeze_m=0.004,
                clearance_z=scene.table_z_m + 0.10, max_steps=max_steps,
            )
            spec = ToolFrameAdapter.estimate_from_object(tool, grasp)
            # With only two end faces visible, the proximal PCA can fit a
            # cross-section. Resolve that ambiguity using the measured ends.
            if abs(spec.shaft_axis_tcp[0]) < 0.5:
                local = grasp.inv().apply(tool.points)
                x = local[:, 0]
                span = np.ptp(x)
                if span > 2 * np.max(np.ptp(local[:, 1:], axis=0)) and (
                    np.minimum(x - x.min(), x.max() - x).max() < 0.1 * span
                ):
                    sign = 1. if x.max() > -x.min() else -1.
                    far = local[sign * x > sign * (x.max() + x.min()) / 2]
                    tip = far.mean(axis=0)
                    shaft = np.array([sign, 0., 0.])
                    y = np.array([0., 1., 0.])
                    rotation = np.column_stack((y, np.cross(shaft, y), shaft))
                    spec = replace(
                        spec, T_tcp_to_tip=Transform(tip, rotation), shaft_axis_tcp=shaft,
                        tip_radius_m=float(np.max(np.linalg.norm(far - tip, axis=1))),
                        hook_offset_tcp=np.zeros(3),
                    )
            self.runtime.ctx.metadata["active_tool"] = spec
            if self._steps >= max_steps:
                raise _MotionBlocked("step_budget_exhausted")
        except (LookupError, _MotionBlocked, ValueError) as exc:
            return PushTrace(
                False, self._steps, _ms(started) * 1e-3, mode, math.inf, math.inf,
                reason=str(exc), timings_ms={"perceive": ms},
            )
        setup_ms = _ms(started)
        trace = PlanarPushingController(self.chain, self.morphology).push_to_goal(
            self.hal, self.perceiver, lambda scene: self._select_object(scene, object_query),
            np.asarray(target_xy), tool_spec=spec, mode=mode, max_strokes=max_strokes,
            stroke_m=stroke_m, pos_tol_m=pos_tol_m, max_steps=max_steps - self._steps,
        )
        return replace(
            trace, steps=self._steps + trace.steps, total_s=_ms(started) * 1e-3,
            timings_ms={"perceive": ms, "prepare": setup_ms - ms, **trace.timings_ms},
        )

    def upright_object(
        self, object_query: str, *, squeeze_m: float = 0.005, max_steps: int = 220,
    ) -> PushTrace:
        """Stand a fallen object and recheck it in the next RGB-D view."""
        from rua.nonprehensile import ExtrinsicUprightController

        return ExtrinsicUprightController(self.chain, self.morphology).upright(
            self.hal, self.perceiver, lambda scene: self._select_object(scene, object_query),
            squeeze_m=squeeze_m, max_steps=max_steps,
        )

    def trace_surface(
        self,
        center_xy: Sequence[float],
        span_xy: Sequence[float] = (0.14, 0.14),
        *,
        n_passes: int = 3,
        preload_m: float = 0.004,
        max_steps: int = 220,
    ) -> PushTrace:
        """Follow alternating rows against the observed support plane."""
        from rua.nonprehensile import PlanarPushingController

        started = monotonic_ns()
        scene, ms, _ = self.perceive(self.hal.observe(), build_esdf=False)
        trace = PlanarPushingController(self.chain, self.morphology).trace_surface(
            self.hal, np.asarray(center_xy), np.asarray(span_xy), surface_z_m=scene.table_z_m,
            n_passes=n_passes, preload_m=preload_m, max_steps=max_steps,
        )
        return replace(
            trace, total_s=_ms(started) * 1e-3, timings_ms={"perceive": ms, **trace.timings_ms},
        )


UniversalManipulationEngine = UniversalGraspPlaceEngine
