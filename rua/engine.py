"""Drop-in zero-privilege Universal Grasp & Place Engine.

Connects RobotHAL, auto-discovered RobotMorphology, online actuator/camera
self-calibration, real-noise RGB-D perception, 6-DoF grasp & stable placement
synthesis, 3D ESDF collision-free motion planning, live non-privileged recovery,
and Agent-composable MicroPolicies behind one lightweight facade.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
import math
import re
from time import monotonic_ns
from typing import Any

import numpy as np

from rua.calibration.actuators import OnlineActuatorCalibrator, OnlineWiringWatcher
from rua.calibration.camera import SelfCalibCamera
from rua.grasp.grasp_synth import GraspSynthesizer, _grasp_geometry
from rua.grasp.place_synth import PlaceSynthesizer
from rua.hal.contract import CameraFrame, RobotHAL, RobotObservation
from rua.morphology.kinematics import KinematicChain
from rua.perception.scene import ScenePerceiver
from rua.perception.vfm import OpenVocabGrounder
from rua.planning.esdf import ESDFBuilder
from rua.planning.planner import MotionPlanner
from rua.primitives.base import PrimitiveRegistry
from rua.primitives.manipulation import ManipulationRuntime, manipulation_registry, tcp_hand
from rua.recovery.engine import RecoveryStrategy, SkillContext
from rua.recovery.monitor import DisturbanceMonitor, MonitorConfig
from rua.types import (
    ActuatorMap,
    CameraCalibration,
    GraspCandidate,
    OccupancyESDF,
    PerceivedObject,
    PlaceCandidate,
    RobotMorphology,
    SceneSnapshot,
    Transform,
    rodrigues,
    rot_to_rotvec,
)


def _ms(start_ns: int) -> float:
    return (monotonic_ns() - start_ns) * 1e-6


_COLORS = frozenset(
    "black white gray red orange brown yellow green cyan blue purple pink magenta".split()
)


def _query_matches(query: str, obj: PerceivedObject) -> bool:
    words = set(re.findall(r"[a-z]+", query.lower().replace("grey", "gray")))
    colors = words & _COLORS
    return obj.confidence >= 0.5 and (not colors or obj.color_name in colors)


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
            if jaw_idx is not None and 0 <= jaw_idx < len(full):
                full[jaw_idx] = float(
                    np.clip(grip_width_m, hand.min_aperture_m, hand.max_aperture_m)
                )
            elif len(hand.hand_joint_indices) > 0 and len(hand.open_ctrl) > 0:
                if self._jaw_reversed is None:
                    self._jaw_reversed = self._check_jaw_direction(obs)
                if self._jaw_reversed:
                    grip_width_m = hand.min_aperture_m + hand.max_aperture_m - grip_width_m
                samples = hand.aperture_samples_m
                if (hand.kind == "hinge_jaw" and samples is not None
                        and len(samples) > 1 and np.all(np.diff(samples) >= 0)):
                    # A hinged finger does not move linearly with aperture.
                    # Use its measured sweep between closed and open commands.
                    fraction = np.interp(grip_width_m, samples, np.linspace(0., 1., len(samples)))
                    cmd = hand.closed_ctrl + fraction * (hand.open_ctrl - hand.closed_ctrl)
                else:
                    cmd = hand.command_for_width(grip_width_m)
                for idx, val in zip(hand.hand_joint_indices, cmd):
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
        for i, (left, right) in enumerate(zip(links, links[1:])):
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
        snapshot = self.perceiver.perceive(
            obs,
            capsules_world=capsules,
            wrist_pose=tcp_tf,
            tool_axis_world=tcp_tf.R @ self._tcp_hand.approach_axis,
            workspace_bounds=self.workspace_bounds,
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
        n = max(1, int(math.ceil(dist / max(step, 0.02))))
        if phase == "carry" and check_monitor:
            # Consecutive large setpoint jumps can look like a stalled joint
            # even while the loaded arm tracks normally. Limit each joint's
            # increment to the tracking tolerance, keeping the monitor active.
            tolerance = 0.6 * self.monitor.config.stall_error_rad
            if tolerance > 0:
                n = max(n, math.ceil(float(np.max(np.abs(q_goal - q_start))) / tolerance))
        for k in range(1, n + 1):
            alpha = k / n
            q_cmd = q_start + alpha * (q_goal - q_start)
            obs, ev = self.step_hal(
                obs,
                q_cmd,
                grip_width_m=grip_width_m,
                phase=phase,
                check_monitor=check_monitor,
            )
            if ev is not None:
                return obs, ev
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
        if free_yaw:
            # A small translation error alone says nothing about tool tilt.
            actual = self.chain.forward_kinematics(q_sol)[0]
            aligned = actual.R[:, 2] @ pose.R[:, 2] >= math.cos(0.04)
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
        min_clear = 1.0
        if self.enable_collision_planning and self.esdf is not None:
            t0 = monotonic_ns()
            # A close endpoint can bound the attainable clearance of the
            # whole path. Still reject penetration, including the payload.
            endpoint = min(self.planner.state_clearance(
                q, esdf=self.esdf, attached_radius_m=attached_radius_m
            ) for q in (q_start, q_goal))
            traj = self.planner.plan(
                q_start,
                q_goal,
                esdf=self.esdf,
                min_clearance_m=max(0.0, min(self.min_clearance_m, endpoint - 1e-6)),
                attached_radius_m=attached_radius_m,
                max_iters=450,
                step_rad=0.18,
                smooth=True,
            )
            min_clear = float(traj.min_clearance_m)
            waypoints = traj.waypoints
            if not traj.success:
                # Separate arm-to-arm spacing from scene clearance. Nearby
                # links may pass each other while still clearing a tall wall
                # by the requested distance. Check the entire direct segment.
                count = 1 + math.ceil(np.linalg.norm(q_goal - q_start) / 0.025)
                direct = np.linspace(q_start, q_goal, max(2, count))
                scene_check = MotionPlanner(self.morphology, check_self_collision=False)
                min_clear = math.inf
                for q in direct:
                    internal = self.planner.state_clearance(q, attached_radius_m=attached_radius_m)
                    external = scene_check.state_clearance(
                        q, esdf=self.esdf, attached_radius_m=attached_radius_m
                    )
                    if internal <= 0 or external < self.min_clearance_m:
                        waypoints = None
                        break
                    min_clear = min(min_clear, internal, external)
                else:
                    waypoints = direct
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
        for k in range(1, max(1, n_waypoints) + 1):
            alpha = k / max(1, n_waypoints)
            p_k = start_pose.p + alpha * (goal_pose.p - start_pose.p)
            R_k = (rodrigues(axis, alpha * angle) @ start_pose.R) if angle > 1e-8 else start_pose.R
            q_k, _, ok_k = self._solve_ik_for_pose(Transform(p_k, R_k), q_seed)
            if not ok_k:
                raise _MotionBlocked(f"unreachable_{phase}_waypoint")
            q_seed = q_k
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
        for _ in range(ticks):
            obs, _ = self.step_hal(obs, q, grip_width_m=width_m, phase=phase, check_monitor=False)
            if obs.gripper_width_m is not None and np.size(obs.gripper_width_m):
                width = float(np.ravel(obs.gripper_width_m)[0])
                if abs(width - width_m) < 0.001:
                    break
                if previous is not None and abs(width - previous) < 0.0003:
                    break
                previous = width
        return obs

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
    ) -> tuple[RobotObservation, SceneSnapshot, PerceivedObject, PerceivedObject | None]:
        """Require a distinct, color-consistent source and destination in one view."""
        start = self.chain.forward_kinematics(self._arm_q(obs))[0]
        views = (0.0, -0.36, 0.36)
        for index, angle in enumerate(views):
            if angle:
                t0 = monotonic_ns()
                obs = self._look_aside(obs, start, angle, timings)
                timings["active_look_ms"] = timings.get("active_look_ms", 0.0) + _ms(t0)
            snapshot, ms, _ = self.perceive(obs, build_esdf=False)
            timings["perceive_ms"] = timings.get("perceive_ms", 0.0) + ms
            obj = target = None
            if snapshot.objects:
                obj = self.perceiver.resolve_query(snapshot, query)
                if target_query:
                    target = self.perceiver.resolve_query(snapshot, target_query)
            found = (
                obj is not None and _query_matches(query, obj)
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
        return float(np.min(self.esdf.query(pts).reshape(9, -1) - r))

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
        for seed in seeds:
            q, _, ok = self._solve_ik_for_pose(grasp.pose, seed)
            if not ok or self._arm_clearance(q) < 0:
                continue
            q_pre, _, ok = self._solve_ik_for_pose(grasp.pregrasp_pose, q)
            if not ok:
                continue
            if self.enable_collision_planning and self.esdf is not None:
                if self.planner.state_clearance(q_pre, esdf=self.esdf) < 0:
                    continue
            return q_pre, q
        return None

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
    ) -> Iterator[PlaceCandidate]:
        """Prefer synthesized poses. Relax only yaw on an unconstrained vertical delivery."""
        yield from places
        if self.morphology.dof > 6:
            return
        for place in places:
            if place.mode not in ("upright", "stack", "hold"):
                continue
            tcp = place.tcp_pose
            if abs(tcp.R[2, 2]) < math.cos(0.04):
                continue
            # Get a feasible yaw at the limiting endpoint. Rotate the entire
            # transfer about the object, then recheck all waypoints with exact IK.
            for goal in (tcp, place.preplace_pose):
                q, _, ok = self._solve_ik_for_pose(goal, q_grasp, free_yaw=True)
                if not ok:
                    continue
                delta = self.chain.forward_kinematics(q)[0].R @ goal.R.T
                yaw = math.atan2(delta[1, 0] - delta[0, 1], delta[0, 0] + delta[1, 1])
                if abs(yaw) < 1e-4:
                    continue
                rot = rodrigues(np.array([0., 0., 1.]), yaw)
                center = place.object_pose.p
                turn = Transform(center - rot @ center, rot)
                yield replace(
                    place, object_pose=turn @ place.object_pose, tcp_pose=turn @ tcp,
                    preplace_pose=turn @ place.preplace_pose,
                    retreat_pose=turn @ place.retreat_pose,
                )

    def _select_transfer(
        self,
        obj: PerceivedObject,
        snapshot: SceneSnapshot,
        q_cur: np.ndarray,
        *,
        mode: str,
        target_xy: np.ndarray | list[float] | None,
        target_xyz: np.ndarray | None = None,
        target: PerceivedObject | None,
        region_bounds: tuple[np.ndarray, np.ndarray] | None,
        timings: dict[str, float],
        attempt: int,
    ) -> tuple[GraspCandidate, np.ndarray, PlaceCandidate, float]:
        """Choose a reachable grasp together with its release and withdrawal."""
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
                        reachable.append((candidate, *ik))
                        if np.linalg.norm(ik[0] - q_cur) < 2.0:
                            break
                if not reachable:
                    continue
                if trace is not None:
                    trace.reachable_grasps += 1
                g, q_pre, q_grasp = min(reachable, key=lambda item: np.linalg.norm(item[1] - q_cur))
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
                        target_object=target, region_bounds=region_bounds, max_candidates=8,
                    )
                reason = "no_ik_feasible_placement" if places else "no_stable_placement"
                for p in self._placement_options(places, q_grasp):
                    if self.enable_collision_planning and self.esdf is not None and mode == "support":
                        lift = Transform(np.array([*g.pose.p[:2], p.preplace_pose.p[2]]), g.pose.R)
                        q_lift, _, ok = self._solve_ik_for_pose(lift, q_grasp)
                        if not ok or self.planner.state_clearance(
                            q_lift, esdf=self.esdf, attached_radius_m=radius
                        ) < 0:
                            continue
                    q_pp, _, ok = self._solve_ik_for_pose(p.preplace_pose, q_grasp)
                    if not ok:
                        continue
                    if self.enable_collision_planning and self.esdf is not None:
                        if self.planner.state_clearance(
                            q_pp, esdf=self.esdf, attached_radius_m=radius
                        ) < 0:
                            continue
                    q_pl, _, ok = self._solve_ik_for_pose(p.tcp_pose, q_pp)
                    if not ok or self._arm_clearance(q_pl) < 0:
                        continue
                    if mode != "hold" and not self._solve_ik_for_pose(p.retreat_pose, q_pl)[2]:
                        continue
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
    ) -> float:
        """Leave space for the whole payload above intervening obstacles."""
        height = max(start[2] + lift, end[2])
        # Clustering separates movable objects from the static obstacle cloud.
        # Both constrain the payload sweep. Omit only the object in the jaws.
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
                height = max(height, float(np.max(crossing[:, 2])) + margin)
        return float(height)

    def _empty_grasp(self, obs: RobotObservation, grasp: GraspCandidate) -> bool:
        width = obs.gripper_width_m
        if width is None or not np.size(width) or self._tcp_hand.kind not in ("parallel_jaw", "hinge_jaw"):
            return False
        # An unobstructed jaw can also settle at a nonzero commanded gap.
        limit = max(self._tcp_hand.min_aperture_m, grasp.close_width_m)
        return float(np.ravel(width)[0]) <= limit + 0.003

    def pick_and_place(
        self,
        object_query: str = "object",
        *,
        target_xy: np.ndarray | list[float] | None = None,
        target_xyz: np.ndarray | list[float] | None = None,
        target_query: str | None = None,
        place_mode: str = "upright",
        region_bounds: tuple[np.ndarray, np.ndarray] | None = None,
        lift_height_m: float = 0.09,
        max_steps: int = 400,
    ) -> EpisodeTrace:
        """Pick and release, or hold the sensed object centre at world-frame target_xyz.

        Readiness measures time to the first feasible grasp and placement.
        A viewpoint adjustment can dispatch an action before that pair is ready.
        """
        started = monotonic_ns()
        self._steps = 0
        self._first_action_ns = None
        self._last_cmd_arm = None
        self._step_limit = max_steps
        mode = place_mode.strip().lower()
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
            for attempt in range(budget + 1):
                trace.recoveries = attempt
                obs, snapshot, obj, target = self._locate(
                    obs, object_query, target_query, mode, timings
                )
                trace.perceived_objects = len(snapshot.objects)
                q_view = self._arm_q(obs).copy()
                grasp, q_pre, place, radius = self._select_transfer(
                    obj, snapshot, q_view, mode=mode, target_xy=target_xy, target_xyz=target_xyz,
                    target=target, region_bounds=region_bounds, timings=timings, attempt=attempt,
                )
                if trace.request_to_ready_s is None:
                    trace.request_to_ready_s = _ms(started) * 1e-3
                trace.grasp_strategy = grasp.strategy
                trace.grasp_score = float(grasp.score)
                trace.place_clearance_m = float(place.clearance_m)
                t = monotonic_ns()
                width = obs.gripper_width_m
                if width is None or not np.size(width) or np.min(width) < grasp.width_m:
                    obs = self._hold_grip(obs, grasp.width_m, ticks=5)
                obs, clr, _ = self._plan_and_move(
                    obs, q_pre, grip_width_m=grasp.width_m, timings_ms=timings
                )
                clearances.append(clr)
                obs, _ = self._move_cartesian_linear(
                    obs, tcp_pose(), grasp.pose, n_waypoints=7,
                    grip_width_m=grasp.width_m, settle_ticks=6,
                )
                record("approach_ms", t)
                t = monotonic_ns()
                grip = grasp.close_width_m
                obs = self._hold_grip(obs, grip, ticks=12)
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
                if not failure:
                    self.monitor.reset()
                    self.monitor.set_table_baseline(snapshot.table_normal, snapshot.table_z_m)
                    phase = "lift"
                    t = monotonic_ns()
                    start = tcp_pose()
                    height = self._carry_height(
                        snapshot, start.p, place.preplace_pose.p, radius, lift_height_m, obj.object_id,
                    )
                    lift = Transform(np.array([*start.p[:2], height]), start.R)
                    obs, ev = self._move_cartesian_linear(
                        obs, start, lift,
                        n_waypoints=max(5, math.ceil((height - start.p[2]) / 0.018)),
                        grip_width_m=grip, phase="carry", check_monitor=True, settle_ticks=5,
                    )
                    record("lift_ms", t)
                    if ev is not None:
                        failure = ev.kind
                    elif self._empty_grasp(obs, grasp):
                        failure = "lost_grasp"
                if not failure:
                    phase = "carry"
                    t = monotonic_ns()
                    pre = place.preplace_pose
                    if height > pre.p[2] and pre.p[2] > place.tcp_pose.p[2] + 0.025:
                        pre = Transform(np.array([*pre.p[:2], height]), pre.R)
                    q_dest, _, ok = self._solve_ik_for_pose(pre, self._arm_q(obs))
                    if not ok:
                        raise _MotionBlocked("unreachable_transport")
                    obs, clr, ev = self._plan_and_move(
                        obs, q_dest, grip_width_m=grip, phase=phase, attached_radius_m=radius,
                        check_monitor=True, timings_ms=timings,
                    )
                    clearances.append(clr)
                    record("carry_ms", t)
                    if ev is not None:
                        failure = ev.kind
                    elif self._empty_grasp(obs, grasp):
                        failure = "lost_grasp"
                if failure:
                    trace.disturbances.append({"kind": failure, "step": self._steps, "phase": phase})
                    t = monotonic_ns()
                    obs = self._hold_grip(obs, hand.max_aperture_m, ticks=6, phase="idle")
                    if phase == "close":
                        obs, _ = self._move_cartesian_linear(
                            obs, tcp_pose(), grasp.pregrasp_pose,
                            grip_width_m=hand.max_aperture_m, phase="idle",
                        )
                    if attempt == budget:
                        trace.reason = failure if phase == "close" else f"disturbance_{failure}_during_{phase}"
                        record("recover_ms", t)
                        break
                    obs, _, _ = self._plan_and_move(
                        obs, q_view, grip_width_m=hand.max_aperture_m,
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
