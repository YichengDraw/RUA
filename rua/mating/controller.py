"""Closed-loop, position-commanded insertion using only the robot HAL."""

from __future__ import annotations

from itertools import islice
from time import perf_counter

import numpy as np

from rua.hal.contract import RobotHAL
from rua.morphology.kinematics import KinematicChain
from rua.types import MatingTrace, RobotMorphology, Transform, rodrigues, rot_to_rotvec

from .spiral_search import (
    ContactMonitor,
    SpiralSearchPolicy,
    chamfer_tilt_rotation,
    orthonormal_basis,
)


class _Stopped(Exception):
    """An execution outcome that should be returned in the trace."""


STANDOFF_M = 0.045
GUARDED_DISTANCE_M = 0.015
JAW_SPREAD_LIMIT_M = 0.0025
SEATING_STEP_M = 0.0035
RELEASE_TICKS = 5 + 3 + 10


def _mating_ik(chain, target, q, tcp_local, *, restarts=0):
    """Use the same tolerances for reachability checks and physical commands."""
    goal, _, _, ok = chain.inverse_kinematics(
        target, q, tcp_local=tcp_local, restarts=restarts,
        pos_tol=2e-5, rot_tol=0.002, damping=0.003, max_iters=60,
    )
    return goal if ok else None


def _joint_layout(
    hal: RobotHAL, morphology: RobotMorphology
) -> tuple[list[int], list[int], np.ndarray, np.ndarray]:
    """Resolve HAL position channels and the two ends of the hand's travel."""
    dof = hal.capabilities.dof
    hand = morphology.hand
    width = hal.capabilities.gripper_width_index
    if width is not None:
        fingers = [width]
        closed = np.array([hand.min_aperture_m])
        opened = np.array([hand.max_aperture_m])
    else:
        fingers = list(hand.hand_joint_indices)
        closed, opened = hand.closed_ctrl, hand.open_ctrl
        # Coupled hands can have fewer actuators than encoders. The HAL takes
        # joint positions, so use the calibrated joint sweep when available.
        samples = morphology.metadata.get("hand_q_samples")
        if samples is not None and hand.aperture_samples_m is not None:
            closed = np.asarray(samples)[np.argmin(hand.aperture_samples_m)]
            opened = np.asarray(samples)[np.argmax(hand.aperture_samples_m)]
        # Some descriptions use full-model addresses while the driver packs
        # just this arm and its hand in a compact encoder vector.
        compact = not fingers or not set(fingers) <= set(range(dof))
        if compact and len(opened) == dof - morphology.dof:
            fingers = list(range(morphology.dof, dof))
    if len(fingers) != len(closed) or len(fingers) != len(opened):
        raise ValueError("hand requires matching joint position targets")
    if not set(fingers) <= set(range(dof)):
        raise ValueError("hand channels outside the HAL joint vector")
    remaining = [i for i in range(dof) if i not in fingers]
    arm = [joint.qpos_index for joint in morphology.arm_joints]
    if len(set(arm)) != len(arm) or not set(arm) <= set(remaining):
        arm = remaining[: morphology.dof]
    if len(arm) != morphology.dof:
        raise ValueError("HAL does not expose enough arm joints")
    return arm, fingers, closed, opened


class _Servo:
    """Per-execution feedback. Every physical tick passes through step()."""

    def __init__(
        self,
        hal: RobotHAL,
        chain: KinematicChain,
        morphology: RobotMorphology,
        n: np.ndarray,
        max_step: float,
        max_steps: int,
    ) -> None:
        self.hal, self.chain, self.n = hal, chain, n
        self.arm, self.fingers, self.closed, self.opened = _joint_layout(hal, morphology)
        self.max_steps = max_steps
        self.steps = 0
        self.max_effort = 0.0
        self.obs = hal.observe()
        rates = np.array([j.max_velocity for j in morphology.arm_joints])
        self.limits = np.minimum(max_step, rates / self.obs.control_hz)
        self.q = self.obs.q[self.arm]
        # Keep the held tool's reference fixed when the fingers subsequently open.
        widths = self.obs.gripper_width_m
        self.tcp = morphology.hand.tcp_at(float(widths[0])) if widths is not None else None
        self.pose = chain.forward_kinematics(self.q, tcp_local=self.tcp)[0]
        self.bias = np.zeros(3)
        self.free_effort = None
        hand = morphology.hand
        self.min_gap = hand.min_aperture_m + 0.002
        self.holding = widths is not None and self.min_gap < widths[0] < hand.max_aperture_m - 0.002
        self.held_gap = float(widths[0]) if self.holding else 0.0

    def jaw_spread(self) -> float:
        """A peg levering the jaws apart can let the wrist descend above a blocked rim."""
        width = self.obs.gripper_width_m
        return float(width[0] - self.held_gap) if self.holding and width is not None else 0.

    def step(self, q_cmd: np.ndarray, grip: np.ndarray) -> None:
        if self.steps >= self.max_steps:
            raise _Stopped("max_steps")
        action = self.obs.q.astype(float, copy=True)
        action[self.arm] = q_cmd
        action[self.fingers] = grip
        prev = self.pose.p
        self.q_cmd = q_cmd
        cmd = self.chain.forward_kinematics(q_cmd, tcp_local=self.tcp)[0].p - self.bias
        self.obs = self.hal.step(action, mode="joint_pos")
        self.steps += 1
        self.q = self.obs.q[self.arm]
        self.pose = self.chain.forward_kinematics(self.q, tcp_local=self.tcp)[0]
        self.cmd_step = float((cmd - prev) @ self.n)
        self.obs_step = float((self.pose.p - prev) @ self.n)
        self.last_advance = self.obs_step
        self.error = cmd - self.pose.p
        self.effort = None
        if self.obs.effort is None:
            proxy = float(np.linalg.norm(q_cmd - self.q))
        else:
            load = self.obs.effort[self.arm]
            proxy = float(np.linalg.norm(load))
            if self.free_effort is not None:
                self.effort = float(np.linalg.norm(load - self.free_effort))
        self.max_effort = max(self.max_effort, proxy)
        width = self.obs.gripper_width_m
        if self.holding and width is not None:
            if width[0] <= self.min_gap:
                raise _Stopped("lost_grasp")
            # A single levered stroke can change the tip-to-wrist transform,
            # even if the fingers close again during a subsequent servo hold.
            if self.jaw_spread() > JAW_SPREAD_LIMIT_M:
                raise _Stopped("jaw_spread")

    def limited(self, goal: np.ndarray) -> np.ndarray:
        delta = goal - self.q
        scale = max(1., float(np.max(np.abs(delta) / self.limits)))
        return self.q + delta / scale

    def align(self, standoff: Transform) -> None:
        goal = _mating_ik(self.chain, standoff, self.q, self.tcp, restarts=3)
        if goal is None:
            raise _Stopped("ik_unreachable")
        for _ in range(20):
            prev = self.pose.p
            self.step(self.limited(goal), self.closed)
            distance = np.linalg.norm(self.pose.p - standoff.p)
            angle = np.linalg.norm(rot_to_rotvec(self.pose.R @ standoff.R.T))
            if distance < 0.0003 and angle < 0.01:
                break
            change = np.linalg.norm(self.pose.p - prev)
            if distance < 0.006 and angle < 0.04 and (
                np.linalg.norm(self.obs.dq[self.arm]) < 0.015 or change < 0.0003
            ):
                # Compensate steady sag only. The remaining settling motion
                # of a slow drive would bias every later depth measurement.
                if change < 0.05 * distance:
                    self.bias = self.error.copy()
                break
        if self.obs.effort is not None:
            self.free_effort = self.obs.effort[self.arm].copy()
        if self.holding and self.obs.gripper_width_m is not None:
            self.held_gap = min(self.held_gap, float(self.obs.gripper_width_m[0]))

    def move(
        self, p: np.ndarray, R: np.ndarray, *, opened: bool = False, guarded: bool = False
    ) -> None:
        """Issue one rate-limited command and confirm a possible axial stall."""
        goal = _mating_ik(self.chain, Transform(p + self.bias, R), self.q, self.tcp)
        if goal is None:
            raise _Stopped("ik_unreachable")
        goal = self.limited(goal)
        grip = self.opened if opened else self.closed
        self.step(goal, grip)
        if guarded and self.cmd_step > 0 and self.obs_step < 0.5 * self.cmd_step:
            # Hold the same command to distinguish a slow servo from a hard
            # stop. Measure the entire response to this one requested advance.
            demand, travel = self.cmd_step, self.obs_step
            for _ in range(3):
                self.step(goal, grip)
                travel += self.obs_step
                if travel >= 0.5 * demand or abs(self.obs_step) < min(0.00003, 0.05 * demand):
                    break
            self.cmd_step, self.obs_step = demand, travel

    def release_and_retreat(self) -> None:
        if not self.fingers:
            raise _Stopped("release_unavailable")
        if self.max_steps - self.steps < RELEASE_TICKS:
            raise _Stopped("max_steps")
        self.holding = False
        start, hold = self.obs.q[self.fingers], self.q_cmd
        for fraction in np.linspace(0.2, 1.0, 5):
            self.step(hold, start + fraction * (self.opened - start))
        for _ in range(3):
            self.step(hold, self.opened)
        remaining = np.abs(self.opened - self.obs.q[self.fingers])
        if np.any(remaining > 0.5 * np.abs(self.opened - start) + 1e-5):
            raise _Stopped("release_stalled")
        origin = self.pose
        for distance in np.linspace(0.006, 0.060, 10):
            self.move(origin.p - distance * self.n, origin.R, opened=True)
        goal = origin.p - 0.060 * self.n
        for _ in range(8):
            if np.linalg.norm(goal - self.pose.p) <= 0.0005:
                break
            prev = self.pose.p
            self.move(goal, origin.R, opened=True)
            if np.linalg.norm(self.pose.p - prev) < 0.0003:
                break
        if (origin.p - self.pose.p) @ self.n < 0.050:
            raise _Stopped("retreat_stalled")


class CompliantMatingController:
    """Guarded insertion of a held tool with a known TCP-to-entry alignment."""

    def __init__(
        self, chain: KinematicChain, morphology: RobotMorphology, max_step_rad: float = 0.10
    ) -> None:
        if not np.isfinite(max_step_rad) or max_step_rad <= 0:
            raise ValueError("max_step_rad must be finite and positive")
        self.chain, self.morphology = chain, morphology
        self.max_step_rad = max_step_rad
        self.monitor = ContactMonitor()

    def execute(
        self,
        hal: RobotHAL,
        entry_pose: Transform,
        *,
        insert_axis: np.ndarray,
        target_depth_m: float = 0.032,
        search_radius_m: float = 0.015,
        spiral_pitch_m: float | None = None,
        preload_m: float = 0.006,
        chamfer_tilt_deg: float = 0.0,
        enable_spiral_search: bool = True,
        enable_compliance: bool = True,
        release_after: bool = True,
        max_steps: int = 260,
    ) -> MatingTrace:
        """Seat a held peg and report its measured depth before any withdrawal.

        entry_pose is the TCP pose at first contact, including the grasp offset.
        engagement_offset_m uses the (u, v) basis of insert_axis. max_effort_proxy
        is peak arm effort norm, or joint tracking error norm without effort sensing.
        max_steps includes alignment, recovery, release and withdrawal. A step
        limit can truncate the spiral before it covers the full search disk.
        """
        start = perf_counter()
        if not np.isfinite([target_depth_m, preload_m, chamfer_tilt_deg]).all():
            raise ValueError("mating distances and tilt must be finite")
        if target_depth_m <= 0 or preload_m <= 0:
            raise ValueError("target depth and preload must be positive")
        monitor = self.monitor
        if target_depth_m < monitor.drop_threshold_m or (
            enable_spiral_search and preload_m < monitor.drop_threshold_m
        ):
            raise ValueError("target and search preload must allow the engagement drop")
        u, v, n = orthonormal_basis(insert_axis)
        plane = np.column_stack((u, v))
        side = abs(n[2]) < 0.5
        # On a short side insertion, trade some coverage for radial reach.
        # An explicit pitch (e.g. for narrow blade slots) always wins.
        if side and spiral_pitch_m is None and (max_steps <= 200 or search_radius_m > 0.015):
            spiral_pitch_m = 0.004  # 2.4 mm between turns
        policy = SpiralSearchPolicy(search_radius_m, spiral_pitch_m)
        compliant = enable_spiral_search and enable_compliance
        servo = _Servo(hal, self.chain, self.morphology, n, self.max_step_rad, max_steps)
        p, R = entry_pose.p, entry_pose.R
        touchdown = False
        contact_axial = 0.0
        searched = recoveries = 0
        engagement = np.zeros(2)
        depth = 0.0
        success = False
        tilt = 0.0

        def axial() -> float:
            return monitor.axial_progress(servo.pose.p, p, n)

        def engaged() -> bool:
            # Quantize to micrometres so numerical IK error at an exactly
            # 3 mm preload does not send a captured peg to the next sample.
            return monitor.detect_hole_engagement(
                round(axial() - contact_axial, 6), 0.0, float(np.linalg.norm(plane.T @ servo.error))
            )

        def shaft_binding(depth: float) -> bool:
            # Once the tip is inside, lateral resistance alone can indicate a
            # wedge even while the wrist is still moving down.
            return (round(depth, 6) >= monitor.drop_threshold_m and servo.cmd_step > 0
                    and (servo.obs_step < 0.25 * servo.cmd_step
                         or np.linalg.norm(plane.T @ servo.error) > 0.002))

        def unload_wedge(depth: float) -> tuple[np.ndarray, float]:
            nonlocal recoveries
            if not compliant or recoveries >= 3:
                raise _Stopped("wedged")
            # Unload from the actual stopped pose, not the unreachable setpoint.
            offset = plane.T @ (servo.pose.p - origin)
            correction = rot_to_rotvec(servo.pose.R @ R.T)
            angle = float(np.linalg.norm(correction))
            relaxed = rodrigues(correction, angle / 2) @ R if angle > 1e-8 else R
            backoff = depth - 0.003
            for _ in range(8):
                servo.move(origin + plane @ offset + backoff * n, relaxed)
                depth = axial() - contact_axial
                if depth <= backoff + 0.00004:
                    break
            if depth > backoff + 0.001:
                raise _Stopped("backoff_stalled")
            recoveries += 1
            return offset, depth

        try:
            # Settle at the standoff before using small tracking errors as contact.
            servo.align(Transform(p - STANDOFF_M * n, R))

            # Measure single-tick tracking in free space. A slow drive needs
            # more commanded travel to produce the same light search probe.
            response = 1.0
            while axial() < -GUARDED_DISTANCE_M:
                advance = min(-GUARDED_DISTANCE_M + 0.003, axial() + 0.010)
                servo.move(p + advance * n, R)
                if servo.cmd_step > 0.002:
                    response = float(np.clip(servo.obs_step / servo.cmd_step, 0.10, 1.0))

            # The estimated rim can be several mm above the physical rim.
            # Require extra travel for a direct hit, and use the measured
            # contact plane for all subsequent probes if the wrist stalls.
            direct_depth = min(target_depth_m, 2 * monitor.drop_threshold_m)
            while True:
                advance = min(target_depth_m, axial() + 0.003)
                servo.move(p + advance * n, R, guarded=True)
                # A slow, freely moving drive still advances on the last hold.
                loaded = servo.effort is not None and servo.effort > monitor.effort_threshold
                stalled = servo.obs_step < 0.5 * servo.cmd_step and (
                    servo.last_advance <= 0.0001 or loaded
                )
                if stalled and monitor.detect_touchdown(
                    servo.cmd_step, servo.obs_step, float(servo.error @ n), servo.effort
                ):
                    touchdown = True
                    contact_axial = axial()
                    break
                if axial() >= direct_depth - 0.0001 and engaged():
                    break
                if advance == target_depth_m and servo.last_advance <= 0.00001:
                    raise _Stopped("unstable_contact")

            if touchdown:
                if not enable_spiral_search:
                    raise _Stopped("blocked_at_entry")
                contact = p + contact_axial * n
                preload = min(preload_m, target_depth_m)
                if servo.jaw_spread() > 0.001:
                    servo.move(contact - 0.003 * n, R)
                # Spend spare ticks on unloaded transfers for a held upright
                # peg. Keep one light probe per remaining sample and leave
                # room for seating, unloading, and the optional release.
                lift_ticks = 0
                if servo.holding and not side:
                    finish = int(np.ceil(target_depth_m / SEATING_STEP_M)) + 1
                    if release_after:
                        finish += RELEASE_TICKS
                    budget = max(0, max_steps - servo.steps - finish)
                    lift_ticks = budget - sum(1 for _ in islice(policy, budget))
                for du, dv in policy:
                    tilt = float(np.clip(chamfer_tilt_deg, -searched - 1, searched + 1))
                    lead = chamfer_tilt_rotation(n, u, tilt) @ R
                    target = contact + du * u + dv * v
                    if searched < lift_ticks:
                        servo.move(target - 0.001 * n, lead)
                    # Allow for the actual gap left by the transfer. Aim for
                    # 0.45 mm of free travel past the face on this tick.
                    gap = max(0., contact_axial - axial())
                    probe = min(preload, (0.00045 + (1 - response) * gap) / response)
                    servo.move(target + probe * n, lead)
                    searched += 1
                    # Load the peg progressively only while it advances. On a
                    # flat face the next lateral sample is due immediately.
                    for _ in range(4):
                        drop = axial() - contact_axial
                        if (drop <= 0.00035 or servo.obs_step <= 0.00005
                                or round(drop, 6) >= monitor.drop_threshold_m):
                            break
                        servo.move(target + min(preload, drop + 0.002) * n, lead, guarded=True)
                    # Freeze the search even when the side load is too large
                    # to count as clean engagement. Unload before seating.
                    if round(axial() - contact_axial, 6) >= monitor.drop_threshold_m:
                        engagement = np.array([du, dv])
                        break
                else:
                    raise _Stopped("search_exhausted")

            # Keep the first capture in the trace even while relaxing side load.
            offset = engagement.copy()
            origin = p + contact_axial * n
            depth = axial() - contact_axial
            if shaft_binding(depth):
                offset, depth = unload_wedge(depth)
            if tilt:
                # Unwind by up to one degree per tick at fixed depth.
                unwind = int(np.ceil(abs(tilt)))
                for i in reversed(range(unwind)):
                    lead = chamfer_tilt_rotation(n, u, tilt * i / unwind) @ R
                    servo.move(origin + plane @ offset + depth * n, lead)
                    depth = axial() - contact_axial

            reason = "seated"
            min_depth = (0.875 if compliant or not side else 0.70) * target_depth_m
            while depth < target_depth_m - 0.0001:
                if compliant:
                    # Follow the constrained shaft smoothly. Servo lag can
                    # otherwise integrate into a large sideways command.
                    measured = plane.T @ (servo.pose.p - origin)
                    offset += 0.6 * (measured - offset)
                step = 0.006 if side and depth >= 0.006 else SEATING_STEP_M
                goal = min(target_depth_m, depth + step)
                servo.move(origin + plane @ offset + goal * n, R, guarded=True)
                depth = axial() - contact_axial
                lateral = plane.T @ servo.error
                if (
                    round(depth, 6) >= min_depth
                    and servo.obs_step < 0.30 * servo.cmd_step
                    and np.linalg.norm(lateral) < 0.0005
                ):
                    reason = "bottom_out"
                    break
                if shaft_binding(depth) or monitor.detect_wedge(
                    servo.obs_step, servo.cmd_step, float(np.linalg.norm(servo.error)), servo.effort
                ):
                    offset, depth = unload_wedge(depth)

            # Unload the final PD setpoint at the measured wrist pose with
            # jaws closed. A blocked, elastic wrist can spring back here.
            # Hold this unloaded pose while opening to avoid tipping the peg.
            servo.move(servo.pose.p, servo.pose.R)
            depth = axial() - contact_axial
            if round(depth, 6) < min_depth or not engaged():
                raise _Stopped("unstable_contact")
            if release_after:
                servo.release_and_retreat()
            success = True
        except _Stopped as stop:
            reason = str(stop)

        return MatingTrace(
            success=success, reason=reason, steps=servo.steps, total_s=perf_counter() - start,
            touchdown_detected=touchdown, spiral_points_searched=searched,
            engagement_offset_m=engagement, insertion_depth_m=max(0.0, depth),
            max_effort_proxy=servo.max_effort, wedge_recoveries=recoveries,
        )
