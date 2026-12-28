"""Closed-loop, position-commanded insertion using only the robot HAL."""

from __future__ import annotations

from dataclasses import dataclass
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
    refine_socket_entry_from_hand_camera,
)


class _Stopped(Exception):
    """An execution outcome that should be returned in the trace."""


STANDOFF_M = 0.045
GUARDED_DISTANCE_M = 0.015
JAW_SPREAD_LIMIT_M = 0.0025
TENDON_SPREAD_LIMIT_M = 0.005
TENDON_GRACE_TICKS = 3
MAX_RIM_ERROR_M = 0.015
MAX_CAPTURE_DRIFT_M = 0.010
SEATING_STEP_M = 0.0035
SIDE_SEATING_STEP_M = 0.006
RELEASE_TICKS = 5 + 3 + 10


@dataclass(frozen=True)
class SocketEntryPose(Transform):
    """TCP pose at contact and the RGB-D opening used to compute that pose."""

    socket_center: np.ndarray
    paired_slots: bool | None = None
    # Optional joint-position command span for free rotary alignment only.
    transit_step_rad: float | None = None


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
        transit_step_rad: float | None = None,
    ) -> None:
        self.hal, self.chain, self.n = hal, chain, n
        self.arm, self.fingers, self.closed, self.opened = _joint_layout(hal, morphology)
        self.max_steps = max_steps
        self.steps = 0
        self.max_effort = 0.0
        self.obs = hal.observe()
        rates = np.array([j.max_velocity for j in morphology.arm_joints])
        self.limits = np.minimum(max_step, rates / self.obs.control_hz)
        self.transit_limits = self.limits
        if transit_step_rad is not None:
            if not np.isfinite(transit_step_rad) or transit_step_rad <= 0:
                raise ValueError("transit_step_rad must be finite and positive")
            rotary = [j.joint_type != "prismatic" for j in morphology.arm_joints]
            self.transit_limits = np.where(rotary, transit_step_rad, self.limits)
        self.q = self.obs.q[self.arm]
        # Keep the held tool's reference fixed when the fingers subsequently open.
        widths = self.obs.gripper_width_m
        self.tcp = morphology.hand.tcp_at(float(widths[0])) if widths is not None else None
        self.pose = chain.forward_kinematics(self.q, tcp_local=self.tcp)[0]
        self.bias = np.zeros(3)
        self.free_effort = None
        hand = morphology.hand
        self.min_gap = hand.min_aperture_m + 0.002
        self.max_gap = hand.max_aperture_m - 0.002
        self.holding = widths is not None and self.min_gap < widths[0] < self.max_gap
        self.held_gap = float(widths[0]) if self.holding else 0.0
        self.tendon = morphology.metadata.get("tendon_driven", False)
        self.spread_ticks = 0
        self.last_flex_tick = None
        self.seating = False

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
        if not self.holding or width is None:
            self.spread_ticks = 0
            return
        if width[0] <= self.min_gap:
            raise _Stopped("lost_grasp")
        # Tendon jaws can spring apart for a few ticks at the rim. Count
        # consecutive loaded samples, including holds within a guarded move.
        spread = self.jaw_spread()
        if self.tendon:
            spread = round(spread, 6)
            self.spread_ticks = self.spread_ticks + 1 if spread > JAW_SPREAD_LIMIT_M else 0
            if (spread > TENDON_SPREAD_LIMIT_M or width[0] >= self.max_gap
                    or self.spread_ticks > TENDON_GRACE_TICKS):
                raise _Stopped("jaw_spread")
            if self.spread_ticks:
                # A hold inside move() can hide a transient change in grasp.
                # Once captured, even one such tick invalidates wrist depth.
                if self.seating:
                    raise _Stopped("slip_off_rim")
                self.last_flex_tick = self.steps
            elif self.obs_step < -0.0003 and self.cmd_step < 0:
                self.last_flex_tick = None
        elif spread > JAW_SPREAD_LIMIT_M:
            raise _Stopped("jaw_spread")

    def limited(self, goal: np.ndarray, limits: np.ndarray) -> np.ndarray:
        delta = goal - self.q
        scale = max(1., float(np.max(np.abs(delta) / limits)))
        return self.q + delta / scale

    def align(self, standoff: Transform, *, coarse: bool = False) -> None:
        goal = _mating_ik(self.chain, standoff, self.q, self.tcp, restarts=3)
        if goal is None:
            raise _Stopped("ik_unreachable")
        tol_d = 0.002 if coarse else 0.0003
        tol_a = 0.02 if coarse else 0.01
        for _ in range(20):
            prev = self.pose.p
            self.step(self.limited(goal, self.transit_limits), self.closed)
            distance = np.linalg.norm(self.pose.p - standoff.p)
            angle = np.linalg.norm(rot_to_rotvec(self.pose.R @ standoff.R.T))
            if distance < tol_d and angle < tol_a:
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

    def refine_entry(self, entry: Transform) -> np.ndarray:
        """Reobserve after each lateral move, keeping the original axial reference."""
        # Project the original hole onto the TCP plane. Moving both by the
        # same correction preserves the full off-centre grasp transform.
        reference, paired = entry.p, None
        if isinstance(entry, SocketEntryPose):
            tip = entry.socket_center - entry.p
            reference = entry.socket_center - (tip @ self.n) * self.n
            paired = entry.paired_slots
        target = None
        for _ in range(2):
            frame = next((c for c in self.obs.cameras if c.frame == "wrist"
                          or c.name in ("hand_camera", "wrist_camera", "wrist")), None)
            if frame is None:
                break
            wrist = None
            if frame.frame == "wrist":
                # Wrist and fingertip TCP can differ in position and rotation.
                link = self.chain.forward_kinematics(self.q)[1][-1]
                mount = self.chain.morphology.metadata.get("wrist_transform")
                if mount is not None and not isinstance(mount, Transform):
                    mount = Transform.from_matrix(mount)
                wrist = link if mount is None else link @ mount
            # Always project against the initial estimate. A static image
            # must not accumulate the same correction over several ticks.
            measured = refine_socket_entry_from_hand_camera(
                frame, reference, self.n, wrist_pose=wrist, paired_slots=paired,
            )
            if measured is not None:
                target = entry.p + (measured - reference)
            if target is None:
                break
            standoff = target - STANDOFF_M * self.n
            if np.linalg.norm(self.pose.p - standoff) < 0.0003:
                break
            self.move(standoff, entry.R, transit=True)
        return entry.p if target is None else target

    def move(
        self, p: np.ndarray, R: np.ndarray, *, opened: bool = False, guarded: bool = False,
        transit: bool = False, fast_bore: bool = False,
    ) -> None:
        """Move to a visual correction or issue one rate-limited contact probe."""
        goal = _mating_ik(self.chain, Transform(p + self.bias, R), self.q, self.tcp)
        if goal is None:
            raise _Stopped("ik_unreachable")
        grip = self.opened if opened else self.closed
        if transit:
            # One wrist measurement can require multiple bounded joint steps.
            ticks = int(np.ceil(np.max(abs(goal - self.q) / self.transit_limits)))
            for _ in range(ticks):
                self.step(self.limited(goal, self.transit_limits), grip)
            return
        lim = np.minimum(self.transit_limits, 0.35) if fast_bore else self.limits
        goal = self.limited(goal, lim)
        self.step(goal, grip)
        need_hold = (
            guarded and self.cmd_step > 0
            and self.obs_step < (0.0015 if fast_bore else 0.5 * self.cmd_step)
            and self.obs_step < 0.5 * self.cmd_step
        )
        if need_hold:
            # Hold the same command to distinguish a slow servo from a hard
            # stop. Measure the entire response to this one requested advance.
            demand, travel = self.cmd_step, self.obs_step
            for _ in range(1 if fast_bore else 3):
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
        half_span = 0.5 * np.abs(self.opened - start) + 1e-5
        remaining = np.abs(self.opened - self.obs.q[self.fingers])
        # Multi-link / 6-bar hands can still be actively opening after 3 settle
        # ticks; wait up to 15 additional ticks while finger encoders move.
        for _ in range(15):
            if not np.any(remaining > half_span) or self.steps >= self.max_steps:
                break
            prev_f = self.obs.q[self.fingers].copy()
            self.step(hold, self.opened)
            remaining = np.abs(self.opened - self.obs.q[self.fingers])
            if not np.any(np.abs(self.obs.q[self.fingers] - prev_f) > 1e-5):
                break
        if np.any(remaining > half_span):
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
        max_wedge_recoveries: int = 3,
        max_steps: int = 260,
    ) -> MatingTrace:
        """Seat a held peg and report its measured depth before any withdrawal.

        entry_pose is the TCP pose at first contact. Supply SocketEntryPose
        for a laterally offset tool. A plain pose assumes a centred tool.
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
        transit = entry_pose.transit_step_rad if side and isinstance(entry_pose, SocketEntryPose) else None
        servo = _Servo(hal, self.chain, self.morphology, n, self.max_step_rad, max_steps, transit)
        p, R = entry_pose.p, entry_pose.R
        R_seat = R
        touchdown = False
        contact_axial = 0.0
        searched = recoveries = 0
        engagement = np.zeros(2)
        depth = 0.0
        regrip_shift = 0.0
        success = False
        tilt = 0.0
        timings_ms = {}

        def axial() -> float:
            return monitor.axial_progress(servo.pose.p, p, n)

        def capture_depth() -> float:
            # A direct drop has no spiral point. Measure its actual displacement
            # from the corrected entry. After a rim search, allow the captured
            # offset but reject a shaft that wanders away from that point.
            drift = plane.T @ (servo.pose.p - p) - engagement
            if round(float(np.linalg.norm(drift)), 6) >= MAX_CAPTURE_DRIFT_M:
                raise _Stopped("slip_off_rim" if touchdown else "missed_socket")
            return axial() - contact_axial

        def engaged() -> bool:
            # Quantize to micrometres so numerical IK error at an exactly
            # 3 mm preload does not send a captured peg to the next sample.
            return monitor.detect_hole_engagement(
                round(axial() - contact_axial, 6), 0.0, float(np.linalg.norm(plane.T @ servo.error))
            )

        def shaft_binding(depth: float, *, fast: bool = False) -> bool:
            # Once the tip is inside, lateral resistance alone can indicate a
            # wedge even while the wrist is still moving down.
            if fast:
                return (round(depth, 6) >= monitor.drop_threshold_m and servo.cmd_step > 0
                        and servo.obs_step < 0.0015)
            return (round(depth, 6) >= monitor.drop_threshold_m and servo.cmd_step > 0
                    and (servo.obs_step < 0.25 * servo.cmd_step
                         or np.linalg.norm(plane.T @ servo.error) > 0.002))

        def unload_wedge(depth: float) -> tuple[np.ndarray, float]:
            nonlocal recoveries, R_seat
            if not compliant or recoveries >= max_wedge_recoveries:
                raise _Stopped("wedged")
            # Unload from the actual stopped pose, not the unreachable setpoint,
            # and keep a bounded (<= 3 deg) orientation relaxation during seating
            # so a lightly tilted bore does not immediately re-wedge on resume.
            offset = plane.T @ (servo.pose.p - origin)
            correction = rot_to_rotvec(servo.pose.R @ R_seat.T)
            angle = float(np.linalg.norm(correction))
            relaxed = rodrigues(correction, angle / 2) @ R_seat if angle > 1e-8 else R_seat
            total_corr = rot_to_rotvec(relaxed @ R.T)
            total_angle = float(np.linalg.norm(total_corr))
            max_relax = float(np.deg2rad(3.0))
            if total_angle > max_relax:
                relaxed = rodrigues(total_corr, max_relax) @ R
            R_seat = relaxed
            backoff = depth - 0.003
            for _ in range(8):
                servo.move(origin + plane @ offset + (backoff - regrip_shift) * n, R_seat)
                depth = capture_depth() + regrip_shift
                if depth <= backoff + 0.00004:
                    break
            if depth > backoff + 0.001:
                raise _Stopped("backoff_stalled")
            recoveries += 1
            return offset, depth

        try:
            # Settle at the standoff before using small tracking errors as contact.
            deep_task = side and target_depth_m > 0.05
            servo.align(Transform(p - STANDOFF_M * n, R), coarse=deep_task)
            if side and enable_spiral_search and servo.obs.cameras:
                t = perf_counter()
                p = servo.refine_entry(entry_pose)
                timings_ms["hand_camera"] = 1000 * (perf_counter() - t)

            # Measure single-tick tracking in free space. A slow drive needs
            # more commanded travel to produce the same light search probe.
            response = 1.0
            guard = 0.007 if side else GUARDED_DISTANCE_M
            free_step = 0.020 if side else 0.010
            while axial() < -guard:
                advance = min(-guard + (0.001 if side else 0.003), axial() + free_step)
                servo.move(p + advance * n, R, fast_bore=deep_task)
                if servo.cmd_step > 0 and servo.obs_step <= 0.0001:
                    # Confirm an unexpectedly high surface under the guard.
                    break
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
                    contact_axial = axial()
                    if abs(round(contact_axial, 6)) > MAX_RIM_ERROR_M:
                        raise _Stopped("missed_socket")
                    touchdown = True
                    break
                if axial() >= direct_depth - 0.0001:
                    capture_depth()
                    if engaged():
                        break
                if advance == target_depth_m and servo.last_advance <= 0.00001:
                    raise _Stopped("unstable_contact")

            def run_spiral(
                base_center: np.ndarray,
                ref_axial: float,
                spiral_policy: SpiralSearchPolicy,
            ) -> np.ndarray:
                nonlocal searched, tilt
                preload = min(preload_m, target_depth_m)
                if not side and servo.jaw_spread() > 0.001:
                    servo.move(base_center - (0.001 if servo.tendon else 0.003) * n, R)
                # Spend spare ticks on unloaded transfers for a held upright
                # peg. Keep one light probe per remaining sample and leave
                # room for seating, unloading, and the optional release.
                lift_ticks = 0
                finish = int(np.ceil(target_depth_m / SEATING_STEP_M)) + 1
                if release_after:
                    finish += RELEASE_TICKS
                if servo.holding and not side:
                    budget = max(0, max_steps - servo.steps - finish)
                    n_samples = sum(1 for _ in islice(spiral_policy, budget))
                    spare = max(0, budget - n_samples)
                    lift_ticks = spare // 2 if servo.tendon else spare
                local_searched = 0
                for du, dv in spiral_policy:
                    tilt = float(np.clip(chamfer_tilt_deg, -searched - 1, searched + 1))
                    lead = chamfer_tilt_rotation(n, u, tilt) @ R
                    target = base_center + du * u + dv * v
                    if local_searched < lift_ticks:
                        lift = 0.0014 if servo.tendon else 0.001
                        if axial() > ref_axial + 0.0006 and servo.steps + finish + 4 < max_steps:
                            # Lift straight out of a partial bore-lip catch before
                            # shifting laterally so the peg never snags or pivots.
                            servo.move(
                                servo.pose.p - (axial() - ref_axial + lift) * n, lead,
                            )
                        servo.move(target - lift * n, lead)
                    if side:
                        # One command per side sample must be able to cross
                        # the engagement threshold on an unobstructed stroke.
                        probe = min(preload, SEATING_STEP_M / response)
                    else:
                        # Allow for the gap after lifting the upright peg.
                        gap = max(0., ref_axial - axial())
                        base_probe = 0.00085 if servo.tendon else 0.00045
                        probe = min(preload, (base_probe + (1 - response) * gap) / response)
                    servo.move(target + probe * n, lead)
                    searched += 1
                    local_searched += 1
                    # Load the peg progressively only while it advances. On a
                    # flat face the next lateral sample is due immediately.
                    descended = False
                    rim_thresh = 0.00055 if servo.tendon else 0.00035
                    for _ in range(0 if side else 4):
                        drop = axial() - ref_axial
                        if round(drop, 6) >= monitor.drop_threshold_m:
                            break
                        if drop <= rim_thresh:
                            # After an unloaded lift on a tendon jaw, allow at most
                            # one extra tick if the wrist is still above the rim.
                            if servo.tendon and not descended and drop < 0.0 and servo.obs_step > 0.00025:
                                descended = True
                                servo.move(target + probe * n, lead)
                                continue
                            break
                        if servo.obs_step <= 0.00005:
                            break
                        servo.move(target + min(preload, drop + 0.002) * n, lead, guarded=True)
                    # Freeze the search even when the side load is too large
                    # to count as clean engagement. Unload before seating.
                    if round(axial() - ref_axial, 6) >= monitor.drop_threshold_m:
                        return np.array([du, dv])
                raise _Stopped("search_exhausted")

            if touchdown:
                if not enable_spiral_search:
                    raise _Stopped("blocked_at_entry")
                engagement = run_spiral(p + contact_axial * n, contact_axial, policy)

            # Keep the first capture in the trace even while relaxing side load.
            offset = engagement.copy()
            origin = p + contact_axial * n
            # The first drop after a levered stroke may be the peg slipping
            # past the rim even if the jaws have already sprung closed again.
            if (servo.last_flex_tick is not None
                    and servo.steps - servo.last_flex_tick <= TENDON_GRACE_TICKS):
                raise _Stopped("slip_off_rim")
            servo.seating = True
            depth = capture_depth()
            if shaft_binding(depth):
                offset, depth = unload_wedge(depth)
            if tilt:
                # Unwind by up to one degree per tick at fixed depth.
                unwind = int(np.ceil(abs(tilt)))
                for i in reversed(range(unwind)):
                    lead = chamfer_tilt_rotation(n, u, tilt * i / unwind) @ R
                    servo.move(origin + plane @ offset + depth * n, lead)
                    depth = capture_depth()

            reason = "seated"
            min_depth = (0.875 if compliant or not side else 0.70) * target_depth_m
            resumed_spiral = False
            regripped = False
            shallow_wedges = 0
            while depth < target_depth_m + (0.025 if regripped else 0.0) - 0.0001:
                if compliant:
                    # Follow the constrained shaft smoothly. Servo lag can
                    # otherwise integrate into a large sideways command.
                    measured = plane.T @ (servo.pose.p - origin)
                    offset += 0.6 * (measured - offset)
                deep_side = deep_task and round(depth, 6) >= 0.006
                step = (0.028 if deep_side else SIDE_SEATING_STEP_M) if side and round(depth, 6) >= 0.005 else SEATING_STEP_M
                goal_limit = target_depth_m + (0.025 if regripped else 0.0)
                goal = min(goal_limit, depth + step)
                servo.move(
                    origin + plane @ offset + (goal - regrip_shift) * n,
                    R_seat, guarded=True, fast_bore=deep_side,
                )
                depth = capture_depth() + regrip_shift
                lateral = plane.T @ servo.error
                if (
                    round(depth, 6) >= min_depth
                    and servo.obs_step < 0.30 * servo.cmd_step
                    and np.linalg.norm(lateral) < 0.0015
                ):
                    reason = "bottom_out"
                    break
                if (
                    deep_task and not regripped
                    and depth >= 0.35 * target_depth_m
                    and servo.cmd_step > 0 and servo.obs_step < 0.0015
                ):
                    # Long shaft is guided inside the bore while the gripper
                    # housing reached the fixture front face. Open, retract
                    # along the exposed tail, re-clamp, and push home.
                    regripped = True
                    shift_m = min(0.065, max(0.050, target_depth_m - depth + 0.020))
                    cur_p = servo.pose.p.copy()
                    servo.holding = False
                    hold_q = servo.q.copy()
                    servo.step(hold_q, servo.opened)
                    retract_p = cur_p - shift_m * n
                    for _ in range(8):
                        servo.move(retract_p, R_seat, opened=True, transit=True)
                        if float((cur_p - servo.pose.p) @ n) >= shift_m - 0.010:
                            break
                    hold_q = servo.q.copy()
                    for _ in range(2):
                        servo.step(hold_q, servo.closed)
                    if servo.obs.gripper_width_m is not None:
                        servo.held_gap = float(servo.obs.gripper_width_m[0])
                        servo.holding = servo.min_gap < servo.held_gap < servo.max_gap
                    regrip_shift = float((cur_p - servo.pose.p) @ n)
                    depth = capture_depth() + regrip_shift
                    continue
                if shaft_binding(depth, fast=deep_side) or (
                    not deep_side and monitor.detect_wedge(
                        servo.obs_step, servo.cmd_step, float(np.linalg.norm(servo.error)), servo.effort
                    )
                ):
                    if (not side and enable_spiral_search and not resumed_spiral
                            and depth < 0.010):
                        shallow_wedges += 1
                        if shallow_wedges >= 2:
                            # Repeated stalls inside a shallow counterbore/mouth
                            # indicate an offset inner bore under a stepped rim.
                            # Resume spiral search on the counterbore floor.
                            resumed_spiral = True
                            ledge_axial = axial()
                            ledge_offset = plane.T @ (servo.pose.p - origin)
                            servo.seating = False
                            R_seat = R
                            sub_policy = SpiralSearchPolicy(min(search_radius_m, 0.010), spiral_pitch_m)
                            delta_uv = run_spiral(
                                p + ledge_axial * n + plane @ ledge_offset,
                                ledge_axial,
                                sub_policy,
                            )
                            engagement = ledge_offset + delta_uv
                            offset = engagement.copy()
                            servo.seating = True
                            depth = capture_depth()
                            continue
                    offset, depth = unload_wedge(depth)

            # Unload the final PD setpoint at the measured wrist pose with
            # jaws closed. A blocked, elastic wrist can spring back here.
            # Hold this unloaded pose while opening to avoid tipping the peg.
            servo.move(servo.pose.p, servo.pose.R)
            depth = capture_depth() + regrip_shift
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
            timings_ms=timings_ms,
        )
