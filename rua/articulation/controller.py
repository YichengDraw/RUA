"""Live TCP control for pulling a grasped, single-axis mechanism."""

from __future__ import annotations

import re
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from rua.hal.contract import RobotCapabilities, RobotHAL, RobotObservation
from rua.morphology.kinematics import KinematicChain
from rua.types import (
    ArticulationTrace,
    RobotMorphology,
    SceneSnapshot,
    Transform,
    normalize,
    rodrigues,
    rot_to_rotvec,
)

from .screw_id import ScrewAxisIdentifier

if TYPE_CHECKING:
    from rua.perception.scene import ScenePerceiver
    from rua.planning.planner import MotionPlanner


def _components(points, radius=.013):
    """Connected returns, largest first. Split narrow gaps between mounts and bar."""
    from rua.perception.pointcloud import _euclidean_clusters

    labels = _euclidean_clusters(points, radius)
    groups, counts = np.unique(labels, return_counts=True)
    for i in np.argsort(-counts):
        if counts[i] < 8:
            break
        yield points[labels == groups[i]]


def _fixture_regions(points, distances, height, face, tree, colors):
    """Return one connected accent and the exposed front and upper surfaces."""
    if tree is not None:
        distance, indices = tree.query(points)
        rgb = np.asarray(colors[indices], dtype=float)
        saturation = np.ptp(rgb, axis=1) / np.maximum(1e-6, rgb.max(axis=1))
        median = np.median(saturation)
        spread = np.median(abs(saturation - median))
        accent = points[(distance < .009) & (saturation > median + max(.12, 3 * spread))]
        largest = next(_components(accent), None)
        if largest is not None:
            yield largest, True
    limit = np.percentile(distances, .5) + .045
    if face is not None:
        limit = min(limit, face - .010)
    for part in _components(points[distances <= limit]):
        yield part, False
    for part in _components(points[height >= np.percentile(height, 99.5) - .045]):
        yield part, False


def _front_plane(points, toward, up):
    """Fit the dominant upright panel near the robot-facing end of a fixture."""
    side = np.cross(up, toward)
    height = points @ up
    low, high = np.percentile(height, [1, 99])
    middle = points[(height > low + .1 * (high - low)) & (height < high - .1 * (high - low))]
    if len(middle) < 24:
        return toward, None, None
    # A yawed cabinet's nearest corner can be closer than part of its handle.
    # Find the best-supported depth band, then refine its normal continuously.
    best = 0
    panel = None
    for angle in np.linspace(-np.pi / 4, np.pi / 4, 31):
        normal = np.cos(angle) * toward + np.sin(angle) * side
        depth = middle @ normal
        origin = np.percentile(depth, 0.5)
        counts, edges = np.histogram(depth, bins=origin + np.arange(-.006, .109, .003))
        support = counts[:-2] + counts[1:-1] + counts[2:]
        i = int(support.argmax())
        if support[i] > best:
            best = support[i]
            panel = middle[(depth >= edges[i]) & (depth <= edges[i + 3])]
    if panel is None or best < max(20, .10 * len(middle)):
        return toward, None, None
    basis = np.column_stack((toward, side))
    xy = (panel - panel.mean(0)) @ basis
    front = basis @ np.linalg.eigh(xy.T @ xy)[1][:, 0]
    if front @ toward < 0:
        front = -front
    depth = np.median(panel @ front)
    return front, depth, points[abs(points @ front - depth) < .006]


def _handle_frame(points, front, up, pad_depth, *, top=False, approach=None, radial=None):
    """Use the central section to ignore mounting posts at the ends of a bar."""
    centred = points - points.mean(0)
    major = np.linalg.eigh(centred.T @ centred)[1][:, -1]
    if approach is not None:
        z = normalize(approach)
    elif top:
        z = -up
    elif abs(major @ up) > .9:
        z, major = front, up
    elif abs(major @ up) < .3 and abs(major @ front) < .65:
        major = normalize(major - (major @ up) * up)
        z = np.cross(major, up)
        if z @ front < 0:
            z = -z
    else:
        z = front
    if abs(z @ major) > .90:
        # Seize an upright knob from above, with jaw force along the sweep.
        major = front if radial is None else radial
        if abs(major @ z) > .95:
            major = np.eye(3)[np.argmin(abs(z))]
    y = normalize(np.cross(z, major))
    rotation = np.column_stack((np.cross(y, z), y, z))
    local = points @ rotation
    lo, hi = np.percentile(local, [2, 98], axis=0)
    midpoint = (lo + hi) / 2
    length = hi[0] - lo[0]
    if length > 1.6 * (hi[1] - lo[1]):
        core = local[abs(local[:, 0] - midpoint[0]) < .32 * length]
        if len(core) >= 10:
            lo[1:], hi[1:] = np.percentile(core[:, 1:], [2, 98], axis=0)
            midpoint[1:] = (lo[1:] + hi[1:]) / 2
    width, depth = hi[1:] - lo[1:]
    # A single camera may see only the leading surface of a bar. Place
    # that face inside the fingers, bounded by the measured pad depth.
    if depth < .005:
        midpoint[2] += min(.5 * width, .8 * pad_depth)
    return Transform(rotation @ midpoint, rotation), float(width), length, depth


class _Stop(Exception):
    """Controlled exit from any phase, including free motion and recovery."""


class _Unreachable(_Stop):
    """A probe may skip an infeasible direction without ending the pull."""


class _NoApproach(_Stop):
    """No grasp transit was found. The hand has not moved onto the bar."""


class _Servo:
    """Per-execution encoder state, aperture mapping and bounded joint commands."""

    def __init__(self, controller: ArticulationController, hal: RobotHAL, budget: int,
                 obs: RobotObservation | None = None):
        self.hal = hal
        self.obs = hal.observe() if obs is None else obs
        self.holding_gap = 0.
        self.empty_gap = 0.
        self._pose = None
        self.narrow_ticks = 0
        self.loaded_pad = 0.
        self.chain = controller.chain
        self.planner = controller.planner
        self.limit = controller.max_step_rad
        self.budget = budget
        self.steps = 0
        self.peak = self.residual = 0.0
        morph = controller.morphology
        self.n = morph.dof
        self.hand = hand = morph.hand
        self.open_width = hand.max_aperture_m
        self.esdf = controller._esdf
        self.arc = None
        self.line = None
        self.inward_slide = False
        self.free_steps = np.array([
            min(0.02, self.limit) if joint.joint_type == "prismatic" else self.limit
            for joint in morph.arm_joints
        ])
        size = hal.capabilities.dof
        jaw = hal.capabilities.gripper_width_index
        if len(self.obs.q) != size or size < self.n:
            raise ValueError("HAL arm channels do not match the morphology")
        self.widths = np.array([hand.min_aperture_m, hand.max_aperture_m])
        if size == self.n + 1 and (jaw is not None or len(hand.open_ctrl) != 1):
            # A virtual jaw exposes physical aperture, even for a two-finger hand.
            self.indices = [self.n if jaw is None else jaw]
            self.positions = self.widths[:, None]
        else:
            self.indices = list(hand.hand_joint_indices)
            if sorted(self.indices) != list(range(self.n, size)):
                self.indices = list(range(self.n, size))
            sampled = morph.metadata.get("hand_q_samples")
            gaps = hand.aperture_samples_m
            if not self.indices:
                self.positions = np.empty((2, 0))
            elif sampled is not None and gaps is not None and len(gaps) > 1:
                order = np.argsort(gaps)
                self.widths = np.asarray(gaps)[order]
                self.positions = np.asarray(sampled)[order]
            elif len(hand.open_ctrl) == len(self.indices):
                self.positions = np.stack((hand.closed_ctrl, hand.open_ctrl))
            else:
                # Uncalibrated opposed slides each travel half the aperture.
                self.positions = np.tile(self.widths[:, None] / len(self.indices),
                                         (1, len(self.indices)))
        if (self.positions.shape != (len(self.widths), len(self.indices))
                or any(i < self.n for i in self.indices)):
            raise ValueError("HAL arm and hand channels do not match the morphology")

    @property
    def arm(self) -> np.ndarray:
        return self.obs.q[:self.n]

    @property
    def width(self) -> float:
        if self.obs.gripper_width_m is not None:
            return float(np.ravel(self.obs.gripper_width_m)[0])
        # Project opposing (possibly reversed) finger encoders onto their sweep.
        travel = self.positions[-1] - self.positions[0]
        if travel @ travel < 1e-12:
            return self.hand.max_aperture_m
        return float(np.interp(self.obs.q[self.indices] @ travel,
                               self.positions @ travel, self.widths))

    @property
    def slipped(self) -> bool:
        return self.width < self.hand.min_aperture_m + .0015 or self.narrow_ticks >= 2

    @property
    def contact_pose(self) -> Transform:
        """Estimate the bar centre from the pad carrying the load.

        A coupled jaw can spread appreciably while the bar stays put. Account
        for that motion in measured travel, keeping IK at the physical TCP.
        """
        pose = self.pose
        spread = .5 * max(0., self.width - self.holding_gap)
        if not self.loaded_pad or not spread:
            return pose
        return Transform(pose.p + self.loaded_pad * spread * pose.R[:, 1], pose.R)

    def fk(self, q: np.ndarray) -> Transform:
        return self.chain.forward_kinematics(q, tcp_local=self.hand.tcp_at(self.width))[0]

    @property
    def pose(self) -> Transform:
        if self._pose is None:
            self._pose = self.fk(self.arm)
        return self._pose

    def ik(self, pose: Transform, *, seed=None, free=False, max_rot: float | None = None,
           rot_weight: float | None = None, restarts: int = 0) -> np.ndarray:
        q, dp, dr, _ = self.chain.inverse_kinematics(
            pose, self.arm if seed is None else seed, tcp_local=self.hand.tcp_at(self.width),
            pos_tol=.00005, rot_tol=.002, restarts=restarts, max_iters=45,
            rot_weight=(.30 if free else .09) if rot_weight is None else rot_weight,
        )
        rot_lim = (.06 if free else .14) if max_rot is None else max_rot
        if dp > .004 or dr > rot_lim:
            raise _Unreachable("unreachable_pose")
        return q

    def push_ik(self, pose: Transform, *, seed=None) -> np.ndarray:
        """Use the same position-first solve for stroke selection and execution."""
        return self.ik(pose, seed=seed, rot_weight=.02, max_rot=.55)

    @property
    def capabilities(self) -> RobotCapabilities:
        return self.hal.capabilities

    def observe(self) -> RobotObservation:
        self.obs = self.hal.observe()
        self._pose = None
        return self.obs

    def _record(self, target, obs):
        self.obs = obs
        self._pose = None
        self.steps += 1
        # A single compressed reading on a thin bar is common under load.
        narrow = self.width <= max(self.empty_gap, .50 * self.holding_gap)
        self.narrow_ticks = self.narrow_ticks + 1 if narrow else 0
        self.residual = float(np.linalg.norm(target - self.arm))
        self.peak = max(self.peak, self.residual)

    def step(self, action: np.ndarray, *, mode: str = "joint_pos") -> RobotObservation:
        """An injected regrasp callback shares the controller's tick budget."""
        if self.steps >= self.budget:
            raise _Stop("max_steps")
        target = action[:self.n]
        if mode == "joint_delta":
            target = self.arm + target
        self._record(target, self.hal.step(action, mode=mode))
        return self.obs

    def tick(self, q: np.ndarray, width: float):
        if self.steps >= self.budget:
            raise _Stop("max_steps")
        cmd = self.obs.q.astype(float, copy=True)
        cmd[:self.n] += np.clip(q - self.arm, -self.limit, self.limit)
        cmd[self.indices] = [np.interp(width, self.widths, joint) for joint in self.positions.T]
        obs = yield cmd
        self._record(cmd[:self.n], obs)
        return cmd[:self.n]

    def grip(self, width: float):
        arm = self.arm.copy()
        previous = self.width
        # Permit damped fingers to settle, including a slow tendon transmission.
        for _ in range(max(6, round(.65 * self.obs.control_hz))):
            yield from self.tick(arm, width)
            actual = self.width
            if (self.steps == self.budget or abs(actual - width) < .0006
                    or abs(actual - previous) < .00012):
                break
            previous = actual

    def move(self, q: np.ndarray, width: float, *, settle=False):
        start = self.arm.copy()
        count = max(1, int(np.ceil(np.max(abs(q - start) / self.free_steps))))
        for k in range(1, count + 1):
            yield from self.tick(start + (q - start) * (k / count), width)
        if settle:
            for _ in range(max(4, round(.18 * self.obs.control_hz))):
                if np.max(abs(q - self.arm)) < .0008:
                    break
                yield from self.tick(q, width)

    def _arc_cost(self, grasp, pose):
        """Prefer elbow branches that can also turn or translate through the stroke."""
        cost = 0.
        seed = grasp
        if self.arc is not None:
            axis, pivot, turn = self.arc
            for angle in np.linspace(turn / 4, turn, 4):
                rot = rodrigues(axis, angle)
                target = Transform(pivot + rot @ (pose.p - pivot), rot @ pose.R)
                try:
                    seed = self.ik(target, seed=seed)
                except _Unreachable:
                    return cost + 6.
                if hasattr(self.planner, "state_clearance") and self.planner.state_clearance(seed) < 0:
                    cost += 1.
            return cost
        if self.line is not None:
            axis, travel = self.line
            solve = self.push_ik if self.inward_slide else self.ik
            for dist in np.linspace(travel / 4, travel, 4):
                target = Transform(pose.p + dist * axis, pose.R)
                try:
                    seed = solve(target, seed=seed)
                except _Unreachable:
                    return np.inf if self.inward_slide else cost + 6.
                if hasattr(self.planner, "state_clearance") and self.planner.state_clearance(seed) < 0:
                    cost += 1.
        return cost

    def _approaches(self, pose, standoff):
        """Evaluate both jaw symmetries at both endpoints on the same IK branch."""
        clearance = getattr(self.planner, "state_clearance", None)
        candidates = []
        pre = pose.p - standoff * pose.R[:, 2]
        lo, hi = np.maximum(self.chain.lower, -np.pi), np.minimum(self.chain.upper, np.pi)
        seeds = [self.arm, (lo + hi) / 2]
        if self.n > 6:
            seeds.extend(np.random.default_rng(137).uniform(lo, hi, (6, self.n)))
        flipped = pose.R @ np.diag([-1., -1., 1.])
        for seed in seeds:
            for r in (pose.R, flipped):
                try:
                    q = self.ik(Transform(pre, r), seed=seed, free=True)
                except _Unreachable:
                    continue
                solutions = [(q, r)]
                # Re-seed the opposite symmetry on this elbow branch, including
                # when the first solution has its wrist near a joint limit.
                if self.n > 6 and self.chain.upper[-1] - self.chain.lower[-1] > np.pi:
                    wrist = q.copy()
                    wrist[-1] -= np.copysign(np.pi, q[-1])
                    other = flipped if r is pose.R else pose.R
                    try:
                        solutions.append((self.ik(Transform(pre, other), seed=wrist, free=True), other))
                    except _Unreachable:
                        pass
                for start, rotation in solutions:
                    if any(np.linalg.norm(start - item[1]) < .04 for item in candidates):
                        continue
                    try:
                        grasp = self.ik(Transform(pose.p, rotation), seed=start, free=True)
                    except _Unreachable:
                        continue
                    margin = min(clearance(start), clearance(grasp)) if clearance else np.inf
                    if self.esdf is not None and clearance:
                        margin = min(margin, clearance(start, esdf=self.esdf))
                    if margin < 0:
                        continue
                    jump = np.linalg.norm(start - self.arm) + np.linalg.norm(grasp - start)
                    cost = jump - 50 * min(margin, .012)
                    cost += self._arc_cost(grasp, Transform(pose.p, rotation))
                    if not np.isfinite(cost):
                        continue
                    if clearance and self.esdf is not None:
                        via = np.linspace(self.arm, start, 10)[1:-1]
                        if any(clearance(v, esdf=self.esdf) < 0 for v in via):
                            cost += 5
                    candidates.append((cost, start, rotation))
            if candidates and min(c[0] for c in candidates) < 2.5:
                break
        return sorted(candidates, key=lambda candidate: candidate[0])

    def _approach_path(self, candidates):
        """Plan a transit only after ranking both jaw symmetries."""
        for _, q, rotation in candidates:
            if self.planner is None:
                path = [q]
            else:
                opts = {}
                if self.esdf is not None:
                    opts["esdf"] = self.esdf
                if hasattr(self.planner, "state_clearance"):
                    gap = min(self.planner.state_clearance(v, **opts) for v in (self.arm, q))
                    opts["min_clearance_m"] = max(0., min(.004, gap - 1e-6))
                if self.esdf is not None:
                    opts["max_iters"] = 150
                plan = self.planner.plan(self.arm, q, step_rad=self.limit, **opts)
                if not plan.success:
                    continue
                path = plan.waypoints[1:]
            return path, q, rotation
        return None

    def _transit(self, approach, width):
        path, q, _ = approach
        for waypoint in path:
            yield from self.move(waypoint, width)
        yield from self.move(q, width, settle=True)

    def grasp(self, pose: Transform, close: float, standoff: float, *, alternates=()):
        self.holding_gap = self.loaded_pad = 0.
        self.narrow_ticks = 0
        yield from self.grip(self.open_width)
        reachable = False
        for candidate in (pose, *alternates):
            solutions = self._approaches(candidate, standoff)
            reachable |= bool(solutions)
            approach = self._approach_path(solutions)
            if approach is not None:
                pose = candidate
                break
        else:
            raise _NoApproach("approach_blocked" if reachable else "unreachable_pose")

        yield from self._transit(approach, self.open_width)
        rotation = approach[2]
        for distance in np.linspace(standoff, 0., round(standoff / .010) + 1)[1:]:
            goal = Transform(pose.p - distance * rotation[:, 2], rotation)
            yield from self.move(self.ik(goal), self.open_width, settle=distance == 0)
        if np.linalg.norm(self.pose.p - pose.p) > .012:
            raise _Stop("approach_stalled")
        yield from self.grip(close)
        if self.narrow_ticks == 1:
            yield from self.tick(self.arm, close)
        self.holding_gap = self.width
        return pose

    def front_push(self, handle, width, rotations, *, recontact=False):
        """Bring the closed fingertips to the bar before measuring slide travel."""
        closed = self.hand.min_aperture_m
        axis, _ = self.line
        pre = handle.p - .040 * axis
        # Approximate the front face from the measured bar cross-section.
        face = handle.p - min(.040, .5 * width) * axis
        local = recontact and np.linalg.norm(self.pose.p - handle.p) < .030
        if local:
            # Withdraw along the just-traversed slide before closing the pads.
            # A new transit here can be blocked by the bar's old sensed position.
            yield from self.grip(self.open_width)
            for point in np.linspace(self.pose.p, pre, 6)[1:]:
                q = self.push_ik(Transform(point, self.pose.R))
                yield from self.move(q, self.open_width)
        yield from self.grip(closed)
        if local:
            rotations = [self.pose.R, *rotations]
        reachable = False
        fallback_q = None
        for rotation in rotations:
            try:
                q = self.ik(Transform(pre, rotation), restarts=4, rot_weight=.05, max_rot=.55)
                contact = Transform(face, self.fk(q).R)
                touch = self.push_ik(contact, seed=q)
            except _Unreachable:
                continue
            if not np.isfinite(self._arc_cost(touch, contact)):
                continue
            reachable = True
            if fallback_q is None:
                fallback_q = (q, contact.R)
            if local and np.max(abs(q - self.arm)) <= .01:
                # Already at the standoff on this wrist branch.
                approach = ([], q, contact.R)
            else:
                approach = self._approach_path([(0., q, contact.R)])
            if approach is not None:
                break
        else:
            if fallback_q is not None:
                # High hover clearance transit above the open drawer before descending to pre.
                q, rot = fallback_q
                hover_p = pre + np.array([0., 0., .14])
                try:
                    q_hover = self.ik(Transform(hover_p, rot), seed=q, restarts=2, rot_weight=.05, max_rot=.55)
                    via = self._approach_path([(0., q_hover, rot)])
                    if via is not None:
                        approach = ([*via[0], q_hover], q, rot)
                    else:
                        approach = ([q_hover], q, rot)
                except _Unreachable:
                    raise _NoApproach("approach_blocked")
            else:
                raise _NoApproach("approach_blocked" if reachable else "unreachable_pose")

        yield from self._transit(approach, closed)
        for point in np.linspace(pre, face, 5)[1:]:
            goal = Transform(point, self.pose.R)
            yield from self.move(self.push_ik(goal), closed)
        if np.linalg.norm(self.pose.p - face) > .012:
            raise _Stop("approach_stalled")


class ArticulationController:
    """Follow a measured handle trajectory using a robot's own FK, IK and HAL."""

    CLOSED_STOP_FRACTION = .75

    def __init__(
        self,
        chain: KinematicChain,
        morphology: RobotMorphology,
        planner: MotionPlanner | None = None,
        perceiver: ScenePerceiver | None = None,
        max_step_rad: float = 0.14,
    ) -> None:
        if not np.isfinite(max_step_rad) or max_step_rad <= 0:
            raise ValueError("expected a positive finite joint step")
        self.chain = chain
        self.morphology = morphology
        self.planner = planner
        self.perceiver = perceiver
        self.max_step_rad = max_step_rad
        self.identifier = ScrewAxisIdentifier()
        self._fixture = self._panel = self._esdf = None

    def find_handle_pose(
        self,
        scene: SceneSnapshot,
        query: str = "handle",
        *,
        approach_hint: np.ndarray | None = None,
        rgbd: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[Transform, float]:
        """Find a separate bar or isolate the projecting region of a larger fixture.

        SceneSnapshot retains only mean colours. Optional calibrated RGB-D returns
        supply colour per point for the same robot-masked scene geometry.
        """
        from scipy.spatial import cKDTree

        self._fixture = self._panel = self._esdf = None
        hand = self.morphology.hand
        base = self.morphology.base_pose.p
        up = normalize(scene.table_normal)
        words = set(re.findall(r"[^\W_]+", query.casefold()))
        tree = cKDTree(rgbd[0]) if rgbd is not None and len(rgbd[0]) else None
        best = -np.inf
        result = None
        explicit = None
        groups = [(o.points, o) for o in scene.objects]
        # Reconnect colour-split mounts and fixed obstacles for the geometric
        # context. The individual objects still participate as labelled bars.
        cloud = scene.all_scene_points if len(scene.all_scene_points) else scene.obstacle_points
        groups.extend((points, None) for points in _components(cloud, .018))

        for points, obj in groups:
            tags = set()
            if obj is not None:
                name = f"{obj.color_name} {obj.label} {obj.object_id}".casefold()
                tags = set(re.findall(r"[^\W_]+", name))
                if len(points) < 8:
                    corners = np.indices((2, 2, 2)).reshape(3, -1).T - .5
                    points = obj.obb_center + (corners * obj.obb_extents) @ obj.obb_axes.T
            offset = points.mean(0) - base
            toward = offset - (offset @ up) * up
            toward = normalize(toward) if np.linalg.norm(toward) > 1e-6 else np.eye(3)[0]
            height = points @ up
            # Ignore low fragments of the support surface and grounded pegs.
            if (not tags.intersection(words) and np.ptp(height) < hand.max_aperture_m
                    and np.percentile(points[:, 2], 5) < scene.table_z_m + .018):
                continue
            separated = _handle_frame(points, toward, up, hand.pad_depth_m, approach=approach_hint)
            _, width, length, depth = separated
            if (hand.min_aperture_m < width <= hand.max_aperture_m
                    and depth <= hand.max_aperture_m
                    and (tags.intersection(words) or (
                        (obj is not None or length > 1.3 * width)
                        and np.min(points[:, 2]) > scene.table_z_m + .012
                    ))):
                score = (8 * len(tags & words) + min(length / width, 6.) * .5
                         - 4 * np.linalg.norm(offset) + (obj.confidence if obj else 0.))
                if tags & words:
                    if explicit is None or score > explicit[0]:
                        explicit = score, separated[0], width
                elif score > best:
                    best, result = score, (separated[0], width, None, None)
                continue
            if len(points) < 32 or (obj is not None and len(scene.all_scene_points) > len(points)):
                continue

            front, face, panel = _front_plane(points, toward, up)
            distances = points @ front
            closest = np.percentile(distances, .5)
            highest = np.percentile(height, 99.5)
            colors = rgbd[1] if tree is not None else None
            for part, painted in _fixture_regions(points, distances, height, face, tree, colors):
                centre = part.mean(0)
                # A top knob has a support below it and no broad panel behind it.
                top = ((highest - centre @ up < .045)
                       and (face is None or face - centre @ front < .015))
                pivot = None
                if top:
                    lower = points[height < highest - .055]
                    if len(lower) < 16 or np.ptp(height) < .05:
                        continue
                    pivot = self.identifier.support_centre(lower, up, centre)
                elif (centre @ front > closest + .045 or
                      (face is not None and face - centre @ front < .012)):
                    continue
                pose, width, length, depth = _handle_frame(
                    part, front, up, hand.pad_depth_m, top=top, approach=approach_hint,
                    radial=None if pivot is None else centre - pivot,
                )
                if not (max(.004, hand.min_aperture_m) < width <= hand.max_aperture_m
                        and depth <= hand.max_aperture_m
                        and length <= .85 * np.linalg.norm(np.ptp(points, axis=0))):
                    continue
                if top and length > .8 * np.ptp(points @ pose.R[:, 0]):
                    continue
                if not top and length < 1.4 * width and not painted:
                    continue
                if not top and panel is not None and abs(pose.R[:, 0] @ up) > .85:
                    # An off-centre vertical handle suggests a hinge on the far edge.
                    side = np.cross(up, front)
                    edges = np.percentile((panel - pose.p) @ side, [2, 98])
                    if abs(edges.mean()) > .15 * np.ptp(edges) and np.ptp(edges) > length:
                        pivot = pose.p + edges[np.argmax(abs(edges))] * side
                        pivot += (face - pose.p @ front) * front
                score = (8 * len(tags & words) + 3 * painted + min(length / width, 5.) * .5
                         + np.log1p(len(part)) - 4 * np.linalg.norm(pose.p - base))
                if score > best:
                    gap = None if top or face is None else face - pose.p @ front
                    best, result = score, (pose, width, pivot, gap)
        if result is None:
            if explicit is None:
                raise ValueError("no handle cluster fits the jaw aperture")
            result = explicit[1], explicit[2], None, None
        pose, width, pivot, gap = result
        if explicit is not None:
            _, labelled_pose, labelled_width = explicit
            # A labelled standing knob may be segmented apart from its wheel.
            # Retain the support geometry only for the same physical feature.
            if (np.linalg.norm(labelled_pose.p - pose.p) > max(width, labelled_width)
                    or (pivot is None and gap is None)):
                pose, width, pivot, gap = labelled_pose, labelled_width, None, None
        if gap is not None:
            self._panel = (pose, gap, up)
        if self.planner is not None and len(scene.all_scene_points) > 100:
            from rua.planning.esdf import ESDFBuilder

            self._esdf = ESDFBuilder.build(scene.all_scene_points, table_z_m=scene.table_z_m,
                                          voxel_size=.010)
        if pivot is not None:
            self._fixture = (pose, pivot, up)
        return pose, width

    def _bar_grasp(self, pose, up, pivot, angle_deg, insertion):
        """Back the grip with a pad in the sensed gap on a coupled hand."""
        x, _, z = pose.R.T
        entry = pivot - pose.p if pivot is not None else -up
        sign = np.sign(np.cross(x, z) @ entry)
        rotation = rodrigues(x, sign * np.deg2rad(angle_deg)) @ pose.R
        offset = insertion * self.morphology.hand.pad_depth_m
        return Transform(pose.p + offset * rotation[:, 2], rotation)

    def _probe(self, servo: _Servo, hint: np.ndarray, close: float):
        """Keep a successful stroke. Unload a blocked test before changing axes."""
        anchor, anchor_q = servo.pose, servo.arm.copy()
        tested = []
        for candidate in (hint, -anchor.R[:, 2], anchor.R[:, 1], anchor.R[:, 0]):
            unit = normalize(candidate)
            if any(abs(unit @ d) > .995 for d in tested):
                continue
            tested.append(unit)
            for direction in (unit, -unit):
                poses = [anchor]
                travel = 0.
                for _ in range(20):
                    # Limit the lead over the wrist while collecting a full stroke
                    # at the loaded pad. A spreading jaw takes up travel first.
                    wrist_travel = direction @ (servo.pose.p - anchor.p)
                    step = min(.0035, .018 - travel)
                    goal = Transform(anchor.p + (wrist_travel + step) * direction, anchor.R)
                    try:
                        q = servo.ik(goal)
                    except _Unreachable:
                        break
                    yield from servo.tick(q, close)
                    if servo.slipped:
                        return None
                    if direction @ (goal.p - servo.pose.p) > .0015:
                        yield from servo.tick(q, close)
                        if servo.slipped:
                            return None
                    measured = servo.contact_pose
                    travel = direction @ (measured.p - anchor.p)
                    if travel > direction @ (poses[-1].p - anchor.p) + .0004:
                        poses.append(measured)
                    if travel >= .016:
                        break
                    if direction @ (servo.pose.p - anchor.p) - wrist_travel < .25 * step:
                        break
                delta = poses[-1].p - anchor.p
                # Retain an abbreviated stroke near a mechanical end stop.
                if direction @ delta > .004:
                    return normalize(delta), poses
                if np.linalg.norm(servo.arm - anchor_q) > .0001:
                    yield from servo.tick(anchor_q, close)
                    if servo.slipped:
                        return None
        raise _Stop("unreachable_probes")

    def execute(
        self,
        hal: RobotHAL,
        handle_pose: Transform,
        *,
        target_displacement: float = 0.18,
        mode: str = "auto",
        initial_direction_hint: np.ndarray | None = None,
        approach_and_grasp: bool = True,
        handle_width_m: float = 0.024,
        squeeze_m: float = 0.008,
        enable_screw_id: bool = True,
        enable_compliance: bool = True,
        max_steps: int = 240,
        regrasp_fn=None,
        release_after: bool = True,
    ) -> ArticulationTrace:
        """Open by metres of travel, or by radians for explicit revolute mode.

        Both trace distances use the reported joint's units. An auto-mode arc
        target is divided by the fitted radius. A short mechanical stop leaves
        success false. An optional regrasp_fn(control, last_valid_pose) can
        use control.capabilities, observe() and step() within the same tick
        budget, and may return False to abort.
        """
        generator = self.commands(
            hal, handle_pose, target_displacement=target_displacement, mode=mode,
            initial_direction_hint=initial_direction_hint, approach_and_grasp=approach_and_grasp,
            handle_width_m=handle_width_m, squeeze_m=squeeze_m, enable_screw_id=enable_screw_id,
            enable_compliance=enable_compliance, max_steps=max_steps, regrasp_fn=regrasp_fn,
            release_after=release_after,
        )
        try:
            action = next(generator)
            while True:
                action = generator.send(hal.step(action, mode="joint_pos"))
        except StopIteration as done:
            return done.value

    def commands(
        self, hal, handle_pose, *, target_displacement, mode, initial_direction_hint,
        handle_width_m, enable_screw_id, enable_compliance, max_steps, release_after,
        approach_and_grasp=True, squeeze_m=.008, regrasp_fn=None, initial_obs=None,
        prior=None, speed=1.,
    ):
        """One action per supplied observation, shared by execute and the DSL."""
        if mode not in ("auto", "prismatic", "revolute"):
            raise ValueError("mode must be auto, prismatic or revolute")
        if (not np.isfinite([target_displacement, handle_width_m, squeeze_m, speed]).all()
                or target_displacement <= 0 or handle_width_m <= 0
                or speed <= 0 or squeeze_m < 0 or max_steps < 1):
            raise ValueError("invalid travel, aperture, speed, squeeze or step budget")
        start_time = perf_counter()
        timings = {}
        phase, phase_start = "grasp", start_time

        def begin(next_phase: str) -> None:
            nonlocal phase, phase_start
            now = perf_counter()
            timings[phase] = (now - phase_start) * 1000
            phase, phase_start = next_phase, now

        servo = _Servo(self, hal, max_steps - int(release_after), initial_obs)
        close = max(servo.hand.min_aperture_m, handle_width_m - squeeze_m)
        direction = normalize(
            -handle_pose.R[:, 2] if initial_direction_hint is None else initial_direction_hint
        )
        identifier = self.identifier
        fixture = self._fixture if self._fixture and self._fixture[0] is handle_pose else None
        if fixture is not None and abs(direction @ fixture[2]) > .95:
            # A top grasp pulls along the jaw closure axis, not up the knob.
            direction = np.copysign(1., direction @ fixture[2]) * handle_pose.R[:, 1]
        inward = direction @ handle_pose.R[:, 2] > .9
        servo.inward_slide = (inward and fixture is None and mode != "revolute"
                              and (prior is None or prior.joint_type == "prismatic"))
        grasps = (handle_pose,)
        # A coupled spring jaw can slide along the bar under a pull. If space
        # behind it was observed, put the inner pad in the gap to bear the load.
        hand = servo.hand
        coupled = len(hand.open_ctrl) == 1 and len(hand.hand_joint_indices) > 1
        panel = self._panel if self._panel is not None and self._panel[0] is handle_pose else None
        if servo.inward_slide:
            up = panel[2] if panel else self.morphology.base_pose.R[:, 2]
            if abs(handle_pose.R[:, 0] @ up) < .3:
                # A horizontal bar can take the push on the front of the pads.
                grasps = tuple(self._bar_grasp(handle_pose, up, None, tilt, .05)
                               for tilt in (35, 45, 55, 25))
                if not coupled and panel is None:
                    # Keep a straight, centred pinch first on an isolated bar.
                    grasps = (handle_pose, *grasps)
                else:
                    servo.open_width = min(hand.max_aperture_m, handle_width_m + .022)
                    if panel and panel[1] > handle_width_m + hand.pad_width_m:
                        servo.open_width = min(servo.open_width, panel[1])
        elif coupled and panel:
            _, depth, up = panel
            if depth > handle_width_m + hand.pad_width_m:
                pivot = fixture[1] if fixture else None
                # A side entry hooks a hinged bar.
                tilt = 65 if fixture else 42
                insertion = .20 if inward else .25
                grasps = (
                    self._bar_grasp(handle_pose, up, pivot, tilt, insertion),
                    self._bar_grasp(handle_pose, up, pivot, 42 if fixture else (56 if inward else 62),
                                    .06 if inward else insertion),
                )
                servo.open_width = min(hand.max_aperture_m, depth, handle_width_m + .022)
        if fixture is not None:
            _, pivot, axis = fixture
            lever = handle_pose.p - pivot
            if np.cross(axis, lever) @ direction < 0:
                axis = -axis
            turn = target_displacement
            if mode != "revolute":
                turn /= np.linalg.norm(lever)
            servo.arc = (axis, pivot, min(1., turn))
            tangent = normalize(np.cross(axis, lever))
            if enable_screw_id and mode != "prismatic" and tangent @ direction > .85:
                direction = tangent
        elif prior is not None and prior.joint_type == "prismatic":
            # The DSL has already oriented the cached axis toward closing.
            servo.line = (normalize(prior.axis), target_displacement)
        elif servo.inward_slide:
            servo.line = (direction, target_displacement)
        if coupled and squeeze_m:
            close = max(hand.min_aperture_m, close - 1.5 * squeeze_m)
        if squeeze_m and servo.indices:
            # A jaw that closes unobstructed can stop at a non-zero command.
            servo.empty_gap = close + min(.0004, squeeze_m / 2)
        # Use the same nominal feed in both arms of a paired pull. Keep each
        # increment within a fraction of the contact pad depth.
        feed = float(np.clip(.25 * hand.pad_depth_m, .003, .010)) * speed
        estimate = None
        joint = "revolute" if mode == "revolute" else "prismatic"
        progress, target = 0.0, target_displacement
        regrasps = 0

        def recover(last_valid: Transform):
            nonlocal regrasps
            while servo.slipped:
                if regrasps >= 2 or progress >= 0.8 * target:
                    raise _Stop("slip")
                regrasps += 1
                if regrasp_fn is None:
                    if servo.inward_slide:
                        servo.line = (servo.line[0], target - progress)
                    yield from servo.grasp(last_valid, close, 0.06)
                else:
                    if regrasp_fn(servo, last_valid) is False:
                        raise _Stop("regrasp_failed")
                    servo.observe()
            if enable_screw_id and enable_compliance and coupled and fixture:
                tangent = direction if estimate is None else identifier.tangent_at(estimate, servo.pose)
                servo.loaded_pad = -np.sign(tangent @ servo.pose.R[:, 1])

        def grasp_and_identify():
            nonlocal direction, estimate, joint, progress, target
            grasp_pose = grasps[0]
            if approach_and_grasp:
                selected = yield from servo.grasp(
                    grasp_pose, close, .060 if inward else .080, alternates=grasps[1:],
                )
                if servo.inward_slide:
                    grasp_pose = selected
            yield from recover(grasp_pose)
            start = servo.pose
            samples = [start]
            if enable_screw_id:
                begin("probe")
                estimate = prior
                if estimate is None:
                    while True:
                        trial = self._probe(servo, direction, close)
                        # A cached axis can supply an immediate trial without moving.
                        if not isinstance(trial, tuple):
                            trial = yield from trial
                        if trial is not None:
                            break
                        yield from recover(start)
                    direction, probe_poses = trial
                    estimate = identifier.fit([start], probe_direction=direction)
                    if mode != "prismatic" and len(probe_poses) >= 3:
                        if fixture is not None:
                            estimate = identifier.from_support(
                                probe_poses, fixture[1], fixture[2], direction,
                            )
                        else:
                            estimate = identifier.fit(
                                probe_poses, probe_direction=direction, min_arc_m=.005,
                            )
                    samples = probe_poses
                if estimate.joint_type == "revolute":
                    joint = "revolute"
                    if mode != "revolute":
                        target = target_displacement / estimate.radius_m
                if len(samples) > 1:
                    progress = identifier.measured_displacement(estimate, start, servo.contact_pose)
                    if mode == "revolute" and estimate.joint_type != "revolute":
                        progress = 0.
                    if progress > target:
                        # A short requested turn can fit entirely inside one trial.
                        for pose in reversed(samples[:-1]):
                            yield from servo.tick(servo.ik(pose), close)
                        progress, samples = 0., [start]
            return start, samples

        def track(start, samples, *, front_push=False):
            nonlocal estimate, joint, progress, target
            # Probe travel is measured from the original grasp. A change to
            # fingertip contact starts a new segment after the free approach.
            completed = progress if front_push else 0.
            begin("push" if front_push else "pull")
            commanded = servo.pose
            stalled = 0
            travel_m = 0.0
            blind_setpoint_m = 0.0
            moving_residual = 0.0
            while progress < target:
                current = servo.pose
                contact = servo.contact_pose
                if estimate is None:
                    # The ablation integrates a rigid setpoint on the original line.
                    tangent = direction
                    blind_setpoint_m += feed
                    if mode != "revolute":
                        blind_setpoint_m = min(blind_setpoint_m, target - completed + 0.0001)
                    goal = Transform(start.p + blind_setpoint_m * direction, start.R)
                else:
                    tangent = identifier.tangent_at(estimate, contact)
                    remaining = target - progress
                    step = feed
                    if estimate.joint_type == "revolute":
                        remaining *= estimate.radius_m
                        step = min(step, self.max_step_rad * estimate.radius_m)
                    elif mode == "revolute":
                        remaining = 0.010  # angular travel is not observable yet
                    # Leave room for the IK position tolerance at the last tick.
                    ds = min(step, remaining + 0.0001)
                    if enable_compliance:
                        # Limit setpoint lead on a slow actuator or a mechanical stop.
                        ds = min(ds, max(0., .006 - (commanded.p - current.p) @ tangent))
                    goal = identifier.advance_pose(estimate, commanded, ds)
                    if enable_compliance:
                        residual = commanded.p - current.p
                        perp = residual - (residual @ tangent) * tangent
                        correction = 0.85 * perp
                        correction /= max(1.0, np.linalg.norm(correction) / 0.005)
                        rotation = goal.R
                        if estimate.joint_type == "revolute":
                            # The initial translation probe can leave the wrist a
                            # few degrees behind. Catch up gradually around the
                            # hinge, without pitching the fingers off the bar.
                            turn = ds / estimate.radius_m
                            desired = rodrigues(estimate.axis, progress + turn) @ start.R
                            error = rot_to_rotvec(desired @ rotation.T) @ estimate.axis
                            extra = np.clip(error, -.5 * turn, .5 * turn)
                            rotation = rodrigues(estimate.axis, extra) @ rotation
                        goal = Transform(goal.p - correction, rotation)

                if servo.inward_slide and joint == "prismatic":
                    # Follow encoder pitch about the bar without steering the slide.
                    bar = goal.R[:, 0]
                    pitch = rot_to_rotvec(current.R @ goal.R.T) @ bar
                    goal = Transform(goal.p, rodrigues(bar, .5 * pitch) @ goal.R)
                    q = servo.push_ik(goal)
                else:
                    max_rot = .28 if inward and (estimate is None or estimate.joint_type == "prismatic") else None
                    q = servo.ik(goal, max_rot=max_rot)
                q_cmd = yield from servo.tick(q, close)
                if not front_push and servo.slipped:
                    yield from recover(samples[-1])
                    commanded = servo.pose
                    stalled = 0
                    continue
                commanded = servo.fk(q_cmd)
                measured = servo.contact_pose
                delta = measured.p - contact.p
                advance = float(tangent @ delta)
                travel_m += advance
                samples.append(measured)
                if estimate is not None:
                    # A single transverse impulse is a compliance error, not a
                    # new opening axis. Keep a verified visual pivot fixed too.
                    transverse = np.linalg.norm(delta - advance * tangent)
                    if (not front_push and prior is None and (fixture is None or estimate.joint_type == "prismatic")
                            and (len(samples) - 1) % 3 == 0 and travel_m >= .025
                            and transverse < .0015):
                        updated = identifier.fit(samples, probe_direction=direction)
                        if mode != "prismatic" and updated.joint_type == "revolute":
                            if estimate.joint_type != "revolute":
                                commanded = measured
                            estimate = updated
                        elif estimate.joint_type == "prismatic":
                            estimate = updated
                    if estimate.joint_type == "revolute":
                        joint = "revolute"
                        if mode != "revolute":
                            target = target_displacement / estimate.radius_m
                        angle = identifier.measured_displacement(estimate, start, measured)
                        # Choose the continuous branch across the atan2 cut on valves.
                        progress = angle + 2 * np.pi * round((progress - angle) / (2 * np.pi))
                    elif mode != "revolute":
                        joint, target = "prismatic", target_displacement
                        progress = completed + identifier.measured_displacement(estimate, start, measured)
                elif mode == "revolute":
                    progress = float(np.linalg.norm(rot_to_rotvec(measured.R @ start.R.T)))
                else:
                    progress = completed + float(direction @ (measured.p - start.p))

                if advance < min(.0003, .2 * feed):
                    stalled += 1
                else:
                    stalled = 0
                    moving_residual = servo.residual
                if stalled >= 6 and progress < target:
                    loaded = servo.residual > moving_residual + 0.0005
                    raise _Stop("end_stop" if loaded else "stalled")

        try:
            try:
                start, samples = yield from grasp_and_identify()
                yield from track(start, samples)
            except _Stop as exc:
                # One compact push is possible even if the open-jaw regrasp
                # failed halfway through the stroke. Keep the same tick budget.
                # Preserve a loaded near-closed stop accepted by articulate().
                failure = str(exc)
                partial = progress > 0. and (
                    failure == "stalled"
                    or (failure == "end_stop" and progress < self.CLOSED_STOP_FRACTION * target)
                )
                can_push = (servo.inward_slide and joint == "prismatic")
                if not can_push or not (partial or isinstance(exc, (_NoApproach, _Unreachable))
                                        or failure in {"approach_stalled", "slip"}):
                    raise
                begin("front_contact")
                if estimate is None:
                    estimate = prior
                axis = estimate.axis if estimate is not None else servo.line[0]
                servo.line = (axis, target - progress)
                handle = Transform(handle_pose.p + progress * axis, handle_pose.R)
                rotations = [handle_pose.R, *(g.R for g in grasps if g is not handle_pose)]
                rotations += [r @ np.diag([-1., -1., 1.]) for r in rotations]
                yield from servo.front_push(handle, handle_width_m, rotations, recontact=progress > 0.)
                close = hand.min_aperture_m
                start = servo.pose
                if enable_screw_id and estimate is None:
                    estimate = identifier.fit([start], probe_direction=axis)
                yield from track(start, [start], front_push=True)
            reason = "target_reached"
        except _Stop as exc:
            reason = str(exc)
        finally:
            if release_after:
                begin("release")
                servo.budget = max_steps
                yield from servo.grip(servo.open_width)
            timings[phase] = (perf_counter() - phase_start) * 1000

        return ArticulationTrace(
            success=reason == "target_reached",
            steps=servo.steps,
            total_s=perf_counter() - start_time,
            joint_type=joint,
            axis_estimate=estimate,
            displacement_achieved=progress,
            target_displacement=target,
            max_residual_norm=servo.peak,
            regrasps=regrasps,
            reason=reason,
            timings_ms=timings,
        )
