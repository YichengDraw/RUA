"""Paired policies, sensor boundary and shared episode runner for the gauntlets.

The simulator-side harness owns disturbances and scoring. Except for Tier C
policies can only observe, reset and step a RobotHAL-shaped sensor port.
"""

from __future__ import annotations

import argparse
import itertools
import os
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from rua.engine import UniversalGraspPlaceEngine
from rua.morphology import MorphologyAnalyzer
from rua.planning import MotionPlanner, MPLibPlanner
from rua.recovery import MonitorConfig
from rua.sim import MuJoCoHAL, RealisticDepthNoise
from rua.types import GraspCandidate, PlannedTrajectory, Transform

from .auditor import STAGES, PhysicalAuditor

ROBOTS = ("Panda", "UR5e", "IIWA", "Kinova3", "XArm7", "Sawyer", "Jaco",
          "agilex_piper", "i2rt_yam", "unitree_z1")
# Task goals are fixed by the protocol before reset. The object key is only
# consumed by the evaluator, the disturbance fixture and the labelled oracle.
SCENES = {
    "tabletop": ("obj_box_red", "red", (0.38, 0.22)),
    "clutter": ("obj_box_a", "red", (0.38, 0.22)),
    "divider": ("obj_div_box", "red", (0.48, 0.18)),
    "shelf": ("obj_table_cyl", "green", (0.64, -0.07, 0.205)),
    "bin": ("obj_bin_box", "red", (0.40, 0.18)),
}


def seeds(spec):
    """An integer is a count starting at zero. Commas select explicit seeds."""
    text = str(spec)
    values = ([int(s) for s in text.split(",") if s.strip()] if "," in text
              else list(range(int(text))))
    if not values or len(values) != len(set(values)) or min(values) < 0:
        raise ValueError("Use a positive count or distinct nonnegative comma-separated seeds")
    return values


def resolve_mjcf(robot, mjcf_dir=None, menagerie_dir=None):
    root = Path(mjcf_dir or os.environ.get("RUA_MJCF_DIR", "assets/mjcf")).expanduser()
    aliases = {
        "Panda": ("franka_emika_panda/panda",),
        "UR5e": ("universal_robots_ur5e/ur5e",),
        "IIWA": ("kuka_iiwa_14/iiwa14",),
        "Kinova3": ("kinova_gen3/gen3",),
        "XArm7": ("ufactory_xarm7/xarm7",),
        "Sawyer": ("rethink_sawyer/sawyer", "rethink_robotics_sawyer/sawyer"),
        "agilex_piper": ("agilex_piper/piper",),
        "i2rt_yam": ("i2rt_yam/yam",),
        "unitree_z1": ("unitree_z1/z1",),
    }
    for base in (root, Path(menagerie_dir or root / "mujoco_menagerie").expanduser()):
        for stem in (robot, robot.lower(), f"{robot}/z1_gripper" if robot == "unitree_z1"
                     else f"{robot}/{robot}", *aliases.get(robot, ())):
            path = base / (stem + ".xml")
            if path.is_file():
                return path
    raise FileNotFoundError(f"No MJCF for {robot}. Set --mjcf-dir or --menagerie-dir")


class AuditedClock:
    """Hold each 20 Hz command across 25 real 2 ms HAL advances.

    Only the external audit interface sees substep extrema. RGB-D is rendered
    on demand or once per control tick for a video, never 25 times per frame.
    """

    def __init__(self, hal, *, render=False):
        self._plant = hal
        self.capabilities = hal.capabilities
        self.physics_dt_s = 0.002
        self.render = render
        self.perm = np.arange(hal.capabilities.dof)
        self.scale = np.ones(hal.capabilities.dof)
        self.bump_camera = hal.bump_camera
        self.inject_impulse = hal.inject_impulse
        self.close = hal.close

    @staticmethod
    def _control_obs(obs):
        # HAL measures pad separation in metres, including passive linkages.
        return replace(obs, control_hz=20.)

    @property
    def joint_position_reference(self):
        return self._plant.joint_position_reference

    def reset(self, *, seed=None):
        obs = self._plant.reset(seed=seed)
        self.q = obs.q.copy()
        self.ticks = self.count = 0
        self.snapshot = self._plant._ground_truth_audit()
        return self._control_obs(obs)

    def set_wiring(self, *, perm=None, signs=None, gain=None):
        # The injected wiring belongs to the plant only. A relative command
        # is latched once at the start of its 50 ms interval in actuator order.
        self._plant.set_wiring(perm=perm, signs=signs, gain=gain)
        self.perm = np.arange(len(self.q))
        self.scale = np.ones(len(self.q))
        if perm is not None:
            self.perm[:len(perm)] = perm
        if signs is not None:
            self.scale[:len(signs)] *= signs
        if gain is not None:
            self.scale[:len(gain)] *= gain

    def inject_drop(self, duration_steps=8, **kwargs):
        self._plant.inject_drop(duration_steps=duration_steps * 25, **kwargs)

    def observe(self):
        return self._control_obs(self._plant.observe())

    def step(self, action, *, mode="joint_pos"):
        if mode == "joint_delta":
            # Wiring acts on displacement from the reset reference. Latch
            # the encoder-relative target once for all 25 physics steps.
            ref = self.joint_position_reference
            action = ref + np.divide((self.q - ref)[self.perm], self.scale,
                                     out=np.zeros_like(self.q), where=self.scale != 0.) + action
            mode = "joint_pos"
        high = {}
        force = penetration = 0.
        for _ in range(25):
            obs = self._plant.step(action, mode=mode)
            snap = self._plant._ground_truth_audit()
            self.count += 1
            for name, obj in snap["objects"].items():
                high[name] = max(high.get(name, -np.inf), obj["pos"][2])
            force = max(force, snap["last_step_max_contact_force_n"])
            penetration = max(penetration, snap["last_step_max_penetration_m"])
        if abs(snap["sim_time_s"] - self.snapshot["sim_time_s"] - 0.05) > 1e-6:
            raise RuntimeError("500 Hz physics clock drifted from the 20 Hz control interval")
        self.ticks += 1
        self.q = obs.q.copy()
        self.snapshot = {
            **snap, "step_count": self.ticks, "substeps_500hz": self.count,
            "last_step_max_contact_force_n": force, "last_step_max_penetration_m": penetration,
            "objects": {name: {**obj, "peak_z_m": high[name]}
                        for name, obj in snap["objects"].items()},
        }
        return self.observe() if self.render else self._control_obs(obs)

    def _ground_truth_audit(self):
        return self.snapshot


class _SignedJawFixture(MuJoCoHAL):
    """Complete HAL forced opening on opposed fingers whose open limit is negative.

    The stock scalar drop actuator selects the upper limit for every channel.
    Keep it on positive fingers and drive negative fingers to their lower limit
    for precisely the same ticks. This is external stimulus, never feedback.
    """

    remaining_open = 0

    def inject_drop(self, duration_steps=8, *, open_ctrl=None):
        super().inject_drop(duration_steps=duration_steps, open_ctrl=open_ctrl)
        self.remaining_open = duration_steps if open_ctrl is None else 0

    def step(self, action, *, mode="joint_pos"):
        if self.remaining_open:
            action = np.array(action, copy=True)
            for index, limit in self.opposed:
                action[index] = limit
            self.remaining_open -= 1
        return super().step(action, mode=mode)


@lru_cache(maxsize=16)
def _robot_spec(path):
    """Only immutable kinematic data are shared across independent resets."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(path))
    morph = max(MorphologyAnalyzer.from_mjcf(model, name=Path(path).stem), key=lambda m: m.dof)
    hand = morph.hand
    # Direct transmissions address encoders, including reversed motors and
    # non-contiguous four-bars. A tendon uses its own control channel.
    channels = tuple(int(model.actuator_trnid[i, 0])
                     if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT else i
                     for i in hand.hand_actuator_indices)
    tendon = any(model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_TENDON
                 for i in hand.hand_actuator_indices)
    morph = replace(morph, metadata={**morph.metadata, "hand_channels": channels,
                                     "tendon_driven": tendon})
    return morph, model.nu, float(model.opt.timestep)


def _workspace(morph):
    """Estimate horizontal span with a vertical grasp and a fixed base riser."""
    tcp = np.linalg.norm(morph.hand.tcp_offset)
    length = sum(np.linalg.norm(j.origin.p) for j in morph.arm_joints) + tcp
    base_z = float(morph.base_pose.p[2])
    shoulder = morph.base_pose
    for j in morph.arm_joints[:2]:
        shoulder = Transform(shoulder.p + shoulder.R @ j.origin.p, shoulder.R @ j.origin.R)
    # Neither the vertical mounting offset nor a downward-facing tool adds
    # horizontal reach at tabletop height.
    reach = length - abs(shoulder.p[2] - base_z) - tcp
    tx = float(np.clip(0.56 * reach, 0.28, 0.48)) if reach < 0.72 else 0.52
    scale = tx / 0.52
    # Scene props have fixed metric offsets from the table centre. Preserve
    # lateral separation at the scaled goal and the same usable edge margin.
    shift = SCENES["tabletop"][2][1] * (1. - scale)
    return {"table_center_xy": (tx, -shift), "table_top_z": base_z,
            "table_size_xy": (0.55 * scale, 0.70 * scale + 2 * shift)}


def _fixed_housings(morph):
    """A housing on a revolute axis is stationary in the parent frame.

    Keep its entire collision volume. Classifying it with its parent also
    keeps overlapping end caps of the same joint out of non-adjacent pairs.
    """
    caps = []
    for cap in morph.capsules:
        i = cap.link_index
        if 0 < i < morph.dof:
            joint = morph.arm_joints[i]
            if (joint.joint_type == "revolute" and
                    np.linalg.norm(np.cross([cap.p0, cap.p1], joint.axis)) < 1e-8):
                t = joint.origin
                cap = replace(cap, link_index=i - 1, p0=t.p + t.R @ cap.p0, p1=t.p + t.R @ cap.p1)
        caps.append(cap)
    return replace(morph, capsules=tuple(caps))


def _tangent_mount(morph):
    """Detect a spherical shoulder touching the end face of its pedestal."""
    if morph.dof <= 6:
        return False
    shapes = list(zip(morph.capsules, MotionPlanner(morph).capsules_world(morph.home_q)))
    for base, (start, end, radius) in shapes:
        if base.link_index != -1 or np.linalg.norm(end - start) < 1e-8:
            continue
        axis = (end - start) / np.linalg.norm(end - start)
        for cap, (a, b, r) in shapes:
            if cap.link_index == 0 and np.linalg.norm(b - a) < 1e-8:
                offset = a - end
                if abs(offset @ axis - r) < 1e-7 and np.linalg.norm(np.cross(offset, axis)) <= radius + 1e-7:
                    return True
    return False


def make_mujoco(path, scene, seed, noise="realsense_d435", **kwargs):
    """Let the HAL select and settle its collision-free neutral posture."""
    morph, nu, dt = _robot_spec(path)
    hand = morph.hand
    cls = MuJoCoHAL
    if (len(hand.hand_actuator_indices) == len(hand.open_ctrl) == len(hand.hand_joint_indices)
            and np.any(hand.open_ctrl < 0) and np.any(hand.open_ctrl > 0)
            and "gripper_actuator_indices" not in kwargs):
        cls = _SignedJawFixture
        kwargs["gripper_actuator_indices"] = [i for i, v in zip(
            hand.hand_actuator_indices, hand.open_ctrl) if v > 0]
    sample_500hz = abs(dt - 0.002) < 1.e-9
    render = kwargs.pop("render_every_step", False)
    layout = _workspace(morph)
    layout.update(kwargs)
    hal = cls(path, scene_type=scene, seed=seed, noise=RealisticDepthNoise(noise, seed=seed),
              control_hz=500.0 if sample_500hz else 20.0, home_q=None,
              render_every_step=render and not sample_500hz, **layout)
    if cls is _SignedJawFixture:
        hal.opposed = [(i, v) for i, v in zip(morph.metadata["hand_channels"], hand.open_ctrl) if v < 0]
    if sample_500hz:
        hal = AuditedClock(hal, render=render)
    hal.actuator_count = nu
    hal.physics_dt_s = dt
    hal.workspace_scale = layout["table_center_xy"][0] / 0.52
    try:
        obs = hal.reset(seed=seed)
        hal.initial = obs
        morph = replace(morph, home_q=obs.q[:morph.dof].copy())
        if MotionPlanner(morph).state_clearance(morph.home_q) < 0:
            morph = _fixed_housings(morph)
        return hal, morph
    except Exception:
        hal.close()
        raise


class BudgetExceeded(RuntimeError):
    pass


class SensorHAL:
    """Explicit allowlist. No delegation of unknown attributes to the simulator."""

    def __init__(self, hal, on_step=None, *, max_steps=None):
        self.capabilities = hal.capabilities
        self.__port = hal
        self.__reset = hal.reset
        self.__step = hal.step
        self.__observe = hal.observe
        self.__close = hal.close
        self.__after_step = on_step
        self.max_steps = max_steps
        self.ticks = 0
        self.last = None
        self.last_action = None
        self.initial = None
        self.actuator_map = None

    def reset(self, *, seed=None):
        self.last = self.__reset(seed=seed)
        self.ticks = 0
        self.last_action = None
        return self.last

    def step(self, action, *, mode="joint_pos"):
        if self.max_steps is not None and self.ticks >= self.max_steps:
            raise BudgetExceeded("episode control budget exhausted")
        physical = action
        if self.actuator_map is not None:
            n = len(self.actuator_map.permutation)
            physical = np.array(action, copy=True)
            ref = getattr(self.__port, "joint_position_reference", None)
            origin = ref[:n] if mode == "joint_pos" and ref is not None else 0.
            physical[:n] = origin + self.actuator_map.to_physical(physical[:n] - origin)
        obs = self.__step(physical, mode=mode)
        self.ticks += 1
        self.last_action = np.array(action, copy=True) if mode == "joint_pos" else None
        self.last = obs
        if self.__after_step is not None:
            self.__after_step(obs, action, mode)
        return obs

    def observe(self):
        self.last = deepcopy(self.initial) if not self.ticks and self.initial is not None else self.__observe()
        return self.last

    def close(self):
        self.__close()


def frame_digest(obs):
    digest = sha256()
    for cam in obs.cameras:
        for a in (cam.rgb, cam.depth_m, cam.intrinsics, cam.extrinsics):
            if a is not None:
                digest.update(np.ascontiguousarray(a).tobytes())
    return digest.hexdigest() if obs.cameras else None


class InstrumentedEngine(UniversalGraspPlaceEngine):
    """Shared sensor-to-drive adapter and stage instrumentation for every method."""

    phase = "idle"
    released = False
    carried = False
    on_control = None
    carry_spacing = None

    def _plan_and_move(self, obs, q_goal, **kwargs):
        planner = self.planner.planner
        if isinstance(planner, _ClearanceMPLib):
            # The common grasp ESDF excludes the picked object to permit
            # finger contact. Keep it in MPLib's world until pregrasp.
            approaching = kwargs.get("phase", "approach") == "approach"
            planner.approach_objects = self.scene.objects if approaching and self.scene else ()
        return super()._plan_and_move(obs, q_goal, **kwargs)

    def _move_cartesian_linear(self, obs, start_pose, goal_pose, **kwargs):
        if self.carry_spacing and kwargs.get("phase") == "carry":
            length = np.linalg.norm(goal_pose.p - start_pose.p)
            kwargs["n_waypoints"] = max(kwargs.get("n_waypoints", 5), int(np.ceil(length / self.carry_spacing)))
        return super()._move_cartesian_linear(obs, start_pose, goal_pose, **kwargs)

    def _hold_grip(self, obs, width_m, *, ticks=10, phase="approach"):
        hand = self.morphology.hand
        start = self.hal.ticks
        obs = super()._hold_grip(obs, width_m, ticks=ticks, phase=phase)
        if hand.kind == "multi_finger" and phase == "approach":
            # A compliant fingertip can still be moving after the motor stops.
            digits = list(hand.hand_joint_indices)
            while self.hal.ticks - start < 36 and np.max(np.abs(obs.dq[digits])) > 0.05:
                obs = super()._hold_grip(obs, width_m, ticks=3, phase=phase)
        return obs

    def _pack_action(self, obs, arm_q, grip_width_m=None):
        channels = self.morphology.metadata.get("hand_channels")
        if not channels or grip_width_m is None:
            return super()._pack_action(obs, arm_q, grip_width_m)
        hand = self.morphology.hand
        if not self.morphology.metadata["tendon_driven"] and (
            hand.kind == "hinge_jaw"
            or (self.morphology.metadata.get("hand_q_samples") is not None
                and len(hand.open_ctrl) != len(hand.hand_joint_indices))
        ):
            return super()._pack_action(obs, arm_q, grip_width_m)
        action = super()._pack_action(obs, arm_q, None)
        if self.morphology.metadata["tendon_driven"]:
            # HAL accepts joint positions. A raw tendon control (often 0..255)
            # would saturate every joint in the linkage.
            samples = self.morphology.metadata["hand_q_samples"]
            if obs.gripper_width_m is not None:
                # Limit the closing transient to 0.5 m/s of jaw separation.
                grip_width_m = max(grip_width_m, obs.gripper_width_m[0] - 0.5 / obs.control_hz)
            action[list(hand.hand_joint_indices)] = [
                np.interp(grip_width_m, hand.aperture_samples_m, column) for column in samples.T]
        else:
            action[list(channels)] = hand.command_for_width(grip_width_m)
        return action

    def perceive(self, *args, **kwargs):
        result = super().perceive(*args, **kwargs)
        _, vision, esdf = result
        self.stage_totals["perceive_ms"] = self.stage_totals.get("perceive_ms", 0.) + vision
        self.stage_totals["esdf_ms"] = self.stage_totals.get("esdf_ms", 0.) + esdf
        return result

    def step_hal(self, obs, arm_q, *, grip_width_m=None, phase="idle", check_monitor=False):
        self.phase = phase
        after, event = super().step_hal(obs, arm_q, grip_width_m=grip_width_m,
                                        phase=phase, check_monitor=check_monitor)
        self.carried |= phase == "carry"
        if self.carried and phase in ("place", "idle") and grip_width_m is not None:
            self.released |= bool(grip_width_m >= 0.9 * self.morphology.hand.max_aperture_m)
        if self.on_control is not None:
            self.on_control(after, phase, grip_width_m)
        return after, event


class _SynthesisLog:
    """Include interrupted attempts even when the engine returns only the retry."""

    def __init__(self, synthesizer, totals, stage):
        self.synthesizer = synthesizer
        self.totals, self.stage = totals, stage

    def synthesize(self, *args, **kwargs):
        start = perf_counter()
        try:
            return self.synthesizer.synthesize(*args, **kwargs)
        finally:
            self.totals[self.stage] = self.totals.get(self.stage, 0.) + 1000 * (perf_counter() - start)


class PlannerLog:
    def __init__(self, planner):
        self.planner = planner
        self.calls = []

    def __getattr__(self, key):
        return getattr(self.planner, key)

    def plan(self, *args, **kwargs):
        t0 = perf_counter()
        trajectory = self.planner.plan(*args, **kwargs)
        self.calls.append({"backend": trajectory.planner, "success": bool(trajectory.success),
                           "min_clearance_m": trajectory.min_clearance_m,
                           "requested_clearance_m": kwargs.get("min_clearance_m"),
                           "attached_radius_m": kwargs.get("attached_radius_m", 0.0),
                           "wall_ms": 1000 * (perf_counter() - t0),
                           "error": getattr(self.planner, "last_error", None)})
        return trajectory


class _TopDown:
    def synthesize(self, obj, snapshot, hand, **kwargs):
        # Fixed yaw and vertical approach. Only opening and XYZ depend on sensing.
        r = np.diag([1.0, -1.0, -1.0])
        p = obj.centroid.copy()
        p[2] = (snapshot.table_z_m + obj.bbox_max[2]) / 2
        width = min(hand.max_aperture_m, obj.bbox_max[1] - obj.bbox_min[1] + 0.016)
        return [GraspCandidate(Transform(p, r), Transform(p + [0, 0, 0.08], r),
                               width, hand.min_aperture_m, 1., 0., 0., 0.,
                               "fixed_top_down", object_id=obj.object_id)]


class _StraightLine(MotionPlanner):
    def plan(self, q_start, q_goal, **kwargs):
        start = perf_counter()
        n = max(1, int(np.ceil(np.max(np.abs(q_goal - q_start)) / 0.06)))
        points = np.linspace(q_start, q_goal, n + 1)
        return PlannedTrajectory(points, np.nan, perf_counter() - start, "linear", True)


class _OraclePerceiver:
    """Only this Tier-C adapter substitutes true pose into an RGB-D detection."""

    def __init__(self, perceiver, read_pose):
        self._perceiver = perceiver
        self._read_pose = read_pose

    def perceive(self, *args, **kwargs):
        return self._perceiver.perceive(*args, **kwargs)

    def resolve_query(self, snapshot, query, **kwargs):
        obj = self._perceiver.resolve_query(snapshot, query, **kwargs)
        truth = self._read_pose()
        p = np.asarray(truth["pos"])
        w, x, y, z = np.asarray(truth["quat"])
        axes = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        shift = p - obj.obb_center
        return replace(obj, centroid=p, obb_center=p, obb_axes=axes, points=obj.points + shift,
                       bbox_min=obj.bbox_min + shift, bbox_max=obj.bbox_max + shift)


class _SelfMask:
    """Account for moving fingertips and depth noise in the visual mask."""

    def __init__(self, perceiver, padding, morph):
        self.perceiver = perceiver
        self.resolve_query = perceiver.resolve_query
        self.padding = padding
        self.morph = morph
        self.fk = MotionPlanner(morph).forward_kinematics

    def perceive(self, obs, *, capsules_world=(), **kwargs):
        padded = [(a, b, r + self.padding) for a, b, r in capsules_world]
        if self.morph.hand.kind == "multi_finger":
            tcp = self.fk(obs.q[:self.morph.dof]).p
            padded.append((tcp, tcp, self.morph.hand.max_aperture_m / 2))
        return self.perceiver.perceive(obs, capsules_world=padded, **kwargs)


class _HandGrasps:
    """Set opposition from a sensed cross section and the hand transmission."""

    def __init__(self, synthesizer, morph):
        self.synthesizer = synthesizer
        self.tendon = morph.metadata["tendon_driven"]
        self.base = morph.base_pose.p

    def synthesize(self, obj, snapshot, hand, **kwargs):
        candidates = self.synthesizer.synthesize(obj, snapshot, hand, **kwargs)
        if hand.kind == "parallel_jaw" and len(hand.hand_actuator_indices) > 1:
            if candidates and candidates[0].strategy == "top_pinch":
                # Transverse pinches avoid sweeping the wrist across the
                # object on descent and reduce wrist travel during transport.
                radial = (candidates[0].pose.p - self.base)[:2]
                radial /= max(np.linalg.norm(radial), 1e-8)
                pinches = (i for i, g in enumerate(candidates) if g.strategy == "top_pinch")
                best = max(pinches, key=lambda i: candidates[i].score
                           - 0.06 * abs(candidates[i].pose.R[:2, 1] @ radial))
                candidates.insert(0, candidates.pop(best))
            return candidates
        if hand.kind == "multi_finger":
            wraps = [g for g in candidates if g.strategy == "enveloping"]
            if not wraps:
                return candidates
            # Oppose the thumb toward the base for a radial envelope grasp.
            inward = self.base - obj.centroid
            g = max(wraps, key=lambda item: abs(item.pose.R[:, 1] @ inward))
            rotation = g.pose.R
            if rotation[:, 1] @ inward < 0:
                rotation = rotation @ np.diag([-1., -1., 1.])
            lo, hi = np.quantile(obj.points @ rotation[:, 1], [0.03, 0.97])
            span = hi - lo
            return [replace(g, pose=Transform(g.pose.p, rotation),
                            pregrasp_pose=Transform(g.pregrasp_pose.p, rotation),
                            width_m=min(hand.max_aperture_m, span + 1.6 * hand.pad_depth_m),
                            close_width_m=0.92 * span)]
        result = []
        for g in candidates:
            # The soft, single-drive parallel jaw needs its full closing
            # stroke under load. Stiff tendons need only modest compression.
            close = hand.min_aperture_m
            if self.tendon:
                span = obj.points @ (g.pose.R @ hand.closing_axis)
                lo, hi = np.quantile(span, [0.05, 0.95])
                # Count 4 mm depth voxels spanning the trimmed cross section.
                width = 0.004 * np.ceil((hi - lo) / 0.004)
                close = np.clip(0.9 * width, hand.min_aperture_m, g.width_m)
            result.append(replace(g, width_m=hand.max_aperture_m, close_width_m=float(close)))
        return result


class _RadialPlace:
    """Keep the thumb facing the base as the wrist moves across the table."""

    def __init__(self, synthesizer, base):
        self.synthesizer, self.base = synthesizer, base

    def synthesize(self, obj, grasp, snapshot, hand, **kwargs):
        if kwargs.get("mode") == "upright" and kwargs.get("target_xy") is not None:
            source = obj.centroid[:2] - self.base[:2]
            dest = np.asarray(kwargs["target_xy"]) - self.base[:2]
            kwargs.setdefault("target_yaw", np.arctan2(dest[1], dest[0]) - np.arctan2(source[1], source[0]))
        return self.synthesizer.synthesize(obj, grasp, snapshot, hand, **kwargs)


class _SupportLayer:
    """Choose the observed support beneath a requested object centre."""

    def __init__(self, synthesizer, goal_z, clearance):
        self.synthesizer = synthesizer
        self.goal_z = goal_z
        self.clearance = clearance

    def synthesize(self, obj, grasp, snapshot, hand, **kwargs):
        from scipy.spatial import cKDTree

        # The board above the target can occlude the centre. Look for the
        # visible rim at the intended height, keeping all boards in the ESDF.
        points = snapshot.obstacle_points
        half = 0.5 * (np.quantile(obj.points[:, 2], 0.75) - snapshot.table_z_m)
        radius = max(hand.max_aperture_m, 2 * hand.palm_radius_m)
        nearby = np.linalg.norm(points[:, :2] - kwargs["target_xy"], axis=1) < radius
        heights = points[nearby, 2]
        layer = heights[abs(heights - (self.goal_z - half)) < half * 0.5]
        if len(layer) < 3:
            return []
        support_z = float(np.median(layer))
        tree = cKDTree(points)
        result = []
        for candidate in self.synthesizer.synthesize(obj, grasp, snapshot, hand, **kwargs):
            shift = np.array([0., 0., support_z - candidate.support_z_m])
            poses = {}
            for key in ("tcp_pose", "preplace_pose", "retreat_pose", "object_pose"):
                pose = getattr(candidate, key)
                poses[key] = replace(pose, p=pose.p + shift)
            path = np.linspace(poses["preplace_pose"].p, poses["tcp_pose"].p, 32)
            gap = float(np.min(tree.query(path)[0]) - hand.palm_radius_m)
            if gap >= self.clearance:
                result.append(replace(candidate, **poses, support_z_m=support_z, clearance_m=gap))
        return result


class RUAFull:
    name = "RUA Full"

    def __init__(self, hal, morphology, *, recovery=True, clearance=0.008):
        cfg = MonitorConfig(arm_dof=morphology.dof,
                            min_aperture_m=morphology.hand.min_aperture_m)
        self.engine = InstrumentedEngine(hal, morphology, enable_recovery=recovery,
                                         monitor_config=cfg, min_clearance_m=clearance)
        self.engine.stage_totals = {}
        self.engine.planner = PlannerLog(self.engine.planner)
        if "hand_channels" in morphology.metadata:
            self._configure_drives(morphology)

    def _configure_drives(self, m):
        e, hand = self.engine, m.hand
        passive = len(hand.hand_joint_indices) > len(hand.hand_actuator_indices)
        tangent = _tangent_mount(m)
        tendon = m.metadata["tendon_driven"]
        if passive or tangent:
            e.perceiver = _SelfMask(e.perceiver, 0.04 if tendon else 0.02, m)
            tx = _workspace(m)["table_center_xy"][0]
            e.workspace_bounds = (np.array([0.45 * tx, -0.42, -0.08]),
                                  np.array([1.55 * tx, 0.42, 1.2]))
        if tangent:
            # Let the remaining joints solve IK without dragging the shoulder
            # across the fixed mount. The plant and collision checks stay intact.
            q0 = m.home_q[0]
            fixed = replace(m.arm_joints[0], lower=q0 - 1e-6, upper=q0 + 1e-6)
            e.chain = type(e.chain)(replace(m, arm_joints=(fixed, *m.arm_joints[1:])))
        coupled = passive and len(hand.hand_actuator_indices) == 1
        if coupled or hand.kind in ("parallel_jaw", "multi_finger"):
            e.grasp_synth = _HandGrasps(e.grasp_synth, m)
        if hand.kind == "multi_finger":
            e.place_synth = _RadialPlace(e.place_synth, m.base_pose.p)
            e.max_step_rad = 0.10
        elif coupled:
            e.max_step_rad = 0.06 if tendon else 0.035
            e.carry_spacing = 0.006

    def run(self, query, target, max_steps, *, place_mode=None):
        e = self.engine
        mode = place_mode or ("support" if len(target) == 3 else "upright")
        original, original_step = e.place_synth, e.max_step_rad
        if mode == "support" and len(target) == 3:
            e.place_synth = _SupportLayer(original, target[2], e.min_clearance_m)
            # A side approach under a shelf puts the wrist close to the
            # table. Bound tracking lag identically for all four methods.
            e.max_step_rad = min(original_step, 0.05)
        try:
            return e.pick_and_place(query, target_xy=target[:2], max_steps=max_steps, place_mode=mode)
        finally:
            e.place_synth, e.max_step_rad = original, original_step


class TopDownLinearBaseline(RUAFull):
    name = "A · 4-DoF top-down + linear"

    def __init__(self, hal, morphology, **kwargs):
        super().__init__(hal, morphology, recovery=False)
        self.engine.grasp_synth = _TopDown()
        self.engine.enable_collision_planning = False
        self.engine.planner = PlannerLog(_StraightLine(morphology, check_self_collision=False))


def _mplib_model(morphology, urdf_path, srdf_path):
    """Resolve a matching model and translate MJCF identifiers at the URDF boundary."""
    from importlib.util import find_spec

    if urdf_path is None:
        spec = find_spec("mani_skill")
        if spec and spec.origin:
            stem = morphology.name.lower()
            root = Path(spec.origin).parent / "assets" / "robots" / stem
            urdf_path = next((p for p in (root / f"{stem}{v}.urdf" for v in ("", "_v3", "_v2"))
                              if p.is_file() and p.with_suffix(".srdf").is_file()), None)
    if urdf_path is None or find_spec("mplib") is None:
        return morphology, urdf_path, srdf_path

    import mplib

    urdf = Path(urdf_path)
    srdf = Path(srdf_path) if srdf_path else urdf.with_suffix(".srdf")
    model = mplib.kinematics.pinocchio.PinocchioModel(str(urdf))
    # Select the first link downstream of the complete arm, before the digits.
    chain = list(range(morphology.dof))
    wrist = next((link for link in model.get_link_names()
                  if model.get_chain_joint_index(link) == chain), None)
    if wrist is None:
        raise ValueError("URDF has no matching serial arm in encoder order")
    # Matching the DOF count alone can silently pair two different arms.
    # Compare each joint's spatial motion at zero in the model base frame.
    zero = np.zeros(len(model.get_joint_names()))
    model.compute_forward_kinematics(zero)
    model.compute_full_jacobian(zero)
    jac = model.get_link_jacobian(model.get_link_names().index(wrist))
    p, rotation = np.zeros(3), np.eye(3)
    for i, joint in enumerate(morphology.arm_joints):
        p = p + rotation @ joint.origin.p
        rotation = rotation @ joint.origin.R
        axis = rotation @ joint.axis
        twist = (np.r_[axis, np.zeros(3)] if joint.joint_type == "prismatic"
                 else np.r_[np.cross(p, axis), axis])
        if not np.allclose(twist, jac[:, i], atol=1e-3):
            raise ValueError(f"URDF arm axis or origin mismatch at encoder {i}")
    names = model.get_chain_joint_name(wrist)
    joints = tuple(replace(j, name=n) for j, n in zip(morphology.arm_joints, names, strict=True))
    arm = replace(morphology, arm_joints=joints, wrist_body_name=wrist)
    return arm, str(urdf), str(srdf) if srdf_path or srdf.is_file() else None


class _ClearanceMPLib(MPLibPlanner):
    """Use MPLib's constrained RRTConnect with the same clearance test as RUA."""

    approach_objects = ()

    @staticmethod
    def _interpolate(path):
        points = [path[0]]
        for a, b in itertools.pairwise(path):
            n = max(1, int(np.ceil(np.max(np.abs(b - a)) / 0.03 - 1e-9)))
            points.extend(np.linspace(a, b, n + 1)[1:])
        return np.asarray(points)

    def plan(self, q_start, q_goal, *, esdf=None, min_clearance_m=0.008, attached_radius_m=0.,
             max_iters=600, step_rad=0.18, smooth=True, seed=0):
        if self._mplib is None or esdf is None:
            return super().plan(q_start, q_goal, esdf=esdf, min_clearance_m=min_clearance_m,
                                attached_radius_m=attached_radius_m, max_iters=max_iters,
                                step_rad=step_rad, smooth=smooth, seed=seed)
        start = perf_counter()
        world = MotionPlanner(self.morphology, esdf, check_self_collision=False)
        eps = 1e-5
        offsets = np.vstack([np.zeros_like(q_start), np.eye(len(q_start)) * eps])
        clouds = [obj.points for obj in self.approach_objects if len(obj.points)]
        if clouds:
            self._mplib.update_point_cloud(np.vstack(clouds), radius=0.01)

        def clear_in_mplib(q):
            if self._mplib.check_for_self_collision(qpos=q):
                return False
            return not clouds or not self._mplib.check_for_env_collision(qpos=q, with_point_cloud=True)

        def clearance(path):
            return float(np.min(self._clearances(path, esdf, attached_radius_m)))

        def violation(qs, *, refining=False):
            # Leave interpolation room between sparse OMPL vertices, tapering
            # only the extra buffer to zero at the two fixed endpoints.
            dist = np.minimum(np.linalg.norm(qs - q_start, axis=1), np.linalg.norm(qs - q_goal, axis=1))
            ramp = np.minimum(1., dist / step_rad)
            arm = self._clearances(qs, None, attached_radius_m)
            scene = world._clearances(qs, esdf, attached_radius_m)
            # The denser post-check needs less margin for interpolation.
            arm_pad, voxels = (0., 0.6) if refining else (0.0005, 1.35)
            return min_clearance_m - np.minimum(arm - arm_pad * ramp, scene - voxels * esdf.voxel_size * ramp)

        def constraint(q, out):
            out[0] = max(0., violation(q[None, :])[0])

        def jacobian(q, out):
            # Evaluate all finite differences with the same batched capsule
            # kernel used for the final clearance check.
            gaps = violation(q + offsets)
            out[:] = (gaps[1:] - gaps[0]) / eps

        # OMPL projects its vertices, but the controller traverses the edges too.
        # Project only offending interpolants, keeping both endpoints fixed.
        def refine(path):
            points = self._interpolate(path)
            for _ in range(6):
                moved = False
                gaps = violation(points, refining=True)
                for i in np.flatnonzero(gaps[1:-1] > 0) + 1:
                    q, gap = points[i], gaps[i]
                    grad = (violation(q + offsets[1:], refining=True) - gap) / eps
                    step = -(gap + 0.001) * grad / max(grad @ grad, 1e-10)
                    candidate = np.clip(q + step * min(1., 0.03 / max(1e-8, np.linalg.norm(step))),
                                        self.morphology.lower_limits, self.morphology.upper_limits)
                    if clear_in_mplib(candidate):
                        points[i] = candidate
                        stats["projections"] += 1
                        moved = True
                if not moved:
                    break
                points = self._interpolate(points)
            return points

        # MPLib 0.1.1 uses a wall-time budget. The common planner timer includes
        # all attempts, local projections and the final unbuffered clearance test.
        self.last_error = None
        points = np.empty((0, len(q_start)))
        minimum = -np.inf
        stats = {"budget_s": max_iters / 60., "attempts": 0, "projections": 0,
                 "approach_points": sum(map(len, clouds))}
        self.model_info["plans"].append(stats)
        deadline = start + stats["budget_s"]
        # When the straight segment is clear, allow MPLib's native simplifier
        # to remove random detours. Constrained OMPL requires it switched off.
        direct = clearance(self._interpolate([q_start, q_goal])) >= min_clearance_m
        for attempt in range(3):
            remaining = deadline - perf_counter()
            if remaining <= 0:
                break
            stats["attempts"] += 1
            self._mplib.planning_world.set_use_point_cloud(bool(clouds))
            constraints = {} if direct and not attempt else {
                "no_simplification": True, "constraint_function": constraint,
                "constraint_jacobian": jacobian, "constraint_tolerance": 5e-5,
            }
            status, path = self._mplib.planner.plan(
                q_start, [q_goal], planner_name="RRTConnect", time=remaining, range=step_rad, **constraints)
            if status != "Exact solution" or not len(path):
                self.last_error = status
                break
            points = refine(path)
            minimum = clearance(points)
            if not all(map(clear_in_mplib, points)):
                self.last_error = "MPLib collision on interpolated path"
                continue
            if minimum >= min_clearance_m:
                self.last_error = None
                return PlannedTrajectory(points, minimum, perf_counter() - start, "mplib", True, attempt + 1)
            self.last_error = f"Path clearance {minimum:.6f} m below {min_clearance_m:.6f} m"
        return PlannedTrajectory(points, minimum, perf_counter() - start, "mplib", False)


class MPLibSixDoFBaseline(RUAFull):
    name = "B · 6-DoF + MPLib"

    def __init__(self, hal, morphology, *, urdf_path=None, srdf_path=None, **kwargs):
        super().__init__(hal, morphology, **kwargs)
        arm, urdf, srdf = _mplib_model(morphology, urdf_path, srdf_path)
        planner = _ClearanceMPLib(arm, urdf_path=urdf, srdf_path=srdf, allow_fallback=urdf is None)
        if planner._mplib is not None:
            import mplib

            planner.model_info = {
                "version": mplib.__version__, "move_group": planner._mplib.move_group,
                "urdf": Path(urdf).name if urdf else "generated",
                "srdf": Path(srdf).name if srdf else None,
                "planner": "RRTConnect", "refinement": "local ESDF projection",
                "ompl_seed_control": False, "plans": [],
            }
        self.engine.planner = PlannerLog(planner)


class TierCPrivilegedOracle(RUAFull):
    name = "C · Tier-C (Privileged Oracle)"

    def __init__(self, hal, morphology, *, read_pose, **kwargs):
        super().__init__(hal, morphology, **kwargs)
        self.engine.perceiver = _OraclePerceiver(self.engine.perceiver, read_pose)


class OpenLoopWaypointBaseline(RUAFull):
    """D freezes all Cartesian IK waypoints before sending the first command."""

    name = "D · Open-loop waypoints"

    def __init__(self, hal, morphology, **kwargs):
        super().__init__(hal, morphology, recovery=False)

    def run(self, query, target, max_steps):
        from rua.engine import EpisodeTrace

        e = self.engine
        start = perf_counter()
        obs = e.hal.observe()
        scene, perceive_ms, _ = e.perceive(obs, build_esdf=False)
        obj = e.perceiver.resolve_query(scene, query, rgb_frames=obs.cameras)
        g = _TopDown().synthesize(obj, scene, e.morphology.hand)[0]
        goal = np.array([*target[:2], g.pose.p[2] + 0.008])
        q = obs.q[:e.morphology.dof]
        commands = []
        t = perf_counter()
        for p, width, phase in [(g.pregrasp_pose.p, g.width_m, "approach"),
                                (g.pose.p, g.width_m, "approach"),
                                (g.pose.p, g.close_width_m, "grasp"),
                                (g.pregrasp_pose.p, g.close_width_m, "carry"),
                                (goal + [0, 0, 0.09], g.close_width_m, "carry"),
                                (goal, g.close_width_m, "place"),
                                (goal, g.width_m, "place"),
                                (goal + [0, 0, 0.09], g.width_m, "idle")]:
            q2, _, _, solved = e.chain.inverse_kinematics(Transform(p, g.pose.R), q)
            if not solved:
                raise ValueError("fixed waypoint unreachable")
            count = max(6, int(np.ceil(np.max(np.abs(q2 - q)) / 0.06)))
            commands.extend((v, width, phase) for v in np.linspace(q, q2, count + 1)[1:])
            q = q2
        plan_ms = (perf_counter() - t) * 1000
        for arm_q, width, phase in commands[:max_steps]:
            obs, _ = e.step_hal(obs, arm_q, grip_width_m=width, phase=phase)
        return EpisodeTrace(len(commands) <= max_steps, min(len(commands), max_steps),
                            perf_counter() - start, {"perceive_ms": perceive_ms, "plan_ms": plan_ms},
                            grasp_strategy="fixed_top_down", reason="waypoints sent")


METHODS = (RUAFull, TopDownLinearBaseline, MPLibSixDoFBaseline, TierCPrivilegedOracle)


def error_row(exc):
    return {"success": False, "error": f"{type(exc).__name__}: {exc}", "audit_status": "error"}


def run_mujoco(path, scene, seed, policy=RUAFull, *, noise="realsense_d435",
               shared_start=None, setup=None, driver=None, recorder=None, max_steps=400,
               options=None, hal_options=None, place_mode=None):
    """One independent reset, bounded controls and an independent settling window.

    Paired methods reuse the exact initial noisy camera packets. Once actions
    differ each controller receives live images from its own trajectory.
    """
    name, query, target = SCENES[scene]
    row = {"robot": Path(path).stem, "scene": scene, "seed": seed, "method": policy.name,
           "noise_profile": noise, "control_budget": max_steps, "suite": "mujoco"}
    hal = None
    try:
        hal, morph = make_mujoco(path, scene, seed, noise, **(hal_options or {}))
        obs = hal.initial
        if scene == "tabletop":
            target = tuple(v * hal.workspace_scale for v in target)
        row.update(workspace_scale=hal.workspace_scale,
                   place_mode=place_mode or ("support" if len(target) == 3 else "upright"))
        if not hal.capabilities.live_physics:
            raise ValueError("Live physics is required")
        if shared_start is not None:
            obs = deepcopy(shared_start.setdefault("obs", obs))
        row["initial_rgbd_sha256"] = frame_digest(obs)
        row["home_q"] = morph.home_q.tolist()
        audit = PhysicalAuditor(hal, target, object_name=name, noise_profile=noise,
                                physics_dt_s=hal.physics_dt_s)

        def after_step(frame, action, mode):
            audit.sample()
            if recorder is not None:
                recorder.capture(hal, frame, method.engine.phase, audit.last)

        sensor = SensorHAL(hal, after_step, max_steps=max_steps)
        sensor.last = sensor.initial = obs
        params = dict(options or {})
        if policy is TierCPrivilegedOracle:
            params["read_pose"] = lambda: hal._ground_truth_audit()["objects"][name]
        method = policy(sensor, morph, **params)
        e = method.engine
        if hasattr(e.planner.planner, "model_info"):
            row["mplib_model"] = e.planner.planner.model_info
        result = None
        try:
            if setup is not None:
                setup(hal, sensor, e, row)
                if row.get("calibration_ticks"):
                    row["calibration_peak_force_n"] = audit.last["episode_max_contact_force_n"]
            if driver is not None:
                e.grasp_synth = _SynthesisLog(e.grasp_synth, e.stage_totals, "grasp_synth_ms")
                e.place_synth = _SynthesisLog(e.place_synth, e.stage_totals, "place_synth_ms")
                result = driver(method, sensor, query, target, row)
            elif place_mode is not None:
                result = method.run(query, target, max_steps - sensor.ticks, place_mode=place_mode)
            else:
                result = method.run(query, target, max_steps - sensor.ticks)
        except BudgetExceeded as exc:
            row["reason"] = str(exc)
        except Exception as exc:  # noqa: BLE001 - Audit every controller failure.
            row.update(error_row(exc))
        if result is not None:
            row.update(controller_completed=bool(result.success), reason=result.reason,
                       grasp_strategy=result.grasp_strategy, events=result.disturbances,
                       controller_recoveries=result.recoveries)
        calls = e.planner.calls
        row.update(control_ticks=sensor.ticks, planner_calls=calls,
                   min_clearance_m=min((c["min_clearance_m"] for c in calls if c["success"]),
                                       default=None))
        if policy is MPLibSixDoFBaseline and any(c["backend"].startswith("fallback:") for c in calls):
            row["method"] = "B · 6-DoF + joint RRT (fallback)"
        timings = {k: (result.timings_ms.get(k) if result is not None else None) for k in STAGES}
        if driver is not None:
            timings.update(e.stage_totals)
        if calls:
            row["plans_accepted"] = sum(call["success"] for call in calls)
            timings["plan_ms"] = sum(c["wall_ms"] for c in calls)
        if driver is not None and hasattr(driver, "finish"):
            driver.finish(row, audit)
        sensor.max_steps = None
        hold = sensor.last.q.copy() if sensor.last_action is None else sensor.last_action
        e.phase = "settle"
        metrics = audit.finish(lambda: sensor.step(hold), released=e.released, timings_ms=timings)
        row.update(metrics)
        if row.get("error"):
            row["success"] = False
        if driver is not None and hasattr(driver, "score"):
            driver.score(row)
        if hasattr(setup, "score"):
            setup.score(hal, e, row)
    except Exception as exc:  # noqa: BLE001 - Keep failed trials in the denominator.
        row.update(error_row(exc))
    finally:
        if hal is not None:
            hal.close()
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one paired MuJoCo development seed")
    parser.add_argument("--mjcf-path", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="baseline-smoke.json")
    args = parser.parse_args()
    from .auditor import write_report

    pair = {}
    rows = [run_mujoco(args.mjcf_path or resolve_mjcf("Panda"), "tabletop", args.seed,
                       policy=method, shared_start=pair) for method in (*METHODS, OpenLoopWaypointBaseline)]
    write_report(args.output, rows, "Paired baselines")
    if any(r.get("error") for r in rows):
        raise SystemExit("See error rows in receipt")

