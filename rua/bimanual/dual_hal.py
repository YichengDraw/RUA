"""Two fixed-base MJCF arms on a shared, continuously stepped workbench."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import math
from pathlib import Path
from typing import Any

import numpy as np

from rua.hal.contract import RobotCapabilities, RobotHAL, RobotObservation
from rua.sim.mujoco_hal import (
    MuJoCoHAL,
    _add_box_object,
    _add_free_body,
    _add_static_box,
    _import_mujoco,
    lookat_quat,
)
from rua.sim.noise import DepthNoiseConfig, RealisticDepthNoise
from rua.types import LinkCapsule, RobotMorphology, Transform

from .coordinator import _hand_sweep

_MOUNTS = (("left", 0.38), ("right", -0.38))
_CAMERAS = {
    "overhead": ((0.52, 0., 1.04), 56.),
    "side_left": ((1.28, 0.84, 0.90), 60.),
    "side_right": ((1.28, -0.84, 0.90), 60.),
}
_AIM = (0.52, 0., 0.04)
_RED = (0.90, 0.10, 0.07, 1.0)
_GREEN = (0.11, 0.78, 0.23, 1.0)
_SOCKET_MASS_KG = 0.18
_SOCKET_SLIDING = 0.04
_SOCKET_HALF_HEIGHT = 0.027
_BORE_HALF_WIDTH = 0.016
_MOUTH_HALF_WIDTH = 0.026
_CHAMFER = 0.0015
_SCENES = {
    "bimanual_handoff": "cube",
    "bimanual_dual_carry": "bar",
    "bimanual_stabilize_insert": "peg",
}


class _DualCapabilities(RobotCapabilities):
    """Keep the common HAL's arms field and expose the dual-arm API spelling."""

    __slots__ = ()

    @property
    def num_arms(self) -> int:
        return self.arms


def _attach_arm(mj, spec, source, side, y):
    """Resolve assets relative to each source before merging its namespace."""
    if isinstance(source, (str, Path)):
        if "<mujoco" in str(source):
            child = mj.MjSpec.from_string(str(source))
        else:
            path = Path(source).expanduser().resolve()
            child = mj.MjSpec.from_file(str(path))
            for group, folder in ((child.meshes, child.meshdir),
                                  (child.textures, child.texturedir)):
                for asset in group:
                    if asset.file:
                        asset.file = str((path.parent / folder / asset.file).resolve())
    else:
        child = source.copy()
    # Each authored key has the dimension of just one arm. Keep its preferred
    # starting configuration separately from the other arm and free objects.
    home = np.array(child.keys[0].qpos) if child.keys else np.empty(0)
    for key in list(child.keys):
        child.delete(key)
    mount = spec.worldbody.add_body(name=f"{side}_mount", pos=[0, y, 0])
    spec.attach(child, frame=mount.add_frame(), prefix=f"{side}_")
    return home


def _bore_offset(rng):
    """Signed eccentricity of the chamfered bore under the visible entry."""
    return float(rng.choice((-1, 1)) * rng.uniform(0.005, 0.008))


def _wall_sections(x, half_width):
    """Disjoint XY rectangles around a square hole in the 120 mm block."""
    left, right = x - half_width, x + half_width
    return np.array([
        [[-0.060, -0.060], [left, 0.060]],
        [[right, -0.060], [0.060, 0.060]],
        [[left, -0.060], [right, -half_width]],
        [[left, half_width], [right, 0.060]],
    ])


def _socket_layers(offset):
    """A centred 3 mm recess above a 45-degree lead-in and a straight bore."""
    top = _SOCKET_HALF_HEIGHT
    shelf = top - 0.003
    throat = shelf - _CHAMFER
    bore = _wall_sections(offset, _BORE_HALF_WIDTH)
    bevel = _wall_sections(offset, _BORE_HALF_WIDTH + _CHAMFER)
    mouth = _wall_sections(0., _MOUTH_HALF_WIDTH)
    return ((-top, throat, bore, bore), (throat, shelf, bore, bevel), (shelf, top, mouth, mouth))


def _add_socket(mj, spec, xy, offset):
    """The offset is physical and identical for both methods of a paired trial."""
    socket = _add_free_body(spec, "socket", [*xy, _SOCKET_HALF_HEIGHT])
    layers = _socket_layers(offset)
    # The chamfer cross section varies quadratically with height. Integrate
    # it exactly so all twelve wall pieces share the same material density.
    def area(rectangles):
        return np.prod(rectangles[:, 1] - rectangles[:, 0], axis=1).sum()

    volume = sum((hi - lo) * (area(a) + 4 * area((a + b) / 2) + area(b)) / 6
                 for lo, hi, a, b in layers)
    material = dict(rgba=[0.12, 0.13, 0.15, 1], density=_SOCKET_MASS_KG / volume,
                    friction=[_SOCKET_SLIDING, 0.005, 0.0001], solref=[0.004, 1])
    for lo, hi, bottom, top in layers:
        for i, (a, b) in enumerate(zip(bottom, top)):
            if np.array_equal(a, b):
                socket.add_geom(type=mj.mjtGeom.mjGEOM_BOX, pos=[*a.mean(0), (lo + hi) / 2],
                                size=[*((a[1] - a[0]) / 2), (hi - lo) / 2], **material)
            else:
                # A convex eight-vertex wedge keeps the sloping contact face
                # aligned with its visible surface, including the four corners.
                name = f"socket_chamfer_{i}"
                mesh = spec.add_mesh(name=name)
                mesh.uservert = np.array([[x, y, z] for rect, z in ((a, lo), (b, hi))
                                          for x in rect[:, 0] for y in rect[:, 1]]).ravel()
                socket.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=name, **material)


def _workbench(mj, spec, scene, seed):
    rng = np.random.default_rng(seed)
    world = spec.worldbody
    spec.visual.headlight.specular = [0.0] * 3
    spec.visual.headlight.diffuse = [0.54] * 3
    world.add_light(pos=[0.55, 0, 1.8], dir=[0, 0, -1], diffuse=[0.66] * 3,
                    specular=[0.05] * 3)
    for name, (pos, fovy) in _CAMERAS.items():
        world.add_camera(name=name, pos=pos, fovy=fovy, quat=lookat_quat(pos, _AIM).tolist())

    # MuJoCo mixes sliding friction by maximum. Both the socket and its
    # supporting surface must be low friction. The peg retains its own grip.
    sliding = _SOCKET_SLIDING if scene == "bimanual_stabilize_insert" else 0.85
    world.add_geom(name="table", type=mj.mjtGeom.mjGEOM_BOX, pos=[0.52, 0, -0.025],
                   size=[0.32, 0.62, 0.025], rgba=[0.64, 0.56, 0.46, 1],
                   friction=[sliding, 0.005, 0.0001], solref=[0.004, 1])
    if scene == "bimanual_handoff":
        xyz = [rng.uniform(0.46, 0.54), rng.uniform(0.38, 0.44), 0.025]
        _add_box_object(mj, spec, "cube", xyz, [0.025] * 3, _RED, mass=0.12,
                        yaw=math.radians(rng.uniform(-2, 2)))
        target, size = [rng.uniform(0.46, 0.54), -0.40, 0.0003], [0.065, 0.065, 0.0003]
    elif scene == "bimanual_dual_carry":
        _add_box_object(mj, spec, "bar", [0.42, 0, 0.0225], [0.0225, 0.21, 0.0225],
                        [0.08, 0.25, 0.90, 1], mass=1.0, yaw=math.radians(rng.uniform(-1.5, 1.5)))
        _add_static_box(mj, spec, "divider", [0.53, 0, 0.06], [0.009, 0.40, 0.06],
                        [0.48, 0.49, 0.50, 1])
        target, size = [0.64, 0, 0.0003], [0.05, 0.25, 0.0003]
    else:
        _add_box_object(mj, spec, "peg", [0.48, -0.26, 0.046], [0.014, 0.014, 0.046],
                        _RED, mass=0.06, yaw=math.radians(rng.uniform(-3, 3)))
        xy = rng.uniform([0.49, 0.03], [0.51, 0.05])
        offset = _bore_offset(rng)
        _add_socket(mj, spec, xy, offset)
        return offset
    _add_static_box(mj, spec, "rua_target_zone", target, size, _GREEN, collision=False)


def _move(cap, transform):
    return replace(cap, p0=transform.apply(cap.p0), p1=transform.apply(cap.p1))


def _finger_geoms(model, data, robot):
    """Assign moving branches to the two jaws in the open posture.

    A four-bar gripper has jointed followers below its drivers and separate
    inner knuckles beside them. Keep one side per branch, including fixed
    pads. The stationary palm belongs to the arm but cannot oppose a finger.
    """
    wrist = robot.metadata["wrist_body_id"]
    root = np.full(model.nbody, -1, dtype=int)
    root[wrist] = 0
    for b in range(wrist + 1, model.nbody):
        parent = root[model.body_parentid[b]]
        if parent >= 0:
            root[b] = b if parent == 0 and model.body_jntnum[b] else parent

    patches = robot.metadata.get("jaw_patches") or ()
    if patches:
        a, b = (data.geom_xpos[g] for _, g in patches)
        center, axis = (a + b) / 2, b - a
    else:
        rotation = data.xmat[wrist].reshape(3, 3)
        center = data.xpos[wrist] + rotation @ robot.hand.tcp_at(robot.hand.max_aperture_m)
        axis = rotation @ robot.hand.closing_axis
    side = np.full(model.nbody, -1, dtype=int)
    branches = np.unique(root[root > 0])
    side[branches] = ((data.xpos[branches] - center) @ axis > 0).astype(int)
    for j, (body, _) in enumerate(patches):
        if root[body] > 0:
            side[root[body]] = j
    roots = root[model.geom_bodyid]
    fingers = np.where(roots > 0, side[roots], -1)
    for j, (body, _) in enumerate(patches):
        fingers[model.geom_bodyid == body] = j
    return fingers


def _hand_capsules(mj, model, robot) -> tuple[tuple[LinkCapsule, ...], ...]:
    """Move the analyzer's fitted hand shapes through its encoder calibration."""
    wrist = robot.metadata["wrist_body_id"]
    subtree = {wrist}
    for b in range(wrist + 1, model.nbody):
        if model.body_parentid[b] in subtree:
            subtree.add(b)
    # Match the analyzer's collision-geom order, excluding the wrist itself.
    bodies = [int(b) for g, b in enumerate(model.geom_bodyid)
              if b in subtree and b != wrist and (model.geom_contype[g] or model.geom_conaffinity[g])
              and model.geom_type[g] != mj.mjtGeom.mjGEOM_PLANE]
    caps = [cap for cap in robot.capsules if cap.link_index >= robot.dof]
    if len(bodies) != len(caps):
        raise ValueError("Cannot associate fitted hand capsules with their moving links")
    data = mj.MjData(model)
    mj.mj_kinematics(model, data)
    last = robot.arm_joints[-1].qpos_index
    joint = int(np.flatnonzero(model.jnt_qposadr == last)[0])
    to_local = Transform(data.xanchor[joint], data.xmat[wrist].reshape(3, 3)).inv()

    def pose(body):
        return to_local @ Transform(data.xpos[body], data.xmat[body].reshape(3, 3))

    ref = {b: pose(b).inv() for b in set(bodies)}
    samples = []
    for q in robot.metadata["hand_q_samples"]:
        data.qpos[list(robot.hand.hand_joint_indices)] = q
        mj.mj_kinematics(model, data)
        delta = {b: pose(b) @ ref[b] for b in ref}
        samples.append(tuple(_move(c, delta[b]) for c, b in zip(caps, bodies)))
    return tuple(samples)


class DualArmMuJoCoHAL(MuJoCoHAL, RobotHAL):
    """One 20 Hz joint port for two arms sharing the same 500 Hz physics.

    Encoder, effort and action order is left arm, left hand, right arm, right
    hand, including passive finger joints. Widths follow the same side order.
    Call observe() for fresh RGB-D between joint-only control ticks.
    """

    num_arms = 2

    def __init__(
        self, left_xml, right_xml, *, scene: str = "bimanual_handoff", seed: int = 0,
        camera_width: int = 640, camera_height: int = 480,
        render_backend: str | None = None, render_every_step: bool = False,
        noise: RealisticDepthNoise | DepthNoiseConfig | str = "realsense_d435",
    ) -> None:
        if scene not in _SCENES:
            raise ValueError(f"Unknown dual-arm scene {scene!r}")
        self._sources = (left_xml, right_xml)
        self._object = _SCENES[scene]
        self.scene = scene
        super().__init__(
            left_xml, scene_type=None, attach_scene=False, camera_names=tuple(_CAMERAS),
            table_center_xy=(0.52, 0), table_top_z=0, table_size_xy=(0.64, 1.24),
            camera_width=camera_width, camera_height=camera_height,
            render_backend=render_backend, render_every_step=render_every_step,
            control_hz=20, noise=noise, seed=seed,
        )

    def _compile_model(self, *, seed):
        mj = _import_mujoco(self._render_backend)
        spec = mj.MjSpec()
        spec.copy_during_attach = True
        spec.compiler.degree = False
        spec.option.timestep = 0.002
        spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10
        self._authored = [_attach_arm(mj, spec, source, side, y)
                          for source, (side, y) in zip(self._sources, _MOUNTS)]
        self._bore_offset_m = _workbench(mj, spec, self.scene, seed)
        self._model_source = spec
        # The shared driver discovers both trees via MorphologyAnalyzer.from_mjcf,
        # stiffens their gripper tendons, and initializes the common servo loop.
        self._manipulation_scene = False
        super()._compile_model(seed=seed)
        self.capabilities = _DualCapabilities(**asdict(self.capabilities))
        self._manipulation_scene = True  # regenerate on a new reset seed

    def morphologies(self) -> tuple[RobotMorphology, RobotMorphology]:
        """Return the two mount-relative chains with joint indices into HAL q."""
        return self._robots

    def step(self, action: np.ndarray, *, mode: str = "joint_pos") -> RobotObservation:
        return super().step(action, mode=mode, action_space="joint")

    def _neutral_posture(self):
        """Bind each fixed-base subtree to one port and park clear of the table."""
        m, d, mj = self._model, self._data, self._mj
        owner = np.full(m.nbody, -1, dtype=int)
        for i, (side, _) in enumerate(_MOUNTS):
            owner[m.body(f"{side}_mount").id] = i
        for b in range(1, m.nbody):
            if owner[b] < 0:
                owner[b] = owner[m.body_parentid[b]]
        self._geom_arm = owner[m.geom_bodyid]
        robots = sorted(self._morphologies, key=lambda r: owner[r.metadata["wrist_body_id"]])
        if ([owner[r.metadata["wrist_body_id"]] for r in robots] != [0, 1]
                or len(self._hands) != 2 or not all(r.dof for r in robots)):
            raise ValueError("Expected one fixed-base arm and a calibrated hand per MJCF")

        addresses = []
        self._hands, self._jaw_geoms = [], []
        self._finger = np.full(m.ngeom, -1, dtype=int)
        for robot in robots:
            addresses.extend(j.qpos_index for j in robot.arm_joints)
            ids = list(robot.hand.hand_joint_indices)
            addresses.extend(ids)
            # The shared driver initializes its open setpoint from the last
            # encoder row. Native actuator polarity can differ between hands.
            samples, gaps = _hand_sweep(robot)
            self._hands.append((ids, samples, gaps))
            d.qpos[ids] = samples[-1]
            patches = robot.metadata.get("jaw_patches")
            self._jaw_geoms.append(tuple(g for _, g in patches) if patches else None)
        if set(addresses) != set(self._robot_qpos_adr):
            raise ValueError("Unexpected robot joints outside the two arm/hand trees")
        if not np.array_equal(addresses, self._robot_qpos_adr):
            mapping = dict(zip(self._robot_qpos_adr, self._robot_joint_ids))
            fingers = {a for ids, _, _ in self._hands for a in ids}
            self._robot_joint_ids = [mapping[a] for a in addresses]
            self._robot_qpos_adr = np.array(addresses)
            self._robot_dof_adr = m.jnt_dofadr[self._robot_joint_ids]
            self._gripper_joint_local_idx = [i for i, a in enumerate(addresses) if a in fingers]
            self._arm_joint_indices = tuple(i for i, a in enumerate(addresses) if a not in fingers)
            self._prepare_drives()
        self._clear_linkages(np.array(self._robot_joint_ids)[self._gripper_joint_local_idx])
        self._robots = tuple(self._mount_robot(i, robot) for i, robot in enumerate(robots))
        mj.mj_forward(m, d)
        for i, robot in enumerate(robots):
            mask = self._geom_arm == i
            self._finger[mask] = _finger_geoms(m, d, robot)[mask]
        return d.qpos[self._robot_qpos_adr].copy()

    def _mount_robot(self, i, robot):
        side, y = _MOUNTS[i]
        mount = Transform([0, y, 0], np.eye(3))
        local = mount.inv()
        index = {a: j for j, a in enumerate(self._robot_qpos_adr)}
        joints = tuple(replace(j, qpos_index=index[j.qpos_index],
                               origin=local @ j.origin if k == 0 else j.origin)
                       for k, j in enumerate(robot.arm_joints))
        hand = replace(robot.hand,
                       hand_joint_indices=tuple(index[a] for a in robot.hand.hand_joint_indices),
                       digit_groups=tuple(tuple(index[a] for a in group)
                                          for group in robot.hand.digit_groups))
        caps = tuple(_move(c, local) if c.link_index < 0 else c for c in robot.capsules)
        metadata = dict(robot.metadata)
        metadata["tendon_driven"] = any(a in self._cables for a in hand.hand_actuator_indices)
        metadata["hand_capsule_samples"] = _hand_capsules(self._mj, self._model, robot)
        return replace(robot, name=side, base_pose=mount, arm_joints=joints, hand=hand,
                       home_q=self._park(i, robot), capsules=caps, metadata=metadata)

    def _park(self, i, robot):
        """Prefer the authored posture, moving the wrist back if it hides the work."""
        m, d = self._model, self._data
        ids = [j.qpos_index for j in robot.arm_joints]
        wrist = robot.metadata["wrist_body_id"]
        lo, hi = robot.lower_limits, robot.upper_limits
        mid = (lo + hi) / 2
        home = self._authored[i][:robot.dof]
        candidates = [home] if len(home) == robot.dof else []
        candidates.extend((robot.home_q, mid))
        rng = np.random.default_rng(47)
        candidates.extend(mid + rng.uniform(-0.36, 0.36, (96, len(ids))) * (hi - lo))
        goal = np.array([0.25, _MOUNTS[i][1], 0.42])
        best, rank = None, None
        for q in candidates:
            d.qpos[ids] = np.clip(q, lo, hi)
            self._mj.mj_fwdPosition(m, d)
            depth = max((-float(c.dist) for c in d.contact if i in self._geom_arm[c.geom]),
                        default=0.)
            p = d.xpos[wrist]
            score = (max(0., depth - 1e-8), max(0., 0.20 - p[2]), np.linalg.norm(p - goal))
            if rank is None or score < rank:
                best, rank = d.qpos[ids].copy(), score
            if score[:2] == (0., 0.) and score[2] < 0.125:
                break
        d.qpos[ids] = best
        return best

    def _reset_audit_stats(self):
        super()._reset_audit_stats()
        m = self._model
        active = (m.geom_contype | m.geom_conaffinity) != 0
        left, right = (np.flatnonzero(active & (self._geom_arm == i)) for i in (0, 1))
        self._pairs = np.repeat(left, len(right)), np.tile(right, len(left))
        a, b = self._pairs
        self._radii = m.geom_rbound[a] + m.geom_rbound[b]
        self._table = m.geom("table").id
        self._object_geom = m.geom(f"{self._object}_geom").id
        self._peak_z = {name: -math.inf for name in self._tracked_object_body_ids}
        self._min_distance = math.inf
        self._contact_substeps = 0
        self._last_substeps = []
        self._max_drift = self._max_tilt = 0.
        if self._object == "peg":
            self._socket = self._tracked_object_body_ids["socket"]
            self._initial_xy = self._data.xpos[self._socket, :2].copy()

    def _interarm_distance(self):
        """Signed minimum over physical geoms, pruning by bounding spheres."""
        a, b = self._pairs
        pos = self._data.geom_xpos
        delta = pos[a] - pos[b]
        lower = np.sqrt(np.einsum("ij,ij->i", delta, delta)) - self._radii
        best = math.inf
        for k in np.argsort(lower):
            if lower[k] > best:
                break
            dist = self._mj.mj_geomDistance(self._model, self._data, int(a[k]), int(b[k]),
                                            max(1e-6, min(10., best)), None)
            best = min(best, dist)
        return best

    def _sample_substep_contacts(self):
        """Record the actual post-integration state once per 2 ms servo tick."""
        m, d, mj = self._model, self._data, self._mj
        if d.time > 0:
            # mj_step leaves contacts and Cartesian poses one integration behind.
            mj.mj_forward(m, d)
        fingers = [[False, False], [False, False]]
        arms = [False, False]
        interarm = on_table = False
        distance = self._interarm_distance()
        force = penetration = 0.
        wrench = np.zeros(6)
        for k, contact in enumerate(d.contact):
            a, b = contact.geom
            u, v = self._geom_arm[a], self._geom_arm[b]
            penetration = max(penetration, -float(contact.dist))
            if u >= 0 and v >= 0 and u != v and contact.dist <= 0:
                interarm = True
                distance = min(distance, float(contact.dist))
            mj.mj_contactForce(m, d, k, wrench)
            force = max(force, float(np.linalg.norm(wrench[:3])))
            if wrench[0] <= 0 or self._object_geom not in (a, b):
                continue
            other = b if a == self._object_geom else a
            if other == self._table:
                on_table = True
            arm, finger = self._geom_arm[other], self._finger[other]
            if arm >= 0:
                arms[arm] = True
                if finger >= 0:
                    fingers[arm][finger] = True
        self._min_distance = min(self._min_distance, distance)
        for name, body in self._tracked_object_body_ids.items():
            self._peak_z[name] = max(self._peak_z[name], float(d.xpos[body, 2]))
        if self._object == "peg":
            drift = np.linalg.norm(d.xpos[self._socket, :2] - self._initial_xy)
            tilt = math.acos(np.clip(d.xmat[self._socket, 8], -1., 1.))
            self._max_drift = max(self._max_drift, float(drift))
            self._max_tilt = max(self._max_tilt, tilt)
        g = self._object_geom
        p = d.geom_xpos[g]
        bottom = p[2] - np.abs(d.geom_xmat[g, 6:]) @ m.geom_size[g]
        self._current = {
            "time_s": float(d.time), "pos": p.tolist(), "finger_contacts": fingers,
            "arm_contacts": arms, "on_table": on_table,
            "off_table": bool(not on_table and bottom > 0),
            "interarm_distance_m": float(distance), "interarm_contact": interarm,
        }
        if d.time > 0:
            self._contact_substeps += int(interarm)
            if len(self._last_substeps) == 25:
                self._last_substeps.clear()
            self._last_substeps.append(self._current)
        return force, penetration

    def _ground_truth_audit(self) -> dict[str, Any]:
        """External scorer only. Read after each tick to retain all 25 samples."""
        with self._lock:
            self._check_open()
            m, d, mj = self._model, self._data, self._mj
            objects = {}
            for name, bid in self._tracked_object_body_ids.items():
                velocity = np.empty(6)
                mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, bid, velocity, 0)
                objects[name] = {
                    "pos": d.xpos[bid].tolist(), "quat": d.xquat[bid].tolist(),
                    "angvel": velocity[:3].tolist(), "linvel": velocity[3:].tolist(),
                }
            audit = {
                "step_count": self._step_count, "sim_time_s": float(d.time),
                "physics_dt_s": float(m.opt.timestep), "substeps_500hz": self._step_count * 25,
                "contact_count": int(d.ncon), "objects": objects,
                "episode_max_contact_force_n": self._episode_max_contact_force_n,
                "episode_max_penetration_m": self._episode_max_penetration_m,
                "last_step_max_contact_force_n": self._last_step_max_contact_force_n,
                "last_step_max_penetration_m": self._last_step_max_penetration_m,
                "interarm_min_distance_m": self._min_distance,
                "interarm_contact_substeps": self._contact_substeps,
                "peak_z_m": self._peak_z.copy(),
                "last_substeps": deepcopy(self._last_substeps),
                **deepcopy(self._current),
            }
            if self._object == "peg":
                rotation = d.xmat[self._socket].reshape(3, 3)
                normal = rotation[:, 2]
                top = d.xpos[self._socket] + rotation @ [self._bore_offset_m, 0., _SOCKET_HALF_HEIGHT]
                audit["peg_half_length_m"] = float(m.geom_size[self._object_geom, 2])
                audit["socket"] = {
                    "initial_xy": self._initial_xy.tolist(), "center": top.tolist(),
                    "bore_offset_m": self._bore_offset_m,
                    "mass_kg": float(m.body_mass[self._socket]),
                    "sliding_friction": float(m.geom_friction[m.body_geomadr[self._socket], 0]),
                    "table_sliding_friction": float(m.geom_friction[self._table, 0]),
                    "clearance_m": 0.002, "insert_axis": (-normal).tolist(),
                    "max_drift_m": self._max_drift, "max_tilt_rad": self._max_tilt,
                }
                xy = top[:2]
            else:
                xy = d.geom_xpos[m.geom("rua_target_zone").id, :2]
            audit["target_zone"] = {"xy": xy.tolist()}
            return audit
