"""Zero-hardcoding URDF and MJCF morphology analyzer.

Automatically splits serial arm chains from hand subtrees via kinematic leaf LCA,
extracts joint axes/origins/limits, derives link collision capsules, and classifies
end-effector topology without hardcoded link, joint, body, site, or actuator names.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable
import xml.etree.ElementTree as ET

import numpy as np

from rua.morphology.hand import classify_hand_topology
from rua.types import (
    JointSpec,
    LinkCapsule,
    RobotMorphology,
    Transform,
    normalize,
    rodrigues,
)

_ACTIVE_URDF_TYPES = {"revolute", "continuous", "prismatic"}


def _parse_vec(text: str | None, default: tuple[float, ...] = (0.0, 0.0, 0.0)) -> np.ndarray:
    if not text or not text.strip():
        return np.asarray(default, dtype=np.float64)
    return np.fromstring(text.strip(), sep=" ", dtype=np.float64)


def _rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """URDF extrinsic XYZ (roll, pitch, yaw) Euler angles -> 3x3 rotation matrix."""
    rx, ry, rz = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    """MuJoCo scalar-first quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = [float(v) for v in np.asarray(q, dtype=np.float64).reshape(4)]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _urdf_origin(node: ET.Element) -> Transform:
    orig = node.find("origin")
    if orig is None:
        return Transform.identity()
    xyz = _parse_vec(orig.get("xyz"), (0.0, 0.0, 0.0))
    rpy = _parse_vec(orig.get("rpy"), (0.0, 0.0, 0.0))
    return Transform(xyz, _rpy_to_matrix(rpy))


def _box_vertices(half_extents: np.ndarray) -> np.ndarray:
    h = np.asarray(half_extents, dtype=np.float64).reshape(3)
    return np.array(
        list(itertools.product((-h[0], h[0]), (-h[1], h[1]), (-h[2], h[2]))),
        dtype=np.float64,
    )


def _cylinder_vertices(radius: float, half_length: float, capsule: bool = False) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    top = np.column_stack(
        (radius * np.cos(angles), radius * np.sin(angles), np.full_like(angles, half_length))
    )
    bot = np.column_stack(
        (radius * np.cos(angles), radius * np.sin(angles), np.full_like(angles, -half_length))
    )
    pts = [top, bot]
    if capsule:
        pts.append(
            np.array(
                [[0.0, 0.0, half_length + radius], [0.0, 0.0, -(half_length + radius)]],
                dtype=np.float64,
            )
        )
    return np.vstack(pts)


def _sphere_vertices(radius: float) -> np.ndarray:
    idx = np.arange(26, dtype=np.float64)
    z = 1.0 - 2.0 * (idx + 0.5) / len(idx)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = idx * math.pi * (3.0 - math.sqrt(5.0))
    return radius * np.column_stack((r * np.cos(phi), r * np.sin(phi), z))


def _capsule_from_box(
    local_tf: Transform, half_extents: np.ndarray, link_index: int
) -> LinkCapsule:
    h = np.asarray(half_extents, dtype=np.float64).reshape(3)
    major = int(np.argmax(h))
    others = [k for k in range(3) if k != major]
    radius = float(max(0.005, max(h[others[0]], h[others[1]])))
    seg_half = max(0.0, float(h[major]) - 0.5 * radius)
    p0_l = np.zeros(3, dtype=np.float64)
    p1_l = np.zeros(3, dtype=np.float64)
    p0_l[major] = -seg_half
    p1_l[major] = seg_half
    return LinkCapsule(
        link_index=link_index,
        p0=local_tf.apply(p0_l),
        p1=local_tf.apply(p1_l),
        radius=radius,
    )


def _capsule_from_points(
    pts: np.ndarray, link_index: int
) -> LinkCapsule:
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    center = arr.mean(axis=0)
    centered = arr - center
    if len(arr) < 2 or float(np.linalg.norm(centered)) < 1e-8:
        return LinkCapsule(link_index=link_index, p0=center, p1=center, radius=0.02)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]
    proj = centered @ axis
    lo, hi = float(proj.min()), float(proj.max())
    radial = centered - np.outer(proj, axis)
    radius = float(max(0.006, np.percentile(np.linalg.norm(radial, axis=1), 90)))
    # Trim segment endpoints so hemispherical caps match the extreme points.
    half_len = max(0.0, 0.5 * (hi - lo) - 0.5 * radius)
    mid = 0.5 * (lo + hi)
    return LinkCapsule(
        link_index=link_index,
        p0=center + (mid - half_len) * axis,
        p1=center + (mid + half_len) * axis,
        radius=radius,
    )


def _urdf_link_geoms(
    link_elem: ET.Element, base_dir: Path | None
) -> list[tuple[np.ndarray, LinkCapsule | None]]:
    """Extract (local_vertices, optional_primitive_capsule) for a URDF link."""
    nodes = link_elem.findall("collision")
    if not nodes:
        nodes = link_elem.findall("visual")
    out: list[tuple[np.ndarray, LinkCapsule | None]] = []
    for col in nodes:
        geom = col.find("geometry")
        if geom is None or len(geom) == 0:
            continue
        shape = geom[0]
        tf = _urdf_origin(col)
        tag = shape.tag
        if tag == "box":
            size = _parse_vec(shape.get("size"), (0.04, 0.04, 0.04))
            half = 0.5 * size
            verts = tf.apply(_box_vertices(half))
            cap = _capsule_from_box(tf, half, 0)
            out.append((verts, cap))
        elif tag in ("cylinder", "capsule"):
            r = float(shape.get("radius", "0.02"))
            length = float(shape.get("length", "0.04"))
            verts = tf.apply(_cylinder_vertices(r, 0.5 * length, capsule=(tag == "capsule")))
            cap = LinkCapsule(
                link_index=0,
                p0=tf.apply(np.array([0.0, 0.0, -0.5 * length])),
                p1=tf.apply(np.array([0.0, 0.0, 0.5 * length])),
                radius=r,
            )
            out.append((verts, cap))
        elif tag == "sphere":
            r = float(shape.get("radius", "0.02"))
            verts = tf.apply(_sphere_vertices(r))
            cap = LinkCapsule(link_index=0, p0=tf.p.copy(), p1=tf.p.copy(), radius=r)
            out.append((verts, cap))
        elif tag == "mesh" and base_dir is not None:
            filename = (shape.get("filename") or "").removeprefix("package://")
            mesh_path = base_dir / filename
            if mesh_path.exists():
                try:
                    import trimesh

                    mesh = trimesh.load(mesh_path, force="mesh")
                    scale = _parse_vec(shape.get("scale"), (1.0, 1.0, 1.0))
                    verts = tf.apply(np.asarray(mesh.vertices, dtype=np.float64) * scale)
                    out.append((verts, _capsule_from_points(verts, 0)))
                except Exception:
                    pass
    return out


def _split_arm_and_hand_paths(
    leaf_paths: list[tuple[Any, ...]]
) -> tuple[list[Any], list[Any]]:
    """Topological LCA split between serial arm joints and downstream hand joints."""
    if not leaf_paths:
        raise ValueError("robot has no active joints")
    prefix: list[Any] = []
    for col in zip(*leaf_paths):
        if len(set(col)) != 1:
            break
        prefix.append(col[0])
    all_active: list[Any] = []
    seen: set[Any] = set()
    for p in leaf_paths:
        for item in p:
            if item not in seen:
                seen.add(item)
                all_active.append(item)
    if len(leaf_paths) == 1 and len(prefix) >= 5:
        # Single kinematic leaf (e.g. single-jaw gripper or suction arm):
        # tentatively inspect the terminal joint as a 1-DoF hand candidate.
        prefix = prefix[:-1]
    prefix_set = set(prefix)
    hand = [j for j in all_active if j not in prefix_set]
    return prefix, hand


def _symmetric_continuous_drives(
    edges: list[tuple[str, str, str, Transform, np.ndarray, str]],
    wrist_link: str,
    link_verts: dict[str, list[np.ndarray]],
    bounds: dict[str, tuple[float, float]],
) -> dict[str, tuple[float, float]] | None:
    """Linearized opposed closure for continuous multi-link finger chains."""
    if not any(abs(hi - lo) > 2.0 * math.pi for lo, hi in bounds.values()):
        return None
    keys = list(bounds)

    def _sample_q(q_map: dict[str, float]) -> dict[tuple[str, int], np.ndarray]:
        tfs: dict[str, Transform] = {wrist_link: Transform.identity()}
        for jname, parent, child, orig, axis, kind in edges:
            t = tfs[parent] @ orig
            if kind != "fixed":
                qv = q_map.get(jname, 0.0)
                if kind == "prismatic":
                    t = Transform(t.p + t.R @ (axis * qv), t.R)
                else:
                    t = Transform(t.p, t.R @ rodrigues(axis, qv))
            tfs[child] = t
        return {
            (lname, idx): t.apply(v)
            for lname, t in tfs.items()
            for idx, v in enumerate(link_verts.get(lname, ()))
        }

    base = _sample_q({k: 0.0 for k in keys})
    derivs: list[dict[tuple[str, int], np.ndarray]] = []
    eps = 1e-4
    for k in keys:
        cur = _sample_q({k: eps})
        derivs.append({lk: (cur[lk] - v) / eps for lk, v in base.items()})

    distal: dict[tuple[int, ...], tuple[str, int]] = {}
    for lk, v in base.items():
        inf = tuple(i for i, d in enumerate(derivs) if float(np.abs(d[lk]).max()) > 1e-6)
        if inf and (
            inf not in distal
            or float(np.linalg.norm(v.mean(0))) > float(np.linalg.norm(base[distal[inf]].mean(0)))
        ):
            distal[inf] = lk
    tips = [v for k, v in distal.items() if not any(set(k) < set(j) for j in distal)]
    if len(tips) != 2:
        return None
    axis = normalize(base[tips[1]].mean(0) - base[tips[0]].mean(0))
    rows, goals = [], []
    span = 0.04
    for tip, sign in zip(tips, (-1.0, 1.0)):
        dxyz = np.stack([d[tip] for d in derivs], axis=2)
        trans = dxyz.mean(0)
        turn = (dxyz - trans).reshape(-1, len(keys))
        rows.extend((trans, 12.0 * turn / math.sqrt(max(1, len(turn)))))
        goals.extend((sign * axis * span, np.zeros(len(turn))))
    delta = np.linalg.lstsq(np.vstack(rows), np.hstack(goals), rcond=None)[0]
    return {
        k: (0.0, float(np.clip(d, bounds[k][0], bounds[k][1])))
        for k, d in zip(keys, delta)
    }


def _mjcf_terminal_jaw(m: Any, joint: int) -> bool:
    """A moving jaw must approach a fixed opposing surface on its parent."""
    import mujoco as mj

    if not m.jnt_limited[joint]:
        return False
    if m.jnt_type[joint] == mj.mjtJoint.mjJNT_HINGE and np.ptp(m.jnt_range[joint]) >= math.pi:
        return False
    body = m.jnt_bodyid[joint]
    parent = m.body_parentid[body]
    mounts = m.body_weldid[m.geom_bodyid]
    solid = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    moving = np.flatnonzero(solid & (mounts == m.body_weldid[body]))
    fixed = np.flatnonzero(solid & (mounts == m.body_weldid[parent]))
    if not len(fixed) or not len(moving):
        return False
    data = mj.MjData(m)
    distances = []
    for q in m.jnt_range[joint]:
        data.qpos[m.jnt_qposadr[joint]] = q
        mj.mj_fwdPosition(m, data)
        delta = data.geom_xpos[moving, None] - data.geom_xpos[fixed]
        distances.append(np.linalg.norm(delta, axis=2))
    near = np.minimum(*distances)
    travel = np.abs(distances[1] - distances[0])
    reach = m.geom_rbound[moving, None] + m.geom_rbound[fixed]
    return bool(np.any((travel > 0.004) & (near < travel) & (near <= reach + 0.002)))


def _mjcf_partitions(m: Any) -> list[tuple[list[int], list[int], int]]:
    """Partition fixed-base trees into (arm joint IDs, hand joint IDs, wrist body)."""
    import mujoco as mj

    paths: dict[int, tuple[int, ...] | None] = {0: ()}
    leaves: dict[tuple[int, ...], None] = {}
    for b in range(1, m.nbody):
        path = paths[int(m.body_parentid[b])]
        if path is not None:
            start = int(m.body_jntadr[b])
            for j in range(start, start + int(m.body_jntnum[b])):
                if int(m.jnt_type[j]) not in (mj.mjtJoint.mjJNT_SLIDE, mj.mjtJoint.mjJNT_HINGE):
                    path = None  # Ignore floating objects and their subtrees.
                    break
                leaves.pop(path, None)
                path = (*path, j)
                leaves[path] = None
        paths[b] = path
    groups: dict[int, list[tuple[int, ...]]] = {}
    for path in leaves:
        groups.setdefault(path[0], []).append(path)

    # Independent, short serial branches emerging from a compact fixed mount
    # are digits. Test deepest shared ancestors first to keep distinct palms apart.
    candidates: dict[int, list[int]] = {}
    for root, branches in groups.items():
        if len(branches) != 1 or len(branches[0]) > 6:
            continue
        b = int(m.body_parentid[m.jnt_bodyid[root]])
        while True:
            candidates.setdefault(b, []).append(root)
            if not b:
                break
            b = int(m.body_parentid[b])

    result = []
    for b in sorted(candidates, reverse=True):
        roots = [j for j in candidates[b] if j in groups]
        if len(roots) < 3:
            continue
        d = mj.MjData(m)
        mj.mj_kinematics(m, d)
        if np.linalg.norm(np.ptp(d.xanchor[roots], axis=0)) > 0.25:
            continue
        tips = [groups[j][0][-1] for j in roots]
        if np.max(np.linalg.norm(d.xanchor[tips] - d.xanchor[roots], axis=1)) > 0.25:
            continue
        result.append(([], [j for r in roots for j in groups.pop(r)[0]], b))

    for branches in groups.values():
        arm, hand = _split_arm_and_hand_paths(branches)
        if len(branches) == 1 and hand and not _mjcf_terminal_jaw(m, hand[0]):
            arm.extend(hand)
            hand = []
        if arm:
            result.append((arm, hand, int(m.jnt_bodyid[arm[-1]])))
    return result


def _mjcf_hand_actuators(m: Any, hand_joints: list[int]) -> list[int]:
    """Find direct drives, fixed-tendon couplings and routed spatial tendons."""
    import mujoco as mj

    joints = set(hand_joints)
    bodies = {int(m.jnt_bodyid[j]) for j in joints}
    for b in range(1, m.nbody):
        if m.body_parentid[b] in bodies:
            bodies.add(b)
    acts = []
    for a, trn in enumerate(m.actuator_trntype):
        obj = int(m.actuator_trnid[a, 0])
        if int(trn) in (mj.mjtTrn.mjTRN_JOINT, mj.mjtTrn.mjTRN_JOINTINPARENT):
            if obj in joints:
                acts.append(a)
        elif trn == mj.mjtTrn.mjTRN_TENDON:
            start = int(m.tendon_adr[obj])
            for w in range(start, start + int(m.tendon_num[obj])):
                k, idx = m.wrap_type[w], m.wrap_objid[w]
                if (k == mj.mjtWrap.mjWRAP_JOINT and idx in joints) or (
                    k == mj.mjtWrap.mjWRAP_SITE and m.site_bodyid[idx] in bodies
                ):
                    acts.append(a)
                    break
    return acts


def _mjcf_hand_sweep(
    m: Any, hand_joints: list[int], hand_acts: list[int], *, from_rest: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Sample joint and actuator travel at nine fractions, in the supplied ID order."""
    from copy import copy
    import mujoco as mj

    qids = m.jnt_qposadr[hand_joints]
    lo, hi = m.jnt_range[hand_joints].T.copy()
    continuous = ~m.jnt_limited[hand_joints].astype(bool)
    lo[continuous], hi[continuous] = -np.pi, np.pi
    if not hand_acts:
        return np.linspace(lo, hi, 9), np.empty((9, 0))

    travel = m.actuator_ctrlrange[hand_acts].copy()
    initial = np.zeros(len(hand_acts))
    direct: dict[int, tuple[int, float, float]] = {}
    for k, a in enumerate(hand_acts):
        obj = int(m.actuator_trnid[a, 0])
        gear = float(m.actuator_gear[a, 0])
        if m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT:
            if not m.actuator_ctrllimited[a]:
                travel[k] = np.sort(m.jnt_range[obj] * gear) if m.jnt_limited[obj] else (-1, 1)
            gain = m.actuator_gainprm[a, 0]
            b0, b1 = m.actuator_biasprm[a, :2]
            if b1 < 0 and gear != 0 and gain != 0:
                scale = -b1 * gear / gain
                offset = -b0 / gain
                direct[obj] = (k, scale, offset)
                if from_rest:
                    initial[k] = scale * m.qpos0[m.jnt_qposadr[obj]] + offset
        elif m.actuator_trntype[a] == mj.mjtTrn.mjTRN_TENDON:
            initial[k] = m.tendon_length0[obj] * gear
            if not m.actuator_ctrllimited[a]:
                travel[k] = (-1, 1)
    # Opposed drives may have opposite signs. Spatial cables often start
    # extended rather than at zero length.
    order = np.argsort(np.abs(travel - initial[:, None]), axis=1, kind="stable")
    travel = np.take_along_axis(travel, order, axis=1)
    for obj, (k, scale, offset) in direct.items():
        if m.jnt_limited[obj]:
            travel[k] = np.clip(travel[k], *np.sort(scale * m.jnt_range[obj] + offset))
    if from_rest:
        # Do not force symmetric abduction joints to opposite stops while flexing.
        limits = np.sort(travel, axis=1)
        rest = np.clip(initial, limits[:, 0], limits[:, 1])
        centered = np.isclose(rest, limits.mean(axis=1), atol=1e-6)
        travel[:, 0] = rest
        travel[centered, 1] = rest[centered]
    controls = np.linspace(travel[:, 0], travel[:, 1], 9)
    # For position drives and linear equalities the endpoint can be solved
    # without integrating a stiff mechanism or introducing settling error.
    active = [i for i, j in enumerate(hand_joints) if j in direct]
    passive = [i for i, j in enumerate(hand_joints) if j not in direct]
    endpoints = np.empty((2, len(hand_joints)))
    for i in active:
        k, scale, offset = direct[hand_joints[i]]
        endpoints[:, i] = (travel[k] - offset) / scale
    solved = not passive
    if active and passive and len(active) == len(hand_acts):
        coeffs, targets = [], []
        for eq, kind in enumerate(m.eq_type):
            if not m.eq_active0[eq] or np.any(m.eq_data[eq, 2:5]):
                continue
            j, other = m.eq_obj1id[eq], m.eq_obj2id[eq]
            row = np.zeros(len(hand_joints))
            if kind == mj.mjtEq.mjEQ_JOINT and j in hand_joints and other in hand_joints:
                row[hand_joints.index(j)] = 1.0
                row[hand_joints.index(other)] = -m.eq_data[eq, 1]
            elif kind == mj.mjtEq.mjEQ_TENDON and other < 0:
                start = int(m.tendon_adr[j])
                for w in range(start, start + int(m.tendon_num[j])):
                    joint = m.wrap_objid[w]
                    if m.wrap_type[w] != mj.mjtWrap.mjWRAP_JOINT or joint not in hand_joints:
                        row[:] = 0
                        break
                    row[hand_joints.index(joint)] += m.wrap_prm[w]
            if np.any(row):
                coeffs.append(row)
                targets.append(m.eq_data[eq, 0] + row @ m.qpos0[qids])
        if coeffs:
            A = np.asarray(coeffs)
            rhs = np.asarray(targets)[:, None] - A[:, active] @ endpoints[:, active].T
            solution, _, rank, _ = np.linalg.lstsq(A[:, passive], rhs, rcond=None)
            if rank == len(passive):
                endpoints[:, passive] = solution.T
                solved = True
    if not solved:
        # Solve the linkage once on an isolated, gravity-free model. Hold all
        # unrelated joints at reference throughout both actuator ramps.
        test_m = copy(m)
        test_m.opt.gravity[:] = 0.0
        test_m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
        held_q = np.ones(m.nq, dtype=bool)
        held_v = np.ones(m.nv, dtype=bool)
        held_q[qids] = False
        held_v[m.jnt_dofadr[hand_joints]] = False
        span = max(80, int(0.5 / max(m.opt.timestep, 1e-4)))
        settle = max(40, span // 2)
        endpoints = []
        for target in travel.T:
            d = mj.MjData(test_m)
            for tick in range(span + settle):
                d.qpos[held_q] = m.qpos0[held_q]
                d.qvel[held_v] = 0.0
                d.ctrl[hand_acts] = initial + (target - initial) * min(1.0, (tick + 1) / span)
                mj.mj_step(test_m, d)
            endpoints.append(d.qpos[qids].copy())
    endpoints = np.clip(endpoints, lo, hi)
    return np.linspace(endpoints[0], endpoints[1], 9), controls


def _mjcf_arm_home(m: Any, morph: RobotMorphology, robot: set[int], palm: set[int]) -> np.ndarray:
    """Prefer the supplied rest pose, replacing folded or out-of-bounds arms."""
    import mujoco as mj
    qids = [j.qpos_index for j in morph.arm_joints]
    data = mj.MjData(m)

    def contact_depth(q: np.ndarray) -> float:
        data.qpos[qids] = q
        mj.mj_fwdPosition(m, data)
        penetration = 0.0
        for contact in data.contact:
            a, b = m.geom_bodyid[contact.geom]
            # Hand-internal contacts cannot be resolved by moving the arm.
            if a in robot and b in robot and not (a in palm and b in palm):
                penetration = max(penetration, -float(contact.dist))
        return 0.0 if penetration < 1e-9 else penetration

    return _neutral_arm_home(morph, contact_depth)


def _neutral_arm_home(
    morph: RobotMorphology, contact_depth: Callable[[np.ndarray], float] | None = None
) -> np.ndarray:
    """Find a bounded arm configuration with clear non-adjacent capsules."""
    from rua.morphology.kinematics import KinematicChain

    chain = KinematicChain(morph)
    mid = (chain.lower + chain.upper) / 2
    initial = morph.home_q if morph.home_q is not None else mid
    # The palm is rigid with the final wrist. Exclude adjacent links, whose
    # capsule end caps normally overlap around the common pivot.
    links = np.minimum([cap.link_index for cap in morph.capsules], chain.dof - 1)
    i, j = np.nonzero(links[:, None] - links[None, :] > 1)
    radii = np.array([cap.radius for cap in morph.capsules])

    def score(q: np.ndarray) -> tuple[float, int, float]:
        penetration = contact_depth(q) if contact_depth is not None else 0.0
        if not len(i):
            return penetration, 0, 0.0

        # Closest points on segment pairs, including degenerate sphere axes.
        caps = chain.link_capsules_world(q)
        p = np.stack([a for a, _, _ in caps])
        v = np.stack([b for _, b, _ in caps]) - p
        u, w, x = v[i], v[j], p[i] - p[j]

        def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.einsum("ij,ij->i", a, b)

        uu, ww = np.maximum(dot(u, u), 1e-18), np.maximum(dot(w, w), 1e-18)
        uw, ux, wx = dot(u, w), dot(u, x), dot(w, x)
        s = np.clip((uw * wx - ww * ux) / np.maximum(uu * ww - uw**2, 1e-24), 0, 1)
        t = np.clip((uw * s + wx) / ww, 0, 1)
        s = np.clip((uw * t - ux) / uu, 0, 1)
        distance = np.linalg.norm(x + s[:, None] * u - t[:, None] * w, axis=1)
        overlap = np.maximum(0.0, radii[i] + radii[j] - distance)
        return penetration, int(np.count_nonzero(overlap)), float(overlap.sum())

    # A rigid socket can have unavoidable overlap in its capsule fit. Rank
    # by actual collision first, then by the number and depth of proxy overlaps.
    rng = np.random.default_rng(73)
    candidates = [initial, mid, mid + 0.5 * (np.clip(initial, chain.lower, chain.upper) - mid)]
    candidates.extend(mid + rng.uniform(-0.35, 0.35, (24, chain.dof)) * (chain.upper - chain.lower))
    best, best_score = mid, (float("inf"), 0, 0.0)
    for q in candidates:
        if np.any(q < chain.lower) or np.any(q > chain.upper):
            continue
        rank = score(q)
        if rank < best_score:
            best, best_score = q, rank
            if not rank[0] and not rank[1]:
                break
    return best.copy()


class MorphologyAnalyzer:
    """Zero-hardcoding analyzer converting URDF or MJCF models into ``RobotMorphology``."""

    @staticmethod
    def from_urdf(
        urdf_path_or_xml: str | Path,
        *,
        name: str = "urdf_robot",
        base_pose: Transform | None = None,
    ) -> RobotMorphology:
        """Parse a URDF file path or XML string into ``RobotMorphology`` (pure stdlib + NumPy)."""
        if isinstance(urdf_path_or_xml, str) and urdf_path_or_xml.lstrip().startswith("<"):
            root = ET.fromstring(urdf_path_or_xml)
            base_dir: Path | None = None
        else:
            p = Path(urdf_path_or_xml)
            root = ET.parse(p).getroot()
            base_dir = p.parent

        robot_name = name if name != "urdf_robot" else (root.get("name") or name)
        links = {el.get("name", ""): el for el in root.findall("link") if el.get("name")}
        joints = root.findall("joint")

        by_name: dict[str, ET.Element] = {}
        children_of: dict[str, list[ET.Element]] = {}
        parent_joint_of_link: dict[str, ET.Element] = {}
        for j in joints:
            jname = j.get("name", "")
            p_el, c_el = j.find("parent"), j.find("child")
            if not jname or p_el is None or c_el is None:
                continue
            plink, clink = p_el.get("link", ""), c_el.get("link", "")
            by_name[jname] = j
            children_of.setdefault(plink, []).append(j)
            parent_joint_of_link[clink] = j

        root_links = [lk for lk in links if lk not in parent_joint_of_link]
        if not root_links:
            raise ValueError("URDF has no root link")
        root_link = root_links[0]

        # Traverse kinematic tree from root_link to discover active joint leaf paths.
        active_paths: dict[str, tuple[str, ...]] = {}
        leaf_paths: list[tuple[str, ...]] = []

        def _dfs(link: str, path: tuple[str, ...]) -> None:
            kids = children_of.get(link, [])
            had_active_descendant = False
            for j in kids:
                jname = j.get("name", "")
                jtype = j.get("type", "fixed")
                clink = j.find("child").get("link", "")
                next_path = (*path, jname) if jtype in _ACTIVE_URDF_TYPES else path
                if jtype in _ACTIVE_URDF_TYPES:
                    active_paths[jname] = next_path
                    had_active_descendant = True
                before = len(leaf_paths)
                _dfs(clink, next_path)
                if len(leaf_paths) > before:
                    had_active_descendant = True
            if not had_active_descendant and path:
                leaf_paths.append(path)

        _dfs(root_link, ())
        arm_names, hand_names = _split_arm_and_hand_paths(leaf_paths)

        # Build serial JointSpec chain for the arm, folding fixed joints into next joint origin.
        wrist_link = by_name[arm_names[-1]].find("child").get("link", "")
        raw_arm_edges: list[ET.Element] = []
        cur = wrist_link
        while cur in parent_joint_of_link:
            je = parent_joint_of_link[cur]
            raw_arm_edges.append(je)
            cur = je.find("parent").get("link", "")
        raw_arm_edges.reverse()

        arm_specs: list[JointSpec] = []
        link_to_chain_idx: dict[str, int] = {cur: -1}
        link_to_local_tf: dict[str, Transform] = {cur: Transform.identity()}
        accum = Transform.identity()
        cur_idx = -1
        for je in raw_arm_edges:
            jname = je.get("name", "")
            jtype = je.get("type", "fixed")
            clink = je.find("child").get("link", "")
            orig = _urdf_origin(je)
            accum = accum @ orig
            if jtype == "fixed":
                link_to_chain_idx[clink] = cur_idx
                link_to_local_tf[clink] = accum
                continue
            lim = je.find("limit")
            if jtype == "continuous":
                lo = float(lim.get("lower", str(-2.0 * math.pi))) if lim is not None else -2.0 * math.pi
                hi = float(lim.get("upper", str(2.0 * math.pi))) if lim is not None else 2.0 * math.pi
            elif lim is not None:
                lo = float(lim.get("lower", str(-math.pi)))
                hi = float(lim.get("upper", str(math.pi)))
            else:
                lo, hi = -math.pi, math.pi
            vel = float(lim.get("velocity", "2.0")) if lim is not None else 2.0
            if vel <= 0.0:
                vel = 2.0
            ax_el = je.find("axis")
            axis = normalize(_parse_vec(ax_el.get("xyz") if ax_el is not None else None, (1.0, 0.0, 0.0)))
            cur_idx = len(arm_specs)
            arm_specs.append(
                JointSpec(
                    name=jname,
                    joint_type=jtype,
                    axis=axis,
                    origin=accum,
                    lower=lo,
                    upper=hi,
                    qpos_index=cur_idx,
                    actuator_index=cur_idx,
                    max_velocity=vel,
                )
            )
            link_to_chain_idx[clink] = cur_idx
            link_to_local_tf[clink] = Transform.identity()
            accum = Transform.identity()

        # Collect collision geometries & capsules for base and arm links (including fixed side links).
        arm_link_set = set(link_to_chain_idx)
        link_verts_all: dict[str, list[np.ndarray]] = {}
        capsules: list[LinkCapsule] = []

        def _extract_geoms(lname: str) -> list[tuple[np.ndarray, LinkCapsule | None]]:
            if lname not in links:
                return []
            res = _urdf_link_geoms(links[lname], base_dir)
            link_verts_all[lname] = [v for v, _ in res]
            return res

        # Attach non-hand fixed subtrees hanging off arm links (e.g. sensor mounts).
        queue = list(arm_link_set)
        while queue:
            lk = queue.pop(0)
            if lk == wrist_link:
                continue
            for je in children_of.get(lk, []):
                clink = je.find("child").get("link", "")
                if clink in arm_link_set:
                    continue
                if je.get("type", "fixed") == "fixed":
                    link_to_chain_idx[clink] = link_to_chain_idx[lk]
                    link_to_local_tf[clink] = link_to_local_tf[lk] @ _urdf_origin(je)
                    arm_link_set.add(clink)
                    queue.append(clink)

        covered_indices: set[int] = set()
        for lk, cidx in link_to_chain_idx.items():
            local_tf = link_to_local_tf[lk]
            for _, cap in _extract_geoms(lk):
                if cap is not None:
                    capsules.append(
                        LinkCapsule(
                            link_index=cidx,
                            p0=local_tf.apply(cap.p0),
                            p1=local_tf.apply(cap.p1),
                            radius=cap.radius,
                        )
                    )
                    covered_indices.add(cidx)

        # Fallback geometric capsules for any arm link without explicit collision geometry.
        for i in range(len(arm_specs)):
            if i in covered_indices:
                continue
            if i + 1 < len(arm_specs):
                span_p = arm_specs[i + 1].origin.p
                length = float(np.linalg.norm(span_p))
                rad = float(np.clip(0.14 * length, 0.02, 0.055)) if length > 1e-4 else 0.03
                capsules.append(
                    LinkCapsule(
                        link_index=i,
                        p0=np.zeros(3, dtype=np.float64),
                        p1=span_p.copy(),
                        radius=rad,
                    )
                )

        # Walk hand subtree rooted at wrist_link.
        hand_edges: list[tuple[str, str, str, Transform, np.ndarray, str]] = []
        hand_bounds: dict[str, tuple[float, float]] = {}
        hand_drives: dict[str, tuple[float, float]] = {}
        hand_joint_types: list[str] = []
        hand_link_order: list[str] = [wrist_link]
        hand_mimics: dict[str, tuple[str, float, float]] = {}

        # Track independent digit roots (first active joint encountered along each branch).
        digit_root_of_link: dict[str, int | None] = {wrist_link: None}
        digit_root_anchors: list[np.ndarray] = []
        digit_groups_list: list[list[int]] = []
        hand_joint_index_map: dict[str, int] = {}

        rest_tf_in_wrist: dict[str, Transform] = {wrist_link: Transform.identity()}
        q_idx_next = len(arm_specs)

        bfs = [wrist_link]
        while bfs:
            lk = bfs.pop(0)
            for je in children_of.get(lk, []):
                jname = je.get("name", "")
                jtype = je.get("type", "fixed")
                clink = je.find("child").get("link", "")
                orig = _urdf_origin(je)
                ax_el = je.find("axis")
                axis = (
                    normalize(_parse_vec(ax_el.get("xyz") if ax_el is not None else None, (1.0, 0.0, 0.0)))
                    if jtype != "fixed"
                    else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                )
                hand_edges.append((jname, lk, clink, orig, axis, jtype))
                hand_link_order.append(clink)
                t_child = rest_tf_in_wrist[lk] @ orig
                rest_tf_in_wrist[clink] = t_child

                cur_digit = digit_root_of_link[lk]
                if jtype in _ACTIVE_URDF_TYPES:
                    j_global = q_idx_next
                    q_idx_next += 1
                    hand_joint_index_map[jname] = j_global
                    hand_joint_types.append(jtype)
                    lim = je.find("limit")
                    lo = float(lim.get("lower", str(-math.pi))) if lim is not None else -math.pi
                    hi = float(lim.get("upper", str(math.pi))) if lim is not None else math.pi
                    hand_bounds[jname] = (lo, hi)
                    hand_drives[jname] = (0.0, lo) if (abs(lo) > abs(hi) and hi <= 0.0) else (lo, hi)
                    mimic = je.find("mimic")
                    if mimic is not None and mimic.get("joint"):
                        hand_mimics[jname] = (
                            mimic.get("joint", ""),
                            float(mimic.get("multiplier", "1.0")),
                            float(mimic.get("offset", "0.0")),
                        )
                    if cur_digit is None:
                        cur_digit = len(digit_groups_list)
                        digit_groups_list.append([j_global])
                        digit_root_anchors.append(t_child.p.copy())
                    else:
                        digit_groups_list[cur_digit].append(j_global)
                digit_root_of_link[clink] = cur_digit
                bfs.append(clink)

        # Resolve mimic joint drive ranges against their master joints.
        for jname, (master, mult, offset) in hand_mimics.items():
            if master in hand_drives:
                a, b = hand_drives[master]
                hand_drives[jname] = (offset + mult * a, offset + mult * b)

        # Extract hand link collision geometry and attach wrist/hand capsules at link_index = dof.
        for lk in hand_link_order:
            if lk not in link_verts_all:
                geoms = _extract_geoms(lk)
            else:
                geoms = _urdf_link_geoms(links[lk], base_dir) if lk in links else []
            if lk != wrist_link:
                t_local = rest_tf_in_wrist[lk]
                for _, cap in geoms:
                    if cap is not None:
                        capsules.append(
                            LinkCapsule(
                                link_index=len(arm_specs),
                                p0=t_local.apply(cap.p0),
                                p1=t_local.apply(cap.p1),
                                radius=cap.radius,
                            )
                        )

        # Handle continuous multi-link finger chains if needed.
        if hand_bounds:
            sym = _symmetric_continuous_drives(hand_edges, wrist_link, link_verts_all, hand_bounds)
            if sym is not None:
                hand_drives = sym

        # Sweep hand subtree across [0, 1] in wrist frame.
        def _sample_hand(frac: float) -> dict[tuple[str, int], np.ndarray]:
            tfs: dict[str, Transform] = {wrist_link: Transform.identity()}
            for jname, parent, child, orig, axis, kind in hand_edges:
                t = tfs[parent] @ orig
                if kind != "fixed":
                    a, b = hand_drives[jname]
                    qv = a + frac * (b - a)
                    if kind == "prismatic":
                        t = Transform(t.p + t.R @ (axis * qv), t.R)
                    else:
                        t = Transform(t.p, t.R @ rodrigues(axis, qv))
                tfs[child] = t
            return {
                (lk, idx): t.apply(v)
                for lk, t in tfs.items()
                for idx, v in enumerate(link_verts_all.get(lk, ()))
            }

        sweep_samples = [_sample_hand(float(f)) for f in np.linspace(0.0, 1.0, 11)]

        # Collect distal clouds per digit for multi-finger classification.
        digit_sweep_clouds: list[list[np.ndarray]] | None = None
        if len(digit_groups_list) >= 3:
            digit_distal_links: list[list[str]] = [[] for _ in digit_groups_list]
            for d_idx in range(len(digit_groups_list)):
                d_links = [
                    lk
                    for lk, dig in digit_root_of_link.items()
                    if dig == d_idx and len(link_verts_all.get(lk, ())) > 0
                ]
                if d_links:
                    # Pick the most distal link(s) on this digit branch.
                    dists = [
                        float(np.linalg.norm(rest_tf_in_wrist[lk].p - digit_root_anchors[d_idx]))
                        for lk in d_links
                    ]
                    max_d = max(dists)
                    digit_distal_links[d_idx] = [
                        lk for lk, dist in zip(d_links, dists) if dist >= max_d - 0.015
                    ]
            digit_sweep_clouds = []
            for sample in sweep_samples:
                per_digit: list[np.ndarray] = []
                for d_idx, d_links in enumerate(digit_distal_links):
                    chunks = [
                        v
                        for (lk, _), v in sample.items()
                        if lk in d_links
                    ]
                    if chunks:
                        per_digit.append(np.vstack(chunks))
                    else:
                        per_digit.append(digit_root_anchors[d_idx : d_idx + 1])
                digit_sweep_clouds.append(per_digit)

        active_hand_indices = tuple(hand_joint_index_map.values())
        ctrl_lo = np.array([hand_drives[k][0] for k in hand_joint_index_map], dtype=np.float64)
        ctrl_hi = np.array([hand_drives[k][1] for k in hand_joint_index_map], dtype=np.float64)

        hand_spec = classify_hand_topology(
            digit_groups=digit_groups_list,
            root_anchors=(
                np.stack(digit_root_anchors, axis=0) if digit_root_anchors else None
            ),
            sweep_samples=sweep_samples if hand_bounds else None,
            digit_sweep_clouds=digit_sweep_clouds,
            joint_types=hand_joint_types,
            hand_joint_indices=active_hand_indices,
            hand_actuator_indices=active_hand_indices,
            ctrl_bounds=(ctrl_lo, ctrl_hi) if len(ctrl_lo) else None,
        )

        # If a single-leaf arm yielded no opposing hand (suction), restore the final joint to the arm.
        if (
            hand_spec.kind == "suction"
            and len(leaf_paths) == 1
            and len(hand_names) == 1
            and hand_names[0] in by_name
        ):
            je = by_name[hand_names[0]]
            jtype = je.get("type", "revolute")
            lim = je.find("limit")
            lo = float(lim.get("lower", str(-math.pi))) if lim is not None else -math.pi
            hi = float(lim.get("upper", str(math.pi))) if lim is not None else math.pi
            vel = float(lim.get("velocity", "2.0")) if lim is not None else 2.0
            ax_el = je.find("axis")
            axis = normalize(_parse_vec(ax_el.get("xyz") if ax_el is not None else None, (1.0, 0.0, 0.0)))
            arm_specs.append(
                JointSpec(
                    name=hand_names[0],
                    joint_type=jtype,
                    axis=axis,
                    origin=_urdf_origin(je),
                    lower=lo,
                    upper=hi,
                    qpos_index=len(arm_specs),
                    actuator_index=len(arm_specs),
                    max_velocity=vel if vel > 0 else 2.0,
                )
            )
            wrist_link = je.find("child").get("link", "")
            hand_spec = classify_hand_topology()

        home_q = np.array(
            [
                0.0 if j.joint_type == "continuous" else 0.5 * (j.lower + j.upper)
                for j in arm_specs
            ],
            dtype=np.float64,
        )

        return RobotMorphology(
            name=robot_name,
            base_pose=base_pose if base_pose is not None else Transform.identity(),
            arm_joints=tuple(arm_specs),
            hand=hand_spec,
            capsules=tuple(capsules),
            home_q=home_q,
            wrist_body_name=wrist_link,
            metadata={"source": "urdf", "root_link": root_link},
        )

    @staticmethod
    def from_mjcf(
        model_or_xml_path: Any,
        *,
        name: str = "mjcf_robot",
    ) -> list[RobotMorphology]:
        """Extract all independent articulated arms & hands from a compiled MjModel or MJCF XML.

        Zero hardcoded body, site, or actuator names. Lazily imports ``mujoco`` inside
        this function only.
        """
        import mujoco as mj

        if isinstance(model_or_xml_path, (str, Path)):
            s = str(model_or_xml_path)
            if isinstance(model_or_xml_path, str) and s.lstrip().startswith("<"):
                m = mj.MjModel.from_xml_string(s)
            else:
                m = mj.MjModel.from_xml_path(s)
        else:
            m = model_or_xml_path

        SLIDE = int(mj.mjtJoint.mjJNT_SLIDE)
        JOINT_TRN = int(mj.mjtTrn.mjTRN_JOINT)
        GT = mj.mjtGeom

        def _body_descendants(root_b: int) -> set[int]:
            ids = {int(root_b)}
            for b in range(int(root_b) + 1, m.nbody):
                if int(m.body_parentid[b]) in ids:
                    ids.add(b)
            return ids

        def _geom_points_local(gid: int) -> np.ndarray:
            kind = int(m.geom_type[gid])
            sx, sy, sz = [float(v) for v in m.geom_size[gid]]
            if kind == GT.mjGEOM_MESH:
                mid = int(m.geom_dataid[gid])
                adr = int(m.mesh_vertadr[mid])
                num = int(m.mesh_vertnum[mid])
                return np.asarray(m.mesh_vert[adr : adr + num], dtype=np.float64)
            if kind == GT.mjGEOM_BOX:
                return _box_vertices(np.array([sx, sy, sz]))
            if kind in (GT.mjGEOM_CAPSULE, GT.mjGEOM_CYLINDER):
                return _cylinder_vertices(sx, sy, capsule=(kind == GT.mjGEOM_CAPSULE))
            if kind == GT.mjGEOM_SPHERE:
                return _sphere_vertices(sx)
            if kind == GT.mjGEOM_ELLIPSOID:
                return _sphere_vertices(1.0) * np.array([sx, sy, sz])
            return np.empty((0, 3), dtype=np.float64)

        def _geom_capsule_in_frame(gid: int, tf_in_frame: Transform, link_idx: int) -> LinkCapsule | None:
            kind = int(m.geom_type[gid])
            sx, sy, sz = [float(v) for v in m.geom_size[gid]]
            if kind == GT.mjGEOM_BOX:
                return _capsule_from_box(tf_in_frame, np.array([sx, sy, sz]), link_idx)
            if kind in (GT.mjGEOM_CAPSULE, GT.mjGEOM_CYLINDER):
                return LinkCapsule(
                    link_index=link_idx,
                    p0=tf_in_frame.apply(np.array([0.0, 0.0, -sy])),
                    p1=tf_in_frame.apply(np.array([0.0, 0.0, sy])),
                    radius=sx,
                )
            if kind == GT.mjGEOM_SPHERE:
                return LinkCapsule(
                    link_index=link_idx,
                    p0=tf_in_frame.p.copy(),
                    p1=tf_in_frame.p.copy(),
                    radius=sx,
                )
            if kind == GT.mjGEOM_ELLIPSOID:
                return _capsule_from_box(tf_in_frame, np.array([sx, sy, sz]), link_idx)
            if kind == GT.mjGEOM_MESH:
                pts = _geom_points_local(gid)
                if len(pts):
                    return _capsule_from_points(tf_in_frame.apply(pts), link_idx)
            return None

        morphologies: list[RobotMorphology] = []
        d_ref = mj.MjData(m)
        d_ref.qpos[:] = m.qpos0
        mj.mj_forward(m, d_ref)

        groups = _mjcf_partitions(m)
        for arm_idx, (arm_chain, hand_joints, wrist_body) in enumerate(groups):
            # Build exact serial JointSpecs preserving MuJoCo body poses, jnt_pos pivots, and qpos0.
            # Walk body ancestry from world (0) to wrist body.
            body_ancestry: list[int] = []
            b = wrist_body
            while b != 0:
                body_ancestry.append(b)
                b = int(m.body_parentid[b])
            body_ancestry.reverse()

            arm_set = set(arm_chain)
            arm_specs: list[JointSpec] = []
            # Track body_id -> (link_index in arm, Transform from that link frame to body frame).
            body_to_link: dict[int, tuple[int, Transform]] = {}
            accum = Transform.identity()
            base_pose = Transform.identity()
            found_first = False

            for b_id in body_ancestry:
                b_tf = Transform(m.body_pos[b_id], _quat_wxyz_to_matrix(m.body_quat[b_id]))
                accum = accum @ b_tf
                j_adr = int(m.body_jntadr[b_id])
                j_num = int(m.body_jntnum[b_id])
                arm_jnts_here = [j for j in range(j_adr, j_adr + j_num) if j in arm_set]
                if not arm_jnts_here:
                    if not found_first:
                        body_to_link[b_id] = (-1, accum)
                    else:
                        body_to_link[b_id] = (len(arm_specs) - 1, accum)
                    continue
                for j in arm_jnts_here:
                    slide = int(m.jnt_type[j]) == SLIDE
                    axis = normalize(m.jnt_axis[j])
                    jpos = np.asarray(m.jnt_pos[j], dtype=np.float64)
                    q0 = float(m.qpos0[int(m.jnt_qposadr[j])])
                    corr = (
                        Transform(-q0 * axis, np.eye(3))
                        if slide
                        else Transform(np.zeros(3), rodrigues(axis, -q0))
                    )
                    pivot_origin = accum @ Transform(jpos, np.eye(3)) @ corr
                    if not found_first:
                        base_pose = Transform.identity()
                        found_first = True
                    lo, hi = (
                        (float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1]))
                        if m.jnt_limited[j]
                        else (-math.pi, math.pi)
                    )
                    act_matches = np.flatnonzero(
                        (m.actuator_trntype == JOINT_TRN) & (m.actuator_trnid[:, 0] == j)
                    )
                    act_id = int(act_matches[0]) if len(act_matches) else None
                    jname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
                    arm_specs.append(
                        JointSpec(
                            name=jname,
                            joint_type="prismatic" if slide else "revolute",
                            axis=axis,
                            origin=pivot_origin,
                            lower=lo,
                            upper=hi,
                            qpos_index=int(m.jnt_qposadr[j]),
                            actuator_index=act_id,
                            max_velocity=3.0,
                        )
                    )
                    accum = Transform(-jpos, np.eye(3))
                body_to_link[b_id] = (len(arm_specs) - 1, accum)

            # Frame of the last arm joint pivot in world at d_ref:
            # In our chain, link_transforms[-1] has origin at xanchor[wrist_jnt] (for revolute)
            # and orientation xmat[wrist_body] (when jnt_pos offset is accounted via accum).
            # Specifically, body frame of wrist_body relative to link_transforms[-1] is `accum` = T(-jnt_pos[wrist_jnt]).
            # Express hand geometry directly in link_transforms[-1] frame so wrist_transform = identity!
            if not arm_chain:
                # A fixed palm is its own base. Express all geometry in that
                # frame so translated or rotated mounts don't alter the sweep.
                base_pose = accum
                body_to_link = {wrist_body: (-1, Transform.identity())} if wrist_body else {}
                accum = Transform.identity()
            T_wrist_body_in_link = accum

            # Gather capsules for arm bodies and hand subtree bodies.
            capsules: list[LinkCapsule] = []
            covered_arm_links: set[int] = set()
            for b_id, (l_idx, b_in_link) in body_to_link.items():
                for gid in range(m.ngeom):
                    if int(m.geom_bodyid[gid]) != b_id:
                        continue
                    if not (m.geom_contype[gid] or m.geom_conaffinity[gid]):
                        continue
                    if m.geom_type[gid] == GT.mjGEOM_PLANE:
                        continue
                    g_tf = b_in_link @ Transform(
                        m.geom_pos[gid], _quat_wxyz_to_matrix(m.geom_quat[gid])
                    )
                    cap = _geom_capsule_in_frame(gid, g_tf, l_idx)
                    if cap is not None:
                        capsules.append(cap)
                        covered_arm_links.add(l_idx)

            for i in range(len(arm_specs)):
                if i in covered_arm_links or i + 1 >= len(arm_specs):
                    continue
                span_p = arm_specs[i + 1].origin.p
                length = float(np.linalg.norm(span_p))
                rad = float(np.clip(0.14 * length, 0.02, 0.055)) if length > 1e-4 else 0.03
                capsules.append(
                    LinkCapsule(
                        link_index=i,
                        p0=np.zeros(3, dtype=np.float64),
                        p1=span_p.copy(),
                        radius=rad,
                    )
                )

            # Hand subtree analysis.
            if wrist_body:
                hand_bodies = _body_descendants(wrist_body)
            else:
                # The world may also contain unrelated scenery and free objects.
                hand_bodies = {int(m.jnt_bodyid[j]) for j in hand_joints}
                for b_id in range(1, m.nbody):
                    if m.body_parentid[b_id] in hand_bodies:
                        hand_bodies.add(b_id)
            hand_geom_ids = [
                gid
                for gid in range(m.ngeom)
                if int(m.geom_bodyid[gid]) in hand_bodies
                and (m.geom_contype[gid] or m.geom_conaffinity[gid])
                and m.geom_type[gid] != GT.mjGEOM_PLANE
            ]
            # Fallback to all non-plane geoms in hand_bodies if none have collision masks.
            if not hand_geom_ids:
                hand_geom_ids = [
                    gid
                    for gid in range(m.ngeom)
                    if int(m.geom_bodyid[gid]) in hand_bodies
                    and m.geom_type[gid] != GT.mjGEOM_PLANE
                ]

            hand_acts = _mjcf_hand_actuators(m, hand_joints)
            hand_joint_types = [
                "prismatic" if int(m.jnt_type[j]) == SLIDE else "revolute"
                for j in hand_joints
            ]

            # Identify independent digit groups branching downstream of wrist_body.
            digit_groups_list: list[list[int]] = []
            digit_root_joints: list[int] = []
            body_to_digit: dict[int, int] = {}
            for j in hand_joints:
                # Start at this joint's body so multiple joints on one knuckle share a digit.
                b_cur = int(m.jnt_bodyid[j])
                parent_digit: int | None = None
                while b_cur and b_cur != wrist_body:
                    if b_cur in body_to_digit:
                        parent_digit = body_to_digit[b_cur]
                        break
                    b_cur = int(m.body_parentid[b_cur])
                if parent_digit is None:
                    d_idx = len(digit_groups_list)
                    digit_groups_list.append([int(m.jnt_qposadr[j])])
                    digit_root_joints.append(j)
                    body_to_digit[int(m.jnt_bodyid[j])] = d_idx
                else:
                    digit_groups_list[parent_digit].append(int(m.jnt_qposadr[j]))
                    body_to_digit[int(m.jnt_bodyid[j])] = parent_digit

            # Propagate digit membership to fixed child bodies (e.g. fingertip pads).
            for b_id in sorted(hand_bodies):
                if b_id not in body_to_digit and int(m.body_parentid[b_id]) in body_to_digit:
                    body_to_digit[b_id] = body_to_digit[int(m.body_parentid[b_id])]

            # Reference world transform of link_transforms[-1] at d_ref.
            R_wrist_w = d_ref.xmat[wrist_body].reshape(3, 3)
            # T_link_world = T_wrist_body_world @ T_wrist_body_in_link.inv()
            T_wrist_body_w = Transform(d_ref.xpos[wrist_body], R_wrist_w)
            T_link_last_w = T_wrist_body_w @ T_wrist_body_in_link.inv()
            T_link_last_inv = T_link_last_w.inv()

            # Add hand capsules at link_index = dof in link_transforms[-1] frame.
            for gid in hand_geom_ids:
                if int(m.geom_bodyid[gid]) == wrist_body:
                    continue
                T_geom_w = Transform(
                    d_ref.geom_xpos[gid], d_ref.geom_xmat[gid].reshape(3, 3)
                )
                cap = _geom_capsule_in_frame(gid, T_link_last_inv @ T_geom_w, len(arm_specs))
                if cap is not None:
                    capsules.append(cap)

            root_anchors = (
                np.stack(
                    [T_link_last_inv.apply(d_ref.xanchor[j]) for j in digit_root_joints],
                    axis=0,
                )
                if digit_root_joints
                else None
            )

            sweep_samples: list[dict[tuple[int, int], np.ndarray]] | None = None
            digit_sweep_clouds: list[list[np.ndarray]] | None = None
            ctrl_bounds: tuple[np.ndarray, np.ndarray] | None = None

            if hand_joints:
                qs, ctrls = _mjcf_hand_sweep(m, hand_joints, hand_acts, from_rest=not arm_chain)
                commands = ctrls if hand_acts else qs
                ctrl_bounds = (commands[0], commands[-1])
                geom_local_pts = {
                    gid: _geom_points_local(gid) for gid in hand_geom_ids
                }
                d_sweep = mj.MjData(m)
                d_sweep.qpos[:] = m.qpos0
                q_adrs = [int(m.jnt_qposadr[j]) for j in hand_joints]

                sweep_samples = []
                digit_sweep_clouds = [] if len(digit_groups_list) >= 3 else None

                # For multi-finger hands, pick the most distal geom(s) per digit.
                digit_distal_geoms: list[list[int]] = []
                if len(digit_groups_list) >= 3:
                    for d_idx, r_jnt in enumerate(digit_root_joints):
                        r_pos = d_ref.xanchor[r_jnt]
                        d_geoms = [
                            gid
                            for gid in hand_geom_ids
                            if body_to_digit.get(int(m.geom_bodyid[gid])) == d_idx
                            and len(geom_local_pts[gid]) > 0
                        ]
                        if d_geoms:
                            dists = [
                                float(np.linalg.norm(d_ref.geom_xpos[g] - r_pos)) for g in d_geoms
                            ]
                            max_d = max(dists)
                            digit_distal_geoms.append(
                                [g for g, dist in zip(d_geoms, dists) if dist >= max_d - 0.015]
                            )
                        else:
                            digit_distal_geoms.append([])

                for sample_q in qs:
                    d_sweep.qpos[q_adrs] = sample_q
                    mj.mj_fwdPosition(m, d_sweep)
                    T_wb = Transform(
                        d_sweep.xpos[wrist_body], d_sweep.xmat[wrist_body].reshape(3, 3)
                    )
                    T_inv = (T_wb @ T_wrist_body_in_link.inv()).inv()
                    sample: dict[tuple[int, int], np.ndarray] = {}
                    for gid, pts_l in geom_local_pts.items():
                        if not len(pts_l):
                            continue
                        T_gw = Transform(
                            d_sweep.geom_xpos[gid], d_sweep.geom_xmat[gid].reshape(3, 3)
                        )
                        sample[(int(m.geom_bodyid[gid]), gid)] = (T_inv @ T_gw).apply(pts_l)
                    sweep_samples.append(sample)
                    if digit_sweep_clouds is not None:
                        per_d: list[np.ndarray] = []
                        for d_idx, g_list in enumerate(digit_distal_geoms):
                            chunks = [
                                sample[(int(m.geom_bodyid[g]), g)]
                                for g in g_list
                                if (int(m.geom_bodyid[g]), g) in sample
                            ]
                            if chunks:
                                per_d.append(np.vstack(chunks))
                            else:
                                per_d.append(root_anchors[d_idx : d_idx + 1])
                        digit_sweep_clouds.append(per_d)

            metadata: dict[str, Any] = {"source": "mjcf", "wrist_body_id": wrist_body}
            hand_spec = classify_hand_topology(
                digit_groups=digit_groups_list,
                root_anchors=root_anchors,
                sweep_samples=sweep_samples,
                digit_sweep_clouds=digit_sweep_clouds,
                joint_types=hand_joint_types,
                hand_joint_indices=tuple(int(m.jnt_qposadr[j]) for j in hand_joints),
                hand_actuator_indices=tuple(hand_acts),
                ctrl_bounds=ctrl_bounds,
                jaw_metadata=metadata,
            )

            if hand_joints and hand_spec.aperture_samples_m is not None:
                # Preserve alignment with HandSpec's closed-to-open sample order.
                if np.allclose(commands[0], hand_spec.open_ctrl):
                    qs, ctrls = qs[::-1].copy(), ctrls[::-1].copy()
                if not arm_chain and hand_spec.kind == "multi_finger":
                    # Stop at the first pinch. Further curl can carry a thumb
                    # past the fingers and increase the gap a second time.
                    gaps = hand_spec.aperture_samples_m
                    start = len(gaps) - 1 - int(np.argmin(gaps[::-1]))
                    if 0 < start < len(gaps) - 1:
                        fraction = np.linspace(start, len(gaps) - 1, len(gaps))
                        qs = np.linspace(qs[start], qs[-1], len(gaps))
                        ctrls = np.linspace(ctrls[start], ctrls[-1], len(gaps))
                        tcps = hand_spec.tcp_samples_local
                        hand_spec = replace(
                            hand_spec,
                            closed_ctrl=ctrls[0] if hand_acts else qs[0],
                            aperture_samples_m=np.interp(fraction, np.arange(len(gaps)), gaps),
                            tcp_samples_local=np.stack([
                                np.interp(fraction, np.arange(len(gaps)), v) for v in tcps.T
                            ], axis=1),
                        )
                metadata.update(hand_q_samples=qs, hand_ctrl_samples=ctrls)
            rest = m.key_qpos[0] if m.nkey else m.qpos0
            home_q = rest[[j.qpos_index for j in arm_specs]].copy()
            wrist_name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, wrist_body) or f"body_{wrist_body}"
            arm_name = name if len(groups) == 1 else f"{name}_{arm_idx}"
            morph = RobotMorphology(
                name=arm_name,
                base_pose=base_pose,
                arm_joints=tuple(arm_specs),
                hand=hand_spec,
                capsules=tuple(capsules),
                home_q=home_q,
                wrist_body_name=wrist_name,
                metadata=metadata,
            )
            if arm_chain:
                bodies = set(body_to_link) | hand_bodies
                morph = replace(morph, home_q=_mjcf_arm_home(m, morph, bodies, hand_bodies))
            morphologies.append(morph)

        if not morphologies:
            raise ValueError("no articulated arm found in MJCF model")
        return morphologies
