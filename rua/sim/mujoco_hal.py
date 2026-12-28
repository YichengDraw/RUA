"""Zero-privilege MuJoCo RobotHAL with procedural tabletop scenes and live disturbances.

Loads any MJCF robot XML or MjSpec, programmatically attaches tabletop objects,
mechanisms and assembly fixtures, renders realistic noisy RGB-D frames
in standard OpenCV conventions (+X right, +Y down, +Z forward), and supports
zero-privilege motor wiring scrambles, camera knocks, and live physics impulses.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from rua.hal.contract import (
    CameraFrame,
    RobotCapabilities,
    RobotObservation,
    _array,
)
from rua.sim.noise import DepthNoiseConfig, RealisticDepthNoise
from rua.types import normalize, rodrigues

_GL_TO_CV = np.diag([1.0, -1.0, -1.0])
_MANIPULATION_SCENES = (
    "articulated_drawer", "articulated_door", "articulated_valve",
    "mating_peg", "nonprehensile_push", "nonprehensile_tool",
    "nonprehensile_upright", "workshop",
)
_VALID_SCENE_TYPES = ("tabletop", "clutter", "shelf", "bin", "divider", *_MANIPULATION_SCENES)
_HANDLE_RGBA = (0.88, 0.30, 0.14, 1.0)
_PEG_RGBA = (0.90, 0.12, 0.09, 1.0)
_PEG_HALF_WIDTH = 0.014


def _yaw_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def gl_to_cv_extrinsics(pos: np.ndarray, xmat: np.ndarray) -> np.ndarray:
    """Convert MuJoCo OpenGL camera pose (pos, R_world_cam_gl) to OpenCV T_world_cam (4,4)."""
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    R_gl = np.asarray(xmat, dtype=np.float64).reshape(3, 3)
    R_cv = R_gl @ _GL_TO_CV
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_cv
    T[:3, 3] = p
    return T


def intrinsics_from_fovy(width: int, height: int, fovy_deg: float) -> np.ndarray:
    """Compute OpenCV pinhole intrinsics (3,3) from image size and vertical FOV in degrees."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Camera resolution must be positive, got ({width}, {height})")
    if not math.isfinite(fovy_deg) or not (0.0 < fovy_deg < 180.0):
        raise ValueError(f"fovy_deg must be in (0, 180), got {fovy_deg!r}")
    fy = 0.5 * float(height) / math.tan(math.radians(float(fovy_deg)) * 0.5)
    fx = fy
    cx = (float(width) - 1.0) * 0.5
    cy = (float(height) - 1.0) * 0.5
    return np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def lookat_xyaxes(
    cam_pos: Sequence[float],
    target: Sequence[float],
    up: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Compute MuJoCo camera xyaxes [x_gl(3), y_gl(3)] looking from cam_pos to target."""
    pos = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    tgt = np.asarray(target, dtype=np.float64).reshape(3)
    up_vec = normalize(np.asarray(up, dtype=np.float64).reshape(3))
    forward = normalize(tgt - pos)
    if abs(float(np.dot(forward, up_vec))) > 0.98:
        up_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(forward, up_vec))) > 0.98:
            up_vec = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    z_gl = -forward
    x_gl = normalize(np.cross(forward, up_vec))
    y_gl = normalize(np.cross(z_gl, x_gl))
    return np.concatenate([x_gl, y_gl])


def quat_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert scalar-first unit quaternion (w, x, y, z) to a (3,3) rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert a (3,3) SO(3) rotation matrix to scalar-first quaternion (w, x, y, z)."""
    M = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(M[0, 0] + M[1, 1] + M[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (M[2, 1] - M[1, 2]) / s
        y = (M[0, 2] - M[2, 0]) / s
        z = (M[1, 0] - M[0, 1]) / s
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        s = math.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2]) * 2.0
        w = (M[2, 1] - M[1, 2]) / s
        x = 0.25 * s
        y = (M[0, 1] + M[1, 0]) / s
        z = (M[0, 2] + M[2, 0]) / s
    elif M[1, 1] > M[2, 2]:
        s = math.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2]) * 2.0
        w = (M[0, 2] - M[2, 0]) / s
        x = (M[0, 1] + M[1, 0]) / s
        y = 0.25 * s
        z = (M[1, 2] + M[2, 1]) / s
    else:
        s = math.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1]) * 2.0
        w = (M[1, 0] - M[0, 1]) / s
        x = (M[0, 2] + M[2, 0]) / s
        y = (M[1, 2] + M[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-12)


def lookat_quat(
    cam_pos: Sequence[float],
    target: Sequence[float],
    up: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Compute scalar-first MuJoCo camera quaternion (w, x, y, z) looking at target."""
    xy = lookat_xyaxes(cam_pos, target, up=up)
    x_gl = xy[:3]
    y_gl = xy[3:]
    z_gl = np.cross(x_gl, y_gl)
    R_gl = np.column_stack([x_gl, y_gl, z_gl])
    return rotmat_to_quat(R_gl)


def apply_wiring_scramble(
    logical_cmd: np.ndarray,
    perm: np.ndarray,
    signs: np.ndarray,
    gains: np.ndarray,
) -> np.ndarray:
    """Route logical commands through a motor wiring permutation, sign flip, and gain."""
    u = np.asarray(logical_cmd, dtype=np.float64).reshape(-1)
    p = np.asarray(perm, dtype=np.int64).reshape(-1)
    s = np.asarray(signs, dtype=np.float64).reshape(-1)
    g = np.asarray(gains, dtype=np.float64).reshape(-1)
    if not (u.size == p.size == s.size == g.size):
        raise ValueError(
            f"Wiring length mismatch: cmd={u.size}, perm={p.size}, signs={s.size}, gains={g.size}"
        )
    out = np.zeros_like(u)
    for logical_idx, phys_idx in enumerate(p):
        out[int(phys_idx)] = u[logical_idx] * s[logical_idx] * g[logical_idx]
    return out


@dataclass
class _PendingImpulse:
    body_id: int
    body_name: str
    wrench: np.ndarray  # (6,) force + torque
    remaining_substeps: int


def _import_mujoco(render_backend: str | None = None) -> Any:
    if render_backend:
        os.environ.setdefault("MUJOCO_GL", render_backend)
    try:
        import mujoco  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "MuJoCoHAL requires the optional 'mujoco' package "
            "(install via `pip install rua-pick-place[mujoco]`)."
        ) from exc
    return mujoco


def _add_free_body(spec: Any, name: str, pos: Sequence[float]) -> Any:
    body = spec.worldbody.add_body(
        name=name,
        pos=[float(pos[0]), float(pos[1]), float(pos[2])],
    )
    body.add_freejoint(name=f"{name}_freejoint")
    return body


def _add_box_object(
    mujoco: Any,
    spec: Any,
    name: str,
    pos: Sequence[float],
    half_extents: Sequence[float],
    rgba: Sequence[float],
    mass: float = 0.14,
    *,
    yaw: float = 0.0,
) -> None:
    body = _add_free_body(spec, name, pos)
    if yaw:
        body.quat = _yaw_quat(yaw)
    body.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(map(float, half_extents)),
        rgba=list(map(float, rgba)),
        mass=float(mass),
        condim=4,
        friction=[0.95, 0.01, 0.002],
        solref=[0.004, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )


def _add_cylinder_object(
    mujoco: Any,
    spec: Any,
    name: str,
    pos: Sequence[float],
    radius: float,
    half_height: float,
    rgba: Sequence[float],
    mass: float = 0.12,
) -> None:
    body = _add_free_body(spec, name, pos)
    body.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[float(radius), float(half_height), 0.0],
        rgba=list(map(float, rgba)),
        mass=float(mass),
        condim=4,
        friction=[0.95, 0.01, 0.002],
        solref=[0.004, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )


def _add_capsule_object(
    mujoco: Any,
    spec: Any,
    name: str,
    pos: Sequence[float],
    radius: float,
    half_length: float,
    rgba: Sequence[float],
    mass: float = 0.10,
) -> None:
    body = _add_free_body(spec, name, pos)
    body.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[float(radius), float(half_length), 0.0],
        rgba=list(map(float, rgba)),
        mass=float(mass),
        condim=4,
        friction=[0.90, 0.01, 0.002],
        solref=[0.004, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )


def _add_sphere_object(
    mujoco: Any,
    spec: Any,
    name: str,
    pos: Sequence[float],
    radius: float,
    rgba: Sequence[float],
    mass: float = 0.09,
) -> None:
    body = _add_free_body(spec, name, pos)
    body.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[float(radius), 0.0, 0.0],
        rgba=list(map(float, rgba)),
        mass=float(mass),
        condim=4,
        friction=[0.95, 0.015, 0.003],
        solref=[0.004, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )


def _add_tall_bottle(
    mujoco: Any,
    spec: Any,
    name: str,
    pos: Sequence[float],
    *,
    body_radius: float = 0.028,
    body_height: float = 0.11,
    neck_radius: float = 0.014,
    neck_height: float = 0.045,
    rgba: Sequence[float] = (0.18, 0.52, 0.68, 1.0),
    cap_rgba: Sequence[float] = (0.85, 0.85, 0.88, 1.0),
    mass: float = 0.18,
) -> None:
    """Spawn a multi-geom tall bottle (base cylinder + narrow neck + cap)."""
    body = _add_free_body(spec, name, pos)
    body.add_geom(
        name=f"{name}_body",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, body_height * 0.5],
        size=[body_radius, body_height * 0.5, 0.0],
        rgba=list(map(float, rgba)),
        mass=mass * 0.78,
        condim=4,
        friction=[0.90, 0.01, 0.002],
        solref=[0.004, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )
    body.add_geom(
        name=f"{name}_neck",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, body_height + neck_height * 0.5],
        size=[neck_radius, neck_height * 0.5, 0.0],
        rgba=list(map(float, rgba)),
        mass=mass * 0.16,
        condim=4,
        friction=[0.90, 0.01, 0.002],
        solref=[0.004, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )
    body.add_geom(
        name=f"{name}_cap",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, body_height + neck_height + 0.007],
        size=[neck_radius * 1.08, 0.007, 0.0],
        rgba=list(map(float, cap_rgba)),
        mass=mass * 0.06,
        condim=4,
        friction=[0.90, 0.01, 0.002],
    )


def _add_hollow_cup(
    mujoco: Any,
    spec: Any,
    name: str,
    pos: Sequence[float],
    *,
    radius: float = 0.036,
    height: float = 0.085,
    wall_thickness: float = 0.005,
    n_segments: int = 12,
    with_handle: bool = True,
    rgba: Sequence[float] = (0.78, 0.36, 0.24, 1.0),
    mass: float = 0.14,
) -> None:
    """Spawn a true hollow cup/mug constructed from a floor disk and ring wall boxes."""
    body = _add_free_body(spec, name, pos)
    bottom_h = wall_thickness
    body.add_geom(
        name=f"{name}_bottom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, bottom_h * 0.5],
        size=[radius, bottom_h * 0.5, 0.0],
        rgba=list(map(float, rgba)),
        mass=mass * 0.35,
        condim=4,
        friction=[0.95, 0.01, 0.002],
        solref=[0.004, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )

    wall_h = max(height - bottom_h, 0.01)
    ring_r = radius - wall_thickness * 0.5
    seg_chord = 2.0 * radius * math.sin(math.pi / float(n_segments)) * 1.04
    seg_mass = (mass * (0.55 if with_handle else 0.65)) / float(n_segments)
    for k in range(n_segments):
        theta = 2.0 * math.pi * float(k) / float(n_segments)
        cx = ring_r * math.cos(theta)
        cy = ring_r * math.sin(theta)
        R_z = rodrigues(np.array([0.0, 0.0, 1.0]), theta)
        quat = rotmat_to_quat(R_z)
        body.add_geom(
            name=f"{name}_wall_{k:02d}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[cx, cy, bottom_h + wall_h * 0.5],
            quat=quat.tolist(),
            size=[wall_thickness * 0.5, seg_chord * 0.5, wall_h * 0.5],
            rgba=list(map(float, rgba)),
            mass=seg_mass,
            condim=4,
            friction=[0.95, 0.01, 0.002],
            solref=[0.004, 1.0],
            solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        )

    if with_handle:
        handle_r = 0.0045
        handle_out = 0.022
        z_low = bottom_h + wall_h * 0.26
        z_high = bottom_h + wall_h * 0.74
        for idx, z_val in enumerate((z_low, z_high)):
            body.add_geom(
                name=f"{name}_handle_strut_{idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[radius + handle_out * 0.5, 0.0, z_val],
                size=[handle_out * 0.5, handle_r, handle_r],
                rgba=list(map(float, rgba)),
                mass=mass * 0.03,
                condim=4,
                friction=[0.95, 0.01, 0.002],
            )
        body.add_geom(
            name=f"{name}_handle_bar",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[radius + handle_out, 0.0, 0.5 * (z_low + z_high)],
            size=[handle_r, handle_r, 0.5 * (z_high - z_low) + handle_r],
            rgba=list(map(float, rgba)),
            mass=mass * 0.04,
            condim=4,
            friction=[0.95, 0.01, 0.002],
        )


def _add_static_box(
    mujoco: Any,
    spec: Any,
    name: str,
    pos: Sequence[float],
    half_extents: Sequence[float],
    rgba: Sequence[float],
    *,
    collision: bool = True,
) -> None:
    kwargs: dict[str, Any] = {
        "name": name,
        "type": mujoco.mjtGeom.mjGEOM_BOX,
        "pos": list(map(float, pos)),
        "size": list(map(float, half_extents)),
        "rgba": list(map(float, rgba)),
        "friction": [0.85, 0.01, 0.002],
    }
    if not collision:
        kwargs["contype"] = 0
        kwargs["conaffinity"] = 0
    spec.worldbody.add_geom(**kwargs)


def _part_box(
    mj: Any, body: Any, name: str, pos: Sequence[float], size: Sequence[float],
    rgba: Sequence[float], *, density: float = 550.0,
) -> None:
    """One solid part of a compound body, in its local frame (box half-sizes)."""
    body.add_geom(
        name=name, type=mj.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=rgba,
        density=density, condim=4, friction=[1.0, 0.01, 0.002],
        solref=[0.004, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )


def _hinge(
    mj: Any, spec: Any, body: Any, limits_rad: tuple[float, float],
    damping: float, frictionloss: float,
) -> None:
    # The host robot's compiler controls angle units in MjSpec, including limits.
    limits = np.degrees(limits_rad) if spec.compiler.degree else limits_rad
    body.add_joint(
        name=f"{body.name}_hinge", type=mj.mjtJoint.mjJNT_HINGE,
        axis=[0, 0, 1], limited=True, range=limits,
        damping=damping, frictionloss=frictionloss,
    )


def _cabinet_handle(mj: Any, panel: Any, name: str, pos: Sequence[float], *, vertical: bool) -> None:
    """Offset the bar centre 45 mm from the panel, leaving space behind it for a finger."""
    handle = panel.add_body(name=name, pos=pos)
    half = [0.009, 0.009, 0.045] if vertical else [0.009, 0.050, 0.009]
    _part_box(mj, handle, f"{name}_bar", [0, 0, 0], half, _HANDLE_RGBA)
    for side in (-1, 1):
        mount = [0.027, 0, side * 0.039] if vertical else [0.027, side * 0.044, 0]
        _part_box(mj, handle, f"{name}_mount_{side}", mount,
                  [0.018, 0.006, 0.006], [0.22, 0.20, 0.17, 1])


def _add_cabinet(
    mj: Any, spec: Any, pos: Sequence[float], yaw: float, *,
    hinge_side: int | None = None, workshop: bool = False,
) -> None:
    """An open-front carcass with a hinged panel or a sliding open-top tray."""
    case = spec.worldbody.add_body(name="cabinet", pos=pos, quat=_yaw_quat(yaw))
    wood = [0.43, 0.29, 0.17, 1]
    panel = [0.61, 0.43, 0.27, 1]
    for side in (-1, 1):
        _part_box(mj, case, f"cabinet_side_{side}", [-0.005, side * 0.109, 0.12],
                  [0.075, 0.006, 0.12], wood)
    _part_box(mj, case, "cabinet_back", [0.064, 0, 0.12], [0.006, 0.103, 0.108], wood)
    _part_box(mj, case, "cabinet_roof", [-0.005, 0, 0.234], [0.075, 0.103, 0.006], wood)
    _part_box(mj, case, "cabinet_base", [-0.005, 0, 0.006], [0.075, 0.103, 0.006], wood)

    # The panel's back face is 4 mm in front of the frame. A hinge on its
    # outer edge keeps the full 200 mm panel clear throughout the outward arc.
    front_x = -0.096
    if hinge_side is not None:
        door = case.add_body(name="art_door", pos=[front_x, hinge_side * 0.10, 0.12])
        limits = (-1.55, 0.0) if hinge_side > 0 else (0.0, 1.55)
        _hinge(mj, spec, door, limits, damping=1.8, frictionloss=0.4)
        _part_box(mj, door, "door_panel", [0.006, -hinge_side * 0.10, 0],
                  [0.006, 0.10, 0.102], panel)
        handle_y = -hinge_side * math.sqrt(0.165**2 - 0.045**2)
        _cabinet_handle(mj, door, "handle_door", [-0.045, handle_y, 0], vertical=True)
        return

    drawer = case.add_body(name="art_drawer")
    drawer.add_joint(
        name="art_drawer_slide", type=mj.mjtJoint.mjJNT_SLIDE, axis=[-1, 0, 0],
        limited=True, range=[0, 0.22 if workshop else 0.24], damping=3.5, frictionloss=0.8,
    )
    floor_z = 0.070
    _part_box(mj, drawer, "drawer_front", [front_x + 0.006, 0, 0.14],
              [0.006, 0.10, 0.082], panel)
    _part_box(mj, drawer, "drawer_floor", [-0.016, 0, floor_z - 0.006],
              [0.068, 0.094, 0.006], panel)
    _part_box(mj, drawer, "drawer_back", [0.046, 0, floor_z + 0.03],
              [0.006, 0.094, 0.03], wood)
    for side in (-1, 1):
        _part_box(mj, drawer, f"drawer_side_{side}", [-0.022, side * 0.088, floor_z + 0.03],
                  [0.062, 0.006, 0.03], wood)
    _cabinet_handle(mj, drawer, "handle_drawer", [front_x - 0.045, 0, 0.11], vertical=False)

    if workshop:
        # A free joint belongs to the world. Only friction carries the peg.
        # Its top starts at 156 mm, below the roof underside at 228 mm.
        peg_pos = [pos[0] - 0.016 * math.cos(yaw), pos[1] - 0.016 * math.sin(yaw),
                   pos[2] + floor_z + 0.044]
        _add_box_object(mj, spec, "obj_peg_red", peg_pos,
                        [_PEG_HALF_WIDTH, _PEG_HALF_WIDTH, 0.042], _PEG_RGBA, 0.09, yaw=yaw)


def _add_valve(mj: Any, spec: Any, pos: Sequence[float], yaw: float) -> None:
    base = spec.worldbody.add_body(name="valve_pedestal", pos=pos)
    base.add_geom(name="pedestal", type=mj.mjtGeom.mjGEOM_CYLINDER, size=[0.048, 0.045, 0],
                  pos=[0, 0, 0.045], rgba=[0.15, 0.18, 0.21, 1])
    lever = base.add_body(name="art_valve", pos=[0, 0, 0.092], quat=_yaw_quat(yaw))
    _hinge(mj, spec, lever, (-1.8, 1.8), damping=1.2, frictionloss=0.3)
    _part_box(mj, lever, "valve_lever", [0.045, 0, 0.01],
              [0.055, 0.014, 0.01], [0.34, 0.39, 0.45, 1], density=2700)
    knob = lever.add_body(name="handle_valve", pos=[0.095, 0, 0.0475])
    knob.add_geom(name="handle_valve_knob", type=mj.mjtGeom.mjGEOM_CYLINDER,
                  size=[0.011, 0.0275, 0], rgba=_HANDLE_RGBA, mass=0.06, condim=4,
                  friction=[1, 0.01, 0.002], solref=[0.004, 1.0])


def _add_socket(
    mj: Any, spec: Any, pos: Sequence[float], yaw: float, clearance: float, depth: float,
) -> None:
    """Four flush, solid walls leave a square bore down to the dark 10 mm base."""
    block = spec.worldbody.add_body(name="socket_block", pos=pos, quat=_yaw_quat(yaw))
    inner = _PEG_HALF_WIDTH + clearance
    outer = max(0.045, inner + 0.015)
    _part_box(mj, block, "socket_floor", [0, 0, 0.005],
              [outer, outer, 0.005], [0.10, 0.13, 0.18, 1], density=2700)
    rim = [0.24, 0.30, 0.38, 1]
    half = (outer - inner) / 2
    z = 0.010 + depth / 2
    for side in (-1, 1):
        offset = side * (inner + half)
        _part_box(mj, block, f"socket_x_{side}", [offset, 0, z],
                  [half, outer, depth / 2], rim, density=2700)
        _part_box(mj, block, f"socket_y_{side}", [0, offset, z],
                  [inner, half, depth / 2], rim, density=2700)


def _attach_procedural_scene(
    mujoco: Any,
    spec: Any,
    *,
    scene_type: str,
    table_center_xy: tuple[float, float],
    table_top_z: float,
    table_size_xy: tuple[float, float],
    add_wrist_camera: bool,
    wrist_body_name: str | None,
    camera_width: int,
    camera_height: int,
    seed: int | None,
    mating_clearance_m: float = 0.0015,
) -> list[str]:
    """Attach workbench, obstacles, diverse 3D objects, and RGB-D cameras onto an MjSpec."""
    if scene_type not in _VALID_SCENE_TYPES:
        raise ValueError(
            f"Unsupported scene_type {scene_type!r}; expected one of {_VALID_SCENE_TYPES}"
        )

    rng = np.random.default_rng(seed)
    tx, ty = float(table_center_xy[0]), float(table_center_xy[1])
    sx, sy = float(table_size_xy[0]), float(table_size_xy[1])
    table_half_h = 0.025
    z0 = float(table_top_z)
    manipulation = scene_type in _MANIPULATION_SCENES
    if manipulation:
        spec.option.timestep = 0.002

    # Ensure sufficient offscreen framebuffer size for requested camera resolution.
    if hasattr(spec, "visual") and hasattr(spec.visual, "global_"):
        spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), int(camera_width))
        spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), int(camera_height))

    # Add a clean studio light if the bare robot MJCF defines no lights.
    if not getattr(spec, "lights", []):
        if manipulation:
            # Avoid a white specular patch over the work area in the overhead RGB.
            spec.visual.headlight.specular = [0.0] * 3
            spec.visual.headlight.diffuse = [0.54] * 3
        spec.worldbody.add_light(
            name="rua_studio_key",
            pos=[tx - 0.4, ty - 0.5, z0 + 1.8],
            dir=[0.25, 0.30, -1.0],
            diffuse=[0.66 if manipulation else 0.85] * 3,
            specular=[0.05 if manipulation else 0.2] * 3,
        )

    # Add tabletop workbench.
    _add_static_box(
        mujoco,
        spec,
        "rua_table_top",
        [tx, ty, z0 - table_half_h],
        [sx * 0.5, sy * 0.5, table_half_h],
        [0.64, 0.56, 0.46, 1.0],
    )

    spawned_objects: list[str] = []

    def _jitter(scale: float) -> tuple[float, float]:
        if seed is None or scale <= 0.0:
            return (0.0, 0.0)
        off = rng.uniform(-scale, scale, size=2)
        return (float(off[0]), float(off[1]))

    def _yaw(degrees: float) -> float:
        return math.radians(rng.uniform(-degrees, degrees)) if seed is not None else 0.0

    if scene_type == "tabletop":
        dx, dy = _jitter(0.02)
        _add_box_object(
            mujoco, spec, "obj_box_red",
            [tx - 0.10 + dx, ty - 0.14 + dy, z0 + 0.028],
            [0.026, 0.026, 0.028],
            [0.76, 0.24, 0.20, 1.0],
        )
        dx, dy = _jitter(0.02)
        _add_cylinder_object(
            mujoco, spec, "obj_cyl_green",
            [tx + 0.02 + dx, ty - 0.12 + dy, z0 + 0.042],
            0.025, 0.042,
            [0.22, 0.60, 0.34, 1.0],
        )
        dx, dy = _jitter(0.02)
        _add_tall_bottle(
            mujoco, spec, "obj_bottle_blue",
            [tx + 0.10 + dx, ty + 0.04 + dy, z0 + 0.001],
            rgba=(0.18, 0.48, 0.72, 1.0),
        )
        dx, dy = _jitter(0.02)
        _add_hollow_cup(
            mujoco, spec, "obj_mug_terracotta",
            [tx - 0.06 + dx, ty + 0.14 + dy, z0 + 0.001],
            with_handle=True,
            rgba=(0.80, 0.40, 0.24, 1.0),
        )
        spawned_objects.extend(
            ["obj_box_red", "obj_cyl_green", "obj_bottle_blue", "obj_mug_terracotta"]
        )
        # Visual-only target zone pad on tabletop.
        _add_static_box(
            mujoco,
            spec,
            "rua_target_zone",
            [tx + 0.08, ty + 0.20, z0 + 0.0005],
            [0.065, 0.065, 0.0005],
            [0.24, 0.56, 0.32, 0.45],
            collision=False,
        )

    elif scene_type == "clutter":
        placements = [
            ("obj_box_a", "box", (-0.11, -0.13)),
            ("obj_cyl_a", "cylinder", (-0.02, -0.09)),
            ("obj_bottle_a", "bottle", (0.09, -0.11)),
            ("obj_mug_a", "cup", (-0.08, 0.03)),
            ("obj_capsule_a", "capsule", (0.03, 0.02)),
            ("obj_sphere_a", "sphere", (0.11, 0.04)),
            ("obj_box_b", "box_small", (-0.01, 0.14)),
        ]
        for obj_name, kind, (ox, oy) in placements:
            dx, dy = _jitter(0.015)
            px, py = tx + ox + dx, ty + oy + dy
            if kind == "box":
                _add_box_object(
                    mujoco, spec, obj_name,
                    [px, py, z0 + 0.025], [0.024, 0.030, 0.025],
                    [0.74, 0.26, 0.22, 1.0],
                )
            elif kind == "box_small":
                _add_box_object(
                    mujoco, spec, obj_name,
                    [px, py, z0 + 0.020], [0.020, 0.020, 0.020],
                    [0.84, 0.68, 0.22, 1.0],
                )
            elif kind == "cylinder":
                _add_cylinder_object(
                    mujoco, spec, obj_name,
                    [px, py, z0 + 0.038], 0.022, 0.038,
                    [0.24, 0.58, 0.36, 1.0],
                )
            elif kind == "bottle":
                _add_tall_bottle(mujoco, spec, obj_name, [px, py, z0 + 0.001])
            elif kind == "cup":
                _add_hollow_cup(
                    mujoco, spec, obj_name, [px, py, z0 + 0.001], with_handle=True
                )
            elif kind == "capsule":
                _add_capsule_object(
                    mujoco, spec, obj_name,
                    [px, py, z0 + 0.045], 0.018, 0.026,
                    [0.54, 0.32, 0.66, 1.0],
                )
            elif kind == "sphere":
                _add_sphere_object(
                    mujoco, spec, obj_name,
                    [px, py, z0 + 0.026], 0.026,
                    [0.88, 0.48, 0.18, 1.0],
                )
            spawned_objects.append(obj_name)

    elif scene_type == "shelf":
        # Open-front 2-tier shelf facing -X (toward robot base).
        shelf_x = tx + 0.14
        shelf_w = 0.36
        shelf_d = 0.18
        wall_t = 0.014
        shelf_h = 0.34
        mid_z = z0 + 0.16
        shelf_rgba = [0.42, 0.35, 0.29, 1.0]
        # Left, right, back walls
        _add_static_box(
            mujoco, spec, "rua_shelf_left",
            [shelf_x, ty - shelf_w * 0.5, z0 + shelf_h * 0.5],
            [shelf_d * 0.5, wall_t * 0.5, shelf_h * 0.5], shelf_rgba,
        )
        _add_static_box(
            mujoco, spec, "rua_shelf_right",
            [shelf_x, ty + shelf_w * 0.5, z0 + shelf_h * 0.5],
            [shelf_d * 0.5, wall_t * 0.5, shelf_h * 0.5], shelf_rgba,
        )
        _add_static_box(
            mujoco, spec, "rua_shelf_back",
            [shelf_x + shelf_d * 0.5, ty, z0 + shelf_h * 0.5],
            [wall_t * 0.5, shelf_w * 0.5 + wall_t * 0.5, shelf_h * 0.5], shelf_rgba,
        )
        # Middle and top decks
        _add_static_box(
            mujoco, spec, "rua_shelf_mid",
            [shelf_x, ty, mid_z],
            [shelf_d * 0.5, shelf_w * 0.5, wall_t * 0.5], shelf_rgba,
        )
        _add_static_box(
            mujoco, spec, "rua_shelf_top",
            [shelf_x, ty, z0 + shelf_h],
            [shelf_d * 0.5, shelf_w * 0.5, wall_t * 0.5], shelf_rgba,
        )
        _add_box_object(
            mujoco, spec, "obj_shelf_box",
            [shelf_x - 0.01, ty - 0.07, z0 + 0.026], [0.025, 0.025, 0.026],
            [0.78, 0.25, 0.22, 1.0],
        )
        _add_hollow_cup(
            mujoco, spec, "obj_shelf_cup",
            [shelf_x - 0.01, ty + 0.06, mid_z + wall_t * 0.5 + 0.001],
            radius=0.032, height=0.075, with_handle=False,
            rgba=(0.24, 0.55, 0.72, 1.0),
        )
        _add_cylinder_object(
            mujoco, spec, "obj_table_cyl",
            [tx - 0.08, ty - 0.05, z0 + 0.038], 0.024, 0.038,
            [0.24, 0.62, 0.36, 1.0],
        )
        spawned_objects.extend(["obj_shelf_box", "obj_shelf_cup", "obj_table_cyl"])

    elif scene_type == "bin":
        bin_x, bin_y = tx, ty - 0.12
        bin_lx, bin_ly = 0.24, 0.22
        bin_h = 0.11
        wall_t = 0.012
        bin_rgba = [0.28, 0.34, 0.42, 1.0]
        _add_static_box(
            mujoco, spec, "rua_bin_front",
            [bin_x - bin_lx * 0.5, bin_y, z0 + bin_h * 0.5],
            [wall_t * 0.5, bin_ly * 0.5, bin_h * 0.5], bin_rgba,
        )
        _add_static_box(
            mujoco, spec, "rua_bin_back",
            [bin_x + bin_lx * 0.5, bin_y, z0 + bin_h * 0.5],
            [wall_t * 0.5, bin_ly * 0.5, bin_h * 0.5], bin_rgba,
        )
        _add_static_box(
            mujoco, spec, "rua_bin_left",
            [bin_x, bin_y - bin_ly * 0.5, z0 + bin_h * 0.5],
            [bin_lx * 0.5, wall_t * 0.5, bin_h * 0.5], bin_rgba,
        )
        _add_static_box(
            mujoco, spec, "rua_bin_right",
            [bin_x, bin_y + bin_ly * 0.5, z0 + bin_h * 0.5],
            [bin_lx * 0.5, wall_t * 0.5, bin_h * 0.5], bin_rgba,
        )
        _add_box_object(
            mujoco, spec, "obj_bin_box",
            [bin_x - 0.04, bin_y - 0.03, z0 + 0.025], [0.024, 0.024, 0.025],
            [0.82, 0.30, 0.22, 1.0],
        )
        _add_cylinder_object(
            mujoco, spec, "obj_bin_cyl",
            [bin_x + 0.04, bin_y + 0.03, z0 + 0.036], 0.022, 0.036,
            [0.24, 0.62, 0.38, 1.0],
        )
        _add_capsule_object(
            mujoco, spec, "obj_bin_capsule",
            [bin_x + 0.02, bin_y - 0.04, z0 + 0.042], 0.017, 0.024,
            [0.86, 0.64, 0.18, 1.0],
        )
        _add_hollow_cup(
            mujoco, spec, "obj_target_cup",
            [tx + 0.02, ty + 0.16, z0 + 0.001], with_handle=True,
        )
        spawned_objects.extend(
            ["obj_bin_box", "obj_bin_cyl", "obj_bin_capsule", "obj_target_cup"]
        )

    elif scene_type == "divider":
        div_h = 0.22
        _add_static_box(
            mujoco, spec, "rua_divider_wall",
            [tx, ty, z0 + div_h * 0.5],
            [sx * 0.42, 0.012, div_h * 0.5],
            [0.48, 0.44, 0.40, 1.0],
        )
        dx, dy = _jitter(0.018)
        _add_box_object(
            mujoco, spec, "obj_div_box",
            [tx - 0.04 + dx, ty - 0.14 + dy, z0 + 0.026], [0.025, 0.025, 0.026],
            [0.78, 0.25, 0.22, 1.0],
        )
        dx, dy = _jitter(0.018)
        _add_tall_bottle(
            mujoco, spec, "obj_div_bottle",
            [tx + 0.07 + dx, ty - 0.15 + dy, z0 + 0.001],
        )
        _add_static_box(
            mujoco, spec, "rua_divider_target",
            [tx, ty + 0.15, z0 + 0.0005],
            [0.07, 0.07, 0.0005],
            [0.22, 0.58, 0.34, 0.45],
            collision=False,
        )
        spawned_objects.extend(["obj_div_box", "obj_div_bottle"])

    elif scene_type in ("articulated_drawer", "articulated_door", "workshop"):
        workshop = scene_type == "workshop"
        dx, dy = _jitter(0.008 if workshop else 0.014)
        if scene_type == "articulated_door":
            hinge_side = 1 if (seed or 0) % 2 == 0 else -1
            _add_cabinet(mujoco, spec, [tx + 0.16 + dx, ty + dy, z0], _yaw(10),
                         hinge_side=hinge_side)
        else:
            # Keep the adjacent socket accessible even at full drawer travel.
            x, y = (0.17, -0.06) if workshop else (0.16, 0.0)
            _add_cabinet(mujoco, spec, [tx + x + dx, ty + y + dy, z0],
                         _yaw(8 if workshop else 14), workshop=workshop)
            if workshop:
                spawned_objects.append("obj_peg_red")

    elif scene_type == "articulated_valve":
        dx, dy = _jitter(0.02)
        _add_valve(mujoco, spec, [tx + 0.04 + dx, ty + dy, z0], _yaw(25))

    elif scene_type == "mating_peg":
        dx, dy = _jitter(0.02)
        _add_box_object(
            mujoco, spec, "obj_peg_red", [tx - 0.10 + dx, ty - 0.13 + dy, z0 + 0.046],
            [_PEG_HALF_WIDTH, _PEG_HALF_WIDTH, 0.046], _PEG_RGBA, mass=0.10,
        )
        spawned_objects.append("obj_peg_red")

    elif scene_type == "nonprehensile_push":
        dx, dy = _jitter(0.02)
        _add_box_object(
            mujoco, spec, "obj_slab_blue", [tx - 0.10 + dx, ty - 0.10 + dy, z0 + 0.024],
            [0.075, 0.055, 0.024], [0.12, 0.36, 0.85, 1], mass=0.32, yaw=_yaw(20),
        )
        spawned_objects.append("obj_slab_blue")

    elif scene_type == "nonprehensile_tool":
        dx, dy = _jitter(0.02)
        tool = _add_free_body(spec, "obj_tool_yellow", [tx - 0.08 + dx, ty - 0.12 + dy, z0 + 0.013])
        yellow = [0.98, 0.78, 0.08, 1]
        _part_box(mujoco, tool, "tool_shaft", [0, 0, 0], [0.105, 0.010, 0.010], yellow,
                  density=1200)
        _part_box(mujoco, tool, "tool_prong", [0.095, 0.0475, 0], [0.010, 0.0375, 0.010],
                  yellow, density=1200)
        dx, dy = _jitter(0.02)
        _add_box_object(
            mujoco, spec, "obj_puck_red", [tx + 0.22 + dx, ty + 0.06 + dy, z0 + 0.022],
            [0.026, 0.026, 0.022], _PEG_RGBA, mass=0.08,
        )
        spawned_objects.extend(["obj_tool_yellow", "obj_puck_red"])

    elif scene_type == "nonprehensile_upright":
        dx, dy = _jitter(0.02)
        _add_box_object(
            mujoco, spec, "obj_peg_green", [tx - 0.02 + dx, ty + dy, z0 + 0.016],
            [0.065, 0.016, 0.016], [0.14, 0.76, 0.26, 1], mass=0.10, yaw=_yaw(40),
        )
        spawned_objects.append("obj_peg_green")

    if scene_type in ("mating_peg", "workshop"):
        dx, dy = _jitter(0.022)
        x, y, gap, depth = ((-0.04, 0.17, 0.0016, 0.044) if scene_type == "workshop"
                            else (0.04, 0.13, mating_clearance_m, 0.045))
        _add_socket(mujoco, spec, [tx + x + dx, ty + y + dy, z0], _yaw(12), gap, depth)

    if scene_type in ("nonprehensile_push", "nonprehensile_tool"):
        if scene_type == "nonprehensile_push":
            x, y, w, h = 0.08, 0.12, 0.085, 0.065
        else:
            x, y, w, h = 0.02, 0.06, 0.045, 0.045
        _add_static_box(mujoco, spec, "rua_target_zone", [tx + x, ty + y, z0 + 0.0005],
                        [w, h, 0.0005], [0.14, 0.80, 0.25, 0.60], collision=False)

    # Attach fixed overhead and oblique side cameras if not already present.
    existing_cams = {cam.name for cam in getattr(spec, "cameras", [])}
    # The overhead view sees down the socket. View the cabinet from its open
    # (-X) side so the roof never hides the bar or the extended tray.
    if "overhead" not in existing_cams:
        overhead_pos = [tx, ty, z0 + (0.76 if manipulation else 0.95)]
        spec.worldbody.add_camera(
            name="overhead",
            pos=overhead_pos,
            quat=lookat_quat(overhead_pos, [tx, ty, z0 + 0.05]).tolist(),
            fovy=52.0,
        )
    if "side" not in existing_cams:
        side_pos = ([tx - 0.32, ty - 0.39, z0 + 0.685] if manipulation
                    else [tx + 0.62, ty - 0.52, z0 + 0.58])
        aim = [tx, ty, z0 + (0.065 if manipulation else 0.10)]
        spec.worldbody.add_camera(
            name="side",
            pos=side_pos,
            quat=lookat_quat(side_pos, aim).tolist(),
            fovy=50.0,
        )

    if add_wrist_camera and "wrist" not in existing_cams:
        if wrist_body_name is not None:
            target_body = next((b for b in spec.bodies if b.name == wrist_body_name), None)
            if target_body is None:
                raise ValueError(f"Unknown wrist body {wrist_body_name!r}")
        else:
            # The wrist is the last shared ancestor before the digits branch.
            from rua.morphology.analyzer import _mjcf_partitions

            bare = spec.compile()
            routes = _mjcf_partitions(bare)
            target_body = list(spec.bodies)[routes[0][2]] if routes else None
        if target_body is not None:
            target_body.add_camera(
                name="wrist",
                pos=[0.0, 0.0, 0.05],
                quat=[1.0, 0.0, 0.0, 0.0],
                fovy=60.0,
            )

    return spawned_objects


def _aperture(q: np.ndarray, samples: np.ndarray, gaps: np.ndarray) -> float:
    """Interpolate measured pad separation along the nearest encoder sweep segment."""
    edges = np.diff(samples, axis=0)
    residual = q - samples[:-1]
    u = np.clip(np.sum(edges * residual, axis=1) /
                np.maximum(np.sum(edges * edges, axis=1), 1e-18), 0.0, 1.0)
    i = int(np.argmin(np.sum((residual - u[:, None] * edges) ** 2, axis=1)))
    return float(gaps[i] + u[i] * (gaps[i + 1] - gaps[i]))


def _stiffen_gripper_tendons(model: Any, cables: np.ndarray, gripper_ids: Sequence[int]) -> None:
    """Raise weak position springs without changing the target stroke or force limits."""
    for a in cables:
        if a not in gripper_ids or not model.actuator_forcelimited[a]:
            continue
        bias = model.actuator_biasprm[a]
        if bias[1] >= 0:
            continue
        lo, hi = model.actuator_ctrlrange[a]
        stroke = abs(model.actuator_gainprm[a, 0] / bias[1]) * (hi - lo)
        spring_force = abs(bias[1]) * stroke
        rated_force = min(abs(model.actuator_forcerange[a]))
        if 0 < spring_force < 0.25 * rated_force:
            scale = min(20.0, 0.60 * rated_force / spring_force)
            model.actuator_gainprm[a, 0] *= scale
            bias[1:3] *= scale


class MuJoCoHAL:
    """Zero-privilege MuJoCo RobotHAL with realistic RGB-D noise and live disturbances.

    For mating_peg, mating_clearance_m is the gap on each side of an aligned peg.
    The workshop socket has its own fixed 1.6 mm gap.
    """

    def __init__(
        self,
        model_source: str | Path | Any,
        *,
        scene_type: str | None = "tabletop",
        attach_scene: bool = True,
        table_center_xy: tuple[float, float] | None = None,
        table_top_z: float | None = None,
        table_size_xy: tuple[float, float] = (0.55, 0.70),
        mating_clearance_m: float = 0.0015,
        camera_names: Sequence[str] | None = None,
        camera_width: int = 320,
        camera_height: int = 240,
        add_wrist_camera: bool = False,
        wrist_body_name: str | None = None,
        render_backend: str | None = None,
        render_every_step: bool = False,
        control_hz: float = 20.0,
        noise: RealisticDepthNoise | DepthNoiseConfig | str = "realsense_d435",
        expose_extrinsics: bool = True,
        max_depth_m: float = 5.0,
        robot_joint_names: Sequence[str] | None = None,
        gripper_joint_names: Sequence[str] | None = None,
        gripper_actuator_indices: Sequence[int] | None = None,
        wiring_perm: Sequence[int] | None = None,
        wiring_signs: Sequence[float] | None = None,
        wiring_gain: Sequence[float] | None = None,
        home_q: Sequence[float] | None = None,
        seed: int | None = None,
    ) -> None:
        if control_hz <= 0.0 or not math.isfinite(control_hz):
            raise ValueError(f"control_hz must be positive, got {control_hz!r}")
        if camera_width <= 0 or camera_height <= 0:
            raise ValueError("camera_width and camera_height must be positive")
        if not math.isfinite(mating_clearance_m) or mating_clearance_m < 0:
            raise ValueError("mating_clearance_m must be finite and nonnegative")
        if scene_type is not None and scene_type not in _VALID_SCENE_TYPES:
            raise ValueError(
                f"scene_type must be one of {_VALID_SCENE_TYPES} or None, got {scene_type!r}"
            )

        self._model_source = model_source
        self._scene_type = scene_type
        self._attach_scene = bool(attach_scene and scene_type is not None)
        self._manipulation_scene = self._attach_scene and scene_type in _MANIPULATION_SCENES
        self._scene_seed = seed
        self._table_center_xy = table_center_xy
        self._table_top_z = table_top_z
        self._table_size_xy = (float(table_size_xy[0]), float(table_size_xy[1]))
        self._mating_clearance_m = float(mating_clearance_m)
        self._requested_cameras = tuple(camera_names) if camera_names is not None else None
        self._camera_width = int(camera_width)
        self._camera_height = int(camera_height)
        self._add_wrist_camera = bool(add_wrist_camera)
        self._wrist_body_name = wrist_body_name
        self._render_backend = render_backend
        self._render_every_step = bool(render_every_step)
        self._control_hz = float(control_hz)
        self._expose_extrinsics = bool(expose_extrinsics)
        self._max_depth_m = float(max_depth_m)
        self._robot_joint_names = (
            tuple(robot_joint_names) if robot_joint_names is not None else None
        )
        self._gripper_joint_names = (
            tuple(gripper_joint_names) if gripper_joint_names is not None else None
        )
        self._explicit_gripper_actuators = (
            tuple(int(i) for i in gripper_actuator_indices)
            if gripper_actuator_indices is not None
            else None
        )
        self._home_q_cfg = (
            np.asarray(home_q, dtype=np.float64).reshape(-1)
            if home_q is not None
            else None
        )

        if isinstance(noise, RealisticDepthNoise):
            self._noise = noise
        else:
            self._noise = RealisticDepthNoise(noise, seed=seed)

        self._lock = Lock()
        self._closed = False
        self._rng = np.random.default_rng(seed)

        self._mj: Any = None
        self._model: Any = None
        self._data: Any = None
        self._renderer: Any = None

        self._robot_joint_ids: list[int] = []
        self._robot_qpos_adr: np.ndarray = np.zeros(0, dtype=np.int64)
        self._robot_dof_adr: np.ndarray = np.zeros(0, dtype=np.int64)
        self._gripper_joint_local_idx: list[int] = []
        self._gripper_actuator_ids: list[int] = []
        self._tracked_object_body_ids: dict[str, int] = {}

        self._camera_ids: list[tuple[str, int]] = []
        self._initial_frames: tuple[CameraFrame, ...] | None = None
        self._orig_cam_pos: dict[int, np.ndarray] = {}
        self._orig_cam_quat: dict[int, np.ndarray] = {}
        self._reported_extrinsics: dict[str, np.ndarray] = {}
        self._bumped_cameras: set[str] = set()

        self._wiring_perm = np.zeros(0, dtype=np.int64)
        self._wiring_signs = np.zeros(0, dtype=np.float64)
        self._wiring_gain = np.zeros(0, dtype=np.float64)
        self._ctrl_target = np.zeros(0, dtype=np.float64)

        self._drop_remaining_steps: int = 0
        self._drop_open_ctrl: float | None = None
        self._pending_impulses: list[_PendingImpulse] = []
        self._disturbance_log: list[dict[str, Any]] = []

        self._step_count: int = 0
        self._last_step_max_contact_force_n: float = 0.0
        self._last_step_max_penetration_m: float = 0.0
        self._episode_max_contact_force_n: float = 0.0
        self._episode_max_penetration_m: float = 0.0

        self._compile_model(seed=seed)
        self._configure_wiring(wiring_perm, wiring_signs, wiring_gain)
        self.reset(seed=seed)

    def _compile_model(self, *, seed: int | None) -> None:
        mj = _import_mujoco(self._render_backend)
        self._mj = mj

        src = self._model_source
        spec: Any = None
        precompiled_model: Any = None
        if isinstance(src, (str, Path)):
            src_str = str(src)
            if "<mujoco" in src_str:
                spec = mj.MjSpec.from_string(src_str)
            else:
                spec = mj.MjSpec.from_file(src_str)
        elif hasattr(src, "compile") and hasattr(src, "worldbody"):
            # Preserve the robot-only source for a later seeded layout change.
            spec = src.copy() if self._manipulation_scene else src
        elif hasattr(src, "njnt") and hasattr(src, "nq") and not self._attach_scene:
            precompiled_model = src
        else:
            raise TypeError(
                "model_source must be an MJCF file path, XML string, or mujoco.MjSpec"
            )

        if self._table_top_z is None or self._table_center_xy is None:
            mount = np.zeros(3)
            if spec is not None:
                first = next(
                    (b for b in spec.bodies if any(int(j.type) in
                     (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE) for j in b.joints)),
                    None,
                )
                b = first.parent if first is not None else None
                while b is not None and b is not spec.worldbody:
                    mount = b.pos + quat_to_rotmat(b.quat) @ mount
                    b = b.parent
            elif precompiled_model is not None:
                m = precompiled_model
                joints = np.flatnonzero(np.isin(
                    m.jnt_type, [mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE]
                ))
                if joints.size:
                    b = int(m.body_parentid[m.jnt_bodyid[joints[0]]])
                    while b:
                        mount = m.body_pos[b] + quat_to_rotmat(m.body_quat[b]) @ mount
                        b = int(m.body_parentid[b])
            if self._table_top_z is None:
                self._table_top_z = float(mount[2])
            if self._table_center_xy is None:
                self._table_center_xy = (float(mount[0] + 0.52), float(mount[1]))

        spawned_names: list[str] = []
        scene_joint_start = 0
        if precompiled_model is not None:
            model = precompiled_model
        else:
            if self._attach_scene and self._scene_type is not None:
                scene_joint_start = len(spec.joints)
                spawned_names = _attach_procedural_scene(
                    mj,
                    spec,
                    scene_type=self._scene_type,
                    table_center_xy=self._table_center_xy,
                    table_top_z=self._table_top_z,
                    table_size_xy=self._table_size_xy,
                    mating_clearance_m=self._mating_clearance_m,
                    add_wrist_camera=self._add_wrist_camera,
                    wrist_body_name=self._wrist_body_name,
                    camera_width=self._camera_width,
                    camera_height=self._camera_height,
                    seed=seed,
                )
            else:
                if hasattr(spec, "visual") and hasattr(spec.visual, "global_"):
                    spec.visual.global_.offwidth = max(
                        int(spec.visual.global_.offwidth), self._camera_width
                    )
                    spec.visual.global_.offheight = max(
                        int(spec.visual.global_.offheight), self._camera_height
                    )
            model = spec.compile()

        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

        data = mj.MjData(model)
        mj.mj_forward(model, data)
        self._model = model
        self._data = data
        # Older compilers pad existing keyframes with zero translations for
        # appended free bodies. Only our newly attached props lack authored keys.
        if model.nkey:
            for name in spawned_names:
                body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
                if body >= 0 and model.body_jntnum[body]:
                    joint = model.body_jntadr[body]
                    if int(model.jnt_type[joint]) == mj.mjtJoint.mjJNT_FREE:
                        start = model.jnt_qposadr[joint]
                        model.key_qpos[:, start : start + 7] = model.qpos0[start : start + 7]

        # A drawer or hinge is a passive scene joint. It must never be wired
        # to an encoder, counted as an arm or moved by the reset pose search.
        self._articulation_joint_ids = {
            j: model.joint(j).name for j in range(scene_joint_start, model.njnt)
            if model.joint(j).name.startswith("art_")
            and int(model.jnt_type[j]) in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE)
        }
        self._robot_joint_ids = []
        if self._robot_joint_names is not None:
            for jname in self._robot_joint_names:
                jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, jname)
                if jid < 0:
                    raise ValueError(f"Unknown robot joint {jname!r}")
                if jid in self._articulation_joint_ids:
                    raise ValueError(f"Scene joint {jname!r} is not a robot joint")
                self._robot_joint_ids.append(int(jid))
        else:
            for jid in range(model.njnt):
                if jid in self._articulation_joint_ids:
                    continue
                jtype = int(model.jnt_type[jid])
                if jtype in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE):
                    self._robot_joint_ids.append(int(jid))

        if not self._robot_joint_ids:
            raise ValueError("Model contains no 1-DoF robot joints")

        self._robot_qpos_adr = np.array(
            [int(model.jnt_qposadr[jid]) for jid in self._robot_joint_ids],
            dtype=np.int64,
        )
        self._robot_dof_adr = np.array(
            [int(model.jnt_dofadr[jid]) for jid in self._robot_joint_ids],
            dtype=np.int64,
        )

        from rua.morphology.analyzer import (
            MorphologyAnalyzer,
            _mjcf_hand_actuators,
            _mjcf_partitions,
        )

        routes = _mjcf_partitions(model)
        robot_routes = [i for i, (arm, digits, _) in enumerate(routes)
                        if self._articulation_joint_ids.keys().isdisjoint(arm + digits)]
        self._wrist_ids = [routes[i][2] for i in robot_routes if routes[i][0]]
        hand_ids = {j for i in robot_routes for j in routes[i][1]}
        if self._gripper_joint_names is not None:
            hand_ids = {int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name))
                        for name in self._gripper_joint_names}
            if -1 in hand_ids:
                raise ValueError("Unknown gripper joint")
            if hand_ids.intersection(self._articulation_joint_ids):
                raise ValueError("Scene joints cannot be gripper joints")
        self._gripper_joint_local_idx = [
            i for i, j in enumerate(self._robot_joint_ids) if j in hand_ids
        ]
        self._arm_joint_indices = tuple(
            i for i, j in enumerate(self._robot_joint_ids) if j not in hand_ids
        )
        self._gripper_actuator_ids = (
            list(self._explicit_gripper_actuators)
            if self._explicit_gripper_actuators is not None
            else _mjcf_hand_actuators(model, list(hand_ids))
        )
        self._hands = []
        self._jaw_geoms = []
        self._morphologies = []
        if any(routes[i][1] for i in robot_routes):
            morphologies = MorphologyAnalyzer.from_mjcf(model)
            self._morphologies = [morphologies[i] for i in robot_routes]
            for robot in self._morphologies:
                hand = robot.hand
                ids = list(hand.hand_joint_indices)
                if ("hand_q_samples" in robot.metadata and
                        set(ids) <= set(self._robot_qpos_adr[self._gripper_joint_local_idx])):
                    self._hands.append((ids, robot.metadata["hand_q_samples"],
                                        hand.aperture_samples_m))
                    patches = robot.metadata.get("jaw_patches")
                    self._jaw_geoms.append(tuple(g for _, g in patches) if patches else None)

        # Track free objects and rigidly attached handle frames for external audit.
        self._tracked_object_body_ids = {}
        for jid in range(model.njnt):
            if int(model.jnt_type[jid]) == mj.mjtJoint.mjJNT_FREE:
                bid = int(model.jnt_bodyid[jid])
                bname = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
                self._tracked_object_body_ids[bname] = bid
        for bid in range(1, model.nbody):
            bname = model.body(bid).name
            if bname.startswith(("handle_", "obj_")):
                self._tracked_object_body_ids[bname] = bid

        # Discover cameras and cache original poses for clean reset & bump_camera().
        self._camera_ids = []
        if self._requested_cameras is not None:
            for cname in self._requested_cameras:
                cid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, cname)
                if cid < 0:
                    raise ValueError(f"Unknown MuJoCo camera {cname!r}")
                self._camera_ids.append((cname, int(cid)))
        elif self._attach_scene and self._scene_type is not None:
            preferred = ["overhead", "side"]
            if self._add_wrist_camera:
                preferred.append("wrist")
            for cname in preferred:
                cid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, cname)
                if cid >= 0:
                    self._camera_ids.append((cname, int(cid)))
            if not self._camera_ids:
                for cid in range(model.ncam):
                    cname = mj.mj_id2name(model, mj.mjtObj.mjOBJ_CAMERA, cid) or f"cam_{cid}"
                    self._camera_ids.append((cname, int(cid)))
        else:
            for cid in range(model.ncam):
                cname = mj.mj_id2name(model, mj.mjtObj.mjOBJ_CAMERA, cid) or f"cam_{cid}"
                self._camera_ids.append((cname, int(cid)))

        # Tune the compiled model before caching the drive gains and biases.
        self._cables = np.flatnonzero(model.actuator_trntype == mj.mjtTrn.mjTRN_TENDON)
        _stiffen_gripper_tendons(model, self._cables, self._gripper_actuator_ids)
        self._prepare_drives()
        self._auto_home_q = None
        if self._home_q_cfg is None:
            self._auto_home_q = self._neutral_posture()
        elif self._home_q_cfg.size != len(self._robot_joint_ids):
            raise ValueError("home_q must match the selected robot joints")

        home = self._home_q_cfg if self._home_q_cfg is not None else self._auto_home_q
        self._position_reference = home.copy()
        self._drive_reference = self._joint_targets(home)
        q_open = data.qpos.copy()
        q_open[self._robot_qpos_adr] = home
        for adrs, samples, _ in self._hands:
            q_open[adrs] = samples[-1]
        self._open_target = self._joint_targets(q_open[self._robot_qpos_adr])

        if self._camera_ids:
            self._renderer = mj.Renderer(
                model, height=self._camera_height, width=self._camera_width
            )
        self._orig_cam_pos = {
            cid: model.cam_pos[cid].copy() for _, cid in self._camera_ids
        }
        self._orig_cam_quat = {
            cid: model.cam_quat[cid].copy() for _, cid in self._camera_ids
        }
        self._bumped_cameras.clear()
        self._refresh_reported_extrinsics()

        dof = len(self._robot_joint_ids)
        gripper_idx = (
            self._gripper_joint_local_idx[0]
            if len(self._gripper_joint_local_idx) == 1
            else None
        )
        self.capabilities = RobotCapabilities(
            dof=dof,
            arms=max(1, len(self._wrist_ids)),
            action_modes=("joint_pos", "joint_delta"),
            has_depth=bool(self._camera_ids),
            has_effort=True,
            has_tactile=False,
            live_physics=True,
            gripper_width_index=gripper_idx,
        )

    @property
    def arm_joint_indices(self) -> tuple[int, ...]:
        """Arm coordinates in encoder order. Passive and driven fingers are excluded."""
        return self._arm_joint_indices

    @property
    def joint_position_reference(self) -> np.ndarray:
        """Encoder readings at reset, the zero for signed position commands."""
        return self._position_reference.copy()

    def _prepare_drives(self) -> None:
        """Resolve transmissions once. A direct drive target is always a joint position."""
        m, mj = self._model, self._mj
        local = {j: i for i, j in enumerate(self._robot_joint_ids)}
        self._drive_joint = np.full(m.nu, -1, dtype=int)
        self._drive_local = np.full(m.nu, -1, dtype=int)
        for a in range(m.nu):
            if int(m.actuator_trntype[a]) in (
                mj.mjtTrn.mjTRN_JOINT, mj.mjtTrn.mjTRN_JOINTINPARENT
            ):
                j = int(m.actuator_trnid[a, 0])
                if j in local:
                    self._drive_joint[a], self._drive_local[a] = j, local[j]
        self._direct = np.flatnonzero(self._drive_local >= 0)
        self._cable_data = mj.MjData(m) if self._cables.size else None

        self._gear = m.actuator_gear[:, 0]
        self._gain = m.actuator_gainprm[:, 0]
        self._bias = m.actuator_biasprm[:, :3].copy()
        self._bias[m.actuator_biastype == mj.mjtBias.mjBIAS_NONE] = 0.0
        self._motor_cables = self._cables[self._bias[self._cables, 1] == 0.]
        if self._motor_cables.size:
            a = self._motor_cables
            inv_mass = m.tendon_invweight0[m.actuator_trnid[a, 0]] * self._gear[a]**2
            self._cable_mass = 1. / np.maximum(inv_mass, 1e-12)
        if np.any(self._gain[self._cables] == 0.):
            raise ValueError("Tendon drives require nonzero gain")
        self._lo, self._hi = m.actuator_ctrlrange.T.copy()
        unlimited = ~m.actuator_ctrllimited.astype(bool)
        self._lo[unlimited], self._hi[unlimited] = -np.inf, np.inf
        self._target_lo, self._target_hi = self._lo.copy(), self._hi.copy()
        self._target_lo[self._motor_cables] = -np.inf
        self._target_hi[self._motor_cables] = np.inf
        for a in self._direct:
            j = self._drive_joint[a]
            self._target_lo[a], self._target_hi[a] = (
                m.jnt_range[j] if m.jnt_limited[j] else (-np.inf, np.inf)
            )

        hand = np.isin(np.arange(m.nu), self._gripper_actuator_ids)
        # Arm servos and torque-driven fingers use the same joint-space controller.
        self._servo = np.flatnonzero((self._drive_local >= 0) &
                                     (~hand | (self._bias[:, 1] >= 0)))
        self._arm_act = np.flatnonzero((self._drive_local >= 0) & ~hand)
        self._finger_servo = np.flatnonzero((self._drive_local >= 0) & hand &
                                            (self._bias[:, 1] < 0))
        js = self._drive_joint[self._servo]
        self._servo_q = m.jnt_qposadr[js]
        self._servo_v = m.jnt_dofadr[js]
        self._acc = np.zeros(m.nv)
        self._inertia_force = np.zeros(m.nv)
        self._wn = np.minimum(np.where(hand[self._servo], 65., 48.), 0.32 / m.opt.timestep)
        self._servo_scale = self._gear[self._servo] * self._gain[self._servo]
        if np.any(abs(self._servo_scale) < 1e-12):
            raise ValueError("Direct joint drives require nonzero gear and gain")

        # Bound the sampled stiffness of underdamped lightweight fingers. A
        # setpoint step must not demand a complete stroke in one physics step.
        a = self._finger_servo
        j = self._drive_joint[a]
        self._finger_q = m.jnt_qposadr[j]
        self._finger_v = m.jnt_dofadr[j]
        stiffness = -self._bias[a, 1] * self._gear[a] ** 2
        mass = 1. / np.maximum(m.dof_invweight0[self._finger_v], 1e-12)
        native = m.dof_damping[self._finger_v] - self._bias[a, 2] * self._gear[a] ** 2
        dt = float(m.opt.timestep)
        # A spring coupled to an unactuated joint introduces an additional
        # oscillatory mode. Bound its stiffness and proportional clamping torque
        # while compensating passive spring load so elastic tendons grip cleanly
        # without inverting passive inner links.
        elastic: dict[int, float] = {}
        for t in np.flatnonzero(m.tendon_stiffness > 0):
            k_t = float(m.tendon_stiffness[t])
            start = m.tendon_adr[t]
            for w in range(start, start + m.tendon_num[t]):
                if int(m.wrap_type[w]) == mj.mjtWrap.mjWRAP_JOINT:
                    jid = int(m.wrap_objid[w])
                    elastic[jid] = max(elastic.get(jid, 0.0), k_t)
        wn = np.where(np.isin(j, list(elastic)), min(130.0, 0.45 / dt), 0.5 / dt)
        kp = np.minimum(stiffness, mass * wn**2 + native / dt)
        self._finger_kp = kp
        self._finger_reduced = kp < stiffness - 1e-6
        self._finger_tau_limit = np.array(
            [
                (2.25 * elastic[int(jj)])
                if (int(jj) in elastic and not m.actuator_forcelimited[aa])
                else np.inf
                for aa, jj in zip(a, j)
            ],
            dtype=np.float64,
        )
        self._finger_damping = np.maximum(
            0., np.minimum(1.7 * np.sqrt(mass * kp), 0.45 * mass / dt) - native
        )
        # Saturating an implicit damper removes its stabilizing derivative.
        # Bound the requested actuator force before the simulator clips it.
        self._damped = np.flatnonzero((self._drive_local >= 0) &
                                      (self._bias[:, 2] < 0) & m.actuator_forcelimited)
        self._damped_q = m.jnt_qposadr[self._drive_joint[self._damped]]
        self._damped_v = m.jnt_dofadr[self._drive_joint[self._damped]]
        self._implicit = np.zeros(len(self._servo))
        if int(m.opt.integrator) in (mj.mjtIntegrator.mjINT_IMPLICIT,
                                    mj.mjtIntegrator.mjINT_IMPLICITFAST):
            self._implicit = dt * (m.dof_damping[self._servo_v]
                                   - self._bias[self._servo, 2] * self._gear[self._servo]**2)

    def _neutral_posture(self) -> np.ndarray:
        """Test the authored pose first, then search only when it is obstructed."""
        mj, m, d = self._mj, self._model, self._data
        if m.nkey:
            mj.mj_resetDataKeyframe(m, d, 0)
        else:
            mj.mj_resetData(m, d)
        ids = np.asarray(self._robot_joint_ids)
        loc = np.asarray(self._arm_joint_indices, dtype=int)
        joints = ids[loc]
        qa = self._robot_qpos_adr[loc]
        robot_bodies = set(m.jnt_bodyid[ids])
        for b in range(1, m.nbody):
            if m.body_parentid[b] in robot_bodies:
                robot_bodies.add(b)
        geom_is_robot = np.isin(m.geom_bodyid, list(robot_bodies))

        pads = [g for pair in self._jaw_geoms if pair for g in pair]

        def measure() -> tuple[float, float]:
            mj.mj_forward(m, d)
            depth = max((-float(c.dist) for c in d.contact
                         if geom_is_robot[c.geom1] or geom_is_robot[c.geom2]), default=0.)
            height = (float(d.xpos[self._wrist_ids, 2].min()) - self._table_top_z
                      if self._wrist_ids else np.inf)
            if pads and len(qa):
                height = min(height, float(d.geom_xpos[pads, 2].min()) - self._table_top_z)
            return max(0., depth), height

        depth, height = measure()
        limited = m.jnt_limited[joints].astype(bool)
        lo, hi = m.jnt_range[joints].T.copy()
        lo[~limited], hi[~limited] = -np.pi, np.pi
        invalid = np.any((d.qpos[qa] < lo) | (d.qpos[qa] > hi))
        search = depth > 1e-8 or height < 0.12 or invalid
        if m.nkey and not search:
            return d.qpos[self._robot_qpos_adr].copy()

        original = d.qpos.copy()
        for adrs, samples, _ in self._hands:
            d.qpos[adrs] = samples[-1]
        depth, height = measure()
        if depth > 1e-8 and not search and not len(qa):
            return original[self._robot_qpos_adr].copy()
        if depth > 1e-8 and self._gripper_joint_local_idx:
            self._clear_linkages(ids[self._gripper_joint_local_idx])
            depth, height = measure()
        if len(qa) and (depth > 1e-8 or height < 0.12 or invalid or (search and not m.nkey)):
            mid = (lo + hi) * 0.5
            spread = np.minimum((hi - lo) * 0.42, 2.6)
            rng = np.random.default_rng(47)
            candidates = [mid, np.clip(d.qpos[qa], mid - spread, mid + spread)]
            candidates.extend(r.home_q for r in self._morphologies if r.dof == len(qa))
            candidates.extend(mid + spread * rng.uniform(-1., 1., (96, len(qa))))
            best_score, best_q = None, None
            for q in candidates:
                d.qpos[qa] = np.clip(q, lo, hi)
                depth, height = measure()
                xy = d.xpos[self._wrist_ids, :2] - self._table_center_xy
                # Prefer a raised wrist close to the work area, with room at the stops.
                reach = np.linalg.norm(xy) + 0.45 * abs(height - 0.45)
                margin = np.min(np.minimum(hi - d.qpos[qa], d.qpos[qa] - lo))
                score = (depth > 1e-8, max(0., depth - 1e-8), max(0., 0.12 - height),
                         max(0., 0.1 - margin), reach)
                if best_score is None or score < best_score:
                    best_score, best_q = score, d.qpos[qa].copy()
            d.qpos[qa] = best_q
            depth, _ = measure()
        if depth > 1e-8:
            raise ValueError(
                f"No collision-free reset pose found ({depth * 1000:.2f} mm penetration). "
                "Check the mount and hand constraints or pass home_q."
            )
        return d.qpos[self._robot_qpos_adr].copy()

    def _clear_linkages(self, joints: np.ndarray) -> None:
        """Separate overlapping digit links without modifying collision masks or limits."""
        m, d, mj = self._model, self._data, self._mj
        # Fixed tendons connect otherwise separate branches into a single linkage.
        groups = {int(j): {int(j)} for j in joints}
        for start, count in zip(m.tendon_adr, m.tendon_num):
            ids = [int(m.wrap_objid[w]) for w in range(start, start + count)
                   if int(m.wrap_type[w]) == mj.mjtWrap.mjWRAP_JOINT and
                   m.wrap_objid[w] in groups]
            merged = set().union(*(groups[j] for j in ids))
            for j in merged:
                groups[j] = merged
        rng = np.random.default_rng(19)
        hand_bodies = set(m.jnt_bodyid[joints])
        drives = set(self._drive_joint[self._direct])
        for group in sorted({tuple(sorted(g)) for g in groups.values()}):
            ids = list(group)
            bodies = set(m.jnt_bodyid[ids])
            qids = m.jnt_qposadr[ids]
            q_open = d.qpos[qids].copy()
            lo, hi = m.jnt_range[ids].T.copy()
            free = ~m.jnt_limited[ids].astype(bool)
            lo[free], hi[free] = -np.pi, np.pi
            driven = np.array([j in drives for j in ids])
            weights = np.where(driven, 5., 1.)
            pairs = [pair for pair in self._jaw_geoms if pair and
                     any(m.geom_bodyid[g] in bodies for g in pair)]

            def score(
                q: np.ndarray, *, qids=qids, bodies=bodies, pairs=pairs, q_open=q_open,
                weights=weights,
            ) -> tuple[float, float]:
                d.qpos[qids] = q
                mj.mj_forward(m, d)
                pen = 0.
                for c in d.contact:
                    u, v = m.geom_bodyid[c.geom]
                    if (u in bodies and v in hand_bodies) or (v in bodies and u in hand_bodies):
                        pen = max(pen, -float(c.dist))
                # Prefer low spring energy and small departures from the opening command.
                spring = m.tendon_stiffness * (d.ten_length - m.tendon_lengthspring[:, 0])
                opening = sum(mj.mj_geomDistance(m, d, *pair, 1., None) for pair in pairs)
                return pen, float(np.linalg.norm((q - q_open) * weights)
                                  + 4 * np.linalg.norm(spring) - 10 * opening)

            best, q_best = score(q_open), q_open
            if best[0] <= 1e-8:
                continue
            trial = rng.uniform(lo, hi, (384, len(ids)))
            trial[:128, driven] = q_open[driven]
            for candidate in trial:
                cost = score(candidate)
                if cost < best:
                    best, q_best = cost, candidate
            # Refine the collision-free open limit rather than leaving a
            # passive hinge at an arbitrary point in the coarse search.
            for fraction in (0.08, 0.04, 0.02, 0.01):
                for axis in np.eye(len(ids)) * (hi - lo) * fraction:
                    for candidate in (q_best + axis, q_best - axis):
                        candidate = np.clip(candidate, lo, hi)
                        cost = score(candidate)
                        if cost < best:
                            best, q_best = cost, candidate
            d.qpos[qids] = q_best

    def _configure_wiring(
        self,
        perm: Sequence[int] | None,
        signs: Sequence[float] | None,
        gain: Sequence[float] | None,
    ) -> None:
        nu = int(self._model.nu)
        p = np.arange(nu, dtype=np.int64) if perm is None else np.asarray(perm, dtype=np.int64).reshape(-1)
        s = np.ones(nu, dtype=np.float64) if signs is None else np.asarray(signs, dtype=np.float64).reshape(-1)
        g = np.ones(nu, dtype=np.float64) if gain is None else np.asarray(gain, dtype=np.float64).reshape(-1)
        arm = self._arm_act
        if p.size == arm.size and p.size != nu and set(p.tolist()) == set(range(arm.size)):
            p_arm = p
            p = np.arange(nu)
            p[arm] = arm[p_arm]
        if s.size == arm.size and s.size != nu:
            s_arm = s
            s = np.ones(nu)
            s[arm] = s_arm
        if g.size == arm.size and g.size != nu:
            g_arm = g
            g = np.ones(nu)
            g[arm] = g_arm
        if p.size != nu or set(p.tolist()) != set(range(nu)):
            raise ValueError(f"wiring_perm must be a permutation of 0..{nu - 1}")
        if s.size != nu or not np.all(np.isfinite(s)) or np.any(s == 0.0):
            raise ValueError(f"wiring_signs must have length {nu} with nonzero finite values")
        if g.size != nu or not np.all(np.isfinite(g)) or np.any(g <= 0.0):
            raise ValueError(f"wiring_gain must have length {nu} with positive finite values")
        self._wiring_perm = p.copy()
        self._wiring_signs = np.sign(s)
        self._wiring_gain = g.copy()

    def set_wiring(
        self,
        *,
        perm: Sequence[int] | None = None,
        signs: Sequence[float] | None = None,
        gain: Sequence[float] | None = None,
    ) -> None:
        """Update motor wiring scramble live (supports Gauntlet 1/3 rewire faults)."""
        with self._lock:
            self._check_open()
            self._configure_wiring(
                self._wiring_perm if perm is None else perm,
                self._wiring_signs if signs is None else signs,
                self._wiring_gain if gain is None else gain,
            )
            self._disturbance_log.append(
                {
                    "kind": "wiring_change",
                    "step": self._step_count,
                    "perm": self._wiring_perm.tolist(),
                    "signs": self._wiring_signs.tolist(),
                    "gain": self._wiring_gain.tolist(),
                }
            )

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("MuJoCoHAL is closed")

    def _refresh_reported_extrinsics(self) -> None:
        self._reported_extrinsics = {}
        for cname, cid in self._camera_ids:
            self._reported_extrinsics[cname] = gl_to_cv_extrinsics(
                self._data.cam_xpos[cid],
                self._data.cam_xmat[cid],
            )

    def _camera_intrinsics(self, cam_id: int) -> np.ndarray:
        model = self._model
        w, h = self._camera_width, self._camera_height
        if (
            hasattr(model, "cam_sensorsize")
            and hasattr(model, "cam_intrinsic")
            and model.cam_sensorsize[cam_id, 0] > 0.0
            and model.cam_sensorsize[cam_id, 1] > 0.0
            and model.cam_intrinsic[cam_id, 0] > 0.0
        ):
            sx, sy = float(model.cam_sensorsize[cam_id, 0]), float(model.cam_sensorsize[cam_id, 1])
            fx = float(model.cam_intrinsic[cam_id, 0]) / sx * float(w)
            fy = float(model.cam_intrinsic[cam_id, 1]) / sy * float(h)
            cx = (float(w) - 1.0) * 0.5 - float(model.cam_intrinsic[cam_id, 2]) / sx * float(w)
            cy = (float(h) - 1.0) * 0.5 + float(model.cam_intrinsic[cam_id, 3]) / sy * float(h)
            return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        return intrinsics_from_fovy(w, h, float(model.cam_fovy[cam_id]))

    def _render_cameras(self, timestamp_ns: int) -> tuple[CameraFrame, ...]:
        frames: list[CameraFrame] = []
        zfar = float(self._model.vis.map.zfar) * max(float(self._model.stat.extent), 1.0)
        clip_far = min(self._max_depth_m, 0.98 * zfar) if zfar > 0.0 else self._max_depth_m

        for cname, cid in self._camera_ids:
            self._renderer.disable_depth_rendering()
            self._renderer.update_scene(self._data, camera=cid)
            rgb = np.asarray(self._renderer.render(), dtype=np.uint8)

            self._renderer.enable_depth_rendering()
            self._renderer.update_scene(self._data, camera=cid)
            raw_depth = np.asarray(self._renderer.render(), dtype=np.float32)
            self._renderer.disable_depth_rendering()

            valid = np.isfinite(raw_depth) & (raw_depth > 0.0) & (raw_depth < clip_far)
            depth_m = np.where(valid, raw_depth, 0.0).astype(np.float32)

            intrinsics = self._camera_intrinsics(cid)
            if not self._expose_extrinsics:
                extrinsics = None
            elif cname in self._bumped_cameras:
                # Stale pre-bump calibration simulates a real knocked camera.
                extrinsics = self._reported_extrinsics[cname]
            else:
                extrinsics = gl_to_cv_extrinsics(
                    self._data.cam_xpos[cid], self._data.cam_xmat[cid]
                )
                self._reported_extrinsics[cname] = extrinsics

            raw_frame = CameraFrame(
                name=cname,
                rgb=rgb,
                depth_m=depth_m,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                frame="world",
                timestamp_ns=timestamp_ns,
            )
            frames.append(self._noise.apply_frame(raw_frame))
        return tuple(frames)

    def _build_observation(
        self, *, render_cameras: bool = True, at_reset: bool = False
    ) -> RobotObservation:
        ts_ns = round(float(self._data.time) * 1e9)
        q = self._data.qpos[self._robot_qpos_adr].astype(np.float64, copy=True)
        dq = self._data.qvel[self._robot_dof_adr].astype(np.float64, copy=True)
        effort = self._data.qfrc_actuator[self._robot_dof_adr].astype(np.float64, copy=True)

        gripper_width: np.ndarray | None = None
        if self._hands:
            gripper_width = np.array([
                max(0., self._mj.mj_geomDistance(self._model, self._data, *pair, 1., None))
                if pair else _aperture(self._data.qpos[ids], samples, gaps)
                for (ids, samples, gaps), pair in zip(self._hands, self._jaw_geoms)
            ])
        elif self._gripper_joint_local_idx:
            idx = self._gripper_joint_local_idx
            jids = np.asarray(self._robot_joint_ids)[idx]
            if np.all(self._model.jnt_type[jids] == self._mj.mjtJoint.mjJNT_SLIDE):
                gripper_width = np.array([np.sum(np.abs(q[idx]))])

        cameras = ()
        if render_cameras:
            if at_reset and self._initial_frames is not None:
                cameras = self._initial_frames
            else:
                cameras = self._render_cameras(ts_ns)
                if at_reset:
                    # CameraFrame arrays are immutable. The restored state has the
                    # original mounts, robot pose, props and sensor timestamp.
                    self._initial_frames = cameras
        return RobotObservation(
            timestamp_ns=ts_ns,
            q=q,
            dq=dq,
            effort=effort,
            gripper_width_m=gripper_width,
            tactile=None,
            cameras=cameras,
            control_hz=self._control_hz,
        )

    def _reset_audit_stats(self) -> None:
        self._step_count = 0
        self._last_step_max_contact_force_n = 0.0
        self._last_step_max_penetration_m = 0.0
        self._episode_max_contact_force_n = 0.0
        self._episode_max_penetration_m = 0.0
        self._drop_remaining_steps = 0
        self._drop_open_ctrl = None
        self._pending_impulses.clear()
        self._disturbance_log.clear()

    def _sample_substep_contacts(self) -> tuple[float, float]:
        mj = self._mj
        model, data = self._model, self._data
        max_force = 0.0
        max_pen = 0.0
        wrench = np.zeros(6, dtype=np.float64)
        for i in range(int(data.ncon)):
            con = data.contact[i]
            pen = max(0.0, -float(con.dist))
            max_pen = max(max_pen, pen)
            mj.mj_contactForce(model, data, i, wrench)
            f_mag = float(np.linalg.norm(wrench[:3]))
            max_force = max(max_force, f_mag)
        return max_force, max_pen

    def reset(
        self, *, seed: int | None = None, render_cameras: bool = True
    ) -> RobotObservation:
        """Restore the ready posture and its initial noisy camera sample.

        A different seed also regenerates the mechanism, mating, tool or
        workshop layout. With no seed the current layout is restored.
        For a fresh reading at any time, call observe().
        """
        with self._lock:
            self._check_open()
            if seed is not None:
                self._rng = np.random.default_rng(seed)
                self._noise.reseed(seed)
                self._initial_frames = None
                if self._manipulation_scene and seed != self._scene_seed:
                    self._compile_model(seed=seed)
                    self._scene_seed = seed

            # Restore original unbumped camera poses.
            for _, cid in self._camera_ids:
                self._model.cam_pos[cid] = self._orig_cam_pos[cid]
                self._model.cam_quat[cid] = self._orig_cam_quat[cid]
            self._bumped_cameras.clear()

            m, d, mj = self._model, self._data, self._mj
            if self._home_q_cfg is None and m.nkey:
                mj.mj_resetDataKeyframe(m, d, 0)
            else:
                mj.mj_resetData(m, d)
            d.qpos[self._robot_qpos_adr] = self._position_reference
            self._ctrl_target = self._drive_reference.copy()
            mj.mj_forward(m, d)
            self._drive_controls(self._ctrl_target)
            mj.mj_forward(m, d)
            self._refresh_reported_extrinsics()
            self._reset_audit_stats()
            force, depth = self._sample_substep_contacts()
            self._last_step_max_contact_force_n = self._episode_max_contact_force_n = force
            self._last_step_max_penetration_m = self._episode_max_penetration_m = depth
            return self._build_observation(render_cameras=render_cameras, at_reset=True)

    def observe(self) -> RobotObservation:
        with self._lock:
            self._check_open()
            self._mj.mj_forward(self._model, self._data)
            return self._build_observation()

    def _joint_targets(self, q: np.ndarray) -> np.ndarray:
        """Map joint positions to joint-drive targets and native tendon commands."""
        out = np.zeros(self._model.nu)
        out[self._direct] = q[self._drive_local[self._direct]]
        if self._cables.size:
            # Kinematics only, evaluated at the requested robot joint angles.
            mj, m, d = self._mj, self._model, self._cable_data
            d.qpos[self._robot_qpos_adr] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            mj.mj_tendon(m, d)
            mj.mj_transmission(m, d)
            a = self._cables
            b0, b1 = self._bias[a, :2].T
            out[a] = -(b0 + b1 * d.actuator_length[a]) / self._gain[a]
            out[self._motor_cables] = d.actuator_length[self._motor_cables]
        return out

    def _map_action_to_ctrl(
        self, action: np.ndarray, mode: str, *, action_space: str = "auto"
    ) -> np.ndarray:
        """Resolve ambiguity in favor of encoder order when dof equals nu.

        In actuator order, position drives take native setpoints and direct motors
        take desired joint positions. A cable motor takes a transmission length.
        Wiring faults act about the reset pose.
        """
        raw = _array("action", action, ndim=1).astype(np.float64, copy=False)
        if mode not in ("joint_delta", "joint_pos"):
            raise ValueError(f"Unsupported action mode {mode!r}")
        if action_space not in ("auto", "joint", "actuator"):
            raise ValueError("action_space must be auto, joint or actuator")
        delta = mode == "joint_delta"
        dof, nu = len(self._robot_joint_ids), self._model.nu
        if raw.size == dof and action_space != "actuator":
            if delta:
                if self._cables.size:
                    # Linearize a cable excursion about the latest encoder state,
                    # including when switching from a native drive command.
                    current = self._data.qpos[self._robot_qpos_adr]
                    logical = self._joint_targets(current + raw) - self._joint_targets(current)
                else:
                    logical = self._joint_targets(raw)
            else:
                logical = self._joint_targets(raw) - self._drive_reference
        elif raw.size == nu and action_space != "joint":
            logical = raw.copy()
            a = self._direct[self._bias[self._direct, 1] < 0.]
            b0 = 0. if delta else self._bias[a, 0]
            logical[a] = -(self._gain[a] * raw[a] + b0) / (self._bias[a, 1] * self._gear[a])
            if not delta:
                logical -= self._drive_reference
        else:
            raise ValueError(f"Expected {dof} joints or {nu} actuators, got {raw.size}")
        routed = apply_wiring_scramble(
            logical, self._wiring_perm, self._wiring_signs, self._wiring_gain
        )
        target = (self._ctrl_target if delta else self._drive_reference) + routed
        return np.clip(target, self._target_lo, self._target_hi)

    def _drive_controls(self, target: np.ndarray) -> None:
        """Compute gravity-compensated commands in actuator units each physics tick."""
        m, d = self._model, self._data
        u = target.copy()
        a = self._servo
        if a.size:
            q, v = d.qpos[self._servo_q], d.qvel[self._servo_v]
            wn = self._wn
            self._acc[self._servo_v] = wn * (wn * (target[a] - q) - 2. * v)
            self._mj.mj_mulM(m, d, self._inertia_force, self._acc)
            torque = (self._inertia_force[self._servo_v] + d.qfrc_bias[self._servo_v]
                      - d.qfrc_passive[self._servo_v] + self._implicit * self._acc[self._servo_v])
            # Invert the native affine drive, including both gear factors in its
            # spring and damper. Torque motors are the zero-bias special case.
            b0, b1, b2 = self._bias[a].T
            gear = self._gear[a]
            u[a] = (torque - gear * (b0 + gear * (b1 * q + b2 * v))) / self._servo_scale
        a = self._finger_servo
        if a.size:
            b0, b1 = self._bias[a, :2].T
            gear = self._gear[a]
            pos, vel = d.qpos[self._finger_q], d.qvel[self._finger_v]
            p_tau = np.clip(
                self._finger_kp * (target[a] - pos),
                -self._finger_tau_limit,
                self._finger_tau_limit,
            )
            ff = (d.qfrc_bias[self._finger_v] - d.qfrc_passive[self._finger_v]) * self._finger_reduced
            tau = p_tau - self._finger_damping * vel + ff
            u[a] = (tau / gear - b0 - b1 * gear * pos) / self._gain[a]
        a = self._motor_cables
        if a.size:
            # Torque-driven cables close the loop on transmission length.
            wn = min(45., 0.32 / m.opt.timestep)
            velocity = d.actuator_velocity[a]
            force = self._cable_mass * wn * (wn * (target[a] - d.actuator_length[a]) - 2 * velocity)
            u[a] = (force - self._bias[a, 0] - self._bias[a, 2] * velocity) / self._gain[a]
        a = self._damped
        if a.size:
            b0, b1, b2 = self._bias[a].T
            bias = b0 + self._gear[a] * (b1*d.qpos[self._damped_q] + b2*d.qvel[self._damped_v])
            force = self._gain[a] * u[a] + bias
            lo, hi = m.actuator_forcerange[a].T
            u[a] = (np.clip(force, 0.99 * lo, 0.99 * hi) - bias) / self._gain[a]
        np.clip(u, self._lo, self._hi, out=d.ctrl)

    def step(
        self, action: np.ndarray, *, mode: str = "joint_pos", action_space: str = "auto"
    ) -> RobotObservation:
        """Advance live physics. Use action_space='actuator' to force native drive order."""
        with self._lock:
            self._check_open()
            target = self._map_action_to_ctrl(action, mode, action_space=action_space)
            self._ctrl_target = target.copy()
            if self._drop_remaining_steps > 0:
                ids = self._gripper_actuator_ids
                target[ids] = (self._open_target[ids] if self._drop_open_ctrl is None
                               else self._drop_open_ctrl)
                self._drop_remaining_steps -= 1
                if self._drop_remaining_steps == 0:
                    self._drop_open_ctrl = None

            dt = float(self._model.opt.timestep)
            n_substeps = max(1, round(1.0 / (self._control_hz * dt)))
            step_max_f = step_max_pen = 0.
            for _ in range(n_substeps):
                self._drive_controls(target)
                self._data.xfrc_applied[:] = 0.0
                still_active: list[_PendingImpulse] = []
                for imp in self._pending_impulses:
                    self._data.xfrc_applied[imp.body_id] += imp.wrench
                    imp.remaining_substeps -= 1
                    if imp.remaining_substeps > 0:
                        still_active.append(imp)
                self._pending_impulses = still_active

                self._mj.mj_step(self._model, self._data)
                sub_f, sub_pen = self._sample_substep_contacts()
                step_max_f = max(step_max_f, sub_f)
                step_max_pen = max(step_max_pen, sub_pen)

            self._data.xfrc_applied[:] = 0.0
            # mj_step integrates after computing geometry. Synchronize moving
            # fixtures and the robot pads to the encoder sample time.
            if self._jaw_geoms or self._render_every_step or self._manipulation_scene:
                self._mj.mj_kinematics(self._model, self._data)
                if self._manipulation_scene:
                    self._mj.mj_comPos(self._model, self._data)
                    self._mj.mj_comVel(self._model, self._data)
                if self._render_every_step:
                    self._mj.mj_camlight(self._model, self._data)
            self._step_count += 1
            self._last_step_max_contact_force_n = step_max_f
            self._last_step_max_penetration_m = step_max_pen
            self._episode_max_contact_force_n = max(
                self._episode_max_contact_force_n, step_max_f
            )
            self._episode_max_penetration_m = max(
                self._episode_max_penetration_m, step_max_pen
            )
            return self._build_observation(render_cameras=self._render_every_step)

    def bump_camera(
        self,
        rot_deg: float | Sequence[float],
        pos_m: float | Sequence[float] = (0.0, 0.0, 0.0),
        *,
        camera_name: str | None = None,
        update_reported_extrinsics: bool = False,
    ) -> None:
        """Physically perturb a camera pose (keeping reported calibration stale by default)."""
        with self._lock:
            self._check_open()
            if not self._camera_ids:
                raise RuntimeError("No cameras available to bump")
            if camera_name is None:
                cname, cid = self._camera_ids[0]
            else:
                matches = [(n, i) for n, i in self._camera_ids if n == camera_name]
                if not matches:
                    raise KeyError(f"Unknown camera {camera_name!r}")
                cname, cid = matches[0]

            # Build world-frame rotation delta dR.
            if np.ndim(rot_deg) == 0:
                angle = math.radians(float(rot_deg))
                if abs(angle) > 1e-12:
                    axis = normalize(self._rng.normal(size=3))
                    dR = rodrigues(axis, angle)
                else:
                    dR = np.eye(3, dtype=np.float64)
            else:
                rv = np.radians(np.asarray(rot_deg, dtype=np.float64).reshape(3))
                angle = float(np.linalg.norm(rv))
                dR = rodrigues(rv / angle, angle) if angle > 1e-12 else np.eye(3, dtype=np.float64)

            if np.ndim(pos_m) == 0:
                mag = float(pos_m)
                dp_world = normalize(self._rng.normal(size=3)) * mag if abs(mag) > 1e-12 else np.zeros(3)
            else:
                dp_world = np.asarray(pos_m, dtype=np.float64).reshape(3)

            # Convert world perturbation into parent body frame.
            parent_bid = int(self._model.cam_bodyid[cid])
            R_parent = self._data.xmat[parent_bid].reshape(3, 3)
            R_cam_world_old = self._data.cam_xmat[cid].reshape(3, 3)
            R_cam_world_new = dR @ R_cam_world_old
            R_cam_local_new = R_parent.T @ R_cam_world_new
            dp_local = R_parent.T @ dp_world

            self._model.cam_pos[cid] = self._model.cam_pos[cid] + dp_local
            self._model.cam_quat[cid] = rotmat_to_quat(R_cam_local_new)
            self._mj.mj_forward(self._model, self._data)

            if update_reported_extrinsics:
                self._reported_extrinsics[cname] = gl_to_cv_extrinsics(
                    self._data.cam_xpos[cid], self._data.cam_xmat[cid]
                )
                self._bumped_cameras.discard(cname)
            else:
                self._bumped_cameras.add(cname)

            self._disturbance_log.append(
                {
                    "kind": "camera_bump",
                    "step": self._step_count,
                    "camera": cname,
                    "pos_delta_m": dp_world.tolist(),
                    "rot_deg": (
                        float(rot_deg)
                        if np.ndim(rot_deg) == 0
                        else np.asarray(rot_deg, dtype=np.float64).tolist()
                    ),
                }
            )

    def inject_drop(
        self, duration_steps: int = 8, *, open_ctrl: float | None = None
    ) -> None:
        """Force gripper opening for duration_steps ticks to simulate a live mid-air drop."""
        if duration_steps <= 0:
            raise ValueError("duration_steps must be positive")
        with self._lock:
            self._check_open()
            self._drop_remaining_steps = max(self._drop_remaining_steps, int(duration_steps))
            if open_ctrl is not None:
                self._drop_open_ctrl = float(open_ctrl)
            self._disturbance_log.append(
                {
                    "kind": "drop",
                    "step": self._step_count,
                    "duration_steps": int(duration_steps),
                }
            )

    def inject_impulse(
        self,
        body_name: str,
        impulse_vec: Sequence[float],
        *,
        torque_vec: Sequence[float] = (0.0, 0.0, 0.0),
        duration_substeps: int = 1,
    ) -> None:
        """Apply a physical momentum impulse J (N*s) onto a named body via xfrc_applied."""
        if duration_substeps <= 0:
            raise ValueError("duration_substeps must be positive")
        with self._lock:
            self._check_open()
            bid = self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_BODY, body_name)
            if bid < 0:
                raise KeyError(f"Unknown MuJoCo body {body_name!r}")
            imp_f = np.asarray(impulse_vec, dtype=np.float64).reshape(3)
            imp_t = np.asarray(torque_vec, dtype=np.float64).reshape(3)
            if not (np.isfinite(imp_f).all() and np.isfinite(imp_t).all()):
                raise ValueError("impulse_vec and torque_vec must be finite")
            dt_total = max(float(self._model.opt.timestep) * float(duration_substeps), 1e-6)
            wrench = np.concatenate([imp_f / dt_total, imp_t / dt_total])
            self._pending_impulses.append(
                _PendingImpulse(
                    body_id=int(bid),
                    body_name=body_name,
                    wrench=wrench,
                    remaining_substeps=int(duration_substeps),
                )
            )
            self._disturbance_log.append(
                {
                    "kind": "impulse",
                    "step": self._step_count,
                    "body_name": body_name,
                    "impulse_ns": imp_f.tolist(),
                }
            )

    def _ground_truth_audit(self) -> dict[str, Any]:
        """Strictly separated read-only benchmark audit telemetry.

        NEVER called by observe(), step(), or any RUA controller — reserved
        solely for external benchmark scoring and physical contact auditing.
        """
        with self._lock:
            self._check_open()
            mj, m, d = self._mj, self._model, self._data
            objects: dict[str, dict[str, list[float]]] = {}
            for bname, bid in self._tracked_object_body_ids.items():
                cvel = d.cvel[bid].copy()
                if bname.startswith("handle_"):
                    # A hinged bar moves at a different speed from its assembly's COM.
                    mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, bid, cvel, 0)
                objects[bname] = {
                    "pos": d.xpos[bid].tolist(),
                    "quat": d.xquat[bid].tolist(),
                    "angvel": cvel[:3].tolist(),
                    "linvel": cvel[3:].tolist(),
                }

            articulations = {}
            for jid, name in self._articulation_joint_ids.items():
                articulations[name] = {
                    "qpos": float(d.qpos[m.jnt_qposadr[jid]]),
                    "qvel": float(d.qvel[m.jnt_dofadr[jid]]),
                    "range": m.jnt_range[jid].tolist(),
                    "type": "slide" if int(m.jnt_type[jid]) == mj.mjtJoint.mjJNT_SLIDE else "hinge",
                    "axis_world": d.xaxis[jid].tolist(),
                    "anchor_world": d.xanchor[jid].tolist(),
                }
            audit: dict[str, Any] = {
                "step_count": int(self._step_count),
                "sim_time_s": float(self._data.time),
                "contact_count": int(self._data.ncon),
                "last_step_max_contact_force_n": float(self._last_step_max_contact_force_n),
                "last_step_max_penetration_m": float(self._last_step_max_penetration_m),
                "episode_max_contact_force_n": float(self._episode_max_contact_force_n),
                "episode_max_penetration_m": float(self._episode_max_penetration_m),
                "objects": objects,
                "articulations": articulations,
                "disturbances": [dict(entry) for entry in self._disturbance_log],
            }
            block = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "socket_block")
            if block >= 0:
                # Report the centre of the opening and the as-built inner wall.
                wall = m.geom("socket_x_1")
                x, y, z = d.xpos[block]
                top = float(z + wall.pos[2] + wall.size[2])
                audit["socket"] = {
                    "center": [float(x), float(y), top],
                    "top_z_m": top,
                    "bottom_z_m": float(z + wall.pos[2] - wall.size[2]),
                    "insert_axis": [0, 0, -1],
                    "clearance_m": float(wall.pos[0] - wall.size[0] - _PEG_HALF_WIDTH),
                }
            for name in ("rua_target_zone", "rua_divider_target"):
                gid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, name)
                if gid >= 0:
                    rot = d.geom_xmat[gid].reshape(3, 3)
                    audit["target_zone"] = {
                        "xy": d.geom_xpos[gid, :2].tolist(),
                        "yaw": math.atan2(rot[1, 0], rot[0, 0]),
                    }
                    break
            return audit

    def close(self) -> None:
        with self._lock:
            if self._renderer is not None:
                self._renderer.close()
                self._renderer = None
            self._initial_frames = None
            self._closed = True
