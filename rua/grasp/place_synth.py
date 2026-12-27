"""General SE(3) stable placement synthesis across upright, stack, pack, insert, and support modes.

Computes exact TCP placement poses via rigid relative grasp transfer:
``T_tcp_place = T_obj_place @ T_obj_grasp.inv() @ T_tcp_grasp``
with clutter-aware EDT free-space search, 2D cavity/aperture fitting, elevated
shelf detection + ceiling-clearance auditing, and ceiling-aware preplace/retreat paths.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import math

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes, distance_transform_edt
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

from rua.grasp.grasp_synth import _grasp_geometry, extract_env_points, hand_local_basis
from rua.perception.scene import detected_containers
from rua.types import (
    GraspCandidate,
    HandSpec,
    PerceivedObject,
    PlaceCandidate,
    SceneSnapshot,
    Transform,
    normalize,
    rodrigues,
    rot_to_rotvec,
)

UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)
UPRIGHT_YAW_COUNT = 12


def _object_frame(obj: PerceivedObject) -> Transform:
    """Right-handed object SE(3) frame from OBB center and principal axes."""
    R = np.asarray(obj.obb_axes, dtype=np.float64).reshape(3, 3).copy()
    if np.linalg.det(R) < 0.0:
        R[:, 2] *= -1.0
    return Transform(obj.obb_center.copy(), R)


def _supported_points(geometry: PerceivedObject, frame: Transform) -> np.ndarray:
    """Include the inferred lower face when depth shows only part of the object."""
    points = geometry.points
    if geometry.bbox_min[2] < points[:, 2].min():
        base = points.copy()
        base[:, 2] = geometry.bbox_min[2]
        points = np.vstack((points, base))
    return (points - frame.p) @ frame.R


def _placement_obstacles(obj: PerceivedObject, snapshot: SceneSnapshot) -> np.ndarray:
    points = extract_env_points(obj, snapshot)
    if len(points) < len(snapshot.obstacle_points):
        points = np.vstack((points, snapshot.obstacle_points))
    return points


def _rot_align(u_from: np.ndarray, u_to: np.ndarray) -> np.ndarray:
    """Minimal rotation matrix mapping unit vector ``u_from`` onto ``u_to``."""
    a = normalize(u_from)
    b = normalize(u_to)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-9:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = normalize(np.cross(a, ortho))
        return rodrigues(axis, math.pi)
    axis = normalize(np.cross(a, b))
    return rodrigues(axis, float(math.acos(dot)))


def _rot2d(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _bilinear_sample(
    grid: np.ndarray, origin_xy: np.ndarray, res: float, pts_xy: np.ndarray
) -> np.ndarray:
    """Fast bilinear interpolation on a 2D grid (clamps out-of-bounds to negative distance)."""
    nx, ny = grid.shape
    fx = (pts_xy[:, 0] - origin_xy[0]) / res - 0.5
    fy = (pts_xy[:, 1] - origin_xy[1]) / res - 0.5
    ix0 = np.floor(fx).astype(int)
    iy0 = np.floor(fy).astype(int)
    wx = fx - ix0
    wy = fy - iy0

    inside = (ix0 >= 0) & (ix0 < nx - 1) & (iy0 >= 0) & (iy0 < ny - 1)
    out = np.full(len(pts_xy), -0.25, dtype=np.float64)
    if np.any(inside):
        x0 = ix0[inside]
        y0 = iy0[inside]
        dx = wx[inside]
        dy = wy[inside]
        v00 = grid[x0, y0]
        v10 = grid[x0 + 1, y0]
        v01 = grid[x0, y0 + 1]
        v11 = grid[x0 + 1, y0 + 1]
        out[inside] = (
            (1.0 - dx) * (1.0 - dy) * v00
            + dx * (1.0 - dy) * v10
            + (1.0 - dx) * dy * v01
            + dx * dy * v11
        )
    return out


def _spaced_maxima(
    distances: np.ndarray,
    origin: np.ndarray,
    res: float,
    target: np.ndarray | None,
    minimum: float,
    spacing: float,
    count: int,
) -> list[tuple[np.ndarray, float]]:
    """Keep a requested spot and spaced alternatives, suppressing neighbors per pick."""
    ranked = distances.copy()
    ix, iy = np.ogrid[:ranked.shape[0], :ranked.shape[1]]
    gx = origin[0] + (ix + 0.5) * res
    gy = origin[1] + (iy + 0.5) * res
    spots = []

    def add(spot: np.ndarray, distance: float) -> None:
        x, y = spot
        spots.append((spot, distance))
        ranked[(gx - x) ** 2 + (gy - y) ** 2 < spacing ** 2] = 0

    if target is not None:
        d = float(_bilinear_sample(distances, origin, res, target[None, :])[0])
        if d >= minimum:
            add(target, d)
    while len(spots) < count:
        i, j = np.unravel_index(np.argmax(ranked), ranked.shape)
        d = float(ranked[i, j])
        if d < minimum:
            break
        add(np.array([gx[i, 0], gy[0, j]]), d)
    return spots


def _footprint_perimeter(pts_xy: np.ndarray, n_samples: int = 36) -> np.ndarray:
    """Resampled 2D convex-hull perimeter of a point set centered at its bbox midpoint."""
    xy = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    if len(xy) < 3:
        return xy
    try:
        hull = ConvexHull(xy)
        verts = xy[hull.vertices]
    except Exception:
        bmin, bmax = xy.min(axis=0), xy.max(axis=0)
        verts = np.array(
            [
                [bmin[0], bmin[1]],
                [bmax[0], bmin[1]],
                [bmax[0], bmax[1]],
                [bmin[0], bmax[1]],
            ],
            dtype=np.float64,
        )
    closed = np.vstack((verts, verts[0]))
    seg_lens = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg_lens)]
    total = float(cum[-1])
    if total < 1e-6:
        return verts
    s = np.linspace(0.0, total, max(12, int(n_samples)), endpoint=False)
    xs = np.interp(s, cum, closed[:, 0])
    ys = np.interp(s, cum, closed[:, 1])
    return np.vstack((verts, np.column_stack((xs, ys))))


def _detect_elevated_planes(
    points: np.ndarray,
    table_z_m: float,
    *,
    min_above_table_m: float = 0.035,
    dist_thresh: float = 0.008,
    min_points: int = 25,
    min_area_m2: float = 0.003,
) -> list[tuple[float, np.ndarray]]:
    """Multi-level horizontal plane extraction above the main table surface."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    elev = pts[pts[:, 2] >= table_z_m + min_above_table_m]
    if len(elev) < min_points:
        return []

    # A vertical wall contributes roughly the same count in neighboring slices.
    # Search for excess density relative to that background, including narrow
    # shelf lips seen edge-on when the deck itself is occluded.
    dz = dist_thresh * 0.5
    idx = np.floor((elev[:, 2] - table_z_m) / dz).astype(int)
    counts = np.bincount(idx)
    profile = np.convolve(np.pad(counts, 1), np.ones(3), mode="valid")
    planes: list[tuple[float, np.ndarray]] = []
    maxima = np.flatnonzero((profile >= np.r_[0.0, profile[:-1]])
                           & (profile >= np.r_[profile[1:], 0.0]))
    for i in maxima[np.argsort(-profile[maxima])]:
        if profile[i] < min_points:
            break
        seed = table_z_m + (i + 0.5) * dz
        if any(abs(seed - z) < 3 * dist_thresh for z, _ in planes):
            continue
        background = np.median(profile[max(0, i - 8): i + 9])
        if profile[i] < 1.4 * background:
            continue
        pts_z = elev[np.abs(elev[:, 2] - seed) <= dist_thresh]
        if len(pts_z) < min_points:
            continue
        span = np.ptp(pts_z[:, :2], axis=0)
        if np.prod(span) < min_area_m2:
            continue
        # Use the upper portion of the observed edge as the load-bearing face.
        z = float(np.percentile(pts_z[:, 2], 75))
        planes.append((z, pts_z))
        if len(planes) == 8:
            break

    planes.sort(key=lambda item: item[0])
    return planes


def _hand_boxes(tcp: Transform, hand: HandSpec) -> list[tuple[np.ndarray, np.ndarray]]:
    """Release envelopes as centers and three oriented half-axes in world coordinates."""
    basis = tcp.R @ hand_local_basis(hand)
    palm = max(float(hand.palm_radius_m), 0.032)
    jaw = 0.5 * float(hand.max_aperture_m) + 0.014
    pad = max(float(hand.pad_width_m) * 0.5, 0.007)
    wrist = float(np.linalg.norm(hand.tcp_offset))
    # The pad contact patch can be much shorter than the fingers.
    fingers = max(float(hand.pad_depth_m), wrist - 2 * palm, 0.024)
    back = max(fingers + palm, wrist)

    def box(start: float, end: float, width: float, height: float):
        center = tcp.p - 0.5 * (start + end) * basis[:, 0]
        return center, basis * np.array([(end - start) * 0.5, width, height])

    return [
        box(-0.008, fingers, jaw, pad),
        box(fingers, back, max(jaw, palm), palm),
        box(back, back + palm, palm, palm),
    ]


def _sweep_clear(
    points: np.ndarray,
    axes: np.ndarray,
    distance: float,
    boxes: list[tuple[np.ndarray, np.ndarray]],
    margin: float,
) -> bool:
    """Conservative continuous sweep along axes[:,0], in pre-projected point coordinates."""
    for center, half_axes in boxes:
        mid = center @ axes
        extent = np.abs(half_axes.T @ axes).sum(axis=0) + margin
        lo, hi = mid - extent, mid + extent
        hi[0] += distance
        x, y, z = points.T
        if np.any((x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1])
                  & (z > lo[2]) & (z < hi[2])):
            return False
    return True


class PlaceSynthesizer:
    """General SE(3) placement synthesizer supporting upright, stack, pack, insert, support."""

    def __init__(
        self,
        *,
        grid_res_m: float = 0.005,
        cavity_res_m: float = 0.0025,
        collision_margin_m: float = 0.004,
    ) -> None:
        self.grid_res_m = float(grid_res_m)
        self.cavity_res_m = float(cavity_res_m)
        self.collision_margin_m = float(collision_margin_m)

    def _stable_orientations(
        self,
        obj: PerceivedObject,
        T_obj_grasp: Transform,
        T_rel_tcp: Transform,
        support_normal: np.ndarray,
        hand: HandSpec,
        *,
        target_yaw: float | None = None,
        table_z: float | None = None,
    ) -> list[tuple[np.ndarray, float, float, float, float]]:
        """Return candidate ``(R_obj_place, z_below, obj_height, stability, rot_angle)``."""
        a_loc = hand_local_basis(hand)[:, 0]
        ext = np.asarray(obj.obb_extents, dtype=np.float64)
        R_g = T_obj_grasp.R
        local_pts = (obj.points - T_obj_grasp.p[None, :]) @ R_g

        yaws = (
            [float(target_yaw)]
            if target_yaw is not None
            else [0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi]
        )
        candidates: list[tuple[np.ndarray, float, float, float, float]] = []

        for axis_k in range(3):
            other = [i for i in range(3) if i != axis_k]
            h_k = float(max(ext[axis_k], 1e-4))
            base_min = float(min(ext[other[0]], ext[other[1]]))
            base_area = float(ext[other[0]] * ext[other[1]])
            # Higher tipping ratio (wider base / lower COM) = more stable
            tipping_ratio = base_min / h_k
            stability = float(
                0.65 * (tipping_ratio / (1.0 + tipping_ratio))
                + 0.35 * min(1.0, base_area / max(float(np.max(ext)) ** 2, 1e-5))
            )

            for sign in (1.0, -1.0):
                cur_axis_world = sign * R_g[:, axis_k]
                R_tilt = _rot_align(cur_axis_world, support_normal)
                R_base = R_tilt @ R_g

                for yaw in yaws:
                    R_place = rodrigues(support_normal, yaw) @ R_base
                    # Check TCP approach direction under this placement orientation
                    R_tcp_place = R_place @ T_rel_tcp.R
                    a_world = R_tcp_place @ a_loc
                    if a_world[2] > 0.30:  # gripper pointing upward from under surface
                        continue

                    rot_pts = local_pts @ R_place.T
                    if len(rot_pts) >= 5:
                        z_below = float(max(0.002, -np.percentile(rot_pts[:, 2], 2)))
                        z_above = float(max(0.002, np.percentile(rot_pts[:, 2], 98)))
                        z_below = min(z_below, 0.55 * h_k + 0.005)
                        obj_h = max(h_k, z_below + z_above)
                    else:
                        z_below = 0.5 * h_k
                        obj_h = h_k

                    rot_ang = float(np.linalg.norm(rot_to_rotvec(R_g.T @ R_place)))
                    candidates.append((R_place, z_below, obj_h, stability, rot_ang))

        if table_z is not None:
            # A level, broad visible cap is a better indication of the resting
            # attitude than PCA on a noisy, incompletely observed solid.
            geometry = _grasp_geometry(obj, table_z)
            top = geometry.points[geometry.points[:, 2] >= geometry.bbox_max[2] - 0.006]
            span = geometry.bbox_max[:2] - geometry.bbox_min[:2]
            broad_cap = len(top) >= 4 and np.all(np.ptp(top[:, :2], axis=0) >= 0.7 * span)
            # A top-only depth patch puts the sensed OBB centre above the
            # fingers. Use the same inferred base as the downward grasp so
            # transferring that patch does not put the TCP below the table.
            approach = R_g @ T_rel_tcp.R @ a_loc
            hidden_base = (
                geometry.bbox_min[2] == table_z
                and geometry.points[:, 2].min() > table_z + 0.5 * geometry.height_m
                and approach @ support_normal < -math.cos(0.04)
            )
            if (broad_cap or hidden_base) and approach @ support_normal <= 0.30:
                below = float(T_obj_grasp.p[2] - geometry.bbox_min[2])
                for yaw in yaws:
                    R = rodrigues(support_normal, yaw) @ R_g
                    candidates.append((R, below, geometry.height_m, 1.0, abs(yaw)))

        # Prefer highest stability, breaking near-ties by smallest wrist rotation
        candidates.sort(key=lambda item: -(item[3] - 0.06 * item[4]))
        return candidates

    def _ceiling_headroom(
        self,
        xy: np.ndarray,
        z_ref: float,
        radius_m: float,
        env_pts: np.ndarray,
        *,
        min_delta_z: float = 0.015,
    ) -> float:
        """Distance from ``z_ref`` upward to the lowest overhead obstacle in column."""
        if len(env_pts) == 0:
            return float("inf")
        above = env_pts[env_pts[:, 2] > z_ref + min_delta_z]
        if len(above) == 0:
            return float("inf")
        d_xy = np.linalg.norm(above[:, :2] - xy[None, :], axis=1)
        in_col = above[d_xy <= radius_m]
        if len(in_col) == 0:
            return float("inf")
        return float(np.min(in_col[:, 2]) - z_ref)

    def _build_place_candidate(
        self,
        *,
        p_obj_place: np.ndarray,
        R_obj_place: np.ndarray,
        T_obj_grasp: Transform,
        grasp: GraspCandidate,
        hand: HandSpec,
        env_pts: np.ndarray,
        support_z_m: float,
        table_z_m: float,
        mode: str,
        clearance_m: float,
        score: float,
        preplace_height_m: float,
        retreat_dist_m: float,
    ) -> PlaceCandidate | None:
        T_obj_place = Transform(p_obj_place, R_obj_place)
        T_tcp_place = T_obj_place @ T_obj_grasp.inv() @ grasp.pose

        a_loc = hand_local_basis(hand)[:, 0]
        a_world = normalize(T_tcp_place.R @ a_loc)
        palm_r = max(float(hand.palm_radius_m), 0.032)
        pad_depth = max(float(hand.pad_depth_m), 0.024)

        # Ensure TCP & palm do not dive below the table plane
        p_palm = T_tcp_place.p - pad_depth * a_world
        if T_tcp_place.p[2] < table_z_m + 0.002 or p_palm[2] < table_z_m + 0.004:
            return None

        # Check ceiling headroom above TCP to choose +Z vs -approach preplace & retreat!
        z_top_hand = max(float(T_tcp_place.p[2]), float(p_palm[2])) + palm_r
        headroom = self._ceiling_headroom(
            T_tcp_place.p[:2],
            z_top_hand,
            radius_m=palm_r + 0.03,
            env_pts=env_pts,
            min_delta_z=0.008,
        )

        # Check whether TCP itself is blocked by ceiling
        if headroom < 0.005:
            return None

        # Compute collision-free preplace_pose and retreat_pose
        can_lift_vertical = headroom >= preplace_height_m + 0.015
        is_side_grasp = abs(float(a_world[2])) < 0.45

        if can_lift_vertical and (mode == "upright" or not is_side_grasp):
            p_preplace = T_tcp_place.p + float(preplace_height_m) * UP
        else:
            # Low ceiling or horizontal side grasp: approach along -approach
            horiz_back = -a_world
            if horiz_back[2] > 0.1 and not can_lift_vertical:
                # Flatten upward component so preplace never enters low ceiling
                horiz_back = np.array([horiz_back[0], horiz_back[1], 0.0], dtype=np.float64)
                nrm = float(np.linalg.norm(horiz_back))
                horiz_back = horiz_back / nrm if nrm > 1e-4 else np.array([-1.0, 0.0, 0.0])
            safe_lift = min(0.015, max(0.0, headroom - 0.015))
            p_preplace = T_tcp_place.p + float(preplace_height_m) * horiz_back + safe_lift * UP

        if headroom >= retreat_dist_m + 0.015 and not is_side_grasp:
            p_retreat = T_tcp_place.p + float(retreat_dist_m) * UP
        else:
            retreat_dir = -a_world
            if retreat_dir[2] > 0.1 and headroom < retreat_dist_m + 0.015:
                retreat_dir = np.array([retreat_dir[0], retreat_dir[1], 0.0], dtype=np.float64)
                nrm = float(np.linalg.norm(retreat_dir))
                retreat_dir = retreat_dir / nrm if nrm > 1e-4 else np.array([-1.0, 0.0, 0.0])
            p_retreat = T_tcp_place.p + float(retreat_dist_m) * retreat_dir

        return PlaceCandidate(
            object_pose=T_obj_place,
            tcp_pose=T_tcp_place,
            preplace_pose=Transform(p_preplace, T_tcp_place.R),
            retreat_pose=Transform(p_retreat, T_tcp_place.R),
            mode=mode,
            score=float(score),
            clearance_m=float(clearance_m),
            support_z_m=float(support_z_m),
        )

    def _object_clearance_at(
        self,
        obj_local_pts: np.ndarray,
        p_obj: np.ndarray,
        R_obj: np.ndarray,
        env_pts: np.ndarray,
        support_z_m: float,
    ) -> float:
        """Minimum distance from placed object points to environment points above support."""
        if len(env_pts) == 0:
            return 0.10
        above = env_pts[env_pts[:, 2] > support_z_m + 0.006]
        if len(above) == 0:
            return 0.10
        placed = obj_local_pts @ R_obj.T + p_obj[None, :]
        pmin = placed.min(axis=0) - 0.08
        pmax = placed.max(axis=0) + 0.08
        near = above[np.all((above >= pmin) & (above <= pmax), axis=1)]
        if len(near) == 0:
            return 0.10
        # Subsample placed points for speed if dense
        step = max(1, len(placed) // 120)
        sample = placed[::step]
        d2 = np.sum((sample[:, None, :] - near[None, :, :]) ** 2, axis=2)
        return float(np.sqrt(np.min(d2)))

    def _synth_upright(
        self,
        obj: PerceivedObject,
        grasp: GraspCandidate,
        snapshot: SceneSnapshot,
        hand: HandSpec,
        env_pts: np.ndarray,
        target_xy: np.ndarray | None,
        target_yaw: float | None,
        release_clearance_m: float,
        preplace_height_m: float,
        retreat_dist_m: float,
        max_candidates: int = UPRIGHT_YAW_COUNT,
    ) -> list[PlaceCandidate]:
        T_obj_g = _object_frame(obj)
        T_rel_tcp = T_obj_g.inv() @ grasp.pose
        support_n = normalize(snapshot.table_normal)
        support_z = float(snapshot.table_z_m)
        xy = (
            np.asarray(target_xy, dtype=np.float64).reshape(2)
            if target_xy is not None
            else obj.obb_center[:2].copy()
        )
        local_pts = (obj.points - T_obj_g.p[None, :]) @ T_obj_g.R

        # Rank resting faces once. Mixing their yaws before truncation can
        # crowd out useful wrist angles with duplicate cap and OBB poses.
        faces = self._stable_orientations(
            obj, T_obj_g, T_rel_tcp, support_n, hand,
            target_yaw=0.0 if target_yaw is None else target_yaw, table_z=support_z,
        )
        # An explicit yaw is already included in each face's orientation.
        turns = [np.eye(3)]
        if target_yaw is None:
            turns = [
                rodrigues(support_n, math.tau * i / UPRIGHT_YAW_COUNT)
                for i in range(UPRIGHT_YAW_COUNT)
            ]
        out: list[PlaceCandidate] = []
        seen = []
        for R_base, z_below, _, stability, angle in faces:
            if any(np.linalg.norm(R_base - prev) < 1e-6 for prev in seen):
                continue
            seen.append(R_base)
            p_place = np.array(
                [xy[0], xy[1], support_z + z_below + release_clearance_m],
                dtype=np.float64,
            )
            for turn in turns:
                R_place = turn @ R_base
                clear = self._object_clearance_at(local_pts, p_place, R_place, env_pts, support_z)
                if clear < self.collision_margin_m:
                    continue
                rot_ang = angle if target_yaw is not None else float(
                    np.linalg.norm(rot_to_rotvec(T_obj_g.R.T @ R_place))
                )
                score = 0.55 * stability + 0.30 * min(1.0, clear / 0.05) + 0.15 * math.exp(-rot_ang)
                cand = self._build_place_candidate(
                    p_obj_place=p_place,
                    R_obj_place=R_place,
                    T_obj_grasp=T_obj_g,
                    grasp=grasp,
                    hand=hand,
                    env_pts=env_pts,
                    support_z_m=support_z,
                    table_z_m=support_z,
                    mode="upright",
                    clearance_m=clear,
                    score=score,
                    preplace_height_m=preplace_height_m,
                    retreat_dist_m=retreat_dist_m,
                )
                if cand is not None:
                    out.append(cand)
            if len(out) >= max_candidates:
                break
        return out

    def tilted_upright(
        self,
        obj: PerceivedObject,
        grasp: GraspCandidate,
        snapshot: SceneSnapshot,
        hand: HandSpec,
        places: Sequence[PlaceCandidate],
        *,
        base_xy: np.ndarray | Sequence[float] = (0.0, 0.0),
    ) -> list[PlaceCandidate]:
        """Try radial wrist lean after vertical IK fails, keeping the grasp rigid."""
        if not places:
            return []
        frame = _object_frame(obj)
        relative_tcp = frame.inv() @ grasp.pose
        local = _supported_points(_grasp_geometry(obj, snapshot.table_z_m), frame)
        env = _placement_obstacles(obj, snapshot)
        axes = np.eye(3)[:, [2, 0, 1]]  # vertical descent and withdrawal
        obstacles = env @ axes
        margin = self.collision_margin_m
        out = []
        for place in places:
            approach = place.tcp_pose.R @ hand.approach_axis
            if place.mode != "upright" or approach[2] > -math.cos(0.04):
                continue
            before = place.preplace_pose.p - place.tcp_pose.p
            after = place.retreat_pose.p - place.tcp_pose.p
            if min(before[2], after[2]) <= 0 or np.linalg.norm([before[:2], after[:2]]) > 1e-6:
                continue  # a low ceiling calls for the original lateral plan
            pose = place.object_pose
            dx, dy = pose.p[:2] - base_xy
            if math.hypot(dx, dy) < 1e-6:
                continue
            tangent = np.array([-dy, dx, 0.0])
            bottom = float(np.min(local @ pose.R[2]))
            for angle in (math.radians(12), -math.radians(12)):
                rot = rodrigues(tangent, angle) @ pose.R
                rotated = local @ rot.T
                lo, hi = rotated.min(axis=0), rotated.max(axis=0)
                pos = pose.p.copy()
                # Preserve the release gap at the lowest edge after tilting.
                pos[2] += max(0., bottom - lo[2], place.support_z_m + margin - pos[2] - lo[2])
                goal = Transform(pos, rot)
                tcp = goal @ relative_tcp
                boxes = _hand_boxes(tcp, hand)
                if any(c[2] - np.abs(h[2]).sum() < place.support_z_m + 0.002 for c, h in boxes):
                    continue
                if not _sweep_clear(obstacles, axes, max(before[2], after[2]), boxes, margin):
                    continue
                payload = (pos + (lo + hi) / 2, np.diag((hi - lo) / 2))
                above = obstacles[obstacles[:, 0] > place.support_z_m + 0.006]
                if not _sweep_clear(above, axes, before[2], [payload], margin):
                    continue
                clear = self._object_clearance_at(local, pos, rot, env, place.support_z_m)
                out.append(replace(
                    place, object_pose=goal, tcp_pose=tcp, clearance_m=clear,
                    preplace_pose=Transform(tcp.p + before, tcp.R),
                    retreat_pose=Transform(tcp.p + after, tcp.R),
                ))
        return out

    def _synth_stack(
        self,
        obj: PerceivedObject,
        grasp: GraspCandidate,
        snapshot: SceneSnapshot,
        hand: HandSpec,
        env_pts: np.ndarray,
        target_object: PerceivedObject | None,
        target_xy: np.ndarray | None,
        target_yaw: float | None,
        release_clearance_m: float,
        preplace_height_m: float,
        retreat_dist_m: float,
    ) -> list[PlaceCandidate]:
        base = target_object
        if base is None:
            others = [o for o in snapshot.objects if o.object_id != obj.object_id]
            if not others:
                return []
            if target_xy is not None:
                txy = np.asarray(target_xy, dtype=np.float64).reshape(2)
                base = min(others, key=lambda o: float(np.linalg.norm(o.obb_center[:2] - txy)))
            else:
                base = others[0]

        z_max_b = float(np.percentile(base.points[:, 2], 95))
        top_pts = base.points[np.abs(base.points[:, 2] - z_max_b) <= 0.008]
        if len(top_pts) < 3:
            top_pts = base.points
        support_z = float(np.median(top_pts[:, 2])) if len(top_pts) >= 5 else z_max_b
        top_xy = top_pts[:, :2]
        top_center = np.percentile(top_xy, [4, 96], axis=0).mean(axis=0)
        xy = (
            np.asarray(target_xy, dtype=np.float64).reshape(2)
            if target_xy is not None
            else top_center
        )
        top_span = np.ptp(top_xy, axis=0)
        support_radius = 0.5 * float(np.min(top_span))

        # Sparse views shift the PCA box toward the visible side. Center
        # both support and load by the same robust footprint convention.
        center = obj.obb_center.copy()
        center[:2] = np.percentile(obj.points[:, :2], [4, 96], axis=0).mean(axis=0)
        T_obj_g = Transform(center, _object_frame(obj).R)
        T_rel_tcp = T_obj_g.inv() @ grasp.pose
        local_pts = (obj.points - T_obj_g.p[None, :]) @ T_obj_g.R
        support_n = normalize(snapshot.table_normal)

        orients = self._stable_orientations(
            obj, T_obj_g, T_rel_tcp, support_n, hand, target_yaw=target_yaw,
            table_z=float(snapshot.table_z_m),
        )
        out: list[PlaceCandidate] = []
        for R_place, z_below, _, stability, rot_ang in orients:
            p_place = np.array(
                [xy[0], xy[1], support_z + z_below + release_clearance_m],
                dtype=np.float64,
            )
            clear = self._object_clearance_at(local_pts, p_place, R_place, env_pts, support_z)
            if clear < self.collision_margin_m:
                continue
            center_err = float(np.linalg.norm(xy - top_center))
            margin_support = max(0.0, support_radius - center_err)
            score = (
                0.45 * stability
                + 0.25 * min(1.0, clear / 0.05)
                + 0.20 * min(1.0, margin_support / max(support_radius, 0.01))
                + 0.10 * math.exp(-rot_ang)
            )
            cand = self._build_place_candidate(
                p_obj_place=p_place,
                R_obj_place=R_place,
                T_obj_grasp=T_obj_g,
                grasp=grasp,
                hand=hand,
                env_pts=env_pts,
                support_z_m=support_z,
                table_z_m=float(snapshot.table_z_m),
                mode="stack",
                clearance_m=clear,
                score=score,
                preplace_height_m=preplace_height_m,
                retreat_dist_m=retreat_dist_m,
            )
            if cand is not None:
                out.append(cand)
        return out

    def _bin_candidate(
        self,
        mode: str,
        object_pose: Transform,
        relative_tcp: Transform,
        hand: HandSpec,
        env_pts: np.ndarray,
        support_z: float,
        rim_z: float,
        clearance: float,
        score: float,
        release: float,
        preplace: float,
        retreat: float,
    ) -> PlaceCandidate | None:
        """Carry through the aperture vertically, then withdraw the open hand."""
        tcp = object_pose @ relative_tcp
        margin = self.collision_margin_m
        # Leave the wide palm above the rim during jaw opening. The object
        # must already be inside the cavity before it can be released.
        if mode == "pack" and rim_z > support_z:
            normal = tcp.R @ hand.closing_axis
            reach = max(hand.pad_depth_m, 0.042)
            palm_span = hand.palm_radius_m + hand.max_aperture_m
            safe_z = rim_z + margin - reach + abs(normal[2]) * palm_span
            dz = max(0.0, safe_z - tcp.p[2])
            if dz > 0:
                if support_z + release + dz >= rim_z - margin:
                    return None
                object_pose = Transform(object_pose.p + dz * UP, object_pose.R)
                tcp = object_pose @ relative_tcp
        boxes = _hand_boxes(tcp, hand)
        axes = np.eye(3)[:, [2, 0, 1]]
        points = env_pts @ axes
        rise = max(preplace, retreat, rim_z + 0.04 - support_z - release)
        if not _sweep_clear(points, axes, rise, boxes, margin):
            # In a tight slot the peg can enter before the fingers reach the
            # rim. Release there only if the peg is already guided by the walls.
            tip_z = min(p[2] - np.abs(half[2]).sum() for p, half in boxes)
            dz = rim_z + margin - tip_z
            if mode != "insert" or dz <= 0 or support_z + release + dz >= rim_z - margin:
                return None
            object_pose = Transform(object_pose.p + dz * UP, object_pose.R)
            tcp = object_pose @ relative_tcp
            if not _sweep_clear(points, axes, rise, _hand_boxes(tcp, hand), margin):
                return None
        outside = Transform(tcp.p + rise * UP, tcp.R)
        return PlaceCandidate(
            object_pose=object_pose, tcp_pose=tcp, preplace_pose=outside,
            retreat_pose=outside, mode=mode, clearance_m=clearance,
            score=float(score), support_z_m=support_z,
        )

    def _synth_pack(
        self,
        obj: PerceivedObject,
        grasp: GraspCandidate,
        snapshot: SceneSnapshot,
        hand: HandSpec,
        env_pts: np.ndarray,
        target_object: PerceivedObject | None,
        target_xy: np.ndarray | None,
        region_bounds: tuple[np.ndarray, np.ndarray] | None,
        target_yaw: float | None,
        release_clearance_m: float,
        preplace_height_m: float,
        retreat_dist_m: float,
    ) -> list[PlaceCandidate]:
        """Clutter-aware 2D occupancy + EDT maximum-clearance free-space packing."""
        T_obj_g = _object_frame(obj)
        T_rel_tcp = T_obj_g.inv() @ grasp.pose
        support_n = normalize(snapshot.table_normal)
        # Preserve the resting attitude for top-down transport. The observed
        # OBB may be tilted or centered on just the visible upper face.
        geometry = _grasp_geometry(obj, float(snapshot.table_z_m))
        best_R = T_obj_g.R
        z_below = float(T_obj_g.p[2] - geometry.bbox_min[2])
        obj_h = float(geometry.bbox_max[2] - geometry.bbox_min[2])
        rot_pts = geometry.points - T_obj_g.p
        cavity = self._extract_cavity_sdf(target_object) if target_object is not None else None
        obj_xy_span = np.ptp(rot_pts[:, :2], axis=0)
        obj_radius = 0.5 * float(np.hypot(obj_xy_span[0], obj_xy_span[1]))
        min_half = 0.5 * float(np.min(obj_xy_span))

        # Determine search region XY bounds
        if region_bounds is not None:
            bmin = np.asarray(region_bounds[0], dtype=np.float64).reshape(-1)[:2]
            bmax = np.asarray(region_bounds[1], dtype=np.float64).reshape(-1)[:2]
        elif target_object is not None:
            bmin = target_object.bbox_min[:2].copy()
            bmax = target_object.bbox_max[:2].copy()
        elif len(env_pts) > 0:
            bmin = env_pts[:, :2].min(axis=0) - 0.12
            bmax = env_pts[:, :2].max(axis=0) + 0.12
        else:
            bmin = obj.obb_center[:2] - 0.25
            bmax = obj.obb_center[:2] + 0.25

        # Determine support height inside the packing region (supports raised tray bottoms)
        support_z = float(snapshot.table_z_m)
        rim_z = support_z
        if cavity is not None:
            support_z = max(support_z, cavity[4])
            rim_z = cavity[5]
        elif len(env_pts) > 0:
            # Region-only packing can lack a complete rim. Include walls just
            # outside the search bounds when choosing the transport height.
            pad = max(obj_radius, hand.palm_radius_m)
            near = env_pts[np.all(
                (env_pts[:, :2] >= bmin - pad) & (env_pts[:, :2] <= bmax + pad), axis=1
            )]
            if len(near):
                rim_z = float(np.percentile(near[:, 2], 98))
            reg_pts = near[np.all((near[:, :2] >= bmin) & (near[:, :2] <= bmax), axis=1)]
            if len(reg_pts) >= 20:
                low_pts = reg_pts[reg_pts[:, 2] <= support_z + 0.022]
                if len(low_pts) >= 15:
                    z_floor = float(np.percentile(low_pts[:, 2], 15))
                    # Check if a flat tray floor spans at least 25% of the region
                    floor_pts = low_pts[np.abs(low_pts[:, 2] - z_floor) <= 0.005]
                    if len(floor_pts) >= 15:
                        f_span = np.ptp(floor_pts[:, :2], axis=0)
                        reg_span = np.maximum(bmax - bmin, 1e-4)
                        if (f_span[0] * f_span[1]) > 0.25 * (reg_span[0] * reg_span[1]):
                            support_z = max(support_z, z_floor)

        res = self.grid_res_m
        span = np.maximum(bmax - bmin, res * 4)
        nx = max(6, int(math.ceil(span[0] / res)) + 2)
        ny = max(6, int(math.ceil(span[1] / res)) + 2)
        origin_xy = bmin - res

        occupied = np.zeros((nx, ny), dtype=bool)
        # Treat outer 1-cell border as region wall boundary
        occupied[0, :] = True
        occupied[-1, :] = True
        occupied[:, 0] = True
        occupied[:, -1] = True

        if cavity is not None:
            gx, gy = np.indices(occupied.shape)
            grid = origin_xy + (np.column_stack((gx.ravel(), gy.ravel())) + 0.5) * res
            occupied |= _bilinear_sample(*cavity[:3], grid).reshape(occupied.shape) <= 0

        if len(env_pts) > 0:
            occ_pts = env_pts[
                (env_pts[:, 2] > support_z + 0.008)
                & (env_pts[:, 2] < support_z + obj_h + 0.08)
            ]
            if len(occ_pts) > 0:
                ix = np.floor((occ_pts[:, 0] - origin_xy[0]) / res).astype(int)
                iy = np.floor((occ_pts[:, 1] - origin_xy[1]) / res).astype(int)
                valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
                occupied[ix[valid], iy[valid]] = True

        dist_m = distance_transform_edt(~occupied) * res
        seed_spots = _spaced_maxima(
            dist_m, origin_xy, res, target_xy, min_half + self.collision_margin_m,
            max(0.025, 0.8 * obj_radius), 10,
        )
        if not seed_spots:
            return []

        # Also evaluate exact rotated footprint clearance (with gripper release margin)
        yaw_grid = (
            [float(target_yaw)]
            if target_yaw is not None
            else [math.radians(d) for d in range(0, 180, 30)]
        )
        perimeter = _footprint_perimeter(rot_pts[:, :2], n_samples=24)
        # Build SDF of free region for exact perimeter clearance
        sdf = dist_m - distance_transform_edt(occupied) * res
        release_pad = 0.008  # finger release clearance around footprint

        out: list[PlaceCandidate] = []
        for xy_c, _ in seed_spots:
            best_for_spot: PlaceCandidate | None = None
            for yaw in yaw_grid:
                R_yaw = rodrigues(support_n, yaw)
                R_place = R_yaw @ best_R
                rot_perim = perimeter @ _rot2d(yaw).T + xy_c[None, :]
                perim_clear = float(np.min(_bilinear_sample(sdf, origin_xy, res, rot_perim)))
                eff_clear = perim_clear - release_pad
                if eff_clear < 0.0:
                    continue

                p_place = np.array(
                    [xy_c[0], xy_c[1], support_z + z_below + release_clearance_m],
                    dtype=np.float64,
                )
                dist_tie = 0.0 if target_xy is None else -float(np.linalg.norm(xy_c - target_xy)) / max(obj_radius, res)
                score = 0.55 * min(1.0, eff_clear / 0.04) + 0.45 + dist_tie - 0.02 * abs(yaw)
                cand = self._bin_candidate(
                    "pack", Transform(p_place, R_place), T_rel_tcp, hand, env_pts,
                    support_z, rim_z, eff_clear, score, release_clearance_m,
                    preplace_height_m, retreat_dist_m,
                )
                if cand is not None and (best_for_spot is None or cand.score > best_for_spot.score):
                    best_for_spot = cand
            if best_for_spot is not None:
                out.append(best_for_spot)
        return out

    def _extract_cavity_sdf(
        self, container: PerceivedObject
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, float, float] | None:
        """Extract 2D interior cavity SDF, center, floor_z, and rim_z from container cloud."""
        pts = container.points
        if len(pts) < 16:
            return None
        z_min, z_max = np.percentile(pts[:, 2], [1, 98])
        wall_h = z_max - z_min
        if wall_h < 0.015:
            return None

        z_cut = z_min + max(0.008, 0.35 * wall_h)
        wall_pts = pts[(pts[:, 2] >= z_cut) & (pts[:, 2] <= z_max + self.collision_margin_m)]
        if len(wall_pts) < 10:
            wall_pts = pts

        res = self.cavity_res_m
        bmin = wall_pts[:, :2].min(axis=0) - 4.0 * res
        bmax = wall_pts[:, :2].max(axis=0) + 4.0 * res
        span = np.maximum(bmax - bmin, 8.0 * res)
        nx = max(12, int(math.ceil(span[0] / res)) + 1)
        ny = max(12, int(math.ceil(span[1] / res)) + 1)

        wall_mask = np.zeros((nx, ny), dtype=bool)
        ix = np.floor((wall_pts[:, 0] - bmin[0]) / res).astype(int)
        iy = np.floor((wall_pts[:, 1] - bmin[1]) / res).astype(int)
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        wall_mask[ix[valid], iy[valid]] = True

        # Seal small depth dropouts along the rim before filling interior cavity
        wall_sealed = binary_closing(binary_dilation(wall_mask, iterations=1), iterations=2)
        filled = binary_fill_holes(wall_sealed)
        cavity_mask = filled & (~wall_sealed)

        # Fallback for partial / single-view rim: 2D convex hull minus dilated walls
        if np.count_nonzero(cavity_mask) < max(6, 0.05 * cavity_mask.size):
            try:
                hull = ConvexHull(wall_pts[:, :2])
                gx = bmin[0] + (np.arange(nx) + 0.5) * res
                gy = bmin[1] + (np.arange(ny) + 0.5) * res
                xx, yy = np.meshgrid(gx, gy, indexing="ij")
                grid_xy = np.column_stack((xx.ravel(), yy.ravel()))
                A = hull.equations[:, :2]
                b = hull.equations[:, 2]
                in_hull = np.all(grid_xy @ A.T + b[None, :] <= 1e-6, axis=1).reshape(nx, ny)
                cavity_mask = in_hull & (~binary_dilation(wall_mask, iterations=1))
            except Exception:
                return None

        if int(np.count_nonzero(cavity_mask)) < 4:
            return None

        in_edt = distance_transform_edt(cavity_mask) * res
        out_edt = distance_transform_edt(~cavity_mask) * res
        sdf = in_edt - out_edt

        max_in = float(np.max(in_edt))
        ridge_x, ridge_y = np.nonzero(in_edt >= 0.92 * max_in)
        cavity_center = bmin + np.array(
            [(float(np.mean(ridge_x)) + 0.5) * res, (float(np.mean(ridge_y)) + 0.5) * res],
            dtype=np.float64,
        )

        # Estimate floor height inside cavity
        floor_candidates = pts[pts[:, 2] < z_cut]
        f_sdf = _bilinear_sample(sdf, bmin, res, floor_candidates[:, :2])
        inside_floor = floor_candidates[f_sdf > 3 * res]
        floor_z = float(np.median(inside_floor[:, 2])) if len(inside_floor) >= 5 else -math.inf

        return sdf, bmin, res, cavity_center, floor_z, z_max

    def _synth_insert(
        self,
        obj: PerceivedObject,
        grasp: GraspCandidate,
        snapshot: SceneSnapshot,
        hand: HandSpec,
        env_pts: np.ndarray,
        target_object: PerceivedObject | None,
        target_xy: np.ndarray | None,
        target_yaw: float | None,
        release_clearance_m: float,
        preplace_height_m: float,
        retreat_dist_m: float,
    ) -> list[PlaceCandidate]:
        """Fit held object horizontal footprint into a container/slot opening across yaw."""
        container = target_object
        if container is None:
            others = [o for o in snapshot.objects if o.object_id != obj.object_id]
            if not others:
                return []
            if target_xy is not None:
                txy = np.asarray(target_xy, dtype=np.float64).reshape(2)
                container = min(
                    others, key=lambda o: float(np.linalg.norm(o.obb_center[:2] - txy))
                )
            else:
                container = max(others, key=lambda o: float(np.max(o.footprint_xy)))

        cavity = self._extract_cavity_sdf(container)
        if cavity is None:
            return []
        sdf, origin_xy, res, cav_center, floor_z, rim_z = cavity
        support_z = max(float(snapshot.table_z_m), floor_z)

        T_obj_g = _object_frame(obj)
        T_rel_tcp = T_obj_g.inv() @ grasp.pose
        support_n = normalize(snapshot.table_normal)
        orients = self._stable_orientations(
            obj, T_obj_g, T_rel_tcp, support_n, hand, target_yaw=0.0
        )
        if not orients:
            return []

        local_pts = (obj.points - T_obj_g.p[None, :]) @ T_obj_g.R
        # Test distinct vertical-axis orientations (including smallest-footprint / current upright)
        # so elongated pegs can insert vertically as well as flat when the slot allows.
        distinct_orients: list[tuple[np.ndarray, float, float, float, float]] = []
        # Include current grasped orientation first (zero flip) if valid
        a_loc = hand_local_basis(hand)[:, 0]
        if float((grasp.pose.R @ a_loc)[2]) <= 0.30:
            geometry = _grasp_geometry(obj, float(snapshot.table_z_m))
            z_b_cur = float(T_obj_g.p[2] - geometry.bbox_min[2])
            distinct_orients.append((T_obj_g.R.copy(), z_b_cur, obj.height_m, 0.85, 0.0))
        for item in orients:
            R_cand = item[0]
            # Keep distinct vertical axes (avoid repeating the exact same footprint with +/- flip)
            if any(
                abs(float(np.dot(R_cand.T @ support_n, prev[0].T @ support_n))) > 0.96
                for prev in distinct_orients
            ):
                continue
            distinct_orients.append(item)

        out: list[PlaceCandidate] = []
        for R_base, z_below, _, stability, _ in distinct_orients[:4]:
            rot_pts = local_pts @ R_base.T
            perim = _footprint_perimeter(rot_pts[:, :2], n_samples=36)
            perim_center = 0.5 * (perim.min(axis=0) + perim.max(axis=0))
            perim_rel = perim - perim_center[None, :]

            # A spacious opening needs no iterative yaw search. Keep the
            # grasped orientation when the footprint already fits comfortably.
            yaw = float(target_yaw or 0.0)
            center = cav_center - _rot2d(yaw) @ perim_center
            footprint = perim @ _rot2d(yaw).T + center
            clear = float(_bilinear_sample(sdf, origin_xy, res, footprint).min())
            if clear >= 0.025:
                pos = np.r_[center, support_z + z_below + release_clearance_m]
                pose = Transform(pos, rodrigues(support_n, yaw) @ R_base)
                cand = self._bin_candidate(
                    "insert", pose, T_rel_tcp, hand, env_pts, support_z, rim_z, clear,
                    0.85 + 0.15 * stability, release_clearance_m, preplace_height_m, retreat_dist_m,
                )
                if cand is not None:
                    return [cand]

            if target_yaw is not None:
                yaws = np.array([float(target_yaw)], dtype=np.float64)
            else:
                yaws = np.linspace(-math.pi, math.pi, 36, endpoint=False)

            coarse: list[tuple[float, float]] = []
            for yaw in yaws:
                warped = perim_rel @ _rot2d(float(yaw)).T + cav_center[None, :]
                vals = _bilinear_sample(sdf, origin_xy, res, warped)
                sc = float(np.min(vals)) + 0.03 * float(np.mean(vals))
                coarse.append((sc, float(yaw)))
            coarse.sort(key=lambda item: -item[0])

            # Refine top-3 yaw hypotheses with Nelder-Mead over (dx, dy, dyaw)
            rad = max(0.01, float(np.max(np.linalg.norm(perim_rel, axis=1))))
            for _, yaw0 in coarse[:3]:
                def _eval_fit(w: np.ndarray) -> tuple[float, float]:
                    ang = yaw0 if target_yaw is not None else yaw0 + float(w[2]) / rad
                    xy_try = cav_center + w[:2]
                    warped = perim_rel @ _rot2d(ang).T + xy_try[None, :]
                    vals = _bilinear_sample(sdf, origin_xy, res, warped)
                    return float(np.min(vals)), float(np.mean(vals))

                def _obj(w: np.ndarray) -> float:
                    cmin, cmean = _eval_fit(w)
                    return -(cmin + 0.02 * cmean) + 0.01 * float(np.linalg.norm(w))

                init = np.zeros(3, dtype=np.float64)
                step = min(rad * 0.25, 0.012)
                simplex = np.vstack((init, np.eye(3) * step))
                opt = minimize(
                    _obj,
                    init,
                    method="Nelder-Mead",
                    options={"maxiter": 60, "xatol": 2e-4, "fatol": 1e-4, "initial_simplex": simplex},
                )
                best_w = opt.x if opt.fun <= _obj(init) else init
                fit_clear, fit_mean = _eval_fit(best_w)
                if fit_clear < 0.001:
                    continue

                best_yaw = yaw0 if target_yaw is not None else yaw0 + float(best_w[2]) / rad
                best_xy = cav_center + best_w[:2] - _rot2d(best_yaw) @ perim_center
                R_place = rodrigues(support_n, best_yaw) @ R_base
                p_place = np.array(
                    [best_xy[0], best_xy[1], support_z + z_below + release_clearance_m],
                    dtype=np.float64,
                )

                score = 0.65 * min(1.0, fit_clear / 0.025) + 0.20 * min(
                    1.0, max(0.0, fit_mean) / 0.04
                ) + 0.15 * stability - 0.01 * abs(best_yaw)
                cand = self._bin_candidate(
                    "insert", Transform(p_place, R_place), T_rel_tcp, hand, env_pts,
                    support_z, rim_z, fit_clear, score, release_clearance_m,
                    preplace_height_m, retreat_dist_m,
                )
                if cand is not None:
                    out.append(cand)
        return out

    def _synth_support(
        self,
        obj: PerceivedObject,
        grasp: GraspCandidate,
        snapshot: SceneSnapshot,
        hand: HandSpec,
        env_pts: np.ndarray,
        target_object: PerceivedObject | None,
        target_xy: np.ndarray | None,
        region_bounds: tuple[np.ndarray, np.ndarray] | None,
        target_yaw: float | None,
        release_clearance_m: float,
        preplace_height_m: float,
        retreat_dist_m: float,
    ) -> list[PlaceCandidate]:
        """Place onto an elevated planar support (e.g., shelf) with ceiling-clearance check."""
        T_obj_g = _object_frame(obj)
        T_rel_tcp = T_obj_g.inv() @ grasp.pose
        # Keep the original resting pose as well as stable OBB faces. PCA axes of
        # a partially visible block can tilt significantly away from its true base.
        orients = self._stable_orientations(obj, T_obj_g, T_rel_tcp, UP, hand, target_yaw=0.0)
        geometry = _grasp_geometry(obj, float(snapshot.table_z_m))
        bottom = float(geometry.bbox_min[2])
        local_pts = _supported_points(geometry, T_obj_g)
        original = (T_obj_g.R, T_obj_g.p[2] - bottom, geometry.height_m, 0.8, 0.0)
        orients.insert(0, original)
        a_local = hand_local_basis(hand)[:, 0]
        candidates = []
        for R, _, _, stability, angle in orients:
            a = R @ T_rel_tcp.R @ a_local
            if abs(a[2]) > 0.45 and a[2] > -0.65:
                continue
            if any(np.dot(R[2], prev[0][2]) > 0.999 for prev in candidates):
                continue
            candidates.append((R, stability, angle))
        if not candidates:
            return []

        source = target_object.points if target_object is not None else snapshot.obstacle_points
        if len(source) < 25:
            source = env_pts
        planes = _detect_elevated_planes(source, float(snapshot.table_z_m))
        res = self.grid_res_m
        margin = self.collision_margin_m
        # If the base is hidden, allow for uncertainty in its inferred
        # height while crossing the lip. Sweep this higher pose too.
        lip_gap = min(2 * res, max(0., geometry.points[:, 2].min() - bottom))
        out: list[PlaceCandidate] = []
        for z, surface in planes:
            xy = surface[:, :2]
            # A narrow visible lip and matching overhead board delimit the
            # occluded interior. Only complete the measured common footprint.
            lo_xy, hi_xy = np.percentile(xy, [1, 99], axis=0)
            matching = [other_z for other_z, other in planes
                        if abs(other_z - z) > 3 * res and np.max(np.abs(
                            np.percentile(other[:, :2], [1, 99], axis=0) - [lo_xy, hi_xy]
                        )) < 5 * res]
            target_level = region_bounds is not None and len(region_bounds[0]) > 2
            if not target_level and matching and max(matching) < z:
                continue
            origin = xy.min(axis=0) - 4 * res
            indices = np.floor((xy - origin) / res).astype(int)
            mask = np.zeros(indices.max(axis=0) + 5, dtype=bool)
            mask[tuple(indices.T)] = True
            # Bridge local depth gaps without filling the entire outline of walls.
            mask = binary_closing(binary_dilation(mask), iterations=2)
            if np.linalg.matrix_rank(xy - xy.mean(axis=0)) < 2:
                continue
            outline = ConvexHull(xy)
            if matching and np.count_nonzero(mask) * res**2 < 0.7 * outline.volume:
                gx, gy = np.indices(mask.shape)
                mask[:] = True
                for a, b, c in outline.equations:
                    outside = a * (origin[0] + (gx + 0.5) * res) + b * (origin[1] + (gy + 0.5) * res) + c
                    mask[outside > 0] = False
            edt = distance_transform_edt(mask) * res
            if edt.max() < 0.5 * np.min(obj.obb_extents):
                continue
            # Infer shelf axes from the longest measured edge, including rotated shelves.
            hull = xy[outline.vertices]
            edges = hull - np.roll(hull, 1, axis=0)
            edge = edges[np.argmax(np.linalg.norm(edges, axis=1))]
            azimuth = math.atan2(edge[1], edge[0])
            directions = [azimuth + i * math.pi / 2 for i in range(4)]
            if region_bounds is not None:
                lo, hi = map(np.asarray, region_bounds)
                if len(lo) > 2 and not lo[2] <= z <= hi[2]:
                    continue
                gx, gy = np.indices(mask.shape)
                world = origin + (np.stack((gx, gy), axis=-1) + 0.5) * res
                edt[np.any((world < lo[:2]) | (world > hi[:2]), axis=2)] = 0

            preferred = target_xy
            if preferred is None:
                # Prefer a short insertion in line with the source, leaving
                # room for the fingers on either side of the payload.
                extent = np.linalg.norm(geometry.points[:, :2] - T_obj_g.p[:2], axis=1).max()
                inset = np.minimum(0.45 * (hi_xy - lo_xy), max(hand.palm_radius_m, extent) + 2 * margin)
                preferred = np.clip(T_obj_g.p[:2], lo_xy + inset, hi_xy - inset)
            spots = _spaced_maxima(
                edt, origin, res, preferred, 0.5 * float(np.min(obj.obb_extents)), 0.025, 8,
            )
            if not spots:
                continue

            # Check the hand against the support itself. Exclude the noisy deck
            # band only for the object whose lower face rests on this surface.
            nearby = env_pts[env_pts[:, 2] > z - hand.palm_radius_m]
            for R, stability, angle in candidates:
                approach = R @ T_rel_tcp.R @ a_local
                vertical = approach[2] <= -0.65
                if vertical and any(other_z > z for other_z in matching):
                    continue
                phi = math.atan2(approach[1], approach[0])
                yaws = []
                if target_yaw is not None:
                    yaws.append(target_yaw)
                else:
                    for direction in directions:
                        # For an off-center insertion, move the wrist away
                        # from the nearest side wall by one clearance margin
                        # per palm radius. Retain the straight option too.
                        tangent = np.array([-math.sin(direction), math.cos(direction)])
                        offset = (preferred - (lo_xy + hi_xy) / 2) @ tangent
                        if not vertical and abs(offset) > hand.palm_radius_m:
                            turn = math.atan2(margin, hand.palm_radius_m)
                            yaws.append(direction - phi + math.copysign(turn, offset))
                        yaws.append(direction - phi)
                for yaw in yaws:
                    rotation = rodrigues(UP, yaw) @ R
                    if vertical:
                        back = UP
                        axes = np.eye(3)[:, [2, 0, 1]]
                    else:
                        back = -(rotation @ T_rel_tcp.R @ a_local)
                        back[2] = 0
                        back = normalize(back)
                        axes = np.column_stack((back, np.cross(UP, back), UP))
                    projected = nearby @ axes
                    above = projected[nearby[:, 2] > z + 0.012]
                    if not vertical:
                        normals = np.array([[math.cos(d), math.sin(d)] for d in directions])
                        front = normals[np.argmax(normals @ back[:2])]
                        outer = float(np.max(xy @ front))
                    rotated = local_pts @ rotation.T
                    radius = float(np.max(np.linalg.norm(rotated[:, :2], axis=1)))
                    bounds = rotated @ axes
                    half = 0.5 * np.ptp(bounds, axis=0)
                    center_offset = axes @ (bounds.min(axis=0) + half)
                    below = -float(rotated[:, 2].min())
                    for spot, d in spots:
                        if d + res < radius:
                            continue
                        pos = np.r_[spot, z + below + release_clearance_m + (0 if vertical else lip_gap)]
                        obj_pose = Transform(pos, rotation)
                        tcp = obj_pose @ T_rel_tcp
                        # Move the whole carried object clear of the lip before
                        # reaching the shelf, and retract through the same opening.
                        travel = max(preplace_height_m, retreat_dist_m)
                        if not vertical:
                            depth = outer - spot @ front + max(radius, hand.palm_radius_m) + 2 * margin
                            travel = max(travel, depth / (front @ back[:2]))
                        if not _sweep_clear(above, axes, travel, [(pos + center_offset, axes * half)], margin):
                            continue
                        if not _sweep_clear(projected, axes, travel, _hand_boxes(tcp, hand), margin):
                            continue
                        outside = Transform(tcp.p + travel * back, tcp.R)
                        displacement = np.linalg.norm(outside.p - grasp.pose.p)
                        err = np.linalg.norm(spot - preferred)
                        lateral = 0.0
                        if not vertical:
                            shift = outside.p[:2] - (lo_xy + hi_xy) / 2
                            lateral = abs(shift @ [-front[1], front[0]])
                        score = (0.4 * stability + 0.2 * min(1.0, d / 0.05)
                                 - 0.05 * angle - 0.25 * displacement - 2 * err - 0.3 * lateral)
                        out.append(PlaceCandidate(
                            object_pose=obj_pose, tcp_pose=tcp, preplace_pose=outside,
                            retreat_pose=outside, mode="support", score=float(score),
                            clearance_m=float(max(0, d - radius)), support_z_m=z,
                        ))
                if out and angle == 0.0:
                    # A reachable opening preserves the observed resting face.
                    break
            if out:
                # Prefer the lowest reachable deck, including when its roof is visible.
                break
        return out

    def synthesize(
        self,
        obj: PerceivedObject,
        grasp: GraspCandidate,
        snapshot: SceneSnapshot,
        hand: HandSpec,
        *,
        mode: str = "upright",
        target_xy: np.ndarray | Sequence[float] | None = None,
        target_object: PerceivedObject | None = None,
        region_bounds: tuple[np.ndarray, np.ndarray] | None = None,
        target_yaw: float | None = None,
        release_clearance_m: float = 0.004,
        preplace_height_m: float = 0.08,
        retreat_dist_m: float = 0.08,
        max_candidates: int | None = None,
    ) -> list[PlaceCandidate]:
        """Return ranked placements, defaulting to 12 upright poses or 8 for other modes."""
        m = mode.strip().lower()
        if max_candidates is None:
            max_candidates = UPRIGHT_YAW_COUNT if m == "upright" else 8
        max_candidates = max(1, int(max_candidates))
        env_pts = _placement_obstacles(obj, snapshot)
        txy = (
            None
            if target_xy is None
            else np.asarray(target_xy, dtype=np.float64).reshape(2)
        )

        if m in ("pack", "insert") and target_object is None and len(snapshot.obstacle_points):
            bins = detected_containers(snapshot)
            if region_bounds is not None:
                lo, hi = [np.asarray(b)[:2] for b in region_bounds]
                bins = [b for b in bins if np.all((b.bbox_max[:2] > lo) & (b.bbox_min[:2] < hi))]
            if bins:
                if txy is None:
                    target_object = max(bins, key=lambda b: np.prod(b.footprint_xy))
                else:
                    target_object = min(bins, key=lambda b: np.linalg.norm(b.obb_center[:2] - txy))

        if m == "upright":
            cands = self._synth_upright(
                obj,
                grasp,
                snapshot,
                hand,
                env_pts,
                txy,
                target_yaw,
                release_clearance_m,
                preplace_height_m,
                retreat_dist_m,
                max_candidates,
            )
        elif m == "stack":
            cands = self._synth_stack(
                obj,
                grasp,
                snapshot,
                hand,
                env_pts,
                target_object,
                txy,
                target_yaw,
                release_clearance_m,
                preplace_height_m,
                retreat_dist_m,
            )
        elif m == "pack":
            cands = self._synth_pack(
                obj,
                grasp,
                snapshot,
                hand,
                env_pts,
                target_object,
                txy,
                region_bounds,
                target_yaw,
                release_clearance_m,
                preplace_height_m,
                retreat_dist_m,
            )
        elif m == "insert":
            cands = self._synth_insert(
                obj,
                grasp,
                snapshot,
                hand,
                env_pts,
                target_object,
                txy,
                target_yaw,
                release_clearance_m,
                preplace_height_m,
                retreat_dist_m,
            )
        elif m == "support":
            cands = self._synth_support(
                obj,
                grasp,
                snapshot,
                hand,
                env_pts,
                target_object,
                txy,
                region_bounds,
                target_yaw,
                release_clearance_m,
                preplace_height_m,
                retreat_dist_m,
            )
        else:
            raise ValueError(
                f"unknown placement mode {mode!r}; expected upright|stack|pack|insert|support"
            )

        cands.sort(key=lambda c: -c.score)
        return cands[:max_candidates]
