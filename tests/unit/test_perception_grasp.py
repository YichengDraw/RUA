"""Unit tests for RUA zero-privilege perception, 6-DoF grasp, and stable placement."""

from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace

import numpy as np
import pytest

from rua.engine import UniversalGraspPlaceEngine
from rua.grasp import GraspSynthesizer, PlaceSynthesizer
from rua.hal.contract import CameraFrame, RobotObservation
from rua.perception import (
    OpenVocabGrounder,
    ScenePerceiver,
    denoise_pointcloud,
    estimate_normals,
    estimate_table_plane,
    mask_robot_points,
    segment_objects,
    unproject_camera,
)
from rua.types import (
    GraspCandidate,
    HandSpec,
    PerceivedObject,
    SceneSnapshot,
    Transform,
    normalize,
    rodrigues,
)


def _parallel_hand() -> HandSpec:
    return HandSpec(
        kind="parallel_jaw",
        tcp_offset=np.array([0.0, 0.0, 0.10]),
        approach_axis=np.array([0.0, 0.0, 1.0]),
        closing_axis=np.array([0.0, 1.0, 0.0]),
        max_aperture_m=0.085,
        min_aperture_m=0.004,
        pad_depth_m=0.042,
        pad_width_m=0.020,
        palm_radius_m=0.036,
    )


def _five_finger_hand() -> HandSpec:
    return HandSpec(
        kind="multi_finger",
        tcp_offset=np.array([0.0, 0.0, 0.09]),
        approach_axis=np.array([0.0, 0.0, 1.0]),
        closing_axis=np.array([0.0, 1.0, 0.0]),
        max_aperture_m=0.11,
        min_aperture_m=0.01,
        pad_depth_m=0.045,
        pad_width_m=0.050,
        digit_groups=((0, 1), (2, 3), (4, 5), (6, 7), (8, 9)),
        thumb_group=0,
        palm_radius_m=0.042,
    )


def _sample_box_surface(
    center: np.ndarray,
    extents: np.ndarray,
    R: np.ndarray | None = None,
    step: float = 0.005,
    faces: str = "all",
) -> tuple[np.ndarray, np.ndarray]:
    """Sample surface points and exact outward normals of an oriented box."""
    rot = np.eye(3) if R is None else np.asarray(R, dtype=np.float64)
    hx, hy, hz = 0.5 * np.asarray(extents, dtype=np.float64)
    xs = np.linspace(-hx, hx, max(3, int(round(2 * hx / step)) + 1))
    ys = np.linspace(-hy, hy, max(3, int(round(2 * hy / step)) + 1))
    zs = np.linspace(-hz, hz, max(3, int(round(2 * hz / step)) + 1))

    pts_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []

    def _add_face(a, b, fixed_axis: int, fixed_val: float, n_local: list[float]) -> None:
        aa, bb = np.meshgrid(a, b, indexing="ij")
        p = np.zeros((aa.size, 3), dtype=np.float64)
        axes = [i for i in range(3) if i != fixed_axis]
        p[:, axes[0]] = aa.ravel()
        p[:, axes[1]] = bb.ravel()
        p[:, fixed_axis] = fixed_val
        pts_list.append(p)
        nrm_list.append(np.repeat(np.array([n_local], dtype=np.float64), len(p), axis=0))

    _add_face(xs, ys, 2, hz, [0, 0, 1])
    if faces == "all":
        _add_face(xs, ys, 2, -hz, [0, 0, -1])
    _add_face(ys, zs, 0, hx, [1, 0, 0])
    _add_face(ys, zs, 0, -hx, [-1, 0, 0])
    _add_face(xs, zs, 1, hy, [0, 1, 0])
    _add_face(xs, zs, 1, -hy, [0, -1, 0])

    p_loc = np.vstack(pts_list)
    n_loc = np.vstack(nrm_list)
    p_world = p_loc @ rot.T + np.asarray(center, dtype=np.float64)[None, :]
    n_world = n_loc @ rot.T
    return p_world, n_world


def _sample_cylinder_surface(
    center_xy: tuple[float, float],
    z_min: float,
    z_max: float,
    radius: float,
    step: float = 0.005,
) -> np.ndarray:
    n_th = max(24, int(round(2 * math.pi * radius / step)))
    n_z = max(6, int(round((z_max - z_min) / step)))
    th = np.linspace(0, 2 * math.pi, n_th, endpoint=False)
    zs = np.linspace(z_min, z_max, n_z)
    tt, zz = np.meshgrid(th, zs, indexing="ij")
    side = np.column_stack(
        (
            center_xy[0] + radius * np.cos(tt.ravel()),
            center_xy[1] + radius * np.sin(tt.ravel()),
            zz.ravel(),
        )
    )
    # Top cap
    rs = np.linspace(0.0, radius, max(4, int(round(radius / step))))
    tt2, rr2 = np.meshgrid(th, rs, indexing="ij")
    cap = np.column_stack(
        (
            center_xy[0] + rr2.ravel() * np.cos(tt2.ravel()),
            center_xy[1] + rr2.ravel() * np.sin(tt2.ravel()),
            np.full(tt2.size, z_max),
        )
    )
    return np.vstack((side, cap))


def _sample_hollow_bowl(
    center_xy: tuple[float, float],
    z_min: float,
    height: float,
    r_inner: float,
    r_outer: float,
    step: float = 0.005,
) -> np.ndarray:
    n_th = max(36, int(round(2 * math.pi * r_outer / step)))
    n_z = max(8, int(round(height / step)))
    th = np.linspace(0, 2 * math.pi, n_th, endpoint=False)
    zs = np.linspace(z_min, z_min + height, n_z)
    tt, zz = np.meshgrid(th, zs, indexing="ij")
    outer = np.column_stack(
        (
            center_xy[0] + r_outer * np.cos(tt.ravel()),
            center_xy[1] + r_outer * np.sin(tt.ravel()),
            zz.ravel(),
        )
    )
    inner = np.column_stack(
        (
            center_xy[0] + r_inner * np.cos(tt.ravel()),
            center_xy[1] + r_inner * np.sin(tt.ravel()),
            zz.ravel(),
        )
    )
    # Rim lip + bottom floor
    rs_lip = np.linspace(r_inner, r_outer, 3)
    tt_l, rr_l = np.meshgrid(th, rs_lip, indexing="ij")
    lip = np.column_stack(
        (
            center_xy[0] + rr_l.ravel() * np.cos(tt_l.ravel()),
            center_xy[1] + rr_l.ravel() * np.sin(tt_l.ravel()),
            np.full(tt_l.size, z_min + height),
        )
    )
    rs_bot = np.linspace(0.0, r_inner, max(4, int(round(r_inner / step))))
    tt_b, rr_b = np.meshgrid(th, rs_bot, indexing="ij")
    bottom = np.column_stack(
        (
            center_xy[0] + rr_b.ravel() * np.cos(tt_b.ravel()),
            center_xy[1] + rr_b.ravel() * np.sin(tt_b.ravel()),
            np.full(tt_b.size, z_min + 0.004),
        )
    )
    return np.vstack((outer, inner, lip, bottom))


def _sample_hollow_rect_bin(
    center_xy: tuple[float, float],
    z_min: float,
    height: float,
    outer_xy: tuple[float, float],
    wall: float,
    yaw: float = 0.0,
    step: float = 0.004,
) -> np.ndarray:
    """Sample a rectangular hollow slot/bin rotated by ``yaw``."""
    ox, oy = outer_xy
    ix, iy = ox - 2 * wall, oy - 2 * wall
    xs = np.linspace(-ox / 2, ox / 2, max(6, int(round(ox / step)) + 1))
    ys = np.linspace(-oy / 2, oy / 2, max(6, int(round(oy / step)) + 1))
    zs = np.linspace(z_min, z_min + height, max(5, int(round(height / step)) + 1))

    pts: list[np.ndarray] = []
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    in_wall = (np.abs(xx) >= ix / 2) | (np.abs(yy) >= iy / 2)
    wx, wy = xx[in_wall], yy[in_wall]
    for z in zs:
        pts.append(np.column_stack((wx, wy, np.full_like(wx, z))))
    # Floor inside cavity
    fx, fy = xx[~in_wall], yy[~in_wall]
    pts.append(np.column_stack((fx, fy, np.full_like(fx, z_min + 0.003))))

    arr = np.vstack(pts)
    R = rodrigues(np.array([0.0, 0.0, 1.0]), yaw)
    arr = arr @ R.T
    arr[:, 0] += center_xy[0]
    arr[:, 1] += center_xy[1]
    return arr


def _make_object(
    object_id: str,
    pts: np.ndarray,
    *,
    normals: np.ndarray | None = None,
    rgb: tuple[float, float, float] = (180.0, 60.0, 60.0),
    color_name: str = "red",
    obb_axes: np.ndarray | None = None,
    obb_center: np.ndarray | None = None,
    obb_extents: np.ndarray | None = None,
) -> PerceivedObject:
    nrm = normals if normals is not None else estimate_normals(pts, k=min(12, len(pts)))
    if obb_axes is None or obb_center is None or obb_extents is None:
        seg = segment_objects(
            pts,
            np.repeat(np.array([rgb], dtype=np.float64), len(pts), axis=0),
            cluster_radius=0.5,
            min_points=3,
        )[0]
        obb_axes = seg.obb_axes if obb_axes is None else obb_axes
        obb_center = seg.obb_center if obb_center is None else obb_center
        obb_extents = seg.obb_extents if obb_extents is None else obb_extents
    return PerceivedObject(
        object_id=object_id,
        points=pts,
        normals=nrm,
        centroid=pts.mean(axis=0),
        bbox_min=pts.min(axis=0),
        bbox_max=pts.max(axis=0),
        obb_center=obb_center,
        obb_axes=obb_axes,
        obb_extents=obb_extents,
        mean_rgb=np.array(rgb, dtype=np.float64),
        color_name=color_name,
    )


def _render_noisy_camera_rgbd(
    name: str,
    cam_pos: np.ndarray,
    look_at: np.ndarray,
    table_z: float,
    boxes: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int]]],
    *,
    robot_capsule: tuple[np.ndarray, np.ndarray, float] | None = None,
    rng: np.random.Generator,
    noise_std_m: float = 0.0015,
    flying_pixel_frac: float = 0.015,
    dropout_frac: float = 0.02,
) -> CameraFrame:
    """Render a realistic noisy pinhole RGB-D image from an arbitrary calibrated camera pose."""
    H, W = 120, 160
    fx = fy = 220.0
    cx, cy = W / 2.0 - 0.5, H / 2.0 - 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    cam_pos = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    z_axis = normalize(np.asarray(look_at, dtype=np.float64).reshape(3) - cam_pos)
    up_hint = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    x_axis = normalize(np.cross(z_axis, up_hint))
    y_axis = normalize(np.cross(z_axis, x_axis))  # image +v points down
    R_wc = np.column_stack((x_axis, y_axis, z_axis))
    T_wc = np.eye(4, dtype=np.float64)
    T_wc[:3, :3] = R_wc
    T_wc[:3, 3] = cam_pos

    vv, uu = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    dirs_cam = np.stack(((uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)), axis=-1)
    dirs_w = dirs_cam @ R_wc.T  # optical depth z_c == ray parameter t!
    dx, dy, dz = dirs_w[..., 0], dirs_w[..., 1], dirs_w[..., 2]

    # Intersect tabletop plane z = table_z
    depth = np.full((H, W), 2.5, dtype=np.float64)
    down_hit = dz < -1e-4
    t_table = np.where(down_hit, (table_z - cam_pos[2]) / np.where(down_hit, dz, -1.0), 2.5)
    valid_table = down_hit & (t_table > 0.05) & (t_table < 2.2)
    depth[valid_table] = t_table[valid_table]
    rgb = np.full((H, W, 3), (175, 165, 150), dtype=np.uint8)

    # Rasterize axis-aligned boxes via exact ray-AABB slab intersection
    for bmin, bmax, color in boxes:
        eps = 1e-12
        t0x = (bmin[0] - cam_pos[0]) / np.where(np.abs(dx) > eps, dx, eps)
        t1x = (bmax[0] - cam_pos[0]) / np.where(np.abs(dx) > eps, dx, eps)
        t0y = (bmin[1] - cam_pos[1]) / np.where(np.abs(dy) > eps, dy, eps)
        t1y = (bmax[1] - cam_pos[1]) / np.where(np.abs(dy) > eps, dy, eps)
        t0z = (bmin[2] - cam_pos[2]) / np.where(np.abs(dz) > eps, dz, eps)
        t1z = (bmax[2] - cam_pos[2]) / np.where(np.abs(dz) > eps, dz, eps)
        tmin = np.maximum(np.maximum(np.minimum(t0x, t1x), np.minimum(t0y, t1y)), np.minimum(t0z, t1z))
        tmax = np.minimum(np.minimum(np.maximum(t0x, t1x), np.maximum(t0y, t1y)), np.maximum(t0z, t1z))
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < depth)
        depth[hit] = tmin[hit]
        rgb[hit] = color

    # Optional robot link in camera view (rendered as capsule surface)
    if robot_capsule is not None:
        p0, p1, rad = robot_capsule
        seg = p1 - p0
        seg_sq = float(np.dot(seg, seg)) + 1e-12
        # Sample 12 spheres along capsule for exact multi-view ray-sphere intersection
        for frac in np.linspace(0.0, 1.0, 12):
            sc = p0 + frac * seg
            oc = cam_pos - sc
            a_q = np.sum(dirs_w**2, axis=-1)
            b_q = 2.0 * np.sum(dirs_w * oc[None, None, :], axis=-1)
            c_q = float(np.dot(oc, oc)) - rad**2
            disc = b_q**2 - 4.0 * a_q * c_q
            hit_s = disc >= 0.0
            t_s = np.where(hit_s, (-b_q - np.sqrt(np.maximum(0.0, disc))) / (2.0 * a_q), 9.9)
            near_s = hit_s & (t_s > 0.05) & (t_s < depth)
            depth[near_s] = t_s[near_s]
            rgb[near_s] = (70, 75, 82)

    # Add realistic ToF/stereo Gaussian noise
    depth = depth + rng.normal(0.0, noise_std_m, size=depth.shape)
    # Inject flying pixels (wild depth jumps)
    n_fly = int(H * W * flying_pixel_frac)
    fly_v = rng.integers(0, H, size=n_fly)
    fly_u = rng.integers(0, W, size=n_fly)
    depth[fly_v, fly_u] += rng.choice([-1.0, 1.0], size=n_fly) * rng.uniform(0.12, 0.35, size=n_fly)
    # Inject zero-depth dropouts
    n_drop = int(H * W * dropout_frac)
    drop_v = rng.integers(0, H, size=n_drop)
    drop_u = rng.integers(0, W, size=n_drop)
    depth[drop_v, drop_u] = 0.0

    depth = np.maximum(depth, 0.0).astype(np.float32)
    return CameraFrame(
        name=name,
        rgb=rgb,
        depth_m=depth,
        intrinsics=K,
        extrinsics=T_wc,
        frame="world",
        timestamp_ns=1_000_000,
    )


# ---------------------------------------------------------------------------
# 1. Perception Pipeline Tests
# ---------------------------------------------------------------------------


def test_perception_pipeline_noisy_rgbd_self_mask_table_cluster_ground():
    rng = np.random.default_rng(42)
    table_z_true = 0.025
    red_box = (np.array([0.32, 0.08, table_z_true]), np.array([0.38, 0.14, table_z_true + 0.055]), (215, 42, 42))
    blue_tall = (np.array([0.46, -0.09, table_z_true]), np.array([0.51, -0.04, table_z_true + 0.12]), (40, 88, 220))
    green_box = (np.array([0.36, -0.02, table_z_true]), np.array([0.42, 0.03, table_z_true + 0.045]), (48, 185, 65))
    robot_cap = (np.array([0.16, -0.18, 0.20]), np.array([0.28, -0.08, 0.16]), 0.030)

    frame_over = _render_noisy_camera_rgbd(
        "overhead",
        np.array([0.40, 0.0, 0.85]),
        np.array([0.40, 0.0, table_z_true]),
        table_z_true,
        [red_box, blue_tall, green_box],
        robot_capsule=robot_cap,
        rng=rng,
    )
    frame_front = _render_noisy_camera_rgbd(
        "front",
        np.array([0.05, 0.0, 0.55]),
        np.array([0.42, 0.0, table_z_true + 0.04]),
        table_z_true,
        [red_box, blue_tall, green_box],
        robot_capsule=robot_cap,
        rng=rng,
    )
    frame = frame_over

    # Verify wrist-frame unprojection transform too
    wrist_pose = Transform(np.array([0.1, 0.2, 0.3]), rodrigues(np.array([0.0, 0.0, 1.0]), 0.5))
    wrist_frame = CameraFrame(
        name="wrist_cam",
        rgb=np.full((8, 8, 3), 200, dtype=np.uint8),
        depth_m=np.full((8, 8), 0.5, dtype=np.float32),
        intrinsics=np.array([[100.0, 0.0, 3.5], [0.0, 100.0, 3.5], [0.0, 0.0, 1.0]]),
        extrinsics=np.eye(4),
        frame="wrist",
        timestamp_ns=1_000_000,
    )
    w_pts, w_rgb = unproject_camera(wrist_frame, wrist_pose=wrist_pose)
    assert len(w_pts) == 64 and w_rgb.shape == (64, 3)
    expected_center = wrist_pose.apply(np.array([0.0, 0.0, 0.5]))
    assert np.linalg.norm(w_pts.mean(axis=0) - expected_center) < 1e-6

    # Raw unprojection skips zero-depth dropouts
    pts_raw, cols_raw = unproject_camera(frame)
    assert len(pts_raw) < frame.depth_m.size
    assert np.all(np.isfinite(pts_raw))

    # Robot capsule self-masking removes all robot points
    pts_masked, cols_masked = mask_robot_points(
        pts_raw, cols_raw, capsules_world=[robot_cap], margin_m=0.025
    )
    assert len(pts_masked) < len(pts_raw)

    # Denoising strips NaN rows and flying pixels
    bad_pts = np.vstack((pts_masked, np.array([[np.nan, 0.0, 0.0], [0.4, 0.0, 0.65]])))
    bad_cols = np.vstack((cols_masked, np.array([[0.0, 0.0, 0.0], [255.0, 255.0, 255.0]])))
    pts_clean, cols_clean = denoise_pointcloud(bad_pts, bad_cols, voxel_size=0.004, sor_k=8, sor_std=2.0)
    assert np.all(np.isfinite(pts_clean))
    # Flying pixel at z=0.65m must be stripped
    assert float(np.max(pts_clean[:, 2])) < 0.25

    # Table plane RANSAC recovers table_z within < 3 mm
    tz, tn, above_mask = estimate_table_plane(pts_clean, dist_thresh=0.006, rng=np.random.default_rng(7))
    assert abs(tz - table_z_true) < 0.003
    assert float(tn[2]) > 0.995
    assert int(np.count_nonzero(above_mask)) > 100

    # Outward normals point toward overhead camera (+Z)
    normals = estimate_normals(pts_clean[above_mask], k=12, view_origin=np.array([0.40, 0.0, 0.85]))
    assert normals.shape == pts_clean[above_mask].shape
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-6)
    assert float(np.mean(normals[:, 2] > 0.0)) > 0.70

    # End-to-end ScenePerceiver fuses multi-camera observation, masks robot, segments 3 objects
    obs = RobotObservation(
        timestamp_ns=1_000_000,
        q=np.zeros(6),
        dq=np.zeros(6),
        cameras=(frame_over, frame_front),
    )
    perceiver = ScenePerceiver(grounder=OpenVocabGrounder(enable_vfm=True))
    snap = perceiver.perceive(obs, capsules_world=[robot_cap], rng=np.random.default_rng(7))

    assert abs(snap.table_z_m - table_z_true) < 0.003
    assert len(snap.objects) == 3
    colors_found = {o.color_name for o in snap.objects}
    assert {"red", "blue", "green"} <= colors_found

    # Natural language grounding (color, shape, spatial relations)
    o_red = perceiver.resolve_query(snap, "red block", rgb_frames=(frame,))
    assert o_red.color_name == "red"
    assert abs(o_red.centroid[0] - 0.35) < 0.015 and abs(o_red.centroid[1] - 0.11) < 0.015

    o_tall = perceiver.resolve_query(snap, "tall blue object")
    assert o_tall.color_name == "blue"

    o_left = perceiver.resolve_query(snap, "leftmost object")
    assert o_left.color_name == "red"  # +Y = 0.11 is leftmost

    o_between = perceiver.resolve_query(snap, "object between red and blue")
    assert o_between.color_name == "green"


# ---------------------------------------------------------------------------
# 2. GraspSynthesizer 6-DoF Tests (a)-(e)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("yaw_deg, top_only", [(0, True), (45, False)])
def test_short_pad_noisy_square_engages_midheight_across_flat_faces(yaw_deg, top_only):
    """Isolated depth jumps must not shift the target or favor the diagonal."""
    rng = np.random.default_rng(32)
    center = np.array([0.42, -0.04, 0.030])
    rotation = rodrigues(np.array([0, 0, 1.0]), math.radians(yaw_deg))
    points, normals = _sample_box_surface(center, np.array([0.052, 0.052, 0.060]), R=rotation)
    if top_only:
        visible = normals[:, 2] > 0.9
        points, normals = points[visible], normals[visible]
    points += rng.normal(0, 0.001, points.shape)
    points[::60] += np.array([0.060, -0.040, 0.085])
    obj = _make_object("square", points, normals=normals)
    snap = SceneSnapshot(
        timestamp_ns=1, table_z_m=0.0, table_normal=np.array([0.0, 0.0, 1.0]),
        objects=(obj,), obstacle_points=np.empty((0, 3)), all_scene_points=points,
    )
    hand = replace(_parallel_hand(), max_aperture_m=0.076, pad_depth_m=0.008)
    best = GraspSynthesizer().synthesize(obj, snap, hand, rng=rng)[0]
    np.testing.assert_allclose(best.pose.p, center, atol=0.003)
    assert (best.pose.R @ hand.approach_axis)[2] < -0.99
    closing = best.pose.R @ hand.closing_axis
    assert np.max(np.abs(rotation[:, :2].T @ closing)) > 0.99
    width = np.ptp(np.percentile(points @ closing, [4, 96]))
    assert best.width_m - width > 0.010


def test_grasp_a_tilted_box_6dof_antipodal():
    """(a) Tilted box yields true 6-DoF tilted antipodal grasp aligned with tilted faces."""
    tilt_deg = 35.0
    R_tilt = rodrigues(np.array([0.0, 1.0, 0.0]), math.radians(tilt_deg))
    center = np.array([0.40, 0.0, 0.085])
    ext = np.array([0.052, 0.052, 0.10])
    pts, nrm = _sample_box_surface(center, ext, R=R_tilt, step=0.006)
    obj = _make_object(
        "tilted_box",
        pts,
        normals=nrm,
        obb_axes=R_tilt,
        obb_center=center,
        obb_extents=ext,
    )
    snap = SceneSnapshot(
        timestamp_ns=1,
        table_z_m=0.0,
        table_normal=np.array([0.0, 0.0, 1.0]),
        objects=(obj,),
        obstacle_points=np.empty((0, 3)),
        all_scene_points=pts,
    )
    hand = _parallel_hand()
    synth = GraspSynthesizer()
    grasps = synth.synthesize(obj, snap, hand, strategy_filter="antipodal_6dof", rng=np.random.default_rng(1))
    assert len(grasps) >= 1
    best = grasps[0]
    assert best.strategy == "antipodal_6dof"
    assert best.antipodal_score > 0.85

    a_world = best.pose.R @ normalize(hand.approach_axis)
    c_world = best.pose.R @ normalize(hand.closing_axis)
    # Must be genuinely 6-DoF tilted (either approach or closing axis tilted from world axes)
    tilt_from_down = math.degrees(math.acos(np.clip(float(np.dot(a_world, [0, 0, -1])), -1.0, 1.0)))
    assert tilt_from_down > 18.0
    # Closing axis aligns with one of the tilted box's face normals
    align = max(abs(float(np.dot(c_world, R_tilt[:, k]))) for k in range(3))
    assert align > 0.90


def test_grasp_b_cluttered_cubes_swept_collision_rejects_blocked_side():
    """(b) Two cubes separated by 1.5 cm: X-closing grasp REJECTED, orthogonal Y-closing WINS."""
    ext = np.array([0.050, 0.050, 0.050])
    c_a = np.array([0.40, 0.0, 0.025])
    # 1.5 cm gap between Cube A (x_max=0.425) and Cube B (x_min=0.440)
    c_b = np.array([0.465, 0.0, 0.025])
    pts_a, nrm_a = _sample_box_surface(c_a, ext, step=0.005)
    pts_b, nrm_b = _sample_box_surface(c_b, ext, step=0.005)

    obj_a = _make_object("cube_a", pts_a, normals=nrm_a, obb_axes=np.eye(3), obb_center=c_a, obb_extents=ext)
    obj_b = _make_object("cube_b", pts_b, normals=nrm_b, obb_axes=np.eye(3), obb_center=c_b, obb_extents=ext)
    snap = SceneSnapshot(
        timestamp_ns=1,
        table_z_m=0.0,
        table_normal=np.array([0.0, 0.0, 1.0]),
        objects=(obj_a, obj_b),
        obstacle_points=np.empty((0, 3)),
        all_scene_points=np.vstack((pts_a, pts_b)),
    )
    hand = _parallel_hand()
    grasps = GraspSynthesizer().synthesize(obj_a, snap, hand, rng=np.random.default_rng(2))
    assert len(grasps) >= 1

    # Verify NO returned grasp closes along the blocked X-axis into Cube B
    for g in grasps:
        c_world = g.pose.R @ normalize(hand.closing_axis)
        assert abs(float(c_world[0])) < 0.65, f"blocked X-axis grasp survived: c={c_world}"

    # Winning grasp closes cleanly along the free Y-axis
    c_best = grasps[0].pose.R @ normalize(hand.closing_axis)
    assert abs(float(c_best[1])) > 0.90


def test_grasp_c_tall_object_under_low_shelf_ceiling_picks_side_pinch():
    """(c) Tall object under low shelf ceiling: top-down REJECTED, side_pinch WINS."""
    obj_pts = _sample_cylinder_surface((0.40, 0.0), 0.002, 0.145, radius=0.024, step=0.005)
    obj = _make_object("tall_can", obj_pts)

    # Low shelf ceiling 3.5 cm above object top (z = 0.18 m)
    xs = np.linspace(0.25, 0.55, 31)
    ys = np.linspace(-0.15, 0.15, 31)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    ceiling = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, 0.180)))

    snap = SceneSnapshot(
        timestamp_ns=1,
        table_z_m=0.0,
        table_normal=np.array([0.0, 0.0, 1.0]),
        objects=(obj,),
        obstacle_points=ceiling,
        all_scene_points=np.vstack((obj_pts, ceiling)),
    )
    hand = _parallel_hand()
    synth = GraspSynthesizer()

    # Explicitly check top_pinch is completely rejected by shelf ceiling collision
    top_only = synth.synthesize(obj, snap, hand, strategy_filter="top_pinch")
    assert len(top_only) == 0

    # Auto synthesis picks horizontal side_pinch cleanly clearing table & shelf
    grasps = synth.synthesize(obj, snap, hand, strategy_filter="auto", rng=np.random.default_rng(3))
    assert len(grasps) >= 1
    best = grasps[0]
    assert best.strategy in ("side_pinch", "antipodal_6dof")
    a_world = best.pose.R @ normalize(hand.approach_axis)
    assert abs(float(a_world[2])) < 0.35  # horizontal side approach
    assert best.pose.p[2] < 0.14 and best.pregrasp_pose.p[2] < 0.15
    # Verify explicit side_pinch filter works directly
    side_only = synth.synthesize(obj, snap, hand, strategy_filter="side_pinch")
    assert len(side_only) >= 1 and side_only[0].strategy == "side_pinch"


def test_grasp_d_wide_hollow_bowl_wins_rim_pinch():
    """(d) Wide hollow bowl larger than max_aperture_m: rim_pinch WINS."""
    bowl_pts = _sample_hollow_bowl(
        (0.42, 0.05), z_min=0.0, height=0.075, r_inner=0.056, r_outer=0.066, step=0.005
    )
    bowl = _make_object("wide_bowl", bowl_pts, rgb=(220, 220, 220), color_name="white")
    snap = SceneSnapshot(
        timestamp_ns=1,
        table_z_m=0.0,
        table_normal=np.array([0.0, 0.0, 1.0]),
        objects=(bowl,),
        obstacle_points=np.empty((0, 3)),
        all_scene_points=bowl_pts,
    )
    hand = _parallel_hand()  # max_aperture_m = 0.085 < bowl outer diam 0.132!
    grasps = GraspSynthesizer().synthesize(bowl, snap, hand, rng=np.random.default_rng(4))
    assert len(grasps) >= 1
    best = grasps[0]
    assert best.strategy == "rim_pinch"
    assert best.width_m <= hand.max_aperture_m
    # TCP must lie on the rim ring (radius ~0.061m from bowl center)
    r_tcp = float(np.linalg.norm(best.pose.p[:2] - np.array([0.42, 0.05])))
    assert 0.050 < r_tcp < 0.072


def test_grasp_e_five_finger_hand_enveloping():
    """(e) 5-finger HandSpec synthesizes palm-aligned enveloping grasp as top strategy."""
    bottle_pts = _sample_cylinder_surface((0.40, 0.0), 0.002, 0.14, radius=0.030, step=0.006)
    bottle = _make_object("bottle", bottle_pts)
    snap = SceneSnapshot(
        timestamp_ns=1,
        table_z_m=0.0,
        table_normal=np.array([0.0, 0.0, 1.0]),
        objects=(bottle,),
        obstacle_points=np.empty((0, 3)),
        all_scene_points=bottle_pts,
    )
    hand = _five_finger_hand()
    grasps = GraspSynthesizer().synthesize(bottle, snap, hand, rng=np.random.default_rng(5))
    assert len(grasps) >= 1
    assert grasps[0].strategy == "enveloping"
    assert grasps[0].clearance_score > 0.3


# ---------------------------------------------------------------------------
# 3. PlaceSynthesizer General 5-Mode Tests
# ---------------------------------------------------------------------------


def test_place_upright_exact_relative_grasp_transfer():
    """Mode 1: upright orients widest/lowest-COM face flat with exact SE(3) TCP transfer."""
    # Flat slab standing awkwardly on its narrow end, tilted by 25 deg
    ext = np.array([0.090, 0.065, 0.032])
    R_init = rodrigues(np.array([1.0, 0.0, 0.0]), math.radians(65.0))
    c_init = np.array([0.35, -0.10, 0.055])
    pts, nrm = _sample_box_surface(c_init, ext, R=R_init, step=0.006)
    obj = _make_object("slab", pts, normals=nrm, obb_axes=R_init, obb_center=c_init, obb_extents=ext)
    snap = SceneSnapshot(
        timestamp_ns=1,
        table_z_m=0.0,
        table_normal=np.array([0.0, 0.0, 1.0]),
        objects=(obj,),
        obstacle_points=np.empty((0, 3)),
        all_scene_points=pts,
    )
    hand = _parallel_hand()
    grasp = GraspSynthesizer().synthesize(obj, snap, hand, rng=np.random.default_rng(6))[0]

    target_xy = np.array([0.45, 0.12])
    places = PlaceSynthesizer().synthesize(
        obj, grasp, snap, hand, mode="upright", target_xy=target_xy
    )
    assert len(places) >= 1
    best = places[0]
    assert best.mode == "upright"
    assert abs(best.support_z_m - 0.0) < 1e-4
    assert np.linalg.norm(best.object_pose.p[:2] - target_xy) < 1e-6

    # Minor extent (0.032, column 2 of obb_axes) must now be vertical (lowest COM)
    minor_axis_world = best.object_pose.R[:, 2]
    assert abs(float(minor_axis_world[2])) > 0.98
    assert best.object_pose.p[2] < 0.025  # half of 0.032 + 0.004 release clearance

    # Verify exact rigid relative grasp transform: T_tcp_place == T_obj_place @ T_obj_grasp^-1 @ T_tcp_grasp
    T_obj_grasp = Transform(obj.obb_center, obj.obb_axes)
    expected_tcp = best.object_pose @ T_obj_grasp.inv() @ grasp.pose
    assert np.allclose(best.tcp_pose.as_matrix(), expected_tcp.as_matrix(), atol=1e-9)
    assert best.preplace_pose.p[2] > best.tcp_pose.p[2] + 0.04


def test_place_stack_centers_on_base_top_surface():
    """Mode 2: stack places held cube stably centered on target object's top face."""
    c_held = np.array([0.30, -0.10, 0.022])
    ext_held = np.array([0.044, 0.044, 0.044])
    pts_held, nrm_held = _sample_box_surface(c_held, ext_held, step=0.005)
    held = _make_object("held_cube", pts_held, normals=nrm_held, obb_axes=np.eye(3), obb_center=c_held, obb_extents=ext_held)

    c_base = np.array([0.44, 0.08, 0.030])
    ext_base = np.array([0.070, 0.070, 0.060])
    pts_base, nrm_base = _sample_box_surface(c_base, ext_base, step=0.005)
    base = _make_object("base_block", pts_base, normals=nrm_base, obb_axes=np.eye(3), obb_center=c_base, obb_extents=ext_base)

    snap = SceneSnapshot(
        timestamp_ns=1,
        table_z_m=0.0,
        table_normal=np.array([0.0, 0.0, 1.0]),
        objects=(held, base),
        obstacle_points=np.empty((0, 3)),
        all_scene_points=np.vstack((pts_held, pts_base)),
    )
    hand = _parallel_hand()
    grasp = GraspSynthesizer().synthesize(held, snap, hand, strategy_filter="top_pinch")[0]
    places = PlaceSynthesizer().synthesize(
        held, grasp, snap, hand, mode="stack", target_object=base
    )
    assert len(places) >= 1
    best = places[0]
    assert best.mode == "stack"
    assert abs(best.support_z_m - 0.060) < 0.004
    assert np.linalg.norm(best.object_pose.p[:2] - c_base[:2]) < 0.005
    assert abs(best.object_pose.p[2] - (0.060 + 0.022 + 0.004)) < 0.005
    assert best.preplace_pose.p[2] > best.tcp_pose.p[2] + 0.05


def test_place_pack_finds_free_gap_in_cluttered_tray():
    """Mode 3: pack builds 2D occupancy + EDT and finds collision-free gap in cluttered tray."""
    c_held = np.array([0.15, 0.0, 0.020])
    ext_held = np.array([0.042, 0.042, 0.040])
    pts_held, nrm_held = _sample_box_surface(c_held, ext_held, step=0.005)
    held = _make_object("item", pts_held, normals=nrm_held, obb_axes=np.eye(3), obb_center=c_held, obb_extents=ext_held)

    # Tray region x in [0.30, 0.56], y in [-0.13, 0.13] cluttered in 3 quadrants,
    # leaving ONLY the (+x, +y) quadrant around (0.49, 0.06) open!
    clutter_boxes = [
        (np.array([0.36, -0.06, 0.025]), np.array([0.09, 0.09, 0.05])),
        (np.array([0.36, 0.06, 0.025]), np.array([0.09, 0.09, 0.05])),
        (np.array([0.49, -0.06, 0.025]), np.array([0.09, 0.09, 0.05])),
    ]
    clutter_pts = np.vstack([_sample_box_surface(c, e, step=0.006)[0] for c, e in clutter_boxes])

    snap = SceneSnapshot(
        timestamp_ns=1,
        table_z_m=0.0,
        table_normal=np.array([0.0, 0.0, 1.0]),
        objects=(held,),
        obstacle_points=clutter_pts,
        all_scene_points=np.vstack((pts_held, clutter_pts)),
    )
    hand = _parallel_hand()
    grasp = GraspSynthesizer().synthesize(held, snap, hand, strategy_filter="top_pinch")[0]

    places = PlaceSynthesizer().synthesize(
        held,
        grasp,
        snap,
        hand,
        mode="pack",
        region_bounds=(np.array([0.30, -0.13]), np.array([0.56, 0.13])),
    )
    assert len(places) >= 1
    best = places[0]
    assert best.mode == "pack"
    assert best.clearance_m > 0.005
    # Must land in the open (+x, +y) quadrant
    px, py = best.object_pose.p[0], best.object_pose.p[1]
    assert 0.43 < px < 0.54 and 0.01 < py < 0.11
    # Must not collide with any clutter point
    d_clutter = np.min(np.linalg.norm(clutter_pts[:, :2] - best.object_pose.p[:2], axis=1))
    assert d_clutter > 0.025


def test_place_insert_fits_rotated_slot_across_yaw():
    """Mode 4: insert extracts 2D cavity and rotates peg to fit rotated rectangular slot."""
    # Rectangular peg (6.0 cm x 2.8 cm) initially aligned at yaw = 0
    c_peg = np.array([0.25, -0.10, 0.025])
    ext_peg = np.array([0.060, 0.028, 0.050])
    pts_peg, nrm_peg = _sample_box_surface(c_peg, ext_peg, step=0.004)
    peg = _make_object("peg", pts_peg, normals=nrm_peg, obb_axes=np.eye(3), obb_center=c_peg, obb_extents=ext_peg)

    # Hollow slot rotated by 35 degrees with inner opening 8.4 cm x 4.8 cm
    slot_yaw = math.radians(35.0)
    slot_center = (0.45, 0.08)
    slot_pts = _sample_hollow_rect_bin(
        slot_center, z_min=0.0, height=0.055, outer_xy=(0.110, 0.074), wall=0.013, yaw=slot_yaw, step=0.004
    )
    slot = _make_object("slot_bin", slot_pts)

    snap = SceneSnapshot(
        timestamp_ns=1,
        table_z_m=0.0,
        table_normal=np.array([0.0, 0.0, 1.0]),
        objects=(peg, slot),
        obstacle_points=np.empty((0, 3)),
        all_scene_points=np.vstack((pts_peg, slot_pts)),
    )
    hand = _parallel_hand()
    grasp = GraspSynthesizer().synthesize(peg, snap, hand, strategy_filter="top_pinch")[0]

    places = PlaceSynthesizer().synthesize(
        peg, grasp, snap, hand, mode="insert", target_object=slot
    )
    assert len(places) >= 1
    best = places[0]
    assert best.mode == "insert"
    assert best.clearance_m > 0.004
    # Center aligns with slot interior
    assert np.linalg.norm(best.object_pose.p[:2] - np.array(slot_center)) < 0.010
    # Peg's long axis (obb column 0) aligns with the 35-deg slot orientation (mod 180 deg)
    long_axis = best.object_pose.R[:, 0]
    slot_dir = np.array([math.cos(slot_yaw), math.sin(slot_yaw), 0.0])
    assert abs(float(np.dot(long_axis, slot_dir))) > 0.94
    # Preplace clears top rim of bin (z = 0.055)
    assert best.preplace_pose.p[2] > 0.095


def test_place_support_elevated_shelf_with_ceiling_clearance_and_horizontal_retreat():
    """Mode 5: support detects elevated shelf, rejects cramped shelf, retreats horizontally under ceiling."""
    # Tall-ish block grasped with side_pinch so it can enter a shelf cubby
    c_obj = np.array([0.25, 0.0, 0.045])
    ext_obj = np.array([0.045, 0.045, 0.085])
    pts_obj, nrm_obj = _sample_box_surface(c_obj, ext_obj, step=0.005)
    obj = _make_object("canister", pts_obj, normals=nrm_obj, obb_axes=np.eye(3), obb_center=c_obj, obb_extents=ext_obj)

    # Two shelves:
    #  - Lower shelf at z=0.14 with ceiling at z=0.20 (6cm gap -> TOO LOW for 8.5cm object!)
    #  - Valid shelf at z=0.20 with ceiling at z=0.35 (15cm gap -> FITS object, but blocks +8cm vertical retreat!)
    xs = np.linspace(0.38, 0.58, 25)
    ys = np.linspace(-0.12, 0.12, 25)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    shelf_cramped = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, 0.140)))
    shelf_valid = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, 0.200)))
    shelf_ceiling = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, 0.350)))
    obstacles = np.vstack((shelf_cramped, shelf_valid, shelf_ceiling))

    snap = SceneSnapshot(
        timestamp_ns=1,
        table_z_m=0.0,
        table_normal=np.array([0.0, 0.0, 1.0]),
        objects=(obj,),
        obstacle_points=obstacles,
        all_scene_points=np.vstack((pts_obj, obstacles)),
    )
    hand = _parallel_hand()
    grasp = GraspSynthesizer().synthesize(obj, snap, hand, strategy_filter="side_pinch")[0]

    places = PlaceSynthesizer().synthesize(
        obj, grasp, snap, hand, mode="support", target_xy=[0.48, 0.0]
    )
    assert len(places) >= 1
    best = places[0]
    assert best.mode == "support"
    # Must choose the valid shelf at z=0.20 (NOT cramped z=0.14)
    assert abs(best.support_z_m - 0.200) < 0.008
    # Preplace and retreat must stay BELOW the shelf ceiling at z=0.350!
    assert best.tcp_pose.p[2] < 0.31
    assert best.preplace_pose.p[2] < 0.34
    assert best.retreat_pose.p[2] < 0.34
    # Retreat must pull back horizontally (not straight up)
    retreat_vec = best.retreat_pose.p - best.tcp_pose.p
    assert float(np.linalg.norm(retreat_vec[:2])) > 0.05
    assert abs(float(retreat_vec[2])) < 0.02


def test_support_partial_shelf_lip_requires_horizontal_entry_and_retreat():
    """The deck is occluded except for a narrow lip. Three walls leave one entry."""
    rng = np.random.default_rng(34)
    xs, ys = np.linspace(0.38, 0.58, 41), np.linspace(-0.12, 0.12, 49)
    zs = np.linspace(0.16, 0.30, 29)

    def grid(x, y, z):
        return np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1).reshape(-1, 3)

    obstacles = np.vstack((
        grid(xs[:3], ys, 0.16), grid(xs, ys, 0.30),
        grid(xs[-1], ys, zs), grid(xs, ys[[0, -1]], zs),
    ))
    obstacles += rng.normal(0, 0.001, obstacles.shape)
    points, normals = _sample_box_surface(np.array([0.22, 0, 0.045]), np.array([0.045, 0.045, 0.09]))
    obj = _make_object("block", points, normals=normals)
    snap = SceneSnapshot(
        timestamp_ns=1, table_z_m=0.0, table_normal=np.array([0.0, 0.0, 1.0]),
        objects=(obj,), obstacle_points=obstacles, all_scene_points=np.vstack((points, obstacles)),
    )
    hand = _parallel_hand()
    grasp = GraspSynthesizer().synthesize(obj, snap, hand, strategy_filter="side_pinch")[0]
    places = PlaceSynthesizer().synthesize(obj, grasp, snap, hand, mode="support", target_xy=[0.48, 0.0])
    assert places
    best = places[0]
    assert best.support_z_m == pytest.approx(0.16, abs=0.008)
    assert np.linalg.norm(best.object_pose.p[:2] - [0.48, 0]) < 0.02
    for outside in (best.preplace_pose, best.retreat_pose):
        assert outside.p[0] < 0.38 - 0.025  # carry the entire block clear of the lip
        np.testing.assert_allclose(outside.p[1:], best.tcp_pose.p[1:], atol=0.005)
    assert 0.16 + hand.palm_radius_m < best.tcp_pose.p[2] < 0.30 - hand.palm_radius_m

    closed = np.vstack((obstacles, grid(xs[0], ys, zs)))
    blocked = replace(snap, obstacle_points=closed, all_scene_points=np.vstack((points, closed)))
    assert not PlaceSynthesizer().synthesize(
        obj, grasp, blocked, hand, mode="support", target_xy=[0.48, 0.0]
    )


def test_noisy_bin_separates_walls_and_close_contents_for_grasp():
    """A bin wall and three blocks are linked by gaps smaller than the cluster radius."""
    rng = np.random.default_rng(33)
    gray = (155, 155, 155)
    boxes = [
        ([0.33, -0.11, 0], [0.34, 0.11, 0.11], gray),
        ([0.56, -0.11, 0], [0.57, 0.11, 0.11], gray),
        ([0.34, -0.11, 0], [0.56, -0.10, 0.11], gray),
        ([0.34, 0.10, 0], [0.56, 0.11, 0.11], gray),
        ([0.40, -0.025, 0], [0.45, 0.025, 0.056], (220, 45, 45)),
        ([0.46, -0.020, 0], [0.50, 0.020, 0.078], (40, 90, 220)),
        ([0.51, -0.024, 0], [0.55, 0.024, 0.069], (45, 185, 60)),
    ]
    views = (("over", [0.45, 0, 0.90]), ("front", [0.04, 0, 0.55]))
    cameras = tuple(
        _render_noisy_camera_rgbd(name, pos, [0.45, 0, 0.04], 0.0, boxes, rng=rng)
        for name, pos in views
    )
    obs = RobotObservation(timestamp_ns=1_000_000, q=np.zeros(6), dq=np.zeros(6), cameras=cameras)
    perceiver = ScenePerceiver()
    snap = perceiver.perceive(obs, rng=rng)
    assert sorted(obj.color_name for obj in snap.objects) == ["blue", "green", "red"]
    walls = perceiver.resolve_query(snap, "bin")
    assert walls.label == "container"
    np.testing.assert_allclose(np.ptp(walls.points[:, :2], axis=0), [0.24, 0.22], atol=0.01)
    assert len(snap.obstacle_points) >= len(walls.points)
    red = perceiver.resolve_query(snap, "red block")
    hand = _parallel_hand()
    grasps = GraspSynthesizer().synthesize(red, snap, hand, strategy_filter="top_pinch")
    assert grasps
    np.testing.assert_allclose(grasps[0].pose.p, [0.425, 0, 0.028], atol=0.005)
    assert abs((grasps[0].pose.R @ hand.closing_axis)[1]) > 0.95


def test_active_look_then_empty_jaws_reopen_and_retry_before_lifting():
    pts, normals = _sample_box_surface(np.array([0.3, 0, 0.025]), np.full(3, 0.05))
    red = _make_object("a", pts, normals=normals)
    green = _make_object("b", pts + [0, 0.2, 0], normals=normals,
                         color_name="green", rgb=(30, 180, 30))
    scene = SceneSnapshot(
        timestamp_ns=1, table_z_m=0.0, table_normal=np.array([0., 0., 1.]),
        objects=(red, green), obstacle_points=np.empty((0, 3)),
        all_scene_points=np.vstack((red.points, green.points)),
    )
    obs = RobotObservation(timestamp_ns=1, q=np.zeros(6), dq=np.zeros(6),
                           gripper_width_m=np.array([0.085]))
    hand = _parallel_hand()
    grasp = GraspSynthesizer().synthesize(red, scene, hand, strategy_filter="top_pinch")[0]
    events = []

    class FreeClosingEngine(UniversalGraspPlaceEngine):
        def __init__(self):
            self.hal = SimpleNamespace(observe=lambda: obs)
            self.morphology = SimpleNamespace(dof=6)
            self.chain = SimpleNamespace(forward_kinematics=lambda q: (grasp.pose, []))
            self.perceiver = ScenePerceiver()
            self._tcp_hand = hand
            self.enable_collision_planning = False
            self.enable_recovery = True
            self.max_recovery_attempts = 1
            self.scene = None

        def perceive(self, obs, **kwargs):
            events.append("view")
            self.scene = scene if "look" in events else replace(scene, objects=(green,))
            return self.scene, 0., 0.

        def _look_aside(self, obs, *args):
            events.append("look")
            return obs

        def _select_transfer(self, obj, snapshot, q, *, target, **kwargs):
            assert obj is red and target is green
            return grasp, q, SimpleNamespace(clearance_m=0.02), 0.05

        def _plan_and_move(self, obs, *args, **kwargs):
            return obs, 0.01, None

        def _move_cartesian_linear(self, obs, *args, **kwargs):
            assert kwargs.get("phase") != "carry"
            return obs, None

        def _hold_grip(self, obs, width_m, **kwargs):
            events.append("open" if width_m == hand.max_aperture_m else "close")
            return replace(obs, gripper_width_m=np.array([width_m]))

    trace = FreeClosingEngine().pick_and_place("red", place_mode="stack", target_query="green")
    assert not trace.success and trace.reason == "empty_grasp"
    assert trace.recoveries == 1 and len(trace.disturbances) == 2
    assert events == ["view", "look", "view", "close", "open", "view", "close", "open"]


def test_end_to_end_noisy_rgbd_to_grasp_place_and_alt_hand_frame():
    """Full pipeline: noisy RGB-D -> ScenePerceiver (with shelf obstacle) -> Grasp -> Place."""
    rng = np.random.default_rng(123)
    tz = 0.0
    red_cube = (np.array([0.34, 0.08, tz]), np.array([0.39, 0.13, tz + 0.050]), (220, 45, 45))
    blue_base = (np.array([0.42, -0.09, tz]), np.array([0.49, -0.02, tz + 0.055]), (40, 90, 225))
    # Wide elevated shelf obstacle far to the side -> classified as obstacle_points, not object
    shelf_board = (np.array([0.20, -0.35, 0.16]), np.array([0.62, -0.18, 0.18]), (140, 140, 140))

    f_over = _render_noisy_camera_rgbd(
        "over", np.array([0.40, 0.0, 0.90]), np.array([0.40, -0.05, 0.0]), tz,
        [red_cube, blue_base, shelf_board], rng=rng,
    )
    f_front = _render_noisy_camera_rgbd(
        "front", np.array([0.05, 0.05, 0.55]), np.array([0.40, -0.02, 0.04]), tz,
        [red_cube, blue_base, shelf_board], rng=rng,
    )
    obs = RobotObservation(timestamp_ns=2_000_000, q=np.zeros(6), dq=np.zeros(6), cameras=(f_over, f_front))
    perceiver = ScenePerceiver()
    snap = perceiver.perceive(obs, rng=np.random.default_rng(9))

    assert len(snap.objects) == 2
    assert len(snap.obstacle_points) > 50  # shelf board isolated as obstacle

    red_obj = perceiver.resolve_query(snap, "red cube")
    blue_obj = perceiver.resolve_query(snap, "blue block")
    assert red_obj.color_name == "red" and blue_obj.color_name == "blue"

    # Non-default X-forward, Z-closing HandSpec
    alt_hand = HandSpec(
        kind="parallel_jaw",
        tcp_offset=np.array([0.09, 0.0, 0.0]),
        approach_axis=np.array([1.0, 0.0, 0.0]),
        closing_axis=np.array([0.0, 0.0, 1.0]),
        max_aperture_m=0.085,
        min_aperture_m=0.004,
        pad_depth_m=0.042,
        pad_width_m=0.020,
        palm_radius_m=0.036,
    )
    grasps = GraspSynthesizer().synthesize(red_obj, snap, alt_hand, rng=np.random.default_rng(11))
    assert len(grasps) >= 1
    g0 = grasps[0]
    # Verify X-forward approach points downward/sideways cleanly (not upward)
    a_w = g0.pose.R @ alt_hand.approach_axis
    assert float(a_w[2]) < 0.25

    places = PlaceSynthesizer().synthesize(
        red_obj, g0, snap, alt_hand, mode="stack", target_object=blue_obj
    )
    assert len(places) >= 1
    assert abs(places[0].support_z_m - 0.055) < 0.010


def test_color_naming_and_empty_scene_resilience():
    """Verify generic CIELAB color naming and graceful empty-camera handling."""
    from rua.perception import color_name_from_rgb

    expected = {
        "red": (220, 40, 40),
        "orange": (240, 130, 30),
        "yellow": (235, 215, 40),
        "green": (45, 185, 60),
        "cyan": (40, 195, 205),
        "blue": (40, 88, 220),
        "purple": (140, 50, 195),
        "brown": (130, 80, 45),
        "white": (245, 245, 245),
        "gray": (128, 128, 128),
        "black": (20, 20, 20),
    }
    for name, rgb in expected.items():
        assert color_name_from_rgb(np.array(rgb, dtype=np.float64)) == name

    # Uncalibrated RGB-only camera must not crash ScenePerceiver
    rgb_only = CameraFrame("rgb", np.zeros((16, 16, 3), dtype=np.uint8), None, None, None)
    obs = RobotObservation(timestamp_ns=10, q=np.zeros(4), dq=np.zeros(4), cameras=(rgb_only,))
    snap = ScenePerceiver().perceive(obs)
    assert snap.objects == ()
    assert len(snap.all_scene_points) == 0
    with pytest.raises(LookupError):
        ScenePerceiver().resolve_query(snap, "red block")



@pytest.mark.parametrize(
    "aperture,wall_offset,expected_gap",
    [(0.0605, None, 0.0085), (0.085, 0.048, 0.008), (0.085, 0.044, None)],
)
def test_top_pinch_uses_widest_safe_opening_in_tight_spaces(aperture, wall_offset, expected_gap):
    center = np.array([0.43, 0.0, 0.027])
    points, normals = _sample_box_surface(center, [0.100, 0.052, 0.054])
    obj = _make_object("block", points, normals=normals)
    walls = np.empty((0, 3))
    if wall_offset is not None:
        walls = np.vstack([
            _sample_box_surface(
                [center[0], sign * (wall_offset + 0.005), 0.025], [0.14, 0.010, 0.050]
            )[0]
            for sign in (-1, 1)
        ])
    scene = SceneSnapshot(
        timestamp_ns=1, table_z_m=0.0, table_normal=np.array([0.0, 0.0, 1.0]),
        objects=(obj,), obstacle_points=walls, all_scene_points=np.vstack((points, walls)),
    )
    hand = replace(_parallel_hand(), max_aperture_m=aperture)
    choices = GraspSynthesizer().synthesize(obj, scene, hand, strategy_filter="top_pinch")
    if expected_gap is None:
        assert not choices
    else:
        assert choices
        assert choices[0].width_m == pytest.approx(0.052 + expected_gap)
        assert choices[0].width_m <= aperture
        assert choices[0].close_width_m < 0.052


def test_wide_tool_can_be_grasped_by_handle_but_solid_slab_cannot():
    head, _ = _sample_box_surface([0.35, 0, 0.018], [0.060, 0.130, 0.036])
    handle, _ = _sample_box_surface([0.44, 0, 0.018], [0.120, 0.032, 0.036])
    slab, _ = _sample_box_surface([0.41, 0, 0.018], [0.180, 0.130, 0.036])
    hand = _parallel_hand()

    def grasps(pts):
        obj = _make_object("tool", pts)
        scene = SceneSnapshot(
            timestamp_ns=1, table_z_m=0.0, table_normal=np.array([0.0, 0.0, 1.0]),
            objects=(obj,), obstacle_points=np.empty((0, 3)), all_scene_points=pts,
        )
        return GraspSynthesizer().synthesize(obj, scene, hand, strategy_filter="top_pinch")

    choices = grasps(np.vstack((head, handle)))
    assert choices
    best = choices[0]
    assert 0.39 < best.pose.p[0] < 0.50
    assert best.close_width_m < 0.032 < best.width_m <= hand.max_aperture_m
    assert abs((best.pose.R @ hand.closing_axis)[1]) > 0.95
    assert not grasps(slab)


def test_corner_pinch_tilts_bridge_into_bin_interior():
    center = np.array([0.44, -0.12, 0.025])
    points, normals = _sample_box_surface(center, [0.046, 0.046, 0.050])
    obj = _make_object("block", points, normals=normals)
    walls = np.vstack([
        _sample_box_surface(center + [-0.081, 0.03, 0.030], [0.012, 0.22, 0.11])[0],
        _sample_box_surface(center + [0.03, -0.081, 0.030], [0.22, 0.012, 0.11])[0],
        _sample_box_surface(center + [0.141, 0.03, 0.030], [0.012, 0.22, 0.11])[0],
        _sample_box_surface(center + [0.03, 0.141, 0.030], [0.22, 0.012, 0.11])[0],
    ])
    scene = SceneSnapshot(
        timestamp_ns=1, table_z_m=0.0, table_normal=np.array([0.0, 0.0, 1.0]),
        objects=(obj,), obstacle_points=walls, all_scene_points=np.vstack((points, walls)),
    )
    hand = replace(_parallel_hand(), max_aperture_m=0.079, palm_radius_m=0.054,
                   pad_width_m=0.016, pad_depth_m=0.049, tcp_offset=np.array([0.0, 0.0, 0.2]))
    best = GraspSynthesizer().synthesize(obj, scene, hand, strategy_filter="top_pinch")[0]
    retreat = best.pregrasp_pose.p - best.pose.p
    assert np.min(retreat[:2]) > -1e-6
    assert np.max(retreat[:2]) > 0.020
    assert 0.025 < best.pose.p[2] < 0.045
    assert 0.046 < best.width_m <= hand.max_aperture_m


def _cartesian_fixture():
    """Three encoder axes and a coupled jaw with a 40 mm contact stop."""
    from rua.hal.contract import RobotCapabilities
    from rua.types import JointSpec, LinkCapsule, RobotMorphology

    home = Transform(np.zeros(3), np.eye(3))
    joints = tuple(
        JointSpec(str(i), "prismatic", np.eye(3)[i], home, -1., 1., i)
        for i in range(3)
    )
    hand = replace(
        _parallel_hand(), approach_axis=np.array([0., 0., -1.]),
        closing_axis=np.array([1., 0., 0.]), tcp_offset=np.zeros(3),
    )
    wrist = LinkCapsule(2, np.array([0., 0., .04]), np.array([0., 0., .10]), .01)
    morph = RobotMorphology("cartesian", home, joints, hand, capsules=(wrist,))

    class Slides:
        capabilities = RobotCapabilities(
            dof=4, arms=1, action_modes=("joint_pos",), has_depth=True,
            has_effort=False, has_tactile=False, gripper_width_index=3,
        )

        def __init__(self):
            self.commands = []
            self.q = np.array([0.2, 0., 0.2, hand.max_aperture_m])

        def observe(self):
            return RobotObservation(
                timestamp_ns=len(self.commands), q=self.q.copy(), dq=np.zeros(4),
                gripper_width_m=self.q[3:].copy(),
            )

        def step(self, action, *, mode):
            assert mode == "joint_pos"
            self.commands.append(action.copy())
            self.q = action.copy()
            self.q[3] = max(0.040, self.q[3])
            return self.observe()

    pts, normals = _sample_box_surface(np.array([.3, .0, .02]), np.array([.04, .065, .04]))
    obj = _make_object("red", pts, normals=normals)
    scene = SceneSnapshot(
        timestamp_ns=0, table_z_m=0., table_normal=np.array([0., 0., 1.]),
        objects=(obj,), obstacle_points=np.empty((0, 3)), all_scene_points=pts,
    )
    engine = UniversalGraspPlaceEngine(Slides(), morph, enable_collision_planning=False)
    engine.perceiver = SimpleNamespace(
        perceive=lambda *a, **kw: scene, resolve_query=lambda sc, query: sc.objects[0],
    )
    engine.runtime.ctx.scene = scene
    return engine, scene


def test_hold_preserves_grasp_offset_and_never_releases():
    engine, scene = _cartesian_fixture()
    engine.max_step_rad = 0.48
    goal = np.array([.41, .21, .19])
    trace = engine.pick_and_place("red", place_mode="hold", target_xyz=goal.tolist(), max_steps=50)
    assert trace.success and trace.reason == "holding"
    assert trace.steps <= 50 and "retreat_ms" not in trace.timings_ms
    commands = np.array(engine.hal.commands)
    first_close = np.flatnonzero(commands[:, 3] < .04)[0]
    assert np.all(commands[first_close:, 3] == commands[first_close, 3])
    assert np.allclose(engine.hal.q[:3], goal, atol=.002)

    obj = scene.objects[0]
    g = engine.grasp_synth.synthesize(obj, scene, engine._tcp_hand)[0]
    offset = np.array([.010, -.006, .018])
    g = replace(g, pose=Transform(obj.obb_center + offset, g.pose.R))
    hold = engine._hold_goal(obj, g, goal, 0., .075)
    assert np.allclose(hold.tcp_pose.p, goal + offset)
    assert np.allclose(hold.tcp_pose.R, g.pose.R)
    for invalid in (None, [0., 0.], [0., np.nan, 0.]):
        with pytest.raises(ValueError, match="target_xyz"):
            engine.pick_and_place(place_mode="hold", target_xyz=invalid)


def test_runtime_contact_sequence_keeps_grasp_and_clearance_parameters():
    engine, scene = _cartesian_fixture()
    rt = engine.runtime
    obs = engine.hal.observe()

    def grasp(squeeze):
        return rt.plan_grasp_sequence(
            obs, engine.hal, object_id="red", approach_tilt_deg=0.,
            squeeze_m=squeeze, lift_m=.1, speed=.5, retries=1,
        )

    first = grasp(.003)
    second = grasp(.005)
    assert first["close_width_m"] - second["close_width_m"] == pytest.approx(.002)
    assert np.allclose(second["approach"][-1][:3], [.3, 0., .02], atol=.002)
    assert np.allclose(second["lift"][-1][:3], [.3, 0., .12], atol=.002)
    assert all(q[-1] == second["close_width_m"] for q in second["lift"])
    assert rt.ctx.esdf.query(np.array([[.3, 0., .02]]))[0] > 0
    rt.ctx.place_synthesizer = SimpleNamespace(
        synthesize=lambda **kw: engine.place_synth.synthesize(
            scene.objects[0], rt.ctx.active_grasp, scene, engine._tcp_hand,
            mode="upright", target_xy=[.41, .21], release_clearance_m=kw["clearance_m"],
        )
    )
    lifted = replace(obs, q=second["lift"][-1])

    def release(clearance):
        plan = rt.plan_place_sequence(
            lifted, engine.hal, target_id="zone", mode_id=0, clearance_m=clearance,
            release_slow=True, retreat_m=.08, speed=.5,
        )
        assert all(q[-1] == second["close_width_m"] for q in plan["transport"])
        return plan["transport"][-1][2]

    assert release(.035) - release(.018) == pytest.approx(.017, abs=.001)
    for name, symbols, params, width, ticks in (
        ("grasp", {"object_id": "red"}, {"squeeze_mm": 5}, second["close_width_m"], 12),
        ("place", {"target_id": "zone"}, {"clearance_mm": 18}, engine._tcp_hand.max_aperture_m, 8),
    ):
        policy = engine.registry().bind(name, engine.hal, params)
        commands = []
        for _ in range(200):
            out = policy.step(engine.hal.observe(), {"symbols": symbols})
            commands.append(out.action.copy())
            engine.hal.step(out.action, mode=out.mode)
            if out.done:
                break
        assert out.done
        commands = np.asarray(commands)
        start = np.flatnonzero(np.isclose(commands[:, 3], width))[0]
        assert np.allclose(commands[start:start + ticks], commands[start])
        assert commands[start + ticks, 2] > commands[start, 2]
    rt.ctx.scene = replace(scene, objects=())
    with pytest.raises(RuntimeError, match="unresolved_grasp_object"):
        grasp(.003)


def test_free_yaw_keeps_the_tool_vertical_and_rotates_about_the_object():
    engine, scene = _cartesian_fixture()
    obj = scene.objects[0]
    g = engine.grasp_synth.synthesize(obj, scene, engine._tcp_hand)[0]
    g = replace(g, pose=Transform(obj.obb_center + [.015, .0, .01], g.pose.R))
    p = engine._hold_goal(obj, g, np.array([.4, .1, .2]), 0., .08)
    turn = rodrigues(np.array([0., 0., 1.]), .7)
    actual = Transform(p.tcp_pose.p, turn @ p.tcp_pose.R)
    engine.chain = SimpleNamespace(
        forward_kinematics=lambda q: (actual, []),
        inverse_kinematics=lambda pose, q, **kw: (q, .0001, .7, kw["free_yaw"]),
    )
    candidates = engine._placement_options([p, p], np.zeros(3))
    assert next(candidates) is p and next(candidates) is p
    rotated = next(candidates)
    assert np.allclose(rotated.tcp_pose.R[:, 2], p.tcp_pose.R[:, 2])
    assert np.allclose(rotated.object_pose.p, p.object_pose.p)
    relative = p.object_pose.inv() @ p.tcp_pose
    assert np.allclose((rotated.object_pose @ relative).as_matrix(), rotated.tcp_pose.as_matrix())
    actual = Transform(p.tcp_pose.p, rodrigues(np.array([1., 0., 0.]), .4) @ p.tcp_pose.R)
    assert not engine._solve_ik_for_pose(p.tcp_pose, np.zeros(3), free_yaw=True)[2]


def test_codex_provider_respects_command_quoting_and_effort(monkeypatch):
    from benchmarks.gauntlet4_agent_dx import _provider

    monkeypatch.setenv("RUA_CODEX_COMMAND", 'local-provider "one argument"')
    provider = _provider("codex", "compose", None, "high")
    assert tuple(provider.command) == ("local-provider", "one argument")
    assert provider.effort == "high"


def test_jaw_direction_uses_physical_opening_at_opposite_encoder_endpoint():
    engine, _ = _cartesian_fixture()
    hand = replace(engine._tcp_hand, hand_joint_indices=(3, 4),
                   open_ctrl=np.array([-.011, .011]), closed_ctrl=np.array([.011, -.011]))
    engine.morphology = replace(engine.morphology, hand=hand)
    engine.hal.capabilities = replace(engine.hal.capabilities, dof=5, gripper_width_index=None)
    obs = RobotObservation(
        timestamp_ns=0, q=np.r_[np.zeros(3), hand.open_ctrl], dq=np.zeros(5),
        gripper_width_m=np.array([hand.min_aperture_m]),
    )
    opened = engine._pack_action(obs, obs.q[:3], hand.max_aperture_m)
    assert np.allclose(opened[3:], hand.closed_ctrl)
    ordinary = replace(obs, gripper_width_m=np.array([hand.max_aperture_m]))
    assert not engine._check_jaw_direction(ordinary)


def test_payload_clears_clustered_obstacles_and_ignores_itself():
    engine, scene = _cartesian_fixture()
    source = scene.objects[0]
    start = np.array([.3, 0., .02])
    end = np.array([.3, .25, .10])
    pts, _ = _sample_box_surface(np.array([.30, .13, .06]), np.array([.05, .05, .12]))
    other = _make_object("other", pts)
    crossing = replace(scene, objects=(source, other))
    height = engine._carry_height(crossing, start, end, .05, .09, source.object_id)
    assert height >= other.bbox_max[2] + .05 + engine.min_clearance_m
    lifted = replace(source, points=pts)
    assert engine._carry_height(
        replace(scene, objects=(lifted,)), start, end, .05, .09, source.object_id,
    ) == pytest.approx(.11)
