"""Vectorized RGB-D unprojection, denoising, self-masking, plane fitting, and 3D clustering.

All routines operate strictly on calibrated CameraFrame depth/RGB inputs and
kinematic link capsules — zero simulator state, masks, or hardcoded palettes.
"""

from __future__ import annotations

from collections.abc import Sequence
from colorsys import rgb_to_hsv

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from rua.hal.contract import CameraFrame
from rua.types import PerceivedObject, Transform, normalize


def camera_origin_world(
    frame: CameraFrame, *, wrist_pose: Transform | None = None
) -> np.ndarray:
    """Return the camera optical center in world coordinates."""
    if frame.extrinsics is None:
        raise ValueError(f"camera {frame.name!r} has no extrinsics")
    T_cam = Transform.from_matrix(frame.extrinsics)
    if frame.frame == "wrist":
        if wrist_pose is None:
            raise ValueError(f"wrist_pose required for wrist camera {frame.name!r}")
        T_cam = wrist_pose @ T_cam
    return T_cam.p.copy()


def unproject_camera(
    frame: CameraFrame,
    *,
    wrist_pose: Transform | None = None,
    min_depth_m: float = 0.05,
    max_depth_m: float = 3.0,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized unprojection of a calibrated CameraFrame to world coordinates.

    Zero, non-finite, and out-of-range depth returns are automatically skipped.
    Returns ``(points_world, rgb)`` with shapes ``(N, 3)`` float64 where ``rgb``
    is in ``[0, 255]``.
    """
    if frame.depth_m is None:
        raise ValueError(f"camera {frame.name!r} has no depth_m image")
    if frame.intrinsics is None or frame.extrinsics is None:
        raise ValueError(f"camera {frame.name!r} requires intrinsics and extrinsics")

    T_cam = Transform.from_matrix(frame.extrinsics)
    if frame.frame == "wrist":
        if wrist_pose is None:
            raise ValueError(f"wrist_pose required for wrist camera {frame.name!r}")
        T_world_cam = wrist_pose @ T_cam
    else:
        T_world_cam = T_cam

    step = max(1, int(stride))
    depth_full = np.asarray(frame.depth_m, dtype=np.float64)
    h, w = depth_full.shape
    depth = depth_full[::step, ::step]

    valid = (
        np.isfinite(depth)
        & (depth > 0.0)
        & (depth >= float(min_depth_m))
        & (depth <= float(max_depth_m))
    )
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    vv_grid, uu_grid = np.meshgrid(
        np.arange(0, h, step, dtype=np.float64),
        np.arange(0, w, step, dtype=np.float64),
        indexing="ij",
    )
    z = depth[valid]
    u = uu_grid[valid]
    v = vv_grid[valid]

    K = np.asarray(frame.intrinsics, dtype=np.float64)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    skew = float(K[0, 1])
    if abs(fx) < 1e-9 or abs(fy) < 1e-9:
        raise ValueError(f"camera {frame.name!r} has degenerate focal length")

    y_c = (v - cy) * z / fy
    x_c = ((u - cx) * z - skew * y_c) / fx
    pts_cam = np.column_stack((x_c, y_c, z))
    pts_world = T_world_cam.apply(pts_cam)

    if frame.rgb is not None:
        rgb = np.asarray(frame.rgb[::step, ::step][valid], dtype=np.float64)
    else:
        rgb = np.full((len(pts_world), 3), 128.0, dtype=np.float64)
    return pts_world, rgb


def mask_robot_points(
    points: np.ndarray,
    colors: np.ndarray | None = None,
    *,
    capsules_world: Sequence[tuple[np.ndarray, np.ndarray, float]] = (),
    margin_m: float = 0.025,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Remove points within ``radius + margin_m`` of any robot link capsule."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cols = None if colors is None else np.asarray(colors, dtype=np.float64)
    if cols is not None:
        if cols.ndim == 1:
            cols = cols.reshape(-1, 1)
        if len(cols) != len(pts):
            raise ValueError("colors must have the same number of rows as points")
    if len(pts) == 0 or not capsules_world:
        return pts.copy(), (None if cols is None else cols.copy())

    keep = np.ones(len(pts), dtype=bool)
    margin = float(margin_m)
    for p0_raw, p1_raw, radius in capsules_world:
        active_idx = np.flatnonzero(keep)
        if active_idx.size == 0:
            break
        p0 = np.asarray(p0_raw, dtype=np.float64).reshape(3)
        p1 = np.asarray(p1_raw, dtype=np.float64).reshape(3)
        r_eff = max(0.0, float(radius) + margin)
        if r_eff <= 0.0:
            continue
        sub = pts[active_idx]
        seg = p1 - p0
        seg_sq = float(np.dot(seg, seg))
        ap = sub - p0
        if seg_sq > 1e-12:
            t = np.clip((ap @ seg) / seg_sq, 0.0, 1.0)
            diff = sub - (p0 + t[:, None] * seg)
        else:
            diff = ap
        dist_sq = np.einsum("ij,ij->i", diff, diff)
        inside = dist_sq <= r_eff * r_eff
        if np.any(inside):
            keep[active_idx[inside]] = False

    return pts[keep], (None if cols is None else cols[keep])


def _tool_ray_mask(
    points: np.ndarray, origin: np.ndarray, axis: np.ndarray
) -> np.ndarray:
    """Identify an observed thin ray attached to the tool, up to the first surface.

    A tool direction alone never removes geometry. Require a long run of
    narrow, isolated cross-sections starting close to the tool center.
    """
    axis = normalize(np.asarray(axis, dtype=np.float64).reshape(3))
    offset = points - origin
    distance = offset @ axis
    radial_sq = np.einsum("ij,ij->i", offset, offset) - distance**2
    nearby = (distance >= 0) & (radial_sq < 0.03**2)
    core = nearby & (radial_sq < 0.015**2)
    empty = np.zeros(len(points), dtype=bool)
    if core.sum() < 12:
        return empty
    # Inspect 2 cm slices. A wide return interrupting the ray is a real
    # surface, so keep it and everything behind it for collision checks.
    slices = np.floor(distance / 0.02).astype(int)
    n = int(slices[nearby].max()) + 1
    inner = np.bincount(slices[core], minlength=n)
    outer = np.bincount(slices[nearby & ~core], minlength=n)
    isolated = np.flatnonzero((inner >= 2) & (outer <= 2))
    if len(isolated) < 6 or isolated[0] > 4:
        return empty
    start = isolated[0]
    surfaces = np.flatnonzero(outer[start:] > 2)
    stop = start + surfaces[0] if len(surfaces) else n
    run = isolated[isolated < stop]
    if len(run) < 6 or run[-1] - start + 1 > 2 * len(run):
        return empty
    return core & (slices < stop)


def _denoise_internal(
    points: np.ndarray,
    colors: np.ndarray | None = None,
    aux: np.ndarray | None = None,
    *,
    voxel_size: float = 0.004,
    sor_k: int = 8,
    sor_std: float = 2.0,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Voxel downsample + robust KDTree statistical outlier removal."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cols = None if colors is None else np.asarray(colors, dtype=np.float64).reshape(-1, 3)
    aux_arr = None if aux is None else np.asarray(aux, dtype=np.float64).reshape(len(pts), -1)

    if len(pts) == 0:
        return pts.copy(), (None if cols is None else cols.copy()), (
            None if aux_arr is None else aux_arr.copy()
        )

    finite = np.all(np.isfinite(pts), axis=1)
    if cols is not None:
        finite &= np.all(np.isfinite(cols), axis=1)
    if not np.all(finite):
        pts = pts[finite]
        if cols is not None:
            cols = cols[finite]
        if aux_arr is not None:
            aux_arr = aux_arr[finite]
    if len(pts) == 0:
        return pts, cols, aux_arr

    vs = float(voxel_size)
    if vs > 0.0 and len(pts) > 1:
        keys = np.floor(pts / vs).astype(np.int64)
        keys = np.ascontiguousarray(keys)
        view = keys.view(np.dtype((np.void, keys.dtype.itemsize * 3))).ravel()
        _, inv, counts = np.unique(view, return_inverse=True, return_counts=True)
        n_vox = len(counts)
        counts_f = counts.astype(np.float64)
        pts = np.column_stack(
            [np.bincount(inv, weights=pts[:, c], minlength=n_vox) / counts_f for c in range(3)]
        )
        if cols is not None:
            cols = np.column_stack(
                [
                    np.bincount(inv, weights=cols[:, c], minlength=n_vox) / counts_f
                    for c in range(3)
                ]
            )
        if aux_arr is not None:
            aux_arr = np.column_stack(
                [
                    np.bincount(inv, weights=aux_arr[:, c], minlength=n_vox) / counts_f
                    for c in range(aux_arr.shape[1])
                ]
            )

    k = int(sor_k)
    if k > 0 and len(pts) > k + 1:
        tree = cKDTree(pts)
        dists, _ = tree.query(pts, k=k + 1, workers=1)
        mean_d = dists[:, 1:].mean(axis=1)

        mu = float(np.mean(mean_d))
        sigma = float(np.std(mean_d))
        med = float(np.median(mean_d))
        mad = float(np.median(np.abs(mean_d - med)))
        robust_sigma = 1.4826 * mad

        # Combine classic mean+std with robust median+MAD so severe flying-pixel
        # tails cannot inflate sigma and mask themselves, while keeping a safe
        # floor so uniform planar grids never drop valid surface edges.
        floor_d = max(vs * 3.0, med * 1.85, 0.006)
        classic_thresh = mu + float(sor_std) * sigma
        robust_thresh = max(med + float(sor_std) * robust_sigma, floor_d)
        thresh = min(classic_thresh, robust_thresh) if classic_thresh > floor_d else robust_thresh

        keep = mean_d <= thresh
        if np.any(keep):
            pts = pts[keep]
            if cols is not None:
                cols = cols[keep]
            if aux_arr is not None:
                aux_arr = aux_arr[keep]

    return pts, cols, aux_arr


def denoise_pointcloud(
    points: np.ndarray,
    colors: np.ndarray | None = None,
    *,
    voxel_size: float = 0.004,
    sor_k: int = 8,
    sor_std: float = 2.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Voxel-grid downsampling + KDTree statistical outlier removal for noisy depth clouds."""
    pts, cols, _ = _denoise_internal(
        points, colors, None, voxel_size=voxel_size, sor_k=sor_k, sor_std=sor_std
    )
    return pts, cols


def estimate_table_plane(
    points: np.ndarray,
    *,
    dist_thresh: float = 0.006,
    iters: int = 120,
    rng: np.random.Generator | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """RANSAC dominant horizontal support plane estimation.

    Returns ``(table_z_m, normal_up, above_table_mask)`` where ``normal_up`` is
    a unit 3-vector with positive Z and ``above_table_mask`` selects points
    strictly above ``dist_thresh`` from the fitted plane.
    """
    z, normal, heights = _table_heights(points, dist_thresh, iters, rng)
    return z, normal, heights > max(1e-4, float(dist_thresh))


def _table_heights(
    points: np.ndarray,
    dist_thresh: float,
    iters: int = 120,
    rng: np.random.Generator | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit the support plane and keep signed distances for foreground clustering."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n_pts = len(pts)
    if n_pts == 0:
        return 0.0, up, np.empty(0)
    if n_pts < 3:
        z_est = float(np.min(pts[:, 2]))
        return z_est, up, pts[:, 2] - z_est

    gen = rng if rng is not None else np.random.default_rng(0)
    thresh = max(1e-4, float(dist_thresh))

    best_normal = up.copy()
    best_d = -float(np.median(pts[:, 2]))
    best_count = -1
    best_score = -1e18

    def _eval_plane(normal: np.ndarray, d_val: float) -> None:
        nonlocal best_normal, best_d, best_count, best_score
        if abs(normal[2]) < 0.90:
            return
        if normal[2] < 0.0:
            normal = -normal
            d_val = -d_val
        signed = pts @ normal + d_val
        inliers = np.abs(signed) <= thresh
        count = int(np.count_nonzero(inliers))
        if count == 0:
            return
        # Slight preference for lower support planes when two horizontal planes
        # (e.g., table vs overhead shelf) have nearly identical point counts.
        below_ratio = float(np.count_nonzero(signed < -thresh)) / n_pts
        score = float(count) * (1.0 - 0.15 * below_ratio)
        if score > best_score:
            best_score = score
            best_count = count
            best_normal = normal
            best_d = d_val

    # 1) Deterministic Z-histogram horizontal seeds so clean horizontal tables
    #    are always found even in heavy clutter.
    z_vals = pts[:, 2]
    z_min, z_max = float(np.min(z_vals)), float(np.max(z_vals))
    if z_max > z_min + 1e-6:
        n_bins = max(4, min(200, int(np.ceil((z_max - z_min) / max(thresh, 0.002)))))
        hist, edges = np.histogram(z_vals, bins=n_bins)
        top_bins = np.argsort(hist)[::-1][:4]
        for b_idx in top_bins:
            if hist[b_idx] < 3:
                continue
            z_seed = 0.5 * (edges[b_idx] + edges[b_idx + 1])
            _eval_plane(up, -float(z_seed))

    # 2) Randomized 3-point RANSAC (half drawn from lower 65% Z, half global)
    #    to capture tilted tables as well as flat ones.
    z_cut = float(np.percentile(z_vals, 65))
    lower_idx = np.flatnonzero(z_vals <= z_cut + thresh)
    if lower_idx.size < 3:
        lower_idx = np.arange(n_pts)

    n_iters = max(1, int(iters))
    for i in range(n_iters):
        pool = lower_idx if (i % 2 == 0 and lower_idx.size >= 3) else None
        if pool is not None:
            tri = pts[gen.choice(pool, size=3, replace=False)]
        else:
            tri = pts[gen.choice(n_pts, size=3, replace=False)]
        v1 = tri[1] - tri[0]
        v2 = tri[2] - tri[0]
        n = np.cross(v1, v2)
        norm_n = float(np.linalg.norm(n))
        if norm_n < 1e-9:
            continue
        n /= norm_n
        _eval_plane(n, -float(np.dot(n, tri[0])))

    # 3) Two-pass SVD least-squares plane refinement on inliers.
    normal = best_normal
    d_val = best_d
    centroid = np.array([0.0, 0.0, -d_val / max(normal[2], 1e-6)], dtype=np.float64)
    for _ in range(2):
        signed = pts @ normal + d_val
        inliers = np.abs(signed) <= thresh
        if int(np.count_nonzero(inliers)) < 3:
            break
        inlier_pts = pts[inliers]
        centroid = inlier_pts.mean(axis=0)
        centered = inlier_pts - centroid
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        n_fit = vh[-1]
        if n_fit[2] < 0.0:
            n_fit = -n_fit
        if n_fit[2] >= 0.85:
            normal = normalize(n_fit)
            d_val = -float(np.dot(normal, centroid))

    signed_height = (pts - centroid) @ normal
    table_z_m = float(centroid[2])
    return table_z_m, normal, signed_height


def estimate_normals(
    points: np.ndarray,
    *,
    k: int = 12,
    view_origin: np.ndarray | None = None,
) -> np.ndarray:
    """Fast vectorized KDTree local PCA surface normals oriented outward / toward view."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    if n == 0:
        return np.empty((0, 3), dtype=np.float64)
    if n < 3:
        out = np.zeros((n, 3), dtype=np.float64)
        out[:, 2] = 1.0
        return out

    k_eff = min(max(3, int(k)), n)
    tree = cKDTree(pts)
    _, idx = tree.query(pts, k=k_eff, workers=1)
    nbrs = pts[idx]  # (N, k_eff, 3)
    centered = nbrs - nbrs.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered)
    _, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0].copy()  # eigenvector for smallest eigenvalue

    # Normalize defensively
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    degenerate = norms[:, 0] < 1e-12
    normals[~degenerate] /= norms[~degenerate]
    normals[degenerate] = np.array([0.0, 0.0, 1.0])

    if view_origin is not None:
        vo = np.asarray(view_origin, dtype=np.float64)
        if vo.ndim == 1:
            to_ref = vo.reshape(1, 3) - pts
        else:
            to_ref = vo.reshape(n, 3) - pts
        dots = np.einsum("ni,ni->n", normals, to_ref)
        flip = dots < 0.0
        normals[flip] *= -1.0
    else:
        center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
        outward = pts - center[None, :]
        dots = np.einsum("ni,ni->n", normals, outward)
        near_zero = np.abs(dots) < 1e-5
        flip = np.where(near_zero, normals[:, 2] < 0.0, dots < 0.0)
        normals[flip] *= -1.0

    return normals


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB in ``[0, 255]`` to perceptual CIELAB (D65)."""
    arr = np.asarray(rgb, dtype=np.float64)
    single = arr.ndim == 1
    srgb = np.clip(arr.reshape(-1, 3) / 255.0, 0.0, 1.0)
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

    # sRGB to CIE XYZ (D65)
    M = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = lin @ M.T
    ref = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    t = xyz / ref
    delta = 6.0 / 29.0
    f = np.where(t > delta**3, np.cbrt(np.maximum(t, 0.0)), t / (3.0 * delta**2) + 4.0 / 29.0)

    L = 116.0 * f[:, 1] - 16.0
    a = 500.0 * (f[:, 0] - f[:, 1])
    b = 200.0 * (f[:, 1] - f[:, 2])
    lab = np.column_stack((L, a, b))
    return lab[0] if single else lab


def color_name_from_rgb(rgb: np.ndarray) -> str:
    """Generic CIELAB/chroma perceptual color name (zero hardcoded benchmark palettes)."""
    L, a, b = rgb_to_lab(rgb)
    chroma = float(np.hypot(a, b))
    if chroma < 14.0:
        if L < 24.0:
            return "black"
        if L > 80.0:
            return "white"
        return "gray"

    # A shaded red near 0° in HSV can be near 34° in Lab, inside the
    # red/brown sector. Require red to dominate yellow before using HSV.
    if L < 42.0 and a > 15.0 and a > 1.25 * max(b, 0.0):
        rgb_hue = 360.0 * rgb_to_hsv(*(np.asarray(rgb) / 255.0))[0]
        if rgb_hue < 25.0 or rgb_hue >= 340.0:
            return "red"

    hue = float(np.degrees(np.arctan2(b, a)) % 360.0)
    # Verified D65 CIELAB hue sectors:
    # red ~35 deg, orange/brown ~60 deg, yellow ~97 deg, green ~140 deg,
    # cyan ~205 deg, blue ~295-306 deg, purple ~316 deg, magenta ~339 deg, pink ~354 deg.
    if hue < 16.0 or hue >= 346.0:
        return "pink" if L > 58.0 else "red"
    if hue < 47.0:
        return "brown" if (L < 42.0 and chroma < 48.0) else "red"
    if hue < 82.0:
        return "brown" if (L < 52.0 and chroma < 58.0) else "orange"
    if hue < 116.0:
        return "yellow"
    if hue < 175.0:
        return "green"
    if hue < 245.0:
        return "cyan"
    if hue < 311.0:
        return "blue"
    if hue < 330.0:
        return "purple"
    return "pink" if L > 62.0 else "magenta"


def _compute_pca_obb(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute right-handed PCA OBB ``(center, axes_major_to_minor, extents)``."""
    centroid = points.mean(axis=0)
    if len(points) < 3:
        bmin, bmax = points.min(axis=0), points.max(axis=0)
        return 0.5 * (bmin + bmax), np.eye(3, dtype=np.float64), np.maximum(bmax - bmin, 1e-4)

    centered = points - centroid
    cov = (centered.T @ centered) / max(len(points) - 1, 1)
    _, eigvecs = np.linalg.eigh(cov)
    axes = eigvecs[:, ::-1].copy()  # columns ordered major -> minor

    # Deterministic axis sign canonicalization
    for j in range(3):
        col = axes[:, j]
        pivot = int(np.argmax(np.abs(col)))
        if col[pivot] < 0.0:
            axes[:, j] = -col
    if np.linalg.det(axes) < 0.0:
        axes[:, 2] *= -1.0

    proj = centered @ axes
    p_min = proj.min(axis=0)
    p_max = proj.max(axis=0)
    extents = np.maximum(p_max - p_min, 1e-4)
    center = centroid + axes @ (0.5 * (p_min + p_max))
    return center, axes, extents


def _filter_color_edges(
    pairs: np.ndarray, colors: np.ndarray, threshold: float
) -> np.ndarray:
    """Cut material boundaries while keeping similarly shaded faces connected."""
    lightness, a, b = rgb_to_lab(colors).T
    chroma = np.hypot(a, b)
    i, j = pairs.T
    low = np.minimum(chroma[i], chroma[j])
    high = np.maximum(chroma[i], chroma[j])
    dot = a[i] * a[j] + b[i] * b[j]
    ab_sq = (a[i] - a[j]) ** 2 + (b[i] - b[j]) ** 2
    lab_sq = ab_sq + (lightness[i] - lightness[j]) ** 2
    distinct = (low > 14.0) & ((dot < 0) | (ab_sq > threshold**2))

    # Compare hue directions without wrapping angles at 360°. Ignore hue
    # noise on gray surfaces and allow two saturated faces to share a hue.
    hue_jump = dot <= np.cos(np.deg2rad(25.0)) * low * high
    contrast = (high > 14.0) & hue_jump & (lab_sq >= 36.0**2)
    # A muted support and a shaded handle can share a warm hue. Lightness
    # contributes useful contrast here even when the a/b distance is small.
    chroma_jump = (high >= 26.0) & (high - low >= 16.0) & (
        ((low <= 20.0) & (lab_sq >= 22.0**2)) | (hue_jump & (ab_sq >= 22.0**2))
    )
    return pairs[~(distinct | contrast | chroma_jump)]


def _euclidean_clusters(
    points: np.ndarray,
    radius: float,
    colors: np.ndarray | None = None,
    color_thresh_lab: float = 42.0,
) -> np.ndarray:
    """Exact 3D Euclidean connected components with optional CIELAB color-edge splitting."""
    n = len(points)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if n == 1:
        return np.zeros(1, dtype=np.int64)

    r = max(1e-4, float(radius))
    if n <= 8000:
        tree = cKDTree(points)
        pairs = tree.query_pairs(r=r, output_type="ndarray")
        if len(pairs) == 0:
            return np.arange(n, dtype=np.int64)
        if colors is not None and color_thresh_lab > 0.0:
            pairs = _filter_color_edges(pairs, colors, color_thresh_lab)
            if len(pairs) == 0:
                return np.arange(n, dtype=np.int64)
        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
        data = np.ones(len(rows), dtype=np.int8)
        adj = csr_matrix((data, (rows, cols)), shape=(n, n))
        _, labels = connected_components(adj, directed=False)
        return labels.astype(np.int64)

    # Large cloud acceleration: collapse points inside voxels of diameter <= 0.5*r
    # (every point pair inside a voxel is strictly within distance r).
    cell = r / (2.0 * np.sqrt(3.0))
    keys = np.ascontiguousarray(np.floor(points / cell).astype(np.int64))
    view = keys.view(np.dtype((np.void, keys.dtype.itemsize * 3))).ravel()
    _, inv, counts = np.unique(view, return_inverse=True, return_counts=True)
    n_vox = len(counts)
    counts_f = counts.astype(np.float64)
    vox_pts = np.column_stack(
        [np.bincount(inv, weights=points[:, c], minlength=n_vox) / counts_f for c in range(3)]
    )
    tree = cKDTree(vox_pts)
    pairs = tree.query_pairs(r=r + cell * np.sqrt(3.0) * 0.5, output_type="ndarray")
    if len(pairs) == 0:
        return inv.astype(np.int64)
    if colors is not None and color_thresh_lab > 0.0:
        vox_cols = np.column_stack(
            [np.bincount(inv, weights=colors[:, c], minlength=n_vox) / counts_f for c in range(3)]
        )
        pairs = _filter_color_edges(pairs, vox_cols, color_thresh_lab)
        if len(pairs) == 0:
            return inv.astype(np.int64)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_vox, n_vox))
    _, vox_labels = connected_components(adj, directed=False)
    return vox_labels[inv].astype(np.int64)


def _foreground_clusters(
    points: np.ndarray,
    colors: np.ndarray,
    heights: np.ndarray,
    threshold: float,
    radius: float,
    min_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster reliable returns before recovering object edges near the table."""
    high = np.flatnonzero(heights > 2 * threshold)
    labels = _euclidean_clusters(points[high], radius, colors=colors[high])
    low = np.flatnonzero((heights > threshold) & (heights <= 2 * threshold))
    if not len(high) or not len(low):
        return high, labels
    # Only established clusters can recruit low points. An isolated speck
    # cannot collect a halo of table noise and pass the point-count cutoff.
    supported = np.bincount(labels)[labels] >= min_points
    if not np.any(supported):
        return high, labels
    # Each low point inherits one label and cannot bridge two objects.
    tree = cKDTree(points[high[supported]])
    d, parent = tree.query(points[low], distance_upper_bound=min(radius, 2 * threshold))
    keep = np.isfinite(d)
    return np.r_[high, low[keep]], np.r_[labels, labels[supported][parent[keep]]]


def _enclosure_masks(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Find walls and contents of a large continuous upper rim, in any yaw."""
    span = np.ptp(points, axis=0)
    if span[:2].min() < 0.12 or span[:2].max() < 0.18:
        return None
    from scipy.ndimage import binary_dilation, binary_fill_holes, label

    # A few tall outliers can be attached to a wall. Project only a horizontal
    # band near the rim so low objects and a tray floor cannot fill the opening.
    z = points[:, 2]
    rim_z = np.percentile(z, 90)
    if rim_z - z.min() < 0.02:
        return None
    upper = z >= rim_z - 0.008
    cell = max(0.004, span[:2].max() / 256)
    ij = np.floor((points[:, :2] - points[:, :2].min(axis=0)) / cell).astype(int) + 4
    occupied = np.zeros(ij.max(axis=0) + 5, dtype=bool)
    occupied[tuple(ij[upper].T)] = True
    # Seal local rim dropouts and reject open dividers and flat shelf decks.
    sealed = binary_dilation(occupied, iterations=3)
    regions, count = label(binary_fill_holes(sealed) & ~sealed)
    if not count:
        return None
    areas = np.bincount(regions.ravel())[1:]
    if areas.max() * cell**2 < 0.15 * np.prod(span[:2]):
        return None
    opening = binary_dilation(regions == 1 + areas.argmax(), iterations=2)
    contents = opening[tuple(ij.T)] & (z > z.min() + 0.008)
    # A thin post or depth streak attached at the rim is still an obstacle,
    # but must not determine the clearance height for the whole receptacle.
    rim_limit = rim_z + max(0.018, 0.25 * (rim_z - z.min()))
    walls = ~contents & (z <= rim_limit)
    return walls, contents


def _describe_cluster(
    points: np.ndarray,
    mean_rgb: np.ndarray,
    object_id: str,
    label: str,
    view_origin: np.ndarray | None = None,
) -> PerceivedObject:
    obb_center, obb_axes, obb_extents = _compute_pca_obb(points)
    return PerceivedObject(
        object_id=object_id,
        points=points,
        normals=estimate_normals(points, view_origin=view_origin),
        centroid=points.mean(axis=0),
        bbox_min=points.min(axis=0),
        bbox_max=points.max(axis=0),
        obb_center=obb_center,
        obb_axes=obb_axes,
        obb_extents=obb_extents,
        mean_rgb=mean_rgb,
        color_name=color_name_from_rgb(mean_rgb),
        label=label,
        confidence=1.0,
    )


def segment_objects(
    points: np.ndarray,
    colors: np.ndarray | None = None,
    *,
    cluster_radius: float = 0.018,
    min_points: int = 18,
    max_objects: int = 24,
    view_origins: np.ndarray | None = None,
    split_enclosures: bool = False,
    cluster_labels: np.ndarray | None = None,
) -> list[PerceivedObject]:
    """3D Euclidean clustering into PerceivedObject instances (zero masks/palettes)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return []
    if colors is None:
        cols = np.full((len(pts), 3), 128.0, dtype=np.float64)
    else:
        cols = np.asarray(colors, dtype=np.float64).reshape(-1, 3)

    vo = None
    if view_origins is not None:
        vo_arr = np.asarray(view_origins, dtype=np.float64)
        vo = vo_arr.reshape(1, 3) if vo_arr.ndim == 1 else vo_arr.reshape(len(pts), 3)

    labels = cluster_labels
    if labels is None:
        labels = _euclidean_clusters(pts, cluster_radius, colors=colors)
    uniq, counts = np.unique(labels, return_counts=True)
    valid_clusters = [int(u) for u, c in zip(uniq, counts) if int(c) >= int(min_points)]
    if not valid_clusters:
        return []

    # Sort descending by cluster size, tie-break deterministically by spatial position.
    clusters: list[tuple[np.ndarray, str]] = []
    for cid in valid_clusters:
        idx = np.flatnonzero(labels == cid)
        masks = _enclosure_masks(pts[idx]) if split_enclosures else None
        if masks is None:
            clusters.append((idx, "object"))
            continue
        walls, interior = masks
        clusters.append((idx[walls], "container"))
        attachments = idx[~(walls | interior)]
        if len(attachments):
            clusters.append((attachments, "obstacle"))
        if interior.sum() >= min_points:
            contents = idx[interior]
            groups = _euclidean_clusters(pts[contents], cluster_radius, colors=cols[contents])
            for group in np.unique(groups):
                part = contents[groups == group]
                if len(part) >= min_points:
                    clusters.append((part, "object"))
    clusters.sort(
        key=lambda item: (
            -len(item[0]),
            *np.round(pts[item[0]].mean(axis=0), 3),
        )
    )

    objects: list[PerceivedObject] = []
    for i, (idx, label) in enumerate(clusters[: max(1, int(max_objects))]):
        c_vo = None if vo is None else (vo[0] if len(vo) == 1 else vo[idx])
        mean_rgb = np.clip(cols[idx].mean(axis=0), 0.0, 255.0)
        objects.append(
            _describe_cluster(pts[idx], mean_rgb, f"obj_{i}", label, c_vo)
        )
    return objects
