"""Markerless self-calibration for fixed and wrist-mounted depth cameras.

Zero simulator privileges: uses only depth frames, joint angles, and known robot FK
capsules (fixed camera) or tabletop plane normals across wrist poses (wrist camera).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from rua.morphology.hand import point_to_capsules_distance
from rua.morphology.kinematics import KinematicChain
from rua.types import (
    CameraCalibration,
    RobotMorphology,
    Transform,
    normalize,
    rodrigues,
    rot_to_rotvec,
)


def _unproject_pixels(
    uvd: np.ndarray, K: np.ndarray
) -> np.ndarray:
    """Backproject ``(N, 3)`` array of ``(u, v, depth_m)`` into camera 3D coordinates."""
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    d = uvd[:, 2]
    x = (uvd[:, 0] - cx) * d / fx
    y = (uvd[:, 1] - cy) * d / fy
    return np.column_stack((x, y, d))


def _fit_plane_ransac(
    pts: np.ndarray,
    *,
    dist_thresh: float = 0.005,
    n_trials: int = 160,
    expected_normal: np.ndarray | None = None,
    min_normal_cos: float = 0.75,
    seed: int = 314159,
) -> tuple[np.ndarray, float, float] | None:
    """Fit dominant plane ``n . p + d = 0`` (``||n|| = 1``, ``d >= 0``) via vectorized RANSAC + SVD.

    Returns ``(unit_normal, d_offset, inlier_ratio)`` or ``None`` if no plane fits.
    """
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if len(arr) < 30:
        return None
    rng = np.random.default_rng(seed)
    sub = arr if len(arr) <= 2500 else arr[rng.choice(len(arr), 2500, replace=False)]

    idx = rng.integers(0, len(sub), size=(n_trials, 3))
    a, b, c = sub[idx[:, 0]], sub[idx[:, 1]], sub[idx[:, 2]]
    normals = np.cross(b - a, c - a)
    norms = np.linalg.norm(normals, axis=1)
    valid = norms > 1e-6
    if not np.any(valid):
        return None
    normals = normals[valid] / norms[valid, None]
    a_v = a[valid]
    d_vals = -np.sum(a_v * normals, axis=1)

    # Orient normals so d >= 0 (normal points toward the camera optical center).
    flip = d_vals < 0.0
    normals[flip] = -normals[flip]
    d_vals[flip] = -d_vals[flip]

    if expected_normal is not None:
        exp_n = normalize(expected_normal)
        keep = np.abs(normals @ exp_n) >= min_normal_cos
        if not np.any(keep):
            return None
        normals = normals[keep]
        d_vals = d_vals[keep]

    dists = np.abs(sub @ normals.T + d_vals[None, :])
    inlier_counts = np.sum(dists < dist_thresh, axis=0)
    best = int(np.argmax(inlier_counts))
    if inlier_counts[best] < max(15, int(0.15 * len(sub))):
        return None

    n_cur = normals[best]
    d_cur = float(d_vals[best])

    # Two-pass TLS/SVD plane refinement on full point set.
    inliers = np.abs(arr @ n_cur + d_cur) < dist_thresh
    for thresh in (dist_thresh, dist_thresh * 0.75):
        if int(np.sum(inliers)) < 15:
            break
        pts_in = arr[inliers]
        centroid = pts_in.mean(axis=0)
        _, _, vh = np.linalg.svd(pts_in - centroid, full_matrices=False)
        n_cur = vh[-1]
        d_cur = -float(np.dot(n_cur, centroid))
        if d_cur < 0.0:
            n_cur = -n_cur
            d_cur = -d_cur
        if expected_normal is not None and float(np.dot(n_cur, expected_normal)) < 0.0:
            n_cur = -n_cur
            d_cur = -d_cur
        inliers = np.abs(arr @ n_cur + d_cur) < thresh

    inlier_ratio = float(np.mean(np.abs(arr @ n_cur + d_cur) < dist_thresh))
    return n_cur, float(d_cur), inlier_ratio


def _kabsch_so3(
    src: np.ndarray,
    dst: np.ndarray,
    prior_R: np.ndarray | None = None,
    prior_weight: float = 1e-6,
) -> np.ndarray:
    """Solve ``min_{R in SO(3)} sum_k ||R @ src[k] - dst[k]||^2`` with tiny rank-guard prior."""
    C = dst.T @ src
    if prior_R is not None and prior_weight > 0.0:
        C = C + prior_weight * prior_R
    U, _, Vt = np.linalg.svd(C)
    det = float(np.linalg.det(U @ Vt))
    D = np.diag([1.0, 1.0, 1.0 if det >= 0.0 else -1.0])
    return U @ D @ Vt


def _rotation_aligning_z(up_cam: np.ndarray) -> np.ndarray:
    """Return a rotation matrix ``R0`` mapping ``up_cam`` to world ``[0, 0, 1]``."""
    z = normalize(up_cam)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = normalize(ref - float(np.dot(ref, z)) * z)
    y = normalize(np.cross(z, x))
    # Rows of R0 are x, y, z expressed in camera frame so R0 @ z = [0, 0, 1].
    return np.vstack((x, y, z))


def _seed_table_pose(
    prior: np.ndarray,
    normal: np.ndarray,
    height: float,
    points: list[np.ndarray],
    capsules: list[list[tuple[np.ndarray, np.ndarray, float]]],
) -> np.ndarray:
    """Align gravity, then score yaw and horizontal offsets around a rough mount."""
    up = np.array([0.0, 0.0, 1.0])
    n_world = prior[:3, :3] @ normal
    axis = np.cross(n_world, up)
    R = prior[:3, :3]
    if np.linalg.norm(axis) > 1e-9:
        R = rodrigues(normalize(axis), math.acos(float(np.clip(n_world[2], -1, 1)))) @ R
    rotations = np.stack([rodrigues(up, math.radians(y)) @ R for y in range(-24, 25, 4)])
    offsets = np.linspace(-0.12, 0.12, 9)
    x, y = np.meshgrid(offsets, offsets)
    translations = prior[:3, 3] + np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    translations[:, 2] = height
    scores = np.zeros((len(rotations), len(translations)))
    for pc, caps in zip(points, capsules):
        if not len(pc):
            continue
        # Score sparsely across the whole image. A cropped arm need not have
        # the same centroid as the complete kinematic chain.
        sample = pc[::max(1, len(pc) // 36)]
        rays = (sample @ rotations.transpose(0, 2, 1))[:, None]
        pw = (rays + translations[None, :, None, :]).reshape(-1, 3)
        sd, _, normals, _ = point_to_capsules_distance(pw, caps)
        facing = np.sum(normals.reshape(*scores.shape, -1, 3) * rays, axis=-1) < 0.0
        scaled = sd.reshape(facing.shape) / 0.023
        scores += np.sum(np.where(facing, 1.0, 0.35) / (1 + scaled**2), axis=2)
    i, j = np.unravel_index(np.argmax(scores), scores.shape)
    T = np.eye(4)
    T[:3, :3] = rotations[i]
    T[:3, 3] = translations[j]
    return T


def _refine_link_motion(
    pose: np.ndarray,
    points: list[np.ndarray],
    clouds: list[np.ndarray],
    capsules: list[list[tuple[np.ndarray, np.ndarray, float]]],
    chain: KinematicChain,
    q_samples: Sequence[np.ndarray],
) -> np.ndarray | None:
    """Fit the same link's measured surfaces across views using its known FK motion.

    Capsules assign points to links. Actual surfaces can lie several centimeters
    inside those envelopes, so the fine fit compares depth against depth.
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return None

    link_ids = np.array([min(c.link_index + 1, chain.dof) for c in chain.morphology.capsules])
    links = [[chain.morphology.base_pose] + chain.forward_kinematics(q)[1] for q in q_samples]
    rotations = np.array([[t.R for t in frame] for frame in links])
    origins = np.array([[t.p for t in frame] for frame in links])
    trees, normals = {}, {}
    for j, cloud in enumerate(clouds):
        if len(cloud) < 18:
            continue
        tree = trees[j] = cKDTree(cloud)
        neighbors = cloud[tree.query(cloud, k=18)[1]]
        neighbors -= neighbors.mean(axis=1, keepdims=True)
        normals[j] = np.linalg.eigh(neighbors.transpose(0, 2, 1) @ neighbors)[1][:, :, 0]

    pairs = []
    for i, (pc, caps) in enumerate(zip(points, capsules)):
        pw = pc @ pose[:3, :3].T + pose[:3, 3]
        sd, _, _, idx = point_to_capsules_distance(pw, caps)
        keep = (np.abs(sd) < 0.055) & (link_ids[idx] > 0)
        if not np.any(keep):
            continue
        ids = link_ids[idx[keep]]
        for j in trees:
            if i == j:
                continue
            # p_j = A p_i + b in the robot frame, one transform per point.
            A = (rotations[j] @ rotations[i].transpose(0, 2, 1))[ids]
            b = origins[j, ids] - np.einsum("kij,kj->ki", A, origins[i, ids])
            pairs.append((pc[keep], A, b, j))

    T = pose.copy()
    for step in range(30):
        R, t = T[:3, :3], T[:3, 3]
        H, g = np.zeros((3, 3)), np.zeros(3)
        gate = max(0.0025, 0.014 * 0.89**step)
        for pc, A, b, j in pairs:
            p_i = pc @ R.T + t
            p_j = np.einsum("kij,kj->ki", A, p_i) + b
            dist, idx = trees[j].query((p_j - t) @ R)
            use = dist < 3 * gate + 0.003
            obs = clouds[j][idx[use]] @ R.T + t
            n = normals[j][idx[use]] @ R.T
            residual = np.einsum("ij,ij->i", n, p_j[use] - obs)
            # Both endpoints depend on the camera pose. Differentiate their
            # difference for a world-frame yaw and two horizontal translations.
            n_i = np.einsum("kij,ki->kj", A[use], n)
            yaw = np.cross(p_i[use], n_i)[:, 2] - np.cross(obs, n)[:, 2]
            J = np.column_stack((yaw, (n_i - n)[:, :2]))
            weights = 1 / (1 + (residual / gate)**2) / (1 + (dist[use] / (3 * gate))**2)
            Jw = J * weights[:, None]
            H += Jw.T @ J
            g -= Jw.T @ residual
        smallest = np.linalg.eigvalsh(H)[0]
        if smallest < 1e-3:
            return None  # Insufficient independent motion to resolve yaw and XY.
        # Near a single-axis sweep, a small yaw error moves the camera far
        # around the base. Anchor its XY position to the capsule estimate only
        # when the weakest direction has <0.1% of the total curvature.
        weight = max(0.0, 0.001 * np.trace(H) - smallest)
        if weight:
            J_xy = np.array([[-t[1], 1.0, 0.0], [t[0], 0.0, 1.0]])
            H += weight * J_xy.T @ J_xy
            g -= weight * J_xy.T @ (t[:2] - pose[:2, 3])
        delta = np.linalg.solve(H + 0.01 * np.eye(3), g)
        dR = rodrigues(np.array([0.0, 0.0, 1.0]), float(delta[0]))
        T[:3, :3] = dR @ R
        T[:3, 3] = dR @ t + np.array([delta[1], delta[2], 0.0])
        if np.linalg.norm(delta) < 1e-5:
            break
    return T


class SelfCalibCamera:
    """Markerless fixed-camera and wrist-camera self-calibration."""

    @staticmethod
    def calibrate_fixed_depth(
        depth_frames: Sequence[np.ndarray],
        q_samples: Sequence[np.ndarray],
        morphology: RobotMorphology,
        *,
        intrinsics_init: np.ndarray | None = None,
        extrinsics_init: np.ndarray | None = None,
        table_z_m: float | None = None,
        refine_focal: bool = False,
        max_points_per_frame: int = 500,
    ) -> CameraCalibration:
        """Calibrate unknown fixed depth camera extrinsics (and optional focal length).

        Use 3–5 poses varying both the arm and wrist, with overlapping views of
        the moving links. With known intrinsics, a rough camera pose, and a
        visible horizontal table, fit link motion across depth frames. The
        table is assumed level with the base unless `table_z_m` is specified.
        Otherwise use robust point-to-capsule registration.
        """
        K_frames = len(depth_frames)
        if K_frames < 2 or K_frames != len(q_samples):
            raise ValueError("need at least 2 depth frames matching q_samples")

        depths = [np.asarray(df, dtype=np.float64) for df in depth_frames]
        H, W = depths[0].shape
        for df in depths:
            if df.shape != (H, W):
                raise ValueError("all depth frames must share the same (H, W) resolution")

        if intrinsics_init is not None:
            K_mat = np.asarray(intrinsics_init, dtype=np.float64).reshape(3, 3).copy()
            do_focal = bool(refine_focal)
        else:
            f0 = 0.95 * float(max(H, W))
            K_mat = np.array(
                [[f0, 0.0, (W - 1) * 0.5], [0.0, f0, (H - 1) * 0.5], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            do_focal = True

        aspect = float(K_mat[1, 1] / max(K_mat[0, 0], 1e-6))
        chain = KinematicChain(morphology)
        # A HAL observation may also include finger encoders.
        arm_indices = [j.qpos_index for j in morphology.arm_joints]
        arm_q = []
        for sample in q_samples:
            q = np.asarray(sample, dtype=np.float64).reshape(-1)
            arm_q.append(q[arm_indices] if len(q) > chain.dof else q)
        pose_capsules = [chain.link_capsules_world(q) for q in arm_q]
        if not any(pose_capsules):
            raise ValueError("morphology has no link capsules for camera calibration")

        # 1. Static background analysis + RANSAC tabletop plane removal.
        stack = np.stack(
            [np.where((d > 0.05) & (d < 5.0) & np.isfinite(d), d, np.nan) for d in depths],
            axis=0,
        )
        finite_stack = np.isfinite(stack)
        valid_counts = np.sum(finite_stack, axis=0)
        d_min = np.min(np.where(finite_stack, stack, np.inf), axis=0)
        d_max = np.max(np.where(finite_stack, stack, -np.inf), axis=0)

        static_mask = (valid_counts >= max(2, K_frames - 1)) & ((d_max - d_min) < 0.015)
        table_plane: tuple[np.ndarray, float, float] | None = None
        if int(np.sum(static_mask)) >= 80:
            vs, us = np.where(static_mask)
            d_med = 0.5 * (d_min[vs, us] + d_max[vs, us])
            static_pts = _unproject_pixels(np.column_stack((us, vs, d_med)), K_mat)
            table_plane = _fit_plane_ransac(static_pts, dist_thresh=0.006, n_trials=160)

        prior = None if extrinsics_init is None else np.asarray(extrinsics_init, dtype=float).reshape(4, 4)
        height = None
        if table_plane is not None and prior is not None and not do_focal and K_frames >= 3:
            n_tbl, d_tbl, _ = table_plane
            z0 = float(morphology.base_pose.p[2]) if table_z_m is None else float(table_z_m)
            if prior[2, :3] @ n_tbl > 0.85 and abs(prior[2, 3] - z0 - d_tbl) < 0.15:
                height = z0 + d_tbl

        clouds: list[np.ndarray] = []
        rng = np.random.default_rng(194)
        fg_uvd: list[np.ndarray] = []
        for k in range(K_frames):
            dk = stack[k]
            valid_k = np.isfinite(dk)
            # A single dropped return on a static surface is common in RGB-D.
            # Keep foreground over empty space and measured depth changes.
            moving_fg = valid_k & ((valid_counts <= K_frames // 2) | (dk + 0.022 < d_max))

            if table_plane is not None:
                n_tbl, d_tbl, _ = table_plane
                vv, uu = np.where(valid_k)
                pts_k = _unproject_pixels(np.column_stack((uu, vv, dk[vv, uu])), K_mat)
                above = (pts_k @ n_tbl + d_tbl) > 0.018
                if height is not None:
                    cloud = pts_k[above]
                    clouds.append(cloud[::max(1, math.ceil(len(cloud) / 8000))])
                above_mask = np.zeros((H, W), dtype=bool)
                above_mask[vv[above], uu[above]] = True
                mask_k = moving_fg & above_mask
                if int(np.sum(mask_k)) < 80:
                    mask_k = valid_k & above_mask
            else:
                mask_k = moving_fg
                if int(np.sum(mask_k)) < 80:
                    mask_k = valid_k

            vv, uu = np.where(mask_k)
            if len(uu) == 0:
                fg_uvd.append(np.empty((0, 3), dtype=np.float64))
                continue
            if len(uu) > max_points_per_frame:
                sel = rng.choice(len(uu), max_points_per_frame, replace=False)
                uu, vv = uu[sel], vv[sel]
            fg_uvd.append(np.column_stack((uu.astype(np.float64), vv.astype(np.float64), dk[vv, uu])))

        total_fg = sum(len(a) for a in fg_uvd)
        if total_fg < 20:
            raise ValueError("insufficient foreground depth points for camera calibration")

        if height is not None and prior is not None and table_plane is not None:
            points = [_unproject_pixels(uvd, K_mat) for uvd in fg_uvd]
            seed = _seed_table_pose(prior, table_plane[0], height, points, pose_capsules)
            pose = _refine_link_motion(seed, points, clouds, pose_capsules, chain, arm_q)
            if pose is not None:
                errors = np.concatenate([
                    np.abs(point_to_capsules_distance(pc @ pose[:3, :3].T + pose[:3, 3], caps)[0])
                    for pc, caps in zip(points, pose_capsules)
                ])
                return CameraCalibration(
                    intrinsics=K_mat,
                    extrinsics=pose,
                    frame="world",
                    residual_m=float(np.median(errors)),
                    inlier_ratio=float(np.mean(errors < 0.015)),
                    method="table_link_motion_icp",
                )

        # Precompute capsule midpoints centroid across all poses for translation anchoring.
        cap_mids = np.vstack(
            [
                np.array([0.5 * (p0 + p1) for p0, p1, _ in caps], dtype=np.float64)
                for caps in pose_capsules
                if caps
            ]
        )
        robot_centroid_w = cap_mids.mean(axis=0)

        def _score_pose(R: np.ndarray, t: np.ndarray, K_cur: np.ndarray, stride: int = 3) -> float:
            errs = []
            for uvd, caps in zip(fg_uvd, pose_capsules):
                if not len(uvd):
                    continue
                pc = _unproject_pixels(uvd[::stride], K_cur)
                pw = pc @ R.T + t
                sd, _, _, _ = point_to_capsules_distance(pw, caps)
                errs.append(np.minimum(np.abs(sd), 0.15))
            return float(np.mean(np.concatenate(errs))) if errs else float("inf")

        # 2. Coarse initialization / multi-start yaw grid search.
        all_cam_pts = np.vstack([_unproject_pixels(u, K_mat) for u in fg_uvd if len(u)])
        fg_centroid_c = all_cam_pts.mean(axis=0)
        candidates: list[tuple[float, np.ndarray, np.ndarray]] = []

        if extrinsics_init is not None:
            T0 = np.asarray(extrinsics_init, dtype=np.float64).reshape(4, 4)
            R_init = T0[:3, :3].copy()
            t_init = T0[:3, 3].copy()
            candidates.append((_score_pose(R_init, t_init, K_mat), R_init, t_init))
            # Also seed a coarse yaw grid around R_init (handling up to +/-45 deg yaw/pose error).
            for yaw_deg in (-36.0, -24.0, -12.0, 0.0, 12.0, 24.0, 36.0):
                Rz = rodrigues(np.array([0.0, 0.0, 1.0]), math.radians(yaw_deg))
                R_cand = Rz @ R_init
                t_cand = robot_centroid_w - R_cand @ fg_centroid_c
                candidates.append((_score_pose(R_cand, t_cand, K_mat), R_cand, t_cand))
        else:
            if table_plane is not None:
                n_tbl, d_tbl, _ = table_plane
                R_base = _rotation_aligning_z(n_tbl)
                z_base = float(morphology.base_pose.p[2])
                t_z_est = z_base + d_tbl
            else:
                R_base = np.eye(3, dtype=np.float64)
                t_z_est = None
            for yaw in np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False):
                Rz = rodrigues(np.array([0.0, 0.0, 1.0]), float(yaw))
                R_cand = Rz @ R_base
                t_cand = robot_centroid_w - R_cand @ fg_centroid_c
                if t_z_est is not None:
                    t_cand = t_cand.copy()
                    t_cand[2] = t_z_est
                candidates.append((_score_pose(R_cand, t_cand, K_mat), R_cand, t_cand))

        candidates.sort(key=lambda item: item[0])
        # Always include extrinsics_init if provided, plus top coarse grid seeds.
        seeds: list[tuple[np.ndarray, np.ndarray]] = []
        if extrinsics_init is not None:
            T0 = np.asarray(extrinsics_init, dtype=np.float64).reshape(4, 4)
            seeds.append((T0[:3, :3].copy(), T0[:3, 3].copy()))
        for _, Rc, tc in candidates[:4]:
            seeds.append((Rc.copy(), tc.copy()))

        # 3. Damped Gauss-Newton / IRLS point-to-capsule ICP.
        def _refine_icp(
            R_start: np.ndarray, t_start: np.ndarray, K_start: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
            R = R_start.copy()
            t = t_start.copy()
            K_cur = K_start.copy()
            fx_init = float(K_cur[0, 0])
            lam = 1e-3

            for it in range(32):
                gate = max(0.005, 0.08 * (0.84**it))
                fit_f = do_focal and it >= 8
                n_vars = 7 if fit_f else 6
                H_mat = np.zeros((n_vars, n_vars), dtype=np.float64)
                g_vec = np.zeros(n_vars, dtype=np.float64)
                use_front = it < 8
                fx_cur = float(K_cur[0, 0])

                for uvd, caps in zip(fg_uvd, pose_capsules):
                    if not len(uvd):
                        continue
                    pc = _unproject_pixels(uvd, K_cur)
                    pw = pc @ R.T + t
                    sd, surf, nrm, cidx = point_to_capsules_distance(pw, caps)

                    # During early iterations, enforce front-facing capsule normals so points
                    # that briefly land behind a capsule axis are pulled onto the visible face.
                    if use_front:
                        v_cam = t[None, :] - pw
                        back = np.einsum("ij,ij->i", nrm, v_cam) < -0.15
                        if np.any(back):
                            # Pull toward camera-facing side of the matched capsule.
                            for idx_b in np.flatnonzero(back):
                                p0, p1, rad = caps[int(cidx[idx_b])]
                                ab = p1 - p0
                                ab_sq = float(np.dot(ab, ab))
                                s = (
                                    float(np.clip(np.dot(pw[idx_b] - p0, ab) / ab_sq, 0.0, 1.0))
                                    if ab_sq > 1e-12
                                    else 0.0
                                )
                                c_ax = p0 + s * ab
                                to_cam = t - c_ax
                                if ab_sq > 1e-12:
                                    u_ab = ab / math.sqrt(ab_sq)
                                    to_cam = to_cam - float(np.dot(to_cam, u_ab)) * u_ab
                                tc_n = float(np.linalg.norm(to_cam))
                                if tc_n > 1e-6:
                                    nf = to_cam / tc_n
                                    nrm[idx_b] = nf
                                    sd[idx_b] = float(np.dot(pw[idx_b] - (c_ax + rad * nf), nf))

                    # Cauchy IRLS robust weight.
                    w = 1.0 / (1.0 + (sd / gate) ** 2)
                    rhs = -sd  # We want phi(pw + dp) = phi + J @ dx = 0 => J @ dx = -phi.
                    J_pose = np.hstack((np.cross(pw, nrm), nrm))  # (M, 6)
                    if fit_f:
                        # Dimensionless relative focal update s_f = df / fx:
                        # dp_c / d(s_f) = [-x_c, -y_c, 0] (same O(1) metric scale as pose).
                        dpc_dsf = np.column_stack((-pc[:, 0], -pc[:, 1], np.zeros(len(pc))))
                        dpw_dsf = dpc_dsf @ R.T
                        jf = np.einsum("ij,ij->i", nrm, dpw_dsf)[:, None]
                        J = np.hstack((J_pose, jf))
                    else:
                        J = J_pose

                    Jw = J * w[:, None]
                    H_mat += Jw.T @ J
                    g_vec += Jw.T @ rhs

                damp = np.diag([lam] * n_vars)
                try:
                    dx = np.linalg.solve(H_mat + damp, g_vec)
                except np.linalg.LinAlgError:
                    break

                dw = dx[:3]
                dt = dx[3:6]
                w_norm = float(np.linalg.norm(dw))
                t_norm = float(np.linalg.norm(dt))
                scale = 1.0
                if w_norm > 0.15:
                    scale = min(scale, 0.15 / w_norm)
                if t_norm > 0.10:
                    scale = min(scale, 0.10 / t_norm)
                dw *= scale
                dt *= scale

                if w_norm * scale > 1e-10:
                    dR = rodrigues(dw, float(np.linalg.norm(dw)))
                else:
                    dR = np.eye(3, dtype=np.float64)

                R = dR @ R
                t = dR @ t + dt
                # Re-orthonormalize R cleanly.
                u_r, _, vt_r = np.linalg.svd(R)
                R = u_r @ np.diag([1.0, 1.0, 1.0 if np.linalg.det(u_r @ vt_r) >= 0 else -1.0]) @ vt_r

                dsf_step = 0.0
                if fit_f:
                    dsf_step = float(np.clip(dx[6] * scale, -0.08, 0.08))
                    fx_new = float(np.clip(fx_cur * (1.0 + dsf_step), 0.55 * fx_init, 1.55 * fx_init))
                    K_cur[0, 0] = fx_new
                    K_cur[1, 1] = fx_new * aspect

                if (
                    (not do_focal or it >= 10)
                    and float(np.linalg.norm(dw)) < 1e-6
                    and float(np.linalg.norm(dt)) < 1e-6
                    and abs(dsf_step) < 1e-5
                ):
                    break

            all_sd = []
            for uvd, caps in zip(fg_uvd, pose_capsules):
                if not len(uvd):
                    continue
                pc = _unproject_pixels(uvd, K_cur)
                pw = pc @ R.T + t
                sd, _, _, _ = point_to_capsules_distance(pw, caps)
                all_sd.append(np.abs(sd))
            abs_err = np.concatenate(all_sd)
            med_err = float(np.median(abs_err))
            inlier_r = float(np.mean(abs_err < 0.015))
            return R, t, K_cur, med_err, inlier_r

        best_res: tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None = None
        for R_s, t_s in seeds:
            res = _refine_icp(R_s, t_s, K_mat)
            if best_res is None or res[3] < best_res[3]:
                best_res = res
            if best_res[3] < 0.0025 and best_res[4] > 0.85:
                break

        # If residual suggests a back-face lock, retry shifted slightly toward the camera.
        assert best_res is not None
        if best_res[3] > 0.006:
            R_b, t_b, K_b, _, _ = best_res
            res_shift = _refine_icp(R_b, t_b - 0.06 * R_b[:, 2], K_b)
            if res_shift[3] < best_res[3]:
                best_res = res_shift

        R_opt, t_opt, K_opt, residual_m, inlier_ratio = best_res
        T_out = np.eye(4, dtype=np.float64)
        T_out[:3, :3] = R_opt
        T_out[:3, 3] = t_opt

        return CameraCalibration(
            intrinsics=K_opt,
            extrinsics=T_out,
            frame="world",
            residual_m=residual_m,
            inlier_ratio=inlier_ratio,
            method="capsule_irls_icp",
        )

    @staticmethod
    def recalibrate_wrist_camera(
        depth_frames: Sequence[np.ndarray],
        wrist_poses: Sequence[Transform],
        intrinsics: np.ndarray,
        nominal_T_ee_cam: np.ndarray,
        *,
        table_z_m: float | None = None,
    ) -> CameraCalibration:
        """Recover a bumped/knocked wrist camera's orientation & height offset.

        Fits RANSAC tabletop planes in 3–4 wrist depth frames and solves the
        hand-eye orientation (Kabsch/Wahba SVD) and mount translation/height offset
        against known wrist FK poses (distilled from ``depth_mono_fine_handeye.py``).
        """
        if len(depth_frames) < 3 or len(depth_frames) != len(wrist_poses):
            raise ValueError("need at least 3 depth frames matching wrist_poses")

        K_mat = np.asarray(intrinsics, dtype=np.float64).reshape(3, 3).copy()
        T_nom = np.asarray(nominal_T_ee_cam, dtype=np.float64).reshape(4, 4)
        R_nom = T_nom[:3, :3]
        t_nom = T_nom[:3, 3]

        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_list: list[np.ndarray] = []
        n_list: list[np.ndarray] = []
        d_list: list[float] = []
        pz_list: list[float] = []
        inlier_ratios: list[float] = []

        for df, pose in zip(depth_frames, wrist_poses):
            depth = np.asarray(df, dtype=np.float64)
            vv, uu = np.where((depth > 0.05) & (depth < 3.0) & np.isfinite(depth))
            if len(uu) < 50:
                continue
            pts_c = _unproject_pixels(
                np.column_stack((uu.astype(np.float64), vv.astype(np.float64), depth[vv, uu])),
                K_mat,
            )
            # Expected world-up normal expressed in wrist frame, then in nominal camera frame.
            u_k = pose.R.T @ world_up
            n_exp = R_nom.T @ u_k
            # Allow up to ~35 deg bump from nominal camera orientation.
            plane = _fit_plane_ransac(
                pts_c,
                dist_thresh=0.005,
                n_trials=160,
                expected_normal=n_exp,
                min_normal_cos=0.78,
            )
            if plane is None:
                continue
            n_k, d_k, inl = plane
            # Ensure n_k points along world +Z (aligned with n_exp).
            if float(np.dot(n_k, n_exp)) < 0.0:
                n_k = -n_k
                d_k = -d_k
            u_list.append(u_k)
            n_list.append(n_k)
            d_list.append(d_k)
            pz_list.append(float(pose.p[2]))
            inlier_ratios.append(inl)

        if len(u_list) < 3:
            raise ValueError(
                f"need tabletop plane detections in at least 3 wrist poses, got {len(u_list)}"
            )

        U_mat = np.stack(u_list, axis=0)  # (M, 3) world-up in wrist frame
        N_mat = np.stack(n_list, axis=0)  # (M, 3) observed table normal in camera frame
        d_vec = np.asarray(d_list, dtype=np.float64)
        pz_vec = np.asarray(pz_list, dtype=np.float64)

        # 1. Solve R_ee_cam @ n_k = u_k via exact Kabsch SVD (with tiny prior guard for degenerate yaw).
        R_fit = _kabsch_so3(N_mat, U_mat, prior_R=R_nom, prior_weight=1e-6)

        # 2. Solve u_k^T @ t_ee_cam - z_table = d_k - p_k[2] for mount offset t_ee_cam.
        rhs = d_vec - pz_vec
        if table_z_m is not None:
            # Known table height -> solve 3-DoF mount translation relative to nominal with mild rank guard.
            b = rhs + float(table_z_m) - U_mat @ t_nom
            A = U_mat
            svals = np.linalg.svd(A, compute_uv=False)
            reg = 1e-6 if (len(svals) >= 3 and svals[-1] > 0.08) else 1e-2
            dt = np.linalg.solve(A.T @ A + reg * np.eye(3), A.T @ b)
            t_fit = t_nom + dt
            height_res = U_mat @ t_fit - float(table_z_m) - rhs
        else:
            # Unknown table height -> jointly solve (dt, z_table) in u_k^T @ dt - z_table = rhs - u_k^T @ t_nom.
            b = rhs - U_mat @ t_nom
            A = np.column_stack((U_mat, -np.ones(len(U_mat), dtype=np.float64)))
            svals = np.linalg.svd(A, compute_uv=False)
            # Gentle regularization on dt if tilt diversity is small, zero regularization on z_table.
            dt_reg = 1e-5 if (len(svals) >= 4 and svals[-1] > 0.05) else 5e-3
            reg_mat = np.diag([dt_reg, dt_reg, dt_reg, 0.0])
            sol = np.linalg.solve(A.T @ A + reg_mat, A.T @ b)
            dt = sol[:3]
            z_tbl = float(sol[3])
            t_fit = t_nom + dt
            height_res = U_mat @ t_fit - z_tbl - rhs

        normal_res = np.linalg.norm(N_mat @ R_fit.T - U_mat, axis=1)
        # Combined metric residual (height error + normal angle * typical working distance 0.4 m).
        residual_m = float(
            math.sqrt(float(np.mean(height_res**2)) + float(np.mean((0.4 * normal_res) ** 2)))
        )

        T_out = np.eye(4, dtype=np.float64)
        T_out[:3, :3] = R_fit
        T_out[:3, 3] = t_fit

        return CameraCalibration(
            intrinsics=K_mat,
            extrinsics=T_out,
            frame="wrist",
            residual_m=residual_m,
            inlier_ratio=float(np.mean(inlier_ratios)),
            method="wrist_table_plane_handeye",
        )
