"""Fast vectorized 3D occupancy voxelization and Euclidean Signed Distance Field."""

from __future__ import annotations

import math

import numpy as np

from rua.types import OccupancyESDF


class ESDFBuilder:
    """Build and query 3D workspace Euclidean Signed Distance Fields from point clouds."""

    @staticmethod
    def build(
        obstacle_points: np.ndarray | None,
        *,
        table_z_m: float | None = None,
        voxel_size: float = 0.015,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        inflation_m: float = 0.0,
    ) -> OccupancyESDF:
        """Voxelize obstacle points (+ optional table plane) and compute exact 3D ESDF."""
        from scipy.ndimage import distance_transform_edt

        h = float(voxel_size)
        if not math.isfinite(h) or h <= 0.0:
            raise ValueError("voxel_size must be positive and finite")
        inflate = float(inflation_m)
        if not math.isfinite(inflate) or inflate < 0.0:
            raise ValueError("inflation_m must be finite and non-negative")

        if obstacle_points is None:
            pts = np.empty((0, 3), dtype=np.float64)
        else:
            raw = np.asarray(obstacle_points, dtype=np.float64)
            if raw.size == 0:
                pts = np.empty((0, 3), dtype=np.float64)
            else:
                pts = raw.reshape(-1, 3)
                finite_mask = np.all(np.isfinite(pts), axis=1)
                if not np.all(finite_mask):
                    pts = pts[finite_mask]

        if bounds is not None:
            lo = np.asarray(bounds[0], dtype=np.float64).reshape(3).copy()
            hi = np.asarray(bounds[1], dtype=np.float64).reshape(3).copy()
            if not (np.isfinite(lo).all() and np.isfinite(hi).all()) or np.any(hi <= lo):
                raise ValueError("bounds must be finite with hi > lo in all axes")
        else:
            pad = max(0.25, 4.0 * h)
            if len(pts) > 0:
                lo = pts.min(axis=0) - pad
                hi = pts.max(axis=0) + pad
                if table_z_m is not None:
                    tz = float(table_z_m)
                    lo[2] = min(lo[2], tz - 3.0 * h)
                    hi[2] = max(hi[2], tz + 0.50)
            else:
                z_ref = 0.0 if table_z_m is None else float(table_z_m)
                lo = np.array([-0.45, -0.45, z_ref - 0.06], dtype=np.float64)
                hi = np.array([0.45, 0.45, z_ref + 0.54], dtype=np.float64)
            if table_z_m is not None:
                # Snap origin z so table_z_m aligns directly on a voxel face.
                tz = float(table_z_m)
                k_below = max(2, int(math.ceil((tz - lo[2]) / h)))
                lo[2] = tz - k_below * h

        shape = np.maximum(np.ceil((hi - lo) / h - 1e-9).astype(np.int64), 2)
        occupied = np.zeros((int(shape[0]), int(shape[1]), int(shape[2])), dtype=bool)

        if len(pts) > 0:
            idx = np.floor((pts - lo) / h).astype(np.int64)
            in_box = (
                (idx[:, 0] >= 0)
                & (idx[:, 0] < shape[0])
                & (idx[:, 1] >= 0)
                & (idx[:, 1] < shape[1])
                & (idx[:, 2] >= 0)
                & (idx[:, 2] < shape[2])
            )
            if np.any(in_box):
                v = idx[in_box]
                occupied[v[:, 0], v[:, 1], v[:, 2]] = True

        if table_z_m is not None:
            tz = float(table_z_m)
            z_centers = lo[2] + (np.arange(shape[2], dtype=np.float64) + 0.5) * h
            table_slices = z_centers <= tz + 1e-9
            if np.any(table_slices):
                occupied[:, :, table_slices] = True

        has_occ = bool(np.any(occupied))
        has_free = bool(np.any(~occupied))
        if not has_occ:
            free_dist = max(1.0, float(np.linalg.norm(shape * h)))
            esdf_m = np.full(occupied.shape, free_dist - inflate, dtype=np.float32)
        elif not has_free:
            esdf_m = np.full(occupied.shape, -0.5 * h - inflate, dtype=np.float32)
        else:
            # Walls and shelves often have a repeated cross section. Combine
            # exact 2D distances with the axial distance to each slab.
            sections = []
            for axis in range(3):
                view = np.moveaxis(occupied, axis, 2)
                cuts = np.flatnonzero(np.any(view[..., 1:] != view[..., :-1], axis=(0, 1))) + 1
                sections.append((len(cuts), axis, cuts))
            count, axis, changes = min(sections)
            if count <= 4 and shape[axis] >= 12:
                slabs = np.moveaxis(occupied, axis, 2)
                free = ~slabs
                z = np.arange(slabs.shape[2])
                sq = np.full(slabs.shape, np.inf)
                for start, stop in zip(np.r_[0, changes], np.r_[changes, len(z)]):
                    footprint = slabs[..., start]
                    dz2 = np.maximum(0, np.maximum(start - z, z - stop + 1)) ** 2
                    for source, target in ((footprint, free), (~footprint, slabs)):
                        if not source.any():
                            continue
                        d2 = 0 if source.all() else distance_transform_edt(~source)[..., None] ** 2
                        np.minimum(sq, d2 + dz2, out=sq, where=target)
                esdf_raw = np.sqrt(sq, out=sq)
                esdf_raw -= 0.5
                np.negative(esdf_raw, where=slabs, out=esdf_raw)
                esdf_raw = np.moveaxis(esdf_raw, 2, axis)
            else:
                # The nearest free cell is in the occupied extent or its one-cell halo.
                extents = []
                for axis in range(3):
                    other_axes = tuple(i for i in range(3) if i != axis)
                    indices = np.flatnonzero(occupied.any(axis=other_axes))
                    extents.append(slice(max(0, indices[0] - 1), indices[-1] + 2))
                roi = tuple(extents)
                d_in = distance_transform_edt(occupied[roi])
                esdf_raw = distance_transform_edt(~occupied)
                esdf_raw -= 0.5
                inside = occupied[roi]
                esdf_raw[roi][inside] = 0.5 - d_in[inside]
            esdf_raw *= h
            if inflate > 0.0:
                esdf_raw -= inflate
            esdf_m = esdf_raw.astype(np.float32, copy=False)

        if inflate > 0.0:
            occupied = esdf_m <= 0.0

        return OccupancyESDF(
            origin=lo,
            voxel_size=h,
            occupied=occupied,
            esdf_m=esdf_m,
        )

    @staticmethod
    def query_trilinear(esdf: OccupancyESDF, points: np.ndarray) -> np.ndarray | float:
        """Continuous trilinearly interpolated signed distance query (metres)."""
        pts = np.asarray(points, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            pts = pts[None, :]
        n = len(pts)
        if n == 0:
            return np.empty(0, dtype=np.float64)

        shape = np.asarray(esdf.esdf_m.shape, dtype=np.int64)
        h = float(esdf.voxel_size)
        rel = (pts - esdf.origin) / h
        inside = (
            (rel[:, 0] >= 0.0)
            & (rel[:, 0] < shape[0])
            & (rel[:, 1] >= 0.0)
            & (rel[:, 1] < shape[1])
            & (rel[:, 2] >= 0.0)
            & (rel[:, 2] < shape[2])
        )
        out = np.full(n, 1.0, dtype=np.float64)
        if not np.any(inside):
            return float(out[0]) if single else out

        u = rel[inside] - 0.5
        max_idx = (shape - 2).astype(np.int64)
        i0 = np.clip(np.floor(u[:, 0]).astype(np.int64), 0, max_idx[0])
        j0 = np.clip(np.floor(u[:, 1]).astype(np.int64), 0, max_idx[1])
        k0 = np.clip(np.floor(u[:, 2]).astype(np.int64), 0, max_idx[2])

        fx = np.clip(u[:, 0] - i0, 0.0, 1.0)
        fy = np.clip(u[:, 1] - j0, 0.0, 1.0)
        fz = np.clip(u[:, 2] - k0, 0.0, 1.0)

        i1 = i0 + 1
        j1 = j0 + 1
        k1 = k0 + 1
        grid = esdf.esdf_m

        c00 = grid[i0, j0, k0] * (1.0 - fz) + grid[i0, j0, k1] * fz
        c01 = grid[i0, j1, k0] * (1.0 - fz) + grid[i0, j1, k1] * fz
        c10 = grid[i1, j0, k0] * (1.0 - fz) + grid[i1, j0, k1] * fz
        c11 = grid[i1, j1, k0] * (1.0 - fz) + grid[i1, j1, k1] * fz
        c0 = c00 * (1.0 - fy) + c01 * fy
        c1 = c10 * (1.0 - fy) + c11 * fy
        out[inside] = c0 * (1.0 - fx) + c1 * fx
        return float(out[0]) if single else out

    @staticmethod
    def capsule_clearance(
        esdf: OccupancyESDF,
        capsules_world: list[tuple[np.ndarray, np.ndarray, float]],
        samples_per_capsule: int = 5,
    ) -> float:
        """Minimum signed clearance (metres) across all world-frame capsules (<0 = collision)."""
        if not capsules_world:
            return float("inf")
        base_samples = max(1, int(samples_per_capsule))
        h = float(esdf.voxel_size)

        p0s = np.empty((len(capsules_world), 3), dtype=np.float64)
        p1s = np.empty((len(capsules_world), 3), dtype=np.float64)
        radii = np.empty(len(capsules_world), dtype=np.float64)
        for idx, (p0, p1, radius) in enumerate(capsules_world):
            p0s[idx] = p0
            p1s[idx] = p1
            radii[idx] = float(radius)

        seg_lens = np.linalg.norm(p1s - p0s, axis=1)
        max_len = float(np.max(seg_lens))
        if max_len < 1e-9:
            dists = ESDFBuilder.query_trilinear(esdf, p0s)
            return float(np.min(np.asarray(dists, dtype=np.float64) - radii))

        # Adapt uniform batch sample count so thin obstacles cannot slip between spheres.
        min_step = max(float(np.min(np.maximum(radii, h))), h)
        needed = int(math.ceil(max_len / min_step)) + 1
        n_samples = min(48, max(base_samples, needed))

        ts = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
        # (C, S, 3)
        pts = p0s[:, None, :] + ts[None, :, None] * (p1s - p0s)[:, None, :]
        flat_pts = pts.reshape(-1, 3)
        flat_radii = np.repeat(radii, n_samples)

        dists = np.asarray(ESDFBuilder.query_trilinear(esdf, flat_pts), dtype=np.float64)
        return float(np.min(dists - flat_radii))

    @staticmethod
    def esdf_gradient(esdf: OccupancyESDF, points: np.ndarray) -> np.ndarray:
        """Fast analytical trilinear / finite-difference ESDF gradient pointing away from obstacles."""
        pts = np.asarray(points, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            pts = pts[None, :]
        n = len(pts)
        if n == 0:
            return np.empty((0, 3), dtype=np.float64)

        shape = np.asarray(esdf.esdf_m.shape, dtype=np.int64)
        h = float(esdf.voxel_size)
        rel = (pts - esdf.origin) / h
        inside = (
            (rel[:, 0] >= 0.0)
            & (rel[:, 0] < shape[0])
            & (rel[:, 1] >= 0.0)
            & (rel[:, 1] < shape[1])
            & (rel[:, 2] >= 0.0)
            & (rel[:, 2] < shape[2])
        )
        grad = np.zeros((n, 3), dtype=np.float64)
        if not np.any(inside):
            return grad[0] if single else grad

        u = rel[inside] - 0.5
        max_idx = (shape - 2).astype(np.int64)
        i0 = np.clip(np.floor(u[:, 0]).astype(np.int64), 0, max_idx[0])
        j0 = np.clip(np.floor(u[:, 1]).astype(np.int64), 0, max_idx[1])
        k0 = np.clip(np.floor(u[:, 2]).astype(np.int64), 0, max_idx[2])

        fx = np.clip(u[:, 0] - i0, 0.0, 1.0)
        fy = np.clip(u[:, 1] - j0, 0.0, 1.0)
        fz = np.clip(u[:, 2] - k0, 0.0, 1.0)

        i1 = i0 + 1
        j1 = j0 + 1
        k1 = k0 + 1
        grid = esdf.esdf_m

        c000 = grid[i0, j0, k0].astype(np.float64)
        c001 = grid[i0, j0, k1].astype(np.float64)
        c010 = grid[i0, j1, k0].astype(np.float64)
        c011 = grid[i0, j1, k1].astype(np.float64)
        c100 = grid[i1, j0, k0].astype(np.float64)
        c101 = grid[i1, j0, k1].astype(np.float64)
        c110 = grid[i1, j1, k0].astype(np.float64)
        c111 = grid[i1, j1, k1].astype(np.float64)

        omx = 1.0 - fx
        omy = 1.0 - fy
        omz = 1.0 - fz

        inv_h = 1.0 / h
        gx = (
            (c100 - c000) * omy * omz
            + (c101 - c001) * omy * fz
            + (c110 - c010) * fy * omz
            + (c111 - c011) * fy * fz
        ) * inv_h
        gy = (
            (c010 - c000) * omx * omz
            + (c011 - c001) * omx * fz
            + (c110 - c100) * fx * omz
            + (c111 - c101) * fx * fz
        ) * inv_h
        gz = (
            (c001 - c000) * omx * omy
            + (c011 - c010) * omx * fy
            + (c101 - c100) * fx * omy
            + (c111 - c110) * fx * fy
        ) * inv_h

        grad[inside, 0] = gx
        grad[inside, 1] = gy
        grad[inside, 2] = gz
        return grad[0] if single else grad
