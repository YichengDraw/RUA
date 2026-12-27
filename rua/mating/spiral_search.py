"""Search geometry and contact decisions for an encoder-guarded insertion."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import asinh, ceil, cos, hypot, pi, sin, sqrt

import numpy as np

from rua.types import normalize, rodrigues


def orthonormal_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a right-handed search frame. Downward insertion uses (+X, -Y, -Z)."""
    n = normalize(np.asarray(axis, dtype=float).reshape(3))
    if not np.isfinite(n).all():
        raise ValueError("insertion axis must be finite")
    ref = np.eye(3)[np.argmin(np.abs(n))]
    u = normalize(ref - n * (n @ ref))
    return u, np.cross(n, u), n


def chamfer_tilt_rotation(
    insert_axis: np.ndarray, tilt_dir: np.ndarray, tilt_deg: float
) -> np.ndarray:
    """World-frame rotation tipping the peg toward a lateral lead-in direction."""
    if tilt_deg == 0:
        return np.eye(3)
    u, _, n = orthonormal_basis(insert_axis)
    axis = np.cross(n, tilt_dir)
    if np.linalg.norm(axis) < 1e-12:
        axis = np.cross(n, u)
    return rodrigues(axis, np.deg2rad(tilt_deg))


@dataclass(frozen=True)
class SpiralSearchPolicy:
    """Equal-arc samples of an Archimedean spiral with a closing rim sweep.

    By default the closing sweep runs just inside the rim. A 2.05 mm
    turn spacing and sample arc cover a 15 mm disk at 1.5 mm clearance
    in under 200 samples. An explicit pitch requests finer coverage:
    in units of requested pitch, both turn spacing and sample arc are <= 0.6.
    On any ray, successive crossings (including origin and rim) bracket the
    query with a gap <= 0.6. If the inner crossing is within 0.2, its nearest
    sample is within another 0.3. Otherwise the outer crossing is within 0.4.
    For that crossing, linearly weight its two adjacent samples by arc length.
    Radius is concave in arc length, even at the transition to the rim, so
    their mean projects no farther out than the crossing. Their mean squared
    distance to the query is thus <= 0.4² + 0.6²/4 = 0.5² (chords <= arcs).
    At least one sample attains this bound or better.
    """

    search_radius_m: float = 0.015
    spiral_pitch_m: float | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.search_radius_m) or self.search_radius_m < 0:
            raise ValueError("search_radius_m must be finite and nonnegative")
        if self.spiral_pitch_m is not None and (
            not np.isfinite(self.spiral_pitch_m) or self.spiral_pitch_m <= 0
        ):
            raise ValueError("spiral_pitch_m must be finite and positive")

    chamfer_tilt_rotation = staticmethod(chamfer_tilt_rotation)

    def __iter__(self) -> Iterator[tuple[float, float]]:
        return self.offsets()

    def offsets(self) -> Iterator[tuple[float, float]]:
        """Yield (du, dv) in metres, generating only the requested prefix."""
        yield 0.0, 0.0
        radius = self.search_radius_m
        if radius == 0:
            return
        if self.spiral_pitch_m is None:
            spacing = min(0.00205, radius)
            radius -= 0.48 * spacing
        else:
            spacing = 0.6 * self.spiral_pitch_m
        b = spacing / (2 * pi)  # r = b * theta
        end = radius / b
        spiral = 0.5 * b * (end * hypot(1, end) + asinh(end))
        length = spiral + 2 * pi * radius
        count = ceil(length / spacing)
        ds = length / count
        for i in range(1, count + 1):
            s = i * ds
            if s < spiral:
                # Invert the exact integral of b * sqrt(1 + theta²) by Newton.
                theta = sqrt(2 * s / b)
                for _ in range(5):
                    h = hypot(1, theta)
                    theta -= (0.5 * (theta * h + asinh(theta)) - s / b) / h
                r = b * theta
            else:
                theta = end + (s - spiral) / radius
                r = radius
            yield r * cos(theta), r * sin(theta)


@dataclass(frozen=True)
class ContactMonitor:
    """Distances are in metres. Effort is optional and in arm sensor units."""

    touchdown_residual_m: float = 0.002
    drop_threshold_m: float = 0.003
    lateral_limit_m: float = 0.0025
    wedge_residual_m: float = 0.001
    effort_threshold: float = 8.0

    @staticmethod
    def axial_progress(
        p_obs: np.ndarray, ref_point: np.ndarray, insert_axis: np.ndarray
    ) -> float:
        return float((np.asarray(p_obs) - ref_point) @ normalize(insert_axis))

    def detect_touchdown(
        self,
        cmd_axial_step: float,
        obs_axial_step: float,
        axial_residual_m: float,
        effort_norm: float | None = None,
    ) -> bool:
        return cmd_axial_step > 0 and (
            obs_axial_step < 0.30 * cmd_axial_step
            or axial_residual_m > self.touchdown_residual_m
            or (
                effort_norm is not None
                and effort_norm > self.effort_threshold
                and obs_axial_step < 0.5 * cmd_axial_step
            )
        )

    def detect_hole_engagement(
        self, obs_axial_m: float, touchdown_axial_m: float, lateral_residual_m: float
    ) -> bool:
        return (
            obs_axial_m - touchdown_axial_m >= self.drop_threshold_m
            and lateral_residual_m <= self.lateral_limit_m
        )

    def detect_wedge(
        self,
        obs_axial_step: float,
        cmd_axial_step: float,
        residual_norm: float,
        effort_norm: float | None = None,
    ) -> bool:
        return (
            cmd_axial_step > 0
            and obs_axial_step < 0.30 * cmd_axial_step
            and (
                residual_norm >= self.wedge_residual_m
                or (effort_norm is not None and effort_norm > self.effort_threshold)
            )
        )


def _entry_plane(points: np.ndarray, hint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit the first well-supported face along the approach, ignoring sidewalls."""
    n = hint
    axial = points @ hint
    front, back = np.quantile(axial, [0.02, 0.98])
    band = points[axial <= front + 0.20 * (back - front) + 0.0015]
    center = np.median(band, axis=0)
    tol = 0.002
    # A tilted face can extend outside the initial band. Score candidates on
    # all returns, penalizing points in front of the fitted face.
    pool = points[axial <= np.quantile(axial, 0.45)]
    rng = np.random.default_rng(0)
    best = -np.inf
    for a, b, c in rng.choice(pool, size=(96, 3)):
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-10:
            continue
        normal = normalize(normal)
        if normal @ hint < 0:
            normal = -normal
        if normal @ hint < 0.85:
            continue
        depth = (points - a) @ normal
        score = np.count_nonzero(abs(depth) < tol) - 2 * np.count_nonzero(depth < -tol)
        if score > best:
            best, center, n = score, a, normal
    for _ in range(2):
        face = points[abs((points - center) @ n) < tol]
        if len(face) < 3:
            raise ValueError("insufficient returns on the socket face")
        center = face.mean(axis=0)
        _, _, vt = np.linalg.svd(face - center, full_matrices=False)
        normal = vt[-1]
        n = normal if normal @ hint >= 0 else -normal
    if n[2] < -np.cos(np.deg2rad(1)):
        n = np.array([0.0, 0.0, -1.0])
    return center, n


def _cavity_center(
    rim: np.ndarray, recessed: np.ndarray, *, paired_slots: bool, side_facing: bool = False,
) -> np.ndarray:
    """Locate an interior recess, or a connected missing-return region in the face."""
    if len(rim) < 3 or np.linalg.matrix_rank(rim - rim.mean(axis=0)) < 2:
        raise ValueError("socket rim must span a plane")
    p_min, p_max = rim.min(axis=0), rim.max(axis=0)
    midpoint = 0.5 * (p_min + p_max)
    # Sparse sampling can close a gap at the outer edge into a false hole.
    if len(rim) < 250:
        return midpoint

    from scipy import ndimage
    from scipy.spatial import ConvexHull, cKDTree

    lo, hi = np.quantile(rim, [0.01, 0.99], axis=0)
    span = hi - lo
    fallback = midpoint if side_facing else (lo + hi) / 2

    def interior(candidate: np.ndarray) -> bool:
        # Central 60% along each axis leaves 20% clear at both edges.
        return not side_facing or np.all(abs(candidate - midpoint) <= 0.30 * (p_max - p_min))

    # The opening stays visible even if just one side of the floor returns
    # depth. Bridge ordinary sampling gaps, then flood from outside the rim.
    tree = cKDTree(rim)
    spacing = np.median(tree.query(rim, k=3)[0][:, 2])
    cell = max(0.0004, max(span) / 200)
    pad = max(0.004, 4 * spacing)
    x, y = [np.arange(a - pad, b + pad, cell) for a, b in zip(lo, hi)]
    grid = np.stack(np.meshgrid(x, y), axis=-1)
    distance = tree.query(grid)[0]
    # A single side-facing opening should span several sample spacings.
    min_samples = 9 if side_facing and not paired_slots else 3
    min_area = max(cell**2 if paired_slots else 0.002**2, min_samples * spacing**2)
    for scale in (1.25, 1.6):
        filled = distance <= max(0.001, scale * spacing)
        holes = ndimage.binary_fill_holes(filled) & ~filled
        labels, count = ndimage.label(holes)
        areas = np.bincount(labels.ravel(), minlength=count + 1)[1:]
        centers = []
        for idx in np.argsort(areas)[::-1]:
            # The dilation above leaves only a thin stripe in a blade slot.
            if areas[idx] * cell**2 < min_area:
                break
            mask = labels == idx + 1
            row, col = np.argwhere(mask).mean(axis=0).round().astype(int)
            if mask[row, col]:  # Exclude gaps between nested contours.
                candidate = grid[mask].mean(axis=0)
                if not interior(candidate):
                    continue
                centers.append(candidate)
                if len(centers) == (2 if paired_slots else 1):
                    return np.mean(centers, axis=0)
    if paired_slots:
        # A symmetric two-pin receptacle can be below the camera resolution.
        # Never point the midpoint of the plug at just one visible slot.
        return fallback
    if len(recessed):
        # An incomplete contour can still have good floor returns. Reject the
        # outer walls, including corners of non-axis-aligned parts.
        edges = ConvexHull(rim).equations
        inset = max(0.002, 0.08 * min(span))
        inside = np.all(recessed @ edges[:, :2].T + edges[:, 2] < -inset, axis=1)
        if np.count_nonzero(inside) >= max(5, min_samples, 0.01 * len(rim)):
            candidate = np.median(recessed[inside], axis=0)
            if interior(candidate):
                return candidate
    return fallback


def estimate_socket_entry_from_cloud(
    socket_points: np.ndarray, *, insert_axis_hint: np.ndarray | None = None,
    paired_slots: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the aperture center *on the rim plane* and inward world axis.

    Pass a socket cluster's world-frame RGB-D points. The default approach is
    downward. A side approach needs a hint to select the accessible face.
    For a symmetric two-blade socket, request the midpoint of the paired slots.
    """
    points = np.asarray(socket_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("expected socket points of shape (N, 3)")
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 6:
        raise ValueError("need at least six finite socket points")
    hint = np.array([0.0, 0.0, -1.0]) if insert_axis_hint is None else insert_axis_hint
    origin, axis = _entry_plane(points, orthonormal_basis(hint)[2])
    u, v, n = orthonormal_basis(axis)
    frame = np.column_stack((u, v))
    depth = (points - origin) @ n
    uv = (points - origin) @ frame
    center = _cavity_center(
        uv[abs(depth) < 0.002], uv[depth > 0.0025], paired_slots=paired_slots,
        side_facing=abs(n[2]) < np.linalg.norm(n[:2]),
    )
    return origin + frame @ center, n
