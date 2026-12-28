"""Search geometry and contact decisions for an encoder-guarded insertion."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import asinh, ceil, cos, hypot, pi, sin, sqrt

import numpy as np

from rua.hal.contract import CameraFrame
from rua.types import Transform, normalize, rodrigues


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


def _entry_plane(
    points: np.ndarray, hint: np.ndarray, *, occluded: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a supported face along the approach, ignoring sidewalls."""
    n = hint
    axial = points @ hint
    front, back = np.quantile(axial, [0.02, 0.98])
    band = points[axial <= front + 0.20 * (back - front) + 0.0015]
    center = np.median(band, axis=0)
    tol = 0.004 if occluded else 0.002
    # In a wrist view the held shaft can precede the socket, so prefer the
    # dominant face. A segmented socket cloud favours the first face.
    pool = points if occluded else points[axial <= np.quantile(axial, 0.45)]
    rng = np.random.default_rng(0)
    a, b, c = rng.choice(pool, size=(96, 3)).transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    if occluded:
        # Vote once per patch of face area: the same patch on a nearby tool
        # can occupy many more pixels. Also try axial slices when a small
        # face among many sidewall returns rarely supplies a whole triple.
        u, v, _ = orthonormal_basis(hint)
        patches = np.floor(points @ np.column_stack((u, v)) / tol)
        cell = np.unique(patches, axis=0, return_inverse=True)[1].ravel()
        slices = np.arange(axial.min(), axial.max() + tol, tol)[:, None] * hint
        a = np.vstack((a, slices))
        normals = np.vstack((normals, np.broadcast_to(hint, slices.shape)))
    best = -np.inf
    for anchor, normal in zip(a, normals):
        if np.linalg.norm(normal) < 1e-10:
            continue
        normal = normalize(normal)
        if normal @ hint < 0:
            normal = -normal
        if normal @ hint < 0.85:
            continue
        depth = (points - anchor) @ normal
        inliers = abs(depth) < tol
        if occluded:
            score = np.count_nonzero(np.bincount(cell[inliers])) * (normal @ hint)
        else:
            score = np.count_nonzero(inliers) - 2 * np.count_nonzero(depth < -tol)
        if score > best:
            best, center, n = score, anchor, normal
    for _ in range(2):
        face = points[abs((points - center) @ n) < tol]
        if len(face) < 3:
            raise ValueError("insufficient returns on the socket face")
        center = face.mean(axis=0)
        _, _, vt = np.linalg.svd(face - center, full_matrices=False)
        normal = vt[-1]
        n = normal if normal @ hint >= 0 else -normal
        if occluded and n @ hint < 0.85:
            raise ValueError("socket face turned away from the approach")
    # Tabletop horizontal sockets routinely show 2-4 deg SVD normal tilt under
    # noisy D435 depth; snap near-vertical faces cleanly to world -Z.
    snap_deg = 5.0 if hint[2] < -0.99 else 1.0
    if n[2] < -np.cos(np.deg2rad(snap_deg)):
        n = np.array([0.0, 0.0, -1.0])
    return center, n


def _opening_offset(
    rim: np.ndarray,
    opening: np.ndarray,
    uv: np.ndarray,
    paired_slots: bool | None,
    *,
    horizontal_face_only: bool = False,
) -> np.ndarray | None:
    """Find a bore or the midpoint of two similarly sized blade openings."""
    from scipy import ndimage
    from scipy.spatial import ConvexHull, QhullError

    solid = rim & ~opening
    closed = ndimage.binary_closing(solid, structure=np.ones((3, 3), bool), iterations=2)

    def locate(labels: np.ndarray, support: np.ndarray) -> np.ndarray | None:
        slots = []
        cavity = None
        for i in np.argsort(support[1:])[::-1] + 1:
            if support[i] < 3:
                break
            # Exclude narrow cracks leading out of a bore, even when they
            # contain zero depth. Keep thin blade slots erased by closing.
            mask = (labels == i) & opening
            if paired_slots is not True and np.count_nonzero(mask & ~closed) >= 6:
                mask &= ~closed
            pixels = uv[mask]
            lo, hi = np.quantile(pixels, [0.02, 0.98], axis=0)
            center, span = (lo + hi) / 2, hi - lo
            if (cavity is None and support[i] >= 6
                    and span.min() >= 0.004 and span.max() <= 0.050):
                if paired_slots is False or (paired_slots is None and span.max() >= 0.020):
                    return center
                cavity = center
            if paired_slots is not False and span.max() < 0.020:
                for other, size in slots:
                    separation = np.linalg.norm(other - center)
                    if support[i] >= 0.25 * size and 0.004 <= separation <= 0.035:
                        return (center + other) / 2
                slots.append((center, support[i]))
        return None if paired_slots else cavity

    # Closing bridges cracks. Subtract the original face to keep pixel-thin
    # slots. Reject a whole enclosed gap if a finger hides much of the bore.
    gaps, count = ndimage.label(ndimage.binary_fill_holes(closed) & ~solid)
    support = np.bincount(gaps[opening], minlength=count + 1)
    rejected = support < 0.75 * np.bincount(gaps.ravel())
    rejected[0] = False
    support[rejected] = 0
    target = locate(gaps, support)
    if target is not None:
        return target

    # On a broken rim, the mouth can connect to the background. Restrict
    # the second search to the inner 80% of the dominant bright face.
    labels, count = ndimage.label(closed | solid)
    if not count:
        return None
    largest = np.argmax(np.bincount(labels[solid])[1:]) + 1
    face = uv[solid & (labels == largest)]
    if len(face) < 24:
        return None
    lo, hi = np.quantile(face, [0.01, 0.99], axis=0)
    midpoint = (lo + hi) / 2
    inside = np.all(abs(uv - midpoint) <= 0.40 * (hi - lo), axis=-1)
    # Use only opening pixels here. Foreground connected to the outside can
    # dominate an unbounded gap. Exclude exterior corners of tilted faces.
    # Only reject gaps that were enclosed even before bridging cracks.
    blocked = rejected[gaps] & ndimage.binary_fill_holes(solid)
    inside &= opening & ~blocked
    try:
        edges = ConvexHull(face).equations
    except QhullError:
        return None
    inside[inside] = np.all(uv[inside] @ edges[:, :2].T + edges[:, 2] <= 0, axis=1)
    candidates, _ = ndimage.label(inside)
    target = locate(candidates, np.bincount(candidates.ravel()))
    if target is None and paired_slots:
        # On a tall wall-outlet stand, the lower stand shifts the vertical face
        # midpoint down while the horizontal face centre stays aligned with the slots.
        return np.array([midpoint[0], 0.0]) if horizontal_face_only else midpoint
    return target


def refine_socket_entry_from_hand_camera(
    frame: CameraFrame,
    entry_point: np.ndarray,
    insert_axis: np.ndarray,
    *,
    wrist_pose: Transform | None = None,
    paired_slots: bool | None = None,
) -> np.ndarray | None:
    """Correct a side insertion TCP target laterally using a calibrated close-up.

    The held tool extends along the approach from the TCP. Its length and
    the contact depth stay unchanged. Auto mode requires a cavity or two
    slots. A known paired socket can also use its bright face midpoint.
    """
    depth, K = frame.depth_m, frame.intrinsics
    if depth is None or K is None or frame.extrinsics is None:
        return None
    camera = Transform.from_matrix(frame.extrinsics)
    if frame.frame == "wrist":
        if wrist_pose is None:
            return None
        camera = wrist_pose @ camera
    u, v, n = orthonormal_basis(insert_axis)
    entry = np.asarray(entry_point, dtype=float)
    side = abs(n[2]) < 0.35
    # Apply the table prior only when the entry is elevated above world Z=0.
    # In a socket-relative frame the origin can be at the mouth itself.
    elevated = side and entry[2] > 0.050
    if elevated:
        u = normalize(np.cross([0., 0., 1.], n))
        v = np.cross(n, u)
        width, height = (0.100, 0.085) if paired_slots else (0.105, 0.085)
        floor = 0.025
    plane = np.column_stack((u, v))

    def in_window(points: np.ndarray) -> np.ndarray:
        if elevated:
            dz = points[..., 2]
            return (abs(points @ u) <= width) & (entry[2] + dz >= floor) & (dz <= height)
        return np.all(abs(points @ plane) <= 0.110, axis=-1)

    # Keep the pixel grid, including missing returns, so a dark slot with
    # invalid depth can still be intersected with the surrounding face.
    y, x = np.indices(depth.shape, dtype=float)
    try:
        rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ (camera.R @ np.linalg.inv(K)).T
    except np.linalg.LinAlgError:
        return None
    delta = camera.p - entry + depth[..., None] * rays
    axial = delta @ n
    front, back = (0.030, 0.300) if side else (0.025, 0.240)
    valid = depth > 0
    if elevated:
        valid &= entry[2] + delta[..., 2] >= floor
    near = valid & (axial >= front) & (axial <= back) & in_window(delta)
    points = delta[near]
    if len(points) < 24:
        return None
    try:
        stride = ceil(len(points) / 2048)
        face, normal = _entry_plane(points[::stride], n, occluded=True)
    except (ValueError, np.linalg.LinAlgError):
        return None
    if normal @ n < 0.85:
        return None

    # Intersect rays at the mouth, not at the bottom of the recess. The
    # latter shifts the apparent opening sideways in an oblique wrist view.
    incidence = rays @ normal
    distance = (entry + face - camera.p) @ normal
    z = np.divide(distance, incidence, out=np.zeros_like(incidence), where=incidence > 0.1)
    mouth = camera.p - entry + z[..., None] * rays
    uv = mouth @ plane
    roi = (z > 0) & in_window(mouth) & (valid | (depth == 0))
    residual = depth - z
    rim = roi & valid & (abs(residual) <= 0.008)
    if elevated and paired_slots:
        upper = rim & (abs(delta[..., 2]) <= 0.045)
        if np.count_nonzero(upper) >= 24:
            rim = upper
    if np.count_nonzero(rim) < 24:
        return None
    opening = (depth == 0) | (residual > 0.008)
    if frame.rgb is not None:
        light = frame.rgb.mean(axis=-1)
        opening |= rim & (light < 0.62 * np.median(light[rim]))
    offset = _opening_offset(
        rim, roi & opening, uv, paired_slots, horizontal_face_only=elevated,
    )
    if offset is None:
        return None
    # A tilted approach gives each metre along v only v[2] metres of rise.
    limit = np.array([0.100, 0.035 / v[2]]) if elevated else 0.100
    return entry + plane @ np.clip(offset, -limit, limit)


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
    side_facing = abs(n[2]) < np.linalg.norm(n[:2])
    rim_uv = uv[abs(depth) < 0.002]
    if side_facing and len(rim_uv) < 40:
        # Noisy side-facing depth clouds can lose most of the face at +/-2 mm.
        wider = uv[abs(depth) < 0.005]
        if len(wider) > len(rim_uv):
            rim_uv = wider
    center = _cavity_center(
        rim_uv, uv[depth > 0.0025], paired_slots=paired_slots,
        side_facing=side_facing,
    )
    if paired_slots and side_facing:
        # Oblique views can lose upper front-face returns while still seeing
        # the top bezel just behind the face. If _cavity_center fell back to
        # the rim midpoint, restore the vertical midpoint from the front 25 mm.
        front = uv[(depth >= -0.005) & (depth <= 0.025)]
        rim_mid = 0.5 * (rim_uv.min(axis=0) + rim_uv.max(axis=0))
        if len(front) > len(rim_uv) and np.allclose(center, rim_mid, atol=1e-6):
            z_axis = int(np.argmax(np.abs(frame[2, :])))
            f_min, f_max = float(front[:, z_axis].min()), float(front[:, z_axis].max())
            r_min, r_max = float(rim_uv[:, z_axis].min()), float(rim_uv[:, z_axis].max())
            if (f_max - f_min) > (r_max - r_min) + 0.010 and (f_max - f_min) <= 0.14:
                center = center.copy()
                center[z_axis] = 0.5 * (f_min + f_max)
    return origin + frame @ center, n


def refine_socket_entry_from_face_cameras(
    cameras: tuple[CameraFrame, ...] | list[CameraFrame],
    entry_point: np.ndarray,
    insert_axis: np.ndarray,
    *,
    paired_slots: bool | None = None,
) -> np.ndarray | None:
    """Refine a side-facing socket entry using an unoccluded world-frame RGB-D view.

    Projects rays from any fixed camera facing the fitted socket plane
    ``(entry_point, insert_axis)`` onto that plane and locates the cavity
    opening before the robot arm or held shaft occludes the front face.
    """
    u, v, n = orthonormal_basis(insert_axis)
    if abs(n[2]) >= 0.35:
        return None
    entry = np.asarray(entry_point, dtype=float)
    elevated = entry[2] > 0.050
    if elevated:
        u = normalize(np.cross([0.0, 0.0, 1.0], n))
        v = np.cross(n, u)
    plane = np.column_stack((u, v))
    best_score = 0.0
    best_entry = None
    for frame in cameras:
        if frame.frame == "wrist":
            continue
        depth, K = frame.depth_m, frame.intrinsics
        if depth is None or K is None or frame.extrinsics is None:
            continue
        cam = Transform.from_matrix(frame.extrinsics)
        view_align = float(cam.R[:, 2] @ n)
        cam_dist = float((entry - cam.p) @ n)
        if view_align <= 0.35 or cam_dist <= 0.08:
            continue
        y, x = np.indices(depth.shape, dtype=float)
        try:
            rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ (cam.R @ np.linalg.inv(K)).T
        except np.linalg.LinAlgError:
            continue
        incidence = rays @ n
        z = np.divide(cam_dist, incidence, out=np.zeros_like(incidence), where=incidence > 0.1)
        mouth = cam.p - entry + z[..., None] * rays
        uv = mouth @ plane
        valid = depth > 0
        if elevated:
            in_win = (
                (abs(uv[..., 0]) <= 0.115)
                & (entry[2] + mouth[..., 2] >= 0.020)
                & (mouth[..., 2] <= 0.100)
            )
        else:
            in_win = np.all(abs(uv) <= 0.115, axis=-1)
        roi = (z > 0) & in_win & (valid | (depth == 0))
        residual = depth - z
        rim = roi & valid & (abs(residual) <= 0.010)
        if np.count_nonzero(rim) < 24:
            continue
        opening = (depth == 0) | (residual > 0.015)
        if frame.rgb is not None:
            light = frame.rgb.mean(axis=-1)
            opening |= rim & (light < 0.62 * np.median(light[rim]))
        offset = _opening_offset(
            rim, roi & opening, uv, paired_slots, horizontal_face_only=False,
        )
        if offset is None:
            continue
        limit = np.array([0.110, 0.075 / max(abs(v[2]), 0.5)]) if elevated else 0.110
        cand = entry + plane @ np.clip(offset, -limit, limit)
        score = view_align * float(np.count_nonzero(rim))
        if score > best_score:
            best_score = score
            best_entry = cand
    return best_entry
