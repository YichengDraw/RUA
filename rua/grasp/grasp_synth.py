"""True SE(3) 6-DoF grasp synthesis directly from noisy partial point clouds.

Generates and ranks collision-checked grasp candidates across five general
strategies — ``antipodal_6dof``, ``top_pinch``, ``side_pinch``, ``rim_pinch``,
and ``enveloping`` — using only reconstructed ``PerceivedObject``,
``SceneSnapshot``, and ``HandSpec`` geometry.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
import math

import numpy as np
from scipy.spatial import cKDTree

from rua.perception.pointcloud import estimate_normals
from rua.types import (
    GraspCandidate,
    HandSpec,
    PerceivedObject,
    SceneSnapshot,
    Transform,
    normalize,
    rot_to_rotvec,
)

ALL_STRATEGIES: tuple[str, ...] = (
    "antipodal_6dof",
    "top_pinch",
    "side_pinch",
    "rim_pinch",
    "enveloping",
)

UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def hand_local_basis(hand: HandSpec) -> np.ndarray:
    """Right-handed orthonormal columns ``[approach, closing, binormal]`` in wrist frame."""
    a_loc = normalize(hand.approach_axis)
    c_raw = np.asarray(hand.closing_axis, dtype=np.float64).reshape(3)
    c_proj = c_raw - float(np.dot(c_raw, a_loc)) * a_loc
    if float(np.linalg.norm(c_proj)) < 1e-6:
        fallback = (
            np.array([1.0, 0.0, 0.0])
            if abs(a_loc[0]) < 0.9
            else np.array([0.0, 1.0, 0.0])
        )
        c_proj = fallback - float(np.dot(fallback, a_loc)) * a_loc
    c_loc = normalize(c_proj)
    b_loc = normalize(np.cross(a_loc, c_loc))
    return np.column_stack((a_loc, c_loc, b_loc))


def tcp_rotation_from_axes(
    approach_world: np.ndarray,
    closing_world: np.ndarray,
    hand: HandSpec,
) -> np.ndarray:
    """Construct SO(3) TCP orientation mapping ``hand.approach_axis`` and ``hand.closing_axis``."""
    a_w = normalize(approach_world)
    c_proj = closing_world - float(np.dot(closing_world, a_w)) * a_w
    c_w = normalize(c_proj)
    b_w = normalize(np.cross(a_w, c_w))
    B_world = np.column_stack((a_w, c_w, b_w))
    B_loc = hand_local_basis(hand)
    return B_world @ B_loc.T


def extract_env_points(
    obj: PerceivedObject,
    snapshot: SceneSnapshot,
    *,
    self_radius_m: float = 0.005,
) -> np.ndarray:
    """Return all scene points excluding the target object's own points."""
    scene_pts = np.asarray(snapshot.all_scene_points, dtype=np.float64).reshape(-1, 3)
    if len(scene_pts) == 0:
        return scene_pts
    if len(obj.points) == 0:
        return scene_pts
    if "above_table_points" in snapshot.metadata:
        # Use the same supported surfaces as the distance field. Isolated
        # depth returns outside every cluster are not physical obstacles.
        return np.vstack([snapshot.obstacle_points] + [
            o.points for o in snapshot.objects if o.object_id != obj.object_id
        ])
    tree = cKDTree(obj.points)
    dists, _ = tree.query(scene_pts, k=1, workers=1)
    return scene_pts[dists > float(self_radius_m)]


def _parse_strategy_filter(
    strategy_filter: str | Iterable[str], hand: HandSpec
) -> set[str]:
    if isinstance(strategy_filter, str):
        raw = strategy_filter.strip().lower()
        if raw in ("", "auto", "all"):
            if hand.kind == "multi_finger":
                return set(ALL_STRATEGIES)
            return {"antipodal_6dof", "top_pinch", "side_pinch", "rim_pinch"}
        names = [s.strip() for s in raw.split(",") if s.strip()]
    else:
        names = [str(s).strip().lower() for s in strategy_filter if str(s).strip()]
    unknown = set(names) - set(ALL_STRATEGIES)
    if unknown:
        raise ValueError(f"unknown grasp strategies: {sorted(unknown)}")
    return set(names)


def _grasp_geometry(obj: PerceivedObject, table_z: float) -> PerceivedObject:
    """Keep depth outliers out of sampling, collision tests and contact scoring.

    Use a private copy so placement still sees the original reconstructed frame.
    Keep a fringe around the quantiles to retain real corners on slanted faces.
    """
    pts = obj.points
    lo, hi = np.percentile(pts, [5, 95], axis=0)
    fringe = np.maximum(0.005, 0.20 * (hi - lo))
    keep = np.all((pts >= lo - fringe) & (pts <= hi + fringe), axis=1)
    if np.count_nonzero(keep) >= 4:
        pts = pts[keep]
        normals = obj.normals[keep] if obj.normals.shape == obj.points.shape else None
    else:
        normals = obj.normals
    if normals is None or normals.shape != pts.shape or not np.isfinite(normals).all():
        normals = estimate_normals(pts, k=min(12, len(pts)))
    # A shallow visible patch often contains only the top face of a resting solid.
    if lo[2] - table_z < 0.030 or hi[2] - lo[2] < 0.020 or (
        lo[2] - table_z > hi[2] - lo[2] and np.median(pts[:, 2]) > hi[2] - 0.012
    ):
        lo[2] = table_z
    bounds = np.percentile(pts @ obj.obb_axes, [4, 96], axis=0)
    return replace(
        obj, points=pts, normals=normals, centroid=np.median(pts, axis=0),
        bbox_min=lo, bbox_max=hi, obb_center=0.5 * (lo + hi),
        obb_extents=bounds[1] - bounds[0],
    )


def _finger_reach(hand: HandSpec) -> float:
    """The contact pad can cover just the distal part of the finger."""
    reach = max(float(hand.pad_depth_m), 0.042)
    offset = float(np.linalg.norm(hand.tcp_offset))
    return min(reach, offset) if offset > 1e-6 else reach


def _span(projection: np.ndarray) -> float:
    lower, upper = np.percentile(projection, [4, 96])
    return float(upper - lower)


class GraspSynthesizer:
    """SE(3) 6-DoF grasp generator with swept finger/palm/wrist collision checking."""

    def __init__(
        self,
        *,
        friction_cone_deg: float = 32.0,
        finger_thickness_m: float = 0.014,
        open_clearance_m: float = 0.016,
        collision_margin_m: float = 0.003,
        table_clearance_m: float = 0.002,
        n_antipodal_anchors: int = 64,
    ) -> None:
        self.friction_cos = float(math.cos(math.radians(friction_cone_deg)))
        self.finger_thickness_m = float(finger_thickness_m)
        self.open_clearance_m = float(open_clearance_m)
        self.collision_margin_m = float(collision_margin_m)
        self.table_clearance_m = float(table_clearance_m)
        self.n_antipodal_anchors = int(n_antipodal_anchors)

    def _swept_collision_clearance(
        self,
        p_tcp: np.ndarray,
        a: np.ndarray,
        c: np.ndarray,
        b: np.ndarray,
        open_w: float,
        hand: HandSpec,
        env_pts: np.ndarray,
        obj_pts: np.ndarray,
        table_z: float,
        table_n: np.ndarray,
        standoff_m: float,
        *,
        is_rim: bool = False,
        is_enveloping: bool = False,
        infer_sides: bool = False,
    ) -> float | None:
        """Return minimum clearance (m) if collision-free, or ``None`` on collision."""
        pad_depth = _finger_reach(hand)
        pad_width = float(hand.pad_width_m)
        f_thick = self.finger_thickness_m
        palm_r = float(hand.palm_radius_m)
        half_open = 0.5 * float(open_w)
        margin = self.collision_margin_m
        jaw_half_c = half_open + f_thick
        jaw_half_b = 0.5 * pad_width
        palm_half_c = max(jaw_half_c, palm_r)
        # The bridge spans both jaws along the closing axis. Model its
        # cross-section with the bridge thickness, not the full jaw span.
        bridge_depth = 0.042
        palm_half_b = max(jaw_half_b, min(palm_r, 0.5 * bridge_depth))
        palm_back = pad_depth + bridge_depth
        tcp_len = float(np.linalg.norm(hand.tcp_offset))
        wrist_back = max(palm_back, tcp_len) + float(standoff_m)

        # Project each swept solid onto the support normal. The extent of
        # the wrist circle is independent of wrist roll.
        an = float(a @ table_n)
        cn, bn = abs(float(c @ table_n)), abs(float(b @ table_n))
        tip = 0.012 if is_enveloping else 0.008
        finger_back = pad_depth + standoff_m
        bridge_back = palm_back + standoff_m
        jaw_radius = (
            jaw_half_c * math.hypot(cn, bn) if is_enveloping
            else jaw_half_c * cn + jaw_half_b * bn
        )
        min_table_h = (p_tcp[2] - table_z) * table_n[2] + min(
            min(tip * an, -finger_back * an) - jaw_radius,
            min(-pad_depth * an, -bridge_back * an) - palm_half_c * cn - palm_half_b * bn,
            min(-palm_back * an, -wrist_back * an) - palm_r * math.hypot(cn, bn),
        )
        if min_table_h < self.table_clearance_m:
            return None

        # Target object check: palm/wrist must not penetrate target, open finger pads
        #    must not smash into target, and target points must exist between jaws.
        if len(obj_pts) > 0:
            rel_o = obj_pts - p_tcp[None, :]
            if infer_sides:
                # The visible cap constrains the footprint but can sit entirely
                # above horizontal jaws. Test its projection at contact height
                # as well, so inferred side contact also checks finger overlap.
                footprint = rel_o[rel_o[:, 2] > 0.0].copy()
                footprint[:, 2] = 0.0
                rel_o = np.vstack((rel_o, footprint))
            da_o = rel_o @ a
            dc_o = rel_o @ c
            db_o = rel_o @ b

            # Palm + wrist penetration into target object
            palm_hit_o = (
                (da_o >= -wrist_back)
                & (da_o <= -pad_depth + 0.002)
                & (np.abs(dc_o) <= palm_half_c)
                & (np.abs(db_o) <= palm_half_b)
            )
            if int(np.count_nonzero(palm_hit_o)) > 2:
                return None

            # Open finger pad penetration into target object
            if not is_enveloping:
                pad_hit_o = (
                    (da_o >= -finger_back)
                    & (da_o <= tip)
                    & (np.abs(dc_o) >= half_open + 0.001)
                    & (np.abs(dc_o) <= jaw_half_c)
                    & (np.abs(db_o) <= jaw_half_b + 0.002)
                )
                tol_pts = 3 if is_rim else max(2, int(0.015 * len(obj_pts)))
                if int(np.count_nonzero(pad_hit_o)) > tol_pts:
                    return None

                # Ensure actual object geometry sits between the jaws
                between = (
                    (da_o >= -pad_depth)
                    & (da_o <= 0.014)
                    & (np.abs(dc_o) <= half_open + 0.004)
                    & (np.abs(db_o) <= jaw_half_b + 0.012)
                )
                if int(np.count_nonzero(between)) < 3:
                    return None

        # Swept collision against all non-target scene points (neighbors, shelves, walls).
        min_env_d = 0.15
        if len(env_pts) > 0:
            rel_e = env_pts - p_tcp[None, :]
            da = rel_e @ a
            dc = rel_e @ c
            db = rel_e @ b
            abs_dc = np.abs(dc)
            abs_db = np.abs(db)

            # Fast broadphase filter around gripper swept bounding box
            broad = (
                (da >= -wrist_back - 0.06)
                & (da <= 0.06)
                & (abs_dc <= palm_half_c + 0.06)
                & (abs_db <= palm_half_b + 0.06)
            )
            if np.any(broad):
                da = da[broad]
                abs_dc = abs_dc[broad]
                abs_db = abs_db[broad]

                # Distance to jaw envelope box (or multi-finger wrap cylinder)
                d_jaw_a = np.maximum(0.0, np.maximum(-finger_back - da, da - tip))
                if is_enveloping:
                    rad = np.hypot(abs_dc, abs_db)
                    d_jaw_r = np.maximum(0.0, rad - jaw_half_c)
                    d_jaw = np.hypot(d_jaw_a, d_jaw_r)
                else:
                    d_jaw_c = np.maximum(0.0, abs_dc - jaw_half_c)
                    d_jaw_b = np.maximum(0.0, abs_db - jaw_half_b)
                    d_jaw = np.sqrt(d_jaw_a**2 + d_jaw_c**2 + d_jaw_b**2)

                # Distance to palm bridge box
                d_palm_a = np.maximum(0.0, np.maximum(-bridge_back - da, da + pad_depth))
                d_palm_c = np.maximum(0.0, abs_dc - palm_half_c)
                d_palm_b = np.maximum(0.0, abs_db - palm_half_b)
                d_palm = np.sqrt(d_palm_a**2 + d_palm_c**2 + d_palm_b**2)

                # Distance to wrist + pregrasp approach corridor cylinder
                d_wr_a = np.maximum(0.0, np.maximum(-wrist_back - da, da + palm_back))
                d_wr_r = np.maximum(0.0, np.hypot(abs_dc, abs_db) - palm_r)
                d_wrist = np.hypot(d_wr_a, d_wr_r)

                d_all = np.minimum(d_jaw, np.minimum(d_palm, d_wrist))
                min_env_d = float(np.min(d_all))
                if min_env_d <= margin:
                    return None

        return min(min_table_h, min_env_d)

    def _build_candidate(
        self,
        *,
        p_tcp: np.ndarray,
        a: np.ndarray,
        c: np.ndarray,
        obj_width: float,
        antipodal_score: float,
        strategy: str,
        obj: PerceivedObject,
        hand: HandSpec,
        env_pts: np.ndarray,
        table_z: float,
        table_n: np.ndarray,
        standoff_m: float,
        contact_points: np.ndarray | None = None,
        extra_bonus: float = 0.0,
        open_width_override: float | None = None,
        min_contact_z: float | None = None,
    ) -> GraspCandidate | None:
        a = normalize(a)
        c_proj = c - float(np.dot(c, a)) * a
        if float(np.linalg.norm(c_proj)) < 1e-6:
            return None
        c = normalize(c_proj)
        b = normalize(np.cross(a, c))

        z_bottom, z_top = float(obj.bbox_min[2]), float(obj.bbox_max[2])
        full_h = z_top - z_bottom
        if strategy != "rim_pinch" and a[2] < -0.65:
            # Center the fingers around the inferred volume, including unseen
            # lower faces. Reserve only enough space for the palm and table.
            target_z = max(z_bottom + 0.014, 0.5 * (z_bottom + z_top))
            p_tcp = p_tcp.copy()
            p_tcp[2] = max(target_z, z_top - _finger_reach(hand) + 0.004)
            if min_contact_z is not None:
                p_tcp[2] = max(p_tcp[2], min_contact_z)
                if p_tcp[2] > z_top - 0.006:
                    return None

        # A tilted table can change the closing axis. Re-measure the whole
        # body after projecting the top section axis onto the grasp plane.
        if strategy == "top_pinch" and contact_points is None:
            obj_width = _span(obj.points @ c)
        if hand.max_aperture_m - obj_width < 0.003 or obj_width < hand.min_aperture_m:
            return None

        # A rim or a wall can cap the preferred opening below the hand limit.
        # Try the widest allowed fit first, retaining the same full finger
        # thickness and collision margin for each tighter approach.
        preferred = open_width_override if open_width_override is not None else max(
            obj_width + max(self.open_clearance_m, 0.024), 0.90 * hand.max_aperture_m
        )
        cap = min(preferred, hand.max_aperture_m)
        widths = [cap, *(obj_width + gap for gap in (self.open_clearance_m, 0.012, 0.008, 0.006))]
        for open_w in sorted({w for w in widths if w <= cap}, reverse=True):
            if open_w < obj_width + 0.003:
                continue
            min_clear = self._swept_collision_clearance(
                p_tcp, a, c, b, open_w, hand, env_pts, obj.points,
                table_z, table_n, standoff_m,
                is_rim=(strategy == "rim_pinch"),
                is_enveloping=(strategy == "enveloping"),
                infer_sides=(
                    a[2] >= -0.65
                    and z_bottom == table_z
                    and obj.centroid[2] - p_tcp[2] > 0.5 * hand.pad_width_m
                    and z_top - obj.centroid[2] < 0.012
                ),
            )
            if min_clear is not None:
                break
        else:
            return None

        R_tcp = tcp_rotation_from_axes(a, c, hand)
        pose = Transform(p_tcp, R_tcp)
        pregrasp = Transform(p_tcp - float(standoff_m) * a, R_tcp)
        close_w = float(
            max(hand.min_aperture_m, min(obj_width * 0.45, obj_width - 0.018))
        )

        clearance_score = float(np.clip(min_clear / 0.05, 0.0, 1.0))
        scale = max(0.035, 0.5 * float(np.max(obj.obb_extents)))
        com_dist = float(np.linalg.norm(p_tcp - obj.obb_center))
        com_score = float(math.exp(-com_dist / scale))

        down_align = float(np.clip(-a[2], -1.0, 1.0))  # 1 = top-down, 0 = horizontal
        comfort = 0.78 + 0.22 * max(0.0, down_align)
        # A near-vertical descent leaves the wrist over its contact patch.
        # On side approaches favor a short reach from the arm frame origin.
        if strategy == "top_pinch" and hand.kind != "multi_finger" and z_bottom == table_z:
            comfort += max(0.0, 1.0 - 4.0 * math.hypot(a[0], a[1]))
        elif abs(a[2]) < 0.65 and strategy in ("side_pinch", "antipodal_6dof"):
            comfort += 0.3 * float(a[:2] @ p_tcp[:2]) / max(1e-6, float(np.linalg.norm(p_tcp[:2])))
        if strategy == "enveloping" and hand.kind == "multi_finger":
            comfort = max(comfort, 0.96)

        # Preserve tight but feasible candidates for constrained scenes.
        # Prefer the pair of faces with more tolerance for positioning error.
        aperture_margin = open_w - obj_width
        margin_score = aperture_margin / max(open_w, 1e-4)
        engage_bonus = 0.0
        if strategy != "rim_pinch" and full_h >= 0.030:
            depth_below_top = z_top - float(p_tcp[2])
            if depth_below_top < 0.014:
                engage_bonus = -0.22 * (1.0 - depth_below_top / 0.014)
            elif a[2] < -0.60:
                engage_bonus = 0.06

        # For a thin slab, pinching across its thickness traps a finger
        # underneath when it is lowered onto its broad, stable face. Ignore
        # apparent thinness when only a patch of the top was observed.
        order = np.argsort(obj.obb_extents)
        thin, middle = obj.obb_extents[order[:2]]
        support_penalty = 0.0
        if thin < 0.6 * middle and thin > 0.25 * full_h:
            support_penalty = 0.36 * abs(float(c @ obj.obb_axes[:, order[0]]))

        score = (
            0.38 * float(np.clip(antipodal_score, 0.0, 1.0))
            + 0.30 * clearance_score
            + 0.20 * com_score
            + 0.12 * comfort
            + float(extra_bonus)
            + engage_bonus
            + 0.24 * margin_score
            - support_penalty
        )
        return GraspCandidate(
            pose=pose,
            pregrasp_pose=pregrasp,
            width_m=open_w,
            close_width_m=close_w,
            score=float(score),
            antipodal_score=float(np.clip(antipodal_score, 0.0, 1.0)),
            clearance_score=clearance_score,
            com_score=com_score,
            strategy=strategy,
            contact_points=contact_points,
            object_id=obj.object_id,
        )

    def _gen_antipodal_6dof(
        self,
        obj: PerceivedObject,
        hand: HandSpec,
        env_pts: np.ndarray,
        table_z: float,
        table_n: np.ndarray,
        standoff_m: float,
        rng: np.random.Generator,
    ) -> list[GraspCandidate]:
        pts = obj.points
        if len(pts) < 6:
            return []
        normals = obj.normals

        n_pts = len(pts)
        n_anchors = min(self.n_antipodal_anchors, n_pts)
        anchor_ids = rng.choice(n_pts, size=n_anchors, replace=False)

        min_w = max(float(hand.min_aperture_m), 0.005)
        max_w = float(hand.max_aperture_m) - 0.006
        if max_w <= min_w:
            return []

        pad_depth = _finger_reach(hand)
        phi_angles = np.radians([0.0, -30.0, 30.0, -45.0, 45.0, -60.0, 60.0, -90.0, 90.0])
        out: list[GraspCandidate] = []

        for idx1 in anchor_ids:
            p1 = pts[idx1]
            n1 = normals[idx1]
            diff = pts - p1[None, :]
            dists = np.linalg.norm(diff, axis=1)
            in_span = (dists >= min_w) & (dists <= max_w)
            if not np.any(in_span):
                continue

            cand_idx = np.flatnonzero(in_span)
            u = diff[cand_idx] / dists[cand_idx, None]
            cos1 = -(u @ n1)
            cos2 = np.einsum("ij,ij->i", u, normals[cand_idx])
            antipodal = np.minimum(cos1, cos2)
            good = antipodal >= self.friction_cos
            if not np.any(good):
                continue

            good_local = np.flatnonzero(good)
            # Pick top-2 most antipodal & COM-centered opposing contacts for this anchor
            mids = 0.5 * (p1[None, :] + pts[cand_idx[good_local]])
            com_d = np.linalg.norm(mids - obj.obb_center[None, :], axis=1)
            pair_rank = antipodal[good_local] - 0.8 * com_d
            best_locals = good_local[np.argsort(-pair_rank)[:2]]

            for loc_j in best_locals:
                idx2 = int(cand_idx[loc_j])
                p2 = pts[idx2]
                c_axis = u[loc_j]
                # The sampled pair may span just part of the body. All rolls
                # of the same pair share one projected opening requirement.
                width = _span(pts @ c_axis)
                if width > hand.max_aperture_m - 0.003 or width < hand.min_aperture_m:
                    continue
                mid = 0.5 * (p1 + p2)
                anti_sc = float(antipodal[loc_j])

                # Build frame orthogonal to c_axis with e1 aligned toward -Z
                e1 = np.array([0.0, 0.0, -1.0]) - (-c_axis[2]) * c_axis
                if float(np.linalg.norm(e1)) < 0.1:
                    e1 = np.array([1.0, 0.0, 0.0]) - c_axis[0] * c_axis
                e1 = normalize(e1)
                e2 = normalize(np.cross(c_axis, e1))

                contacts = np.vstack((p1, p2))
                for phi in phi_angles:
                    a = math.cos(float(phi)) * e1 + math.sin(float(phi)) * e2
                    if a[2] > 0.25:  # skip upward approaches from beneath table
                        continue
                    # Shift TCP slightly back along -a if object front face exceeds pad_depth
                    front_proj = float(np.percentile((pts - mid) @ a, 5))
                    p_tcp = mid.copy()
                    if -front_proj > pad_depth - 0.006:
                        shift = (-front_proj) - (pad_depth - 0.006)
                        if shift > 0.035:
                            continue
                        p_tcp = mid - shift * a
                    cand = self._build_candidate(
                        p_tcp=p_tcp,
                        a=a,
                        c=c_axis,
                        obj_width=width,
                        antipodal_score=anti_sc,
                        strategy="antipodal_6dof",
                        obj=obj,
                        hand=hand,
                        env_pts=env_pts,
                        table_z=table_z,
                        table_n=table_n,
                        standoff_m=standoff_m,
                        contact_points=contacts,
                    )
                    if cand is not None:
                        out.append(cand)
        return out

    def _horizontal_obb_axes(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Fit the smallest robust rectangle, including nearly square sections.

        PCA is unstable when the two variances are equal. Sample one quarter
        turn, then refine the best direction to one degree.
        """
        xy = pts[:, :2] - np.median(pts[:, :2], axis=0)

        def best_angle(degrees: np.ndarray) -> float:
            theta = np.radians(degrees)
            axes = np.stack((np.cos(theta), np.sin(theta)))
            both = np.hstack((axes, np.stack((-axes[1], axes[0]))))
            lo, hi = np.percentile(xy @ both, [1, 99], axis=0)
            widths, depths = np.split(hi - lo, 2)
            return float(degrees[np.argmin(widths * depths)])

        coarse = best_angle(np.arange(0, 90, 5))
        angle = math.radians(best_angle(coarse + np.arange(-4, 5)))
        x = np.array([math.cos(angle), math.sin(angle), 0.0])
        y = np.array([-x[1], x[0], 0.0])
        wx, wy = _span(pts @ x), _span(pts @ y)
        return (x, y, wx, wy) if wx <= wy else (y, x, wy, wx)

    def _gen_top_pinch(
        self,
        obj: PerceivedObject,
        hand: HandSpec,
        env_pts: np.ndarray,
        table_z: float,
        table_n: np.ndarray,
        standoff_m: float,
    ) -> list[GraspCandidate]:
        pts = obj.points
        if len(pts) < 4:
            return []
        pad_depth = _finger_reach(hand)
        z_top = float(obj.bbox_max[2])
        z_bottom = float(obj.bbox_min[2])
        full_h = z_top - z_bottom
        upper = pts[pts[:, 2] >= z_top - min(pad_depth, max(0.02, 0.7 * full_h))]
        if len(upper) < 6:
            upper = pts
        ax_min, ax_maj, w_min, w_maj = self._horizontal_obb_axes(upper)
        basis = np.column_stack((ax_min[:2], ax_maj[:2]))
        bounds = np.percentile(upper[:, :2] @ basis, [4, 96], axis=0)
        xy_mid = basis @ bounds.mean(axis=0)

        # Evaluate candidate closing axes: minor OBB axis, major OBB axis, plus world X/Y
        axis_pairs: list[tuple[np.ndarray, float]] = [(ax_min, w_min), (ax_maj, w_maj)]
        for extra_ax in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])):
            if all(abs(float(np.dot(extra_ax, a0))) < 0.94 for a0, _ in axis_pairs):
                axis_pairs.append((extra_ax, _span(upper @ extra_ax)))

        out: list[GraspCandidate] = []
        a_down = -table_n
        # Tall returns around the workpiece constrain the wrist and forearm
        # even if there is ample room for the open fingers.
        walls = env_pts[env_pts[:, 2] > z_top + self.collision_margin_m]
        walls = walls[np.linalg.norm(walls[:, :2] - xy_mid, axis=1)
                      < max(np.linalg.norm(hand.tcp_offset), 2 * hand.palm_radius_m)]
        if len(walls) >= 24:
            out.extend(self._corner_pinches(
                xy_mid, walls, obj, hand, env_pts, table_z, table_n, standoff_m,
            ))
        for c_ax, width in axis_pairs:
            if width > hand.max_aperture_m - 0.003 or width < max(hand.min_aperture_m, 0.004):
                continue
            # Estimate normal support along ±c_ax (higher when opposing faces align)
            n_dots = np.abs(obj.normals @ c_ax)
            anti_sc = float(np.clip(0.55 + 0.35 * float(np.percentile(n_dots, 85)), 0.6, 0.90))

            # Optional off-center grasp points along elongated objects
            offsets = [np.zeros(2)]
            if w_maj > max(0.08, 2.2 * w_min) and abs(float(np.dot(c_ax, ax_min))) > 0.85:
                offsets.extend([0.22 * w_maj * ax_maj[:2], -0.22 * w_maj * ax_maj[:2]])

            for off in offsets:
                p_tcp = np.array([*(xy_mid + off), 0.5 * (z_top + z_bottom)])
                # Try straight top-down plus slight 15-deg tilts
                tilt_ax = normalize(np.cross(a_down, c_ax))
                for tilt_deg in (0.0, 15.0, -15.0):
                    rad = math.radians(tilt_deg)
                    a_try = math.cos(rad) * a_down + math.sin(rad) * tilt_ax
                    cand = self._build_candidate(
                        p_tcp=p_tcp,
                        a=a_try,
                        c=c_ax,
                        obj_width=width,
                        antipodal_score=anti_sc,
                        strategy="top_pinch",
                        obj=obj,
                        hand=hand,
                        env_pts=env_pts,
                        table_z=table_z,
                        table_n=table_n,
                        standoff_m=standoff_m,
                    )
                    if cand is not None:
                        out.append(cand)
                if len(walls) < 12:
                    continue
                for sign in (-1, 1):
                    side = sign * c_ax
                    rel = walls[:, :2] - p_tcp[:2]
                    d = rel @ side[:2]
                    near = (d > 0) & (np.abs(rel @ tilt_ax[:2]) < hand.palm_radius_m)
                    if np.count_nonzero(near) < 12:
                        continue
                    # Lean the wrist away from the wall while keeping the
                    # contact pair on opposing sides of the object.
                    rim = float(np.percentile(walls[near, 2], 95))
                    narrow = np.percentile(d[near], 10) < 2 * hand.palm_radius_m
                    theta = math.radians(16.0 if narrow else 19.0)
                    a = math.cos(theta) * a_down + math.sin(theta) * side
                    # A high rim can still be far enough from the tilted
                    # palm. Test the deeper grasp before raising the hand.
                    rise = math.sin(theta) * hand.palm_radius_m
                    raised = rim - _finger_reach(hand) - rise + 0.005
                    for floor in ((None, raised) if narrow else (None,)):
                        cand = self._build_candidate(
                            p_tcp=p_tcp, a=a, c=c_ax, obj_width=width, antipodal_score=anti_sc,
                            strategy="top_pinch", obj=obj, hand=hand, env_pts=env_pts,
                            table_z=table_z, table_n=table_n, standoff_m=standoff_m,
                            min_contact_z=floor,
                        )
                        if cand is not None:
                            out.append(cand)
                            break
        # Broad tools and bottles can have a narrow handle or neck. Probe
        # local contact bands only if the whole body did not fit the hand.
        if not out and min(_span(pts @ c) for c, _ in axis_pairs) > hand.max_aperture_m - 0.003:
            for axis, _ in axis_pairs:
                c = normalize(axis - (axis @ table_n) * table_n)
                b = np.cross(a_down, c)
                along = pts @ b
                lo, hi = np.percentile(along, [4, 96])
                for station in np.linspace(lo, hi, 7)[1:-1]:
                    belt = pts[np.abs(along - station) <= 0.5 * hand.pad_width_m + 0.003]
                    if len(belt) < 6:
                        continue
                    # Include the fingertip overhang and all material the
                    # open fingers pass on their way down to this section.
                    local_top = float(np.percentile(belt[:, 2], 95))
                    z = max(z_bottom + 0.014, local_top - min(0.025, 0.5 * full_h))
                    section = belt[belt[:, 2] >= z - 0.008]
                    if len(section) < 5 or local_top - z < 0.004:
                        continue
                    left, right = np.percentile(section @ c, [3, 97])
                    width = float(right - left)
                    if not max(0.006, hand.min_aperture_m) <= width <= hand.max_aperture_m - 0.006:
                        continue
                    p = station * b + 0.5 * (left + right) * c
                    p += (z - p[2]) * table_n / table_n[2]
                    contacts = p + np.array([[-0.5], [0.5]]) * width * c
                    cand = self._build_candidate(
                        p_tcp=p, a=a_down, c=c, obj_width=width, antipodal_score=0.65,
                        strategy="top_pinch", obj=obj, hand=hand, env_pts=env_pts,
                        table_z=table_z, table_n=table_n, standoff_m=standoff_m,
                        min_contact_z=z, contact_points=contacts,
                    )
                    if cand is not None:
                        out.append(cand)
        return out

    def _corner_pinches(
        self,
        xy: np.ndarray,
        walls: np.ndarray,
        obj: PerceivedObject,
        hand: HandSpec,
        env_pts: np.ndarray,
        table_z: float,
        table_n: np.ndarray,
        standoff_m: float,
    ) -> list[GraspCandidate]:
        """Lean the bridge away from high, intersecting walls of a bin."""
        span = hand.palm_radius_m + 0.5 * hand.max_aperture_m
        rim = float(np.percentile(walls[:, 2], 95))
        lip = walls[walls[:, 2] >= rim - 0.012]
        if len(lip) < 24:
            return []
        high = lip[:, :2] - xy
        # Use observed wall directions, snapping nearly aligned edges to
        # the table frame to avoid chasing yaw jitter from sparse depth.
        axes = self._horizontal_obb_axes(lip)[:2]
        if max(abs(axes[0][:2])) > math.cos(math.radians(5)):
            axes = np.eye(3)[:2]
        sides = []
        for axis in axes:
            for sign in (-1, 1):
                side = axis * sign
                along = high @ side[:2]
                across = high @ np.cross(UP, side)[:2]
                near = (along > 0) & (along < span) & (np.abs(across) < hand.palm_radius_m)
                if near.sum() >= 12 and np.ptp(across[near]) > hand.palm_radius_m:
                    sides.append((side, float(np.percentile(along[near], 10))))
        if not any(abs(a @ b) < 0.1 for a, _ in sides for b, _ in sides):
            return []

        # A low object needs more tilt to bring the outer end of the
        # bridge over the lip. Keep the fingers engaged below the top.
        depth = min(0.30 * obj.height_m, 0.5 * _finger_reach(hand))
        z = obj.bbox_max[2] - depth
        bridge = max(0.0, _finger_reach(hand) - hand.pad_width_m)
        rise = rim - z - bridge
        tilt = math.radians(24 if rise > span * 0.33 else 15)
        roll = math.pi / 6
        # Prefer a side on which the projected bridge, including the
        # open fingers' travel, clears the measured inside edge.
        reach = span * math.cos(roll) * math.cos(tilt) - bridge * math.sin(tilt)
        out = []
        for side, distance in sides:
            if distance < reach + self.collision_margin_m:
                continue
            a = -math.cos(tilt) * table_n + math.sin(tilt) * side
            tangent = np.cross(UP, side)
            # Roll either way so the long bridge can pass diagonally.
            for sign in (-1, 1):
                c = math.cos(roll) * side + math.sin(roll) * sign * tangent
                width = _span(obj.points @ c)
                cand = self._build_candidate(
                    p_tcp=np.array([*xy, z]), a=a, c=c, obj_width=width,
                    antipodal_score=0.8, strategy="top_pinch",
                    obj=obj, hand=hand, env_pts=env_pts,
                    table_z=table_z, table_n=table_n, standoff_m=standoff_m,
                    min_contact_z=z,
                    open_width_override=min(hand.max_aperture_m, width + 0.024),
                    extra_bonus=min(0.38, max(0.0, rise / span)),
                )
                if cand is not None:
                    out.append(cand)
        return out

    def _gen_side_pinch(
        self,
        obj: PerceivedObject,
        hand: HandSpec,
        env_pts: np.ndarray,
        table_z: float,
        table_n: np.ndarray,
        standoff_m: float,
        *,
        tilted: bool = False,
    ) -> list[GraspCandidate]:
        pts = obj.points
        if len(pts) < 4:
            return []
        pad_depth = _finger_reach(hand)
        palm_r = float(hand.palm_radius_m)
        z_top, z_bottom = float(obj.bbox_max[2]), float(obj.bbox_min[2])
        full_h = z_top - z_bottom
        if full_h < 0.025:
            return []

        ax_min, ax_maj, _, _ = self._horizontal_obb_axes(pts)
        # Candidate horizontal approach directions: ±OBB axes + 8 uniform azimuths
        dirs: list[np.ndarray] = []
        for deg in range(0, 360, 45):
            r = math.radians(deg)
            d = np.array([math.cos(r), math.sin(r), 0.0], dtype=np.float64)
            dirs.append(d)
        for axis in (ax_min, -ax_min, ax_maj, -ax_maj):
            if all(float(np.dot(axis, prev)) < 0.995 for prev in dirs):
                dirs.append(axis)

        # A low horizontal approach must clear the support with the palm,
        # even when this puts the contact band above the center of the solid.
        floor = table_z + max(palm_r, 0.5 * hand.pad_width_m) + self.table_clearance_m + 0.001
        z_levels = sorted({
            0.5 * (z_top + z_bottom),
            max(floor, 0.5 * (z_top + z_bottom)),
            z_bottom + 0.68 * full_h,
            z_bottom + min(0.50 * full_h, pad_depth),
        })

        out: list[GraspCandidate] = []
        for d_horiz in dirs:
            c_ax = np.array([-d_horiz[1], d_horiz[0], 0.0], dtype=np.float64)
            c_min, c_max = np.percentile(pts @ c_ax, [4, 96])
            width = float(c_max - c_min)
            if width > hand.max_aperture_m - 0.003 or width < max(hand.min_aperture_m, 0.004):
                continue

            c_mid = 0.5 * (c_min + c_max)
            a_min, a_max = np.percentile(pts @ d_horiz, [4, 96])
            a_mid = 0.5 * (a_min + a_max)
            # Keep palm clear of front face along approach
            a_tcp = min(a_mid, a_min + pad_depth - 0.006)
            xy_tcp = a_tcp * d_horiz[:2] + c_mid * c_ax[:2]

            n_dots = np.abs(obj.normals @ c_ax)
            anti_sc = float(np.clip(0.58 + 0.32 * float(np.percentile(n_dots, 85)), 0.62, 0.92))

            for zg in z_levels:
                if zg > z_top - 0.005:
                    continue
                p_tcp = np.array([xy_tcp[0], xy_tcp[1], zg], dtype=np.float64)
                for pitch_deg in ((-15.0, -30.0, -45.0) if tilted else (0.0,)):
                    pr = math.radians(pitch_deg)
                    a_try = math.cos(pr) * d_horiz + math.sin(pr) * UP
                    cand = self._build_candidate(
                        p_tcp=p_tcp,
                        a=a_try,
                        c=c_ax,
                        obj_width=width,
                        antipodal_score=anti_sc * (0.90 if tilted else 1.0),
                        strategy="antipodal_6dof" if tilted else "side_pinch",
                        obj=obj,
                        hand=hand,
                        env_pts=env_pts,
                        table_z=table_z,
                        table_n=table_n,
                        standoff_m=standoff_m,
                    )
                    if cand is not None:
                        out.append(cand)
        return out

    def _gen_rim_pinch(
        self,
        obj: PerceivedObject,
        hand: HandSpec,
        env_pts: np.ndarray,
        table_z: float,
        table_n: np.ndarray,
        standoff_m: float,
    ) -> list[GraspCandidate]:
        """Detect hollow vessel upper opening and synthesize radial wall-rim pinch."""
        pts = obj.points
        full_h = obj.height_m
        if len(pts) < 16 or full_h < 0.025:
            return []

        z_top = float(obj.bbox_max[2])
        z_bot = float(obj.bbox_min[2])
        z_slice = z_top - min(0.032, 0.35 * full_h)
        rim_pts = pts[pts[:, 2] >= z_slice]
        if len(rim_pts) < 12:
            return []

        xy_rim = rim_pts[:, :2]
        center = np.percentile(xy_rim, [4, 96], axis=0).mean(axis=0)
        rel_xy = xy_rim - center[None, :]
        radii = np.linalg.norm(rel_xy, axis=1)
        r_out = float(np.percentile(radii, 95))
        if r_out < 0.022:
            return []

        # Verify angular wall coverage (>= 5 of 8 octants) and empty upper cavity interior.
        angles = np.arctan2(rel_xy[:, 1], rel_xy[:, 0])
        octants = len(set(((angles + np.pi) / (np.pi / 4.0)).astype(int) % 8))
        if octants < 5:
            return []

        upper_half = pts[pts[:, 2] >= z_bot + 0.52 * full_h]
        if len(upper_half) == 0:
            return []
        r_upper = np.linalg.norm(upper_half[:, :2] - center[None, :], axis=1)
        inner_frac = float(np.mean(r_upper < 0.45 * r_out))
        if inner_frac > 0.12:
            return []

        # Rim pinch is especially valuable when whole-object diameter exceeds gripper span.
        obj_diam = 2.0 * r_out
        wide_bonus = 0.10 if obj_diam > hand.max_aperture_m * 0.85 else 0.0

        z_rim = float(
            np.clip(
                z_top - min(0.020, 0.35 * full_h),
                max(z_bot + 0.012, table_z + 0.012),
                z_top - 0.005,
            )
        )
        out: list[GraspCandidate] = []
        a_down = -table_n
        for deg in range(0, 360, 30):
            th = math.radians(deg)
            radial = np.array([math.cos(th), math.sin(th), 0.0], dtype=np.float64)
            # Select points within ±20 deg sector around theta
            ang_diff = np.abs((angles - th + np.pi) % (2.0 * np.pi) - np.pi)
            sec = ang_diff <= math.radians(20.0)
            if int(np.count_nonzero(sec)) < 3:
                continue
            sec_r = radii[sec]
            r_in = float(np.percentile(sec_r, 8))
            r_ex = float(np.percentile(sec_r, 92))
            wall_thick = max(0.004, r_ex - r_in)
            if wall_thick > hand.max_aperture_m - 0.012:
                continue
            # Ensure cavity has room for inner finger + clearance
            if r_in < self.finger_thickness_m + 0.008:
                continue

            r_mid = 0.5 * (r_in + r_ex)
            p_tcp = np.array(
                [center[0] + r_mid * radial[0], center[1] + r_mid * radial[1], z_rim],
                dtype=np.float64,
            )
            max_safe_open = min(hand.max_aperture_m, max(wall_thick + 0.012, 1.45 * r_in))
            open_w = min(max_safe_open, max(wall_thick + 0.020, hand.min_aperture_m + 0.014))
            contacts = np.vstack(
                (
                    np.array([center[0] + r_in * radial[0], center[1] + r_in * radial[1], z_rim]),
                    np.array([center[0] + r_ex * radial[0], center[1] + r_ex * radial[1], z_rim]),
                )
            )
            cand = self._build_candidate(
                p_tcp=p_tcp,
                a=a_down,
                c=radial,
                obj_width=wall_thick,
                antipodal_score=0.86,
                strategy="rim_pinch",
                obj=obj,
                hand=hand,
                env_pts=env_pts,
                table_z=table_z,
                table_n=table_n,
                standoff_m=standoff_m,
                contact_points=contacts,
                extra_bonus=wide_bonus,
                open_width_override=open_w,
            )
            if cand is not None:
                out.append(cand)
        return out

    def _gen_enveloping(
        self,
        obj: PerceivedObject,
        hand: HandSpec,
        env_pts: np.ndarray,
        table_z: float,
        table_n: np.ndarray,
        standoff_m: float,
    ) -> list[GraspCandidate]:
        """Palm-aligned multi-finger power/tripod enveloping grasps."""
        pts = obj.points
        if len(pts) < 6:
            return []
        pad_depth = _finger_reach(hand)
        palm_r = float(hand.palm_radius_m)
        z_top = float(obj.bbox_max[2])
        z_bot = float(obj.bbox_min[2])
        center = obj.obb_center.copy()
        center[2] = 0.5 * (z_bot + z_top)

        ax_min, ax_maj, w_min, w_maj = self._horizontal_obb_axes(pts)
        # Candidate thumb-to-finger opposition axes (OBB principal axes + horizontal axes)
        opp_axes: list[tuple[np.ndarray, float]] = [(ax_min, w_min), (ax_maj, w_maj)]
        for j in range(3):
            axis = obj.obb_axes[:, j]
            w = float(obj.obb_extents[j])
            if all(abs(float(np.dot(axis, prev))) < 0.92 for prev, _ in opp_axes):
                opp_axes.append((axis, w))

        out: list[GraspCandidate] = []
        wrap_bonus = 0.09 if hand.kind == "multi_finger" else 0.0
        for c_ax, width in opp_axes:
            if width > hand.max_aperture_m - 0.005 or width < max(hand.min_aperture_m, 0.008):
                continue

            # Generate palm-aligned approaches orthogonal to thumb-to-finger axis
            e1 = -table_n - float(np.dot(-table_n, c_ax)) * c_ax
            if float(np.linalg.norm(e1)) < 0.1:
                e1 = np.array([1.0, 0.0, 0.0]) - float(c_ax[0]) * c_ax
            e1 = normalize(e1)
            e2 = normalize(np.cross(c_ax, e1))

            for deg in (0.0, -35.0, 35.0, -90.0, 90.0):
                rad = math.radians(deg)
                a = math.cos(rad) * e1 + math.sin(rad) * e2
                if a[2] > 0.20:
                    continue
                # Ensure palm sits cleanly outside object surface with comfortable wrap depth
                front_proj = float(np.percentile((pts - center) @ a, 5))
                p_tcp = center.copy()
                if -front_proj > pad_depth - 0.008:
                    shift = (-front_proj) - (pad_depth - 0.008)
                    if shift > 0.04:
                        continue
                    p_tcp = center - shift * a
                # Keep horizontal side enveloping clear of table
                if abs(a[2]) < 0.35:
                    p_tcp[2] = max(p_tcp[2], table_z + palm_r + 0.005)
                    if p_tcp[2] > z_top - 0.005:
                        continue

                open_w = min(hand.max_aperture_m, max(width + 0.022, hand.min_aperture_m + 0.015))
                cand = self._build_candidate(
                    p_tcp=p_tcp,
                    a=a,
                    c=c_ax,
                    obj_width=width,
                    antipodal_score=0.90,
                    strategy="enveloping",
                    obj=obj,
                    hand=hand,
                    env_pts=env_pts,
                    table_z=table_z,
                    table_n=table_n,
                    standoff_m=standoff_m,
                    extra_bonus=wrap_bonus,
                    open_width_override=open_w,
                )
                if cand is not None:
                    out.append(cand)
        return out

    @staticmethod
    def _deduplicate(
        candidates: list[GraspCandidate],
        *,
        pos_tol_m: float = 0.012,
        rot_tol_rad: float = 0.26,
        limit: int | None = None,
    ) -> list[GraspCandidate]:
        kept: list[GraspCandidate] = []
        for cand in candidates:
            duplicate = False
            for prev in kept:
                if prev.strategy != cand.strategy:
                    continue
                if float(np.linalg.norm(cand.pose.p - prev.pose.p)) < pos_tol_m:
                    R_rel = prev.pose.R.T @ cand.pose.R
                    ang = float(np.linalg.norm(rot_to_rotvec(R_rel)))
                    if ang < rot_tol_rad:
                        duplicate = True
                        break
            if not duplicate:
                kept.append(cand)
                if limit is not None and len(kept) >= limit:
                    break
        return kept

    def synthesize(
        self,
        obj: PerceivedObject,
        snapshot: SceneSnapshot,
        hand: HandSpec,
        *,
        strategy_filter: str | Iterable[str] = "auto",
        max_candidates: int = 16,
        standoff_m: float = 0.08,
        rng: np.random.Generator | None = None,
    ) -> list[GraspCandidate]:
        """Synthesize and rank collision-free SE(3) 6-DoF grasp candidates."""
        if len(obj.points) == 0:
            return []

        strategies = _parse_strategy_filter(strategy_filter, hand)
        env_pts = extract_env_points(obj, snapshot)
        table_z = float(snapshot.table_z_m)
        table_n = normalize(snapshot.table_normal)
        obj = _grasp_geometry(obj, table_z)

        if rng is None:
            seed = int(
                abs(hash((round(float(obj.centroid[0]), 4), round(float(obj.centroid[1]), 4), len(obj.points))))
                % (2**31 - 1)
            )
            gen = np.random.default_rng(seed)
        else:
            gen = rng

        raw: list[GraspCandidate] = []
        if "antipodal_6dof" in strategies:
            raw.extend(
                self._gen_antipodal_6dof(obj, hand, env_pts, table_z, table_n, standoff_m, gen)
            )
            # A partial view may not observe both opposing normals. In that
            # case use the observed section to infer tilted approaches.
            if not any(0.1 < -(g.pose.R @ hand.approach_axis)[2] < 0.75 for g in raw):
                raw.extend(
                    self._gen_side_pinch(obj, hand, env_pts, table_z, table_n, standoff_m, tilted=True)
                )
        if "top_pinch" in strategies:
            raw.extend(
                self._gen_top_pinch(obj, hand, env_pts, table_z, table_n, standoff_m)
            )
        if "side_pinch" in strategies:
            raw.extend(
                self._gen_side_pinch(obj, hand, env_pts, table_z, table_n, standoff_m)
            )
        if "rim_pinch" in strategies:
            raw.extend(
                self._gen_rim_pinch(obj, hand, env_pts, table_z, table_n, standoff_m)
            )
        if "enveloping" in strategies:
            raw.extend(
                self._gen_enveloping(obj, hand, env_pts, table_z, table_n, standoff_m)
            )

        raw.sort(key=lambda g: -g.score)
        return self._deduplicate(raw, limit=max(1, int(max_candidates)))
