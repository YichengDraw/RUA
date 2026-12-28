"""Zero-hardcoding hand topology classification and vectorized robot self-masking.

Distills opposing-patch sweep discovery, hinge-arc detection, and leave-one-out SVD
thumb isolation onto ``HandSpec`` and ``RobotMorphology`` without simulator privileges.
"""

from __future__ import annotations

import itertools
from typing import Any, Sequence

import numpy as np

from rua.morphology.kinematics import KinematicChain
from rua.types import HandSpec, RobotMorphology, normalize


def _safe_normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(arr))
    if n < 1e-8:
        return np.asarray(fallback, dtype=np.float64).reshape(3).copy()
    return arr / n


def _orthogonal_unit(vec: np.ndarray, ref_axis: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64).reshape(3)
    r = normalize(ref_axis)
    proj = v - float(np.dot(v, r)) * r
    if float(np.linalg.norm(proj)) < 1e-8:
        cand = np.array([1.0, 0.0, 0.0]) if abs(r[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        proj = cand - float(np.dot(cand, r)) * r
    return normalize(proj)


def _select_isolated_thumb(
    root_anchors: np.ndarray,
    approach_axis: np.ndarray,
    sweep_deltas: np.ndarray | None = None,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Identify the isolated thumb digit and opposing closing/edge axes.

    Uses leave-one-out SVD on digit root anchors (exact for n >= 4) and
    geometric/motion isolation for n == 3.
    """
    n = len(root_anchors)
    if n < 3:
        raise ValueError("multi-finger thumb isolation requires at least 3 digits")
    normal = normalize(approach_axis)
    # Project root anchors onto the palm plane perpendicular to approach_axis.
    centered = root_anchors - root_anchors.mean(axis=0, keepdims=True)
    planar = centered - np.outer(centered @ normal, normal)

    if n >= 4:
        fits: list[tuple[float, float, int, np.ndarray, np.ndarray]] = []
        for i in range(n):
            # Evaluate the knuckle row in 3D. A folded digit can point along
            # the initial approach estimate and disappear in a 2D projection.
            others = np.delete(centered, i, axis=0)
            mean = others.mean(axis=0)
            _, s, vh = np.linalg.svd(others - mean, full_matrices=False)
            collinearity_err = float(s[1:].sum()) if len(s) > 1 else 0.0
            # Tie-break by preferring the root furthest from the remaining group.
            isolation = -float(np.linalg.norm(centered[i] - mean))
            fits.append((collinearity_err, isolation, i, mean, vh[0]))
        _, _, thumb, mean, edge_raw = min(fits, key=lambda t: (round(t[0], 5), t[1]))
    else:
        # For n == 3, leaving out any single root leaves 2 points that are always
        # collinear. Identify the isolated thumb by opposing closing motion (if
        # available) and by maximizing separation from the tightest finger pair.
        scores: list[tuple[float, int, np.ndarray, np.ndarray]] = []
        for i in range(3):
            others_idx = [k for k in range(3) if k != i]
            p_j, p_k = planar[others_idx[0]], planar[others_idx[1]]
            pair_dist = float(np.linalg.norm(p_k - p_j))
            mid = 0.5 * (p_j + p_k)
            sep_from_mid = float(np.linalg.norm(planar[i] - mid))
            edge_dir = _safe_normalize(p_k - p_j, np.array([1.0, 0.0, 0.0]))
            # Higher score = more isolated thumb opposite a tighter finger pair.
            geom_score = sep_from_mid - 0.75 * pair_dist
            motion_score = 0.0
            if sweep_deltas is not None and len(sweep_deltas) == 3:
                d_planar = sweep_deltas - np.outer(sweep_deltas @ normal, normal)
                di = d_planar[i]
                dj, dk = d_planar[others_idx[0]], d_planar[others_idx[1]]
                ni, nj, nk = (
                    float(np.linalg.norm(di)),
                    float(np.linalg.norm(dj)),
                    float(np.linalg.norm(dk)),
                )
                if ni > 1e-4 and nj > 1e-4 and nk > 1e-4:
                    ui, uj, uk = di / ni, dj / nj, dk / nk
                    # Thumb moves opposite the paired fingers, while paired fingers align.
                    motion_score = 0.10 * (float(np.dot(uj, uk)) - 0.5 * float(np.dot(ui, uj + uk)))
            scores.append((geom_score + motion_score, i, mid, edge_dir))
        _, thumb, mean, edge_raw = max(scores, key=lambda t: t[0])

    edge = _orthogonal_unit(edge_raw, normal)
    closing = _orthogonal_unit(np.cross(normal, edge), normal)
    if float(np.dot(planar[thumb] - mean, closing)) < 0.0:
        closing = -closing
    return thumb, closing, edge


def _classify_multi_finger(
    digit_groups: tuple[tuple[int, ...], ...],
    root_anchors: np.ndarray,
    digit_sweep_clouds: Sequence[Sequence[np.ndarray]],
    *,
    hand_joint_indices: tuple[int, ...],
    hand_actuator_indices: tuple[int, ...],
    open_ctrl: np.ndarray | None,
    closed_ctrl: np.ndarray | None,
    approach_hint: np.ndarray | None,
    ctrl_bounds: tuple[np.ndarray, np.ndarray] | None,
) -> HandSpec:
    n_digits = len(digit_groups)
    n_samples = len(digit_sweep_clouds)
    if n_samples < 2:
        raise ValueError("multi-finger classification requires at least 2 sweep samples")

    # Estimate distal centroids per digit at each sweep sample.
    centroids = np.zeros((n_samples, n_digits, 3), dtype=np.float64)
    for s_idx, per_digit in enumerate(digit_sweep_clouds):
        for d_idx, cloud in enumerate(per_digit):
            arr = np.asarray(cloud, dtype=np.float64).reshape(-1, 3)
            centroids[s_idx, d_idx] = arr.mean(axis=0) if len(arr) else root_anchors[d_idx]

    if approach_hint is not None and float(np.linalg.norm(approach_hint)) > 1e-6:
        approach = normalize(approach_hint)
    else:
        tip_mean = centroids.mean(axis=(0, 1))
        root_mean = root_anchors.mean(axis=0)
        delta_dir = tip_mean - root_mean
        if float(np.linalg.norm(delta_dir)) < 1e-4:
            delta_dir = tip_mean
        approach = _safe_normalize(delta_dir, np.array([0.0, 0.0, 1.0]))

    sweep_deltas = centroids[-1] - centroids[0]
    thumb, closing, _ = _select_isolated_thumb(root_anchors, approach, sweep_deltas)
    others = [i for i in range(n_digits) if i != thumb]
    if n_digits >= 4:
        # Curling through a wide arc can make the mean fingertip direction
        # point back at the palm. Infer opposition from the extended hand,
        # perpendicular to the row of non-thumb knuckles.
        row = root_anchors[others]
        edge = np.linalg.svd(row - row.mean(0), full_matrices=False)[2][0]
        separation = centroids[:, thumb] - centroids[:, others].mean(axis=1)
        opposition = separation - np.outer(separation @ edge, edge)
        widest = int(np.argmax(np.linalg.norm(opposition, axis=1)))
        if np.linalg.norm(opposition[widest]) > 1e-5:
            closing = normalize(opposition[widest])
            if approach_hint is None:
                normal = normalize(np.cross(edge, closing))
                extension = (centroids[widest, others] - row).mean(axis=0)
                approach = normal if normal @ extension >= 0 else -normal
            else:
                closing = _orthogonal_unit(closing, approach)

    gaps = np.zeros(n_samples, dtype=np.float64)
    tcps = np.zeros((n_samples, 3), dtype=np.float64)
    depths: list[float] = []
    widths: list[float] = []
    cross = normalize(np.cross(closing, approach))

    for s_idx, per_digit in enumerate(digit_sweep_clouds):
        thumb_pts = np.asarray(per_digit[thumb], dtype=np.float64).reshape(-1, 3)
        other_pts = np.vstack(
            [np.asarray(per_digit[i], dtype=np.float64).reshape(-1, 3) for i in others]
        )
        if not len(thumb_pts):
            thumb_pts = centroids[s_idx, thumb : thumb + 1]
        if not len(other_pts):
            other_pts = centroids[s_idx, others]

        # Thumb sits on +closing side, opposing fingers sit on -closing side.
        thumb_inner = float(np.min(thumb_pts @ closing))
        other_inner = float(np.max(other_pts @ closing))
        gap = thumb_inner - other_inner

        t_z = thumb_pts @ approach
        o_z = other_pts @ approach
        end_z = min(float(t_z.max()), float(o_z.max()))
        tip_span_z = min(float(np.ptp(t_z)), float(np.ptp(o_z)))
        depth = float(np.clip(0.5 * tip_span_z if tip_span_z > 1e-4 else 0.010, 0.004, 0.015))
        depths.append(depth)

        all_pts = np.vstack((thumb_pts, other_pts))
        widths.append(max(0.008, float(np.ptp(all_pts @ cross))))
        x_mid = 0.5 * (float(thumb_pts.mean(0) @ cross) + float(other_pts.mean(0) @ cross))
        y_mid = 0.5 * (thumb_inner + other_inner)
        tcps[s_idx] = x_mid * cross + y_mid * closing + (end_z - depth) * approach
        gaps[s_idx] = max(0.0, gap)

    # Orient sweep so index 0 is closed (smallest aperture) and index -1 is open (largest).
    open_at_end = bool(gaps[-1] >= gaps[0])
    if not open_at_end:
        gaps = gaps[::-1].copy()
        tcps = tcps[::-1].copy()

    if open_ctrl is None or closed_ctrl is None:
        if ctrl_bounds is not None:
            c0, c1 = ctrl_bounds
            closed_c = c0.copy() if open_at_end else c1.copy()
            open_c = c1.copy() if open_at_end else c0.copy()
        else:
            n_act = len(hand_actuator_indices) or len(hand_joint_indices)
            closed_c = np.zeros(n_act, dtype=np.float64)
            open_c = np.ones(n_act, dtype=np.float64)
    else:
        closed_c = np.asarray(closed_ctrl, dtype=np.float64).copy()
        open_c = np.asarray(open_ctrl, dtype=np.float64).copy()

    palm_r = float(
        np.clip(np.max(np.linalg.norm(root_anchors - root_anchors.mean(0), axis=1)), 0.02, 0.12)
    )
    mid_idx = int(np.argmin(np.abs(gaps - 0.5 * (gaps.min() + gaps.max()))))
    return HandSpec(
        kind="multi_finger",
        tcp_offset=tcps[mid_idx],
        approach_axis=approach,
        closing_axis=closing,
        max_aperture_m=float(gaps.max()),
        min_aperture_m=float(gaps.min()),
        pad_depth_m=float(np.median(depths)),
        pad_width_m=float(np.median(widths)),
        hand_joint_indices=hand_joint_indices,
        hand_actuator_indices=hand_actuator_indices,
        open_ctrl=open_c,
        closed_ctrl=closed_c,
        digit_groups=digit_groups,
        thumb_group=int(thumb),
        palm_radius_m=palm_r,
        aperture_samples_m=gaps,
        tcp_samples_local=tcps,
    )


def _measure_two_jaw(
    sweep_samples: Sequence[dict[Any, np.ndarray]],
    joint_types: Sequence[str] = (),
    root_anchors: np.ndarray | None = None,
) -> dict[str, Any]:
    """Identify opposing distal jaw patches, closing/approach axes, and parallel vs hinge."""
    first, last = sweep_samples[0], sweep_samples[-1]
    keys = [k for k in first if len(first[k]) > 0 and k in last and len(last[k]) > 0]
    if len(keys) < 2:
        raise ValueError("need at least two collision patches to identify jaws")

    p0 = np.stack([first[k].mean(axis=0) for k in keys], axis=0)
    p1 = np.stack([last[k].mean(axis=0) for k in keys], axis=0)
    delta = p1 - p0

    best: tuple[float, Any, Any, np.ndarray, np.ndarray] | None = None
    for i, j in itertools.combinations(range(len(keys)), 2):
        ki, kj = keys[i], keys[j]
        if isinstance(ki, tuple) and isinstance(kj, tuple) and ki[0] == kj[0]:
            continue
        motion = delta[j] - delta[i]
        length = float(np.linalg.norm(motion))
        if length < 0.004:
            continue
        axis = motion / length
        v0 = p0[j] - p0[i]
        v1 = p1[j] - p1[i]
        # Orient the pair at its wider endpoint. In an unloaded calibration
        # sweep the pads can cross at the closed end of travel.
        sign = 1 if float(np.dot(v1 + v0, axis)) >= 0.0 else -1
        jaw = axis * sign
        full = v1 if sign == 1 else v0
        span = float(np.dot(full, jaw))
        transverse = float(np.linalg.norm(full - span * jaw))
        if span < 0.004 or transverse > max(0.060, span * 1.3):
            continue
        center = 0.25 * (p0[i] + p1[i] + p0[j] + p1[j])
        z = center - float(np.dot(center, jaw)) * jaw
        reach = float(np.linalg.norm(z))
        if reach < 0.004:
            continue
        breadth = max(0.0, span - length)
        sizes = [float(np.ptp(first[keys[k]] @ jaw)) for k in (i, j)]
        # An offset slider can leave a permanent gap at the fingertips even
        # when its two carriers meet. Prefer that distal pair to the carriers.
        gap_weight = 0.4 if "prismatic" in joint_types else 0.8
        score = (
            length
            + 0.75 * reach
            - 1.6 * transverse
            - gap_weight * abs(breadth - 0.5 * sum(sizes))
            - 0.16 * sum(sizes)
        )
        if best is None or score > best[0]:
            best = (score, ki, kj, jaw, z / reach)

    if best is None:
        raise ValueError("could not find a pair of opposing moving surfaces")

    _, left, right, jaw, forward = best

    fixed = [
        k
        for k in (left, right)
        if float(np.linalg.norm(first[k] - last[k])) < 1e-6
    ]
    # Refine jaw/approach on single-moving hinge arcs (distilled from morph.py / morph_arc.py).
    if len(fixed) == 1 and len(sweep_samples) >= 3:
        moving = right if fixed[0] == left else left
        traj = np.stack([s[moving].mean(axis=0) for s in sweep_samples], axis=0)
        mid_i = len(traj) // 2
        chord = traj[-1] - traj[0]
        chord_n = float(np.linalg.norm(chord))
        # On an evenly sampled arc the middle tangent is parallel to the
        # chord. Use the midpoint's displacement from the chord to recover
        # the hinge plane, even when the wrist origin is offset sideways.
        normal = np.cross(traj[mid_i] - traj[0], chord)
        if chord_n > 1e-6 and np.linalg.norm(normal) > 0.05 * chord_n**2:
            tangent = _safe_normalize(traj[mid_i + 1] - traj[mid_i - 1], jaw)
            jaw = tangent if tangent @ jaw >= 0 else -tangent
            forward = normalize(np.cross(jaw, normal))
            if forward @ first[fixed[0]].mean(0) < 0.0:
                forward = -forward

    forward = normalize(forward)
    jaw = _orthogonal_unit(jaw, forward)
    cross = normalize(np.cross(jaw, forward))
    basis = np.column_stack((cross, jaw, forward))

    # The distal contact patch sets the TCP inset. Finger insertion depth
    # also includes the supporting jaw, often a separate rigid pad carrier.
    supports = []
    for patch in (left, right):
        if patch in fixed:
            continue
        move = delta[keys.index(patch)]
        supports.append([
            k for k, displacement in zip(keys, delta)
            if (isinstance(k, tuple) and isinstance(patch, tuple) and k[0] == patch[0])
            or np.linalg.norm(displacement - move) < 1e-5
        ])

    # Merge co-planar split-pad sibling geoms mounted on the same jaw body
    # (e.g., dual-strip pads sharing one jaw face) so TCP lateral centering
    # and pad width reflect the combined contact patch.
    def _pad_group(patch: Any) -> list[Any]:
        if not isinstance(patch, tuple):
            return [patch]
        p_move = delta[keys.index(patch)]
        p_pts = first[patch] @ basis
        p_zmin, p_zmax = float(p_pts[:, 2].min()), float(p_pts[:, 2].max())
        p_ymin, p_ymax = float(p_pts[:, 1].min()), float(p_pts[:, 1].max())
        group = [patch]
        for k, move in zip(keys, delta):
            if k == patch or not isinstance(k, tuple) or k[0] != patch[0]:
                continue
            if float(np.linalg.norm(move - p_move)) >= 1e-5:
                continue
            k_pts = first[k] @ basis
            if (
                abs(float(k_pts[:, 2].min()) - p_zmin) <= 0.006
                and abs(float(k_pts[:, 2].max()) - p_zmax) <= 0.006
                and abs(float(k_pts[:, 1].min()) - p_ymin) <= 0.006
                and abs(float(k_pts[:, 1].max()) - p_ymax) <= 0.006
            ):
                group.append(k)
        return group

    left_group, right_group = _pad_group(left), _pad_group(right)
    if (len(left_group) > 1 or len(right_group) > 1) and not fixed:
        # Re-center the forward axis on the combined split pads so lateral
        # pad pairing does not tilt the jaw basis.
        lp0 = np.vstack([first[k] for k in left_group]).mean(axis=0)
        lp1 = np.vstack([last[k] for k in left_group]).mean(axis=0)
        rp0 = np.vstack([first[k] for k in right_group]).mean(axis=0)
        rp1 = np.vstack([last[k] for k in right_group]).mean(axis=0)
        c_comb = 0.25 * (lp0 + lp1 + rp0 + rp1)
        z_comb = c_comb - float(np.dot(c_comb, jaw)) * jaw
        if float(np.linalg.norm(z_comb)) > 0.004:
            forward = normalize(z_comb)
            jaw = _orthogonal_unit(jaw, forward)
            cross = normalize(np.cross(jaw, forward))
            basis = np.column_stack((cross, jaw, forward))

    gaps: list[float] = []
    depths: list[float] = []
    widths: list[float] = []
    tcps: list[np.ndarray] = []

    for data in sweep_samples:
        low = np.vstack([data[k] for k in left_group]) @ basis
        high = np.vstack([data[k] for k in right_group]) @ basis
        end = min(float(low[:, 2].max()), float(high[:, 2].max()))
        span_z = min(float(np.ptp(low[:, 2])), float(np.ptp(high[:, 2])))
        depth = float(np.clip(0.5 * span_z if span_z > 1e-4 else 0.010, 0.004, 0.012))

        def _distal_patch(v: np.ndarray) -> np.ndarray:
            sel = v[v[:, 2] >= end - max(0.004, depth * 2.0) - 1e-5]
            return sel if len(sel) else v

        a, b = _distal_patch(low), _distal_patch(high)
        xa = max(float(a[:, 0].min()), float(b[:, 0].min()))
        xb = min(float(a[:, 0].max()), float(b[:, 0].max()))
        if xb < xa:
            xa = 0.5 * (float(a[:, 0].mean()) + float(b[:, 0].mean()))
            xb = xa
        ya = float(a[:, 1].max())
        yb = float(b[:, 1].min())
        gap = max(0.0, yb - ya)
        pad_w = max(0.005, xb - xa)
        pos = basis @ np.array([0.5 * (xa + xb), 0.5 * (ya + yb), end - depth])
        gaps.append(gap)
        bases = [min(float(np.min(data[k] @ forward)) for k in side) for side in supports]
        if fixed and root_anchors is not None and len(root_anchors):
            bases = [float(np.max(root_anchors @ forward))]
        depths.append(max(depth, end - max(bases, default=end)))
        widths.append(pad_w)
        tcps.append(pos)

    # Classify parallel_jaw vs hinge_jaw using joint kinematics + trajectory curvature & patch rotation.
    is_hinge = False
    has_prismatic = any(t == "prismatic" for t in joint_types)
    has_revolute = any(t in ("revolute", "continuous") for t in joint_types)
    if has_revolute and not has_prismatic:
        # Four-bar linkages translate parallel pads along arcs. Prefer measured
        # pad rotation and use curvature only when orientation is unobservable.
        rot_angle_max = 0.0
        arc_ratio_max = 0.0
        for key in (left, right):
            if key in fixed:
                continue
            pts0 = first[key] - first[key].mean(axis=0, keepdims=True)
            for sample in sweep_samples[1:]:
                pts = sample[key]
                if len(pts) < 3 or pts.shape != pts0.shape:
                    break
                u, singular, vt = np.linalg.svd((pts - pts.mean(0)).T @ pts0)
                if singular[1] <= 1e-10 * singular[0]:
                    break  # Collinear samples leave one rotation unconstrained.
                R_rel = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
                tr = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
                rot_angle_max = max(rot_angle_max, float(np.arccos(tr)))
            else:
                continue
            traj = np.stack([s[key].mean(axis=0) for s in sweep_samples], axis=0)
            chord = traj[-1] - traj[0]
            cn = float(np.linalg.norm(chord))
            if cn > 1e-5 and len(traj) >= 3:
                c_hat = chord / cn
                rel = traj - traj[0]
                perp = rel - np.outer(rel @ c_hat, c_hat)
                arc_ratio_max = max(
                    arc_ratio_max, float(np.max(np.linalg.norm(perp, axis=1))) / cn
                )
        if rot_angle_max > np.deg2rad(8.0) or arc_ratio_max > 0.05 or bool(fixed):
            is_hinge = True

    return dict(
        kind="hinge_jaw" if is_hinge else "parallel_jaw",
        patches=(left, right),
        approach=forward,
        closing=jaw,
        gaps=np.asarray(gaps, dtype=np.float64),
        depths=np.asarray(depths, dtype=np.float64),
        widths=np.asarray(widths, dtype=np.float64),
        tcps=np.asarray(tcps, dtype=np.float64),
        open_at_end=bool(gaps[-1] >= gaps[0]),
    )


def classify_hand_topology(
    *,
    digit_groups: Sequence[Sequence[int]] = (),
    root_anchors: np.ndarray | None = None,
    sweep_samples: Sequence[dict[Any, np.ndarray]] | None = None,
    digit_sweep_clouds: Sequence[Sequence[np.ndarray]] | None = None,
    joint_types: Sequence[str] = (),
    hand_joint_indices: Sequence[int] = (),
    hand_actuator_indices: Sequence[int] = (),
    ctrl_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    open_ctrl: np.ndarray | None = None,
    closed_ctrl: np.ndarray | None = None,
    approach_hint: np.ndarray | None = None,
    fallback_tcp: np.ndarray | None = None,
    jaw_metadata: dict[str, Any] | None = None,
) -> HandSpec:
    """Classify end-effector topology into ``parallel_jaw``, ``hinge_jaw``, ``multi_finger``, or ``suction``.

    Works purely from kinematic digit root anchors and wrist-frame collision sweep
    trajectories, with zero hardcoded link or joint names.
    """
    groups_tuple = tuple(tuple(int(j) for j in g) for g in digit_groups if len(g) > 0)
    hj = tuple(int(j) for j in hand_joint_indices)
    ha = tuple(int(a) for a in hand_actuator_indices)

    # Case 1: Multi-finger hand (>= 3 independent digit chains).
    # Paired passive links in a four-bar mechanism also form four branches.
    # Measure their opposing patches together rather than treating a passive
    # knuckle as a finger.
    four_bar = (
        len(groups_tuple) == 4 and 0 < len(ha) <= 2
        and sorted(map(len, groups_tuple)) == [1, 1, 2, 2]
    )
    mf_fallback: HandSpec | None = None
    if (
        len(groups_tuple) >= 3
        and not four_bar
        and root_anchors is not None
        and len(root_anchors) == len(groups_tuple)
        and digit_sweep_clouds is not None
        and len(digit_sweep_clouds) >= 2
    ):
        mf = _classify_multi_finger(
            groups_tuple,
            np.asarray(root_anchors, dtype=np.float64).reshape(-1, 3),
            digit_sweep_clouds,
            hand_joint_indices=hj,
            hand_actuator_indices=ha,
            open_ctrl=open_ctrl,
            closed_ctrl=closed_ctrl,
            approach_hint=approach_hint,
            ctrl_bounds=ctrl_bounds,
        )
        if mf.max_aperture_m >= 0.008:
            return mf
        mf_fallback = mf

    # Case 2: 2-jaw gripper (parallel_jaw or hinge_jaw, including 1-moving + 1-fixed).
    if sweep_samples is not None and len(sweep_samples) >= 2:
        try:
            measured = _measure_two_jaw(
                sweep_samples, joint_types=joint_types, root_anchors=root_anchors
            )
        except ValueError:
            measured = None
        if measured is not None and float(measured["gaps"].max()) >= 0.004:
            if jaw_metadata is not None:
                jaw_metadata["jaw_patches"] = measured["patches"]
            gaps = measured["gaps"]
            tcps = measured["tcps"]
            open_at_end = bool(measured["open_at_end"])
            if not open_at_end:
                gaps = gaps[::-1].copy()
                tcps = tcps[::-1].copy()

            if open_ctrl is None or closed_ctrl is None:
                if ctrl_bounds is not None:
                    c0, c1 = ctrl_bounds
                    closed_c = c0.copy() if open_at_end else c1.copy()
                    open_c = c1.copy() if open_at_end else c0.copy()
                else:
                    n_act = len(ha) or len(hj)
                    closed_c = np.zeros(n_act, dtype=np.float64)
                    open_c = np.ones(n_act, dtype=np.float64)
            else:
                closed_c = np.asarray(closed_ctrl, dtype=np.float64).copy()
                open_c = np.asarray(open_ctrl, dtype=np.float64).copy()

            mid_gap = 0.5 * (float(gaps.min()) + float(gaps.max()))
            order = np.argsort(gaps)
            tcp_mid = np.array(
                [np.interp(mid_gap, gaps[order], tcps[order, k]) for k in range(3)],
                dtype=np.float64,
            )
            palm_r = float(np.clip(0.5 * float(gaps.max()) + 0.015, 0.025, 0.09))
            return HandSpec(
                kind=measured["kind"],
                tcp_offset=tcp_mid,
                approach_axis=measured["approach"],
                closing_axis=measured["closing"],
                max_aperture_m=float(gaps.max()),
                min_aperture_m=float(gaps.min()),
                pad_depth_m=float(measured["depths"][-1 if open_at_end else 0]),
                pad_width_m=float(np.median(measured["widths"])),
                hand_joint_indices=hj,
                hand_actuator_indices=ha,
                open_ctrl=open_c,
                closed_ctrl=closed_c,
                digit_groups=groups_tuple,
                thumb_group=None,
                palm_radius_m=palm_r,
                aperture_samples_m=gaps,
                tcp_samples_local=tcps,
            )

    if mf_fallback is not None:
        return mf_fallback

    # Case 3: No opposing fingers detected -> suction / fixed end-effector.
    approach = (
        normalize(approach_hint)
        if approach_hint is not None and float(np.linalg.norm(approach_hint)) > 1e-6
        else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    )
    closing = _orthogonal_unit(np.array([0.0, 1.0, 0.0]), approach)
    tcp = (
        np.asarray(fallback_tcp, dtype=np.float64).reshape(3)
        if fallback_tcp is not None
        else approach * 0.05
    )
    return HandSpec(
        kind="suction",
        tcp_offset=tcp,
        approach_axis=approach,
        closing_axis=closing,
        max_aperture_m=0.0,
        min_aperture_m=0.0,
        pad_depth_m=0.01,
        pad_width_m=0.02,
        hand_joint_indices=hj,
        hand_actuator_indices=ha,
        digit_groups=groups_tuple,
        thumb_group=None,
        palm_radius_m=0.03,
    )


def point_to_capsules_distance(
    points_world: np.ndarray,
    capsules: Sequence[tuple[np.ndarray, np.ndarray, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized signed distance, outward surface normals, and nearest capsule index.

    Returns ``(signed_dist, closest_surface_pts, normals, capsule_idx)`` for ``(N, 3)`` points.
    """
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    if n == 0 or not capsules:
        return (
            np.full(n, np.inf, dtype=np.float64),
            np.zeros((n, 3), dtype=np.float64),
            np.zeros((n, 3), dtype=np.float64),
            np.full(n, -1, dtype=np.int64),
        )

    best_signed = np.full(n, np.inf, dtype=np.float64)
    best_abs = np.full(n, np.inf, dtype=np.float64)
    best_surf = np.zeros((n, 3), dtype=np.float64)
    best_norm = np.zeros((n, 3), dtype=np.float64)
    best_idx = np.full(n, -1, dtype=np.int64)

    for c_idx, (p0, p1, radius) in enumerate(capsules):
        a = np.asarray(p0, dtype=np.float64).reshape(3)
        b = np.asarray(p1, dtype=np.float64).reshape(3)
        ab = b - a
        ab_sq = float(np.dot(ab, ab))
        ap = pts - a
        if ab_sq < 1e-12:
            closest_axis = np.broadcast_to(a, (n, 3))
            diff = ap
        else:
            t = np.clip((ap @ ab) / ab_sq, 0.0, 1.0)
            closest_axis = a + np.outer(t, ab)
            diff = pts - closest_axis

        dist_axis = np.linalg.norm(diff, axis=1)
        signed = dist_axis - float(radius)
        abs_signed = np.abs(signed)
        better = abs_signed < best_abs
        if np.any(better):
            best_abs[better] = abs_signed[better]
            best_signed[better] = signed[better]
            best_idx[better] = c_idx
            d_sel = dist_axis[better]
            v_sel = diff[better]
            safe_d = np.where(d_sel > 1e-9, d_sel, 1.0)
            nrm = v_sel / safe_d[:, None]
            # Deterministic fallback normal for points lying directly on the segment axis.
            on_axis = d_sel <= 1e-9
            if np.any(on_axis):
                nrm[on_axis] = np.array([0.0, 0.0, 1.0])
            best_norm[better] = nrm
            best_surf[better] = closest_axis[better] + float(radius) * nrm

    return best_signed, best_surf, best_norm, best_idx


def robot_self_mask(
    points_world: np.ndarray,
    morphology: RobotMorphology,
    q: np.ndarray,
    margin_m: float = 0.025,
) -> np.ndarray:
    """Return boolean mask (True = robot point) via vectorized point-to-capsule distance."""
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    if n == 0 or not morphology.capsules:
        return np.zeros(n, dtype=bool)

    capsules = KinematicChain(morphology).link_capsules_world(q)
    mask = np.zeros(n, dtype=bool)
    margin = float(margin_m)
    for p0, p1, radius in capsules:
        a = np.asarray(p0, dtype=np.float64).reshape(3)
        b = np.asarray(p1, dtype=np.float64).reshape(3)
        ab = b - a
        ab_sq = float(np.dot(ab, ab))
        ap = pts - a
        if ab_sq < 1e-12:
            dist_sq = np.einsum("ij,ij->i", ap, ap)
        else:
            t = np.clip((ap @ ab) / ab_sq, 0.0, 1.0)
            diff = ap - np.outer(t, ab)
            dist_sq = np.einsum("ij,ij->i", diff, diff)
        thresh = float(radius) + margin
        mask |= dist_sq <= thresh * thresh
    return mask
