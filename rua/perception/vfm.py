"""Lightweight open-vocabulary object grounder with zero-dependency geometric fallback.

When ``enable_vfm=True`` and local cached ``torch`` + ``transformers`` + ``PIL``
weights are available, scores cropped RGB views with CLIP/SigLIP text-image
similarity and fuses that with 3D spatial/attribute reasoning. Otherwise runs
purely on 3D geometry, perceptual CIELAB color naming, shape descriptors, and
spatial relations with zero external dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any

import numpy as np

from rua.hal.contract import CameraFrame
from rua.perception.pointcloud import rgb_to_lab
from rua.types import PerceivedObject, SceneSnapshot, Transform

# Standard sRGB prototypes for perceptual CIELAB distance scoring (generic CSS/sRGB).
_COLOR_PROTOTYPES_RGB: dict[str, tuple[float, float, float]] = {
    "red": (210.0, 45.0, 45.0),
    "orange": (235.0, 130.0, 35.0),
    "yellow": (235.0, 215.0, 45.0),
    "green": (50.0, 175.0, 65.0),
    "cyan": (45.0, 190.0, 200.0),
    "blue": (45.0, 95.0, 215.0),
    "purple": (145.0, 65.0, 195.0),
    "pink": (235.0, 140.0, 185.0),
    "magenta": (205.0, 45.0, 165.0),
    "brown": (135.0, 82.0, 48.0),
    "white": (240.0, 240.0, 240.0),
    "gray": (130.0, 130.0, 130.0),
    "black": (25.0, 25.0, 25.0),
}

_COLOR_SYNONYMS: dict[str, str] = {
    "crimson": "red",
    "scarlet": "red",
    "maroon": "red",
    "ruby": "red",
    "amber": "orange",
    "tangerine": "orange",
    "gold": "yellow",
    "golden": "yellow",
    "lemon": "yellow",
    "lime": "green",
    "emerald": "green",
    "olive": "green",
    "teal": "cyan",
    "turquoise": "cyan",
    "aqua": "cyan",
    "navy": "blue",
    "azure": "blue",
    "cobalt": "blue",
    "indigo": "purple",
    "violet": "purple",
    "lavender": "purple",
    "rose": "pink",
    "tan": "brown",
    "beige": "brown",
    "wood": "brown",
    "wooden": "brown",
    "grey": "gray",
    "silver": "gray",
    "dark": "black",
    "light": "white",
}

_RELATION_PATTERNS: tuple[tuple[str, str], ...] = (
    ("to the left of", "left_of"),
    ("left of", "left_of"),
    ("to the right of", "right_of"),
    ("right of", "right_of"),
    ("in front of", "front_of"),
    ("behind", "behind"),
    ("on top of", "above"),
    ("above", "above"),
    ("below", "below"),
    ("under", "below"),
    ("next to", "near"),
    ("near", "near"),
    ("beside", "near"),
)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _is_hollow_estimate(obj: PerceivedObject) -> float:
    """Soft [0, 1] score estimating whether an object has a hollow upper cavity."""
    h = obj.height_m
    if h < 0.022 or len(obj.points) < 16:
        return 0.0
    z_top = float(obj.bbox_max[2])
    z_cut = z_top - min(0.032, 0.35 * h)
    rim = obj.points[obj.points[:, 2] >= z_cut]
    if len(rim) < 10:
        return 0.0
    xy = rim[:, :2]
    center = 0.5 * (xy.min(axis=0) + xy.max(axis=0))
    rel = xy - center
    radii = np.linalg.norm(rel, axis=1)
    r_out = float(np.percentile(radii, 95))
    if r_out < 0.018:
        return 0.0
    angles = np.arctan2(rel[:, 1], rel[:, 0])
    octants = len(set(((angles + np.pi) / (np.pi / 4.0)).astype(int) % 8))
    if octants < 5:
        return 0.0
    upper = obj.points[obj.points[:, 2] >= float(obj.bbox_min[2]) + 0.52 * h]
    if len(upper) == 0:
        return 0.0
    r_upper = np.linalg.norm(upper[:, :2] - center, axis=1)
    inner_frac = float(np.mean(r_upper < 0.45 * r_out))
    return float(np.clip(1.0 - inner_frac / 0.14, 0.0, 1.0))


def _roundness_xy(obj: PerceivedObject) -> float:
    """Soft [0, 1] circularity estimate of horizontal cross-section."""
    xy = obj.points[:, :2]
    if len(xy) < 12:
        return 0.0
    center = 0.5 * (xy.min(axis=0) + xy.max(axis=0))
    radii = np.linalg.norm(xy - center, axis=1)
    r_hi = radii[radii >= np.percentile(radii, 60)]
    if len(r_hi) < 6:
        return 0.0
    mean_r = float(np.mean(r_hi))
    if mean_r < 1e-4:
        return 0.0
    cv = float(np.std(r_hi) / mean_r)
    return float(np.clip(1.0 - cv / 0.25, 0.0, 1.0))


def _normalized_rank(values: np.ndarray) -> np.ndarray:
    """Map array values smoothly into [0, 1] without collapsing ties."""
    vmin, vmax = float(np.min(values)), float(np.max(values))
    if vmax - vmin < 1e-9:
        return np.full_like(values, 0.5, dtype=np.float64)
    return (values - vmin) / (vmax - vmin)


class OpenVocabGrounder:
    """Natural-language grounding over PerceivedObjects with optional lazy CLIP/SigLIP."""

    def __init__(
        self,
        *,
        enable_vfm: bool = False,
        model_name: str = "google/siglip-base-patch16-224",
        device: str | None = None,
        local_files_only: bool = True,
        vfm_weight: float = 0.6,
    ) -> None:
        self.enable_vfm = bool(enable_vfm)
        self.model_name = model_name
        self.device = device
        self.local_files_only = bool(local_files_only)
        self.vfm_weight = float(np.clip(vfm_weight, 0.0, 1.0))
        self._model: Any = None
        self._processor: Any = None
        self._vfm_ready: bool | None = None

    def _ensure_vfm(self) -> bool:
        if not self.enable_vfm:
            return False
        if self._vfm_ready is not None:
            return self._vfm_ready
        try:
            import torch  # noqa: PLC0415
            from transformers import AutoModel, AutoProcessor  # noqa: PLC0415

            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._processor = AutoProcessor.from_pretrained(
                self.model_name, local_files_only=self.local_files_only
            )
            self._model = AutoModel.from_pretrained(
                self.model_name, local_files_only=self.local_files_only
            ).to(dev)
            self._model.train(False)
            self.device = dev
            self._vfm_ready = True
        except Exception:
            self._vfm_ready = False
        return self._vfm_ready

    def _crop_object_rgb(
        self,
        obj: PerceivedObject,
        rgb_frames: Sequence[CameraFrame],
        wrist_pose: Transform | None = None,
        pad_px: int = 8,
    ) -> np.ndarray | None:
        """Project 3D object points into calibrated RGB frames and pick clearest crop."""
        best_crop: np.ndarray | None = None
        best_area = 0
        for frame in rgb_frames:
            if frame.rgb is None or frame.intrinsics is None or frame.extrinsics is None:
                continue
            T_cam = Transform.from_matrix(frame.extrinsics)
            if frame.frame == "wrist":
                if wrist_pose is None:
                    continue
                T_cam = wrist_pose @ T_cam
            pts_cam = T_cam.inv().apply(obj.points)
            front = pts_cam[:, 2] > 0.05
            if not np.any(front):
                continue
            p = pts_cam[front]
            K = np.asarray(frame.intrinsics, dtype=np.float64)
            u = K[0, 0] * (p[:, 0] / p[:, 2]) + K[0, 2]
            v = K[1, 1] * (p[:, 1] / p[:, 2]) + K[1, 2]
            h, w = frame.rgb.shape[:2]
            in_view = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            if np.count_nonzero(in_view) < 4:
                continue
            u0 = max(0, int(np.floor(np.min(u[in_view]))) - pad_px)
            u1 = min(w, int(np.ceil(np.max(u[in_view]))) + pad_px)
            v0 = max(0, int(np.floor(np.min(v[in_view]))) - pad_px)
            v1 = min(h, int(np.ceil(np.max(v[in_view]))) + pad_px)
            area = max(0, u1 - u0) * max(0, v1 - v0)
            if area > best_area and (u1 - u0) >= 4 and (v1 - v0) >= 4:
                best_area = area
                best_crop = np.array(frame.rgb[v0:v1, u0:u1], copy=True)
        return best_crop

    def _vfm_scores(
        self,
        objects: Sequence[PerceivedObject],
        query: str,
        rgb_frames: Sequence[CameraFrame],
        wrist_pose: Transform | None = None,
    ) -> np.ndarray | None:
        if not rgb_frames or not self._ensure_vfm():
            return None
        try:
            from PIL import Image  # noqa: PLC0415
            import torch  # noqa: PLC0415

            crops: list[Any] = []
            valid_idx: list[int] = []
            for i, obj in enumerate(objects):
                crop = self._crop_object_rgb(obj, rgb_frames, wrist_pose=wrist_pose)
                if crop is not None:
                    crops.append(Image.fromarray(crop))
                    valid_idx.append(i)
            if not crops:
                return None

            inputs = self._processor(
                text=[query], images=crops, return_tensors="pt", padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self._model(**inputs)
                img_emb = outputs.image_embeds
                txt_emb = outputs.text_embeds
                img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                sims = (img_emb @ txt_emb.T).squeeze(-1).detach().cpu().numpy()

            scores = np.zeros(len(objects), dtype=np.float64)
            for idx, s in zip(valid_idx, sims):
                scores[idx] = float(s)
            return scores
        except Exception:
            return None

    def _score_attributes_only(
        self, objects: Sequence[PerceivedObject], text: str
    ) -> np.ndarray:
        """Score objects against color, size, shape, and unary spatial tokens."""
        n = len(objects)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        tokens = _tokenize(text)
        token_set = set(tokens)
        scores = np.zeros(n, dtype=np.float64)

        centroids = np.array([o.centroid for o in objects], dtype=np.float64)
        heights = np.array([o.height_m for o in objects], dtype=np.float64)
        vols = np.array([float(np.prod(o.obb_extents)) for o in objects], dtype=np.float64)
        widths = np.array([float(np.max(o.footprint_xy)) for o in objects], dtype=np.float64)
        min_ext = np.array([float(np.min(o.obb_extents)) for o in objects], dtype=np.float64)
        max_ext = np.array([float(np.max(o.obb_extents)) for o in objects], dtype=np.float64)
        aspect_h = heights / np.maximum(widths, 1e-4)
        flatness = 1.0 - (min_ext / np.maximum(max_ext, 1e-4))
        elongation = max_ext / np.maximum(
            np.array([float(o.obb_extents[1]) for o in objects]), 1e-4
        )
        hollow = np.array([_is_hollow_estimate(o) for o in objects], dtype=np.float64)
        roundness = np.array([_roundness_xy(o) for o in objects], dtype=np.float64)

        # Direct ID / label match
        for i, obj in enumerate(objects):
            if obj.object_id.lower() in token_set:
                scores[i] += 5.0
            if obj.label.lower() != "object" and obj.label.lower() in token_set:
                scores[i] += 2.5

        # Color tokens (categorical + smooth CIELAB perceptual distance)
        requested_colors: set[str] = set()
        for tok in tokens:
            if tok in _COLOR_PROTOTYPES_RGB:
                requested_colors.add(tok)
            elif tok in _COLOR_SYNONYMS:
                requested_colors.add(_COLOR_SYNONYMS[tok])

        if requested_colors:
            obj_labs = np.array([rgb_to_lab(o.mean_rgb) for o in objects], dtype=np.float64)
            for cname in requested_colors:
                proto_lab = rgb_to_lab(np.array(_COLOR_PROTOTYPES_RGB[cname]))
                delta_e = np.linalg.norm(obj_labs - proto_lab[None, :], axis=1)
                lab_sim = np.exp(-delta_e / 35.0)
                exact = np.array(
                    [1.0 if o.color_name == cname else 0.0 for o in objects],
                    dtype=np.float64,
                )
                scores += 2.2 * exact + 1.2 * lab_sim

        # Size and shape descriptors
        if token_set & {"tall", "tallest", "high"}:
            scores += 1.0 * _normalized_rank(heights) + 0.6 * _normalized_rank(aspect_h)
        if token_set & {"short", "shortest", "flat", "flattest", "thin", "thinnest", "slim"}:
            scores += 0.9 * (1.0 - _normalized_rank(heights)) + 0.7 * _normalized_rank(flatness)
        if token_set & {"wide", "widest", "broad"}:
            scores += 1.2 * _normalized_rank(widths)
        if token_set & {"large", "largest", "big", "biggest", "huge"}:
            scores += 1.3 * _normalized_rank(vols)
        if token_set & {"small", "smallest", "tiny", "little", "mini"}:
            scores += 1.3 * (1.0 - _normalized_rank(vols))
        if token_set & {"long", "longest", "slender", "stick", "rod", "pen", "bar"}:
            scores += 1.2 * _normalized_rank(elongation)
        if token_set & {"round", "circular", "cylinder", "cylindrical", "ball", "sphere", "can"}:
            scores += 1.3 * roundness
        if token_set & {"cube", "block", "box", "brick", "square", "rectangular"}:
            compact = 1.0 - np.clip(
                (max_ext / np.maximum(min_ext, 1e-4) - 1.0) / 3.0, 0.0, 1.0
            )
            scores += 0.8 * (1.0 - hollow) + 0.7 * (1.0 - roundness) + 0.4 * compact
        if token_set & {"bottle"}:
            scores += 0.8 * _normalized_rank(aspect_h) + 0.7 * roundness
        if token_set & {"cup", "mug"}:
            scores += 1.2 * hollow + 0.5 * roundness + 0.3 * _normalized_rank(aspect_h)
        if token_set & {"bowl", "tray", "bin", "basket", "dish", "container"}:
            scores += 1.2 * hollow + 0.6 * _normalized_rank(widths) + 0.4 * (
                1.0 - _normalized_rank(aspect_h)
            )

        # Unary global spatial descriptors (+X forward, +Y left, +Z up)
        if token_set & {"left", "leftmost"}:
            scores += 1.4 * _normalized_rank(centroids[:, 1])
        if token_set & {"right", "rightmost"}:
            scores += 1.4 * (1.0 - _normalized_rank(centroids[:, 1]))
        if token_set & {"front", "frontmost", "near", "nearest", "closest"}:
            dists = np.linalg.norm(centroids[:, :2], axis=1)
            scores += 0.9 * (1.0 - _normalized_rank(centroids[:, 0])) + 0.6 * (
                1.0 - _normalized_rank(dists)
            )
        if token_set & {"back", "rear", "far", "farthest", "furthest"}:
            dists = np.linalg.norm(centroids[:, :2], axis=1)
            scores += 0.9 * _normalized_rank(centroids[:, 0]) + 0.6 * _normalized_rank(dists)
        if token_set & {"top", "highest", "upper", "uppermost"}:
            scores += 1.5 * _normalized_rank(centroids[:, 2])
        if token_set & {"bottom", "lowest", "lower"}:
            scores += 1.5 * (1.0 - _normalized_rank(centroids[:, 2]))
        if token_set & {"center", "central", "middle"}:
            mean_xy = centroids[:, :2].mean(axis=0)
            d_mid = np.linalg.norm(centroids[:, :2] - mean_xy, axis=1)
            scores += 1.3 * (1.0 - _normalized_rank(d_mid))

        return scores

    def ground_by_attributes_and_relations(
        self, snapshot: SceneSnapshot, query: str
    ) -> list[tuple[PerceivedObject, float]]:
        """Score and rank all PerceivedObjects using perceptual attributes & 3D relations."""
        objects = snapshot.objects
        if not objects:
            return []

        q_lower = query.lower().strip()
        n = len(objects)
        centroids = np.array([o.centroid for o in objects], dtype=np.float64)

        # Handle "X between A and B"
        m_between = re.search(r"^(.*?)\bbetween\b(.*?)\band\b(.*)$", q_lower)
        if m_between:
            subj_text, a_text, b_text = (
                m_between.group(1).strip(),
                m_between.group(2).strip(),
                m_between.group(3).strip(),
            )
            scores = self._score_attributes_only(objects, subj_text) if subj_text else np.zeros(n)
            idx_a = int(np.argmax(self._score_attributes_only(objects, a_text)))
            idx_b = int(np.argmax(self._score_attributes_only(objects, b_text)))
            if idx_a != idx_b:
                mid = 0.5 * (centroids[idx_a] + centroids[idx_b])
                d_mid = np.linalg.norm(centroids[:, :2] - mid[:2], axis=1)
                scores += 2.0 * (1.0 - _normalized_rank(d_mid))
                scores[idx_a] -= 1.5
                scores[idx_b] -= 1.5
            order = np.argsort(-scores)
            return [(objects[int(i)], float(scores[int(i)])) for i in order]

        # Handle binary spatial relations: "<subject> <relation> <anchor>"
        for phrase, rel_kind in _RELATION_PATTERNS:
            idx_pos = q_lower.find(phrase)
            if idx_pos >= 0:
                subj_text = q_lower[:idx_pos].strip()
                anchor_text = q_lower[idx_pos + len(phrase) :].strip()
                if anchor_text:
                    anchor_scores = self._score_attributes_only(objects, anchor_text)
                    anchor_idx = int(np.argmax(anchor_scores))
                    anchor_p = centroids[anchor_idx]

                    scores = (
                        self._score_attributes_only(objects, subj_text)
                        if subj_text
                        else np.zeros(n)
                    )
                    rel = centroids - anchor_p[None, :]
                    dist = np.linalg.norm(rel, axis=1)

                    if rel_kind == "left_of":
                        scores += 1.6 * np.where(rel[:, 1] > 0.005, 1.0, -0.5)
                        scores += 0.6 * np.exp(-dist / 0.25)
                    elif rel_kind == "right_of":
                        scores += 1.6 * np.where(rel[:, 1] < -0.005, 1.0, -0.5)
                        scores += 0.6 * np.exp(-dist / 0.25)
                    elif rel_kind == "front_of":
                        scores += 1.6 * np.where(rel[:, 0] < -0.005, 1.0, -0.5)
                        scores += 0.6 * np.exp(-dist / 0.25)
                    elif rel_kind == "behind":
                        scores += 1.6 * np.where(rel[:, 0] > 0.005, 1.0, -0.5)
                        scores += 0.6 * np.exp(-dist / 0.25)
                    elif rel_kind == "above":
                        xy_d = np.linalg.norm(rel[:, :2], axis=1)
                        scores += 1.8 * np.where(rel[:, 2] > 0.01, 1.0, -0.5) + 0.8 * np.exp(
                            -xy_d / 0.08
                        )
                    elif rel_kind == "below":
                        xy_d = np.linalg.norm(rel[:, :2], axis=1)
                        scores += 1.8 * np.where(rel[:, 2] < -0.01, 1.0, -0.5) + 0.8 * np.exp(
                            -xy_d / 0.08
                        )
                    elif rel_kind == "near":
                        scores += 2.0 * np.exp(-dist / 0.18)

                    scores[anchor_idx] -= 2.5
                    order = np.argsort(-scores)
                    return [(objects[int(i)], float(scores[int(i)])) for i in order]

        scores = self._score_attributes_only(objects, q_lower)
        order = np.argsort(-scores)
        return [(objects[int(i)], float(scores[int(i)])) for i in order]

    def score_objects(
        self,
        snapshot: SceneSnapshot,
        query: str,
        *,
        rgb_frames: Sequence[CameraFrame] = (),
        wrist_pose: Transform | None = None,
    ) -> list[tuple[PerceivedObject, float]]:
        """Rank PerceivedObjects combining optional VFM similarity with geometric grounding."""
        ranked_attr = self.ground_by_attributes_and_relations(snapshot, query)
        if not ranked_attr:
            return []

        attr_map = {obj.object_id: sc for obj, sc in ranked_attr}
        attr_scores = np.array([attr_map[o.object_id] for o in snapshot.objects], dtype=np.float64)

        vfm_scores = self._vfm_scores(
            snapshot.objects, query, rgb_frames=rgb_frames, wrist_pose=wrist_pose
        )
        if vfm_scores is None:
            return ranked_attr

        v_norm = _normalized_rank(vfm_scores)
        a_norm = _normalized_rank(attr_scores)
        fused = self.vfm_weight * v_norm + (1.0 - self.vfm_weight) * a_norm
        order = np.argsort(-fused)
        return [(snapshot.objects[int(i)], float(fused[int(i)])) for i in order]

    def ground(
        self,
        snapshot: SceneSnapshot,
        query: str,
        *,
        rgb_frames: Sequence[CameraFrame] = (),
        wrist_pose: Transform | None = None,
    ) -> PerceivedObject:
        """Return the highest-scoring PerceivedObject matching ``query``."""
        ranked = self.score_objects(
            snapshot, query, rgb_frames=rgb_frames, wrist_pose=wrist_pose
        )
        if not ranked:
            raise LookupError(f"no perceived objects in scene to resolve query {query!r}")
        return ranked[0][0]
