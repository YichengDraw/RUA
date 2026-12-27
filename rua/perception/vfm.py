"""Lightweight open-vocabulary object grounder with zero-dependency geometric fallback.

With ``enable_vfm=True``, CLIP/SigLIP scores multi-view RGB crops for each noun.
The default path uses geometry, CIELAB color, shape and spatial relations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from math import ceil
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

# Share the vocabulary between the 3D scorer and the crop prompt builder.
_TALL = {"tall", "tallest", "high"}
_SHORT = {"short", "shortest", "flat", "flattest", "thin", "thinnest", "slim"}
_WIDE = {"wide", "widest", "broad"}
_LARGE = {"large", "largest", "big", "biggest", "huge"}
_SMALL = {"small", "smallest", "tiny", "little", "mini"}
_LONG = {"long", "longest", "slender"}
_LEFT = {"left", "leftmost"}
_RIGHT = {"right", "rightmost"}
_FRONT = {"front", "frontmost"}
_NEAR = {"near", "nearest", "closest"}
_BACK = {"back", "backmost", "rear", "far", "farthest", "furthest"}
_TOP = {"top", "highest", "upper", "uppermost"}
_BOTTOM = {"bottom", "lowest", "lower"}
_CENTER = {"center", "central", "middle"}
_DIRECTIONS = _LEFT | _RIGHT | _FRONT | _BACK | _TOP | _BOTTOM | _CENTER
_MEASUREMENTS = _TALL | _SHORT | _WIDE | _LARGE | _SMALL | _LONG | _DIRECTIONS | _NEAR
_COLORS = _COLOR_PROTOTYPES_RGB.keys() | _COLOR_SYNONYMS.keys()
_PROMPTS = ("a photo of a {}", "a tabletop {}", "{} on a table")


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _noun_phrase(tokens: list[str]) -> str:
    """Keep the crop's subject, leaving scene-level constraints to the 3D scorer."""
    content = [
        w for w in tokens if w not in _MEASUREMENTS and w not in {"a", "an", "the", "to", "on", "at"}
    ]
    # A colour word can itself be a noun, e.g. "an orange".
    noun = [w for w in content if w not in _COLORS] or content
    return " ".join(noun)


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


def _field(output: Any, name: str) -> Any:
    return output.get(name) if isinstance(output, Mapping) else getattr(output, name, None)


def _as_numpy(value: Any) -> np.ndarray:
    """Accept tensors and Transformers 5 pooled feature outputs."""
    pooled = _field(value, "pooler_output")
    if pooled is not None:
        value = pooled
    if hasattr(value, "detach"):
        value = value.detach()
        if hasattr(value, "float"):
            value = value.float()  # NumPy cannot represent torch.bfloat16.
        value = value.cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _similarities(model: Any, inputs: dict[str, Any]) -> tuple[np.ndarray, bool]:
    """Return crop × prompt scores and whether they are scaled model logits."""
    try:
        outputs = model(**inputs) if callable(model) else None
    except (TypeError, NotImplementedError):
        # Some encoder wrappers expose only the two modality-specific forwards.
        if not hasattr(model, "get_image_features") or not hasattr(model, "get_text_features"):
            raise
        outputs = None
    logits = _field(outputs, "logits_per_image")
    if logits is not None:
        return _as_numpy(logits), True

    images = _field(outputs, "image_embeds")
    texts = _field(outputs, "text_embeds")
    if images is None or texts is None:
        # Preserve SigLIP2 NaFlex patch masks and spatial shapes.
        image_keys = ("pixel_values", "pixel_attention_mask", "spatial_shapes")
        text_keys = ("input_ids", "attention_mask", "position_ids")
        images = model.get_image_features(**{k: inputs[k] for k in image_keys if k in inputs})
        texts = model.get_text_features(**{k: inputs[k] for k in text_keys if k in inputs})

    def unit(features: Any) -> np.ndarray:
        x = _as_numpy(features)
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    return unit(images) @ unit(texts).T, False


@dataclass(frozen=True)
class _View:
    """Visible bounding box in one calibrated image, before context padding."""

    rgb: np.ndarray
    left: int
    top: int
    width: int
    height: int

    def crop(self, pad: int) -> np.ndarray:
        h, w = self.rgb.shape[:2]
        left, top = self.left - pad, self.top - pad
        width, height = self.width + 2 * pad, self.height + 2 * pad
        side = max(width, height)
        crop = np.full((side, side, 3), 127, dtype=np.uint8)
        x = (side - width) // 2 + max(0, -left)
        y = (side - height) // 2 + max(0, -top)
        patch = self.rgb[max(0, top):min(h, top + height), max(0, left):min(w, left + width)]
        crop[y:y + len(patch), x:x + patch.shape[1]] = patch
        return crop


@dataclass
class _Phrase:
    noun: str
    scores: np.ndarray
    contrast: float

    def fuse(self, visual: np.ndarray, weight: float, *, relational: bool) -> None:
        """Let informative measurements lead while keeping close matches distinguishable."""
        visible = np.isfinite(visual)
        semantic = np.zeros_like(self.scores)
        semantic[visible] = _normalized_rank(visual[visible])
        if np.ptp(semantic) == 0:
            return  # Preserve geometry's scale for uninformative phrases.

        # A full colour, size or positional cue contributes at least one point.
        # Gaps below one point stay proportional even with distant outliers.
        geometry = np.maximum(0.0, 1.0 - (self.scores.max() - self.scores))
        weight -= self.contrast * max(0.0, weight - 0.30)
        self.scores = (1.0 - weight) * geometry + weight * semantic
        if relational:
            # Keep phrase scores on the scale of a colour match for 3D relations.
            self.scores *= 3.0


class OpenVocabGrounder:
    """Ground nouns with optional lazy CLIP/SigLIP and measured 3D attributes.

    ``vfm_weight`` is the maximum visual weight. A discriminating measurement
    reduces it to at most 0.30 independently for each subject and anchor.
    """

    def __init__(
        self,
        *,
        enable_vfm: bool = False,
        model_name: str = "google/siglip-base-patch16-224",
        device: str | None = None,
        local_files_only: bool = True,
        vfm_weight: float = 0.75,
        pad_px: int = 8,
    ) -> None:
        self.enable_vfm = bool(enable_vfm)
        self.model_name = model_name
        self.device = device
        self.local_files_only = bool(local_files_only)
        self.vfm_weight = float(np.clip(vfm_weight, 0.0, 1.0))
        self.pad_px = max(0, int(pad_px))
        self._model: Any = None
        self._processor: Any = None
        self._inference_mode = nullcontext
        self._vfm_ready: bool | None = None
        self._vfm_active = False
        self.vfm_error: str | None = None

    @property
    def vfm_active(self) -> bool:
        """Whether the latest query actually obtained usable model scores."""
        return self._vfm_active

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
            self._inference_mode = torch.inference_mode
            self.device = dev
            self._vfm_ready = True
        except Exception as exc:
            self._vfm_ready = False
            self.vfm_error = f"{type(exc).__name__}: {exc}"
        return self._vfm_ready

    @staticmethod
    def _object_views(
        obj: PerceivedObject,
        rgb_frames: Sequence[CameraFrame],
        wrist_pose: Transform | None = None,
    ) -> list[_View]:
        """Rank complete projections by visible area. Keep partial views as a fallback."""
        complete, partial = [], []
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
            u = np.rint(K[0, 0] * (p[:, 0] / p[:, 2]) + K[0, 2]).astype(int)
            v = np.rint(K[1, 1] * (p[:, 1] / p[:, 2]) + K[1, 2]).astype(int)
            h, w = frame.rgb.shape[:2]
            in_view = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            u, v = u[in_view], v[in_view]
            if frame.depth_m is not None:
                # A nearer surface can hide points recovered by another camera.
                depth = frame.depth_m[v, u]
                visible = (depth == 0) | (p[in_view, 2] <= depth + 0.015)
                u, v = u[visible], v[visible]
            if u.size < 4:
                continue
            left, top = int(u.min()), int(v.min())
            view = _View(frame.rgb, left, top, int(u.max()) - left + 1, int(v.max()) - top + 1)
            quality = view.width * view.height * (u.size / len(obj.points))
            candidates = complete if front.all() and in_view.all() else partial
            candidates.append((quality, view))
        best = sorted(complete or partial, key=lambda item: item[0], reverse=True)
        return [view for _, view in best[:2]]

    def _crop_object_rgb(
        self,
        obj: PerceivedObject,
        rgb_frames: Sequence[CameraFrame],
        wrist_pose: Transform | None = None,
        pad_px: int | None = None,
    ) -> np.ndarray | None:
        """Extract the clearest single crop with an explicit pixel margin."""
        views = self._object_views(obj, rgb_frames, wrist_pose)
        pad = self.pad_px if pad_px is None else max(0, int(pad_px))
        return views[0].crop(pad) if views else None

    def _vfm_scores(
        self,
        objects: Sequence[PerceivedObject],
        query: str | Sequence[str],
        rgb_frames: Sequence[CameraFrame],
        wrist_pose: Transform | None = None,
    ) -> np.ndarray | None:
        """Score visible crops for one or more cleaned nouns. -inf marks missing views."""
        self._vfm_active = False
        if not self.enable_vfm or not rgb_frames or not objects or not self._ensure_vfm():
            return None
        self.vfm_error = None
        try:
            crops = []
            spans: dict[int, slice] = {}
            for i, obj in enumerate(objects):
                start = len(crops)
                for view in self._object_views(obj, rgb_frames, wrist_pose):
                    side = max(view.width, view.height)
                    crops.append(view.crop(max(self.pad_px, ceil(0.15 * side))))
                    crops.append(view.crop(max(self.pad_px + 16, ceil(0.35 * side))))
                if len(crops) > start:
                    spans[i] = slice(start, len(crops))
            if not crops:
                self.vfm_error = "no visible calibrated RGB crops"
                return None

            nouns = [query] if isinstance(query, str) else query
            texts = [template.format(noun) for noun in nouns for template in _PROMPTS]
            config = getattr(self._model, "config", None)
            text_config = getattr(config, "text_config", None)
            length = getattr(text_config, "max_position_embeddings", None)
            inputs = self._processor(
                text=texts, images=crops, return_tensors="pt", padding="max_length",
                truncation=True, max_length=length,
            )
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            with self._inference_mode():
                sims, is_logits = _similarities(self._model, inputs)
            if sims.shape != (len(crops), len(texts)) or not np.isfinite(sims).all():
                raise ValueError(f"invalid crop similarity matrix {sims.shape}")
            # CLIP/SigLIP logits are scaled cosines. Average before softmax so each
            # object competes once, regardless of how many cameras can see it.
            sims = sims.reshape(len(crops), len(nouns), len(_PROMPTS))
            pooled = np.stack([sims[span].mean(axis=(0, 2)) for span in spans.values()])
            if is_logits:
                weights = np.exp(pooled - pooled.max(axis=0, keepdims=True))
                pooled = weights / weights.sum(axis=0, keepdims=True)
            scores = np.full((len(objects), len(nouns)), -np.inf)
            scores[list(spans)] = pooled
            self._vfm_active = True
            return scores[:, 0] if isinstance(query, str) else scores
        except Exception as exc:
            self.vfm_error = f"{type(exc).__name__}: {exc}"
            return None

    def _score_phrase(
        self, objects: Sequence[PerceivedObject], text: str
    ) -> _Phrase:
        """Separate explicit measurements from shape priors inferred from a noun."""
        n = len(objects)
        tokens = _tokenize(text)
        token_set = set(tokens)
        scores = np.zeros(n, dtype=np.float64)
        measured = np.zeros(n, dtype=np.float64)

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
                measured += 2.2 * exact + 1.2 * lab_sim

        # Explicit size descriptors
        if token_set & _TALL:
            measured += _normalized_rank(heights) + 0.6 * _normalized_rank(aspect_h)
        if token_set & _SHORT:
            measured += 0.9 * (1.0 - _normalized_rank(heights)) + 0.7 * _normalized_rank(flatness)
        if token_set & _WIDE:
            measured += 1.2 * _normalized_rank(widths)
        if token_set & _LARGE:
            measured += 1.3 * _normalized_rank(vols)
        if token_set & _SMALL:
            measured += 1.3 * (1.0 - _normalized_rank(vols))
        if token_set & _LONG:
            measured += 1.2 * _normalized_rank(elongation)
        elif token_set & {"stick", "rod", "pen", "bar"}:
            scores += 1.2 * _normalized_rank(elongation)

        # Shape priors alone should not turn a category into a size constraint.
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
        if token_set & _LEFT:
            measured += 1.4 * _normalized_rank(centroids[:, 1])
        if token_set & _RIGHT:
            measured += 1.4 * (1.0 - _normalized_rank(centroids[:, 1]))
        # In "nearest the back", nearest only modifies the explicit direction.
        if token_set & _FRONT or (token_set & _NEAR and token_set.isdisjoint(_DIRECTIONS)):
            dists = np.linalg.norm(centroids[:, :2], axis=1)
            measured += 0.9 * (1.0 - _normalized_rank(centroids[:, 0])) + 0.6 * (
                1.0 - _normalized_rank(dists)
            )
        if token_set & _BACK:
            dists = np.linalg.norm(centroids[:, :2], axis=1)
            measured += 0.9 * _normalized_rank(centroids[:, 0]) + 0.6 * _normalized_rank(dists)
        if token_set & _TOP:
            measured += 1.5 * _normalized_rank(centroids[:, 2])
        if token_set & _BOTTOM:
            measured += 1.5 * (1.0 - _normalized_rank(centroids[:, 2]))
        if token_set & _CENTER:
            mean_xy = centroids[:, :2].mean(axis=0)
            d_mid = np.linalg.norm(centroids[:, :2] - mean_xy, axis=1)
            measured += 1.3 * (1.0 - _normalized_rank(d_mid))

        return _Phrase(_noun_phrase(tokens), scores + measured, min(1.0, float(np.ptp(measured))))

    @staticmethod
    def _split_query(query: str) -> tuple[str | None, list[str]]:
        text = " ".join(query.lower().split())
        between = re.match(r"^(.*?)\bbetween\b(.+?)\band\b(.+)$", text)
        if between:
            return "between", [s.strip() for s in between.groups()]
        for phrase, kind in _RELATION_PATTERNS:
            relation = re.search(rf"\b{phrase}\b", text)
            if relation and relation.end() < len(text):
                return kind, [text[:relation.start()].strip(), text[relation.end():].strip()]
        return None, [text]

    @staticmethod
    def _relation_scores(centroids: np.ndarray, kind: str, anchor: int) -> np.ndarray:
        rel = centroids - centroids[anchor]
        dist = np.linalg.norm(rel, axis=1)
        if kind == "near":
            return 2.0 * np.exp(-dist / 0.18)
        if kind in ("above", "below"):
            height = rel[:, 2] if kind == "above" else -rel[:, 2]
            xy_dist = np.linalg.norm(rel[:, :2], axis=1)
            return 1.8 * np.where(height > 0.01, 1.0, -0.5) + 0.8 * np.exp(-xy_dist / 0.08)
        axis, sign = {
            "left_of": (1, 1), "right_of": (1, -1), "front_of": (0, -1), "behind": (0, 1),
        }[kind]
        return 1.6 * np.where(sign * rel[:, axis] > 0.005, 1.0, -0.5) + 0.6 * np.exp(-dist / 0.25)

    def ground_by_attributes_and_relations(
        self, snapshot: SceneSnapshot, query: str
    ) -> list[tuple[PerceivedObject, float]]:
        """Rank using only perceptual attributes and 3D relations."""
        return self.score_objects(snapshot, query)

    def score_objects(
        self,
        snapshot: SceneSnapshot,
        query: str,
        *,
        rgb_frames: Sequence[CameraFrame] = (),
        wrist_pose: Transform | None = None,
    ) -> list[tuple[PerceivedObject, float]]:
        """Ground each noun phrase independently, then apply the 3D constraint."""
        self._vfm_active = False
        objects = snapshot.objects
        if not objects:
            return []

        kind, phrases = self._split_query(query)
        parts = [self._score_phrase(objects, text) for text in phrases]
        # An omitted subject ("left of the mug") or a bare superlative has no crop noun.
        subjects = [part for part in parts if part.noun]
        if self.enable_vfm and self.vfm_weight and rgb_frames and subjects:
            nouns = [part.noun for part in subjects]
            visual = self._vfm_scores(objects, nouns, rgb_frames, wrist_pose)
            if visual is not None:
                for part, column in zip(subjects, visual.T, strict=True):
                    part.fuse(column, self.vfm_weight, relational=kind is not None)

        scores = parts[0].scores
        if kind:
            centroids = np.array([o.centroid for o in objects], dtype=np.float64)
            anchor = int(np.argmax(parts[1].scores))
            if kind == "between":
                other = int(np.argmax(parts[2].scores))
                if anchor != other:
                    mid = 0.5 * (centroids[anchor] + centroids[other])
                    d_mid = np.linalg.norm(centroids[:, :2] - mid[:2], axis=1)
                    scores += 2.0 * (1.0 - _normalized_rank(d_mid))
                    scores[[anchor, other]] -= 1.5
            else:
                scores += self._relation_scores(centroids, kind, anchor)
                scores[anchor] = scores.min() - 1.0
        return [(objects[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")]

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
