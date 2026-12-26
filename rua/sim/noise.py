"""Physically grounded ToF/stereo RGB-D noise and calibration jitter model.

Pure stdlib + NumPy implementation that corrupts rendered sensor frames to match
real-world depth cameras (e.g., Intel RealSense D435 or noisy ToF sensors):
  1. Range-quadratic axial Gaussian noise: sigma(z) = sigma0 + k * z^2.
  2. Depth-discontinuity flying pixels and edge jitter along high-gradient pixels.
  3. Edge and random missing-return dropout (encoded as 0.0 per CameraFrame spec).
  4. Optional camera extrinsic SE(3) perturbation and RGB photometric jitter.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np

from rua.hal.contract import CameraFrame
from rua.types import rodrigues


def _nonneg_float(name: str, value: float) -> float:
    v = float(value)
    if not math.isfinite(v) or v < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return v


def _prob(name: str, value: float) -> float:
    v = float(value)
    if not math.isfinite(v) or not (0.0 <= v <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return v


@dataclass(frozen=True)
class DepthNoiseConfig:
    """Configuration for realistic RGB-D sensor corruption."""

    sigma0_m: float = 0.0012
    k_quad_inv_m: float = 0.003
    edge_thresh_m: float = 0.02
    flying_pixel_prob: float = 0.20
    flying_pixel_std_m: float = 0.012
    edge_dropout_prob: float = 0.15
    random_dropout_prob: float = 0.005
    min_depth_m: float = 0.10
    max_depth_m: float = 3.5
    extrinsic_pos_std_m: float = 0.0
    extrinsic_rot_std_deg: float = 0.0
    brightness: float = 0.02
    noise_std: float = 1.5
    preset: str = "realsense_d435"

    def __post_init__(self) -> None:
        object.__setattr__(self, "sigma0_m", _nonneg_float("sigma0_m", self.sigma0_m))
        object.__setattr__(
            self, "k_quad_inv_m", _nonneg_float("k_quad_inv_m", self.k_quad_inv_m)
        )
        object.__setattr__(
            self, "edge_thresh_m", _nonneg_float("edge_thresh_m", self.edge_thresh_m)
        )
        object.__setattr__(
            self, "flying_pixel_prob", _prob("flying_pixel_prob", self.flying_pixel_prob)
        )
        object.__setattr__(
            self,
            "flying_pixel_std_m",
            _nonneg_float("flying_pixel_std_m", self.flying_pixel_std_m),
        )
        object.__setattr__(
            self, "edge_dropout_prob", _prob("edge_dropout_prob", self.edge_dropout_prob)
        )
        object.__setattr__(
            self,
            "random_dropout_prob",
            _prob("random_dropout_prob", self.random_dropout_prob),
        )
        min_d = _nonneg_float("min_depth_m", self.min_depth_m)
        max_d = _nonneg_float("max_depth_m", self.max_depth_m)
        if max_d <= min_d:
            raise ValueError("max_depth_m must be strictly greater than min_depth_m")
        object.__setattr__(self, "min_depth_m", min_d)
        object.__setattr__(self, "max_depth_m", max_d)
        object.__setattr__(
            self,
            "extrinsic_pos_std_m",
            _nonneg_float("extrinsic_pos_std_m", self.extrinsic_pos_std_m),
        )
        object.__setattr__(
            self,
            "extrinsic_rot_std_deg",
            _nonneg_float("extrinsic_rot_std_deg", self.extrinsic_rot_std_deg),
        )
        object.__setattr__(
            self, "brightness", _nonneg_float("brightness", self.brightness)
        )
        object.__setattr__(
            self, "noise_std", _nonneg_float("noise_std", self.noise_std)
        )

    @classmethod
    def from_preset(
        cls, preset: str = "realsense_d435", **overrides: Any
    ) -> DepthNoiseConfig:
        """Build a named sensor preset with optional field overrides."""
        presets = {
            "clean": cls(
                sigma0_m=0.0,
                k_quad_inv_m=0.0,
                edge_thresh_m=0.05,
                flying_pixel_prob=0.0,
                flying_pixel_std_m=0.0,
                edge_dropout_prob=0.0,
                random_dropout_prob=0.0,
                min_depth_m=0.01,
                max_depth_m=10.0,
                extrinsic_pos_std_m=0.0,
                extrinsic_rot_std_deg=0.0,
                brightness=0.0,
                noise_std=0.0,
                preset="clean",
            ),
            "realsense_d435": cls(
                sigma0_m=0.0012,
                k_quad_inv_m=0.003,
                edge_thresh_m=0.02,
                flying_pixel_prob=0.20,
                flying_pixel_std_m=0.012,
                edge_dropout_prob=0.15,
                random_dropout_prob=0.005,
                min_depth_m=0.10,
                max_depth_m=3.5,
                extrinsic_pos_std_m=0.0,
                extrinsic_rot_std_deg=0.0,
                brightness=0.02,
                noise_std=1.5,
                preset="realsense_d435",
            ),
            "noisy_tof": cls(
                sigma0_m=0.0030,
                k_quad_inv_m=0.008,
                edge_thresh_m=0.015,
                flying_pixel_prob=0.35,
                flying_pixel_std_m=0.030,
                edge_dropout_prob=0.25,
                random_dropout_prob=0.020,
                min_depth_m=0.15,
                max_depth_m=3.0,
                extrinsic_pos_std_m=0.002,
                extrinsic_rot_std_deg=0.35,
                brightness=0.05,
                noise_std=4.0,
                preset="noisy_tof",
            ),
        }
        if preset not in presets:
            valid = ", ".join(sorted(presets))
            raise ValueError(f"Unknown depth noise preset {preset!r}; expected one of: {valid}")
        base = presets[preset]
        return replace(base, **overrides) if overrides else base


class RealisticDepthNoise:
    """Deterministic ToF/stereo RGB-D noise generator."""

    def __init__(
        self,
        config: DepthNoiseConfig | str = "realsense_d435",
        *,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        if isinstance(config, str):
            self.config = DepthNoiseConfig.from_preset(config)
        elif isinstance(config, DepthNoiseConfig):
            self.config = config
        else:
            raise TypeError(
                f"config must be DepthNoiseConfig or preset name, got {type(config).__name__}"
            )
        self._rng = rng if rng is not None else np.random.default_rng(seed)

    @classmethod
    def from_preset(
        cls,
        preset: str = "realsense_d435",
        *,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        **overrides: Any,
    ) -> RealisticDepthNoise:
        cfg = DepthNoiseConfig.from_preset(preset, **overrides)
        return cls(cfg, seed=seed, rng=rng)

    def reseed(self, seed: int | None) -> None:
        """Reset the internal RNG deterministically (e.g. on HAL.reset(seed=...))."""
        self._rng = np.random.default_rng(seed)

    def apply_depth(
        self,
        depth_m: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Apply realistic depth noise, flying pixels, and dropout to a 2D depth map."""
        arr = np.asarray(depth_m, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"depth_m must be 2D, got shape {arr.shape}")
        cfg = self.config
        gen = self._rng if rng is None else rng

        valid = np.isfinite(arr) & (arr >= cfg.min_depth_m) & (arr <= cfg.max_depth_m)
        z = np.where(valid, arr, 0.0)

        is_noop = (
            cfg.sigma0_m == 0.0
            and cfg.k_quad_inv_m == 0.0
            and cfg.flying_pixel_prob == 0.0
            and cfg.flying_pixel_std_m == 0.0
            and cfg.edge_dropout_prob == 0.0
            and cfg.random_dropout_prob == 0.0
        )
        if is_noop:
            return z.astype(np.float32)

        # 1. Range-quadratic axial Gaussian noise: sigma(z) = sigma0 + k * z^2.
        noisy = z.copy()
        if cfg.sigma0_m > 0.0 or cfg.k_quad_inv_m > 0.0:
            sigma = cfg.sigma0_m + cfg.k_quad_inv_m * (z * z)
            noisy = np.where(valid, z + gen.normal(0.0, 1.0, size=z.shape) * sigma, 0.0)

        # 2. Depth-discontinuity detection via 4-neighborhood gradients among valid pixels.
        h, w = z.shape
        max_grad = np.zeros_like(z)
        min_nbr = z.copy()
        max_nbr = z.copy()

        if h > 1:
            # Vertical neighbors
            both_v = valid[:-1, :] & valid[1:, :]
            diff_v = np.where(both_v, np.abs(z[:-1, :] - z[1:, :]), 0.0)
            np.maximum(max_grad[:-1, :], diff_v, out=max_grad[:-1, :])
            np.maximum(max_grad[1:, :], diff_v, out=max_grad[1:, :])

            min_nbr[:-1, :] = np.where(both_v, np.minimum(min_nbr[:-1, :], z[1:, :]), min_nbr[:-1, :])
            min_nbr[1:, :] = np.where(both_v, np.minimum(min_nbr[1:, :], z[:-1, :]), min_nbr[1:, :])
            max_nbr[:-1, :] = np.where(both_v, np.maximum(max_nbr[:-1, :], z[1:, :]), max_nbr[:-1, :])
            max_nbr[1:, :] = np.where(both_v, np.maximum(max_nbr[1:, :], z[:-1, :]), max_nbr[1:, :])

        if w > 1:
            # Horizontal neighbors
            both_h = valid[:, :-1] & valid[:, 1:]
            diff_h = np.where(both_h, np.abs(z[:, :-1] - z[:, 1:]), 0.0)
            np.maximum(max_grad[:, :-1], diff_h, out=max_grad[:, :-1])
            np.maximum(max_grad[:, 1:], diff_h, out=max_grad[:, 1:])

            min_nbr[:, :-1] = np.where(both_h, np.minimum(min_nbr[:, :-1], z[:, 1:]), min_nbr[:, :-1])
            min_nbr[:, 1:] = np.where(both_h, np.minimum(min_nbr[:, 1:], z[:, :-1]), min_nbr[:, 1:])
            max_nbr[:, :-1] = np.where(both_h, np.maximum(max_nbr[:, :-1], z[:, 1:]), max_nbr[:, :-1])
            max_nbr[:, 1:] = np.where(both_h, np.maximum(max_nbr[:, 1:], z[:, :-1]), max_nbr[:, 1:])

        is_edge = valid & (max_grad > cfg.edge_thresh_m)

        # Flying pixels: blend foreground/background depth along sharp silhouettes + edge jitter.
        if np.any(is_edge):
            if cfg.flying_pixel_prob > 0.0:
                fly_mask = is_edge & (gen.random(z.shape) < cfg.flying_pixel_prob)
                if np.any(fly_mask):
                    alpha = gen.uniform(0.15, 0.85, size=z.shape)
                    blended = alpha * min_nbr + (1.0 - alpha) * max_nbr
                    if cfg.flying_pixel_std_m > 0.0:
                        blended = blended + gen.normal(0.0, cfg.flying_pixel_std_m, size=z.shape)
                    noisy = np.where(fly_mask, blended, noisy)
            if cfg.flying_pixel_std_m > 0.0:
                edge_jitter = gen.normal(0.0, 0.5 * cfg.flying_pixel_std_m, size=z.shape)
                noisy = np.where(is_edge, noisy + edge_jitter, noisy)

        # 3. Missing-return dropout (0.0 encodes missing return in CameraFrame).
        keep = valid.copy()
        if cfg.edge_dropout_prob > 0.0 and np.any(is_edge):
            keep &= ~(is_edge & (gen.random(z.shape) < cfg.edge_dropout_prob))
        if cfg.random_dropout_prob > 0.0:
            keep &= ~(valid & (gen.random(z.shape) < cfg.random_dropout_prob))

        # Clamp non-positive or non-finite samples to 0.0 (missing return).
        out = np.where(keep & np.isfinite(noisy) & (noisy > 0.0), noisy, 0.0)
        return out.astype(np.float32)

    def apply_rgb(
        self,
        rgb: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Apply photometric brightness jitter and additive Gaussian RGB noise."""
        arr = np.asarray(rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"rgb must have shape (H, W, 3), got {arr.shape}")
        cfg = self.config
        if cfg.brightness == 0.0 and cfg.noise_std == 0.0:
            return arr.copy()
        gen = self._rng if rng is None else rng

        work = arr.astype(np.float32)
        if cfg.brightness > 0.0:
            gain = float(np.clip(1.0 + gen.normal(0.0, cfg.brightness), 0.25, 2.0))
            bias = float(gen.normal(0.0, cfg.brightness * 12.0))
            work = work * gain + bias
        if cfg.noise_std > 0.0:
            work = work + gen.normal(0.0, cfg.noise_std, size=work.shape).astype(np.float32)
        return np.clip(np.rint(work), 0.0, 255.0).astype(np.uint8)

    def apply_extrinsics(
        self,
        extrinsics: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Perturb an SE(3) camera extrinsics matrix while preserving exact SO(3) orthogonality."""
        T = np.asarray(extrinsics, dtype=np.float64)
        if T.shape != (4, 4):
            raise ValueError(f"extrinsics must have shape (4, 4), got {T.shape}")
        cfg = self.config
        if cfg.extrinsic_pos_std_m == 0.0 and cfg.extrinsic_rot_std_deg == 0.0:
            return T.copy()
        gen = self._rng if rng is None else rng

        R = T[:3, :3].copy()
        p = T[:3, 3].copy()

        if cfg.extrinsic_rot_std_deg > 0.0:
            rotvec = gen.normal(0.0, math.radians(cfg.extrinsic_rot_std_deg), size=3)
            angle = float(np.linalg.norm(rotvec))
            if angle > 1e-12:
                dR = rodrigues(rotvec / angle, angle)
                R = R @ dR
                # Re-project onto SO(3) via polar SVD so det(R) == +1 to machine precision.
                u, _, vt = np.linalg.svd(R)
                R = u @ vt
                if np.linalg.det(R) < 0.0:
                    u[:, -1] *= -1.0
                    R = u @ vt

        if cfg.extrinsic_pos_std_m > 0.0:
            p = p + gen.normal(0.0, cfg.extrinsic_pos_std_m, size=3)

        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = R
        out[:3, 3] = p
        return out

    def apply_frame(
        self,
        frame: CameraFrame,
        *,
        rng: np.random.Generator | None = None,
    ) -> CameraFrame:
        """Apply RGB, depth, and extrinsic noise to a CameraFrame."""
        gen = self._rng if rng is None else rng
        rgb = self.apply_rgb(frame.rgb, rng=gen) if frame.rgb is not None else None
        depth_m = (
            self.apply_depth(frame.depth_m, rng=gen)
            if frame.depth_m is not None
            else None
        )
        extrinsics = (
            self.apply_extrinsics(frame.extrinsics, rng=gen)
            if frame.extrinsics is not None
            else None
        )
        return CameraFrame(
            name=frame.name,
            rgb=rgb,
            depth_m=depth_m,
            intrinsics=frame.intrinsics,
            extrinsics=extrinsics,
            frame=frame.frame,
            timestamp_ns=frame.timestamp_ns,
        )

    def __call__(
        self,
        frame: CameraFrame,
        *,
        rng: np.random.Generator | None = None,
    ) -> CameraFrame:
        return self.apply_frame(frame, rng=rng)
