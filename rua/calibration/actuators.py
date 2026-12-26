"""Online actuator channel identification, mid-episode rewiring recovery, and screw-axis ID.

Operates strictly on commands, joint/EE sensor deltas, and ``RobotHAL`` — zero simulator privileges.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from rua.hal.contract import RobotHAL
from rua.types import (
    ActuatorMap,
    DisturbanceEvent,
    Transform,
    normalize,
    rodrigues,
    rot_to_rotvec,
)

# Optimal antipodal-separated directions on S^2 for up to 8 channels (distilled from link_identification.py).
_CURATED_S2_CODES = np.array(
    [
        [-0.2070, -0.3086, -0.9284],
        [0.2182, 0.9117, 0.3482],
        [-0.9399, 0.1004, 0.3263],
        [0.0766, 0.8762, -0.4759],
        [-0.8589, -0.3731, -0.3509],
        [0.6286, -0.4042, 0.6644],
        [0.4186, 0.2348, -0.8773],
        [-0.5752, 0.8116, 0.1016],
    ],
    dtype=np.float64,
)


def _linear_sum_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.optimize import linear_sum_assignment

    return linear_sum_assignment(cost)


def _dct_zero_mean_basis(n_probes: int, dim: int) -> np.ndarray:
    """Orthonormal zero-mean basis matrix of shape ``(n_probes, dim)``."""
    t = (np.arange(n_probes, dtype=np.float64)[:, None] + 0.5) * math.pi / n_probes
    ks = np.arange(1, dim + 1, dtype=np.float64)[None, :]
    basis = math.sqrt(2.0 / n_probes) * np.cos(t * ks)
    # Remove any numerical mean residual and re-orthonormalize via QR.
    basis = basis - basis.mean(axis=0, keepdims=True)
    q, _ = np.linalg.qr(basis)
    return q[:, :dim]


def _distinct_line_codes(n_channels: int, dim: int) -> np.ndarray:
    """Return ``(n_channels, dim)`` unit directions with large unoriented angular separation."""
    if dim == 2:
        theta = math.pi * (np.arange(n_channels, dtype=np.float64) + 0.25) / max(1, n_channels)
        return np.column_stack((np.cos(theta), np.sin(theta)))
    if dim == 3 and n_channels <= len(_CURATED_S2_CODES):
        c = _CURATED_S2_CODES[:n_channels].copy()
        return c / np.linalg.norm(c, axis=1, keepdims=True)
    if dim == 3:
        # Upper-hemisphere Golden-angle Fibonacci lattice avoids antipodal collisions.
        idx = np.arange(n_channels, dtype=np.float64)
        z = 0.08 + 0.90 * (idx + 0.5) / n_channels
        r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        phi = idx * math.pi * (3.0 - math.sqrt(5.0))
        c = np.column_stack((r * np.cos(phi), r * np.sin(phi), z))
        return c / np.linalg.norm(c, axis=1, keepdims=True)
    # General dim >= 4: deterministic well-separated cosine harmonics on S^(dim-1).
    idx = np.arange(n_channels, dtype=np.float64)[:, None]
    freqs = np.arange(1, dim + 1, dtype=np.float64)[None, :]
    angles = math.pi * (idx + 0.37) * freqs / max(n_channels + 0.5, dim + 1.0)
    c = np.cos(angles)
    c[:, 0] = np.abs(c[:, 0]) + 0.15  # Keep in one hemisphere to avoid antipodal pairs.
    norms = np.maximum(1e-9, np.linalg.norm(c, axis=1, keepdims=True))
    return c / norms


@dataclass(frozen=True, kw_only=True)
class _ServoMap(ActuatorMap):
    """Per-tick motion per unit target step as a function of command amplitude."""

    response: np.ndarray
    slope: np.ndarray
    bounds: np.ndarray


class OnlineActuatorCalibrator:
    """Zero-mean probe calibrator for 4-DoF Cartesian+jaw and arbitrary N-DoF arms."""

    @staticmethod
    def generate_probes(
        n_channels: int,
        *,
        n_probes: int | None = None,
        amplitude: float = 0.05,
    ) -> np.ndarray:
        """Generate ``(T, n_channels)`` zero-mean excitation probes with distinct unoriented lines."""
        if n_channels < 1:
            raise ValueError("n_channels must be >= 1")
        if amplitude <= 0.0 or not math.isfinite(amplitude):
            raise ValueError("amplitude must be positive and finite")
        if n_probes is None:
            T = 4 if n_channels <= 8 else min(6, max(4, int(math.ceil(math.log2(n_channels + 1))) + 1))
        else:
            T = int(n_probes)
        if T < 3:
            raise ValueError("n_probes must be at least 3")

        if n_channels == 1:
            pat = _dct_zero_mean_basis(T, 1)
        else:
            dim = min(T - 1, 3 if n_channels <= 8 else min(T - 1, 6))
            basis = _dct_zero_mean_basis(T, dim)
            codes = _distinct_line_codes(n_channels, dim)
            pat = basis @ codes.T

        # Enforce exact zero column sum and normalize each column peak to ``amplitude``.
        pat = pat - pat.mean(axis=0, keepdims=True)
        col_peaks = np.max(np.abs(pat), axis=0, keepdims=True)
        col_peaks = np.where(col_peaks > 1e-9, col_peaks, 1.0)
        return (amplitude * pat / col_peaks).astype(np.float64)

    @staticmethod
    def identify_from_responses(
        commands: np.ndarray,
        deltas: np.ndarray,
        *,
        max_lag: int = 2,
    ) -> ActuatorMap:
        """Recover channel permutation, polarity signs, gains, and lag via Hungarian matching.

        Parameters
        ----------
        commands : (T, N) array
            Physical commands sent on each tick.
        deltas : (T, N) array
            Observed logical state increments ``q[t] - q[t-1]`` for each tick.
        max_lag : int
            Maximum integer step delay to evaluate.
        """
        U = np.asarray(commands, dtype=np.float64)
        Y = np.asarray(deltas, dtype=np.float64)
        if U.ndim != 2 or Y.ndim != 2 or U.shape != Y.shape:
            raise ValueError(f"commands {U.shape} and deltas {Y.shape} must have matching 2D shape")
        T, N = U.shape
        if T < 2 or N < 1:
            raise ValueError("need at least 2 probe steps and 1 channel")

        lag_upper = max(0, min(int(max_lag), T - 2))
        best_score = float("inf")
        best_map: ActuatorMap | None = None

        for lag in range(lag_upper + 1):
            U_l = U[: T - lag] if lag > 0 else U
            Y_l = Y[lag:] if lag > 0 else Y

            u_norm = np.linalg.norm(U_l, axis=0)
            y_norm = np.linalg.norm(Y_l, axis=0)
            denom = np.outer(y_norm, u_norm)
            raw_dot = Y_l.T @ U_l  # (N_logical, N_phys)
            corr = np.where(denom > 1e-12, raw_dot / np.maximum(denom, 1e-12), 0.0)

            # Hungarian assignment maximizes total |correlation|.
            logical_idx, phys_idx = _linear_sum_assignment(-np.abs(corr))

            perm = np.zeros(N, dtype=np.int64)
            signs = np.ones(N, dtype=np.float64)
            gains = np.zeros(N, dtype=np.float64)
            Y_pred = np.zeros_like(Y_l)

            for li, pi in zip(logical_idx, phys_idx):
                li_i, pi_i = int(li), int(pi)
                perm[li_i] = pi_i
                u_col = U_l[:, pi_i]
                y_col = Y_l[:, li_i]
                u_sq = float(np.dot(u_col, u_col))
                if u_sq > 1e-12:
                    signed_g = float(np.dot(y_col, u_col)) / u_sq
                else:
                    signed_g = 0.0
                # If a channel starts at a hard mechanical stop (one-sided clamping),
                # the half of probes moving into the stop is attenuated while probes
                # moving away from the stop reveal the true unclamped gain.
                sgn = 1.0 if signed_g >= 0.0 else -1.0
                sig_u = np.abs(u_col) > max(1e-7, 0.20 * float(np.max(np.abs(u_col))))
                pos_dir = sig_u & ((sgn * u_col) > 0.0)
                neg_dir = sig_u & ((sgn * u_col) < 0.0)
                if np.any(pos_dir) and np.any(neg_dir):
                    r_pos = (sgn * y_col[pos_dir]) / u_col[pos_dir]
                    r_neg = (sgn * y_col[neg_dir]) / u_col[neg_dir]
                    med_pos = float(np.median(r_pos))
                    med_neg = float(np.median(r_neg))
                    hi_med = max(med_pos, med_neg)
                    lo_med = min(med_pos, med_neg)
                    if hi_med > 1e-6 and lo_med < 0.70 * hi_med:
                        free_mask = pos_dir if med_pos >= med_neg else neg_dir
                        u_free = u_col[free_mask]
                        y_free = y_col[free_mask]
                        u_free_sq = float(np.dot(u_free, u_free))
                        if u_free_sq > 1e-12:
                            cand_g = float(np.dot(y_free, u_free)) / u_free_sq
                            if cand_g * sgn > 0.0:
                                signed_g = cand_g
                signs[li_i] = 1.0 if signed_g >= 0.0 else -1.0
                gains[li_i] = abs(signed_g)
                Y_pred[:, li_i] = u_col * signed_g

            diff = Y_l - Y_pred
            rms = float(np.sqrt(np.mean(diff * diff)))
            y_rms = float(np.sqrt(np.mean(Y_l * Y_l)))
            norm_res = rms / max(y_rms, 1e-12)
            # Slight tie-breaker preferring smaller lag when residuals are equal.
            score = norm_res + 1e-4 * lag
            if score < best_score:
                best_score = score
                best_map = ActuatorMap(
                    permutation=perm,
                    signs=signs,
                    gains=gains,
                    lag_steps=int(lag),
                    residual=rms,
                    probes_used=int(T),
                )

        assert best_map is not None
        return best_map

    @classmethod
    def identify_from_hal(
        cls,
        hal: RobotHAL,
        probe_amp: float = 0.05,
        *,
        n_probes: int | None = None,
        mode: str | None = None,
        max_lag: int = 2,
    ) -> ActuatorMap:
        """Identify the routing from command ports to encoder channels.

        On joint servos exposing ``arm_joint_indices``, excite only the arm. Other
        channels pass through unchanged and are excluded from fault detection.
        ``probes_used`` counts excitation pulses, excluding settling ticks. For
        absolute commands, apply the identified map to offsets from
        ``joint_position_reference``. Divide logical offsets by ``gains`` before
        calling ``to_physical`` to compensate for the measured gain.
        """
        caps = hal.capabilities
        if mode is None:
            for preferred in ("joint_delta", "ee_delta", "cartesian_delta", "joint_pos"):
                if preferred in caps.action_modes:
                    mode = preferred
                    break
            else:
                mode = caps.action_modes[0]

        is_delta_mode = ("delta" in mode) or ("vel" in mode)
        obs = hal.observe()
        dof = int(caps.dof)
        arm = getattr(hal, "arm_joint_indices", None)
        if mode == "joint_pos" and arm is None:
            arm = np.arange(dof)
        if mode in ("joint_delta", "joint_pos") and arm is not None:
            indices = np.asarray(arm, dtype=np.int64).reshape(-1)
            if not len(indices):
                raise ValueError("arm calibration requires at least one arm joint")
            return cls._identify_servo(
                hal, obs, indices, mode, probe_amp, n_probes, max_lag
            )

        count = n_probes if n_probes is not None else (5 if dof <= 8 else 6)
        probes = cls.generate_probes(dof, n_probes=count, amplitude=probe_amp)

        deltas = np.zeros_like(probes)
        for t in range(len(probes)):
            q_prev = np.asarray(obs.q, dtype=np.float64).copy()
            cmd = probes[t] if is_delta_mode else (q_prev + probes[t])
            obs = hal.step(cmd, mode=mode)
            q_curr = np.asarray(obs.q, dtype=np.float64)
            deltas[t] = q_curr - q_prev

        return cls.identify_from_responses(probes, deltas, max_lag=max_lag)

    @classmethod
    def _identify_servo(
        cls, hal: RobotHAL, obs: Any, arm: np.ndarray, mode: str,
        amplitude: float, n_probes: int | None, max_lag: int,
    ) -> ActuatorMap:
        """Separate routing gain from the transient response to a target step."""
        dof = int(hal.capabilities.dof)
        count = n_probes if n_probes is not None else (5 if len(arm) <= 8 else 6)
        # The first, smaller pulse measures the unsaturated response of all
        # the motors simultaneously. Spread its return over the coded pulses.
        separate_small = count >= 4
        pulses = cls.generate_probes(
            len(arm), n_probes=count - int(separate_small), amplitude=amplitude
        )
        if separate_small:
            small = np.full(len(arm), 0.2 * amplitude)
            pulses = np.vstack([small, pulses - small / (count - 1)])
        # Bound the cumulative excursion as well as each increment. The last
        # pulse returns every command port to its initial target.
        peak = np.maximum(np.abs(pulses).max(0), np.abs(pulses.cumsum(0)).max(0))
        pulses /= np.maximum(1.0, peak / amplitude)
        absolute = mode == "joint_pos"
        hold = np.zeros(dof, dtype=np.float64)
        if absolute:
            hold[:] = obs.q
            reference = getattr(hal, "joint_position_reference", obs.q)
            hold[arm] = np.asarray(reference)[arm]

        hz = float(obs.control_hz)
        wait_ticks = max(1, 1 + max_lag, math.ceil(0.65 * hz))
        increments = np.zeros((count, wait_ticks, len(arm)))
        q = np.asarray(obs.q)[arm].copy()
        # First let any command in flight at the time of a fault settle.
        for i in range(-1, count):
            action = hold.copy()
            if i >= 0:
                action[arm] += pulses[i]
                if absolute:
                    hold[:] = action
            for k in range(wait_ticks):
                obs = hal.step(action if k == 0 else hold, mode=mode)
                current = np.asarray(obs.q)[arm]
                delta = current - q
                q = current.copy()
                if i >= 0:
                    increments[i, k] = delta
                speed = max(hz * np.max(np.abs(delta)), np.max(np.abs(np.asarray(obs.dq)[arm])))
                if k >= max_lag and speed < 0.08 * amplitude:
                    break

        # Each row now measures the total displacement from a single pulse.
        fitted = cls.identify_from_responses(pulses, increments.sum(1), max_lag=0)
        perm = np.arange(dof)
        signs = np.ones(dof)
        gains = np.ones(dof)
        perm[arm] = arm[fitted.permutation]
        signs[arm] = fitted.signs
        gains[arm] = fitted.gains
        # Motor limits delay large steps more than small ones. Interpolate
        # between the measured small step and the least-squares response
        # over the coded pulses, whose representative amplitude is weighted
        # by their squared command magnitude.
        aligned = pulses[:, fitted.permutation] * fitted.signs
        power = (aligned**2).sum(0)
        response = np.zeros((wait_ticks, dof))
        slope = np.zeros_like(response)
        bounds = np.zeros((2, dof))
        bounds[1, arm] = (np.abs(aligned)**3).sum(0) / power
        response[:, arm] = np.einsum("ij,ikj->kj", aligned, increments) / power
        if separate_small:
            bounds[0, arm] = np.abs(aligned[0])
            low_response = increments[0] / aligned[0]
            slope[:, arm] = (response[:, arm] - low_response) / (bounds[1, arm] - bounds[0, arm])
            response[:, arm] -= slope[:, arm] * bounds[1, arm]
        return _ServoMap(
            permutation=perm, signs=signs, gains=gains, lag_steps=0,
            residual=fitted.residual, probes_used=count, response=response, slope=slope, bounds=bounds,
        )


class OnlineWiringWatcher:
    """Tick-by-tick monitor detecting mid-episode rewiring, sign inversion, or gain drop."""

    def __init__(
        self,
        actuator_map: ActuatorMap,
        *,
        error_threshold: float = 0.35,
        gain_drop_ratio: float = 0.58,
        min_cmd_norm: float = 1e-3,
        streak_required: int = 2,
        probe_amp: float = 0.05,
        reid_probes: int = 4,
    ) -> None:
        self.actuator_map = actuator_map
        self.error_threshold = float(error_threshold)
        self.gain_drop_ratio = float(gain_drop_ratio)
        self.min_cmd_norm = float(min_cmd_norm)
        self.streak_required = int(max(1, streak_required))
        self.probe_amp = float(probe_amp)
        self.reid_probes = int(max(3, reid_probes))
        self.reset()
        self._step = 0
        self.events: list[dict[str, Any]] = []

    def reset(self, actuator_map: ActuatorMap | None = None) -> None:
        if actuator_map is not None:
            self.actuator_map = actuator_map
        history = self.actuator_map.lag_steps + 1
        if isinstance(self.actuator_map, _ServoMap):
            history = len(self.actuator_map.response)
        self._cmd_buffer: deque[np.ndarray] = deque(maxlen=max(1, history))
        self._motion: deque[tuple[np.ndarray, np.ndarray, float]] = deque(maxlen=2)
        self._gain_streak = 0
        self._err_streak = 0

    def check(
        self,
        cmd: np.ndarray,
        dq_obs: np.ndarray,
        *,
        is_physical: bool = False,
        step: int | None = None,
        timestamp_ns: int = 0,
    ) -> DisturbanceEvent | None:
        """Compare expected vs observed state delta on one tick.

        Use target increments for ``cmd`` (difference consecutive absolute targets)
        and encoder increments ``q[t] - q[t-1]`` for ``dq_obs``, in joint units per
        tick. Pass ``is_physical=True`` if ``cmd`` is in raw command-port order.
        """
        self._step = self._step + 1 if step is None else int(step)
        u_arr = np.asarray(cmd, dtype=np.float64).reshape(-1)
        y_obs = np.asarray(dq_obs, dtype=np.float64).reshape(-1)
        u_logical = self.actuator_map.to_logical(u_arr) if is_physical else u_arr

        self._cmd_buffer.append(u_logical.copy())
        if len(self._cmd_buffer) <= self.actuator_map.lag_steps:
            return None
        mapping = self.actuator_map
        scale = 0.0
        if isinstance(mapping, _ServoMap):
            commands = np.asarray(self._cmd_buffer)[::-1]
            size = np.clip(np.abs(commands), *mapping.bounds)
            count = len(commands)
            weights = mapping.response[:count] + mapping.slope[:count] * size
            dq_pred = np.einsum("ij,ij->j", weights, commands)
            arm = mapping.bounds[1] > 0.0
            y_obs = np.where(arm, y_obs, 0.0)
            # Near a reversal a torque-limited motor can finish its motion
            # one tick late. Compare travel over both ticks, normalized by
            # total motion so near-cancelling commands do not inflate error.
            target = u_logical[arm] * mapping.gains[arm]
            distance = max(np.linalg.norm(v) for v in (target, dq_pred, y_obs))
            self._motion.append((dq_pred, y_obs, distance))
            dq_pred, y_obs, scale = (sum(values) for values in zip(*self._motion))
        else:
            dq_pred = self._cmd_buffer[0] * mapping.gains
        pred_norm = float(np.linalg.norm(dq_pred))
        if pred_norm < self.min_cmd_norm:
            self._gain_streak = 0
            self._err_streak = 0
            return None

        obs_norm = float(np.linalg.norm(y_obs))
        err_vec = y_obs - dq_pred
        rel_err = float(np.linalg.norm(err_vec) / max(pred_norm, scale))
        if isinstance(mapping, _ServoMap) and rel_err <= self.error_threshold:
            self._gain_streak = self._err_streak = 0
            return None
        ratio = obs_norm / pred_norm
        cos_sim = (
            float(np.dot(y_obs, dq_pred)) / (obs_norm * pred_norm)
            if obs_norm > 1e-12
            else 0.0
        )

        # Also check per-channel anomalies so single-channel faults on high-DoF arms trigger reliably.
        active = np.abs(dq_pred) > max(self.min_cmd_norm * 0.25, 0.20 * float(np.max(np.abs(dq_pred))))
        ch_flipped = bool(
            np.any(active & ((y_obs * dq_pred) < -0.15 * (dq_pred * dq_pred)))
        )
        ch_gain_drop = bool(
            np.any(
                active
                & ((y_obs * dq_pred) >= 0.0)
                & (np.abs(y_obs) < self.gain_drop_ratio * np.abs(dq_pred))
            )
        )
        inactive = np.abs(dq_pred) <= 0.05 * float(np.max(np.abs(dq_pred)))
        spurious_channel = bool(
            np.any(inactive & (np.abs(y_obs) > 0.25 * float(np.max(np.abs(dq_pred)))))
        )

        fault: str | None = None
        severity = 0.0

        # A single small channel may reverse transiently under coupled servo
        # dynamics. Require persistence unless the whole response is anomalous.
        channel_fault = ch_flipped or spurious_channel
        if obs_norm > 0.15 * pred_norm and (
            cos_sim < 0.35 or rel_err > max(0.80, self.error_threshold * 2.0)
            or (not isinstance(mapping, _ServoMap) and channel_fault)
        ):
            if ch_flipped and not spurious_channel:
                # Check whether magnitudes match the same channel indices (sign inversion vs permutation).
                mag_diff = float(np.linalg.norm(np.abs(y_obs) - np.abs(dq_pred))) / pred_norm
                fault = "sign_inversion" if mag_diff < 0.30 else "rewiring"
            else:
                fault = "rewiring"
            severity = float(min(1.0, max(rel_err, 0.5 * (1.0 - cos_sim))))
            self._gain_streak = 0
            self._err_streak = 0
        # 2. Gain drop (global or per-channel).
        elif (cos_sim > 0.75 and ratio < self.gain_drop_ratio) or (
            ch_gain_drop and rel_err > self.error_threshold
        ):
            self._gain_streak += 1
            if self._gain_streak >= self.streak_required or ratio < 0.35:
                fault = "gain_drop"
                severity = float(min(1.0, max(rel_err, 1.0 - ratio)))
                self._gain_streak = 0
        # 3. A motor catching up after saturation may move farther than
        # predicted in the correct direction. Only reduced travel supports
        # a gain drop when all channels agree on the direction.
        elif channel_fault or (
            rel_err > self.error_threshold and (cos_sim < 0.70 or ratio < 1.0)
        ):
            self._err_streak += 1
            if self._err_streak >= self.streak_required:
                fault = "rewiring" if channel_fault or cos_sim < 0.70 else "gain_drop"
                severity = float(min(1.0, rel_err))
                self._err_streak = 0
        else:
            self._gain_streak = 0
            self._err_streak = 0

        if fault is None:
            return None

        detail = {
            "fault": fault,
            "rel_err": rel_err,
            "cosine": cos_sim,
            "gain_ratio": ratio,
        }
        self.events.append({"step": self._step, **detail})
        return DisturbanceEvent(
            kind="motor_fault",
            severity=severity,
            step=self._step,
            timestamp_ns=int(timestamp_ns),
            detail=detail,
        )

    def reidentify(
        self,
        hal: RobotHAL,
        *,
        probe_amp: float | None = None,
        n_probes: int | None = None,
        mode: str | None = None,
        max_lag: int = 1,
    ) -> ActuatorMap:
        """Repeat identification on the live HAL and reset the response history."""
        amp = self.probe_amp if probe_amp is None else float(probe_amp)
        count = self.reid_probes if n_probes is None else int(n_probes)
        new_map = OnlineActuatorCalibrator.identify_from_hal(
            hal,
            probe_amp=amp,
            n_probes=count,
            mode=mode,
            max_lag=max_lag,
        )
        self.reset(new_map)
        self.events.append(
            {
                "step": self._step,
                "action": "reidentified",
                "permutation": new_map.permutation.tolist(),
                "signs": new_map.signs.tolist(),
                "gains": new_map.gains.tolist(),
                "residual": new_map.residual,
            }
        )
        return new_map


@dataclass(frozen=True)
class ScrewChain:
    """Identified serial revolute arm expressed as Product-of-Exponentials screw axes & pivots."""

    q0: np.ndarray  # (dof,) reference configuration
    p0: np.ndarray  # (3,) reference EE position
    R0: np.ndarray  # (3, 3) reference EE rotation
    axes: np.ndarray  # (dof, 3) unit revolute axes in world frame at q0
    pivots: np.ndarray  # (dof, 3) pivot points relative to p0 (point on axis nearest p0)
    position_residual_m: float
    angle_residual_rad: float
    condition: float = 1.0

    @property
    def dof(self) -> int:
        return len(self.q0)

    def forward(self, q: np.ndarray) -> Transform:
        """Predict world EE ``Transform`` at joint angles ``q`` via PoE."""
        dq = np.asarray(q, dtype=np.float64).reshape(self.dof) - self.q0
        p = np.zeros(3, dtype=np.float64)
        R = np.eye(3, dtype=np.float64)
        for j in range(self.dof - 1, -1, -1):
            Rj = rodrigues(self.axes[j], float(dq[j]))
            p = self.pivots[j] + Rj @ (p - self.pivots[j])
            R = Rj @ R
        return Transform(self.p0 + p, R @ self.R0)

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Exact ``(6, dof)`` analytical world-frame geometric Jacobian at ``q``."""
        dq = np.asarray(q, dtype=np.float64).reshape(self.dof) - self.q0
        T_ee = self.forward(q)
        p_rel = T_ee.p - self.p0
        mat = np.eye(3, dtype=np.float64)
        shift = np.zeros(3, dtype=np.float64)
        J = np.zeros((6, self.dof), dtype=np.float64)
        for i in range(self.dof):
            wi = mat @ self.axes[i]
            pi = mat @ self.pivots[i] + shift
            J[:3, i] = np.cross(wi, p_rel - pi)
            J[3:, i] = wi
            Ri = rodrigues(self.axes[i], float(dq[i]))
            origin_i = self.pivots[i] - Ri @ self.pivots[i]
            shift = shift + mat @ origin_i
            mat = mat @ Ri
        return J


class ScrewAxisIdentifier:
    """Estimate serial revolute screw axes and pivots directly from observed motions (no URDF/CAD)."""

    @staticmethod
    def _batch_forward(
        dq: np.ndarray, axes: np.ndarray, pivots: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        K, m = dq.shape
        p = np.zeros((K, 3), dtype=np.float64)
        R = np.broadcast_to(np.eye(3, dtype=np.float64), (K, 3, 3)).copy()
        for j in range(m - 1, -1, -1):
            ax = axes[j]
            pv = pivots[j]
            for k in range(K):
                Rj = rodrigues(ax, float(dq[k, j]))
                p[k] = pv + Rj @ (p[k] - pv)
                R[k] = Rj @ R[k]
        return p, R

    @classmethod
    def fit_from_ee_poses(
        cls,
        q_samples: np.ndarray,
        ee_poses: Sequence[Transform],
        *,
        refine: bool = True,
    ) -> ScrewChain:
        """Recover revolute screw axes & pivots from encoder angles and observed EE poses."""
        q = np.asarray(q_samples, dtype=np.float64)
        if q.ndim != 2 or len(q) != len(ee_poses):
            raise ValueError("q_samples must be (K, dof) matching len(ee_poses)")
        K, dof = q.shape
        if K < dof + 1:
            raise ValueError(f"need at least dof+1 ({dof + 1}) poses to fit screw axes, got {K}")

        q0 = q[0].copy()
        p0 = ee_poses[0].p.copy()
        R0 = ee_poses[0].R.copy()
        dq = q[1:] - q0
        dp = np.stack([pose.p - p0 for pose in ee_poses[1:]], axis=0)
        dR_obs = np.stack([pose.R @ R0.T for pose in ee_poses[1:]], axis=0)
        drot = np.stack([rot_to_rotvec(Rm) for Rm in dR_obs], axis=0)

        inv_dq = np.linalg.pinv(dq)
        cond = float(np.linalg.cond(dq))
        axis_est = inv_dq @ drot
        v_est = inv_dq @ dp

        axes = np.zeros((dof, 3), dtype=np.float64)
        pivots = np.zeros((dof, 3), dtype=np.float64)
        linear_res = np.zeros_like(dp)
        angular_res = np.zeros_like(drot)

        for it in range(10):
            for j in range(dof):
                axes[j] = normalize(axis_est[j])
            pivots = np.cross(axes, v_est)
            pred_p, pred_R = cls._batch_forward(dq, axes, pivots)
            linear_res = dp - pred_p
            angular_res = np.stack(
                [rot_to_rotvec(dR_obs[k] @ pred_R[k].T) for k in range(len(dq))],
                axis=0,
            )
            if it < 9:
                axis_est = axes + inv_dq @ angular_res
                v_est = v_est + inv_dq @ linear_res

        pos_rms = float(np.sqrt(np.mean(linear_res * linear_res)))
        ang_rms = float(np.sqrt(np.mean(angular_res * angular_res)))

        # Optional nonlinear polish for large joint excursions.
        if refine and (pos_rms > 1e-5 or ang_rms > 1e-4):
            try:
                from scipy.optimize import least_squares

                x0 = np.concatenate((axes.ravel(), pivots.ravel()))

                def _res(x: np.ndarray) -> np.ndarray:
                    a = x[: 3 * dof].reshape(dof, 3)
                    a = a / np.maximum(1e-9, np.linalg.norm(a, axis=1, keepdims=True))
                    pv = x[3 * dof :].reshape(dof, 3)
                    pp, pR = cls._batch_forward(dq, a, pv)
                    ep = (dp - pp).ravel()
                    er = np.concatenate(
                        [rot_to_rotvec(dR_obs[k] @ pR[k].T) for k in range(len(dq))]
                    )
                    return np.concatenate((ep, 0.5 * er))

                sol = least_squares(_res, x0, max_nfev=60, ftol=1e-10, xtol=1e-10)
                a_opt = sol.x[: 3 * dof].reshape(dof, 3)
                a_opt = a_opt / np.maximum(1e-9, np.linalg.norm(a_opt, axis=1, keepdims=True))
                pv_opt = sol.x[3 * dof :].reshape(dof, 3)
                # Project each pivot orthogonal to its axis (point nearest p0).
                pv_opt = pv_opt - np.sum(pv_opt * a_opt, axis=1, keepdims=True) * a_opt
                pp, pR = cls._batch_forward(dq, a_opt, pv_opt)
                new_pos = float(np.sqrt(np.mean((dp - pp) ** 2)))
                new_ang = float(
                    np.sqrt(
                        np.mean(
                            [
                                np.sum(rot_to_rotvec(dR_obs[k] @ pR[k].T) ** 2) / 3.0
                                for k in range(len(dq))
                            ]
                        )
                    )
                )
                if new_pos + 0.5 * new_ang < pos_rms + 0.5 * ang_rms:
                    axes, pivots, pos_rms, ang_rms = a_opt, pv_opt, new_pos, new_ang
            except Exception:
                pass

        return ScrewChain(
            q0=q0,
            p0=p0,
            R0=R0,
            axes=axes,
            pivots=pivots,
            position_residual_m=pos_rms,
            angle_residual_rad=ang_rms,
            condition=cond,
        )

    @classmethod
    def fit_from_link_markers(
        cls,
        q_samples: np.ndarray,
        parent_poses: np.ndarray,
        child_poses: np.ndarray,
        ee_poses: Sequence[Transform] | None = None,
    ) -> ScrewChain:
        """Recover exact revolute axes & pivots from parent/child link pose matrices.

        Distilled from ``link_identification.MeasuredChain``: works even with ``K < dof``.
        ``parent_poses`` and ``child_poses`` have shape ``(K, dof, 4, 4)``.
        """
        q = np.asarray(q_samples, dtype=np.float64)
        P = np.asarray(parent_poses, dtype=np.float64)
        C = np.asarray(child_poses, dtype=np.float64)
        K, dof = q.shape
        if P.shape != (K, dof, 4, 4) or C.shape != (K, dof, 4, 4):
            raise ValueError("parent_poses and child_poses must have shape (K, dof, 4, 4)")
        if K < 2:
            raise ValueError("need at least 2 samples to fit from link markers")

        q0 = q[0].copy()
        if ee_poses is not None:
            p0 = ee_poses[0].p.copy()
            R0 = ee_poses[0].R.copy()
        else:
            p0 = C[0, -1, :3, 3].copy()
            R0 = C[0, -1, :3, :3].copy()

        theta = q[1:] - q0
        if np.any(np.linalg.norm(theta, axis=0) < 1e-4):
            raise ValueError("every joint must move during calibration samples")

        # Express moving child link in initial parent frame: P0 @ inv(P_t) @ C_t @ inv(C0).
        axes = np.zeros((dof, 3), dtype=np.float64)
        pivots = np.zeros((dof, 3), dtype=np.float64)
        max_cond = 1.0

        for j in range(dof):
            P0 = P[0, j]
            C0_inv = np.linalg.inv(C[0, j])
            rotvecs = np.zeros((K - 1, 3), dtype=np.float64)
            rels = np.zeros((K - 1, 4, 4), dtype=np.float64)
            for t in range(1, K):
                rel = P0 @ np.linalg.inv(P[t, j]) @ C[t, j] @ C0_inv
                rels[t - 1] = rel
                rotvecs[t - 1] = rot_to_rotvec(rel[:3, :3])
            ax = normalize(np.sum(rotvecs * theta[:, j : j + 1], axis=0))
            axes[j] = ax
            # Solve (I - R_t) @ (p0 + pivot) = t_t with pivot . ax = 0.
            A_mat = np.outer(ax, ax)
            b_vec = np.zeros(3, dtype=np.float64)
            for t in range(K - 1):
                coeff = np.eye(3) - rels[t, :3, :3]
                shift = rels[t, :3, 3] - coeff @ p0
                A_mat += coeff.T @ coeff
                b_vec += coeff.T @ shift
            pivots[j] = np.linalg.solve(A_mat, b_vec)
            max_cond = max(max_cond, float(np.linalg.cond(A_mat)))

        chain = ScrewChain(
            q0=q0,
            p0=p0,
            R0=R0,
            axes=axes,
            pivots=pivots,
            position_residual_m=0.0,
            angle_residual_rad=0.0,
            condition=max_cond,
        )
        # Evaluate residuals if ee_poses provided.
        pos_errs: list[float] = []
        ang_errs: list[float] = []
        if ee_poses is not None:
            for t in range(1, K):
                pred = chain.forward(q[t])
                pos_errs.append(float(np.mean((ee_poses[t].p - pred.p) ** 2)))
                rv = rot_to_rotvec(ee_poses[t].R @ pred.R.T)
                ang_errs.append(float(np.mean(rv * rv)))
        return ScrewChain(
            q0=q0,
            p0=p0,
            R0=R0,
            axes=axes,
            pivots=pivots,
            position_residual_m=float(math.sqrt(np.mean(pos_errs))) if pos_errs else 0.0,
            angle_residual_rad=float(math.sqrt(np.mean(ang_errs))) if ang_errs else 0.0,
            condition=max_cond,
        )
