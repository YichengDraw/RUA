"""Unit tests for zero-hardcoding morphology, kinematics, actuator ID, and camera self-calibration."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rua.calibration import (
    OnlineActuatorCalibrator,
    OnlineWiringWatcher,
    ScrewAxisIdentifier,
    SelfCalibCamera,
)
from rua.hal.contract import RobotCapabilities, RobotObservation
from rua.morphology import (
    KinematicChain,
    MorphologyAnalyzer,
    classify_hand_topology,
    robot_self_mask,
)
from rua.types import Transform, normalize, rodrigues, rot_to_rotvec


# ---------------------------------------------------------------------------
# Synthetic URDF builders with completely obfuscated link & joint identifiers
# ---------------------------------------------------------------------------


def _build_6dof_parallel_jaw_urdf() -> str:
    """6-DoF articulated arm + 2-finger prismatic parallel jaw, zero semantic names."""
    return """
<robot name="synth_r6">
  <link name="n_00">
    <collision><origin xyz="0 0 0.05"/><geometry><cylinder radius="0.06" length="0.10"/></geometry></collision>
  </link>
  <link name="n_01">
    <collision><origin xyz="0 0 0.08"/><geometry><cylinder radius="0.048" length="0.16"/></geometry></collision>
  </link>
  <link name="n_02">
    <collision><origin xyz="0 0 0.16"/><geometry><cylinder radius="0.042" length="0.32"/></geometry></collision>
  </link>
  <link name="n_03">
    <collision><origin xyz="0 0 0.14"/><geometry><cylinder radius="0.036" length="0.28"/></geometry></collision>
  </link>
  <link name="n_04">
    <collision><origin xyz="0 0 0.05"/><geometry><cylinder radius="0.032" length="0.10"/></geometry></collision>
  </link>
  <link name="n_05">
    <collision><origin xyz="0 0 0.04"/><geometry><cylinder radius="0.028" length="0.08"/></geometry></collision>
  </link>
  <link name="n_06">
    <collision><origin xyz="0 0 0.02"/><geometry><box size="0.06 0.10 0.04"/></geometry></collision>
  </link>
  <link name="p_a">
    <collision><origin xyz="0 0 0.04"/><geometry><box size="0.02 0.012 0.07"/></geometry></collision>
  </link>
  <link name="p_b">
    <collision><origin xyz="0 0 0.04"/><geometry><box size="0.02 0.012 0.07"/></geometry></collision>
  </link>

  <joint name="q_a1" type="revolute">
    <parent link="n_00"/><child link="n_01"/>
    <origin xyz="0 0 0.10" rpy="0 0 0"/>
    <axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8" velocity="2.5"/>
  </joint>
  <joint name="q_b2" type="revolute">
    <parent link="n_01"/><child link="n_02"/>
    <origin xyz="0 0 0.16" rpy="0 0 0"/>
    <axis xyz="0 1 0"/><limit lower="-1.9" upper="1.9" velocity="2.5"/>
  </joint>
  <joint name="q_c3" type="revolute">
    <parent link="n_02"/><child link="n_03"/>
    <origin xyz="0 0 0.32" rpy="0 0 0"/>
    <axis xyz="0 1 0"/><limit lower="-2.3" upper="2.3" velocity="2.5"/>
  </joint>
  <joint name="q_d4" type="revolute">
    <parent link="n_03"/><child link="n_04"/>
    <origin xyz="0 0 0.28" rpy="0 0 0"/>
    <axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8" velocity="3.0"/>
  </joint>
  <joint name="q_e5" type="revolute">
    <parent link="n_04"/><child link="n_05"/>
    <origin xyz="0 0 0.10" rpy="0 0 0"/>
    <axis xyz="0 1 0"/><limit lower="-2.1" upper="2.1" velocity="3.0"/>
  </joint>
  <joint name="q_f6" type="revolute">
    <parent link="n_05"/><child link="n_06"/>
    <origin xyz="0 0 0.08" rpy="0 0 0"/>
    <axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8" velocity="3.0"/>
  </joint>

  <joint name="m_x1" type="prismatic">
    <parent link="n_06"/><child link="p_a"/>
    <origin xyz="0 -0.006 0.04" rpy="0 0 0"/>
    <axis xyz="0 -1 0"/><limit lower="0.0" upper="0.04" velocity="0.2"/>
  </joint>
  <joint name="m_x2" type="prismatic">
    <parent link="n_06"/><child link="p_b"/>
    <origin xyz="0 0.006 0.04" rpy="0 0 0"/>
    <axis xyz="0 1 0"/><limit lower="0.0" upper="0.04" velocity="0.2"/>
  </joint>
</robot>
"""


def _build_6dof_hinge_jaw_urdf() -> str:
    """6-DoF arm + 2-finger revolute hinge jaw, obfuscated names."""
    return """
<robot name="synth_hinge">
  <link name="k0"><collision><origin xyz="0 0 0.05"/><geometry><cylinder radius="0.05" length="0.10"/></geometry></collision></link>
  <link name="k1"><collision><origin xyz="0 0 0.10"/><geometry><cylinder radius="0.04" length="0.20"/></geometry></collision></link>
  <link name="k2"><collision><origin xyz="0 0 0.15"/><geometry><cylinder radius="0.035" length="0.30"/></geometry></collision></link>
  <link name="k3"><collision><origin xyz="0 0 0.12"/><geometry><cylinder radius="0.03" length="0.24"/></geometry></collision></link>
  <link name="k4"><collision><origin xyz="0 0 0.04"/><geometry><cylinder radius="0.025" length="0.08"/></geometry></collision></link>
  <link name="k5"><collision><origin xyz="0 0 0.04"/><geometry><cylinder radius="0.025" length="0.08"/></geometry></collision></link>
  <link name="k6"><collision><origin xyz="0 0 0.02"/><geometry><box size="0.05 0.06 0.04"/></geometry></collision></link>
  <link name="c_left"><collision><origin xyz="0 0 0.045"/><geometry><box size="0.018 0.012 0.09"/></geometry></collision></link>
  <link name="c_right"><collision><origin xyz="0 0 0.045"/><geometry><box size="0.018 0.012 0.09"/></geometry></collision></link>

  <joint name="z1" type="revolute"><parent link="k0"/><child link="k1"/><origin xyz="0 0 0.10"/><axis xyz="0 0 1"/><limit lower="-2.5" upper="2.5"/></joint>
  <joint name="z2" type="revolute"><parent link="k1"/><child link="k2"/><origin xyz="0 0 0.20"/><axis xyz="0 1 0"/><limit lower="-1.8" upper="1.8"/></joint>
  <joint name="z3" type="revolute"><parent link="k2"/><child link="k3"/><origin xyz="0 0 0.30"/><axis xyz="0 1 0"/><limit lower="-2.2" upper="2.2"/></joint>
  <joint name="z4" type="revolute"><parent link="k3"/><child link="k4"/><origin xyz="0 0 0.24"/><axis xyz="0 0 1"/><limit lower="-2.5" upper="2.5"/></joint>
  <joint name="z5" type="revolute"><parent link="k4"/><child link="k5"/><origin xyz="0 0 0.08"/><axis xyz="0 1 0"/><limit lower="-2.0" upper="2.0"/></joint>
  <joint name="z6" type="revolute"><parent link="k5"/><child link="k6"/><origin xyz="0 0 0.08"/><axis xyz="0 0 1"/><limit lower="-2.5" upper="2.5"/></joint>

  <joint name="h_a" type="revolute">
    <parent link="k6"/><child link="c_left"/>
    <origin xyz="0 -0.025 0.04" rpy="0 0 0"/>
    <axis xyz="1 0 0"/><limit lower="-0.10" upper="0.45"/>
  </joint>
  <joint name="h_b" type="revolute">
    <parent link="k6"/><child link="c_right"/>
    <origin xyz="0 0.025 0.04" rpy="0 0 0"/>
    <axis xyz="-1 0 0"/><limit lower="-0.10" upper="0.45"/>
  </joint>
</robot>
"""


def _build_7dof_three_finger_urdf() -> str:
    """7-DoF redundant arm + 3-finger hand (2 paired fingers opposing 1 isolated thumb).

    All link and joint names are randomized tokens to prove zero name hardcoding.
    """
    return """
<robot name="x99_arm">
  <link name="l_aa"><collision><origin xyz="0 0 0.06"/><geometry><cylinder radius="0.06" length="0.12"/></geometry></collision></link>
  <link name="l_bb"><collision><origin xyz="0 0 0.08"/><geometry><cylinder radius="0.05" length="0.16"/></geometry></collision></link>
  <link name="l_cc"><collision><origin xyz="0 0 0.14"/><geometry><cylinder radius="0.045" length="0.28"/></geometry></collision></link>
  <link name="l_dd"><collision><origin xyz="0 0 0.10"/><geometry><cylinder radius="0.04" length="0.20"/></geometry></collision></link>
  <link name="l_ee"><collision><origin xyz="0 0 0.14"/><geometry><cylinder radius="0.036" length="0.28"/></geometry></collision></link>
  <link name="l_ff"><collision><origin xyz="0 0 0.06"/><geometry><cylinder radius="0.03" length="0.12"/></geometry></collision></link>
  <link name="l_gg"><collision><origin xyz="0 0 0.04"/><geometry><cylinder radius="0.028" length="0.08"/></geometry></collision></link>
  <link name="l_hh"><collision><origin xyz="0 0 0.02"/><geometry><cylinder radius="0.048" length="0.04"/></geometry></collision></link>

  <!-- Digit 0: paired finger A at x=-0.022, y=-0.035 -->
  <link name="d0_p"><collision><origin xyz="0 0 0.025"/><geometry><capsule radius="0.008" length="0.04"/></geometry></collision></link>
  <link name="d0_d"><collision><origin xyz="0 0 0.022"/><geometry><capsule radius="0.008" length="0.035"/></geometry></collision></link>
  <!-- Digit 1: isolated thumb at x=0.0, y=+0.045 -->
  <link name="d1_p"><collision><origin xyz="0 0 0.025"/><geometry><capsule radius="0.009" length="0.04"/></geometry></collision></link>
  <link name="d1_d"><collision><origin xyz="0 0 0.022"/><geometry><capsule radius="0.009" length="0.035"/></geometry></collision></link>
  <!-- Digit 2: paired finger B at x=+0.022, y=-0.035 -->
  <link name="d2_p"><collision><origin xyz="0 0 0.025"/><geometry><capsule radius="0.008" length="0.04"/></geometry></collision></link>
  <link name="d2_d"><collision><origin xyz="0 0 0.022"/><geometry><capsule radius="0.008" length="0.035"/></geometry></collision></link>

  <joint name="u_0" type="revolute"><parent link="l_aa"/><child link="l_bb"/><origin xyz="0 0 0.12"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8"/></joint>
  <joint name="u_1" type="revolute"><parent link="l_bb"/><child link="l_cc"/><origin xyz="0 0 0.16"/><axis xyz="0 1 0"/><limit lower="-1.7" upper="1.7"/></joint>
  <joint name="u_2" type="revolute"><parent link="l_cc"/><child link="l_dd"/><origin xyz="0 0 0.28"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8"/></joint>
  <joint name="u_3" type="revolute"><parent link="l_dd"/><child link="l_ee"/><origin xyz="0 0 0.20"/><axis xyz="0 1 0"/><limit lower="-2.2" upper="2.2"/></joint>
  <joint name="u_4" type="revolute"><parent link="l_ee"/><child link="l_ff"/><origin xyz="0 0 0.28"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8"/></joint>
  <joint name="u_5" type="revolute"><parent link="l_ff"/><child link="l_gg"/><origin xyz="0 0 0.12"/><axis xyz="0 1 0"/><limit lower="-2.0" upper="2.0"/></joint>
  <joint name="u_6" type="revolute"><parent link="l_gg"/><child link="l_hh"/><origin xyz="0 0 0.08"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8"/></joint>

  <!-- Digit 0 curls toward +y when closing (from open=-0.25 to closed=+0.45 around -x) -->
  <joint name="v_0a" type="revolute"><parent link="l_hh"/><child link="d0_p"/><origin xyz="-0.022 -0.035 0.04"/><axis xyz="-1 0 0"/><limit lower="-0.25" upper="0.45"/></joint>
  <joint name="v_0b" type="revolute"><parent link="d0_p"/><child link="d0_d"/><origin xyz="0 0 0.05"/><axis xyz="-1 0 0"/><limit lower="-0.15" upper="0.35"/></joint>
  <!-- Digit 1 (thumb) curls toward -y when closing (around +x) -->
  <joint name="v_1a" type="revolute"><parent link="l_hh"/><child link="d1_p"/><origin xyz="0.0 0.045 0.04"/><axis xyz="1 0 0"/><limit lower="-0.25" upper="0.45"/></joint>
  <joint name="v_1b" type="revolute"><parent link="d1_p"/><child link="d1_d"/><origin xyz="0 0 0.05"/><axis xyz="1 0 0"/><limit lower="-0.15" upper="0.35"/></joint>
  <!-- Digit 2 curls toward +y when closing (around -x) -->
  <joint name="v_2a" type="revolute"><parent link="l_hh"/><child link="d2_p"/><origin xyz="0.022 -0.035 0.04"/><axis xyz="-1 0 0"/><limit lower="-0.25" upper="0.45"/></joint>
  <joint name="v_2b" type="revolute"><parent link="d2_p"/><child link="d2_d"/><origin xyz="0 0 0.05"/><axis xyz="-1 0 0"/><limit lower="-0.15" upper="0.35"/></joint>
</robot>
"""


# ---------------------------------------------------------------------------
# In-memory scrambled RobotHAL for actuator ID & wiring-watcher testing
# ---------------------------------------------------------------------------


class _ScrambledPlantHAL:
    """Zero-dependency synthetic RobotHAL with configurable wiring permutation, signs, gains, and lag."""

    def __init__(
        self,
        dof: int,
        permutation: np.ndarray,
        signs: np.ndarray,
        gains: np.ndarray,
        *,
        lag_steps: int = 0,
        noise_std: float = 0.0,
        clamp_last_at_zero: bool = False,
        mode: str = "joint_delta",
        seed: int = 7,
    ) -> None:
        self.dof = dof
        self.permutation = np.asarray(permutation, dtype=np.int64).copy()
        self.signs = np.asarray(signs, dtype=np.float64).copy()
        self.gains = np.asarray(gains, dtype=np.float64).copy()
        self.lag_steps = int(lag_steps)
        self.noise_std = float(noise_std)
        self.clamp_last_at_zero = clamp_last_at_zero
        self._rng = np.random.default_rng(seed)
        self.capabilities = RobotCapabilities(
            dof=dof,
            arms=1,
            action_modes=(mode,),
            has_depth=False,
            has_effort=False,
            has_tactile=False,
            live_physics=True,
            gripper_width_index=dof - 1,
        )
        self._q = np.zeros(dof, dtype=np.float64)
        self._dq = np.zeros(dof, dtype=np.float64)
        self._queue: list[np.ndarray] = [np.zeros(dof, dtype=np.float64) for _ in range(lag_steps)]
        self._ts = 0

    def rewire(
        self,
        permutation: np.ndarray | None = None,
        signs: np.ndarray | None = None,
        gains: np.ndarray | None = None,
    ) -> None:
        if permutation is not None:
            self.permutation = np.asarray(permutation, dtype=np.int64).copy()
        if signs is not None:
            self.signs = np.asarray(signs, dtype=np.float64).copy()
        if gains is not None:
            self.gains = np.asarray(gains, dtype=np.float64).copy()

    def reset(self, *, seed: int | None = None) -> RobotObservation:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._q = np.zeros(self.dof, dtype=np.float64)
        self._dq = np.zeros(self.dof, dtype=np.float64)
        self._queue = [np.zeros(self.dof, dtype=np.float64) for _ in range(self.lag_steps)]
        return self.observe()

    def observe(self) -> RobotObservation:
        return RobotObservation(
            timestamp_ns=self._ts,
            q=self._q.copy(),
            dq=self._dq.copy(),
            gripper_width_m=np.array([max(0.0, float(self._q[-1]))]),
            control_hz=20.0,
        )

    def step(self, action: np.ndarray, *, mode: str = "joint_delta") -> RobotObservation:
        u_phys = np.asarray(action, dtype=np.float64).reshape(self.dof)
        if self.lag_steps > 0:
            self._queue.append(u_phys.copy())
            u_eff = self._queue.pop(0)
        else:
            u_eff = u_phys

        dq = np.zeros(self.dof, dtype=np.float64)
        for li in range(self.dof):
            pi = int(self.permutation[li])
            dq[li] = self.signs[li] * self.gains[li] * u_eff[pi]
        if self.noise_std > 0.0:
            dq += self._rng.normal(0.0, self.noise_std, size=self.dof)

        q_next = self._q + dq
        if self.clamp_last_at_zero:
            q_next[-1] = max(0.0, q_next[-1])
        self._dq = q_next - self._q
        self._q = q_next
        self._ts += 50_000_000
        return self.observe()

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Fast vectorized synthetic depth renderer (ray-capsule + ray-table plane)
# ---------------------------------------------------------------------------


def _render_depth_capsules_and_table(
    H: int,
    W: int,
    K: np.ndarray,
    T_world_cam: np.ndarray,
    capsules: list[tuple[np.ndarray, np.ndarray, float]],
    *,
    table_z: float | None = 0.0,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
    extra_spheres: list[tuple[np.ndarray, float]] = (),
) -> np.ndarray:
    """Exact analytic ray-capsule + ray-plane depth map in camera z-depth (metres)."""
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    dx_c = (us - cx) / fx
    dy_c = (vs - cy) / fy
    dz_c = np.ones_like(dx_c)
    rays_c = np.stack((dx_c, dy_c, dz_c), axis=-1).reshape(-1, 3)  # unnormalized, z=1

    R_wc = T_world_cam[:3, :3]
    origin_w = T_world_cam[:3, 3]
    dirs_w = rays_c @ R_wc.T  # camera z-depth t satisfies p_w = origin_w + t * dirs_w!
    dir_norm_sq = np.einsum("ij,ij->i", dirs_w, dirs_w)

    z_buf = np.full(len(rays_c), np.inf, dtype=np.float64)

    # Tabletop plane z = table_z.
    if table_z is not None:
        denom = dirs_w[:, 2]
        valid = np.abs(denom) > 1e-8
        t_plane = np.where(valid, (table_z - origin_w[2]) / np.where(valid, denom, 1.0), np.inf)
        hit = valid & (t_plane > 0.05) & (t_plane < 4.5)
        z_buf = np.where(hit & (t_plane < z_buf), t_plane, z_buf)

    # Analytic ray-capsule intersection = infinite cylinder clipped to [0, 1] + two end spheres.
    for p0, p1, rad in capsules:
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        ab = b - a
        ab_len_sq = float(np.dot(ab, ab))
        r2 = float(rad) * float(rad)

        # Two endpoint spheres.
        for center in (a, b):
            oc = origin_w - center
            b_coef = dirs_w @ oc
            c_coef = float(np.dot(oc, oc)) - r2
            disc = b_coef * b_coef - dir_norm_sq * c_coef
            hit = disc >= 0.0
            if np.any(hit):
                t_hit = (-b_coef[hit] - np.sqrt(np.maximum(0.0, disc[hit]))) / dir_norm_sq[hit]
                valid_t = (t_hit > 0.05) & (t_hit < z_buf[hit])
                idx_hit = np.flatnonzero(hit)[valid_t]
                z_buf[idx_hit] = t_hit[valid_t]

        # Finite cylinder body between a and b.
        if ab_len_sq > 1e-10:
            u = ab / math.sqrt(ab_len_sq)
            oc = origin_w - a
            d_dot_u = dirs_w @ u
            oc_dot_u = float(np.dot(oc, u))
            d_perp = dirs_w - np.outer(d_dot_u, u)
            oc_perp = oc - oc_dot_u * u

            A_q = np.einsum("ij,ij->i", d_perp, d_perp)
            B_q = d_perp @ oc_perp
            C_q = float(np.dot(oc_perp, oc_perp)) - r2
            disc = B_q * B_q - A_q * C_q
            hit = (A_q > 1e-12) & (disc >= 0.0)
            if np.any(hit):
                t_hit = (-B_q[hit] - np.sqrt(np.maximum(0.0, disc[hit]))) / A_q[hit]
                s_proj = oc_dot_u + t_hit * d_dot_u[hit]
                on_seg = (t_hit > 0.05) & (s_proj >= 0.0) & (s_proj <= math.sqrt(ab_len_sq))
                idx_h = np.flatnonzero(hit)[on_seg]
                t_sel = t_hit[on_seg]
                closer = t_sel < z_buf[idx_h]
                z_buf[idx_h[closer]] = t_sel[closer]

    # Optional distractor spheres on the table.
    for center, rad in extra_spheres:
        oc = origin_w - np.asarray(center, dtype=np.float64)
        b_coef = dirs_w @ oc
        c_coef = float(np.dot(oc, oc)) - float(rad) ** 2
        disc = b_coef * b_coef - dir_norm_sq * c_coef
        hit = disc >= 0.0
        if np.any(hit):
            t_hit = (-b_coef[hit] - np.sqrt(np.maximum(0.0, disc[hit]))) / dir_norm_sq[hit]
            valid_t = (t_hit > 0.05) & (t_hit < z_buf[hit])
            idx_hit = np.flatnonzero(hit)[valid_t]
            z_buf[idx_hit] = t_hit[valid_t]

    depth = np.where(np.isfinite(z_buf), z_buf, 0.0).reshape(H, W)
    if noise_std > 0.0 and rng is not None:
        valid = depth > 0.0
        depth[valid] = np.maximum(0.05, depth[valid] + rng.normal(0.0, noise_std, size=int(valid.sum())))
    return depth.astype(np.float32)


# ===========================================================================
# 1. MorphologyAnalyzer.from_urdf + Hand topology classification tests
# ===========================================================================


def test_from_urdf_6dof_parallel_jaw_obfuscated():
    morph = MorphologyAnalyzer.from_urdf(_build_6dof_parallel_jaw_urdf())
    assert morph.dof == 6
    assert [j.name for j in morph.arm_joints] == ["q_a1", "q_b2", "q_c3", "q_d4", "q_e5", "q_f6"]
    assert morph.hand.kind == "parallel_jaw"
    # Closing axis along +/-Y, approach axis along +Z in wrist frame.
    assert abs(float(morph.hand.approach_axis @ np.array([0.0, 0.0, 1.0]))) > 0.98
    assert abs(float(morph.hand.closing_axis @ np.array([0.0, 1.0, 0.0]))) > 0.98
    # Two fingers move 0..0.04 each -> ~0.08 m max aperture, ~0 m min aperture.
    assert morph.hand.min_aperture_m < 0.005
    assert 0.072 <= morph.hand.max_aperture_m <= 0.088
    assert morph.hand.tcp_offset[2] > 0.06
    assert len(morph.capsules) >= 7
    # Test aperture-to-command interpolation.
    cmd_mid = morph.hand.command_for_width(0.04)
    assert cmd_mid.shape == (2,)
    assert np.allclose(cmd_mid, [0.02, 0.02], atol=0.003)


def test_from_urdf_hinge_jaw_classification():
    morph = MorphologyAnalyzer.from_urdf(_build_6dof_hinge_jaw_urdf())
    assert morph.dof == 6
    assert morph.hand.kind == "hinge_jaw"
    assert abs(float(morph.hand.approach_axis @ np.array([0.0, 0.0, 1.0]))) > 0.92
    assert abs(float(morph.hand.closing_axis @ np.array([0.0, 1.0, 0.0]))) > 0.92
    assert morph.hand.max_aperture_m > morph.hand.min_aperture_m + 0.04


def test_from_urdf_7dof_3finger_thumb_isolation():
    morph = MorphologyAnalyzer.from_urdf(_build_7dof_three_finger_urdf())
    assert morph.dof == 7
    assert [j.name for j in morph.arm_joints] == [f"u_{i}" for i in range(7)]
    assert morph.hand.kind == "multi_finger"
    assert len(morph.hand.digit_groups) == 3
    # Digit 1 is the isolated thumb at (0, +0.045) opposing Digits 0 and 2 at y=-0.035.
    assert morph.hand.thumb_group == 1
    assert abs(float(morph.hand.approach_axis @ np.array([0.0, 0.0, 1.0]))) > 0.95
    assert abs(float(morph.hand.closing_axis @ np.array([0.0, 1.0, 0.0]))) > 0.95
    assert morph.hand.max_aperture_m > morph.hand.min_aperture_m + 0.03


def test_classify_hand_topology_4finger_leave_one_out_svd():
    """Verify leave-one-out SVD thumb discovery on a 4-finger anthropomorphic layout."""
    # Digits 0, 1, 2 form a straight knuckle row along X at y=-0.04; Digit 3 is isolated thumb at y=+0.045.
    roots = np.array(
        [
            [-0.030, -0.040, 0.04],
            [0.000, -0.040, 0.04],
            [0.030, -0.040, 0.04],
            [0.005, 0.045, 0.04],
        ],
        dtype=np.float64,
    )
    sweep_clouds = []
    for f in np.linspace(0.0, 1.0, 9):
        # f=0 closed, f=1 open.
        open_shift = 0.035 * f
        per_d = []
        for idx, r in enumerate(roots):
            dy = open_shift if idx == 3 else -open_shift
            tip_c = r + np.array([0.0, dy, 0.06])
            offsets = np.array([[0, 0, 0], [0.006, 0, 0], [-0.006, 0, 0], [0, 0.006, 0], [0, -0.006, 0], [0, 0, 0.008]])
            per_d.append(tip_c + offsets)
        sweep_clouds.append(per_d)

    hand = classify_hand_topology(
        digit_groups=((0, 1), (2, 3), (4, 5), (6, 7)),
        root_anchors=roots,
        digit_sweep_clouds=sweep_clouds,
        hand_joint_indices=tuple(range(8)),
    )
    assert hand.kind == "multi_finger"
    assert hand.thumb_group == 3
    assert abs(float(hand.closing_axis @ np.array([0.0, 1.0, 0.0]))) > 0.98
    assert hand.max_aperture_m > hand.min_aperture_m + 0.05


# ===========================================================================
# 2. KinematicChain FK, analytical-vs-numerical Jacobian, DLS IK, and self-mask
# ===========================================================================


def test_kinematic_chain_fk_and_analytical_jacobian():
    morph = MorphologyAnalyzer.from_urdf(_build_6dof_parallel_jaw_urdf())
    chain = KinematicChain(morph)

    rng = np.random.default_rng(11)
    eps = 1e-6
    for _ in range(8):
        q = rng.uniform(-1.2, 1.2, size=chain.dof)
        J_ana = chain.jacobian(q)
        assert J_ana.shape == (6, chain.dof)

        J_num = np.zeros_like(J_ana)
        for i in range(chain.dof):
            qp, qm = q.copy(), q.copy()
            qp[i] += eps
            qm[i] -= eps
            Tp, _ = chain.forward_kinematics(qp)
            Tm, _ = chain.forward_kinematics(qm)
            J_num[:3, i] = (Tp.p - Tm.p) / (2.0 * eps)
            J_num[3:, i] = rot_to_rotvec(Tp.R @ Tm.R.T) / (2.0 * eps)

        max_err = float(np.max(np.abs(J_ana - J_num)))
        assert max_err < 1e-6, f"Jacobian mismatch: {max_err}"


def test_kinematic_chain_active_set_dls_ik_and_free_yaw():
    morph = MorphologyAnalyzer.from_urdf(_build_6dof_parallel_jaw_urdf())
    chain = KinematicChain(morph)

    rng = np.random.default_rng(29)
    for _ in range(6):
        q_target = rng.uniform(-1.1, 1.1, size=chain.dof)
        # Avoid straight-up shoulder/elbow singularity.
        q_target[1] = float(rng.choice([-0.7, 0.7]))
        q_target[2] = float(rng.choice([-0.9, 0.9]))
        target_pose, _ = chain.forward_kinematics(q_target)

        # Start from a perturbed configuration (including near joint limits).
        q_init = np.clip(q_target + rng.normal(0.0, 0.45, size=chain.dof), chain.lower, chain.upper)
        q_sol, pos_err, rot_err, ok = chain.inverse_kinematics(
            target_pose, q_init, pos_tol=1e-3, rot_tol=math.radians(1.0)
        )
        assert ok, f"IK failed to converge: pos_err={pos_err}, rot_err={rot_err}"
        assert pos_err < 1e-3
        assert rot_err < math.radians(1.0)
        assert np.all(q_sol >= chain.lower - 1e-9)
        assert np.all(q_sol <= chain.upper + 1e-9)

    # Verify free_yaw=True aligns approach (+Z) while allowing arbitrary yaw around Z.
    q_ref = np.array([0.3, 0.65, -0.95, 0.2, 0.7, -0.4])
    pose_ref, _ = chain.forward_kinematics(q_ref)
    R_spun = pose_ref.R @ rodrigues(np.array([0.0, 0.0, 1.0]), 1.3)
    target_spun = Transform(pose_ref.p, R_spun)
    q_sol, pos_err, rot_err, ok = chain.inverse_kinematics(
        target_spun, q_ref + np.array([0.15, -0.1, 0.1, 0.0, 0.1, 0.0]), free_yaw=True
    )
    assert ok
    assert pos_err < 1e-3
    assert rot_err < math.radians(1.0)
    T_check, _ = chain.forward_kinematics(q_sol)
    assert float(np.dot(T_check.R[:, 2], target_spun.R[:, 2])) > math.cos(math.radians(1.0))


def test_robot_self_mask_accuracy():
    morph = MorphologyAnalyzer.from_urdf(_build_6dof_parallel_jaw_urdf())
    chain = KinematicChain(morph)
    q = np.array([0.2, 0.55, -0.8, 0.1, 0.4, 0.0])
    caps = chain.link_capsules_world(q)
    assert len(caps) >= 7

    rng = np.random.default_rng(77)
    robot_pts = []
    for p0, p1, rad in caps:
        for t in np.linspace(0.0, 1.0, 6):
            c = p0 + t * (p1 - p0)
            u = normalize(rng.normal(size=3))
            robot_pts.append(c + u * rad * 0.95)
    robot_pts_arr = np.asarray(robot_pts, dtype=np.float64)

    # Sample background points well away from all capsules (> 0.15 m away).
    bg_pts = np.array(
        [
            [0.65, 0.45, 0.02],
            [0.70, -0.45, 0.05],
            [-0.55, 0.50, 0.10],
            [-0.60, -0.50, 0.03],
            [0.85, 0.00, 0.12],
        ],
        dtype=np.float64,
    )

    combined = np.vstack((robot_pts_arr, bg_pts))
    mask = robot_self_mask(combined, morph, q, margin_m=0.025)
    assert mask[: len(robot_pts_arr)].all(), "all robot capsule surface points should be masked"
    assert not mask[len(robot_pts_arr) :].any(), "far scene points must not be masked"


# ===========================================================================
# 3. OnlineActuatorCalibrator, OnlineWiringWatcher, and ScrewAxisIdentifier
# ===========================================================================


@pytest.mark.parametrize("dof,lag_steps,clamp_jaw", [(4, 0, True), (4, 1, False), (7, 0, False), (7, 1, False)])
def test_online_actuator_calibrator_scrambled_channels(dof: int, lag_steps: int, clamp_jaw: bool):
    rng = np.random.default_rng(100 + dof * 10 + lag_steps)
    true_perm = rng.permutation(dof)
    true_signs = rng.choice([-1.0, 1.0], size=dof)
    true_gains = rng.uniform(0.45, 1.85, size=dof)

    hal = _ScrambledPlantHAL(
        dof=dof,
        permutation=true_perm,
        signs=true_signs,
        gains=true_gains,
        lag_steps=lag_steps,
        noise_std=1e-4,
        clamp_last_at_zero=clamp_jaw,
        seed=42,
    )
    amap = OnlineActuatorCalibrator.identify_from_hal(
        hal, probe_amp=0.06, n_probes=5 if lag_steps == 0 else 6
    )

    assert np.array_equal(amap.permutation, true_perm)
    assert np.array_equal(amap.signs, true_signs)
    assert amap.lag_steps == lag_steps
    assert np.allclose(amap.gains, true_gains, rtol=0.05)

    # Verify to_physical restores positive diagonal control!
    if lag_steps == 0 and not clamp_jaw:
        hal.reset()
        u_logical = np.linspace(0.02, 0.05, dof)
        obs = hal.step(amap.to_physical(u_logical))
        assert np.allclose(obs.dq, u_logical * true_gains, atol=1e-3)


def test_online_wiring_watcher_detects_and_recovers_mid_episode():
    dof = 7
    rng = np.random.default_rng(2026)
    perm0 = rng.permutation(dof)
    signs0 = rng.choice([-1.0, 1.0], size=dof)
    gains0 = rng.uniform(0.6, 1.4, size=dof)

    hal = _ScrambledPlantHAL(dof, perm0, signs0, gains0, noise_std=1e-4, seed=9)
    amap0 = OnlineActuatorCalibrator.identify_from_hal(hal, probe_amp=0.05, n_probes=4)
    assert np.array_equal(amap0.permutation, perm0)
    assert np.array_equal(amap0.signs, signs0)

    watcher = OnlineWiringWatcher(amap0, probe_amp=0.05, reid_probes=4)

    # 1. Nominal steps: zero false alarms.
    for tick in range(5):
        u_log = rng.uniform(-0.04, 0.04, size=dof)
        obs = hal.step(watcher.actuator_map.to_physical(u_log))
        ev = watcher.check(u_log, obs.dq, step=tick)
        assert ev is None

    # 2. Mid-episode rewiring + sign inversion!
    perm1 = np.roll(perm0, 2)
    signs1 = signs0.copy()
    signs1[[1, 4]] *= -1.0
    gains1 = gains0.copy()
    gains1[3] *= 0.55
    hal.rewire(permutation=perm1, signs=signs1, gains=gains1)

    u_log = np.array([0.04, -0.03, 0.035, 0.04, -0.025, 0.03, -0.02])
    obs = hal.step(watcher.actuator_map.to_physical(u_log))
    ev = watcher.check(u_log, obs.dq, step=6)
    assert ev is not None
    assert ev.kind == "motor_fault"

    # 3. Rapid 4-step online re-identification restores exact control!
    amap1 = watcher.reidentify(hal, n_probes=4)
    assert amap1.probes_used == 4
    assert np.array_equal(amap1.permutation, perm1)
    assert np.array_equal(amap1.signs, signs1)
    assert np.allclose(amap1.gains, gains1, rtol=0.05)

    # Verify nominal operation resumes with zero faults.
    for tick in range(7, 11):
        u_log = rng.uniform(-0.04, 0.04, size=dof)
        obs = hal.step(watcher.actuator_map.to_physical(u_log))
        assert watcher.check(u_log, obs.dq, step=tick) is None

    # 4. Also verify gain-drop detection!
    hal.rewire(gains=gains1 * 0.35)
    detected = None
    for tick in range(11, 14):
        u_log = np.array([0.03, 0.02, -0.03, 0.025, -0.02, 0.03, 0.01])
        obs = hal.step(watcher.actuator_map.to_physical(u_log))
        detected = watcher.check(u_log, obs.dq, step=tick)
        if detected is not None:
            break
    assert detected is not None
    assert detected.kind == "motor_fault"
    assert detected.detail["fault"] == "gain_drop"


def test_screw_axis_identifier_ee_and_link_markers():
    morph = MorphologyAnalyzer.from_urdf(_build_6dof_parallel_jaw_urdf())
    chain = KinematicChain(morph)

    q0 = np.array([0.1, 0.4, -0.7, 0.2, 0.5, -0.3])
    rng = np.random.default_rng(55)
    q_samples = [q0]
    for _ in range(10):
        q_samples.append(q0 + rng.uniform(-0.22, 0.22, size=chain.dof))
    q_arr = np.asarray(q_samples, dtype=np.float64)
    ee_poses = [chain.forward_kinematics(q)[0] for q in q_arr]

    screw = ScrewAxisIdentifier.fit_from_ee_poses(q_arr, ee_poses)
    assert screw.position_residual_m < 1e-4
    assert screw.angle_residual_rad < 1e-3

    # Check forward prediction and Jacobian at a held-out configuration!
    q_test = q0 + np.array([0.12, -0.08, 0.14, -0.10, 0.09, 0.11])
    T_true, _ = chain.forward_kinematics(q_test)
    T_pred = screw.forward(q_test)
    assert float(np.linalg.norm(T_true.p - T_pred.p)) < 5e-4
    assert float(np.linalg.norm(rot_to_rotvec(T_true.R @ T_pred.R.T))) < 2e-3
    assert float(np.max(np.abs(chain.jacobian(q_test) - screw.jacobian(q_test)))) < 2e-3

    # Also test link-marker identification with just 4 samples (< dof!).
    q_short = q_arr[:4]
    parent_mats = np.zeros((4, chain.dof, 4, 4), dtype=np.float64)
    child_mats = np.zeros((4, chain.dof, 4, 4), dtype=np.float64)
    for k, q in enumerate(q_short):
        _, links = chain.forward_kinematics(q)
        for j in range(chain.dof):
            T_par = morph.base_pose if j == 0 else links[j - 1]
            parent_mats[k, j] = T_par.as_matrix()
            child_mats[k, j] = links[j].as_matrix()

    screw_m = ScrewAxisIdentifier.fit_from_link_markers(
        q_short, parent_mats, child_mats, ee_poses=ee_poses[:4]
    )
    assert screw_m.position_residual_m < 1e-5
    T_pred_m = screw_m.forward(q_test)
    assert float(np.linalg.norm(T_true.p - T_pred_m.p)) < 1e-5


# ===========================================================================
# 4. SelfCalibCamera: fixed depth calibration & knocked wrist recalibration
# ===========================================================================


def _look_at_extrinsics(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Build T_world_cam (cam +Z toward target, +X right, +Y down)."""
    z_c = normalize(target - eye)
    world_up = np.array([0.0, 0.0, 1.0])
    x_c = normalize(np.cross(z_c, world_up))
    y_c = normalize(np.cross(z_c, x_c))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.column_stack((x_c, y_c, z_c))
    T[:3, 3] = eye
    return T


def test_self_calib_fixed_depth_recovers_15deg_8cm_error():
    morph = MorphologyAnalyzer.from_urdf(_build_6dof_parallel_jaw_urdf())
    chain = KinematicChain(morph)

    H, W = 96, 128
    K_true = np.array([[115.0, 0.0, 63.5], [0.0, 115.0, 47.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_true = _look_at_extrinsics(np.array([1.05, -0.55, 0.72]), np.array([0.12, 0.0, 0.36]))

    q_samples = [
        np.array([0.0, 0.45, -0.85, 0.0, 0.50, 0.0]),
        np.array([0.65, 0.60, -0.70, 0.4, 0.40, 0.3]),
        np.array([-0.60, 0.50, -1.00, -0.5, 0.65, -0.2]),
        np.array([0.35, 0.25, -0.40, 0.8, 0.75, 0.4]),
        np.array([-0.40, 0.75, -1.15, 0.2, 0.35, -0.5]),
    ]

    rng = np.random.default_rng(404)
    depth_frames = [
        _render_depth_capsules_and_table(
            H,
            W,
            K_true,
            T_true,
            chain.link_capsules_world(q),
            table_z=0.0,
            noise_std=0.0012,
            rng=rng,
            extra_spheres=[(np.array([0.42, 0.28, 0.04]), 0.04)],  # static clutter sphere on table
        )
        for q in q_samples
    ]

    # Perturb camera extrinsics by 15 deg rotation + 8 cm translation!
    err_axis = normalize(np.array([0.35, -0.45, 0.82]))
    dR = rodrigues(err_axis, math.radians(15.0))
    dt = normalize(np.array([-0.6, 0.5, 0.62])) * 0.08
    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = dR @ T_true[:3, :3]
    T_init[:3, 3] = T_true[:3, 3] + dt

    calib = SelfCalibCamera.calibrate_fixed_depth(
        depth_frames,
        q_samples,
        morph,
        intrinsics_init=K_true,
        extrinsics_init=T_init,
    )

    assert calib.frame == "world"
    pos_err_m = float(np.linalg.norm(calib.extrinsics[:3, 3] - T_true[:3, 3]))
    rot_err_deg = math.degrees(
        float(np.linalg.norm(rot_to_rotvec(calib.extrinsics[:3, :3] @ T_true[:3, :3].T)))
    )
    assert pos_err_m < 0.005, f"fixed depth pos error {pos_err_m*1000:.2f} mm >= 5 mm"
    assert rot_err_deg < 1.0, f"fixed depth rot error {rot_err_deg:.3f} deg >= 1 deg"
    assert calib.inlier_ratio > 0.80


def test_recalibrate_wrist_camera_recovers_12deg_knocked_camera():
    H, W = 72, 96
    K = np.array([[88.0, 0.0, 47.5], [0.0, 88.0, 35.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Nominal wrist-to-camera mount: camera mounted slightly offset from wrist looking along EE +Z.
    T_nom = np.eye(4, dtype=np.float64)
    T_nom[:3, 3] = np.array([0.06, 0.0, -0.08])

    # Knocked camera: 12 deg orientation bump + 1.5 cm mount shift!
    bump_axis = normalize(np.array([0.65, -0.55, 0.52]))
    R_bump = rodrigues(bump_axis, math.radians(12.0))
    t_bump = np.array([0.006, -0.005, 0.013])
    T_true_ee_cam = np.eye(4, dtype=np.float64)
    T_true_ee_cam[:3, :3] = T_nom[:3, :3] @ R_bump
    T_true_ee_cam[:3, 3] = T_nom[:3, 3] + t_bump

    # 4 varied wrist poses looking down toward a tabletop at z = 0.0 (with tilt diversity).
    base_R = np.diag([1.0, -1.0, -1.0])  # EE +Z pointing straight down
    tilts = [
        (np.array([0.0, 0.0, 0.45]), np.array([0.0, 0.0, 0.0])),
        (np.array([0.05, 0.02, 0.48]), np.array([0.38, 0.0, 0.0])),
        (np.array([-0.04, 0.03, 0.44]), np.array([-0.35, 0.15, 0.0])),
        (np.array([0.02, -0.05, 0.50]), np.array([0.05, -0.40, 0.0])),
    ]
    wrist_poses: list[Transform] = []
    depth_frames: list[np.ndarray] = []
    rng = np.random.default_rng(707)

    for p_ee, rv in tilts:
        R_ee = rodrigues(rv, float(np.linalg.norm(rv))) @ base_R if np.linalg.norm(rv) > 1e-8 else base_R
        pose = Transform(p_ee, R_ee)
        wrist_poses.append(pose)
        T_world_cam = pose.as_matrix() @ T_true_ee_cam
        depth = _render_depth_capsules_and_table(
            H,
            W,
            K,
            T_world_cam,
            capsules=[],
            table_z=0.0,
            noise_std=0.001,
            rng=rng,
            extra_spheres=[(np.array([0.03, -0.02, 0.03]), 0.03)],
        )
        depth_frames.append(depth)

    calib = SelfCalibCamera.recalibrate_wrist_camera(
        depth_frames, wrist_poses, K, T_nom, table_z_m=0.0
    )
    assert calib.frame == "wrist"
    rot_err_deg = math.degrees(
        float(np.linalg.norm(rot_to_rotvec(calib.extrinsics[:3, :3] @ T_true_ee_cam[:3, :3].T)))
    )
    pos_err_m = float(np.linalg.norm(calib.extrinsics[:3, 3] - T_true_ee_cam[:3, 3]))
    assert rot_err_deg < 1.0, f"wrist rot error {rot_err_deg:.3f} deg >= 1 deg"
    assert pos_err_m < 0.005, f"wrist pos error {pos_err_m*1000:.2f} mm >= 5 mm"

    # Also verify without knowing table_z_m (orientation recovery still < 1 deg!).
    calib_free = SelfCalibCamera.recalibrate_wrist_camera(depth_frames, wrist_poses, K, T_nom)
    rot_err_free_deg = math.degrees(
        float(np.linalg.norm(rot_to_rotvec(calib_free.extrinsics[:3, :3] @ T_true_ee_cam[:3, :3].T)))
    )
    assert rot_err_free_deg < 1.0, f"unknown-table wrist rot error {rot_err_free_deg:.3f} deg >= 1 deg"


def test_from_urdf_file_suction_and_prismatic_arm(tmp_path):
    """Verify disk URDF loading, suction fallback, and mixed prismatic+revolute Jacobian/IK."""
    urdf_xml = """
<robot name="gantry_suction">
  <link name="b0"/>
  <link name="b1"><collision><origin xyz="0 0 0.05"/><geometry><box size="0.06 0.06 0.10"/></geometry></collision></link>
  <link name="b2"><collision><origin xyz="0 0 0.12"/><geometry><cylinder radius="0.03" length="0.24"/></geometry></collision></link>
  <link name="b3"><collision><origin xyz="0 0 0.12"/><geometry><cylinder radius="0.025" length="0.24"/></geometry></collision></link>
  <link name="b4"><collision><origin xyz="0 0 0.05"/><geometry><cylinder radius="0.02" length="0.10"/></geometry></collision></link>
  <link name="b5"><collision><origin xyz="0 0 0.04"/><geometry><cylinder radius="0.02" length="0.08"/></geometry></collision></link>
  <link name="b6"><collision><origin xyz="0 0 0.03"/><geometry><cylinder radius="0.015" length="0.06"/></geometry></collision></link>
  <joint name="j_slide" type="prismatic"><parent link="b0"/><child link="b1"/><origin xyz="0 0 0.10"/><axis xyz="0 0 1"/><limit lower="0.0" upper="0.30"/></joint>
  <joint name="j_r1" type="revolute"><parent link="b1"/><child link="b2"/><origin xyz="0 0 0.10"/><axis xyz="0 0 1"/><limit lower="-2.5" upper="2.5"/></joint>
  <joint name="j_r2" type="revolute"><parent link="b2"/><child link="b3"/><origin xyz="0 0 0.24"/><axis xyz="0 1 0"/><limit lower="-1.8" upper="1.8"/></joint>
  <joint name="j_r3" type="revolute"><parent link="b3"/><child link="b4"/><origin xyz="0 0 0.24"/><axis xyz="0 1 0"/><limit lower="-2.0" upper="2.0"/></joint>
  <joint name="j_r4" type="revolute"><parent link="b4"/><child link="b5"/><origin xyz="0 0 0.10"/><axis xyz="0 0 1"/><limit lower="-2.5" upper="2.5"/></joint>
  <joint name="j_r5" type="revolute"><parent link="b5"/><child link="b6"/><origin xyz="0 0 0.08"/><axis xyz="0 1 0"/><limit lower="-2.0" upper="2.0"/></joint>
</robot>
"""
    urdf_file = tmp_path / "gantry.urdf"
    urdf_file.write_text(urdf_xml, encoding="utf-8")
    morph = MorphologyAnalyzer.from_urdf(urdf_file)
    assert morph.dof == 6
    assert morph.arm_joints[0].joint_type == "prismatic"
    assert morph.hand.kind == "suction"

    chain = KinematicChain(morph)
    q = np.array([0.15, 0.4, 0.6, -0.8, 0.3, 0.5])
    J_ana = chain.jacobian(q)
    J_num = np.zeros_like(J_ana)
    eps = 1e-6
    for i in range(chain.dof):
        qp, qm = q.copy(), q.copy()
        qp[i] += eps
        qm[i] -= eps
        Tp, _ = chain.forward_kinematics(qp)
        Tm, _ = chain.forward_kinematics(qm)
        J_num[:3, i] = (Tp.p - Tm.p) / (2.0 * eps)
        J_num[3:, i] = rot_to_rotvec(Tp.R @ Tm.R.T) / (2.0 * eps)
    assert float(np.max(np.abs(J_ana - J_num))) < 1e-6


def test_self_calib_fixed_depth_focal_refinement():
    """Verify joint extrinsic + focal-length refinement from perturbed K and pose."""
    morph = MorphologyAnalyzer.from_urdf(_build_6dof_parallel_jaw_urdf())
    chain = KinematicChain(morph)
    H, W = 96, 128
    K_true = np.array([[115.0, 0.0, 63.5], [0.0, 115.0, 47.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_true = _look_at_extrinsics(np.array([1.05, -0.55, 0.72]), np.array([0.12, 0.0, 0.36]))

    q_samples = [
        np.array([0.0, 0.45, -0.85, 0.0, 0.50, 0.0]),
        np.array([0.65, 0.60, -0.70, 0.4, 0.40, 0.3]),
        np.array([-0.60, 0.50, -1.00, -0.5, 0.65, -0.2]),
        np.array([0.35, 0.25, -0.40, 0.8, 0.75, 0.4]),
    ]
    rng = np.random.default_rng(808)
    depth_frames = [
        _render_depth_capsules_and_table(
            H, W, K_true, T_true, chain.link_capsules_world(q), table_z=0.0, noise_std=0.0008, rng=rng
        )
        for q in q_samples
    ]

    K_init = K_true.copy()
    K_init[0, 0] *= 0.92
    K_init[1, 1] *= 0.92
    T_init = T_true.copy()
    T_init[:3, :3] = rodrigues(np.array([0.0, 0.0, 1.0]), math.radians(10.0)) @ T_true[:3, :3]
    T_init[:3, 3] = T_true[:3, 3] + np.array([0.04, -0.05, 0.03])

    calib = SelfCalibCamera.calibrate_fixed_depth(
        depth_frames, q_samples, morph, intrinsics_init=K_init, extrinsics_init=T_init, refine_focal=True
    )
    focal_err_pct = abs(calib.intrinsics[0, 0] - K_true[0, 0]) / K_true[0, 0]
    rot_err_deg = math.degrees(
        float(np.linalg.norm(rot_to_rotvec(calib.extrinsics[:3, :3] @ T_true[:3, :3].T)))
    )
    assert focal_err_pct < 0.03, f"focal error {focal_err_pct*100:.2f}% >= 3%"
    assert rot_err_deg < 1.5, f"rot error {rot_err_deg:.2f} deg >= 1.5 deg"



@pytest.mark.parametrize("mode", ["joint_pos", "joint_delta"])
def test_actuator_id_separates_servo_lag_from_gain_and_ignores_passive_joints(mode):
    class DampedArm(_ScrambledPlantHAL):
        arm_joint_indices = (0, 2, 3, 5)
        joint_position_reference = np.array([0.3, 0.04, -0.2, 1.0, 0.03, -0.6])

        def step(self, action, *, mode):
            base = self.joint_position_reference
            ports = action - base if mode == "joint_pos" else action
            assert np.allclose(ports[[1, 4]], 0)
            routed = ports[self.permutation] * self.signs * self.gains
            self.target = (base if mode == "joint_pos" else self.target) + routed
            increment = (self.target - self._q) * [0.36, 0, 0.45, 0.7, 0, 0.5]
            self._q += increment
            self._dq = increment * 20.0
            return self.observe()

    hal = DampedArm(
        6, np.array([2, 1, 5, 0, 4, 3]), np.array([-1, 1, 1, -1, 1, 1]),
        np.array([0.75, 1, 1.3, 0.9, 1, 1.15]), mode=mode,
    )
    hal._q = hal.joint_position_reference.copy()
    hal.target = hal._q.copy()
    amap = OnlineActuatorCalibrator.identify_from_hal(hal, probe_amp=0.05)
    np.testing.assert_array_equal(amap.permutation, hal.permutation)
    np.testing.assert_array_equal(amap.signs, hal.signs)
    np.testing.assert_allclose(amap.gains, hal.gains, rtol=0.02)
    np.testing.assert_allclose(hal.observe().q, hal.joint_position_reference, atol=5e-4)

    watcher = OnlineWiringWatcher(amap)
    absolute = hal.joint_position_reference.copy()
    rng = np.random.default_rng(89)
    for tick in range(12):
        if tick == 7:
            hal.rewire(np.array([3, 1, 0, 5, 4, 2]), -hal.signs, hal.gains * 0.8)
        delta = rng.uniform(-0.025, 0.025, size=6)
        delta[[1, 4]] = 0
        absolute += delta
        previous = hal.observe().q
        obs = hal.step(absolute if mode == "joint_pos" else delta, mode=mode)
        event = watcher.check(delta, obs.q - previous, is_physical=True)
        if event is not None:
            assert tick >= 7
            break
    assert event is not None
    recovered = watcher.reidentify(hal)
    arm = list(hal.arm_joint_indices)
    np.testing.assert_array_equal(recovered.permutation, hal.permutation)
    np.testing.assert_array_equal(recovered.signs[arm], hal.signs[arm])
    np.testing.assert_allclose(recovered.gains[arm], hal.gains[arm], rtol=0.03)

def test_fixed_depth_partial_views_with_loose_collision_capsules():
    """Measured surfaces may be much smaller than a link's collision envelope."""
    morph = MorphologyAnalyzer.from_urdf(_build_6dof_parallel_jaw_urdf())
    chain = KinematicChain(morph)
    q_samples = [
        np.array([0.0, 0.45, -0.85, 0.0, 0.50, 0.0]),
        np.array([0.65, 0.60, -0.70, 0.4, 0.40, 0.3]),
        np.array([-0.60, 0.50, -1.00, -0.5, 0.65, -0.2]),
        np.array([0.35, 0.25, -0.40, 0.8, 0.75, 0.4]),
    ]
    K = np.array([[180., 0., 95.5], [0., 180., 71.5], [0., 0., 1.]])
    T = _look_at_extrinsics(np.array([1.05, -0.55, 0.84]), np.array([0.12, 0., 0.36]))
    rng = np.random.default_rng(44)
    frames = []
    for q in q_samples:
        surfaces = [(a, b, rad * 0.72) for a, b, rad in chain.link_capsules_world(q)]
        d = _render_depth_capsules_and_table(
            144, 192, K, T, surfaces, table_z=0.12, noise_std=0.0015, rng=rng,
            extra_spheres=[(np.array([0.39, -0.1, 0.2]), 0.08)],
        )
        d[rng.random(d.shape) < 0.08] = 0.0
        frames.append(d)
    prior = T.copy()
    prior[:3, :3] = rodrigues(normalize(np.array([1., 2., -1.])), math.radians(12)) @ T[:3, :3]
    prior[:3, 3] += np.array([0.03, -0.04, 0.0])
    result = SelfCalibCamera.calibrate_fixed_depth(
        frames, [np.r_[q, 0.03, 0.03] for q in q_samples], morph,
        intrinsics_init=K, extrinsics_init=prior, table_z_m=0.12,
    )
    assert np.linalg.norm(result.extrinsics[:3, 3] - T[:3, 3]) < 0.02
    error = rot_to_rotvec(result.extrinsics[:3, :3] @ T[:3, :3].T)
    assert math.degrees(float(np.linalg.norm(error))) < 2.5


def test_pad_carrier_sets_insertion_depth_without_moving_contact_center():
    from itertools import product

    cube = np.array(list(product([-1.0, 1.0], repeat=3)))
    samples = []
    for travel in np.linspace(0.0, 0.04, 9):
        sample = {}
        for side in (-1, 1):
            # The rigid 50 mm carrier and thin pad are distinct collision bodies.
            sample[(side, 0)] = cube * [0.01, 0.005, 0.025] + [
                0, side * (travel + 0.009), 0.085
            ]
            sample[(side * 2, 1)] = cube * [0.009, 0.002, 0.008] + [
                0, side * (travel + 0.002), 0.102
            ]
        samples.append(sample)
    hand = classify_hand_topology(sweep_samples=samples, joint_types=("prismatic",) * 2)
    assert hand.kind == "parallel_jaw"
    assert hand.pad_depth_m == pytest.approx(0.050)
    assert hand.tcp_offset[2] == pytest.approx(0.102)
    assert hand.max_aperture_m == pytest.approx(0.080)


def test_fixed_palm_kinematics_with_no_arm_joints():
    from dataclasses import replace

    original = MorphologyAnalyzer.from_urdf(_build_7dof_three_finger_urdf())
    mount = Transform(np.array([0.15, 0.11, 0.8]), rodrigues(np.array([1., 0., 0.]), 0.7))
    palm = replace(
        original, base_pose=mount, arm_joints=(), home_q=np.empty(0), metadata={},
        capsules=tuple(replace(c, link_index=0) for c in original.capsules if c.link_index == 7),
    )
    chain = KinematicChain(palm)
    tcp, links = chain.forward_kinematics([])
    assert links == []
    assert np.allclose(tcp.p, mount.apply(palm.hand.tcp_offset))
    assert chain.jacobian([]).shape == (6, 0)
    caps = chain.link_capsules_world([])
    assert caps and np.allclose(caps[0][0], mount.apply(palm.capsules[0].p0))
    assert chain.inverse_kinematics(tcp)[-1]
    unreachable = Transform(tcp.p + [0.2, 0, 0], tcp.R)
    assert not chain.inverse_kinematics(unreachable)[-1]


def test_neutral_arm_home_unfolds_colliding_capsules_and_preserves_clean_rest():
    from dataclasses import replace
    from rua.morphology.analyzer import _neutral_arm_home

    arm = MorphologyAnalyzer.from_urdf(_build_6dof_parallel_jaw_urdf())
    folded = np.array([0, 1.9, 2.3, 0, 2.1, 0])
    chain = KinematicChain(arm)
    base, *links = chain.link_capsules_world(folded)
    assert any(np.linalg.norm(b - base[0]) < r + base[2] for _, b, r in links[2:])
    repaired = _neutral_arm_home(replace(arm, home_q=folded))
    assert np.allclose(repaired, np.zeros(6))
    clean = np.array([0.2, -0.4, 0.3, 0.1, 0, -0.1])
    assert np.allclose(_neutral_arm_home(replace(arm, home_q=clean)), clean)
