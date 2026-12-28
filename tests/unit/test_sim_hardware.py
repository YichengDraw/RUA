"""Fast local unit tests for rua.sim and rua.hardware (zero simulator/ROS2 deps)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from rua.hal import (
    CameraFrame,
    DummyTableHAL,
    RobotCapabilities,
    RobotHAL,
    RobotObservation,
)


# ---------------------------------------------------------------------------
# Helpers for deterministic offline testing (explicit DI, zero mock.patch)
# ---------------------------------------------------------------------------


class _DeterministicJointHAL:
    """Instant-tracking local HAL with programmable effort for safety tests."""

    def __init__(self, dof: int = 4, control_hz: float = 20.0) -> None:
        self.capabilities = RobotCapabilities(
            dof=dof,
            arms=1,
            action_modes=("joint_pos", "joint_delta"),
            has_depth=False,
            has_effort=True,
            has_tactile=False,
            live_physics=True,
        )
        self._hz = control_hz
        self._q = np.zeros(dof, dtype=np.float64)
        self._dq = np.zeros(dof, dtype=np.float64)
        self.next_effort = np.zeros(dof, dtype=np.float64)
        self.sent_commands: list[tuple[str, np.ndarray]] = []
        self.closed = False
        self._step_i = 0

    def _obs(self) -> RobotObservation:
        return RobotObservation(
            timestamp_ns=self._step_i * int(round(1e9 / self._hz)),
            q=self._q,
            dq=self._dq,
            effort=self.next_effort,
            control_hz=self._hz,
        )

    def reset(self, *, seed: int | None = None) -> RobotObservation:
        del seed
        self._q = np.zeros(self.capabilities.dof, dtype=np.float64)
        self._dq = np.zeros(self.capabilities.dof, dtype=np.float64)
        self.sent_commands.clear()
        self._step_i = 0
        return self._obs()

    def observe(self) -> RobotObservation:
        if self.closed:
            raise RuntimeError("closed")
        return self._obs()

    def step(self, action: np.ndarray, *, mode: str = "joint_pos") -> RobotObservation:
        if self.closed:
            raise RuntimeError("closed")
        cmd = np.asarray(action, dtype=np.float64).reshape(self.capabilities.dof)
        self.sent_commands.append((mode, cmd.copy()))
        prev = self._q.copy()
        self._q = (self._q + cmd) if mode == "joint_delta" else cmd.copy()
        self._dq = (self._q - prev) * self._hz
        self._step_i += 1
        return self._obs()

    def close(self) -> None:
        self.closed = True


class _FakeLeRobot:
    """Lightweight LeRobot-compatible device for offline bridge testing."""

    def __init__(self, joint_names: tuple[str, ...]) -> None:
        self.joint_names = joint_names
        self.is_connected = False
        self.connect_calls = 0
        self.disconnect_calls = 0
        self.q = {n: 0.0 for n in joint_names}
        self.load = {n: 0.1 for n in joint_names}
        self.actions_received: list[Any] = []

    def connect(self) -> None:
        self.connect_calls += 1
        self.is_connected = True

    def disconnect(self) -> None:
        self.disconnect_calls += 1
        self.is_connected = False

    def get_observation(self) -> dict[str, Any]:
        obs: dict[str, Any] = {}
        for n in self.joint_names:
            obs[f"{n}.pos"] = self.q[n]
            obs[f"{n}.load"] = self.load[n]
        obs["overhead"] = np.full((16, 20, 3), (40, 120, 200), dtype=np.uint8)
        obs["overhead_depth"] = np.full((16, 20), 850, dtype=np.uint16)  # 0.85 m
        return obs

    def send_action(self, action: Any) -> Any:
        self.actions_received.append(action)
        if isinstance(action, dict):
            for n in self.joint_names:
                key = f"{n}.pos"
                if key in action:
                    self.q[n] = float(action[key])
        else:
            for n, v in zip(self.joint_names, action):
                self.q[n] = float(v)
        return action


class _FakeROS2Bus:
    """Deterministic in-memory ROS2 pub/sub transport implementing ROS2Transport."""

    def __init__(self) -> None:
        self.connected = False
        self.subs: dict[str, list[Any]] = {}
        self.published: list[tuple[str, str, Any]] = []
        self._pending: list[tuple[str, Any]] = []
        self.joint_state_names = ["j2", "j0", "j1", "gripper"]
        self.joint_positions = [0.0, 0.0, 0.0, 0.04]
        self.joint_efforts = [0.1, 0.1, 0.1, 0.05]

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def subscribe(self, topic: str, msg_type: str, callback: Any) -> Any:
        del msg_type
        self.subs.setdefault(topic, []).append(callback)
        return callback

    def enqueue(self, topic: str, msg: Any) -> None:
        self._pending.append((topic, msg))

    def emit_now(self, topic: str, msg: Any) -> None:
        for cb in self.subs.get(topic, []):
            cb(msg)

    def spin_once(self, timeout_s: float = 0.0) -> None:
        del timeout_s
        while self._pending:
            topic, msg = self._pending.pop(0)
            self.emit_now(topic, msg)

    def publish(self, topic: str, msg_type: str, payload: Any) -> None:
        self.published.append((topic, msg_type, payload))
        # Echo back updated joint positions on /joint_states.
        if msg_type == "JointTrajectory" and isinstance(payload, dict):
            by_name = dict(zip(payload["joint_names"], payload["positions"]))
            self.joint_positions = [
                float(by_name.get(n, old))
                for n, old in zip(self.joint_state_names, self.joint_positions)
            ]
            self.enqueue(
                "/joint_states",
                SimpleNamespace(
                    name=list(self.joint_state_names),
                    position=list(self.joint_positions),
                    velocity=[0.0] * len(self.joint_positions),
                    effort=list(self.joint_efforts),
                ),
            )


class _FakeManiSkillEnv:
    """Minimal Gymnasium-like ManiSkill 3.0 RGB-D environment for offline HAL tests."""

    def __init__(self) -> None:
        self.action_space = SimpleNamespace(
            shape=(8,),
            low=np.array([-3.0] * 7 + [-1.0], dtype=np.float32),
            high=np.array([3.0] * 7 + [1.0], dtype=np.float32),
        )
        self.qpos = np.array([0.0, -0.3, 0.0, -1.8, 0.0, 1.5, 0.7, 0.04, 0.04], dtype=np.float32)
        self.qvel = np.zeros(9, dtype=np.float32)
        self.actions: list[np.ndarray] = []
        self.closed = False
        self.steps = 0

    def _obs(self) -> dict[str, Any]:
        # Camera at (0, 0, 0.9) looking straight down -Z_world.
        T_world_cam_cv = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.9],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        # World-to-cam in OpenCV:
        T_cam_world_cv = np.linalg.inv(T_world_cam_cv).astype(np.float32)
        # Cam-to-world in OpenGL: T_world_cam_cv @ diag(1, -1, -1, 1)
        T_cam2world_gl = (T_world_cam_cv @ np.diag([1.0, -1.0, -1.0, 1.0])).astype(np.float32)
        K = np.array([[60.0, 0.0, 15.5], [0.0, 60.0, 11.5], [0.0, 0.0, 1.0]], dtype=np.float32)

        rgb = np.full((1, 24, 32, 3), (90, 140, 180), dtype=np.uint8)
        depth_mm = np.full((1, 24, 32, 1), 900, dtype=np.int16)  # 0.9 m in mm
        depth_mm[0, 0, 0, 0] = 0  # missing return
        depth_f = np.full((1, 24, 32, 1), 0.75, dtype=np.float32)

        return {
            "agent": {
                "qpos": self.qpos[None, :].copy(),
                "qvel": self.qvel[None, :].copy(),
            },
            "sensor_data": {
                "base_camera": {"rgb": rgb, "depth": depth_mm},
                "hand_camera": {"rgb": rgb, "depth": depth_f},
            },
            "sensor_param": {
                "base_camera": {
                    "intrinsic_cv": K[None, :, :],
                    "extrinsic_cv": T_cam_world_cv[None, :3, :],
                },
                "hand_camera": {
                    "intrinsic_cv": K[None, :, :],
                    "cam2world_gl": T_cam2world_gl[None, :, :],
                },
            },
            "sim_privileged_state": {"object_pose": np.eye(4)},
        }

    def reset(self, *, seed: int | None = None):
        del seed
        self.steps = 0
        return self._obs(), {"success": np.array([False])}

    def step(self, action: np.ndarray):
        act = np.asarray(action, dtype=np.float32).reshape(-1)
        self.actions.append(act.copy())
        self.qpos[:7] = act[:7]
        finger = float(np.clip((act[7] + 1.0) * 0.02, 0.0, 0.04))
        self.qpos[7] = finger
        self.qpos[8] = finger
        self.steps += 1
        success = self.steps >= 2
        return self._obs(), np.array([1.0 if success else 0.0]), False, False, {"success": np.array([success])}

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# 1. Lazy import guarantee
# ---------------------------------------------------------------------------


def test_lazy_imports_require_no_sim_or_hardware_packages():
    import rua.hardware as hw_pkg
    import rua.sim as sim_pkg

    # Access every exported symbol without instantiating live sim/ROS2 backends.
    assert sim_pkg.RealisticDepthNoise is not None
    assert sim_pkg.DepthNoiseConfig is not None
    assert sim_pkg.MuJoCoHAL is not None
    assert sim_pkg.ManiSkillHAL is not None
    assert hw_pkg.SafetyLimits is not None
    assert hw_pkg.SafetyWatchdog is not None
    assert hw_pkg.LeRobotHAL is not None
    assert hw_pkg.ROS2HAL is not None

    forbidden_loaded = {
        "mujoco",
        "mani_skill",
        "gymnasium",
        "torch",
        "cv2",
        "rclpy",
        "sensor_msgs",
        "trajectory_msgs",
        "lerobot",
    }
    assert forbidden_loaded.isdisjoint(sys.modules.keys())


# ---------------------------------------------------------------------------
# 2. RealisticDepthNoise tests
# ---------------------------------------------------------------------------


def test_depth_noise_determinism_and_presets():
    from rua.sim import DepthNoiseConfig, RealisticDepthNoise

    depth = np.full((64, 64), 1.0, dtype=np.float32)
    depth[:, 32:] = 1.8
    rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
    extr = np.eye(4, dtype=np.float64)

    # Clean preset preserves valid finite depths identically.
    clean = RealisticDepthNoise("clean", seed=123)
    np.testing.assert_array_equal(clean.apply_depth(depth), depth)
    np.testing.assert_array_equal(clean.apply_rgb(rgb), rgb)
    np.testing.assert_array_equal(clean.apply_extrinsics(extr), extr)

    # Same seed -> bit-identical outputs for realsense_d435 and noisy_tof.
    for preset in ("realsense_d435", "noisy_tof"):
        n1 = RealisticDepthNoise(preset, seed=42)
        n2 = RealisticDepthNoise(preset, seed=42)
        n3 = RealisticDepthNoise(preset, seed=99)

        d1 = n1.apply_depth(depth)
        d2 = n2.apply_depth(depth)
        d3 = n3.apply_depth(depth)
        assert d1.dtype == np.float32
        np.testing.assert_array_equal(d1, d2)
        assert not np.array_equal(d1, d3)

        r1, r2 = n1.apply_rgb(rgb), n2.apply_rgb(rgb)
        np.testing.assert_array_equal(r1, r2)

        e1, e2 = n1.apply_extrinsics(extr), n2.apply_extrinsics(extr)
        np.testing.assert_array_equal(e1, e2)

    with pytest.raises(ValueError, match="Unknown depth noise preset"):
        DepthNoiseConfig.from_preset("unknown_sensor")


def test_depth_noise_quadratic_scaling_with_depth():
    from rua.sim import DepthNoiseConfig, RealisticDepthNoise

    cfg = DepthNoiseConfig(
        sigma0_m=0.0012,
        k_quad_inv_m=0.003,
        flying_pixel_prob=0.0,
        flying_pixel_std_m=0.0,
        edge_dropout_prob=0.0,
        random_dropout_prob=0.0,
        min_depth_m=0.05,
        max_depth_m=5.0,
    )
    noise = RealisticDepthNoise(cfg, seed=7)

    stds = []
    for z in (0.5, 1.5, 3.0):
        plane = np.full((256, 256), z, dtype=np.float32)
        noisy = noise.apply_depth(plane)
        assert np.all(noisy > 0.0)
        empirical_std = float(np.std(noisy - z))
        expected_std = cfg.sigma0_m + cfg.k_quad_inv_m * (z ** 2)
        assert abs(empirical_std - expected_std) / expected_std < 0.05
        stds.append(empirical_std)

    assert stds[0] < stds[1] < stds[2]
    # Confirm super-linear (quadratic) growth ratio: sigma(3.0)/sigma(0.5) >> 6.
    assert (stds[2] - cfg.sigma0_m) / (stds[0] - cfg.sigma0_m) > 25.0


def test_depth_noise_edge_flying_pixels_dropout_and_nonnegativity():
    from rua.sim import DepthNoiseConfig, RealisticDepthNoise

    cfg = DepthNoiseConfig(
        sigma0_m=0.001,
        k_quad_inv_m=0.002,
        edge_thresh_m=0.02,
        flying_pixel_prob=0.5,
        flying_pixel_std_m=0.01,
        edge_dropout_prob=0.35,
        random_dropout_prob=0.01,
        min_depth_m=0.10,
        max_depth_m=3.5,
    )
    noise = RealisticDepthNoise(cfg, seed=11)

    depth = np.full((200, 100), 0.60, dtype=np.float32)
    depth[:, 50:] = 1.60
    # Inject invalid entries (NaN, Inf, negative, out of range) to verify sanitization.
    depth[0, 0] = np.nan
    depth[0, 1] = np.inf
    depth[0, 2] = -0.5
    depth[0, 3] = 9.0

    noisy = noise.apply_depth(depth)
    assert noisy.dtype == np.float32
    assert np.isfinite(noisy).all()
    assert float(noisy.min()) >= 0.0
    assert noisy[0, 0] == 0.0 and noisy[0, 1] == 0.0 and noisy[0, 2] == 0.0 and noisy[0, 3] == 0.0

    # Edge columns (49 and 50) should have much higher dropout than uniform interior.
    edge_strip = noisy[2:, 49:51]
    interior = noisy[2:, 10:40]
    edge_drop_rate = float(np.mean(edge_strip == 0.0))
    interior_drop_rate = float(np.mean(interior == 0.0))
    assert edge_drop_rate > 0.20
    assert edge_drop_rate > interior_drop_rate * 5.0

    # Flying pixels on the discontinuity should lie strictly between 0.68 and 1.52 m.
    valid_edge = edge_strip[edge_strip > 0.0]
    flying = valid_edge[(valid_edge > 0.68) & (valid_edge < 1.52)]
    assert flying.size > 30


def test_depth_noise_extrinsic_orthogonality_and_frame_immutability():
    from rua.sim import DepthNoiseConfig, RealisticDepthNoise

    cfg = DepthNoiseConfig.from_preset(
        "realsense_d435",
        extrinsic_pos_std_m=0.005,
        extrinsic_rot_std_deg=1.5,
        brightness=0.05,
        noise_std=3.0,
    )
    noise = RealisticDepthNoise(cfg, seed=21)

    base_extr = np.array(
        [
            [1.0, 0.0, 0.0, 0.4],
            [0.0, -1.0, 0.0, -0.1],
            [0.0, 0.0, -1.0, 0.85],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    for _ in range(15):
        T = noise.apply_extrinsics(base_extr)
        R = T[:3, :3]
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert abs(float(np.linalg.det(R)) - 1.0) < 1e-12
        np.testing.assert_array_equal(T[3, :], [0.0, 0.0, 0.0, 1.0])
        assert not np.allclose(T, base_extr)

    raw_frame = CameraFrame(
        name="front",
        rgb=np.full((32, 48, 3), 120, dtype=np.uint8),
        depth_m=np.full((32, 48), 0.9, dtype=np.float32),
        intrinsics=np.eye(3),
        extrinsics=base_extr,
        frame="world",
        timestamp_ns=100,
    )
    noisy_frame = noise(raw_frame)
    assert isinstance(noisy_frame, CameraFrame)
    assert noisy_frame.name == "front"
    assert noisy_frame.timestamp_ns == 100
    assert not noisy_frame.depth_m.flags.writeable
    assert not noisy_frame.rgb.flags.writeable
    assert not noisy_frame.extrinsics.flags.writeable


# ---------------------------------------------------------------------------
# 3. Pure-NumPy MuJoCoHAL math helpers (zero mujoco package needed locally)
# ---------------------------------------------------------------------------


def test_mujoco_camera_and_wiring_math_helpers():
    from rua.sim.mujoco_hal import (
        apply_wiring_scramble,
        gl_to_cv_extrinsics,
        intrinsics_from_fovy,
        lookat_quat,
        lookat_xyaxes,
        quat_to_rotmat,
        rotmat_to_quat,
    )

    # Overhead OpenGL identity camera looking down -Z_world converts to OpenCV diag(1,-1,-1).
    T_cv = gl_to_cv_extrinsics(np.array([0.0, 0.0, 0.8]), np.eye(3))
    expected = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.8],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    np.testing.assert_allclose(T_cv, expected, atol=1e-12)
    assert abs(float(np.linalg.det(T_cv[:3, :3])) - 1.0) < 1e-12

    K = intrinsics_from_fovy(64, 48, 60.0)
    assert K.shape == (3, 3)
    assert K[0, 0] == pytest.approx(K[1, 1])
    assert K[0, 2] == pytest.approx(31.5)
    assert K[1, 2] == pytest.approx(23.5)

    # Look-at axes produce right-handed OpenGL basis with -Z_gl pointing at target.
    cam_pos = np.array([1.0, -0.5, 0.6])
    target = np.array([0.5, 0.0, 0.1])
    xy = lookat_xyaxes(cam_pos, target)
    x_gl, y_gl = xy[:3], xy[3:]
    z_gl = np.cross(x_gl, y_gl)
    desired_fwd = (target - cam_pos) / np.linalg.norm(target - cam_pos)
    np.testing.assert_allclose(-z_gl, desired_fwd, atol=1e-12)
    R_gl = np.column_stack([x_gl, y_gl, z_gl])
    np.testing.assert_allclose(quat_to_rotmat(rotmat_to_quat(R_gl)), R_gl, atol=1e-12)
    np.testing.assert_allclose(quat_to_rotmat(lookat_quat(cam_pos, target)), R_gl, atol=1e-12)

    # Wiring scramble routes logical channels to permuted physical channels with sign & gain.
    scrambled = apply_wiring_scramble(
        np.array([1.0, 2.0, 3.0]),
        perm=np.array([2, 0, 1]),
        signs=np.array([-1.0, 1.0, -1.0]),
        gains=np.array([0.5, 2.0, 1.0]),
    )
    np.testing.assert_allclose(scrambled, [4.0, -3.0, -0.5])


# ---------------------------------------------------------------------------
# 4. ManiSkillHAL zero-privilege RGB-D & eval status tests (via env_factory DI)
# ---------------------------------------------------------------------------


def test_maniskill_hal_zero_privilege_rgbd_and_eval_status():
    from rua.sim import ManiSkillHAL

    fake_env = _FakeManiSkillEnv()
    hal = ManiSkillHAL(
        "PickCube-v1",
        noise="realsense_d435",
        env_factory=lambda: fake_env,
        seed=5,
    )
    assert isinstance(hal, RobotHAL)
    assert not hasattr(hal, "env")

    obs0 = hal.reset(seed=5)
    assert type(obs0) is RobotObservation
    assert hal.capabilities.dof == 9
    assert hal.capabilities.live_physics is True
    assert hal.capabilities.has_depth is True
    assert hal.action_dim == 8
    assert obs0.q.shape == (9,)
    assert obs0.dq.shape == (9,)
    assert obs0.gripper_width_m is not None
    assert obs0.gripper_width_m[0] == pytest.approx(0.08, abs=1e-6)
    assert len(obs0.cameras) == 2

    # Both extrinsic_cv and cam2world_gl convert to identical right-handed OpenCV T_world_cam.
    expected_T = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.9],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    for cam in obs0.cameras:
        assert cam.depth_m.dtype == np.float32
        assert cam.rgb.dtype == np.uint8
        assert not cam.depth_m.flags.writeable
        np.testing.assert_allclose(cam.extrinsics, expected_T, atol=1e-5)
        assert abs(float(np.linalg.det(cam.extrinsics[:3, :3])) - 1.0) < 1e-6
    # Base camera int16 900mm converted to ~0.9m with pixel (0,0) remaining 0.0 missing return.
    base_cam = obs0.cameras[0]
    assert base_cam.depth_m[0, 0] == 0.0
    valid_vals = base_cam.depth_m[base_cam.depth_m > 0.0]
    assert 0.85 < float(np.median(valid_vals)) < 0.95

    assert hal.last_eval_status()["success"] is False

    # Step with 8-DoF native action and 9-DoF qpos-length action.
    obs1 = hal.step(np.array([0.1, -0.2, 0.0, -1.5, 0.0, 1.2, 0.5, -1.0]), mode="joint_pos")
    assert obs1.gripper_width_m[0] == pytest.approx(0.0, abs=1e-6)
    assert hal.last_eval_status()["success"] is False

    obs2 = hal.step(np.array([0.2, -0.2, 0.0, -1.5, 0.0, 1.2, 0.5, 0.04, 0.04]), mode="joint_pos")
    assert obs2.gripper_width_m[0] == pytest.approx(0.08, abs=1e-6)
    assert hal.last_eval_status()["success"] is True
    assert hal.last_eval_status()["step_count"] == 2
    assert not hasattr(obs2, "success")

    # Joint-delta mode works for 8-DoF native action as well.
    obs3 = hal.step(np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]), mode="joint_delta")
    assert obs3.q[0] == pytest.approx(0.3, abs=1e-5)
    assert obs3.gripper_width_m[0] == pytest.approx(0.04, abs=1e-5)

    hal.close()
    assert fake_env.closed


def test_maniskill_hal_uncalibrated_camera_option():
    from rua.sim import ManiSkillHAL

    hal = ManiSkillHAL(
        "PickSingleYCB-v1",
        noise="clean",
        expose_extrinsics=False,
        env_factory=_FakeManiSkillEnv,
    )
    obs = hal.reset(seed=1)
    assert all(cam.extrinsics is None for cam in obs.cameras)
    hal.close()


def test_maniskill_native_raster_uses_opencv_pixel_centres():
    from rua.sim import ManiSkillHAL

    raw = _FakeManiSkillEnv()._obs()
    camera = raw["sensor_param"]["base_camera"]["intrinsic_cv"]
    camera[0, :2, 2] = [16.0, 12.0]
    hal = ManiSkillHAL(noise="clean")
    obs = hal._extract_observation(raw, 0)
    np.testing.assert_allclose(obs.cameras[0].intrinsics[:2, 2], [15.5, 11.5])
    np.testing.assert_allclose(camera[0, :2, 2], [16.0, 12.0])
    hal.close()


def _audit_actor(xyz):
    return SimpleNamespace(
        pose=SimpleNamespace(
            p=np.array([xyz], dtype=float),
            q=np.array([[1.0, 0, 0, 0]]),
        ),
        linear_velocity=np.array([[0.1, 0, 0]]),
        angular_velocity=np.array([[0, 0.1, 0]]),
    )


@pytest.mark.parametrize("use_goal_site", [True, False])
def test_maniskill_delivery_goal_is_independent_of_privileged_actor(use_goal_site):
    from rua.sim import ManiSkillHAL

    class GuardedActor:
        @property
        def pose(self):
            raise AssertionError("Sensor and delivery paths must not read the pick object")

    fake = _FakeManiSkillEnv()
    dest = [0.11, -0.07, 0.23]
    env = fake.unwrapped = SimpleNamespace(cube=GuardedActor())
    if use_goal_site:
        env.goal_site = _audit_actor(dest)
    else:
        env.goal_pos = np.array([dest])
    hal = ManiSkillHAL("PickCube-v1", noise="clean", env_factory=lambda: fake)
    assert hal.task_goal_xyz() is None
    with pytest.raises(RuntimeError, match="Reset"):
        hal._ground_truth_audit()
    obs = hal.reset(seed=4)
    goal = hal.task_goal_xyz()
    np.testing.assert_allclose(goal, dest)
    goal[0] = 99.0
    np.testing.assert_allclose(hal.task_goal_xyz(), dest)
    obs1 = hal.step(obs.q)
    assert hal.observe() is obs1
    assert not hasattr(obs1, "objects") and not hasattr(obs1, "target_xyz_m")
    env.cube = _audit_actor([0.01, 0.02, 0.02])
    snapshot = hal._ground_truth_audit()
    assert snapshot["step_count"] == 1 and snapshot["sim_time_s"] == pytest.approx(0.05)
    assert snapshot["object_name"] == "cube"
    np.testing.assert_allclose(snapshot["target_xyz_m"], dest)
    cube = snapshot["objects"]["cube"]
    np.testing.assert_allclose(cube["quat"], [1, 0, 0, 0])
    np.testing.assert_allclose(cube["linvel"], [0.1, 0, 0])
    np.testing.assert_allclose(cube["angvel"], [0, 0.1, 0])
    cube["pos"][0] = -42
    np.testing.assert_allclose(env.cube.pose.p, [[0.01, 0.02, 0.02]])
    assert fake.steps == 1
    hal.close()


def test_maniskill_stack_support_is_audit_only_and_ycb_model_is_recorded():
    from rua.sim import ManiSkillHAL

    stack = _FakeManiSkillEnv()
    stack.unwrapped = SimpleNamespace(
        cubeA=_audit_actor([0.01, 0.02, 0.02]),
        cubeB=_audit_actor([0.15, 0.08, 0.02]),
        cube_half_size=np.full(3, 0.02),
    )
    hal = ManiSkillHAL("StackCube-v1", noise="clean", env_factory=lambda: stack)
    hal.reset(seed=2)
    assert hal.task_goal_xyz() is None
    snapshot = hal._ground_truth_audit()
    assert snapshot["object_name"] == "cubeA"
    assert set(snapshot["objects"]) == {"cubeA", "cubeB"}
    np.testing.assert_allclose(snapshot["target_xyz_m"], [0.15, 0.08, 0.06])
    np.testing.assert_allclose(snapshot["objects"]["cubeB"]["pos"], [0.15, 0.08, 0.02])
    hal.close()

    ycb = _FakeManiSkillEnv()
    ycb.unwrapped = SimpleNamespace(
        obj=_audit_actor([0.04, -0.02, 0.1]),
        goal_site=_audit_actor([0.09, -0.07, 0.28]),
        _objs=[SimpleNamespace(name="013_apple-0")],
    )
    hal = ManiSkillHAL("PickSingleYCB-v1", noise="clean", env_factory=lambda: ycb)
    obs = hal.reset(seed=11)
    snapshot = hal._ground_truth_audit()
    assert snapshot["object_name"] == "obj" and snapshot["model_id"] == "013_apple"
    np.testing.assert_allclose(hal.task_goal_xyz(), [0.09, -0.07, 0.28])
    assert not hasattr(obs, "model_id")
    hal.close()


def test_maniskill_joint_targets_use_normalized_controller_drive_limits():
    from rua.sim import ManiSkillHAL

    fake = _FakeManiSkillEnv()
    config = SimpleNamespace(normalize_action=True, use_delta=False, lower=-0.01, upper=0.04)
    fake.unwrapped = SimpleNamespace(agent=SimpleNamespace(
        controller=SimpleNamespace(controllers={"gripper": SimpleNamespace(config=config)})
    ))
    hal = ManiSkillHAL(noise="clean", env_factory=lambda: fake)
    q = hal.reset(seed=3).q.copy()
    q[-2:] = 0.02
    hal.step(q)
    assert fake.actions[-1][-1] == pytest.approx(0.2)
    q[-2:] = 0.0
    hal.step(q)
    assert fake.actions[-1][-1] == pytest.approx(-0.6)
    hal.close()


# ---------------------------------------------------------------------------
# 5. SafetyWatchdog tests
# ---------------------------------------------------------------------------


def test_safety_watchdog_position_velocity_and_accel_clamps():
    from rua.hardware import SafetyLimits, SafetyWatchdog

    raw = _DeterministicJointHAL(dof=3, control_hz=20.0)  # dt = 0.05s
    now = [1_000_000_000]
    limits = SafetyLimits(
        q_min=np.array([-1.0, -0.5, 0.0]),
        q_max=np.array([1.0, 0.5, 0.08]),
        max_joint_vel_rad_s=1.0,       # max_dq = 0.05 rad/tick
        max_joint_accel_rad_s2=10.0,   # max_dv = 0.5 rad/s per tick -> first tick dq = 0.025
        heartbeat_timeout_s=1.0,
    )
    wd = SafetyWatchdog(raw, limits, clock_ns=lambda: now[0], control_hz=20.0)
    assert isinstance(wd, RobotHAL)
    wd.reset()

    # Request out-of-bounds large jump [5.0, -3.0, 0.5].
    now[0] += 50_000_000
    obs1 = wd.step(np.array([5.0, -3.0, 0.5]))
    # Tick 1 from rest: accel limits speed to 0.5 rad/s -> dq = 0.025 rad.
    np.testing.assert_allclose(obs1.q, [0.025, -0.025, 0.025], atol=1e-9)

    # Tick 2: speed ramps to 1.0 rad/s (vel ceiling) -> dq = 0.05 rad, jaw clamps at 0.075.
    now[0] += 50_000_000
    obs2 = wd.step(np.array([5.0, -3.0, 0.5]))
    np.testing.assert_allclose(obs2.q, [0.075, -0.075, 0.075], atol=1e-9)

    # Tick 3: jaw hits hard upper bound 0.08, arm joints stay capped at 0.05 rad/tick.
    now[0] += 50_000_000
    obs3 = wd.step(np.array([5.0, -3.0, 0.5]))
    np.testing.assert_allclose(obs3.q, [0.125, -0.125, 0.08], atol=1e-9)

    trip_kinds = {t.kind for t in wd.trips}
    assert {"position_clamped", "acceleration_clamped", "velocity_clamped"} <= trip_kinds
    wd.close()


def test_safety_watchdog_effort_cutoff_estop():
    from rua.hardware import SafetyLimits, SafetyWatchdog

    raw = _DeterministicJointHAL(dof=3, control_hz=20.0)
    now = [0]
    wd = SafetyWatchdog(
        raw,
        SafetyLimits(
            max_joint_vel_rad_s=5.0,
            max_joint_accel_rad_s2=None,
            max_effort=2.0,
            heartbeat_timeout_s=1.0,
        ),
        clock_ns=lambda: now[0],
        control_hz=20.0,
    )
    wd.reset()

    # Normal step under effort threshold succeeds.
    raw.next_effort = np.array([0.5, 0.5, 0.5])
    now[0] += 50_000_000
    obs1 = wd.step(np.array([0.1, 0.0, 0.0]))
    np.testing.assert_allclose(obs1.q, [0.1, 0.0, 0.0])
    assert not wd.estop_active

    # Effort spike trips soft E-stop immediately after step.
    raw.next_effort = np.array([0.2, 4.5, 0.1])
    now[0] += 50_000_000
    obs2 = wd.step(np.array([0.2, 0.1, 0.0]))
    assert wd.estop_active
    assert wd.estop_reason == "effort_limit"
    assert any(t.kind == "effort_limit" for t in wd.trips)

    # Subsequent commands must hold obs2.q and refuse to move toward unsafe target.
    raw.next_effort = np.zeros(3)
    now[0] += 50_000_000
    obs3 = wd.step(np.array([0.9, 0.9, 0.9]))
    np.testing.assert_allclose(obs3.q, obs2.q)

    # Explicit clear_estop restores motion.
    wd.clear_estop()
    assert not wd.estop_active
    now[0] += 50_000_000
    obs4 = wd.step(np.array([0.25, 0.1, 0.0]))
    np.testing.assert_allclose(obs4.q, [0.25, 0.1, 0.0])
    wd.close()


def test_safety_watchdog_heartbeat_timeout():
    from rua.hardware import SafetyLimits, SafetyWatchdog

    raw = _DeterministicJointHAL(dof=2, control_hz=20.0)
    now = [10_000_000_000]
    wd = SafetyWatchdog(
        raw,
        SafetyLimits(
            max_joint_vel_rad_s=10.0,
            max_joint_accel_rad_s2=None,
            heartbeat_timeout_s=0.25,
        ),
        clock_ns=lambda: now[0],
        control_hz=20.0,
    )
    wd.reset()

    now[0] += 50_000_000
    obs1 = wd.step(np.array([0.2, 0.1]))
    np.testing.assert_allclose(obs1.q, [0.2, 0.1])
    assert not wd.estop_active

    # Stall beyond heartbeat_timeout_s (0.40s > 0.25s).
    now[0] += 400_000_000
    obs2 = wd.step(np.array([0.5, 0.5]))
    assert wd.estop_active
    assert wd.estop_reason == "heartbeat_timeout"
    assert any(t.kind == "heartbeat_timeout" for t in wd.trips)
    # Must hold prior safe pose instead of moving to [0.5, 0.5].
    np.testing.assert_allclose(obs2.q, [0.2, 0.1])
    wd.close()


def test_safety_watchdog_workspace_geofence():
    from rua.hardware import SafetyLimits, SafetyWatchdog

    raw = _DeterministicJointHAL(dof=3, control_hz=20.0)
    now = [0]
    # Trivial Cartesian FK: ee_xyz == q.
    wd = SafetyWatchdog(
        raw,
        SafetyLimits(
            max_joint_vel_rad_s=10.0,
            max_joint_accel_rad_s2=None,
            workspace_min=np.array([-0.5, -0.5, 0.0]),
            workspace_max=np.array([0.5, 0.5, 0.6]),
            heartbeat_timeout_s=1.0,
        ),
        fk_fn=lambda q: q,
        clock_ns=lambda: now[0],
        control_hz=20.0,
    )
    wd.reset()

    # In-bounds move succeeds.
    now[0] += 50_000_000
    obs1 = wd.step(np.array([0.2, 0.1, 0.3]))
    np.testing.assert_allclose(obs1.q, [0.2, 0.1, 0.3])

    # Out-of-bounds move (z = -0.1 < 0.0) is blocked and holds safe pose.
    now[0] += 50_000_000
    obs2 = wd.step(np.array([0.2, 0.1, -0.1]))
    np.testing.assert_allclose(obs2.q, [0.2, 0.1, 0.3])
    assert any(t.kind == "geofence_violation" for t in wd.trips)
    wd.close()


def test_safety_watchdog_smooth_park_and_close():
    from rua.hardware import SafetyLimits, SafetyWatchdog

    now = [0]
    dummy = DummyTableHAL(dof=4, control_hz=20.0, clock_ns=lambda: now[0])
    raw = _DeterministicJointHAL(dof=4, control_hz=20.0)
    limits = SafetyLimits(
        q_min=np.array([-2.0, -2.0, -2.0, 0.0]),
        q_max=np.array([2.0, 2.0, 2.0, 0.08]),
        max_joint_vel_rad_s=2.0,
        max_joint_accel_rad_s2=None,
        heartbeat_timeout_s=1.0,
    )
    wd = SafetyWatchdog(raw, limits, clock_ns=lambda: now[0], control_hz=20.0)
    wd.reset()
    for _ in range(12):
        now[0] += 50_000_000
        wd.step(np.array([1.0, -0.8, 0.6, 0.06]))
    assert np.allclose(raw.observe().q, [1.0, -0.8, 0.6, 0.06])

    park_q = np.array([0.0, 0.2, -0.2, 0.04])
    history = wd.park_and_close(park_q=park_q, steps=20)
    assert len(history) == 20
    assert raw.closed
    np.testing.assert_allclose(history[-1].q, park_q, atol=1e-6)
    # Check smooth per-step increments respect velocity ceiling (2.0 * 0.05 = 0.10 rad/step).
    qs = np.array([o.q for o in history])
    diffs = np.abs(np.diff(qs, axis=0))
    assert float(diffs.max()) <= 0.10 + 1e-6
    dummy.close()


# ---------------------------------------------------------------------------
# 6. LeRobotHAL tests
# ---------------------------------------------------------------------------


def test_lerobot_hal_full_lifecycle_and_safety():
    from rua.hardware import CameraMeta, LeRobotHAL, SafetyLimits, SafetyWatchdog

    fake_robot = _FakeLeRobot(("shoulder", "elbow", "wrist", "gripper"))
    now = [1_000_000_000]
    K = np.array([[100.0, 0.0, 9.5], [0.0, 100.0, 7.5], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    hal = LeRobotHAL(
        fake_robot,
        joint_names=("shoulder", "elbow", "wrist", "gripper"),
        camera_meta=[
            CameraMeta(
                name="overhead",
                intrinsics=K,
                extrinsics=T,
                frame="world",
                depth_scale=0.001,
            )
        ],
        safety_limits=SafetyLimits(
            q_min=np.array([-1.5, -1.5, -1.5, 0.0]),
            q_max=np.array([1.5, 1.5, 1.5, 0.08]),
            max_joint_vel_rad_s=2.0,
            max_joint_accel_rad_s2=None,
            max_effort=5.0,
            heartbeat_timeout_s=0.5,
        ),
        control_hz=20.0,
        clock_ns=lambda: now[0],
    )
    assert isinstance(hal, RobotHAL)
    assert isinstance(hal, SafetyWatchdog)

    obs0 = hal.reset()
    assert fake_robot.connect_calls == 1
    assert type(obs0) is RobotObservation
    assert obs0.q.shape == (4,)
    assert obs0.effort is not None
    assert obs0.gripper_width_m is not None
    assert len(obs0.cameras) == 1
    cam = obs0.cameras[0]
    assert cam.name == "overhead"
    assert cam.depth_m.dtype == np.float32
    assert float(cam.depth_m[0, 0]) == pytest.approx(0.85, abs=1e-4)
    np.testing.assert_allclose(cam.intrinsics, K)
    np.testing.assert_allclose(cam.extrinsics, T)
    # Strict immutability check on RobotObservation and CameraFrame.
    for record in (obs0, cam):
        with pytest.raises(FrozenInstanceError):
            record.timestamp_ns = 0
        for f in fields(record):
            val = getattr(record, f.name)
            if isinstance(val, np.ndarray):
                assert not val.flags.writeable

    # Large step is clamped to velocity limit (2.0 * 0.05 = 0.10 rad) and jaw upper bound 0.08.
    now[0] += 50_000_000
    obs1 = hal.step(np.array([2.0, -2.0, 0.05, 0.2]), mode="joint_pos")
    np.testing.assert_allclose(obs1.q, [0.10, -0.10, 0.05, 0.08], atol=1e-9)
    assert any(t.kind == "velocity_clamped" for t in hal.trips)
    assert any(t.kind == "position_clamped" for t in hal.trips)

    # Delta step works cleanly.
    now[0] += 50_000_000
    obs2 = hal.step(np.array([0.05, 0.05, 0.0, -0.02]), mode="joint_delta")
    np.testing.assert_allclose(obs2.q, [0.15, -0.05, 0.05, 0.06], atol=1e-9)

    # Observe reflects live state without modifying commands.
    now[0] += 10_000_000
    obs_peek = hal.observe()
    np.testing.assert_allclose(obs_peek.q, obs2.q)

    # Graceful park_and_close ramps smoothly to park pose and disconnects.
    park_hist = hal.park_and_close(park_q=np.array([0.0, 0.0, 0.0, 0.04]), steps=10)
    assert len(park_hist) == 10
    np.testing.assert_allclose(park_hist[-1].q, [0.0, 0.0, 0.0, 0.04], atol=1e-6)
    assert fake_robot.disconnect_calls == 1
    assert not fake_robot.is_connected


# ---------------------------------------------------------------------------
# 7. ROS2HAL tests
# ---------------------------------------------------------------------------


def test_ros2_hal_full_lifecycle_topics_and_safety():
    from rua.hardware import ROS2HAL, ROS2TopicConfig, ROS2Transport, SafetyLimits, SafetyWatchdog

    bus = _FakeROS2Bus()
    assert isinstance(bus, ROS2Transport)
    now = [5_000_000_000]
    extr = np.array(
        [
            [1.0, 0.0, 0.0, 0.3],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.9],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    topics = ROS2TopicConfig(
        camera_name="realsense",
        camera_extrinsics=extr,
        depth_scale=0.001,
    )
    hal = ROS2HAL(
        topics=topics,
        joint_names=("j0", "j1", "j2", "gripper"),
        transport=bus,
        safety_limits=SafetyLimits(
            q_min=np.array([-2.0, -2.0, -2.0, 0.0]),
            q_max=np.array([2.0, 2.0, 2.0, 0.08]),
            max_joint_vel_rad_s=2.0,
            max_joint_accel_rad_s2=None,
            heartbeat_timeout_s=0.5,
        ),
        control_hz=20.0,
        gripper_index=3,
        clock_ns=lambda: now[0],
    )
    assert isinstance(hal, RobotHAL)
    assert isinstance(hal, SafetyWatchdog)

    # Seed initial ROS2 topic messages (note BGR8 encoding & out-of-order JointState).
    bgr = np.zeros((12, 16, 3), dtype=np.uint8)
    bgr[..., 0] = 10   # B
    bgr[..., 1] = 80   # G
    bgr[..., 2] = 220  # R
    depth_u16 = np.full((12, 16), 1250, dtype=np.uint16)  # 1.25 m
    K_flat = [120.0, 0.0, 7.5, 0.0, 120.0, 5.5, 0.0, 0.0, 1.0]

    bus.enqueue(
        "/joint_states",
        SimpleNamespace(
            name=["j2", "j0", "j1", "gripper"],
            position=[0.3, 0.1, 0.2, 0.04],
            velocity=[0.0, 0.0, 0.0, 0.0],
            effort=[0.3, 0.1, 0.2, 0.05],
        ),
    )
    bus.enqueue(
        "/camera/color/image_raw",
        SimpleNamespace(height=12, width=16, encoding="bgr8", data=bgr.tobytes()),
    )
    bus.enqueue(
        "/camera/aligned_depth_to_color/image_raw",
        SimpleNamespace(height=12, width=16, encoding="16UC1", data=depth_u16.tobytes()),
    )
    bus.enqueue("/camera/color/camera_info", SimpleNamespace(k=K_flat))

    obs0 = hal.reset()
    assert bus.connected
    # JointState must be reordered to ("j0", "j1", "j2", "gripper").
    np.testing.assert_allclose(obs0.q, [0.1, 0.2, 0.3, 0.04])
    np.testing.assert_allclose(obs0.effort, [0.1, 0.2, 0.3, 0.05])
    assert obs0.gripper_width_m[0] == pytest.approx(0.04)
    assert len(obs0.cameras) == 1
    cam = obs0.cameras[0]
    assert cam.name == "realsense"
    # BGR8 [10, 80, 220] decoded to RGB8 [220, 80, 10].
    np.testing.assert_array_equal(cam.rgb[0, 0], [220, 80, 10])
    assert float(cam.depth_m[0, 0]) == pytest.approx(1.25, abs=1e-4)
    np.testing.assert_allclose(cam.intrinsics, np.array(K_flat).reshape(3, 3))
    np.testing.assert_allclose(cam.extrinsics, extr)
    assert not obs0.q.flags.writeable
    assert not cam.rgb.flags.writeable
    assert not cam.depth_m.flags.writeable

    # Command a large jump -> SafetyWatchdog clamps velocity to 0.10 rad/tick.
    now[0] += 50_000_000
    obs1 = hal.step(np.array([1.0, 0.2, 0.3, 0.04]), mode="joint_pos")
    np.testing.assert_allclose(obs1.q, [0.2, 0.2, 0.3, 0.04], atol=1e-9)
    assert len(bus.published) == 1
    pub_topic, pub_type, pub_payload = bus.published[0]
    assert pub_topic == "/joint_trajectory_controller/joint_trajectory"
    assert pub_type == "JointTrajectory"
    assert pub_payload["joint_names"] == ["j0", "j1", "j2", "gripper"]
    np.testing.assert_allclose(pub_payload["positions"], [0.2, 0.2, 0.3, 0.04])

    # Delta step works and park_and_close cleanly disconnects transport.
    now[0] += 50_000_000
    obs2 = hal.step(np.array([0.0, -0.05, 0.0, -0.02]), mode="joint_delta")
    np.testing.assert_allclose(obs2.q, [0.2, 0.15, 0.3, 0.02], atol=1e-9)

    park_hist = hal.park_and_close(park_q=np.array([0.0, 0.0, 0.0, 0.04]), steps=10)
    assert len(park_hist) == 10
    np.testing.assert_allclose(park_hist[-1].q, [0.0, 0.0, 0.0, 0.04], atol=1e-6)
    assert not bus.connected


def test_gripper_aperture_interpolates_coupled_encoder_sweep_in_metres():
    from rua.sim.mujoco_hal import _aperture

    # The second hinge reverses while the other two continue closing.
    angles = np.array([[0.8, 0.3, 0.7], [0.4, -0.2, 0.3], [0.0, 0.0, 0.0]])
    gaps = np.array([0.003, 0.039, 0.085])
    for i, expected in enumerate([0.021, 0.062]):
        mid = (angles[i] + angles[i + 1]) / 2
        assert _aperture(mid, angles, gaps) == pytest.approx(expected)
    assert _aperture(angles[0], angles, gaps) == pytest.approx(0.003)
    assert _aperture(angles[-1], angles, gaps) == pytest.approx(0.085)


def test_same_length_joint_and_drive_orders_and_centered_scramble():
    from rua.sim.mujoco_hal import MuJoCoHAL

    # Three direct drives, with the two opposing slides wired in reverse order.
    hal = MuJoCoHAL.__new__(MuJoCoHAL)
    hal._model = SimpleNamespace(nu=3)
    hal._robot_joint_ids = [0, 1, 2]
    hal._drive_local = np.array([0, 2, 1])
    hal._direct = np.arange(3)
    hal._arm_act = np.array([0])
    hal._cables = np.empty(0, dtype=int)
    hal._bias = np.array([[0., 0., 0.], [0., -50., -1.], [0., -50., -1.]])
    hal._gain = np.array([1., 50., 50.])
    hal._gear = np.array([3.5, 2., -1.])
    hal._target_lo = np.array([-2., -0.04, 0.])
    hal._target_hi = np.array([2., 0., 0.04])
    hal._drive_reference = np.array([1.2, -0.04, 0.04])
    hal._ctrl_target = hal._drive_reference.copy()
    hal._configure_wiring([0], [-1.], [1.5])
    expected = [1.05, -0.02, 0.01]
    for cmd, space, mode in [
        ([1.3, 0.01, -0.02], "auto", "joint_pos"),
        ([1.3, -0.04, -0.01], "actuator", "joint_pos"),
        ([0.1, -0.03, 0.02], "joint", "joint_delta"),
        ([0.1, 0.04, 0.03], "actuator", "joint_delta"),
    ]:
        result = hal._map_action_to_ctrl(np.asarray(cmd), mode, action_space=space)
        np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "gain,offset,expected", [(0.04, 0., 191.25), (5.1, 5.1, 0.5)]
)
def test_cable_position_targets_use_transmission_length_and_native_gain(gain, offset, expected):
    from rua.sim.mujoco_hal import MuJoCoHAL

    hal = MuJoCoHAL.__new__(MuJoCoHAL)
    hal._model = SimpleNamespace(nu=2)
    hal._direct = np.array([0])
    hal._drive_local = np.array([0, -1])
    hal._cables = np.array([1])
    hal._motor_cables = np.empty(0, dtype=int)
    hal._gain = np.array([1., gain])
    hal._bias = np.array([[0., 0., 0.], [offset, -127.5, -3.]])
    hal._robot_qpos_adr = np.arange(4)
    hal._cable_data = SimpleNamespace(qpos=np.zeros(4), actuator_length=np.zeros(2))

    def transmission(model, data):
        # Two driver joints, one passive hinge, and non-unit tendon gear.
        data.actuator_length[1] = 2 * (0.5 * data.qpos[1] + 0.5 * data.qpos[3])

    hal._mj = SimpleNamespace(
        mj_kinematics=lambda m, d: None, mj_comPos=lambda m, d: None,
        mj_tendon=lambda m, d: None, mj_transmission=transmission,
    )
    result = hal._joint_targets(np.array([0.27, 0.025, -0.8, 0.035]))
    np.testing.assert_allclose(result, [0.27, expected])


def test_neutral_search_rejects_low_wrist_and_self_contact_deterministically():
    from rua.sim.mujoco_hal import MuJoCoHAL

    hal = MuJoCoHAL.__new__(MuJoCoHAL)
    hal._model = SimpleNamespace(
        nkey=0, nbody=3, body_parentid=np.array([0, 0, 1]), geom_bodyid=np.array([1, 2]),
        jnt_bodyid=np.array([1, 2]), jnt_limited=np.ones(2, dtype=bool),
        jnt_range=np.array([[-1., 1.], [-1., 1.]]),
    )
    hal._data = SimpleNamespace(qpos=np.zeros(2), xpos=np.zeros((3, 3)))
    hal._robot_joint_ids = [0, 1]
    hal._robot_qpos_adr = np.arange(2)
    hal._arm_joint_indices = (0, 1)
    hal._gripper_joint_local_idx = []
    hal._hands = hal._jaw_geoms = hal._morphologies = []
    hal._wrist_ids = [2]
    hal._table_top_z = 0.8
    hal._table_center_xy = (0.4, 0.)

    def forward(model, data):
        angle, lift = data.qpos
        data.xpos[2] = [angle, 0., 0.8 + lift]
        data.contact = ([SimpleNamespace(geom1=0, geom2=1, dist=-0.0415)]
                        if abs(angle) < 0.3 else [])

    hal._mj = SimpleNamespace(mj_resetData=lambda m, d: d.qpos.fill(0.), mj_forward=forward)
    q = hal._neutral_posture()
    np.testing.assert_array_equal(q, hal._neutral_posture())
    assert 0.3 <= abs(q[0]) <= 1.
    assert 0.12 <= q[1] <= 1.


def test_elastic_finger_torque_cap_preserves_damping_and_reduced_feedforward():
    from rua.sim.mujoco_hal import MuJoCoHAL

    hal = MuJoCoHAL.__new__(MuJoCoHAL)
    hal._model = SimpleNamespace(opt=SimpleNamespace(timestep=0.002))
    hal._data = SimpleNamespace(
        qpos=np.array([0.10, 0.10]),
        qvel=np.array([2.0, 2.0]),
        qfrc_bias=np.array([0.05, 0.05]),
        qfrc_passive=np.array([-0.30, -0.30]),
        ctrl=np.zeros(2),
    )
    hal._servo = np.empty(0, dtype=int)
    hal._motor_cables = np.empty(0, dtype=int)
    hal._damped = np.empty(0, dtype=int)
    hal._finger_servo = np.array([0, 1])
    hal._finger_q = np.array([0, 1])
    hal._finger_v = np.array([0, 1])
    hal._finger_kp = np.array([5.0, 20.0])
    hal._finger_reduced = np.array([True, False])
    hal._finger_tau_limit = np.array([0.9, np.inf])
    hal._finger_damping = np.array([0.2, 0.2])
    hal._bias = np.array([[0.0, -20.0, 0.0], [0.0, -20.0, 0.0]])
    hal._gear = np.array([1.0, 1.0])
    hal._gain = np.array([20.0, 20.0])
    hal._lo = np.array([-10.0, -10.0])
    hal._hi = np.array([10.0, 10.0])

    # Target = 0.80 rad -> raw P = 3.5 N*m on joint 0 (capped to 0.9), 14.0 on joint 1 (uncapped).
    # Damping (-0.4 N*m) is applied AFTER clipping P; feedforward (+0.35 N*m) only on reduced joint 0.
    hal._drive_controls(np.array([0.80, 0.80]))
    tau0 = 0.9 - 0.2 * 2.0 + 0.35
    tau1 = 14.0 - 0.2 * 2.0
    expected_u0 = (tau0 - (-20.0) * 0.10) / 20.0
    expected_u1 = (tau1 - (-20.0) * 0.10) / 20.0
    np.testing.assert_allclose(hal._data.ctrl, [expected_u0, expected_u1], atol=1e-12)
