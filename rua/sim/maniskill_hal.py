"""Zero-privilege ManiSkill 3.0 RobotHAL bridge with realistic RGB-D noise.

Lazily imports ``gymnasium`` and ``mani_skill.envs`` on environment creation and
exposes strictly sensor-only RobotObservation frames (joint encoders + noisy
RGB-D cameras in standard OpenCV T_world_cam conventions). Task destinations,
native evaluation flags and privileged audit snapshots are separate from
RobotObservation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
from threading import Lock
from typing import Any

import numpy as np

from rua.hal.contract import (
    CameraFrame,
    RobotCapabilities,
    RobotObservation,
    _array,
)
from rua.sim.noise import DepthNoiseConfig, RealisticDepthNoise

_GL_TO_CV_4X4 = np.diag([1.0, -1.0, -1.0, 1.0])


def _to_numpy(value: Any) -> np.ndarray:
    """Convert tensors, scalars, or sequences into a detached NumPy ndarray."""
    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach()
    if hasattr(value, "cpu") and callable(value.cpu):
        value = value.cpu()
    if hasattr(value, "numpy") and callable(value.numpy):
        return np.asarray(value.numpy())
    return np.asarray(value)


def _strip_batch(arr: np.ndarray, target_ndim: int) -> np.ndarray:
    if arr.ndim == target_ndim + 1 and arr.shape[0] == 1:
        return arr[0]
    return arr


def _scalar_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    arr = _to_numpy(value)
    if arr.size == 0:
        return False
    return bool(arr.reshape(-1)[0])


def _scalar_float(value: Any) -> float:
    arr = _to_numpy(value)
    if arr.size == 0:
        return 0.0
    return float(arr.reshape(-1)[0])


def _vector(value: Any, size: int) -> np.ndarray:
    """Copy a single environment's vector without sharing simulator memory."""
    return _to_numpy(value).reshape(size).astype(np.float64, copy=True)


def _delivery_goal(env: Any) -> np.ndarray | None:
    """Read only the explicit task destination, including visible push targets."""
    goal = getattr(env, "goal_pos", None)
    if goal is not None:
        return _vector(goal, 3)
    for name in ("goal_site", "goal_region", "goal_tee"):
        site = getattr(env, name, None)
        if site is not None:
            return _vector(site.pose.p, 3)
    return None


def convert_maniskill_extrinsics(cam_param: Mapping[str, Any]) -> np.ndarray | None:
    """Convert ManiSkill camera parameters to OpenCV T_world_cam (4,4).

    Supports both ``extrinsic_cv`` (world-to-cam in OpenCV, shape (3,4) or (4,4))
    and ``cam2world_gl`` (cam-to-world in OpenGL, shape (4,4)).
    """
    if "extrinsic_cv" in cam_param and cam_param["extrinsic_cv"] is not None:
        raw = _strip_batch(_to_numpy(cam_param["extrinsic_cv"]).astype(np.float64), 2)
        if raw.shape == (3, 4):
            T_cam_world = np.eye(4, dtype=np.float64)
            T_cam_world[:3, :] = raw
        elif raw.shape == (4, 4):
            T_cam_world = raw
        else:
            raise ValueError(f"Unexpected extrinsic_cv shape {raw.shape}")
        R = T_cam_world[:3, :3]
        t = T_cam_world[:3, 3]
        if np.allclose(R.T @ R, np.eye(3), atol=1e-3):
            T_world_cam = np.eye(4, dtype=np.float64)
            T_world_cam[:3, :3] = R.T
            T_world_cam[:3, 3] = -(R.T @ t)
            return T_world_cam
        return np.linalg.inv(T_cam_world)

    if "cam2world_gl" in cam_param and cam_param["cam2world_gl"] is not None:
        T_gl = _strip_batch(_to_numpy(cam_param["cam2world_gl"]).astype(np.float64), 2)
        if T_gl.shape != (4, 4):
            raise ValueError(f"Unexpected cam2world_gl shape {T_gl.shape}")
        return T_gl @ _GL_TO_CV_4X4

    return None


def convert_maniskill_depth(raw_depth: Any, *, max_depth_m: float = 5.0) -> np.ndarray:
    """Convert ManiSkill depth (int16 mm or float32 m) into float32 metres with 0.0 missing."""
    arr = _to_numpy(raw_depth)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D depth after squeezing, got shape {arr.shape}")

    if arr.dtype.kind in ("i", "u"):
        depth_m = arr.astype(np.float32) * np.float32(1e-3)
    else:
        depth_m = arr.astype(np.float32, copy=False)

    valid = np.isfinite(depth_m) & (depth_m > 0.0) & (depth_m <= max_depth_m)
    return np.where(valid, depth_m, np.float32(0.0)).astype(np.float32)


def convert_maniskill_rgb(raw_rgb: Any) -> np.ndarray:
    """Convert ManiSkill RGB/RGBA tensor or array to (H, W, 3) uint8."""
    arr = _to_numpy(raw_rgb)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[-1] < 3:
        raise ValueError(f"Expected (H, W, 3+) RGB array, got shape {arr.shape}")
    rgb = arr[..., :3]
    if rgb.dtype == np.uint8:
        return rgb.copy()
    if rgb.dtype.kind == "f":
        scale = 255.0 if float(np.nanmax(rgb)) <= 1.0 + 1e-6 else 1.0
        return np.clip(np.rint(rgb * scale), 0.0, 255.0).astype(np.uint8)
    return np.clip(rgb, 0, 255).astype(np.uint8)


class ManiSkillHAL:
    """Zero-privilege RobotHAL adapter for any ManiSkill 3.0 task."""

    def __init__(
        self,
        task_id: str = "PickCube-v1",
        *,
        obs_mode: str = "rgbd",
        control_mode: str = "pd_joint_pos",
        render_backend: str = "gpu",
        allow_cpu_fallback: bool = True,
        noise: RealisticDepthNoise | DepthNoiseConfig | str = "realsense_d435",
        control_hz: float = 20.0,
        expose_extrinsics: bool = True,
        max_depth_m: float = 5.0,
        camera_names: Sequence[str] | None = None,
        env_kwargs: Mapping[str, Any] | None = None,
        env_factory: Callable[[], Any] | None = None,
        dof_hint: int = 9,
        seed: int | None = None,
    ) -> None:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a nonempty string")
        if control_hz <= 0.0 or not math.isfinite(control_hz):
            raise ValueError(f"control_hz must be positive, got {control_hz!r}")

        self.task_id = task_id
        self._obs_mode = obs_mode
        self._control_mode = control_mode
        self._render_backend = render_backend
        self._allow_cpu_fallback = bool(allow_cpu_fallback)
        self._control_hz = float(control_hz)
        self._expose_extrinsics = bool(expose_extrinsics)
        self._max_depth_m = float(max_depth_m)
        self._camera_filter = tuple(camera_names) if camera_names is not None else None
        self._env_kwargs = dict(env_kwargs) if env_kwargs is not None else {}
        self._env_factory = env_factory

        if isinstance(noise, RealisticDepthNoise):
            self._noise = noise
        else:
            self._noise = RealisticDepthNoise(noise, seed=seed)

        self._lock = Lock()
        self._closed = False
        self._env: Any = None
        self._active_render_backend: str = render_backend
        self._action_dim: int | None = None
        self._action_low: np.ndarray | None = None
        self._action_high: np.ndarray | None = None
        self._finger_range = (0.0, 0.04)
        self._last_obs: RobotObservation | None = None
        self._step_count: int = 0
        self._eval_status: dict[str, Any] = {
            "task_id": self.task_id,
            "success": False,
            "terminated": False,
            "truncated": False,
            "reward": 0.0,
            "step_count": 0,
            "render_backend": render_backend,
        }

        self.capabilities = RobotCapabilities(
            dof=int(dof_hint),
            arms=1,
            action_modes=("joint_pos", "joint_delta"),
            has_depth=True,
            has_effort=False,
            has_tactile=False,
            live_physics=True,
        )

    @property
    def action_dim(self) -> int | None:
        """Native environment action dimension (populated once initialized)."""
        return self._action_dim

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("ManiSkillHAL is closed")

    def _ensure_env(self) -> Any:
        if self._env is not None:
            return self._env

        if self._env_factory is not None:
            env = self._env_factory()
            self._active_render_backend = self._render_backend
        else:
            try:
                import gymnasium as gym  # type: ignore[import-not-found]
                import mani_skill.envs  # type: ignore[import-not-found] # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "ManiSkillHAL requires optional 'gymnasium' and 'mani_skill' packages "
                    "(install via `pip install rua-pick-place[maniskill]`)."
                ) from exc

            base_kwargs: dict[str, Any] = {
                "num_envs": 1,
                "obs_mode": self._obs_mode,
                "control_mode": self._control_mode,
                "render_backend": self._render_backend,
            }
            base_kwargs.update(self._env_kwargs)
            try:
                env = gym.make(self.task_id, **base_kwargs)
                self._active_render_backend = str(base_kwargs.get("render_backend", self._render_backend))
            except Exception:
                if not self._allow_cpu_fallback or base_kwargs.get("render_backend") == "cpu":
                    raise
                base_kwargs["render_backend"] = "cpu"
                env = gym.make(self.task_id, **base_kwargs)
                self._active_render_backend = "cpu"

        self._env = env
        self._inspect_action_space()
        return env

    def _inspect_action_space(self) -> None:
        space = getattr(self._env, "action_space", None)
        if space is None:
            return
        shape = getattr(space, "shape", None)
        if shape:
            self._action_dim = int(shape[-1])
        low = getattr(space, "low", None)
        high = getattr(space, "high", None)
        if low is not None and high is not None:
            low_arr = _to_numpy(low).astype(np.float64)
            high_arr = _to_numpy(high).astype(np.float64)
            self._action_low = low_arr.reshape(-1)[-self._action_dim :] if self._action_dim else low_arr.reshape(-1)
            self._action_high = high_arr.reshape(-1)[-self._action_dim :] if self._action_dim else high_arr.reshape(-1)

        # A normalized gripper command maps to the controller's drive targets,
        # which may extend past the joint limits to maintain closing force.
        agent = getattr(getattr(self._env, "unwrapped", self._env), "agent", None)
        controllers = getattr(getattr(agent, "controller", None), "controllers", {})
        gripper = controllers.get("gripper") if isinstance(controllers, Mapping) else None
        config = getattr(gripper, "config", None)
        if getattr(config, "normalize_action", False) and not getattr(config, "use_delta", False):
            lower, upper = getattr(config, "lower", None), getattr(config, "upper", None)
            if lower is not None and upper is not None:
                lo, hi = _scalar_float(lower), _scalar_float(upper)
                if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
                    self._finger_range = (lo, hi)

    def _finger_command(self, finger_m: float) -> float:
        low = float(self._action_low[-1]) if self._action_low is not None else -1.0
        high = float(self._action_high[-1]) if self._action_high is not None else 1.0
        if low < 0.0 < high:
            lo, hi = self._finger_range
            frac = float(np.clip((finger_m - lo) / (hi - lo), 0.0, 1.0))
            return low + frac * (high - low)
        return float(np.clip(finger_m, low, high))

    def _extract_observation(self, raw_obs: Mapping[str, Any], step_index: int) -> RobotObservation:
        """Build a zero-privilege RobotObservation strictly from agent + sensor streams."""
        agent = raw_obs["agent"]
        q = _strip_batch(_to_numpy(agent["qpos"]).astype(np.float64), 1).reshape(-1)
        dq = _strip_batch(_to_numpy(agent["qvel"]).astype(np.float64), 1).reshape(-1)

        effort: np.ndarray | None = None
        for effort_key in ("effort", "qf"):
            if effort_key in agent and agent[effort_key] is not None:
                cand = _strip_batch(_to_numpy(agent[effort_key]).astype(np.float64), 1).reshape(-1)
                if cand.shape == q.shape:
                    effort = cand
                    break

        # Only coupled fingers add an encoder. A stick has one encoder per drive.
        gripper_width: np.ndarray | None = None
        if self._action_dim is not None and q.size == self._action_dim + 1 and q.size >= 2:
            width = float(max(0.0, q[-2]) + max(0.0, q[-1]))
            gripper_width = np.array([width], dtype=np.float64)

        sensor_data = raw_obs.get("sensor_data", {})
        sensor_param = raw_obs.get("sensor_param", {})
        ts_ns = int(round(float(step_index) * (1e9 / self._control_hz)))

        cameras: list[CameraFrame] = []
        cam_names = (
            self._camera_filter
            if self._camera_filter is not None
            else tuple(sensor_data.keys())
        )
        for cam_name in cam_names:
            if cam_name not in sensor_data:
                continue
            sdata = sensor_data[cam_name]
            sparam = sensor_param.get(cam_name, {})

            rgb = (
                convert_maniskill_rgb(sdata["rgb"])
                if "rgb" in sdata and sdata["rgb"] is not None
                else None
            )
            depth_m = (
                convert_maniskill_depth(sdata["depth"], max_depth_m=self._max_depth_m)
                if "depth" in sdata and sdata["depth"] is not None
                else None
            )
            if rgb is None and depth_m is None:
                continue

            intrinsics: np.ndarray | None = None
            if "intrinsic_cv" in sparam and sparam["intrinsic_cv"] is not None:
                intrinsics = _strip_batch(
                    _to_numpy(sparam["intrinsic_cv"]).astype(np.float64), 2
                ).reshape(3, 3)
                # Native SAPIEN raster samples lie at (u + 0.5, v + 0.5).
                # RUA indexes pixel centres by integers. Injected camera
                # providers already supply OpenCV intrinsics.
                if self._env_factory is None:
                    intrinsics[:2, 2] -= 0.5

            extrinsics = (
                convert_maniskill_extrinsics(sparam)
                if self._expose_extrinsics
                else None
            )

            raw_frame = CameraFrame(
                name=str(cam_name),
                rgb=rgb,
                depth_m=depth_m,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                frame="world",
                timestamp_ns=ts_ns,
            )
            cameras.append(self._noise.apply_frame(raw_frame))

        has_depth = any(c.depth_m is not None for c in cameras)
        self.capabilities = RobotCapabilities(
            dof=int(q.size),
            arms=1,
            action_modes=("joint_pos", "joint_delta"),
            has_depth=has_depth,
            has_effort=effort is not None,
            has_tactile=False,
            live_physics=True,
        )

        return RobotObservation(
            timestamp_ns=ts_ns,
            q=q,
            dq=dq,
            effort=effort,
            gripper_width_m=gripper_width,
            tactile=None,
            cameras=tuple(cameras),
            control_hz=self._control_hz,
        )

    def _update_eval_status(
        self,
        info: Mapping[str, Any] | None,
        *,
        reward: Any = 0.0,
        terminated: Any = False,
        truncated: Any = False,
    ) -> None:
        info_map = info if isinstance(info, Mapping) else {}
        self._eval_status = {
            "task_id": self.task_id,
            "success": _scalar_bool(info_map.get("success", False)),
            "terminated": _scalar_bool(terminated),
            "truncated": _scalar_bool(truncated),
            "reward": _scalar_float(reward),
            "step_count": int(self._step_count),
            "render_backend": self._active_render_backend,
        }

    def reset(self, *, seed: int | None = None) -> RobotObservation:
        with self._lock:
            self._check_open()
            env = self._ensure_env()
            if seed is not None:
                self._noise.reseed(seed)
            out = env.reset(seed=seed)
            if isinstance(out, tuple) and len(out) == 2:
                raw_obs, info = out
            else:
                raw_obs, info = out, {}
            self._step_count = 0
            self._update_eval_status(info)
            obs = self._extract_observation(raw_obs, self._step_count)
            self._last_obs = obs
            return obs

    def observe(self) -> RobotObservation:
        with self._lock:
            self._check_open()
            if self._last_obs is None:
                return self._reset_unlocked(seed=None)
            return self._last_obs

    def _reset_unlocked(self, *, seed: int | None) -> RobotObservation:
        env = self._ensure_env()
        out = env.reset(seed=seed)
        raw_obs, info = out if (isinstance(out, tuple) and len(out) == 2) else (out, {})
        self._step_count = 0
        self._update_eval_status(info)
        obs = self._extract_observation(raw_obs, self._step_count)
        self._last_obs = obs
        return obs

    def _prepare_env_action(self, action: np.ndarray, mode: str) -> np.ndarray:
        if self._last_obs is None:
            raise RuntimeError("ManiSkillHAL.reset() must be called before step()")
        raw = _array("action", action, ndim=1).astype(np.float64, copy=False)
        q_curr = self._last_obs.q

        if mode == "joint_delta":
            if raw.size == q_curr.size:
                target = q_curr + raw
            elif self._action_dim is not None and raw.size == self._action_dim:
                if q_curr.size == self._action_dim + 1 and self._action_dim >= 2:
                    arm_n = self._action_dim - 1
                    finger_mean = float(0.5 * (q_curr[-2] + q_curr[-1]))
                    cur_g = self._finger_command(finger_mean)
                    target = np.concatenate([q_curr[:arm_n] + raw[:arm_n], [cur_g + raw[-1]]])
                else:
                    arm_n = min(raw.size, q_curr.size)
                    target = raw.copy()
                    target[:arm_n] = q_curr[:arm_n] + raw[:arm_n]
            else:
                raise ValueError(
                    f"action length must match dof ({q_curr.size}) "
                    f"or action_dim ({self._action_dim}), got {raw.size}"
                )
        elif mode == "joint_pos":
            target = raw.copy()
        else:
            raise ValueError(f"Unsupported action mode {mode!r}")

        act_dim = self._action_dim
        if act_dim is None or target.size == act_dim:
            env_action = target
        elif target.size == q_curr.size == act_dim + 1 and act_dim >= 2:
            # Map the two parallel finger targets to one coupled command.
            arm = target[: act_dim - 1]
            finger_mean = float(0.5 * (target[-2] + target[-1]))
            env_action = np.concatenate([arm, [self._finger_command(finger_mean)]])
        else:
            raise ValueError(
                f"action length must match dof ({q_curr.size}) "
                f"or action_dim ({act_dim}), got {target.size}"
            )

        if self._action_low is not None and self._action_high is not None:
            if env_action.size == self._action_low.size:
                finite_bounds = np.isfinite(self._action_low) & np.isfinite(self._action_high)
                env_action = np.where(
                    finite_bounds,
                    np.clip(env_action, self._action_low, self._action_high),
                    env_action,
                )
        return env_action.astype(np.float32)

    def step(self, action: np.ndarray, *, mode: str = "joint_pos") -> RobotObservation:
        with self._lock:
            self._check_open()
            if mode not in self.capabilities.action_modes:
                raise ValueError(f"Unsupported action mode {mode!r}")
            env = self._ensure_env()
            if self._last_obs is None:
                self._reset_unlocked(seed=None)

            env_action = self._prepare_env_action(action, mode)
            step_out = env.step(env_action)
            if len(step_out) == 5:
                raw_obs, reward, terminated, truncated, info = step_out
            else:
                raw_obs, reward, terminated, info = step_out
                truncated = False

            self._step_count += 1
            self._update_eval_status(
                info,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
            )
            obs = self._extract_observation(raw_obs, self._step_count)
            self._last_obs = obs
            return obs

    def last_eval_status(self) -> dict[str, Any]:
        """Return a read-only copy of native benchmark evaluation status for external scorers."""
        with self._lock:
            return dict(self._eval_status)

    def task_goal_xyz(self) -> np.ndarray | None:
        """Read the task destination independently of the manipulated objects."""
        with self._lock:
            self._check_open()
            if self._last_obs is None:
                return None
            return _delivery_goal(getattr(self._env, "unwrapped", self._env))

    def _ground_truth_audit(self) -> dict[str, Any]:
        """Detached snapshots for external scorers and Tier-C privileged oracles only."""
        with self._lock:
            self._check_open()
            if self._last_obs is None:
                raise RuntimeError("Reset the environment before requesting an audit")
            env = getattr(self._env, "unwrapped", self._env)
            objects = {}
            movable = ("cubeA", "cube", "obj", "peg", "charger", "l_shape_tool", "tee")
            for name in (*movable, "cubeB", "box", "receptacle", "goal_tee", "goal_region"):
                actor = getattr(env, name, None)
                if actor is None:
                    continue
                pose = actor.pose
                state = {"pos": _vector(pose.p, 3), "quat": _vector(pose.q, 4)}
                for key, attr in (("linvel", "linear_velocity"), ("angvel", "angular_velocity")):
                    velocity = getattr(actor, attr, None)
                    if velocity is not None:
                        state[key] = _vector(velocity, 3)
                objects[name] = state
            picked = next((k for k in movable if k in objects), None)
            goal = _delivery_goal(env)
            if picked == "cubeA" and "cubeB" in objects:
                # The green support is visible to the policy only through RGB-D.
                goal = objects["cubeB"]["pos"].copy()
                half = getattr(env, "cube_half_size", None)
                if half is not None:
                    goal[2] += 2.0 * float(_to_numpy(half).reshape(-1)[-1])
            snapshot = {
                "objects": objects,
                "object_name": picked,
                "target_xyz_m": goal,
                "step_count": self._step_count,
                "sim_time_s": self._step_count / self._control_hz,
            }
            if picked == "obj":
                # ManiSkill merges YCB actors under a generic name. The selected
                # model lives on the source actor with an environment suffix.
                model = getattr(env, "model_id", None)
                actors = getattr(env, "_objs", ())
                if model is None and len(actors) == 1:
                    model = getattr(actors[0], "name", None)
                if model is not None:
                    snapshot["model_id"] = str(model).removesuffix("-0")
            return snapshot

    def close(self) -> None:
        with self._lock:
            if self._env is not None:
                self._env.close()
                self._env = None
            self._closed = True
