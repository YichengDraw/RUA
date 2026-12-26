"""Drop-in ROS2 RobotHAL bridge with lazy rclpy imports and pluggable transport hooks.

Works both on live ROS2 topics (/joint_states, /camera/color/image_raw,
/camera/aligned_depth_to_color/image_raw, /camera/color/camera_info, and joint
trajectory command topics) and in deterministic offline tests with an injected
lightweight pub/sub transport. Automatically guarded by SafetyWatchdog.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from threading import Lock
import time
from typing import Any, Protocol, runtime_checkable

import numpy as np

from rua.hal.contract import CameraFrame, RobotCapabilities, RobotObservation, _array
from rua.hardware.safety import SafetyLimits, SafetyWatchdog


@dataclass(frozen=True)
class ROS2CameraTopicConfig:
    """Topic and calibration configuration for a single ROS2 RGB-D camera stream."""

    name: str = "camera"
    rgb_topic: str | None = "/camera/color/image_raw"
    depth_topic: str | None = "/camera/aligned_depth_to_color/image_raw"
    camera_info_topic: str | None = "/camera/color/camera_info"
    frame: str = "world"
    extrinsics: np.ndarray | None = None
    depth_scale: float = 0.001

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("camera name must be nonempty")
        if self.frame not in ("world", "wrist"):
            raise ValueError("frame must be 'world' or 'wrist'")
        if self.extrinsics is not None:
            T = np.asarray(self.extrinsics, dtype=np.float64).reshape(4, 4)
            object.__setattr__(self, "extrinsics", T.copy())
        if not math.isfinite(self.depth_scale) or self.depth_scale <= 0.0:
            raise ValueError("depth_scale must be positive")


@dataclass(frozen=True)
class ROS2TopicConfig:
    """Default ROS2 topic mapping for arm joints and RGB-D cameras."""

    joint_state_topic: str = "/joint_states"
    command_topic: str = "/joint_trajectory_controller/joint_trajectory"
    rgb_topic: str | None = "/camera/color/image_raw"
    depth_topic: str | None = "/camera/aligned_depth_to_color/image_raw"
    camera_info_topic: str | None = "/camera/color/camera_info"
    camera_name: str = "camera"
    camera_frame: str = "world"
    camera_extrinsics: np.ndarray | None = None
    depth_scale: float = 0.001
    additional_cameras: tuple[ROS2CameraTopicConfig, ...] = ()

    def camera_configs(self) -> tuple[ROS2CameraTopicConfig, ...]:
        cams: list[ROS2CameraTopicConfig] = []
        if self.rgb_topic or self.depth_topic:
            cams.append(
                ROS2CameraTopicConfig(
                    name=self.camera_name,
                    rgb_topic=self.rgb_topic,
                    depth_topic=self.depth_topic,
                    camera_info_topic=self.camera_info_topic,
                    frame=self.camera_frame,
                    extrinsics=self.camera_extrinsics,
                    depth_scale=self.depth_scale,
                )
            )
        cams.extend(self.additional_cameras)
        return tuple(cams)


@runtime_checkable
class ROS2Transport(Protocol):
    """Pluggable ROS2 pub/sub transport (real rclpy node or deterministic fake bus)."""

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def spin_once(self, timeout_s: float = 0.0) -> None: ...

    def subscribe(
        self, topic: str, msg_type: str, callback: Callable[[Any], None]
    ) -> Any: ...

    def publish(self, topic: str, msg_type: str, payload: Any) -> None: ...


class _RclpyTransport:
    """Live ROS2 transport with strictly lazy rclpy/sensor_msgs/trajectory_msgs imports."""

    def __init__(self, node_name: str = "rua_ros2_hal") -> None:
        self._node_name = node_name
        self._rclpy: Any = None
        self._node: Any = None
        self._msg_types: dict[str, Any] = {}
        self._publishers: dict[str, Any] = {}
        self._subscriptions: list[Any] = []
        self._owns_rclpy_init: bool = False

    def connect(self) -> None:
        if self._node is not None:
            return
        try:
            import rclpy  # type: ignore[import-not-found]
            from sensor_msgs.msg import (  # type: ignore[import-not-found]
                CameraInfo,
                Image,
                JointState,
            )
            from trajectory_msgs.msg import (  # type: ignore[import-not-found]
                JointTrajectory,
                JointTrajectoryPoint,
            )
        except ImportError as exc:
            raise ImportError(
                "ROS2HAL live mode requires ROS2 Python packages "
                "('rclpy', 'sensor_msgs', 'trajectory_msgs')."
            ) from exc

        self._rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
            self._owns_rclpy_init = True
        self._node = rclpy.create_node(self._node_name)
        self._msg_types = {
            "JointState": JointState,
            "Image": Image,
            "CameraInfo": CameraInfo,
            "JointTrajectory": JointTrajectory,
            "JointTrajectoryPoint": JointTrajectoryPoint,
        }

    def disconnect(self) -> None:
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
            self._publishers.clear()
            self._subscriptions.clear()
        if self._owns_rclpy_init and self._rclpy is not None and self._rclpy.ok():
            self._rclpy.shutdown()
            self._owns_rclpy_init = False

    def spin_once(self, timeout_s: float = 0.0) -> None:
        if self._node is not None and self._rclpy is not None:
            self._rclpy.spin_once(self._node, timeout_sec=float(timeout_s))

    def subscribe(
        self, topic: str, msg_type: str, callback: Callable[[Any], None]
    ) -> Any:
        if self._node is None:
            raise RuntimeError("ROS2 transport is not connected")
        cls = self._msg_types[msg_type]
        sub = self._node.create_subscription(cls, topic, callback, 10)
        self._subscriptions.append(sub)
        return sub

    def publish(self, topic: str, msg_type: str, payload: Any) -> None:
        if self._node is None:
            raise RuntimeError("ROS2 transport is not connected")
        cls = self._msg_types[msg_type]
        pub = self._publishers.get(topic)
        if pub is None:
            pub = self._node.create_publisher(cls, topic, 10)
            self._publishers[topic] = pub

        if msg_type == "JointTrajectory" and isinstance(payload, Mapping):
            msg = cls()
            msg.joint_names = list(payload["joint_names"])
            pt = self._msg_types["JointTrajectoryPoint"]()
            pt.positions = [float(x) for x in payload["positions"]]
            dt_ns = max(1, int(round(float(payload.get("duration_s", 0.05)) * 1e9)))
            pt.time_from_start.sec = dt_ns // 1_000_000_000
            pt.time_from_start.nanosec = dt_ns % 1_000_000_000
            msg.points = [pt]
            pub.publish(msg)
        else:
            pub.publish(payload)


def _get_field(msg: Any, name: str, default: Any = None) -> Any:
    if isinstance(msg, Mapping):
        return msg.get(name, default)
    return getattr(msg, name, default)


def _decode_ros_rgb(msg: Any) -> np.ndarray:
    """Decode ROS sensor_msgs/Image (or numpy array) into (H, W, 3) uint8 RGB."""
    if isinstance(msg, np.ndarray):
        arr = msg[..., :3]
        return arr.astype(np.uint8, copy=True)

    height = int(_get_field(msg, "height"))
    width = int(_get_field(msg, "width"))
    encoding = str(_get_field(msg, "encoding", "rgb8")).lower()
    data = _get_field(msg, "data")
    buf = np.frombuffer(bytes(data), dtype=np.uint8)

    if encoding == "rgb8":
        return buf.reshape(height, width, 3).copy()
    if encoding == "bgr8":
        return buf.reshape(height, width, 3)[..., ::-1].copy()
    if encoding == "rgba8":
        return buf.reshape(height, width, 4)[..., :3].copy()
    if encoding == "bgra8":
        return buf.reshape(height, width, 4)[..., 2::-1].copy()
    if encoding == "mono8":
        gray = buf.reshape(height, width, 1)
        return np.repeat(gray, 3, axis=2)
    raise ValueError(f"Unsupported ROS RGB image encoding {encoding!r}")


def _decode_ros_depth(msg: Any, depth_scale: float) -> np.ndarray:
    """Decode ROS sensor_msgs/Image (or numpy array) into (H, W) float32 metres."""
    if isinstance(msg, np.ndarray):
        arr = msg
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.dtype.kind in ("i", "u"):
            depth_m = arr.astype(np.float32) * np.float32(depth_scale)
        else:
            depth_m = arr.astype(np.float32, copy=False)
        valid = np.isfinite(depth_m) & (depth_m > 0.0)
        return np.where(valid, depth_m, np.float32(0.0)).astype(np.float32)

    height = int(_get_field(msg, "height"))
    width = int(_get_field(msg, "width"))
    encoding = str(_get_field(msg, "encoding", "16UC1")).upper()
    data = _get_field(msg, "data")
    raw_bytes = bytes(data)

    if encoding in ("16UC1", "MONO16"):
        depth_m = (
            np.frombuffer(raw_bytes, dtype=np.uint16)
            .reshape(height, width)
            .astype(np.float32)
            * np.float32(depth_scale)
        )
    elif encoding == "32FC1":
        depth_m = (
            np.frombuffer(raw_bytes, dtype=np.float32)
            .reshape(height, width)
            .copy()
        )
    else:
        raise ValueError(f"Unsupported ROS depth image encoding {encoding!r}")

    valid = np.isfinite(depth_m) & (depth_m > 0.0)
    return np.where(valid, depth_m, np.float32(0.0)).astype(np.float32)


def _decode_camera_info(msg: Any) -> np.ndarray:
    k = _get_field(msg, "k", None)
    if k is None:
        k = _get_field(msg, "K", None)
    if k is None:
        raise ValueError("CameraInfo message missing 'k'/'K' intrinsics matrix")
    return np.asarray(k, dtype=np.float64).reshape(3, 3).copy()


class _RawROS2HAL:
    """Internal unwrapped ROS2 RobotHAL driver."""

    def __init__(
        self,
        *,
        topics: ROS2TopicConfig | None = None,
        joint_names: Sequence[str] | None = None,
        transport: ROS2Transport | None = None,
        node_name: str = "rua_ros2_hal",
        control_hz: float = 20.0,
        spin_timeout_s: float = 0.005,
        wait_for_state_timeout_s: float = 0.25,
        gripper_index: int | None = None,
        gripper_scale: float = 1.0,
        dof_hint: int | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        if control_hz <= 0.0 or not math.isfinite(control_hz):
            raise ValueError("control_hz must be positive")
        self._topics = topics if topics is not None else ROS2TopicConfig()
        self._joint_names: tuple[str, ...] | None = (
            tuple(joint_names) if joint_names is not None else None
        )
        self._transport: ROS2Transport = (
            transport if transport is not None else _RclpyTransport(node_name=node_name)
        )
        self._control_hz = float(control_hz)
        self._spin_timeout_s = float(spin_timeout_s)
        self._wait_for_state_timeout_s = max(0.0, float(wait_for_state_timeout_s))
        self._gripper_index = gripper_index
        self._gripper_scale = float(gripper_scale)
        self._clock_ns = clock_ns

        self._lock = Lock()
        self._connected = False
        self._closed = False

        self._q: np.ndarray | None = None
        self._dq: np.ndarray | None = None
        self._effort: np.ndarray | None = None
        self._joint_stamp_ns: int = 0

        self._cam_configs = self._topics.camera_configs()
        self._cam_rgb: dict[str, tuple[np.ndarray, int]] = {}
        self._cam_depth: dict[str, tuple[np.ndarray, int]] = {}
        self._cam_intrinsics: dict[str, np.ndarray] = {}

        inferred_dof = (
            len(self._joint_names)
            if self._joint_names is not None
            else (int(dof_hint) if dof_hint is not None else 6)
        )
        has_depth = any(c.depth_topic is not None for c in self._cam_configs)
        self.capabilities = RobotCapabilities(
            dof=max(1, inferred_dof),
            arms=1,
            action_modes=("joint_pos", "joint_delta"),
            has_depth=has_depth,
            has_effort=False,
            has_tactile=False,
            live_physics=True,
            gripper_width_index=(
                gripper_index
                if (gripper_index is not None and 0 <= gripper_index < inferred_dof)
                else None
            ),
        )

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("ROS2HAL is closed")

    def connect(self) -> None:
        with self._lock:
            self._check_open()
            self._ensure_connected_unlocked()

    def _ensure_connected_unlocked(self) -> None:
        if self._connected:
            return
        self._transport.connect()
        self._transport.subscribe(
            self._topics.joint_state_topic, "JointState", self._on_joint_state
        )
        for cam in self._cam_configs:
            if cam.rgb_topic:
                self._transport.subscribe(
                    cam.rgb_topic,
                    "Image",
                    lambda msg, cname=cam.name: self._on_rgb(cname, msg),
                )
            if cam.depth_topic:
                self._transport.subscribe(
                    cam.depth_topic,
                    "Image",
                    lambda msg, cname=cam.name, scale=cam.depth_scale: self._on_depth(
                        cname, msg, scale
                    ),
                )
            if cam.camera_info_topic:
                self._transport.subscribe(
                    cam.camera_info_topic,
                    "CameraInfo",
                    lambda msg, cname=cam.name: self._on_camera_info(cname, msg),
                )
        self._connected = True

    def _on_joint_state(self, msg: Any) -> None:
        names = tuple(str(n) for n in (_get_field(msg, "name", ()) or ()))
        positions = np.asarray(_get_field(msg, "position", ()), dtype=np.float64).reshape(-1)
        velocities = np.asarray(_get_field(msg, "velocity", ()), dtype=np.float64).reshape(-1)
        efforts = np.asarray(_get_field(msg, "effort", ()), dtype=np.float64).reshape(-1)
        if positions.size == 0:
            return

        if self._joint_names is None and names:
            self._joint_names = names

        if self._joint_names is not None and names:
            idx_map = {n: i for i, n in enumerate(names)}
            if all(n in idx_map for n in self._joint_names):
                order = [idx_map[n] for n in self._joint_names]
                q = positions[order]
                dq = velocities[order] if velocities.size >= len(names) else np.zeros_like(q)
                eff = efforts[order] if efforts.size >= len(names) else None
            else:
                return
        else:
            q = positions.copy()
            dq = velocities.copy() if velocities.size == q.size else np.zeros_like(q)
            eff = efforts.copy() if efforts.size == q.size else None

        now_ns = int(self._clock_ns())
        if velocities.size == 0 and self._q is not None and self._q.shape == q.shape:
            dt = (now_ns - self._joint_stamp_ns) * 1e-9
            if dt > 1e-9:
                dq = (q - self._q) / dt

        self._q = q
        self._dq = dq
        self._effort = eff
        self._joint_stamp_ns = now_ns

    def _on_rgb(self, cam_name: str, msg: Any) -> None:
        rgb = _decode_ros_rgb(msg)
        self._cam_rgb[cam_name] = (rgb, int(self._clock_ns()))

    def _on_depth(self, cam_name: str, msg: Any, depth_scale: float) -> None:
        depth_m = _decode_ros_depth(msg, depth_scale)
        self._cam_depth[cam_name] = (depth_m, int(self._clock_ns()))

    def _on_camera_info(self, cam_name: str, msg: Any) -> None:
        self._cam_intrinsics[cam_name] = _decode_camera_info(msg)

    def _build_observation_unlocked(self) -> RobotObservation:
        self._transport.spin_once(self._spin_timeout_s)
        if self._q is None and self._wait_for_state_timeout_s > 0.0:
            deadline = time.monotonic() + self._wait_for_state_timeout_s
            while self._q is None and time.monotonic() < deadline:
                self._transport.spin_once(self._spin_timeout_s)
        now_ns = int(self._clock_ns())
        if self._q is None:
            raise RuntimeError(
                f"No JointState message received on {self._topics.joint_state_topic!r}"
            )
        q = self._q.copy()
        dq = self._dq.copy() if self._dq is not None else np.zeros_like(q)
        effort = self._effort.copy() if self._effort is not None else None
        obs_ts = max(now_ns, self._joint_stamp_ns)

        cameras: list[CameraFrame] = []
        for cam in self._cam_configs:
            rgb_entry = self._cam_rgb.get(cam.name)
            depth_entry = self._cam_depth.get(cam.name)
            if rgb_entry is None and depth_entry is None:
                continue
            rgb = rgb_entry[0] if rgb_entry is not None else None
            depth = depth_entry[0] if depth_entry is not None else None
            cam_ts = max(
                rgb_entry[1] if rgb_entry is not None else 0,
                depth_entry[1] if depth_entry is not None else 0,
            )
            cam_ts = min(cam_ts, obs_ts)
            cameras.append(
                CameraFrame(
                    name=cam.name,
                    rgb=rgb,
                    depth_m=depth,
                    intrinsics=self._cam_intrinsics.get(cam.name),
                    extrinsics=cam.extrinsics,
                    frame=cam.frame,
                    timestamp_ns=cam_ts,
                )
            )

        g_idx = self._gripper_index
        gripper_width: np.ndarray | None = None
        if g_idx is not None:
            resolved = g_idx if g_idx >= 0 else (q.size + g_idx)
            if 0 <= resolved < q.size:
                gripper_width = np.array(
                    [max(0.0, float(q[resolved]) * self._gripper_scale)],
                    dtype=np.float64,
                )
                g_idx = resolved
            else:
                g_idx = None

        self.capabilities = RobotCapabilities(
            dof=int(q.size),
            arms=1,
            action_modes=("joint_pos", "joint_delta"),
            has_depth=any(c.depth_m is not None for c in cameras),
            has_effort=effort is not None,
            has_tactile=False,
            live_physics=True,
            gripper_width_index=g_idx,
        )

        return RobotObservation(
            timestamp_ns=obs_ts,
            q=q,
            dq=dq,
            effort=effort,
            gripper_width_m=gripper_width,
            tactile=None,
            cameras=tuple(cameras),
            control_hz=self._control_hz,
        )

    def reset(self, *, seed: int | None = None) -> RobotObservation:
        del seed
        with self._lock:
            self._check_open()
            self._ensure_connected_unlocked()
            return self._build_observation_unlocked()

    def observe(self) -> RobotObservation:
        with self._lock:
            self._check_open()
            self._ensure_connected_unlocked()
            return self._build_observation_unlocked()

    def step(self, action: np.ndarray, *, mode: str = "joint_pos") -> RobotObservation:
        with self._lock:
            self._check_open()
            self._ensure_connected_unlocked()
            if mode not in self.capabilities.action_modes:
                raise ValueError(f"Unsupported action mode {mode!r}")
            if self._q is None:
                self._transport.spin_once(self._spin_timeout_s)
            if self._q is None:
                raise RuntimeError(
                    f"No JointState message received on {self._topics.joint_state_topic!r}"
                )
            cmd = _array("action", action, shape=(self._q.size,)).astype(
                np.float64, copy=False
            )
            target = (self._q + cmd) if mode == "joint_delta" else cmd
            joint_names = (
                self._joint_names
                if self._joint_names is not None
                else tuple(f"joint_{i}" for i in range(target.size))
            )
            payload = {
                "joint_names": list(joint_names),
                "positions": target.tolist(),
                "duration_s": 1.0 / self._control_hz,
            }
            self._transport.publish(self._topics.command_topic, "JointTrajectory", payload)
            return self._build_observation_unlocked()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                if self._connected:
                    self._transport.disconnect()
                    self._connected = False
                self._closed = True


class ROS2HAL(SafetyWatchdog):
    """Drop-in ROS2 RobotHAL bridge guarded by SafetyWatchdog."""

    def __init__(
        self,
        *,
        topics: ROS2TopicConfig | None = None,
        joint_names: Sequence[str] | None = None,
        transport: ROS2Transport | None = None,
        node_name: str = "rua_ros2_hal",
        safety_limits: SafetyLimits | None = None,
        fk_fn: Callable[[np.ndarray], Any] | None = None,
        control_hz: float = 20.0,
        spin_timeout_s: float = 0.005,
        wait_for_state_timeout_s: float = 0.25,
        gripper_index: int | None = None,
        gripper_scale: float = 1.0,
        dof_hint: int | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self._raw = _RawROS2HAL(
            topics=topics,
            joint_names=joint_names,
            transport=transport,
            node_name=node_name,
            control_hz=control_hz,
            spin_timeout_s=spin_timeout_s,
            wait_for_state_timeout_s=wait_for_state_timeout_s,
            gripper_index=gripper_index,
            gripper_scale=gripper_scale,
            dof_hint=dof_hint,
            clock_ns=clock_ns,
        )
        super().__init__(
            self._raw,
            limits=safety_limits if safety_limits is not None else SafetyLimits(),
            fk_fn=fk_fn,
            clock_ns=clock_ns,
            control_hz=control_hz,
        )

    def connect(self) -> None:
        """Explicitly initialize ROS2 transport and topic subscriptions."""
        self._raw.connect()
