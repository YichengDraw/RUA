"""Real-robot HAL bridges and transparent hardware safety watchdogs.

All hardware SDKs (LeRobot, ROS2 rclpy, sensor_msgs, trajectory_msgs) are
imported lazily so importing ``rua.hardware`` requires only stdlib and NumPy.
"""

from __future__ import annotations

from .lerobot_hal import CameraMeta, LeRobotHAL
from .ros2_hal import (
    ROS2CameraTopicConfig,
    ROS2HAL,
    ROS2TopicConfig,
    ROS2Transport,
)
from .safety import SafetyLimits, SafetyTrip, SafetyWatchdog

__all__ = [
    "SafetyLimits",
    "SafetyTrip",
    "SafetyWatchdog",
    "CameraMeta",
    "LeRobotHAL",
    "ROS2CameraTopicConfig",
    "ROS2TopicConfig",
    "ROS2Transport",
    "ROS2HAL",
]
