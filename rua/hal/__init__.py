"""Sensor snapshots and the unified robot driver protocol."""

from .contract import CameraFrame, RobotCapabilities, RobotHAL, RobotObservation
from .dummy import DummyTableHAL

__all__ = [
    "CameraFrame",
    "RobotCapabilities",
    "RobotHAL",
    "RobotObservation",
    "DummyTableHAL",
]
