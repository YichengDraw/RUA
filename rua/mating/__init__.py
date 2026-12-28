"""Sensor-only socket localization and guarded tight-clearance insertion."""

from .controller import CompliantMatingController, SocketEntryPose
from .spiral_search import (
    ContactMonitor,
    SpiralSearchPolicy,
    chamfer_tilt_rotation,
    estimate_socket_entry_from_cloud,
    orthonormal_basis,
    refine_socket_entry_from_face_cameras,
    refine_socket_entry_from_hand_camera,
)

__all__ = [
    "CompliantMatingController",
    "ContactMonitor",
    "SocketEntryPose",
    "SpiralSearchPolicy",
    "chamfer_tilt_rotation",
    "estimate_socket_entry_from_cloud",
    "orthonormal_basis",
    "refine_socket_entry_from_face_cameras",
    "refine_socket_entry_from_hand_camera",
]
