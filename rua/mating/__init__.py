"""Sensor-only socket localization and guarded tight-clearance insertion."""

from .controller import CompliantMatingController
from .spiral_search import (
    ContactMonitor,
    SpiralSearchPolicy,
    chamfer_tilt_rotation,
    estimate_socket_entry_from_cloud,
    orthonormal_basis,
)

__all__ = [
    "CompliantMatingController",
    "ContactMonitor",
    "SpiralSearchPolicy",
    "chamfer_tilt_rotation",
    "estimate_socket_entry_from_cloud",
    "orthonormal_basis",
]
