"""Sensor snapshots and the unified cross-species robot driver protocol."""

from .contract import CameraFrame, RobotCapabilities, RobotHAL, RobotObservation
from .dummy import DummyTableHAL
from .rap import BUILTIN_SPECIES_DESCRIPTORS, ActionBound, RobotAccessProtocol, SpeciesDescriptor

__all__ = [
    "ActionBound",
    "BUILTIN_SPECIES_DESCRIPTORS",
    "CameraFrame",
    "DummyTableHAL",
    "RobotAccessProtocol",
    "RobotCapabilities",
    "RobotHAL",
    "RobotObservation",
    "SpeciesDescriptor",
]
