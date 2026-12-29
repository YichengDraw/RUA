"""Cross-Species Robot Access Protocol (RAP): unified Describe / Read / Write contract.

Extends RUA's zero-privilege HAL beyond fixed-base arms into arbitrary physical species:
  - Manipulators (single/dual-arm, blind-body zero-URDF)
  - Dexterous multi-finger hands (Shadow Hand, Allegro Hand)
  - Dynamic acrobatic cells (ballistic toss-and-catch, unattached balancing)
  - Aerial vehicles (Skydio X2 SE(3) quadrotor)
  - Legged locomotion (Unitree Go2 12-DoF quadruped)

Every species exposes a self-describing `SpeciesDescriptor` readable natively by
LLM composers (Tier 1 / Tier 2) plus hard physical forbidden-zone constraints.

Zone 1 pure stdlib + NumPy module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

SpeciesKind = Literal["arm", "dual_arm", "dexterous_hand", "dynamic_cell", "aerial", "quadruped", "custom"]


@dataclass(frozen=True, slots=True)
class ActionBound:
    """Explicit physical safety limit on one actuator channel group."""

    name: str
    dim: int
    low: float
    high: float
    unit: str = "1"
    max_rate: float | None = None


@dataclass(frozen=True, slots=True)
class SpeciesDescriptor:
    """LLM-native hardware capability & physical safety contract (Describe)."""

    species: SpeciesKind
    model_name: str
    dof: int
    control_hz: float
    features: tuple[str, ...]
    sensor_channels: tuple[str, ...]
    action_channels: tuple[str, ...]
    action_bounds: tuple[ActionBound, ...] = ()
    forbidden_behaviors: tuple[str, ...] = ()
    zero_urdf_mode: bool = False
    adapter_loc: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_capabilities(self) -> dict[str, Any]:
        """Convert to a `SkillRegistry` capability dictionary with strict port contracts."""
        caps: dict[str, Any] = {
            "species": self.species,
            "model_name": self.model_name,
            "dof": self.dof,
            "control_hz": self.control_hz,
            "features": list(self.features),
            "inputs": list(self.sensor_channels),
            "required_outputs": list(self.action_channels),
            "zero_urdf_mode": self.zero_urdf_mode,
        }
        caps.update(self.metadata)
        return caps

    def to_llm_dict(self) -> dict[str, Any]:
        """Compact JSON description passed directly to Tier 1 / Tier 2 LLM planners."""
        return {
            "species": self.species,
            "model": self.model_name,
            "dof": self.dof,
            "hz": self.control_hz,
            "features": list(self.features),
            "sensors": list(self.sensor_channels),
            "actuators": list(self.action_channels),
            "bounds": [
                {"name": b.name, "dim": b.dim, "range": [b.low, b.high], "unit": b.unit}
                for b in self.action_bounds
            ],
            "forbidden": list(self.forbidden_behaviors),
            "zero_urdf": self.zero_urdf_mode,
        }


@runtime_checkable
class RobotAccessProtocol(Protocol):
    """Minimal 3-verb cross-species hardware interface: Describe / Read / Write."""

    def describe(self) -> SpeciesDescriptor: ...

    def read(self) -> dict[str, np.ndarray]: ...

    def write(self, command: dict[str, np.ndarray]) -> None: ...


# Canonical descriptors for RUA v2.0.0's five verified physical species
BUILTIN_SPECIES_DESCRIPTORS: dict[str, SpeciesDescriptor] = {
    "shadow_hand": SpeciesDescriptor(
        species="dexterous_hand",
        model_name="shadow_right_hand",
        dof=20,
        control_hz=500.0,
        features=("dexterous_hand",),
        sensor_channels=("q", "q_cmd_prev", "digit_loads", "obj_pos_meas", "palm_pos", "obj_yaw_meas", "target_yaw"),
        action_channels=("hand_ctrl",),
        action_bounds=(ActionBound("hand_ctrl", 20, -1.0, 3.0, "rad"),),
        forbidden_behaviors=("drive_faulted_digit_above_zero", "drop_object_below_palm_cradle"),
        adapter_loc=42,
        metadata={"hand_type": "shadow", "n_digits": 5},
    ),
    "allegro_hand": SpeciesDescriptor(
        species="dexterous_hand",
        model_name="allegro_right_hand",
        dof=16,
        control_hz=500.0,
        features=("dexterous_hand",),
        sensor_channels=("q", "q_cmd_prev", "digit_loads", "obj_pos_meas", "palm_pos", "obj_yaw_meas", "target_yaw"),
        action_channels=("hand_ctrl",),
        action_bounds=(ActionBound("hand_ctrl", 16, -0.5, 1.8, "rad"),),
        forbidden_behaviors=("drive_faulted_digit_above_zero", "drop_object_below_palm_cradle"),
        adapter_loc=38,
        metadata={"hand_type": "allegro", "n_digits": 4},
    ),
    "ballistic_dual_arm": SpeciesDescriptor(
        species="dynamic_cell",
        model_name="dual_arm_ballistic_cell",
        dof=8,
        control_hz=500.0,
        features=("dual_arm", "object_pose_sensor"),
        sensor_channels=("obj_pos_meas", "sim_time_s", "left_ee_pos", "right_ee_pos", "catch_nominal"),
        action_channels=("left_ee_target", "right_ee_target"),
        action_bounds=(ActionBound("ee_delta", 8, -0.6, 0.6, "m"),),
        forbidden_behaviors=("drop_projectile_to_floor", "exceed_workspace_envelope"),
        adapter_loc=34,
    ),
    "blind_franka_panda": SpeciesDescriptor(
        species="arm",
        model_name="franka_emika_panda_blind",
        dof=7,
        control_hz=500.0,
        features=("arm_joints", "ee_pose_sensor", "object_pose_sensor", "valve_pose_sensor"),
        sensor_channels=("q", "q_cmd_prev", "ee_pos", "jacobian", "obj_pos", "goal_pos", "valve_center", "valve_handle", "valve_angle"),
        action_channels=("q_cmd",),
        action_bounds=(ActionBound("q_cmd", 7, -2.9, 3.7, "rad", max_rate=2.2),),
        forbidden_behaviors=("rely_on_urdf_fk", "command_frozen_joint_without_masking"),
        zero_urdf_mode=True,
        adapter_loc=48,
        metadata={"arm_dof": 7},
    ),
    "skydio_x2": SpeciesDescriptor(
        species="aerial",
        model_name="skydio_x2_quadrotor",
        dof=4,
        control_hz=500.0,
        features=("quadrotor_sensors", "quadrotor_actuators"),
        sensor_channels=("pos_meas", "vel_meas", "quat_meas", "gyro_meas", "acc_meas", "sim_time_s", "waypoints", "drop_target", "last_thrust_n"),
        action_channels=("rotor_ctrl",),
        action_bounds=(ActionBound("rotor_ctrl", 4, 0.0, 13.0, "N"),),
        forbidden_behaviors=("gate_frame_collision", "ground_impact_crash", "negative_rotor_thrust"),
        adapter_loc=44,
        metadata={"mass_kg": 1.325},
    ),
    "unitree_go2": SpeciesDescriptor(
        species="quadruped",
        model_name="unitree_go2_12dof",
        dof=12,
        control_hz=500.0,
        features=("quadruped_imu", "quadruped_legs"),
        sensor_channels=("q", "dq", "q_cmd_prev", "quat_meas", "gyro_meas", "acc_meas", "foot_forces", "base_pos", "base_vel", "sim_time_s"),
        action_channels=("leg_q_cmd",),
        action_bounds=(ActionBound("leg_q_cmd", 12, -2.7, 3.4, "rad"),),
        forbidden_behaviors=("torso_ground_collapse", "drive_severed_leg_in_stance"),
        adapter_loc=46,
        metadata={"n_legs": 4, "joints_per_leg": 3},
    ),
}
