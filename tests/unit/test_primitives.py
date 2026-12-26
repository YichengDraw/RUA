"""Primitive contract checks using only local encoder packets and capabilities."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from rua.hal import DummyTableHAL, RobotCapabilities, RobotObservation
from rua.primitives import (
    ControlOutput,
    Grip,
    Hold,
    MicroPolicy,
    MoveJoint,
    PrimitiveRegistry,
    PrimitiveSpec,
    default_registry,
)


@pytest.fixture
def hal():
    caps = RobotCapabilities(
        dof=3, arms=1, action_modes=("joint_pos",), has_depth=False,
        has_effort=False, has_tactile=False, gripper_width_index=2,
    )
    # An explicit capabilities-only object makes accidental device I/O fail.
    return SimpleNamespace(capabilities=caps)


def observed(*q):
    return RobotObservation(0, np.asarray(q), np.zeros(len(q)))


def test_registry_introspection_is_local_and_json_ready():
    reg = default_registry()
    assert list(reg) == ["hold", "move_joint", "grip"]
    docs = json.loads(json.dumps(reg.describe(), allow_nan=False))
    assert docs["grip"]["required_caps"] == ["joint_pos", "gripper_width_index"]
    assert docs["move_joint"]["params"]["index"]["type"] == "integer"
    assert docs["hold"]["params"]["ticks"]["default"] == 1
    assert docs["hold"]["arguments"] == []
    assert reg.validate("move_joint") == {"index": 0, "delta": 0.1, "ticks": 3}
    assert reg.spec("grip") == Grip.spec
    with pytest.raises(ValueError, match="duplicate"):
        reg.register(Hold)
    with pytest.raises(ValueError, match="unknown primitive"):
        reg.spec("missing")


def test_custom_policy_is_injectable_and_checks_sensor_before_binding(hal):
    reg = PrimitiveRegistry()

    @reg.register
    class Contact:
        spec = PrimitiveSpec(
            "contact", "Check touch", {"limit": (0, 2, 1)},
            ("has_tactile",), arguments=("item",),
        )

        def bind(self, hal, params):
            self.limit = params["limit"]

        def step(self, obs, context):
            return ControlOutput(obs.q.copy(), done=bool(obs.tactile[0] > self.limit))

    assert list(reg) == ["contact"]
    assert reg.describe()["contact"]["arguments"] == ["item"]
    assert "contact" not in default_registry()
    with pytest.raises(ValueError, match="has_tactile"):
        reg.bind("contact", hal)
    hal.capabilities = replace(hal.capabilities, has_tactile=True)
    low = reg.bind("contact", hal, {"limit": 0.1})
    high = reg.bind("contact", hal)
    assert isinstance(low, Contact) and low is not high
    assert isinstance(low, MicroPolicy)
    obs = replace(observed(0, 0, 0.08), tactile=np.array([0.5]))
    assert low.step(obs, {}).done and not high.step(obs, {}).done


@pytest.mark.parametrize(
    "name,params",
    [
        ("move_joint", {"delta": float("nan")}),
        ("move_joint", {"delta": float("inf")}),
        ("move_joint", {"delta": "0.01"}),
        ("move_joint", {"index": 1.5}),
        ("move_joint", {"index": -1}),
        ("move_joint", {"index": 2}),
        ("move_joint", {"index": 3}),
        ("hold", {"ticks": 0}),
        ("hold", {"ticks": 1.5}),
        ("hold", {"ticks": True}),
        ("hold", {"unknown": 3}),
        ("grip", {"width_m": -0.01}),
        ("grip", {"width_m": 0.081}),
    ],
)
def test_binding_rejects_bad_commands_before_any_io(hal, name, params):
    reg = default_registry()
    with pytest.raises(ValueError):
        reg.validate(name, params, hal.capabilities)
    with pytest.raises(ValueError):
        reg.bind(name, hal, params)


def test_no_implicit_jaw_or_unsupported_action_modes(hal):
    reg = default_registry()
    hal.capabilities = replace(hal.capabilities, gripper_width_index=None)
    with pytest.raises(ValueError, match="gripper_width_index"):
        reg.bind("grip", hal)
    hal.capabilities = replace(hal.capabilities, action_modes=("torque",))
    for name in reg:
        with pytest.raises(ValueError, match="joint_pos"):
            reg.bind(name, hal)


def test_hold_uses_first_observation_and_resets_state_on_rebind(hal):
    policy = Hold()
    obs = observed(1.0, 2.0, 0.08)
    with pytest.raises(RuntimeError):
        policy.step(obs, {})
    policy.bind(hal, {"ticks": 2})
    first = policy.step(obs, {})
    assert not first.done and first.mode == "joint_pos"
    first.action[1] = -5.0
    later = observed(1.0, 1.9, 0.08)
    last = policy.step(later, {})
    np.testing.assert_array_equal(last.action, [1.0, 2.0, 0.08])
    assert last.done
    with pytest.raises(RuntimeError):
        policy.step(later, {})
    policy.bind(hal, {})
    np.testing.assert_array_equal(policy.step(later, {}).action, later.q)


def test_prebound_composition_tracks_live_encoders_and_dispatches_final_target(hal):
    reg = default_registry()
    move = reg.bind("move_joint", hal, {"index": 1, "delta": 0.3})
    jaw = reg.bind("grip", hal)
    initial = observed(1.0, 0.0, 0.08)
    first = move.step(initial, {})
    np.testing.assert_allclose(first.action, [1.0, 0.1, 0.08])
    assert not first.done
    # The encoder lags the last command, so divide the remaining 0.24 over two ticks.
    second = move.step(observed(1.0, 0.06, 0.08), {})
    np.testing.assert_allclose(second.action, [1.0, 0.18, 0.08])
    assert not second.done
    last = move.step(observed(1.0, 0.14, 0.08), {})
    assert last.done
    np.testing.assert_allclose(last.action, [1.0, 0.3, 0.08])
    # done denotes the final issued command. The actual arm is still at 0.27.
    obs = observed(1.0, 0.27, 0.08)
    for i, width in enumerate((0.06, 0.04, 0.02)):
        out = jaw.step(obs, {})
        assert out.done == (i == 2)
        np.testing.assert_allclose(out.action, [1.0, 0.27, width])
        obs = observed(*out.action)


def test_bind_uses_explicit_jaw_index_and_rejects_wrong_observation_shape(hal):
    hal.capabilities = replace(hal.capabilities, gripper_width_index=0)
    policy = default_registry().bind("grip", hal, {"width_m": 0, "ticks": 1})
    with pytest.raises(ValueError, match="joint positions"):
        policy.step(observed(0, 1), {})
    result = policy.step(observed(0.06, 1, -1), {})
    np.testing.assert_array_equal(result.action, [0, 1, -1])
    with pytest.raises(ValueError, match="arm joint"):
        MoveJoint().bind(hal, {"index": 0})


def test_dummy_device_receives_each_command_including_last_tick():
    now = 0
    device = DummyTableHAL(clock_ns=lambda: now)
    reg = default_registry()
    commands = [reg.bind(name, device) for name in ("hold", "move_joint", "grip")]
    times = []
    for policy in commands:
        while True:
            out = policy.step(device.observe(), {})
            measured = device.step(out.action, mode=out.mode)
            times.append(measured.timestamp_ns)
            now += 50_000_000
            if out.done:
                break
    assert times == [50_000_000 * i for i in range(7)]
    assert measured.gripper_width_m[0] > out.action[-1] == 0.02
    final = device.observe()
    assert 0.09 < final.q[0] < 0.1
    assert 0.02 < final.gripper_width_m[0] < 0.022
    device.close()
