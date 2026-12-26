"""P0 sensor boundary, time semantics and plugin discovery."""

from dataclasses import FrozenInstanceError, fields, replace
from types import SimpleNamespace
import time

import numpy as np
import pytest

from rua import registry
from rua.hal import (
    CameraFrame,
    DummyTableHAL,
    RobotCapabilities,
    RobotHAL,
    RobotObservation,
)
from rua.registry import list_hals, make_hal, register_hal


def test_only_sensor_fields_are_exposed():
    hal = make_hal("dummy", dof=4)
    assert isinstance(hal, RobotHAL)
    assert hal.capabilities == RobotCapabilities(
        4, 1, ("joint_pos", "joint_delta"), True, True, False, gripper_width_index=3
    )
    assert hal.capabilities.live_physics is True
    obs = hal.reset(seed=7)
    assert type(obs) is RobotObservation
    assert {f.name for f in fields(obs)} == {
        "timestamp_ns",
        "q",
        "dq",
        "effort",
        "gripper_width_m",
        "tactile",
        "cameras",
        "control_hz",
    }
    assert {f.name for f in fields(obs.cameras[0])} == {
        "name",
        "rgb",
        "depth_m",
        "intrinsics",
        "extrinsics",
        "frame",
        "timestamp_ns",
    }
    for record in (obs, obs.cameras[0]):
        assert not hasattr(record, "__dict__")
        with pytest.raises(TypeError):
            replace(record, extra={"object": np.eye(4)})
        with pytest.raises(FrozenInstanceError):
            record.timestamp_ns = 0
    assert obs.q.shape == obs.dq.shape == obs.effort.shape == (4,)
    assert obs.gripper_width_m.shape == (1,)
    assert obs.q[-1] == obs.gripper_width_m[0] == 0.08
    assert obs.tactile is None
    assert not hasattr(hal, "env")
    hal.close()


def test_snapshots_detach_all_input_buffers():
    q = np.array([1.0, 0.03])
    rgb = np.full((4, 8, 3), 127, dtype=np.uint8)[:, ::2]
    depth = np.ones((4, 4), np.float32)
    cameras = [CameraFrame("tool", rgb, depth, np.eye(3), np.eye(4), "wrist", 3)]
    obs = RobotObservation(4, q, q, q, q[1:], q, cameras)
    q.fill(0)
    depth.fill(0)
    rgb.fill(0)
    cameras.clear()
    camera = obs.cameras[0]
    assert camera.depth_m.min() == 1 and camera.rgb.min() == 127
    assert obs.q[0] == 1 and obs.gripper_width_m[0] == 0.03
    for record in (obs, camera):
        for field in fields(record):
            array = getattr(record, field.name)
            if isinstance(array, np.ndarray):
                assert not array.flags.writeable
                with pytest.raises(ValueError):
                    array.flat[0] = 0
                with pytest.raises(ValueError):
                    array.setflags(write=True)


def test_live_motion_uses_elapsed_time_without_polling():
    now = 1_000_000_000
    hal = DummyTableHAL(dof=3, control_hz=50, clock_ns=lambda: now)
    q0 = hal.reset(seed=9)
    target = np.array([0.3, 0.2, 0.02])
    sent = hal.step(target)
    target[:] = 1
    np.testing.assert_array_equal(sent.q, q0.q)
    assert sent.dq[0] > 0 and sent.dq[-1] < 0
    now += 5_000_000
    early = hal.observe()
    assert 0 < early.q[0] < 0.3
    assert early.control_hz == 50
    assert early.timestamp_ns == now
    assert early.cameras[0] is q0.cameras[0]
    # Polls alone cannot advance the servo when no time has elapsed.
    np.testing.assert_array_equal(hal.observe().q, early.q)
    now += 1_000_000_000
    final = hal.observe()
    np.testing.assert_allclose(final.q, [0.3, 0.2, 0.02])
    assert final.cameras[0].timestamp_ns == now
    assert final.gripper_width_m[0] == final.q[-1]
    hal.step(np.array([-0.25, 0.1, -0.05]), mode="joint_delta")
    now += 1_000_000_000
    np.testing.assert_allclose(hal.observe().q, [0.05, 0.3, 0.0])
    hal.step(np.array([8.0, -4.0, 0.15]))
    now += 1_000_000_000
    np.testing.assert_allclose(hal.observe().q, [np.pi, -np.pi, 0.08])
    now -= 1
    with pytest.raises(ValueError, match="monotonic"):
        hal.observe()
    hal.close()
    hal.close()
    with pytest.raises(RuntimeError, match="closed"):
        hal.observe()


def test_default_clock_updates_while_client_is_idle():
    hal = DummyTableHAL()
    initial = hal.step(np.zeros(hal.capabilities.dof))
    time.sleep(0.003)
    later = hal.observe()
    assert later.timestamp_ns > initial.timestamp_ns
    assert 0 <= later.q[-1] < initial.q[-1]
    hal.close()


def test_seeded_sensor_noise_and_uncalibrated_camera():
    now = 0
    hal = DummyTableHAL(clock_ns=lambda: now)
    frame = hal.reset(seed=17).cameras[0]
    assert frame.depth_m.dtype == np.float32
    assert frame.rgb.dtype == np.uint8
    assert frame.depth_m.shape == frame.rgb.shape[:2]
    assert frame.intrinsics.shape == (3, 3) and frame.extrinsics.shape == (4, 4)
    assert np.std(frame.depth_m[-6:]) > 0
    now += 50_000_000
    assert not np.array_equal(hal.observe().cameras[0].depth_m, frame.depth_m)
    np.testing.assert_array_equal(hal.reset(seed=17).cameras[0].depth_m, frame.depth_m)
    raw = replace(frame, intrinsics=None, extrinsics=None, rgb=None)
    assert raw.depth_m is not None
    hal.close()


@pytest.mark.parametrize(
    "data",
    [
        {"timestamp_ns": -1},
        {"control_hz": np.nan},
        {"control_hz": 0},
        {"q": np.array([np.nan])},
        {"dq": np.zeros((1, 1))},
        {"effort": np.ones(2)},
        {"gripper_width_m": np.array([-0.02])},
        {"tactile": np.array([np.inf])},
        {"cameras": ({"depth": 1},)},
    ],
)
def test_invalid_readings(data):
    with pytest.raises((ValueError, TypeError)):
        replace(RobotObservation(1, np.zeros(1), np.zeros(1)), **data)


def test_invalid_camera_and_device_metadata():
    frame = CameraFrame("front", None, np.ones((2, 3), np.float32), None, None)
    for change in (
        dict(rgb=np.ones((2, 3, 3))),
        dict(rgb=np.ones((2, 4, 3), np.uint8)),
        dict(depth_m=np.ones((2, 3))),
        dict(depth_m=np.full((2, 3), np.nan, np.float32)),
        dict(depth_m=None),
        dict(extrinsics=np.eye(3)),
        dict(frame="scene"),
    ):
        with pytest.raises(ValueError):
            replace(frame, **change)
    with pytest.raises(ValueError, match="timestamp"):
        RobotObservation(
            1, np.zeros(1), np.zeros(1), cameras=(replace(frame, timestamp_ns=2),)
        )
    caps = RobotCapabilities(2, 1, ("joint_pos",), True, False, False)
    assert caps.gripper_width_index is None
    for change in (dict(dof=0), dict(action_modes=()), dict(gripper_width_index=2)):
        with pytest.raises(ValueError):
            replace(caps, **change)
    for change in (dict(depth_noise_m=-0.01), dict(dof=-1), dict(control_hz=np.inf)):
        with pytest.raises(ValueError):
            DummyTableHAL(**change)


def test_invalid_commands_do_not_change_the_target():
    now = 0
    hal = DummyTableHAL(dof=2, clock_ns=lambda: now)
    start = hal.observe()
    for command in ([0], [0, 0, 0], [[0, 0]], [np.nan, 0], [np.inf, 0], [1j, 0]):
        with pytest.raises(ValueError):
            hal.step(np.asarray(command))
    with pytest.raises(ValueError, match="mode"):
        hal.step(np.zeros(2), mode="torque")
    now += 1_000_000_000
    np.testing.assert_array_equal(hal.observe().q, start.q)
    hal.close()


def test_registry_discovery_is_lazy(monkeypatch):
    # Isolate test registrations from the applications running in this process.
    monkeypatch.setattr(registry, "_factories", {"dummy": DummyTableHAL})
    loaded = []

    def discover(*, group):
        assert group == "rua.adapters"

        def load():
            loaded.append("external")
            return DummyTableHAL

        return [SimpleNamespace(name="external", load=load)]

    monkeypatch.setattr(registry.metadata, "entry_points", discover)

    @register_hal("custom")
    class Custom(DummyTableHAL):
        pass

    assert list_hals() == ("custom", "dummy", "external")
    assert register_hal("custom", Custom) is Custom
    assert isinstance(make_hal("custom"), Custom)
    assert loaded == []
    assert make_hal("external", dof=5).capabilities.dof == 5
    assert loaded == ["external"]
    with pytest.raises(ValueError, match="already"):
        register_hal("dummy", Custom)
    with pytest.raises(KeyError, match="Unknown HAL"):
        make_hal("missing")
    monkeypatch.setattr(
        registry.metadata, "entry_points", lambda **kw: discover(**kw) * 2
    )
    with pytest.raises(ValueError, match="Multiple"):
        make_hal("external")
    register_hal("broken", object)
    with pytest.raises(TypeError, match="RobotHAL"):
        make_hal("broken")
