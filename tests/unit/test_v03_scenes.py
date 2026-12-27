"""Offline mechanism, assembly, tool and stick-robot checks."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np
import pytest

from rua.hal import RobotObservation
from rua.sim import ManiSkillHAL, MuJoCoHAL


def _load_simulator():
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        pytest.importorskip("mujoco")
    except pytest.skip.Exception as exc:
        # The pytest skip exception cannot be pickled across processes.
        return str(exc)


@pytest.fixture(scope="module")
def simulator(tmp_path_factory):
    # Keep the native GL context and its logs isolated. The lazy-import test
    # in test_sim_hardware must see a process that has never loaded MuJoCo.
    with ProcessPoolExecutor(
        max_workers=1, mp_context=get_context("spawn"), initializer=os.chdir,
        initargs=(tmp_path_factory.mktemp("mujoco"),),
    ) as worker:
        reason = worker.submit(_load_simulator).result()
        if reason:
            pytest.skip(reason)
        yield worker


def _build(scene, seed=2, **kwargs):
    import mujoco

    from examples.quickstart_mujoco import demo_xml

    robot = mujoco.MjSpec.from_string(demo_xml())
    robot.option.timestep = 0.004  # The scene must select 500 Hz even for a 250 Hz source.
    return MuJoCoHAL(
        robot, scene_type=scene, table_center_xy=(0.52, 0), table_top_z=0,
        camera_width=192, camera_height=144, seed=seed, noise="clean", **kwargs,
    )


def _pixel(camera, point):
    """Sample the measured depth and colour on the ray to a known fixture."""
    pose = camera.extrinsics
    p = (np.asarray(point) - pose[:3, 3]) @ pose[:3, :3]
    x, y, _ = np.rint(camera.intrinsics @ p / p[2]).astype(int)
    assert 0 <= y < camera.depth_m.shape[0] and 0 <= x < camera.depth_m.shape[1]
    return float(p[2] - camera.depth_m[y, x]), camera.rgb[y, x].astype(float)


def _check_socket(hal, audit, overhead, gap, depth):
    socket = audit["socket"]
    peg = hal._model.body("obj_peg_red")
    assert hal._model.body("socket_block").jntnum[0] == 0
    assert peg.mass[0] == pytest.approx(0.09 if depth == 0.044 else 0.10)
    np.testing.assert_allclose(hal._model.geom("obj_peg_red_geom").size,
                               [0.014, 0.014, 0.042 if depth == 0.044 else 0.046])
    assert socket["insert_axis"] == [0, 0, -1]
    assert socket["bottom_z_m"] == pytest.approx(0.010)
    assert socket["top_z_m"] == pytest.approx(0.010 + depth)
    assert socket["clearance_m"] == pytest.approx(gap)
    for axis, index in (("x", 0), ("y", 1)):
        for side in (-1, 1):
            wall = hal._model.geom(f"socket_{axis}_{side}")
            assert side * wall.pos[index] - wall.size[index] == pytest.approx(0.014 + gap)
    # Check that the camera sees all the way down to the recessed floor.
    offset, _ = _pixel(overhead, socket["center"])
    assert offset == pytest.approx(-depth, abs=0.001)


def _check_ride(hal, q, audit):
    slide = audit["articulations"]["art_drawer_slide"]
    axis = np.array(slide["axis_world"])
    start = np.array(audit["objects"]["obj_peg_red"]["pos"])
    floor = hal._model.geom("drawer_floor")
    roof = hal._model.geom("cabinet_roof")
    assert start[2] == pytest.approx(floor.pos[2] + floor.size[2] + 0.042, abs=0.0005)
    assert start[2] + 0.042 < roof.pos[2] - roof.size[2]

    # A 1.52 N pull for 1.2 s. No joint state edits or peg attachment.
    hal.inject_impulse("handle_drawer", axis * 1.52 * 1.2, duration_substeps=600)
    for _ in range(32):
        hal.step(q)
        state = hal._ground_truth_audit()
        travel = state["articulations"]["art_drawer_slide"]["qpos"]
        peg = state["objects"]["obj_peg_red"]
        np.testing.assert_allclose(peg["pos"], start + axis * travel, atol=0.001)
        assert np.linalg.norm(peg["quat"][1:3]) < 0.01
    assert 0.20 < travel <= 0.221
    for camera in hal.observe().cameras:
        offset, (r, g, b) = _pixel(camera, peg["pos"])
        assert 0 < offset < 0.05 and r > 2 * max(g, b)
    hal.reset(render_cameras=False)
    assert hal._ground_truth_audit()["articulations"]["art_drawer_slide"]["qpos"] == 0


def _check_scene(scene, seed, names, joint, limits):
    with closing(_build(scene, seed)) as hal:
        obs = hal.reset()
        assert isinstance(obs, RobotObservation)
        assert hal.capabilities.arms == 1 and hal.capabilities.dof == 6
        assert hal.arm_joint_indices == (0, 1, 2, 3)
        assert obs.q.shape == obs.dq.shape == (6,)
        assert hal._model.opt.timestep == pytest.approx(0.002)
        q = obs.q
        for _ in range(5):
            tick = hal.step(q)
            assert np.isfinite(tick.q).all() and np.isfinite(tick.dq).all()
            assert np.isfinite(hal._data.qpos).all() and np.isfinite(hal._data.qvel).all()
        obs = hal.observe()
        assert [c.name for c in obs.cameras] == ["overhead", "side"]
        overhead, side = obs.cameras
        for cam in obs.cameras:
            assert cam.rgb.shape == (144, 192, 3) and cam.depth_m.shape == (144, 192)
            assert np.isfinite(cam.depth_m).all() and cam.depth_m.max() > 0
        assert not any(hasattr(obs, k) for k in ("objects", "articulations", "socket", "target_zone"))
        audit = hal._ground_truth_audit()
        assert audit["step_count"] == 5 and audit["sim_time_s"] == pytest.approx(0.25)
        assert audit["episode_max_penetration_m"] < 0.001
        assert audit["episode_max_contact_force_n"] < 20
        assert set(audit["objects"]) == set(names)
        assert set(audit["articulations"]) == ({joint} if joint else set())
        for obj in audit["objects"].values():
            assert np.linalg.norm(obj["linvel"]) < 0.01

        if joint:
            art = audit["articulations"][joint]
            assert art["qpos"] == pytest.approx(0.0, abs=1e-8)
            assert art["qvel"] == pytest.approx(0.0, abs=1e-8)
            assert art["range"] == pytest.approx(limits)
            handle = audit["objects"][names[0]]["pos"]
            offset, (r, g, b) = _pixel(side, handle)
            assert 0 < offset < 0.05 and r > 2 * max(g, b)
            if joint == "art_drawer_slide":
                assert art["type"] == "slide" and art["axis_world"][0] < -0.96
                assert handle[2] == pytest.approx(0.11)
            else:
                assert art["type"] == "hinge" and art["axis_world"] == [0, 0, 1]
                radius = np.linalg.norm(np.subtract(handle[:2], art["anchor_world"][:2]))
                assert radius == pytest.approx(0.165 if scene == "articulated_door" else 0.095)
            if scene == "articulated_door":
                hal.inject_impulse("handle_door", [-3.0, 0, 0], duration_substeps=100)
                for _ in range(4):
                    hal.step(q)
                opened = hal._ground_truth_audit()
                assert opened["objects"]["handle_door"]["pos"][0] < handle[0] - 0.01
                assert opened["articulations"][joint]["qpos"] * sum(limits) > 0
                assert opened["episode_max_penetration_m"] == 0
                # Reseeding the same HAL changes hinge side and restores a closed door.
                hal.reset(seed=seed + 1, render_cameras=False)
                reset = hal._ground_truth_audit()["articulations"][joint]
                assert reset["range"] == pytest.approx([-limits[1], -limits[0]])
                assert reset["qpos"] == 0

        if scene == "workshop":
            _check_socket(hal, audit, overhead, 0.0016, 0.044)
            _check_ride(hal, q, audit)
        elif scene == "mating_peg":
            _check_socket(hal, audit, overhead, 0.0015, 0.045)
        else:
            assert "socket" not in audit

        if scene in ("nonprehensile_push", "nonprehensile_tool"):
            expected = [0.60, 0.12] if scene == "nonprehensile_push" else [0.54, 0.06]
            np.testing.assert_allclose(audit["target_zone"]["xy"], expected)
            assert audit["target_zone"]["yaw"] == 0
            pad = hal._model.geom("rua_target_zone")
            assert pad.contype[0] == pad.conaffinity[0] == 0
        else:
            assert "target_zone" not in audit

        if scene == "nonprehensile_push":
            np.testing.assert_allclose(hal._model.geom("obj_slab_blue_geom").size, [0.075, 0.055, 0.024])
        elif scene == "nonprehensile_tool":
            np.testing.assert_allclose(hal._model.geom("tool_shaft").size, [0.105, 0.01, 0.01])
            np.testing.assert_allclose(hal._model.geom("tool_prong").size, [0.01, 0.0375, 0.01])
            np.testing.assert_allclose(hal._model.geom("obj_puck_red_geom").size, [0.026, 0.026, 0.022])
        elif scene == "nonprehensile_upright":
            np.testing.assert_allclose(hal._model.geom("obj_peg_green_geom").size, [0.065, 0.016, 0.016])


@pytest.mark.parametrize("scene,seed,names,joint,limits", [
    ("articulated_drawer", 2, ["handle_drawer"], "art_drawer_slide", [0, 0.24]),
    ("articulated_door", 2, ["handle_door"], "art_door_hinge", [-1.55, 0]),
    ("articulated_door", 1, ["handle_door"], "art_door_hinge", [0, 1.55]),
    ("articulated_valve", 2, ["handle_valve"], "art_valve_hinge", [-1.8, 1.8]),
    ("mating_peg", 2, ["obj_peg_red"], None, None),
    ("nonprehensile_push", 2, ["obj_slab_blue"], None, None),
    ("nonprehensile_tool", 2, ["obj_tool_yellow", "obj_puck_red"], None, None),
    ("nonprehensile_upright", 2, ["obj_peg_green"], None, None),
    ("workshop", 2, ["handle_drawer", "obj_peg_red"], "art_drawer_slide", [0, 0.22]),
])
def test_procedural_scene(simulator, scene, seed, names, joint, limits):
    simulator.submit(_check_scene, scene, seed, names, joint, limits).result()


def _check_mating_tolerance(gap):
    with closing(_build("mating_peg", mating_clearance_m=gap, camera_names=())) as hal:
        m, d = hal._model, hal._data
        socket = hal._ground_truth_audit()["socket"]
        assert socket["clearance_m"] == pytest.approx(gap)
        block = m.body("socket_block")
        peg = d.joint("obj_peg_red_freejoint").qpos
        peg[3:] = block.quat
        peg[:3] = [*socket["center"][:2], socket["bottom_z_m"] + 0.047]
        # A seated peg clears the walls until the lateral displacement exceeds the gap.
        axis = d.xmat[block.id].reshape(3, 3)[:, 0].copy()
        peg[:3] += axis * (gap - 0.00001)
        hal._mj.mj_forward(m, d)
        assert d.ncon == 0
        peg[:3] += axis * 0.00002
        hal._mj.mj_forward(m, d)
        assert d.ncon > 0
        wall = m.geom("socket_x_1").id
        assert all(c.dist < 0 and wall in c.geom for c in d.contact)


@pytest.mark.parametrize("gap", [0.001, 0.0015, 0.002])
def test_mating_clearance(simulator, gap):
    simulator.submit(_check_mating_tolerance, gap).result()


class _Stick:
    action_space = SimpleNamespace(shape=(1, 7), low=-np.ones((1, 7)), high=np.ones((1, 7)))

    def __init__(self):
        self.unwrapped = SimpleNamespace()
        self.q = np.linspace(-0.3, 0.3, 7)

    def reset(self, *, seed=None):
        return {"agent": {"qpos": self.q[None, :], "qvel": np.zeros((1, 7))}}, {}

    def step(self, action):
        assert action.shape == (7,) and action.dtype == np.float32
        self.q = action
        return self.reset()[0], 0.0, False, False, {}

    def close(self):
        pass


def test_maniskill_stick_preserves_all_seven_drives():
    with closing(ManiSkillHAL("PushT-v1", env_factory=_Stick)) as hal:
        obs = hal.reset()
        assert obs.q.size == hal.action_dim == hal.capabilities.dof == 7
        assert obs.gripper_width_m is None
        target = np.linspace(0.6, -0.6, 7)
        obs = hal.step(target)
        np.testing.assert_allclose(obs.q, target)
        delta = np.full(7, 0.05)
        obs = hal.step(delta, mode="joint_delta")
        np.testing.assert_allclose(obs.q, target + delta)
        assert obs.gripper_width_m is None
        with pytest.raises(ValueError, match="action length"):
            hal.step(np.zeros(8))


@pytest.mark.parametrize("destination", ["goal_region", "goal_tee"])
def test_maniskill_destinations_and_detached_actors(destination):
    env = _Stick()
    names = ("peg", "box", "charger", "receptacle", "l_shape_tool", "tee", destination)
    for i, name in enumerate(names):
        pose = SimpleNamespace(p=np.array([[0.1, 0.2, float(i)]]), q=np.array([[1, 0, 0, 0]]))
        setattr(env.unwrapped, name, SimpleNamespace(pose=pose))
    with closing(ManiSkillHAL(env_factory=lambda: env)) as hal:
        obs = hal.reset()
        assert not hasattr(obs, "objects") and not hasattr(obs, "target_xyz_m")
        np.testing.assert_allclose(hal.task_goal_xyz(), [0.1, 0.2, 6.0])
        audit = hal._ground_truth_audit()
        assert set(audit["objects"]) == set(names)
        audit["objects"][destination]["pos"][0] = 99
        assert hal.task_goal_xyz()[0] == pytest.approx(0.1)
