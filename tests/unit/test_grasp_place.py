"""Sensor-only tabletop placement and rigid grasp transfer."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from rua.engine import UniversalGraspPlaceEngine, _MotionBlocked
from rua.grasp import GraspSynthesizer, PlaceSynthesizer
from rua.hal import RobotObservation
from rua.types import (
    GraspCandidate, HandSpec, JointSpec, PerceivedObject, RobotMorphology,
    SceneSnapshot, Transform, rodrigues,
)


def _tabletop(shape="box"):
    up = np.array([0.0, 0.0, 1.0])
    center = np.array([0.3, -0.1, 0.016])
    axes = rodrigues(up, np.deg2rad(17))
    if shape == "box":
        rim = np.array([[-0.03, -0.02], [0.03, -0.02], [0.03, 0.02], [-0.03, 0.02]])
    else:
        angles = np.deg2rad(np.arange(0, 360, 15))
        rim = 0.025 * np.column_stack((np.cos(angles), np.sin(angles)))
    local = np.array([[x, y, z] for x, y in rim for z in (-0.016, 0.016)])
    points = local @ axes.T + center
    obj = PerceivedObject(
        object_id="part", points=points, normals=np.sign(local[:, 2:]) * up,
        centroid=center, bbox_min=points.min(axis=0), bbox_max=points.max(axis=0),
        obb_center=center, obb_axes=axes, obb_extents=np.ptp(local, axis=0), mean_rgb=np.zeros(3),
    )
    scene = SceneSnapshot(1, 0.0, up, (obj,), np.empty((0, 3)), points)
    hand = HandSpec("parallel_jaw", 0.1 * up, up, np.array([0., 1., 0.]), 0.085, 0., 0.04, 0.02)
    tcp = Transform(center + [0.006, 0., 0.], axes @ np.diag([1., -1., -1.]))
    grasp = GraspCandidate(
        tcp, Transform(tcp.p + 0.08 * up, tcp.R), 0.06, 0.04, 1., 1., 1., 1., "top_pinch",
        object_id=obj.object_id,
    )
    return obj, grasp, scene, hand


@pytest.mark.parametrize("shape", ["box", "cylinder"])
def test_tabletop_yaw_ring_preserves_rigid_grasp(shape):
    obj, grasp, scene, hand = _tabletop(shape)
    places = PlaceSynthesizer().synthesize(obj, grasp, scene, hand, target_xy=[0.45, 0.12])
    assert len(places) == 12
    np.testing.assert_allclose(places[0].tcp_pose.R, grasp.pose.R, atol=1e-10)
    relative_tcp = Transform(obj.obb_center, obj.obb_axes).inv() @ grasp.pose
    angles = []
    for place in places:
        turn = place.object_pose.R @ obj.obb_axes.T
        angles.append(round(np.rad2deg(np.arctan2(turn[1, 0], turn[0, 0])), 8) % 360)
        np.testing.assert_allclose(turn[:, 2], scene.table_normal, atol=1e-10)
        np.testing.assert_allclose(place.object_pose.p, [0.45, 0.12, 0.020])
        expected = place.object_pose @ relative_tcp
        np.testing.assert_allclose(place.tcp_pose.as_matrix(), expected.as_matrix(), atol=1e-10)
    assert sorted(angles) == list(range(0, 360, 30))


def test_explicit_yaw_and_candidate_limits():
    obj, grasp, scene, hand = args = _tabletop()
    synth = PlaceSynthesizer()
    yaw = np.deg2rad(-23)
    fixed = synth.synthesize(*args, target_yaw=yaw)
    expected = rodrigues(scene.table_normal, yaw) @ obj.obb_axes
    np.testing.assert_allclose(fixed[0].object_pose.R, expected, atol=1e-10)
    assert sum(p.object_pose.R[2, 2] > 0.999 for p in fixed) == 1
    assert len(synth.synthesize(*args, max_candidates=3)) == 3
    extra = synth.synthesize(*args, max_candidates=13)
    assert len(extra) == 13
    assert any(p.object_pose.R[2, 2] < 0.999 for p in extra)


def test_yaw_specific_collision_filters_and_falls_back_to_other_faces():
    obj, grasp, scene, hand = _tabletop()
    xy = [0.45, 0.12]
    obstacle = obj.points[1:2] - obj.obb_center + [*xy, 0.020]
    scene = replace(scene, obstacle_points=obstacle, all_scene_points=np.vstack((obj.points, obstacle)))
    places = PlaceSynthesizer().synthesize(obj, grasp, scene, hand, target_xy=xy)
    assert len(places) == 12
    assert not any(np.allclose(p.object_pose.R, obj.obb_axes) for p in places)
    assert any(p.object_pose.R[2, 2] < 0.999 for p in places)


def test_negative_z_pads_point_down_with_only_the_top_patch_visible():
    obj, _, scene, hand = _tabletop()
    up = scene.table_normal
    hand = replace(hand, tcp_offset=-0.1948 * up, approach_axis=-up)
    # An oblique depth crop sees the upper 9 mm of a 50 mm object. The
    # reconstructed box centre is above the actual pinch height.
    x, y = np.mgrid[-.025:.025:11j, -.025:.025:11j]
    pts = np.column_stack((x.ravel() + .30, y.ravel() - .10, .041 + .009 * (x.ravel() > .024)))
    obj = replace(
        obj, points=pts, normals=np.tile(up, (len(pts), 1)), centroid=pts.mean(axis=0),
        bbox_min=pts.min(axis=0), bbox_max=pts.max(axis=0), obb_axes=np.eye(3),
        obb_center=(pts.max(axis=0) + pts.min(axis=0)) / 2, obb_extents=np.ptp(pts, axis=0),
    )
    scene = replace(scene, objects=(obj,), all_scene_points=pts)
    grasp = GraspSynthesizer().synthesize(obj, scene, hand, strategy_filter="top_pinch")[0]
    np.testing.assert_allclose(grasp.pose.R @ hand.approach_axis, -up, atol=1e-10)
    assert grasp.pose.p[2] == pytest.approx(.025)
    places = PlaceSynthesizer().synthesize(obj, grasp, scene, hand, target_xy=[.4, .2])
    assert len(places) == 12
    for place in places:
        np.testing.assert_allclose(place.tcp_pose.R @ hand.approach_axis, -up, atol=1e-10)
        assert place.tcp_pose.p[2] == pytest.approx(.029)
        assert place.preplace_pose.p[2] > place.tcp_pose.p[2]
        assert place.retreat_pose.p[2] > place.tcp_pose.p[2]


def test_radial_tilt_preserves_rigid_transfer_and_clears_lower_edge():
    obj, grasp, scene, hand = args = _tabletop()
    synth = PlaceSynthesizer()
    base = np.array([.10, -.08])
    xy = np.array([.45, .12])
    radial = (xy - base) / np.linalg.norm(xy - base)
    straight = synth.synthesize(*args, target_xy=xy, max_candidates=1)
    tilted = synth.tilted_upright(*args, straight, base_xy=base)
    assert len(tilted) == 2
    local = Transform(obj.obb_center, obj.obb_axes).inv()
    for place, sign in zip(tilted, (-1, 1)):
        direction = place.tcp_pose.R @ hand.approach_axis
        angle = np.deg2rad(12)
        np.testing.assert_allclose(direction, np.r_[sign * np.sin(angle) * radial, -np.cos(angle)])
        np.testing.assert_allclose(place.object_pose.p[:2], xy)
        expected = place.object_pose @ local @ grasp.pose
        np.testing.assert_allclose(place.tcp_pose.as_matrix(), expected.as_matrix(), atol=1e-10)
        lowest = place.object_pose.apply(local.apply(obj.points))[:, 2].min()
        assert lowest == pytest.approx(scene.table_z_m + .004)
        for endpoint in (place.preplace_pose, place.retreat_pose):
            np.testing.assert_allclose(endpoint.R, place.tcp_pose.R)
            np.testing.assert_allclose(endpoint.p - place.tcp_pose.p, [0., 0., .08])
    assert not synth.tilted_upright(*args, tilted, base_xy=base)
    # Block the descending load above the release pose.
    obstacle = np.array([[*xy, .07]])
    blocked = replace(scene, obstacle_points=obstacle, all_scene_points=np.vstack((obj.points, obstacle)))
    assert not synth.tilted_upright(obj, grasp, blocked, hand, straight, base_xy=base)


def _engine(hand, jaw_idx=None, **metadata):
    joints = tuple(
        JointSpec(str(i), "revolute", axis, Transform.identity(), -6.28, 6.28, i)
        for i, axis in enumerate(np.tile(np.eye(3), (2, 1)))
    )
    arm = RobotMorphology("arm", Transform.identity(), joints, hand, metadata=metadata)
    caps = SimpleNamespace(live_physics=True, gripper_width_index=jaw_idx)
    return UniversalGraspPlaceEngine(SimpleNamespace(capabilities=caps), arm)


def _packet(width, joints):
    q = np.zeros(6 + joints)
    return RobotObservation(0, q, q, gripper_width_m=np.array([width]))


@pytest.mark.parametrize("hinge", [False, True])
def test_closed_reset_opens_physical_joints_before_approach(monkeypatch, hinge):
    obj, grasp, scene, hand = _tabletop()
    opened = np.array([-1.51844]) if hinge else np.array([.035, -.035])
    indices = tuple(range(6, 6 + len(opened)))
    span = .099 if hinge else .070
    hand = replace(
        hand, kind="hinge_jaw" if hinge else "parallel_jaw", max_aperture_m=span,
        hand_joint_indices=indices, hand_actuator_indices=(6,),
        open_ctrl=opened[:1], closed_ctrl=np.zeros(1), aperture_samples_m=np.array([0., span]),
    )
    engine = _engine(hand, 6 if hinge else None, hand_q_samples=np.array([opened * 0, opened]))
    obs = _packet(0., len(indices))
    engine.hal.observe = lambda: obs
    monkeypatch.setattr(engine, "_locate", lambda *a: (obs, scene, obj, None))
    monkeypatch.setattr(engine, "_select_transfer", lambda *a, **kw: (
        grasp, obs.q[:6], SimpleNamespace(clearance_m=.01), .05,
    ))
    commands = []

    def record(action, *, mode):
        assert mode == "joint_pos"
        commands.append(action)
        return _packet(span, len(indices))

    engine.hal.step = record
    trace = engine.pick_and_place(max_steps=1)
    assert trace.reason == "step_budget_exhausted" and len(commands) == 1
    np.testing.assert_allclose(commands[0][:6], obs.q[:6])
    np.testing.assert_allclose(commands[0][6:], opened)
    np.testing.assert_allclose(engine._pack_action(obs, obs.q[:6], 0.)[6:], 0.)


def test_two_drives_load_both_pads_after_gap_stops_changing(monkeypatch):
    obj, grasp, _, hand = _tabletop()
    hand = replace(
        hand, hand_joint_indices=tuple(range(6, 12)), hand_actuator_indices=(6, 7),
        open_ctrl=np.zeros(2), closed_ctrl=np.array([.8, -.8]),
        aperture_samples_m=np.array([0., .05, .085]),
    )
    closed = np.array([.8, -.4, .4, -.8, .4, -.4])
    samples = np.array([closed, closed * .33, np.zeros(6)])
    engine = _engine(hand, hand_q_samples=samples)
    commands = []

    def feedback(obs, q, *, grip_width_m, **kw):
        commands.append(engine._pack_action(obs, q, grip_width_m))
        return _packet(.05, 6), None

    monkeypatch.setattr(engine, "step_hal", feedback)
    assert engine._linked_jaw
    obs, grasp = engine._close_grasp(_packet(.085, 6), grasp, obj)
    assert grasp.close_width_m == pytest.approx(.028)
    np.testing.assert_allclose(engine._pack_action(obs, obs.q[:6], .05)[6:], samples[1])
    final = closed + (.028 / .05) * (samples[1] - closed)
    np.testing.assert_allclose(np.array(commands)[-3:, 6:], np.tile(final, (3, 1)))
    assert np.all(np.diff(np.array(commands)[:5, 6]) > 0)
    assert not engine._empty_grasp(obs, grasp)
    assert engine._empty_grasp(_packet(.028, 6), grasp)
    assert engine._empty_grasp(_packet(0., 6), grasp)
    assert engine._empty_grasp(_packet(.085, 6), grasp)
    direct = _engine(hand, hand_channels=(6, 9))
    np.testing.assert_allclose(direct._pack_action(obs, obs.q[:6], 0.)[6:], [.8, 0, 0, -.8, 0, 0])


@pytest.mark.parametrize("kind, span, minimum, target, ticks", [
    ("hinge_jaw", .099, 0., .038, 5),
    ("hinge_jaw", .070, .035, .040, 5),
    ("parallel_jaw", .070, 0., 0., 3),
    ("parallel_jaw", .075, .016, .016, 3),
    ("parallel_jaw", .080, 0., .0225, 1),
    ("multi_finger", .070, 0., .0225, 1),
])
def test_close_uses_rotated_object_span_and_holds_after_ramp(
    monkeypatch, kind, span, minimum, target, ticks,
):
    obj, grasp, _, hand = _tabletop()
    # 75 x 50 mm footprint, closing along the shorter side.
    obj = replace(obj, points=obj.centroid + 1.25 * (obj.points - obj.centroid))
    grasp = replace(grasp, close_width_m=.0225)
    engine = _engine(replace(hand, kind=kind, max_aperture_m=span, min_aperture_m=minimum))
    commands = []

    def feedback(obs, q, *, grip_width_m, **kw):
        commands.append(grip_width_m)
        return _packet(.050, 0), None

    monkeypatch.setattr(engine, "step_hal", feedback)
    obs, active = engine._close_grasp(_packet(.060, 0), grasp, obj)
    assert active.close_width_m == pytest.approx(target)
    np.testing.assert_allclose(commands, np.r_[np.linspace(.060, target, ticks + 1)[1:], target, target])
    assert not engine._empty_grasp(obs, active)
    if kind != "multi_finger":
        assert engine._empty_grasp(_packet(target, 0), active)


def test_deadband_linkage_closes_fully_and_ramps_open_on_place(monkeypatch):
    obj, grasp, _, hand = _tabletop()
    hand = replace(
        hand, kind="hinge_jaw", max_aperture_m=.128, min_aperture_m=0.,
        hand_joint_indices=tuple(range(6, 12)), hand_actuator_indices=(6, 7),
        open_ctrl=np.zeros(2), closed_ctrl=np.array([.7, -.7]),
        aperture_samples_m=np.array([0., 0., 0., 0., 0., .022, .056, .092, .128]),
    )
    closed = np.array([.7, -.47, .13, -.7, -.47, .13])
    samples = np.array([closed * (1 - k / 8) for k in range(9)])
    engine = _engine(hand, hand_q_samples=samples)
    assert engine._deadband_linkage
    cmds = []

    def feedback(obs, q, *, grip_width_m, phase="approach", **kw):
        cmds.append((phase, float(grip_width_m)))
        return _packet(.052 if phase == "approach" else float(grip_width_m), 6), None

    monkeypatch.setattr(engine, "step_hal", feedback)
    obs, active = engine._close_grasp(_packet(.115, 6), grasp, obj)
    assert active.close_width_m == pytest.approx(0.0)
    cmds.clear()
    engine._hold_grip(_packet(.052, 6), hand.max_aperture_m, ticks=10, phase="place")
    place_cmds = [w for ph, w in cmds if ph == "place"]
    # Must ramp smoothly from 0.0 -> 0.128 instead of jumping in 1 tick.
    assert len(place_cmds) >= 5 and place_cmds[0] < 0.04 and place_cmds[-1] == pytest.approx(.128)
    assert np.all(np.diff(place_cmds[:5]) > 0)


def test_unconstrained_placement_finds_off_grid_yaw_and_checks_loaded_height(monkeypatch):
    obj, grasp, scene, hand = _tabletop()
    engine = _engine(hand)
    q = np.zeros(6)
    monkeypatch.setattr(engine.grasp_synth, "synthesize", lambda *a, **kw: [grasp])
    monkeypatch.setattr(engine, "_grasp_ik", lambda *a: (q, q))
    rotation = rodrigues(scene.table_normal, np.deg2rad(13)) @ grasp.pose.R
    tcp = Transform(grasp.pose.p, rotation)
    monkeypatch.setattr(engine.chain, "forward_kinematics", lambda joints: (tcp, []))
    solves = []

    def ik(pose, seed, *, free_yaw=False):
        solves.append((pose, free_yaw))
        return q, 0., free_yaw or np.allclose(pose.R, rotation)

    monkeypatch.setattr(engine, "_solve_ik_for_pose", ik)
    kwargs = dict(mode="upright", target_xy=[.42, .15], target=None, region_bounds=None,
                  timings={}, attempt=0, lift_height_m=.06)
    _, _, place, radius = engine._select_transfer(obj, scene, q, **kwargs)
    assert next(i for i, (_, free) in enumerate(solves) if free) == 12
    np.testing.assert_allclose(place.tcp_pose.R, rotation, atol=1e-10)
    np.testing.assert_allclose(place.object_pose.p[:2], [.42, .15])
    # The 32 mm part limits the nominal lift to 112 mm above its support.
    assert place.preplace_pose.p[2] == pytest.approx(.112)
    assert place.preplace_pose.p[2] > radius + engine.min_clearance_m
    assert any(t.p[2] == pytest.approx(.112) and not free for t, free in solves)
    solves.clear()
    with pytest.raises(RuntimeError, match="no_ik_feasible_placement"):
        engine._select_transfer(obj, scene, q, target_yaw=0., **kwargs)
    assert all(not free for _, free in solves)


def test_loaded_waypoint_clears_table_and_payload_even_with_short_lift():
    obj, grasp, scene, hand = _tabletop()
    engine = _engine(hand)
    obj = replace(obj, bbox_min=np.array([.28, -.12, .2]), bbox_max=np.array([.32, -.08, .25]))
    scene = replace(scene, objects=(obj,), table_z_m=.2)
    height = engine._carry_height(
        scene, np.array([.3, -.1, .225]), np.array([.4, .1, .3]), .0469, .06, obj.object_id,
    )
    assert height == pytest.approx(.3269)


def test_wide_wrist_uses_nearest_legal_equivalent_after_ik_restart(monkeypatch):
    engine = _engine(_tabletop()[-1])
    seed = np.array([3.1, -.1, 0., 0., 0., 0.])
    restarted = np.array([-3.1, 0., 0., 0., 0., 0.])
    monkeypatch.setattr(engine.chain, "inverse_kinematics", lambda *a, **kw: (restarted, 0., 0., True))
    q, _, ok = engine._solve_ik_for_pose(Transform.identity(), seed)
    assert ok and q[0] == pytest.approx(2 * np.pi - 3.1)
    np.testing.assert_allclose(q[1:], 0.)


def test_neutral_ik_branch_is_wrapped_again_for_measured_transit(monkeypatch):
    _, grasp, _, hand = _tabletop()
    engine = _engine(hand)
    obs = _packet(.07, 0)
    q_cur = np.array([-5.8, 0., 0., 0., 0., 0.])
    obs = replace(obs, q=q_cur)
    q_goal = q_cur.copy()
    q_goal[0] += 2 * np.pi + .07

    def ik(pose, seed):
        return q_goal, 0., seed[0] != q_cur[0]

    monkeypatch.setattr(engine, "_solve_ik_for_pose", ik)
    pre, down = engine._grasp_ik(grasp, q_cur)
    np.testing.assert_allclose(pre, down)
    assert pre[0] == pytest.approx(-5.73)
    actions = []
    engine.enable_collision_planning = False
    monkeypatch.setattr(engine, "step_hal", lambda obs, q, **kw: (
        replace(obs, q=q), actions.append(q),
    ))
    engine._plan_and_move(obs, q_goal, grip_width_m=.07)
    assert len(actions) == 1
    np.testing.assert_allclose(actions[0], pre)


@pytest.mark.parametrize("obj_h,cap", [(.01, .11), (.05, .13), (.27, .22)])
def test_tabletop_lift_is_capped_even_with_a_tall_return(obj_h, cap):
    obj, _, scene, hand = _tabletop()
    engine = _engine(hand)
    scene = replace(scene, table_z_m=.2, obstacle_points=np.array([[.35, .0, .67]]))
    args = (scene, np.array([.3, -.1, .225]), np.array([.4, .1, .30]), .047, .48, obj.object_id)
    assert engine._carry_height(*args, object_height_m=obj_h) == pytest.approx(.2 + cap)
    assert engine._carry_height(*args, object_height_m=obj_h, tabletop=False) > .67


def test_lower_alternative_preserves_clearance_without_a_detour_planner():
    obj, grasp, scene, hand = _tabletop()
    engine = _engine(hand)
    engine.enable_collision_planning = False
    place = engine.place_synth.synthesize(obj, grasp, scene, hand, target_xy=[.45, .12])[0]
    pre = Transform(np.r_[place.preplace_pose.p[:2], .13], place.preplace_pose.R)
    place = replace(place, preplace_pose=pre)
    assert engine._lower_preplace(place, grasp, scene, .047) is not None
    middle = .5 * (grasp.pose.p[:2] + pre.p[:2])
    blocked = replace(scene, obstacle_points=np.array([[*middle, .05]]))
    assert engine._lower_preplace(place, grasp, blocked, .047) is None


@pytest.mark.parametrize("need_tilt", [False, True])
def test_six_axis_placement_retries_reachable_height_then_radial_tilt(monkeypatch, need_tilt):
    obj, grasp, scene, hand = _tabletop()
    engine = _engine(hand)
    q = np.zeros(6)
    monkeypatch.setattr(engine.grasp_synth, "synthesize", lambda *a, **kw: [grasp])
    monkeypatch.setattr(engine, "_grasp_ik", lambda *a: (q, q))
    monkeypatch.setattr(engine.chain, "forward_kinematics", lambda joints: (grasp.pose, []))
    commands = []

    def ik(pose, seed, *, free_yaw=False):
        axis = pose.R @ hand.approach_axis
        commands.append((pose.p[2], axis[2]))
        if need_tilt:
            feasible = np.isclose(axis[2], -np.cos(np.deg2rad(12))) and axis[0] > 0
        else:
            feasible = pose.p[2] < .09
        return q, 0., feasible

    monkeypatch.setattr(engine, "_solve_ik_for_pose", ik)
    kwargs = dict(mode="upright", target_xy=[.42, .15], target=None, region_bounds=None,
                  timings={}, attempt=0)
    _, _, place, _ = engine._select_transfer(obj, scene, q, **kwargs)
    np.testing.assert_allclose(place.object_pose.p[:2], [.42, .15])
    assert commands[0] == pytest.approx((.112, -1))
    if need_tilt:
        assert any(z == pytest.approx(.082) and a == pytest.approx(-1.) for z, a in commands)
        assert (place.tcp_pose.R @ hand.approach_axis)[0] > 0
        with pytest.raises(_MotionBlocked, match="no_ik_feasible_placement"):
            engine._select_transfer(obj, scene, q, target_yaw=0., **kwargs)
    else:
        assert place.preplace_pose.p[2] == pytest.approx(.082)
        assert place.retreat_pose.p[2] == pytest.approx(.082)
        assert all(a == pytest.approx(-1.) for _, a in commands)


def test_gap_wait_requires_two_consecutive_small_changes(monkeypatch):
    engine = _engine(_tabletop()[-1])
    widths = iter([.051, .0509, .049, .0486, .0482])
    monkeypatch.setattr(engine, "step_hal", lambda *a, **kw: (_packet(next(widths), 0), None))
    obs = engine._hold_grip(_packet(.06, 0), .02)
    assert obs.gripper_width_m[0] == pytest.approx(.0482)


def test_reacquisition_uses_last_hue_and_landing_point_only_after_loss(monkeypatch):
    obj, _, scene, hand = _tabletop()
    previous = replace(obj, color_name="red", mean_rgb=np.array([205., 48., 46.]))
    landing = np.array([.38, .1])
    partial = replace(obj, object_id="partial", obb_center=np.r_[landing + .01, .025],
                      mean_rgb=np.array([86., 33., 25.]), color_name="brown", confidence=.32)
    other = replace(partial, object_id="other", obb_center=np.r_[landing + .05, .025])
    wrong = replace(partial, object_id="green", obb_center=np.r_[landing, .025],
                    mean_rgb=np.array([35., 180., 50.]), color_name="green", confidence=1.)
    wall = replace(partial, object_id="wall", obb_center=wrong.obb_center,
                   bbox_max=partial.bbox_max + [.25, 0, 0])
    scene = replace(scene, objects=(wrong, wall, other, partial))
    engine = _engine(hand)
    engine.enable_collision_planning = False
    monkeypatch.setattr(engine, "_look_aside", lambda obs, *args: obs)
    monkeypatch.setattr(engine, "perceive", lambda *a, **kw: (scene, 0., 0.))
    monkeypatch.setattr(engine.perceiver, "resolve_query", lambda *a: wrong)
    args = (_packet(.07, 0), "red", None, "upright", {})
    with pytest.raises(_MotionBlocked, match="unresolved_query"):
        engine._locate(*args)
    assert engine._locate(*args, retry=(previous, landing))[2] is partial
    scene = replace(scene, objects=(wrong, wall))
    with pytest.raises(_MotionBlocked, match="unresolved_query"):
        engine._locate(*args, retry=(previous, landing))


@pytest.mark.parametrize("blocked", ["lift", "transit", "yaw"])
def test_loaded_retry_keeps_clamp_and_rechecks_the_lower_arrival(monkeypatch, blocked):
    obj, grasp, scene, hand = _tabletop()
    hinge = blocked == "lift"
    opened = np.array([-1.51844]) if hinge else np.zeros(2)
    closed = np.zeros(1) if hinge else np.full(2, .8)
    indices = tuple(range(6, 6 + len(opened)))
    hand = replace(hand, kind="hinge_jaw" if hinge else "parallel_jaw",
                   hand_joint_indices=indices, hand_actuator_indices=indices,
                   open_ctrl=opened, closed_ctrl=closed)
    engine = _engine(hand, 6 if hinge else None)
    initial = _packet(.85 * grasp.width_m, len(indices))
    loaded = _packet(.05, len(indices))
    engine.hal.observe = lambda: initial
    monkeypatch.setattr(engine, "_locate", lambda *a: (initial, scene, obj, None))
    monkeypatch.setattr(engine.chain, "forward_kinematics", lambda q: (grasp.pose, []))
    place = engine.place_synth.synthesize(obj, grasp, scene, hand, target_xy=[.45, .12])[0]
    pre = Transform(np.r_[place.preplace_pose.p[:2], .13], place.preplace_pose.R)
    place = replace(place, preplace_pose=pre)

    def select(*a, **kw):
        engine._preplace_q = np.r_[.13, np.zeros(5)]
        return grasp, initial.q[:6], place, .047

    checked, lifted, transits, holds = [], [], [], []
    target = .028  # 40 mm span along the closing axis, 12 mm compression.

    def ik(pose, seed):
        at_pick = np.allclose(pose.p[:2], grasp.pose.p[:2])
        if not at_pick:
            checked.append(pose)
        ok = not (blocked == "lift" and at_pick and pose.p[2] > .115)
        return np.r_[pose.p[2], np.zeros(5)], 0., ok

    def feedback(obs, q, *, grip_width_m, **kw):
        holds.append(grip_width_m)
        return (initial if grip_width_m == hand.max_aperture_m else loaded), None

    def move(obs, q, **kw):
        if kw["phase"] == "carry":
            lifted.append(q[0])
            assert kw["grip_width_m"] == pytest.approx(target)
            np.testing.assert_allclose(engine._pack_action(obs, q, kw["grip_width_m"])[6:],
                                       hand.command_for_width(target))
        return obs, None

    def plan(obs, q, **kw):
        if kw.get("phase") == "carry":
            assert kw["check_monitor"] and kw["attached_radius_m"] == .047
            assert kw["grip_width_m"] == pytest.approx(target)
            transits.append(q[0])
            if len(transits) <= {"lift": 0, "transit": 1, "yaw": 2}[blocked]:
                raise _MotionBlocked("no_safe_carry_path")
        return obs, .01, None

    monkeypatch.setattr(engine, "_select_transfer", select)
    monkeypatch.setattr(engine, "_solve_ik_for_pose", ik)
    monkeypatch.setattr(engine, "step_hal", feedback)
    monkeypatch.setattr(engine, "_move_joint_linear", move)
    monkeypatch.setattr(engine, "_plan_and_move", plan)
    # Only the lift uses real Cartesian interpolation in this command test.
    linear = engine._move_cartesian_linear
    monkeypatch.setattr(engine, "_move_cartesian_linear", lambda obs, *a, **kw: (
        linear(obs, *a, **kw) if kw.get("phase") == "carry" else (obs, None)
    ))
    trace = engine.pick_and_place(target_xy=[.45, .12])
    assert trace.success and trace.reason == "completed"
    np.testing.assert_allclose(holds[:5], np.linspace(grasp.width_m, target, 6)[1:])
    np.testing.assert_allclose(holds[5:7], target)
    np.testing.assert_allclose(holds[7:], hand.max_aperture_m)
    assert np.all(np.diff(lifted) > 0)
    assert lifted[-1] == pytest.approx(.1 if blocked == "lift" else .13)
    expected = {"lift": [.1], "transit": [.13, .1], "yaw": [.13, .1, .13]}
    assert transits == pytest.approx(expected[blocked])
    assert [p.p[2] for p in checked[:3]] == pytest.approx([.1, place.tcp_pose.p[2], .1])
    if blocked == "yaw":
        assert len(checked) == 6
        assert not np.allclose(checked[-2].R, place.tcp_pose.R)
        np.testing.assert_allclose(checked[-2].R[:, 2], place.tcp_pose.R[:, 2])
    else:
        assert len(checked) == 3


@pytest.mark.parametrize("failure", ["empty_grasp", "drop"])
def test_negative_z_wrist_opens_and_lifts_before_home_plan(monkeypatch, failure):
    obj, grasp, scene, hand = _tabletop()
    hand = replace(hand, tcp_offset=-.1948 * scene.table_normal, approach_axis=-scene.table_normal)
    engine = _engine(hand)
    home = np.linspace(.1, .6, 6)
    engine.morphology = replace(engine.morphology, home_q=home)
    engine.max_recovery_attempts = 1
    initial = _packet(grasp.width_m, 0)
    engine.hal.observe = lambda: initial
    monkeypatch.setattr(engine, "_locate", lambda *a: (initial, scene, obj, None))
    monkeypatch.setattr(engine.chain, "forward_kinematics", lambda q: (grasp.pose, []))
    place = engine.place_synth.synthesize(obj, grasp, scene, engine._tcp_hand)[0]
    monkeypatch.setattr(engine, "_select_transfer", lambda *a, **kw: (
        grasp, initial.q, place, .047,
    ))
    monkeypatch.setattr(engine, "_lift_payload", lambda obs, *a: (
        obs, SimpleNamespace(kind="drop", detail={}),
    ))
    events = []

    def hold(obs, width_m, **kw):
        if kw.get("phase") == "idle":
            assert width_m == hand.max_aperture_m
            events.append("open")
            return _packet(width_m, 0)
        return _packet(width_m if failure == "empty_grasp" else .05, 0)

    def linear(obs, start, end, **kw):
        if kw.get("phase") == "idle":
            assert obs.gripper_width_m[0] == kw["grip_width_m"] == hand.max_aperture_m
            np.testing.assert_allclose(end.p - start.p, [0., 0., .06])
            np.testing.assert_allclose(end.R, start.R)
            events.append("up")
            return replace(obs, q=np.full(6, .2)), None
        return obs, None

    def plan(obs, q, **kw):
        if kw.get("phase") == "idle":
            np.testing.assert_allclose(obs.q, .2)
            np.testing.assert_allclose(q, home)
            assert kw["grip_width_m"] == hand.max_aperture_m
            events.append("home")
        return obs, .01, None

    monkeypatch.setattr(engine, "_hold_grip", hold)
    monkeypatch.setattr(engine, "_move_cartesian_linear", linear)
    monkeypatch.setattr(engine, "_plan_and_move", plan)
    trace = engine.pick_and_place()
    assert [d["kind"] for d in trace.disturbances] == [failure, failure]
    assert events == ["open", "up", "home", "open", "up"]


def test_partial_view_uses_a_local_point_filter(monkeypatch):
    _, _, scene, hand = _tabletop()
    engine = _engine(hand)
    engine.hal.observe = lambda: _packet(.07, 0)
    filters = []

    def capture(perceiver, obs, *, voxel_size=.004, **kwargs):
        filters.append((perceiver.min_object_points, voxel_size))
        return scene

    monkeypatch.setattr(type(engine.perceiver), "perceive", capture)
    for partial in (False, True, False):
        engine.perceive(build_esdf=False, partial_view=partial)
    assert filters == [(12, .004), (6, .002), (12, .004)]


def test_scene_perceiver_low_res_empty_fallback_recovers_small_cube():
    from rua.hal.contract import CameraFrame
    from rua.perception import ScenePerceiver

    # Synthetic 128x128 overhead depth frame: flat table at z=0.0 plus a 3x3
    # (9-pixel) 4 cm cube patch that falls below the default 12-point threshold.
    h, w = 128, 128
    depth = np.full((h, w), 0.70, dtype=np.float32)
    rgb = np.full((h, w, 3), 180, dtype=np.uint8)
    depth[62:65, 62:65] = 0.66  # 9 pixels, 40 mm above table
    rgb[62:65, 62:65] = [30, 60, 220]
    K = np.array([[110.0, 0.0, 64.0], [0.0, 110.0, 64.0], [0.0, 0.0, 1.0]])
    # Camera at (0, 0, 0.70) looking straight down (-Z): camera +Z = world -Z.
    ext = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.70],
        [0.0, 0.0, 0.0, 1.0],
    ])
    frame = CameraFrame("base_camera", rgb, depth, K, ext)
    obs = RobotObservation(0, np.zeros(8), np.zeros(8), cameras=(frame,))
    perceiver = ScenePerceiver(min_object_points=12)
    snap = perceiver.perceive(obs, voxel_size=0.002)
    assert perceiver.min_object_points == 12
    assert len(snap.objects) == 1
    assert snap.objects[0].color_name == "blue"
