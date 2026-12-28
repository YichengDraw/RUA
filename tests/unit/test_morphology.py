"""Opposing jaw sweeps expressed directly in the wrist frame."""

from itertools import product

import numpy as np
import pytest

from rua.morphology.hand import classify_hand_topology
from rua.morphology.kinematics import KinematicChain
from rua.primitives.manipulation import tcp_hand
from rua.types import JointSpec, RobotMorphology, Transform

_PAD = np.array(list(product((-1, 1), repeat=3))) * [0.008, 0.003, 0.010]


def _arc_sweep(*, rotating):
    # Both mechanisms trace the same 85 mm stroke, from open to closed.
    radius = 0.0425 / np.sin(0.9)
    samples = []
    for angle in np.linspace(0.9, 0.0, 9):
        c, s = np.cos(angle), np.sin(angle)
        sample = {}
        for side in (-1, 1):
            center = [0, side * (0.003 + radius * s), 0.07 + radius * c]
            rotation = np.array([[1, 0, 0], [0, c, side * s], [0, -side * s, c]])
            sample[side] = (_PAD @ rotation.T if rotating else _PAD) + center
        samples.append(sample)
    return samples


@pytest.mark.parametrize("groups", [((0, 1), (2,), (3, 4), (5,)), ((0, 1, 2), (3, 4, 5))])
def test_linkage_translates_parallel_pads_along_arcs(groups):
    samples = _arc_sweep(rotating=False)
    sides = [-1, -1, 1, 1] if len(groups) == 4 else [-1, 1]
    hand = classify_hand_topology(
        digit_groups=groups,
        root_anchors=np.array([[0, s * 0.02, 0.07] for s in sides]),
        digit_sweep_clouds=[[sample[s] for s in sides] for sample in samples],
        hand_joint_indices=range(6),
        hand_actuator_indices=(0, 1),
        joint_types=("revolute",) * 6,
        sweep_samples=samples,
        ctrl_bounds=(np.zeros(2), np.array([0.9, -0.9])),
    )
    assert hand.kind == "parallel_jaw"
    np.testing.assert_allclose(hand.open_ctrl, [0, 0])
    np.testing.assert_allclose(hand.closed_ctrl, [0.9, -0.9])
    assert hand.max_aperture_m == pytest.approx(0.085)
    assert hand.min_aperture_m == pytest.approx(0)
    for gap, sample in zip(hand.aperture_samples_m, reversed(samples)):
        center = (sample[-1] + sample[1]).mean(0) / 2
        np.testing.assert_allclose(hand.tcp_at(gap), center, atol=1e-10)


def test_rotating_pads_on_same_arcs_are_hinged():
    hand = classify_hand_topology(
        sweep_samples=_arc_sweep(rotating=True), joint_types=("revolute",) * 2,
    )
    assert hand.kind == "hinge_jaw"


def test_unobservable_pad_orientation_preserves_arc_fallback():
    samples = [
        {s: pad.mean(0, keepdims=True) for s, pad in sample.items()}
        for sample in _arc_sweep(rotating=True)
    ]
    hand = classify_hand_topology(sweep_samples=samples, joint_types=("revolute",) * 2)
    assert hand.kind == "hinge_jaw"


@pytest.mark.parametrize("offset", (0., .025))
def test_one_fixed_pad_and_negative_open_control(offset):
    samples = _arc_sweep(rotating=True)
    for sample in samples:
        sample[-1] = samples[-1][-1] + [offset, 0., 0.]
        sample[1] = sample[1] + [offset, 0., 0.]
    hand = classify_hand_topology(
        sweep_samples=samples[::-1],
        hand_joint_indices=(0,),
        hand_actuator_indices=(0,),
        joint_types=("revolute",),
        ctrl_bounds=(np.zeros(1), np.array([-0.9])),
    )
    assert hand.kind == "hinge_jaw"
    assert hand.max_aperture_m > 0.01
    np.testing.assert_allclose(hand.open_ctrl, [-0.9])
    np.testing.assert_allclose(hand.closed_ctrl, [0.0])
    # The tool offset follows the mounting shift. The hinge plane stays fixed.
    assert hand.tcp_offset[0] == pytest.approx(offset)
    np.testing.assert_allclose(hand.approach_axis, [0., np.sin(.45), np.cos(.45)], atol=1e-12)


@pytest.mark.parametrize("closed_first", (False, True))
def test_negative_wrist_linkage_preserves_axes_and_drive_polarity(closed_first):
    samples = _arc_sweep(rotating=False)
    for sample in samples:
        for pad in sample.values():
            pad[:, 2] = -pad[:, 2] - .075
    # An unloaded calibration can continue past the point of pad contact.
    for side in (-1, 1):
        samples[-1][side][:, 1] -= side * .005
    controls = (np.zeros(2), np.full(2, .8))
    hand = classify_hand_topology(
        sweep_samples=samples[::-1] if closed_first else samples,
        joint_types=("revolute",) * 6,
        hand_joint_indices=range(1, 7),
        hand_actuator_indices=(1, 2),
        ctrl_bounds=controls[::-1] if closed_first else controls,
    )
    assert hand.kind == "parallel_jaw"
    np.testing.assert_allclose(hand.tcp_offset, [0., 0., -.1948], atol=.001)
    assert hand.max_aperture_m == pytest.approx(.085)
    assert hand.min_aperture_m == pytest.approx(0.)
    np.testing.assert_allclose(hand.command_for_width(.085), controls[0], atol=1e-12)
    np.testing.assert_allclose(hand.command_for_width(0.), controls[1])

    down = np.array([0., 0., -1.])
    np.testing.assert_allclose(hand.approach_axis, down, atol=1e-12)
    wrist = JointSpec("roll", "revolute", down, Transform.identity(), -3., 3.)
    arm = RobotMorphology("arm", Transform.identity(), (wrist,), hand)
    chain = KinematicChain(arm)
    tcp, _ = chain.forward_kinematics([.4])
    tool = tcp_hand(arm, chain)
    np.testing.assert_allclose(tool.approach_axis, -down, atol=1e-12)
    np.testing.assert_allclose(tcp.R @ tool.approach_axis, down, atol=1e-12)


def test_coupled_slides_share_one_positive_open_control():
    hand = classify_hand_topology(
        sweep_samples=[
            {s: _PAD + [0, s * (q + 0.003), 0.10] for s in (-1, 1)}
            for q in np.linspace(0.0, 0.035, 9)
        ],
        hand_joint_indices=(0, 1),
        hand_actuator_indices=(0,),
        joint_types=("prismatic",) * 2,
        ctrl_bounds=(np.zeros(1), np.array([0.035])),
    )
    assert hand.kind == "parallel_jaw"
    assert hand.max_aperture_m == pytest.approx(0.070)
    np.testing.assert_allclose(hand.open_ctrl, [0.035])
    np.testing.assert_allclose(hand.closed_ctrl, [0.0])
    np.testing.assert_allclose(hand.tcp_at(0.05), [0, 0, 0.10], atol=1e-10)


def test_split_pad_sibling_geoms_merge_tcp_and_pad_width():
    # Two co-planar split pads mounted side-by-side along X on each jaw body
    # (like Unitree Z1's pad_1/pad_2) must merge so TCP stays centered at x=0
    # and pad_width reflects the full combined contact strip.
    half_strip = np.array([
        [x, y, z]
        for x in (-0.010, 0.010)
        for y in (-0.002, 0.002)
        for z in (-0.008, 0.008)
    ])
    samples = [
        {
            (1, 0): half_strip + [-0.015, -(q + 0.002), 0.10],
            (1, 1): half_strip + [+0.015, -(q + 0.002), 0.10],
            (2, 0): half_strip + [-0.015, +(q + 0.002), 0.10],
            (2, 1): half_strip + [+0.015, +(q + 0.002), 0.10],
        }
        for q in np.linspace(0.0, 0.030, 7)
    ]
    hand = classify_hand_topology(
        sweep_samples=samples,
        hand_joint_indices=(0, 1),
        hand_actuator_indices=(0,),
        joint_types=("prismatic",) * 2,
        ctrl_bounds=(np.zeros(1), np.array([0.030])),
    )
    assert hand.kind == "parallel_jaw"
    assert abs(hand.tcp_offset[0]) < 1e-6
    assert hand.pad_width_m == pytest.approx(0.050, abs=1e-4)
