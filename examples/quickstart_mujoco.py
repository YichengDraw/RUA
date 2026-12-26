"""Run the built-in gantry or pass --mjcf robot.xml. Requires MuJoCo."""

import argparse
from contextlib import closing
from pathlib import Path

from rua import UniversalGraspPlaceEngine
from rua.morphology import MorphologyAnalyzer
from rua.sim import MuJoCoHAL


def demo_xml():
    """Three linear stages, a rotating wrist and two opposing fingers."""
    axes = ("1 0 0", "0 1 0", "0 0 1", "0 0 1")
    arm = ""
    for i, axis in enumerate(axes):
        kind, limits = ("slide", "-.5 .5") if i < 3 else ("hinge", "-3.14 3.14")
        arm += (f'<body pos="0 0 .07" gravcomp="1"><joint name="a{i}" type="{kind}" '
                f'axis="{axis}" range="{limits}"/><geom size=".01" mass=".1"/>')
    fingers = "".join(
        f'<body pos="0 {s * .006} .05"><joint name="finger{i}" type="slide" '
        f'axis="0 {s} 0" range="0 .05"/><geom type="box" size=".015 .006 .04"/></body>'
        for i, s in enumerate((-1, 1))
    )
    motors = "".join(f'<position joint="a{i}" kp="3500" kv="70"/>' for i in range(4))
    motors += "".join(f'<position joint="finger{i}" kp="500" kv="20"/>' for i in range(2))
    return f"""<mujoco><compiler angle="radian"/>
        <option timestep=".002" integrator="implicitfast"/>
        <default><geom solref=".004 1"/></default>
        <worldbody><body pos=".13 0 .62" quat="0 1 0 0">{arm}
        <geom type="box" size=".02 .062 .01"/>{fingers}{"</body>" * 5}</worldbody>
        <actuator>{motors}</actuator></mujoco>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mjcf", type=Path, help="Single-arm robot with a gripper")
    source = parser.parse_args().mjcf or demo_xml()
    robot = MorphologyAnalyzer.from_mjcf(source)[0]
    with closing(MuJoCoHAL(source, scene_type="tabletop", noise="realsense_d435",
                           table_center_xy=(0.52, 0), table_top_z=0, seed=0)) as hal:
        hal.reset()
        engine = UniversalGraspPlaceEngine(hal, robot)
        trace = engine.pick_and_place("red box", target_xy=[0.38, 0.22])
    print(f"{trace.reason} in {trace.steps} control steps")
    for stage in ("perceive_ms", "esdf_ms", "grasp_synth_ms", "plan_ms", "place_synth_ms"):
        print(f"{stage} = {trace.timings_ms.get(stage, float('nan')):.2f}")
    return 0 if trace.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
