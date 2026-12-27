"""G11 paired open-vocabulary grounding on noisy, calibrated RGB-D.

GPU server example (cached weights, MS_ASSET_DIR and RUA_MJCF_DIR configured)

    python -m benchmarks.gauntlet11_vfm_grounding --seeds 3 --output g11.json

Each scene is sensed once. Both methods receive the same sensor reconstruction
and camera tuple. Only the external evaluator knows the actor-to-query mapping.
--execute adds a paired, single-attempt lift-and-hold trial for each YCB query.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from rua.morphology import MorphologyAnalyzer
from rua.perception import OpenVocabGrounder
from rua.types import Transform

from .auditor import write_report
from .baselines import RUAFull, SensorHAL, frame_digest, resolve_mjcf, seeds
from .gauntlet2_clutter import MANI_CLEARANCE_M, MANI_STEP_RAD, PANDA_BASE


YCB = "maniskill_ycb_clutter"
RELATIONAL = "mujoco_relational"
NOISE = "realsense_d435"
VFM = "rua_vfm"
GEOMETRY = "rua_geometry_only"
TOP1_MM = 50.0
YCB_TASK = "RUAYCBClutter-v1"
YCB_GROUPS = {
    "table_a": {
        "mustard bottle": "006_mustard_bottle",
        "tuna fish can": "007_tuna_fish_can",
        "power drill": "035_power_drill",
        "banana": "011_banana",
        "potted meat can": "010_potted_meat_can",
    },
    "table_b": {
        "mug": "025_mug",
        "bleach cleanser": "021_bleach_cleanser",
        "tomato soup can": "005_tomato_soup_can",
        "pitcher": "019_pitcher_base",
        "gelatin box": "009_gelatin_box",
    },
}
RELATIONS = {
    "the red box to the left of the green cylinder": "obj_left",
    "the red box to the right of the green cylinder": "obj_box_a",
    "the tall blue bottle behind the brown cup": "obj_bottle_a",
    "the brown cup in front of the blue bottle": "obj_mug_a",
    "the wooden container": "obj_wood",
    "the short block nearest the front": "obj_short",
}


@lru_cache(maxsize=1)
def _register_ycb():
    """One Panda and five distinct textured YCB actors in a single GPU scene."""
    import sapien
    from mani_skill import ASSET_DIR
    from mani_skill.envs.sapien_env import BaseEnv
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils import sapien_utils
    from mani_skill.utils.building import actors
    from mani_skill.utils.registration import register_env
    from mani_skill.utils.scene_builder.table import TableSceneBuilder
    import trimesh

    root = Path(ASSET_DIR) / "assets" / "mani_skill2_ycb"
    catalog = json.loads((root / "info_pick_v0.json").read_text())

    @register_env(YCB_TASK)
    class YCBClutter(BaseEnv):
        SUPPORTED_ROBOTS = ["panda"]

        def __init__(self, model_ids, **kwargs):
            self.model_ids = model_ids
            super().__init__(**kwargs)

        @property
        def _default_sensor_configs(self):
            return [
                CameraConfig(name, sapien_utils.look_at(eye=eye, target=[-0.05, 0, 0.08]),
                             384, 384, 1.15, 0.01, 10)
                for name, eye in (("left", [0.42, 0.52, 0.70]), ("right", [0.42, -0.52, 0.70]))
            ]

        def _load_agent(self, options):
            super()._load_agent(options, sapien.Pose(p=PANDA_BASE))

        def _load_scene(self, options):
            self.table = TableSceneBuilder(env=self, robot_init_qpos_noise=0.0)
            self.table.build()
            self.items = {}
            for i, mid in enumerate(self.model_ids):
                builder = actors.get_actor_builder(self.scene, id=f"ycb:{mid}")
                builder.initial_pose = sapien.Pose(p=[0, 0.3 * (i - 2), 0.2])
                builder.set_scene_idxs([0])
                self.items[mid] = builder.build(name=mid)

        def _after_reconfigure(self, options):
            self.floor_offsets = {}
            self.local_centers = {}
            for mid, actor in self.items.items():
                collision = actor.get_first_collision_mesh(to_world_frame=False)
                self.floor_offsets[mid] = -float(collision.bounds[0, 2])
                # The asset origin can be well away from the visual surface centroid.
                mesh = trimesh.load(str(root / "models" / mid / "textured.obj"),
                                    force="mesh", process=False, skip_materials=True)
                scale = catalog[mid].get("scales", [1.0])[0]
                self.local_centers[mid] = mesh.centroid * scale

        def _initialize_episode(self, env_idx, options):
            self.table.initialize(env_idx)
            # The raised Panda start keeps the cameras clear, as in PickSingleYCB.
            tilt = 2 * np.pi / 3
            self.agent.reset(np.array([0., 0., 0., -tilt, 0., tilt, np.pi / 4, .04, .04]))
            rng = self._episode_rng
            slots = rng.permutation([[-.21, -.21], [-.21, .21], [.11, -.21], [.11, .21], [-.05, 0]])
            for (mid, actor), xy in zip(self.items.items(), slots, strict=True):
                yaw = rng.uniform(-np.pi, np.pi)
                c, s = np.cos(yaw), np.sin(yaw)
                offset = np.array([[c, -s], [s, c]]) @ self.local_centers[mid][:2]
                xy = xy + rng.uniform(-.008, .008, 2) - offset
                actor.set_pose(sapien.Pose(
                    p=[*xy, self.floor_offsets[mid] + 0.001],
                    q=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)],
                ))

        def evaluate(self):
            # The external audit selects the target after grounding.
            return {}


def _ycb_setup(cases):
    _register_ycb()
    from mani_skill.agents.robots.panda import Panda
    from rua.sim import ManiSkillHAL

    morph = MorphologyAnalyzer.from_urdf(
        Panda.urdf_path, name="Panda", base_pose=Transform(np.asarray(PANDA_BASE), np.eye(3)),
    )
    hal = ManiSkillHAL(
        task_id=YCB_TASK, control_mode="pd_joint_pos", obs_mode="rgbd", noise=NOISE,
        render_backend="gpu", allow_cpu_fallback=False,
        env_kwargs=dict(model_ids=list(cases.values()), robot_uids="panda", reward_mode="none",
                        sim_backend="physx_cpu", reconfiguration_freq=0, enhanced_determinism=True),
    )
    return hal, morph


def _ycb_reset(hal, seed):
    for attr in ("_noise", "noise"):
        n = getattr(hal, attr, None)
        if n is not None and hasattr(n, "reseed"):
            n.reseed(seed)
    obs = hal.reset(seed=seed)
    hold = obs.q
    for _ in range(5):
        obs = hal.step(hold)
    return obs


def _ycb_centroid(env, mid):
    """External audit only. Transform the textured mesh centroid to world space."""
    pose = env.items[mid].pose.to_transformation_matrix()[0].detach().cpu().numpy()
    return pose[:3, :3] @ env.local_centers[mid] + pose[:3, 3]


def _mujoco_setup(path, seed):
    """Extend the seven-object clutter table with a matched red box and two targets."""
    import mujoco as mj
    from rua.sim.mujoco_hal import MuJoCoHAL, _add_box_object, _add_free_body, _part_box

    spec = mj.MjSpec.from_file(str(path or resolve_mjcf("Panda")))
    spec.option.timestep = 0.002
    robot = spec.compile()
    morph = max(MorphologyAnalyzer.from_mjcf(robot, name="Panda"), key=lambda m: m.dof)
    home = robot.key_qpos[0] if robot.nkey else robot.qpos0
    tx, ty, z = morph.base_pose.p + [0.52, 0., 0.]
    rng = np.random.default_rng(seed)

    def position(x, y, height):
        dx, dy = rng.uniform(-0.008, 0.008, 2)
        return [tx + x + dx, ty + y + dy, z + height]

    # In the original layout obj_box_a is on the -Y side of the cylinder.
    _add_box_object(mj, spec, "obj_left", position(.11, .16, .025),
                    [.024, .030, .025], [.74, .26, .22, 1.])
    _add_box_object(mj, spec, "obj_short", position(-.19, -.035, .016),
                    [.025, .025, .016], [.85, .72, .19, 1.])
    wood = _add_free_body(spec, "obj_wood", position(-.14, .16, .03))
    brown = [.48, .29, .16, 1.]
    _part_box(mj, wood, "floor_wood", [0, 0, -.026], [.05, .04, .004], brown)
    for sign in (-1, 1):
        _part_box(mj, wood, f"side_x_{sign}", [sign * .046, 0, .004], [.004, .04, .026], brown)
        _part_box(mj, wood, f"side_y_{sign}", [0, sign * .036, .004], [.042, .004, .026], brown)
    hal = MuJoCoHAL(
        spec, scene_type="clutter", table_center_xy=(tx, ty), table_top_z=z,
        home_q=home, camera_width=480, camera_height=360, control_hz=500.,
        noise=NOISE, seed=seed, render_backend="egl",
    )
    # Set the mug and bottle colors in the fixture before the measured frames.
    model = hal._model
    for name, rgb in (("obj_mug_a", [.45, .25, .13]), ("obj_bottle_a", [.17, .36, .83])):
        model.geom_rgba[model.geom_bodyid == model.body(name).id, :3] = rgb
    return hal, morph


def _mujoco_start(hal):
    hold = hal.joint_position_reference
    for _ in range(100):
        hal.step(hold)
    return hal.observe()


def _ground(grounder, scene, frames, query):
    """All inputs to the grounder come from perception or the language request."""
    start = perf_counter()
    ranked = grounder.score_objects(scene, query, rgb_frames=frames)
    elapsed = (perf_counter() - start) * 1000
    result = dict(grounding_ms=elapsed, vfm_active=grounder.vfm_active)
    if not ranked:
        result.update(reason="no perceived objects", audit_status="scored")
    elif grounder.enable_vfm and not grounder.vfm_active:
        result.update(audit_status="unavailable", error=grounder.vfm_error or "VFM inactive")
    else:
        obj, score = ranked[0]
        result.update(perceived_id=obj.object_id, perceived_centroid_m=obj.centroid.tolist(),
                      score=score, audit_status="scored")
    return result


def _audit(row, target):
    """Score 3D centroid error strictly outside the sensor and controller paths."""
    row["target_centroid_m"] = np.asarray(target).tolist()
    if "perceived_centroid_m" in row:
        delta = np.asarray(row["perceived_centroid_m"]) - target
        error = float(np.linalg.norm(delta) * 1000)
        row.update(centroid_err_mm=error, top1_correct=error <= TOP1_MM + 1e-10)


class _PickSource:
    """Bind a single grasp attempt to the already ranked RGB-D cluster."""

    def __init__(self, scene):
        self.scene = scene

    def perceive(self, obs, **kwargs):
        if obs.timestamp_ns != self.scene.timestamp_ns:
            raise ValueError("pick must start from the ranked observation")
        return self.scene

    def resolve_query(self, scene, query):
        return scene.by_id(query)


def _pick(sensor, morph, scene, chosen, limit):
    engine = RUAFull(sensor, morph, recovery=False, clearance=MANI_CLEARANCE_M).engine
    engine.perceiver = _PickSource(scene)
    engine.max_step_rad = MANI_STEP_RAD
    obj = scene.by_id(chosen)
    return engine.pick_and_place(
        chosen, target_xyz=obj.obb_center + [0., 0., 0.10], place_mode="hold", max_steps=limit,
    )


def _obs_match(a, b) -> bool:
    """Verify paired starting state within float32 PhysX warm-start tolerance."""
    if not np.allclose(a.q, b.q, atol=1e-4, rtol=0) or len(a.cameras) != len(b.cameras):
        return False
    for ca, cb in zip(a.cameras, b.cameras):
        if ca.name != cb.name:
            return False
        if ca.rgb is not None and cb.rgb is not None:
            if float(np.mean(np.abs(ca.rgb.astype(np.int16) - cb.rgb.astype(np.int16)))) > 1.5:
                return False
        if ca.depth_m is not None and cb.depth_m is not None:
            valid = (ca.depth_m > 0) & (cb.depth_m > 0)
            if np.any(valid) and float(np.median(np.abs(ca.depth_m[valid] - cb.depth_m[valid]))) > 0.002:
                return False
    return True


def _execute(hal, morph, obs, scene, row, limit):
    reset = _ycb_reset(hal, row["seed"])
    if frame_digest(reset) != row["initial_rgbd_sha256"] and not _obs_match(reset, obs):
        raise ValueError("YCB reset changed the paired starting observation")
    sensor = SensorHAL(hal, max_steps=limit)
    sensor.initial = obs
    trace = _pick(sensor, morph, scene, row["perceived_id"], limit)
    # Audit the requested actor even if the controller selected a distractor.
    env, mid = hal._env.unwrapped, row["target"]
    rise = float(_ycb_centroid(env, mid)[2] - row["target_centroid_m"][2])
    held = bool(env.agent.is_grasping(env.items[mid]).item())
    row.update(control_ticks=sensor.ticks, controller_completed=trace.success,
               controller_reason=trace.reason, pick_request_to_ready_s=trace.request_to_ready_s,
               pick_request_to_action_s=trace.request_to_action_s, target_held=held,
               final_rise_m=rise, pick_success=held and rise >= 0.045)


def _run_scene(hal, morph, obs, rows, grounders, args):
    digest = frame_digest(obs)
    if not digest or not any(c.depth_m is not None and c.rgb is not None for c in obs.cameras):
        raise ValueError("missing RGB-D observation")
    engine = RUAFull(SensorHAL(hal), morph).engine
    scene, ms, _ = engine.perceive(obs, build_esdf=False)
    for row in rows:
        row.update(initial_rgbd_sha256=digest, perceive_ms=ms, candidates=len(scene.objects))
        try:
            result = _ground(grounders[row["method"]], scene, obs.cameras, row["query"])
            row.update(result)
        except Exception as exc:
            row.update(error=f"{type(exc).__name__}: {exc}", audit_status="error")

    # Seal all sensor predictions before consulting simulator state or moving.
    for row in rows:
        try:
            if row["suite"] == YCB:
                target = _ycb_centroid(hal._env.unwrapped, row["target"])
            else:
                # Composite cup/bottle body origins are at the base. Use the
                # physical center of mass in world coordinates for every body.
                target = hal._data.body(row["target"]).xipos.copy()
            _audit(row, target)
        except Exception as exc:
            row.update(error=f"{type(exc).__name__}: {exc}", audit_status="error")
    if args.execute and rows[0]["suite"] == YCB:
        for row in rows:
            row["pick_success"] = False
            if row.get("error") or "perceived_id" not in row:
                continue
            try:
                _execute(hal, morph, obs, scene, row, args.max_steps)
            except Exception as exc:
                row["error"] = f"pick {type(exc).__name__}: {exc}"


def _rows(suite, name, cases, args, grounders):
    hal = None
    try:
        for seed in args.seeds:
            rows = [
                dict(suite=suite, scene=name, seed=seed, query=query, target=target,
                     method=method, noise_profile=NOISE, audit_status="unavailable",
                     vfm_model=args.vfm_model if method == VFM else None, vfm_active=False,
                     grounding_ms=None, centroid_err_mm=None, top1_correct=False)
                for query, target in cases.items() for method in grounders
            ]
            try:
                if suite == YCB:
                    if hal is None:
                        hal, morph = _ycb_setup(cases)
                    obs = _ycb_reset(hal, seed)
                else:
                    hal, morph = _mujoco_setup(args.mjcf_path, seed)
                    obs = _mujoco_start(hal)
                _run_scene(hal, morph, obs, rows, grounders, args)
            except Exception as exc:
                for row in rows:
                    row["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                if suite == RELATIONAL and hal is not None:
                    hal.close()
                    hal = None
            for row in rows:
                # auditor.summarize averages these fields in the Markdown receipt.
                row["top1_correct_pct"] = 100. * row["top1_correct"]
                row["vfm_active_pct"] = 100. * row["vfm_active"]
                if args.execute and suite == YCB:
                    row["pick_success_pct"] = 100. * row.setdefault("pick_success", False)
                yield row
    finally:
        if hal is not None:
            hal.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "maniskill", YCB, "mujoco", RELATIONAL), default="all")
    parser.add_argument("--seeds", type=seeds, default="3")
    parser.add_argument("--vfm-model", default="google/siglip-base-patch16-224")
    parser.add_argument("--pad-px", type=int, default=8)
    parser.add_argument("--allow-download", action="store_true", help="Allow uncached VFM weights")
    parser.add_argument("--assets-dir", type=Path, help="ManiSkill asset root")
    parser.add_argument("--mjcf-path", type=Path)
    parser.add_argument("--execute", action="store_true", help="Execute both methods' YCB picks")
    parser.add_argument("--max-steps", type=int, default=100, help="Control ticks per YCB pick")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.pad_px < 0 or args.max_steps < 1:
        parser.error("use nonnegative --pad-px and positive --max-steps")
    asset_root = args.assets_dir or os.environ.get("MS_ASSET_DIR")
    if asset_root:
        assets = Path(asset_root).expanduser().resolve()
        if assets.name == "data" and (assets / "assets").is_dir():
            assets = assets.parent
        os.environ["MS_ASSET_DIR"] = str(assets)
    os.environ.setdefault("MUJOCO_GL", "egl")
    grounders = {
        GEOMETRY: OpenVocabGrounder(enable_vfm=False),
        VFM: OpenVocabGrounder(enable_vfm=True, model_name=args.vfm_model, device="cuda",
                               local_files_only=not args.allow_download, pad_px=args.pad_px),
    }
    groups = []
    if args.suite in ("all", "maniskill", YCB):
        groups.extend((YCB, name, cases) for name, cases in YCB_GROUPS.items())
    if args.suite in ("all", "mujoco", RELATIONAL):
        groups.append((RELATIONAL, "clutter", RELATIONS))
    rows = []
    for suite, name, cases in groups:
        for row in _rows(suite, name, cases, args, grounders):
            rows.append(row)
            print(f"{suite} #{row['seed']} {row['query']} {row['method']} "
                  f"{row.get('error') or row['top1_correct']}", flush=True)
    write_report(args.output, rows, "G11 paired open-vocabulary grounding",
                 group_by=("suite", "method", "vfm_model"), metadata={
                     "seeds": args.seeds, "noise_profile": NOISE, "threshold_mm": TOP1_MM,
                     "vfm_model": args.vfm_model, "vfm_weight": grounders[VFM].vfm_weight,
                     "pad_px": args.pad_px, "device": "cuda", "execute_ycb": args.execute,
                     "control_budget": args.max_steps, "mujoco_hz": 500,
                     "pair": "One RGB-D digest and one perception pass per scene and seed.",
                     "centroids": "World XYZ. YCB visual mesh surface centroid. MuJoCo body COM.",
                     "wooden": "The MuJoCo container is a wood-colored open box.",
                     "grounding_ms": "Query to ranked clusters, including first lazy model load.",
                     "top1": "All scheduled queries. Empty scenes and unavailable VFM count as misses.",
                     "pick": "Single attempt. Requested YCB actor held and raised at least 45 mm.",
                 })
    if any(row.get("error") for row in rows):
        raise SystemExit("G11 incomplete. See error rows in the receipt.")


if __name__ == "__main__":
    main()
