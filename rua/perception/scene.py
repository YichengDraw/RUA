"""End-to-end zero-privilege 3D scene reconstruction from calibrated RGB-D observations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import re

import numpy as np

from rua.hal.contract import CameraFrame, RobotObservation
from rua.perception.pointcloud import (
    _denoise_internal,
    _describe_cluster,
    _foreground_clusters,
    _table_heights,
    _tool_ray_mask,
    camera_origin_world,
    mask_robot_points,
    segment_objects,
    unproject_camera,
)
from rua.perception.vfm import OpenVocabGrounder
from rua.types import PerceivedObject, SceneSnapshot, Transform


def detected_containers(snapshot: SceneSnapshot) -> list[PerceivedObject]:
    """Return fixed receptacles without adding them to the list of pick targets."""
    if "containers" in snapshot.metadata:
        return [
            _describe_cluster(
                snapshot.obstacle_points[start:stop],
                np.asarray(rgb),
                f"container_{i}",
                "container",
            )
            for i, (start, stop, rgb) in enumerate(snapshot.metadata["containers"])
        ]
    # Hand-assembled snapshots may only provide raw obstacle returns.
    obstacles = segment_objects(snapshot.obstacle_points, split_enclosures=True)
    return [
        replace(obj, object_id=f"container_{i}")
        for i, obj in enumerate(obstacles)
        if obj.label == "container"
    ]


class ScenePerceiver:
    """Fuses multi-camera RGB-D frames into a clean robot-masked SceneSnapshot."""

    def __init__(
        self,
        *,
        grounder: OpenVocabGrounder | None = None,
        cluster_radius: float = 0.018,
        min_object_points: int = 12,
        max_objects: int = 24,
        table_dist_thresh: float = 0.006,
        max_graspable_extent_m: float = 0.35,
        max_graspable_height_m: float = 0.35,
        sor_k: int = 8,
        sor_std: float = 2.0,
        min_depth_m: float = 0.05,
        max_depth_m: float = 3.0,
        camera_stride: int = 1,
    ) -> None:
        self.grounder = grounder if grounder is not None else OpenVocabGrounder()
        self.cluster_radius = float(cluster_radius)
        self.min_object_points = int(min_object_points)
        self.max_objects = int(max_objects)
        self.table_dist_thresh = float(table_dist_thresh)
        self.max_graspable_extent_m = float(max_graspable_extent_m)
        self.max_graspable_height_m = float(max_graspable_height_m)
        self.sor_k = int(sor_k)
        self.sor_std = float(sor_std)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.camera_stride = max(1, int(camera_stride))

    def _is_environment_obstacle(
        self, obj: PerceivedObject, table_z_m: float
    ) -> bool:
        """Distinguish fixed shelves/walls/dividers from movable graspable objects."""
        if obj.label in ("container", "obstacle"):
            return True
        max_ext = float(np.max(obj.obb_extents))
        if max_ext > self.max_graspable_extent_m:
            return True
        if obj.height_m > self.max_graspable_height_m:
            return True
        if float(obj.bbox_min[2]) > table_z_m + self.max_graspable_height_m:
            return True
        # Isolated, tall fragments suspended well above the support surface.
        if (
            float(obj.bbox_min[2]) > table_z_m + 0.06
            and obj.height_m > 3 * np.max(obj.footprint_xy)
        ):
            return True
        # Floating wide thin slab above the table (e.g., shelf board / ceiling).
        if (
            float(obj.bbox_min[2]) > table_z_m + 0.06
            and float(np.max(obj.footprint_xy)) > 0.18
            and obj.height_m < 0.05
        ):
            return True
        return False

    def perceive(
        self,
        obs: RobotObservation,
        *,
        capsules_world: Sequence[tuple[np.ndarray, np.ndarray, float]] = (),
        wrist_pose: Transform | None = None,
        tool_axis_world: np.ndarray | None = None,
        workspace_bounds: tuple[np.ndarray, np.ndarray] | None = None,
        voxel_size: float = 0.004,
        rng: np.random.Generator | None = None,
    ) -> SceneSnapshot:
        """Fuse all calibrated CameraFrames in ``obs`` into a SceneSnapshot."""
        all_pts: list[np.ndarray] = []
        all_cols: list[np.ndarray] = []
        all_origins: list[np.ndarray] = []
        used_cameras: list[str] = []

        for frame in obs.cameras:
            if frame.depth_m is None or frame.intrinsics is None or frame.extrinsics is None:
                continue
            if frame.frame == "wrist" and wrist_pose is None:
                continue
            pts, cols = unproject_camera(
                frame,
                wrist_pose=wrist_pose,
                min_depth_m=self.min_depth_m,
                max_depth_m=self.max_depth_m,
                stride=self.camera_stride,
            )
            if len(pts) == 0:
                continue
            origin = camera_origin_world(frame, wrist_pose=wrist_pose)
            all_pts.append(pts)
            all_cols.append(cols)
            all_origins.append(np.repeat(origin[None, :], len(pts), axis=0))
            used_cameras.append(frame.name)

        if not all_pts:
            return SceneSnapshot(
                timestamp_ns=obs.timestamp_ns,
                table_z_m=0.0,
                table_normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
                objects=(),
                obstacle_points=np.empty((0, 3), dtype=np.float64),
                all_scene_points=np.empty((0, 3), dtype=np.float64),
                metadata={"cameras": used_cameras},
            )

        pts = np.vstack(all_pts)
        cols = np.vstack(all_cols)
        origins = np.vstack(all_origins)

        if workspace_bounds is not None:
            bmin = np.asarray(workspace_bounds[0], dtype=np.float64).reshape(3)
            bmax = np.asarray(workspace_bounds[1], dtype=np.float64).reshape(3)
            in_box = np.all((pts >= bmin[None, :]) & (pts <= bmax[None, :]), axis=1)
            pts = pts[in_box]
            cols = cols[in_box]
            origins = origins[in_box]

        if capsules_world and len(pts) > 0:
            packed = np.hstack((cols, origins))
            pts, packed_out = mask_robot_points(
                pts, packed, capsules_world=capsules_world
            )
            assert packed_out is not None
            cols = packed_out[:, :3]
            origins = packed_out[:, 3:]

        pts, cols_out, origins_out = _denoise_internal(
            pts,
            cols,
            origins,
            voxel_size=voxel_size,
            sor_k=self.sor_k,
            sor_std=self.sor_std,
        )
        assert cols_out is not None and origins_out is not None

        table_z_m, table_normal, heights = _table_heights(pts, self.table_dist_thresh, rng=rng)
        if wrist_pose is not None and tool_axis_world is not None:
            above = np.flatnonzero(heights > 2 * self.table_dist_thresh)
            ray = _tool_ray_mask(pts[above], wrist_pose.p, tool_axis_world)
            heights[above[ray]] = 0
        low_res = bool(obs.cameras) and all(
            frame.depth_m.size <= 160 * 160
            for frame in obs.cameras
            if frame.depth_m is not None
        )
        min_pts = self.min_object_points
        above_idx, labels = _foreground_clusters(
            pts, cols_out, heights, self.table_dist_thresh, self.cluster_radius, min_pts
        )
        above_pts = pts[above_idx]
        above_cols = cols_out[above_idx]
        above_origins = origins_out[above_idx]

        raw_clusters = segment_objects(
            above_pts,
            above_cols,
            cluster_radius=self.cluster_radius,
            min_points=min_pts,
            max_objects=self.max_objects * 2,
            view_origins=above_origins,
            split_enclosures=True,
            cluster_labels=labels,
        )
        if not raw_clusters and min_pts > 7 and low_res:
            # Low-resolution (e.g. 128x128) depth sensors under dropout can return
            # 7-11 valid points for a 4 cm tabletop block. Fall back only when
            # standard clustering yields no foreground objects at all.
            min_pts = 7
            above_idx, labels = _foreground_clusters(
                pts, cols_out, heights, self.table_dist_thresh, self.cluster_radius, min_pts
            )
            above_pts = pts[above_idx]
            above_cols = cols_out[above_idx]
            above_origins = origins_out[above_idx]
            raw_clusters = segment_objects(
                above_pts,
                above_cols,
                cluster_radius=self.cluster_radius,
                min_points=min_pts,
                max_objects=self.max_objects * 2,
                view_origins=above_origins,
                split_enclosures=True,
                cluster_labels=labels,
            )

        objects: list[PerceivedObject] = []
        obstacle_chunks: list[np.ndarray] = []
        containers = []
        for cl in raw_clusters:
            # Drop wafer-thin depth-noise speckles sitting right on the support plane.
            if cl.height_m < 0.012 and float(cl.bbox_max[2]) < table_z_m + 0.016:
                continue
            if self._is_environment_obstacle(cl, table_z_m) or len(objects) >= self.max_objects:
                if cl.label == "container":
                    # Serializable slices keep the wall points in just one place.
                    start = sum(map(len, obstacle_chunks))
                    containers.append((start, start + len(cl.points), cl.mean_rgb.tolist()))
                obstacle_chunks.append(cl.points)
            else:
                objects.append(replace(cl, object_id=f"obj_{len(objects)}"))

        obstacle_pts = (
            np.vstack(obstacle_chunks)
            if obstacle_chunks
            else np.empty((0, 3), dtype=np.float64)
        )
        return SceneSnapshot(
            timestamp_ns=obs.timestamp_ns,
            table_z_m=table_z_m,
            table_normal=table_normal,
            objects=tuple(objects),
            obstacle_points=obstacle_pts,
            all_scene_points=above_pts,
            metadata={
                "cameras": used_cameras,
                "total_points": int(len(pts)),
                "above_table_points": int(len(above_pts)),
                "obstacle_points": int(len(obstacle_pts)),
                "containers": containers,
            },
        )

    def resolve_query(
        self,
        snapshot: SceneSnapshot,
        query: str,
        *,
        rgb_frames: Sequence[CameraFrame] = (),
        wrist_pose: Transform | None = None,
    ) -> PerceivedObject:
        """Resolve a natural-language query to the best-matching PerceivedObject."""
        if re.search(r"\b(container|bin|tray|slot)\b", query, re.IGNORECASE):
            containers = detected_containers(snapshot)
            if containers:
                snapshot = replace(snapshot, objects=tuple(containers))
        return self.grounder.ground(
            snapshot, query, rgb_frames=rgb_frames, wrist_pose=wrist_pose
        )
