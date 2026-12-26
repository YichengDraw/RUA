"""Zero-privilege RGB-D point-cloud processing, scene reconstruction, and grounding."""

from .pointcloud import (
    camera_origin_world,
    color_name_from_rgb,
    denoise_pointcloud,
    estimate_normals,
    estimate_table_plane,
    mask_robot_points,
    rgb_to_lab,
    segment_objects,
    unproject_camera,
)
from .scene import ScenePerceiver
from .vfm import OpenVocabGrounder

__all__ = [
    "OpenVocabGrounder",
    "ScenePerceiver",
    "camera_origin_world",
    "color_name_from_rgb",
    "denoise_pointcloud",
    "estimate_normals",
    "estimate_table_plane",
    "mask_robot_points",
    "rgb_to_lab",
    "segment_objects",
    "unproject_camera",
]
