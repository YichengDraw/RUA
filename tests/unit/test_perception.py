"""Color recognition and separation of touching RGB-D surfaces."""

import numpy as np
import pytest

from rua.perception import color_name_from_rgb, segment_objects


@pytest.mark.parametrize(("rgb", "expected"), [
    ((108.3, 35.2, 29.1), "red"),
    ((122.4, 32.6, 27.5), "red"),
    ((81.1, 12.4, 9.0), "red"),
    ((70, 8, 6), "red"),  # L* = 12.5
    ((100, 48, 30), "brown"),
    ((130, 80, 45), "brown"),
])
def test_shaded_red_and_warm_brown(rgb, expected):
    assert color_name_from_rgb(np.array(rgb)) == expected


def _touching_faces(first, second):
    # The gap between faces equals the sample spacing within each face.
    x, y = np.indices((5, 6))
    face = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))) * 0.004
    points = np.vstack((face, face + [0, 0, 0.004]))
    colors = np.repeat([first, second], len(face), axis=0)
    return segment_objects(points, colors, cluster_radius=0.006)


@pytest.mark.parametrize("cabinet", [(48, 32, 19), (30, 30, 33)])
@pytest.mark.parametrize("handle", [(105, 60, 35), (190, 100, 25)])
def test_orange_handle_separates_from_cabinet(cabinet, handle):
    objects = _touching_faces(cabinet, handle)
    assert len(objects) == 2
    np.testing.assert_allclose([obj.mean_rgb for obj in objects], [cabinet, handle])


def test_hue_and_lightness_jump_separates_similarly_chromatic_faces():
    assert len(_touching_faces((105, 60, 35), (211, 180, 120))) == 2


@pytest.mark.parametrize(("shadow", "lit"), [
    ((105, 60, 35), (190, 100, 25)),
    ((105, 60, 35), (216, 153, 124)),
    ((30, 30, 33), (185, 185, 180)),
])
def test_shading_preserves_one_surface(shadow, lit):
    objects = _touching_faces(shadow, lit)
    assert len(objects) == 1
    assert len(objects[0].points) == 60
