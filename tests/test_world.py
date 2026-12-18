from __future__ import annotations

import numpy as np

from wavesleuth_devito.geometry import (
    candidate_axes,
    receiver_coordinates,
    source_coordinates,
)
from wavesleuth_devito.world import (
    SUPPORTED_WORLD_KINDS,
    anomaly_mask_from_world,
    background_velocity_model_from_world,
    ellipse_parameters,
    make_default_world,
    validate_world,
    velocity_model_from_world,
    world_with_ellipse_candidate,
)


def test_default_worlds_validate() -> None:
    for kind in SUPPORTED_WORLD_KINDS:
        world = make_default_world(kind)
        validate_world(world)
        assert world["medium"]["anomaly"]["kind"] == kind
        model = velocity_model_from_world(world)
        assert model.shape == (world["grid"]["nx"], world["grid"]["nz"])
        assert np.isfinite(model).all() and np.unique(model).size >= 2
        if kind != "layered":
            assert anomaly_mask_from_world(world).any()


def test_velocity_model_shape_and_values_for_circle() -> None:
    world = make_default_world("circle")
    model = velocity_model_from_world(world)
    bg = background_velocity_model_from_world(world)
    assert bg.shape == model.shape
    assert np.allclose(bg, world["medium"]["background_velocity"])
    np.testing.assert_allclose(np.unique(model), [bg[0, 0], world["medium"]["anomaly_velocity"]])


def test_blob_generation_is_deterministic() -> None:
    a = make_default_world("blobs", seed=777)
    b = make_default_world("blobs", seed=777)
    assert a["medium"]["anomaly"] == b["medium"]["anomaly"]


def test_coordinates_and_search_margin():
    world = make_default_world("circle")
    src, rec = source_coordinates(world), receiver_coordinates(world)
    assert src.shape == (1, 2) and rec.shape[1] == 2
    assert np.all(rec[:, 1] > src[0, 1])
    crossfire = make_default_world("circle", acquisition="crossfire")
    assert crossfire["simulation"]["shot_mode"] == "sequential"
    assert source_coordinates(crossfire).shape == (3, 2)
    assert receiver_coordinates(crossfire).shape == (10, 2)
    xs, zs, margin = candidate_axes(world, 5)
    np.testing.assert_allclose(xs, np.linspace(margin, 1 - margin, 5))
    np.testing.assert_array_equal(zs, xs)


def test_circle_layered_background_excludes_circle() -> None:
    world = make_default_world("circle-layered")
    full = velocity_model_from_world(world)
    background = background_velocity_model_from_world(world)
    assert full.shape == background.shape
    assert not np.allclose(full, background)
    assert np.unique(background).size >= 2


def test_ellipse_candidate_copy() -> None:
    world = make_default_world("ellipse")
    params = ellipse_parameters(world)
    assert params is not None
    candidate = world_with_ellipse_candidate(
        world,
        center_x=0.5,
        center_z=0.5,
        radius_x=params["radius_x"],
        radius_z=params["radius_z"],
        angle_degrees=params["angle_degrees"],
        anomaly_velocity=2.3,
    )
    assert candidate["medium"]["anomaly"]["kind"] == "ellipse"
    assert candidate["medium"]["anomaly"]["center_x"] == 0.5
    assert candidate["medium"]["anomaly_velocity"] == 2.3
