from __future__ import annotations

import numpy as np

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


def test_velocity_model_shape_and_values_for_circle() -> None:
    world = make_default_world("circle")
    model = velocity_model_from_world(world)
    assert model.shape == (world["grid"]["nx"], world["grid"]["nz"])
    assert np.isclose(model.min(), world["medium"]["background_velocity"])
    assert np.isclose(model.max(), world["medium"]["anomaly_velocity"])
    assert np.count_nonzero(model == world["medium"]["anomaly_velocity"]) > 0


def test_blob_generation_is_deterministic() -> None:
    a = make_default_world("blobs", seed=777)
    b = make_default_world("blobs", seed=777)
    assert a["medium"]["anomaly"] == b["medium"]["anomaly"]


def test_crossfire_world_has_multiple_sources() -> None:
    world = make_default_world("circle", acquisition="crossfire")
    assert len(world["acquisition"]["sources"]) == 3
    assert world["simulation"]["shot_mode"] == "sequential"


def test_background_model_is_homogeneous_for_circle() -> None:
    world = make_default_world("circle")
    bg = background_velocity_model_from_world(world)
    assert bg.shape == (world["grid"]["nx"], world["grid"]["nz"])
    assert np.allclose(bg, world["medium"]["background_velocity"])


def test_extended_world_kinds_generate_models() -> None:
    for kind in ("ellipse", "ring", "two-circles", "crack", "circle-layered"):
        world = make_default_world(kind)
        validate_world(world)
        model = velocity_model_from_world(world)
        assert model.shape == (world["grid"]["nx"], world["grid"]["nz"])
        assert np.isfinite(model).all()
        assert np.unique(model).size >= 2
        assert anomaly_mask_from_world(world).any()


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
