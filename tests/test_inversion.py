from __future__ import annotations

import numpy as np
import pytest

from wavesleuth_devito import backends
from wavesleuth_devito.inversion import (
    default_radius_values,
    default_velocity_values,
    grid_search_circle,
    grid_search_ellipse,
    select_best_candidate,
)
from wavesleuth_devito.simulation import simulate_world
from wavesleuth_devito.world import make_default_world


def test_select_best_candidate_keeps_first_tie() -> None:
    records = [{"mismatch": value} for value in (3., 1., 1.)]
    assert select_best_candidate(records) is records[1]


def test_default_radius_and_velocity_values() -> None:
    assert default_radius_values(0.12) == [0.09, 0.12, 0.15]
    vals = default_velocity_values(1.5, 2.2)
    assert len(vals) == 3
    assert vals[1] == 2.2


@pytest.mark.parametrize("kind", ["circle", "ellipse"])
def test_grid_search_recovers_anomaly(kind, tmp_path, registered, monkeypatch):
    # A lossless observation of the model isolates search policy from propagation.
    def observe(self, velocity):
        traces = np.zeros(self.config.trace_shape, dtype=np.float32)
        traces.flat[:velocity.size] = velocity.ravel()
        return backends.ForwardOutput(traces)

    monkeypatch.setattr(backends.FORWARD_BACKENDS["alias"], "propagate", observe)
    world = make_default_world(kind)
    world["grid"].update(nx=32, nz=32)
    world["medium"]["anomaly"].update(center_x=0.5, center_z=0.5)
    path = tmp_path / "obs.npz"
    simulate_world(world, backend="alias", out_path=path, save_wavefield=False)
    options = dict(candidate_grid_size=5, refine_levels=1, backend="alias", quiet=True)
    if kind == "circle":
        result = grid_search_circle(
            path, **options, search_strategy="staged", search_radius=True, search_velocity=True,
            parameter_prior="reference", radius_prior_weight=0.1, velocity_prior_weight=0.1,
        )
        assert result["search"]["search_strategy"] == "staged"
        assert result["best_candidate"]["radius"] == 0.12
        assert result["best_candidate"]["prior_penalty"] == 0
        assert any(r["prior_penalty"] > 0 for r in result["candidates"])
        assert result["search_levels"][-1]["stage"] == "final-center-refine"
    else:
        result = grid_search_ellipse(path, **options)
        assert result["best_candidate"]["kind"] == "ellipse"
        assert result["search_levels"][-1]["stage"] == "ellipse-refine"
    assert result["score"]["iou"] == 1.
    assert result["score"]["center_error"] == 0.
    assert result["score"]["velocity_error"] == 0.
    assert result["best_candidate"]["anomaly_velocity"] == 2.2
    grid = result["candidate_grid"]
    assert grid["unique_forward_candidates"] < grid["evaluated_candidates"] == len(result["candidates"])
