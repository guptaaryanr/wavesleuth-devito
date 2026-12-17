from __future__ import annotations

import warnings

import numpy as np

from wavesleuth_devito.scoring import (
    probability_map_from_mismatch_map,
)
from wavesleuth_devito.uncertainty import candidate_probabilities
from wavesleuth_devito.visualization import visualize_uncertainty
from wavesleuth_devito.world import make_default_world


def test_candidate_probabilities_sum_to_one() -> None:
    reconstruction = {
        "candidates": [
            {"center_x": 0.4, "center_z": 0.5, "radius": 0.1, "anomaly_velocity": 2.0, "mismatch": 2.0},
            {"center_x": 0.6, "center_z": 0.5, "radius": 0.1, "anomaly_velocity": 2.0, "mismatch": 1.0},
        ]
    }
    summary = candidate_probabilities(reconstruction, temperature=1.0)
    total = sum(float(c["probability"]) for c in summary["top_candidates"])
    assert np.isclose(total, 1.0)
    assert summary["top_candidates"][0]["center_x"] == 0.6
    assert 1 <= summary["effective_candidates"] <= 2
    assert summary["center_effective_candidates"] >= 1
    assert summary["top_3_probability_mass"] <= 1


def test_probability_map_from_mismatch_map() -> None:
    probability, summary = probability_map_from_mismatch_map([[2.0, 1.0], [3.0, None]], temperature=1.0)
    assert probability.shape == (2, 2)
    assert np.isclose(float(probability.sum()), 1.0)
    assert summary["max_probability"] > 0.0
    assert summary["effective_candidates"] >= 1
    assert summary["inverse_participation_effective_candidates"] >= 1


def _minimal_reconstruction() -> dict:
    world = make_default_world("circle")
    anomaly = world["medium"]["anomaly"]
    candidates = [
        {
            "center_x": float(anomaly["center_x"]),
            "center_z": float(anomaly["center_z"]),
            "radius": float(anomaly["radius"]),
            "anomaly_velocity": 2.2,
            "mismatch": 0.0,
        }
    ]
    reconstruction = {
        "world": world,
        "true_center": {
            "center_x": float(anomaly["center_x"]),
            "center_z": float(anomaly["center_z"]),
            "radius": float(anomaly["radius"]),
        },
        "best_candidate": candidates[0],
        "candidates": candidates,
    }
    reconstruction["uncertainty"] = candidate_probabilities(reconstruction)
    return reconstruction


def test_visualize_uncertainty_singleton_grid_without_identical_limit_warning(tmp_path) -> None:
    reconstruction = _minimal_reconstruction()
    out = tmp_path / "uncertainty.png"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        visualize_uncertainty(reconstruction, out)
    assert out.exists()
    messages = [str(item.message) for item in caught]
    assert not any("Attempting to set identical low and high" in message for message in messages)


def test_center_uncertainty_uses_best_unique_center_not_duplicate_sum() -> None:
    reconstruction = {
        "candidates": [
            {"center_x": 0.5, "center_z": 0.5, "mismatch": 10.0, "stage": "coarse"},
            {"center_x": 0.5, "center_z": 0.5, "mismatch": 10.0, "stage": "refine"},
            {"center_x": 0.55, "center_z": 0.5, "mismatch": 1.0, "stage": "refine"},
        ]
    }
    summary = candidate_probabilities(reconstruction, temperature=1.0)
    assert summary["center_probability_mode"] == "unique-center-min-mismatch"
    assert summary["n_candidates"] == 3
    assert summary["n_centers"] == 2
    assert summary["duplicate_center_candidates"] == 1
    assert summary["center_probabilities"][0]["center_x"] == 0.55
    assert summary["center_probabilities"][0]["center_z"] == 0.5
    assert summary["center_probabilities"][0]["mismatch"] == 1.0


def test_center_probability_representative_uses_min_mismatch() -> None:
    reconstruction = {
        "candidates": [
            {"center_x": 0.1, "center_z": 0.2, "mismatch": 5.0},
            {"center_x": 0.1, "center_z": 0.2, "mismatch": 2.0},
            {"center_x": 0.3, "center_z": 0.4, "mismatch": 3.0},
        ]
    }
    summary = candidate_probabilities(reconstruction, temperature=1.0)
    first = summary["center_probabilities"][0]
    assert first["center_x"] == 0.1
    assert first["center_z"] == 0.2
    assert first["mismatch"] == 2.0
