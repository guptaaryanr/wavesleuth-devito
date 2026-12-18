from __future__ import annotations

import numpy as np
import pytest

from wavesleuth_devito.scoring import (
    budgeted_challenge_score,
    center_error,
    iou_score,
    normalize_trace_channels,
    score_circle_reconstruction,
    score_reconstruction,
    trace_mismatch,
    window_trace_data,
)
from wavesleuth_devito.world import make_default_world


def test_center_error() -> None:
    assert center_error((0.0, 0.0), (3.0, 4.0)) == 5.0


def test_iou_score() -> None:
    true = np.array([[True, True], [False, False]])
    pred = np.array([[True, False], [True, False]])
    assert np.isclose(iou_score(true, pred), 1.0 / 3.0)


def test_score_circle_perfect_center() -> None:
    world = make_default_world("circle")
    anomaly = world["medium"]["anomaly"]
    score = score_circle_reconstruction(
        world,
        predicted_center_x=anomaly["center_x"],
        predicted_center_z=anomaly["center_z"],
        predicted_radius=anomaly["radius"],
    )
    assert score["supported"] is True
    assert score["center_error"] == 0.0
    assert np.isclose(score["iou"], 1.0)


@pytest.mark.parametrize("shape", [(5, 3), (2, 5, 3)])
def test_identical_traces_have_zero_mismatch(shape):
    traces = np.ones(shape, dtype=np.float32)
    assert trace_mismatch(traces, traces.copy()) == 0.0


def test_trace_time_window() -> None:
    data = np.arange(2 * 5 * 3, dtype=np.float32).reshape(2, 5, 3)
    time = np.linspace(0.0, 1.0, 5)
    windowed = window_trace_data(data, time, time_min=0.25, time_max=0.75)
    assert windowed.shape == (2, 3, 3)


def test_trace_channel_normalization() -> None:
    data = np.ones((2, 5, 3), dtype=np.float32)
    normalized = normalize_trace_channels(data)
    norms = np.sqrt(np.sum(normalized * normalized, axis=1))
    assert np.allclose(norms, 1.0)


def test_correlation_mismatch_scale_invariant() -> None:
    observed = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    simulated = 5.0 * observed
    assert np.isclose(trace_mismatch(observed, simulated, metric="correlation"), 0.0)


def test_budgeted_score_rewards_fit_and_ignores_runtime():
    score = dict(supported=True, iou=0.8, normalized_center_error=0.02)
    budget = dict(n_forward_runs=50, n_sources=4, n_receivers=12)
    fast = budgeted_challenge_score(score, **budget, runtime_seconds=1.)
    slow = budgeted_challenge_score(score, **budget, runtime_seconds=999.)
    worse = budgeted_challenge_score(dict(score, iou=0.2), **budget)
    assert fast["score"] == slow["score"] > worse["score"]
    assert fast["runtime_scored"] is False
    assert "seconds" not in fast["formula"]


def test_reconstruction_velocity_and_contrast_errors(staged_reconstruction):
    score = score_reconstruction(staged_reconstruction["world"], staged_reconstruction)
    assert score["supported"]
    assert score["predicted_anomaly_velocity"] == 2.41
    assert score["velocity_error"] == pytest.approx(0.21)
    assert score["relative_velocity_error"] == pytest.approx(0.21 / 2.2)
    assert score["contrast_error"] == pytest.approx(0.21)


def test_score_ellipse_perfect_candidate() -> None:
    world = make_default_world("ellipse")
    anomaly = world["medium"]["anomaly"]
    reconstruction = {
        "best_candidate": {
            "kind": "ellipse",
            "center_x": anomaly["center_x"],
            "center_z": anomaly["center_z"],
            "radius_x": anomaly["radius_x"],
            "radius_z": anomaly["radius_z"],
            "angle_degrees": anomaly["angle_degrees"],
            "anomaly_velocity": world["medium"]["anomaly_velocity"],
            "mismatch": 0.0,
        }
    }
    score = score_reconstruction(world, reconstruction)
    assert score["supported"] is True
    assert score["target_kind"] == "ellipse"
    assert score["center_error"] == 0.0
    assert score["radius_x_error"] == 0.0
    assert score["radius_z_error"] == 0.0
    assert score["angle_error_degrees"] == 0.0
    assert np.isclose(score["iou"], 1.0)
    assert score["velocity_error"] == 0.0


def test_score_non_circle_non_ellipse_is_explicitly_unsupported() -> None:
    world = make_default_world("ring")
    reconstruction = {"best_candidate": {"center_x": 0.5, "center_z": 0.5}}
    score = score_reconstruction(world, reconstruction)
    assert score["supported"] is False
    assert "not implemented" in score["message"]
