from __future__ import annotations

import numpy as np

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
from wavesleuth_devito.world import (
    make_default_world,
    make_demo_world,
)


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


def test_trace_mismatch_zero_for_identical_traces() -> None:
    traces = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    assert trace_mismatch(traces, traces) == 0.0


def test_trace_mismatch_supports_3d_trace_cube() -> None:
    observed = np.ones((2, 5, 3), dtype=np.float32)
    simulated = observed.copy()
    assert trace_mismatch(observed, simulated) == 0.0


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


def test_budgeted_challenge_score_prefers_better_iou() -> None:
    good = budgeted_challenge_score({"supported": True, "iou": 0.8, "normalized_center_error": 0.02}, n_forward_runs=50, n_sources=3, n_receivers=8)
    bad = budgeted_challenge_score({"supported": True, "iou": 0.2, "normalized_center_error": 0.2}, n_forward_runs=50, n_sources=3, n_receivers=8)
    assert good["score"] > bad["score"]


def test_budgeted_challenge_score_ignores_runtime() -> None:
    reconstruction_score = {"supported": True, "iou": 0.8, "normalized_center_error": 0.02}
    fast = budgeted_challenge_score(
        reconstruction_score,
        n_forward_runs=50,
        n_sources=4,
        n_receivers=12,
        runtime_seconds=1.0,
    )
    slow = budgeted_challenge_score(
        reconstruction_score,
        n_forward_runs=50,
        n_sources=4,
        n_receivers=12,
        runtime_seconds=999.0,
    )
    assert fast["score"] == slow["score"]
    assert fast["runtime_scored"] is False
    assert "seconds" not in fast["formula"]


def test_scoring_reports_velocity_error() -> None:
    world = make_demo_world()
    score = score_circle_reconstruction(
        world,
        predicted_center_x=0.55,
        predicted_center_z=0.52,
        predicted_radius=0.12,
        predicted_anomaly_velocity=2.41,
    )
    assert score["supported"] is True
    assert round(score["velocity_error"], 2) == 0.21
    assert score["relative_velocity_error"] > 0.0
    assert score["contrast_error"] > 0.0


def test_score_reconstruction_includes_velocity_error() -> None:
    world = make_demo_world()
    reconstruction = {
        "best_candidate": {
            "center_x": 0.55,
            "center_z": 0.52,
            "radius": 0.12,
            "anomaly_velocity": 2.41,
            "mismatch": 0.1,
        }
    }
    score = score_reconstruction(world, reconstruction)
    assert round(score["velocity_error"], 2) == 0.21
    assert score["predicted_anomaly_velocity"] == 2.41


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
