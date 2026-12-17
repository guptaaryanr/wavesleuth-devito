from __future__ import annotations

from wavesleuth_devito.active import (
    active_score_from_summary,
    active_source_pool,
    collect_active_leaderboard,
    default_active_world,
    estimated_center_from_reconstruction,
    select_next_source,
    uncertainty_metrics_from_reconstruction,
)
from wavesleuth_devito.io import save_json


def test_default_active_world_circle() -> None:
    world = default_active_world("circle")
    assert world["simulation"]["shot_mode"] == "sequential"
    assert world["simulation"]["boundary"] == "sponge"
    assert len(world["acquisition"]["sources"]) == 1
    assert len(world["acquisition"]["receivers"]) >= 8


def test_active_source_pool_unique() -> None:
    world = default_active_world("circle")
    pool = active_source_pool(world)
    assert len(pool) == len({(p["x"], p["z"]) for p in pool})
    assert len(pool) >= 8
    assert all(0.0 <= p["x"] <= 1.0 and 0.0 <= p["z"] <= 1.0 for p in pool)


def test_select_next_source_avoids_used() -> None:
    world = default_active_world("circle")
    used = [{"x": 0.18, "z": 0.18}]
    reconstruction = {
        "best_candidate": {"center_x": 0.55, "center_z": 0.52, "mismatch": 1.0},
        "candidates": [
            {"center_x": 0.55, "center_z": 0.52, "mismatch": 1.0},
            {"center_x": 0.50, "center_z": 0.50, "mismatch": 1.2},
        ],
    }
    selected = select_next_source(world, reconstruction, used, strategy="uncertainty")
    assert (selected["x"], selected["z"]) != (0.18, 0.18)
    assert selected["strategy"] == "uncertainty"
    assert "ranked_candidates" in selected


def test_estimated_center_from_best_candidate_fallback() -> None:
    estimate = estimated_center_from_reconstruction({"best_candidate": {"center_x": 0.4, "center_z": 0.6}})
    assert abs(estimate["center_x"] - 0.4) < 1.0e-12
    assert abs(estimate["center_z"] - 0.6) < 1.0e-12


def test_uncertainty_metrics_from_reconstruction() -> None:
    recon = {
        "candidates": [
            {"center_x": 0.5, "center_z": 0.5, "mismatch": 1.0},
            {"center_x": 0.6, "center_z": 0.5, "mismatch": 1.2},
            {"center_x": 0.5, "center_z": 0.5, "mismatch": 1.1},
        ]
    }
    metrics = uncertainty_metrics_from_reconstruction(recon)
    assert metrics["supported"] is True
    assert metrics["n_candidates"] == 3
    assert metrics["n_centers"] == 2
    assert metrics["duplicate_center_candidates"] == 1
    assert metrics["center_effective_candidates"] > 0.0


def test_active_score_and_leaderboard(tmp_path) -> None:
    a = tmp_path / "active_a"
    b = tmp_path / "active_b"
    a.mkdir()
    b.mkdir()
    summary_a = {
        "kind": "circle",
        "strategy": "uncertainty",
        "pool_preset": "boundary-8",
        "round_count": 3,
        "source_history": [{"x": 0.1, "z": 0.1}, {"x": 0.9, "z": 0.9}, {"x": 0.9, "z": 0.1}],
        "runtime_seconds": 1.0,
        "score_delta": 0.4,
        "final_physical_score": {"iou": 0.7, "center_error": 0.05, "normalized_center_error": 0.03},
        "final_uncertainty_summary": {"center_effective_candidates": 8.0, "center_top_probability": 0.3},
        "rounds": [{"physical_score": {"iou": 0.3}}],
    }
    summary_b = {
        **summary_a,
        "strategy": "spread",
        "final_physical_score": {"iou": 0.5, "center_error": 0.08, "normalized_center_error": 0.05},
    }
    save_json(summary_a, a / "active_summary.json")
    save_json(summary_b, b / "active_summary.json")
    leaderboard = collect_active_leaderboard([a, b])["active_leaderboard"]
    assert leaderboard[0]["strategy"] == "uncertainty"
    assert leaderboard[0]["score"] > leaderboard[1]["score"]
    assert active_score_from_summary(summary_a) > active_score_from_summary(summary_b)


def test_active_artifacts_share_metadata_and_keep_shot_axis(registered, tmp_path, monkeypatch):
    from pathlib import Path

    from wavesleuth_devito import ARTIFACT_SCHEMA_VERSION, __version__, active
    from wavesleuth_devito.cli import main
    from wavesleuth_devito.io import load_json, load_run_npz
    from wavesleuth_devito.validation import validate_active_directory

    writes = []

    def record(data, path):
        writes.append(Path(path))
        return save_json(data, path)

    monkeypatch.setattr(active, "save_json", record)
    summary = active.run_active_demo(
        tmp_path, backend="alias", rounds=2, candidate_grid_size=2, refine_levels=0, quiet=True
    )
    path = tmp_path / "active_summary.json"
    assert writes.count(path) == 1
    assert load_json(path) == summary
    assert summary["version"] == __version__
    assert summary["schema_version"] == summary["artifact_schema_version"] == ARTIFACT_SCHEMA_VERSION
    report = Path(summary["report_path"]).read_text()
    for key in ("project", "version", "schema_version", "artifact_schema_version", "created_utc"):
        assert f'<meta name="{key}" content="{summary[key]}">' in report
    for shots, item in enumerate(summary["rounds"], start=1):
        run = load_run_npz(item["run_path"])
        traces = run["receiver_traces"]
        assert traces.shape == (shots, run["time"].size, len(run["receiver_coordinates"]))
        assert item["trace_metadata"]["shape"] == list(traces.shape)
        assert item["trace_metadata"]["layout"] == "shot_time_receiver"
    row = collect_active_leaderboard([tmp_path])["active_leaderboard"][0]
    assert row["final_reconstruction_score"] == summary["final_reconstruction_score"]
    validation = validate_active_directory(tmp_path)
    assert validation["ok"] and validation["active_target_kind"] == "circle"
    comparison = tmp_path / "summary.html"
    assert main(["suite-report", "--out", str(comparison), "--active-paths", str(tmp_path)]) == 0
    assert "Artifact validation" in comparison.read_text()


def test_active_leaderboard_recovers_final_score_from_rounds(tmp_path):
    save_json({
        "rounds": [
            {"physical_score": {"iou": 0.2}},
            {"physical_score": {"iou": 0.7, "normalized_center_error": 0.1}},
        ],
        "score_delta": 0.5,
    }, tmp_path / "active_summary.json")
    row, = collect_active_leaderboard([tmp_path])["active_leaderboard"]
    assert row["initial_iou"] == 0.2
    assert row["final_iou"] == row["final_reconstruction_score"] == 0.7
    assert row["n_sources"] == 2
    assert row["score"] == 67.5
