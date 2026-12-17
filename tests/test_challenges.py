from __future__ import annotations

from pathlib import Path

from wavesleuth_devito.challenge import (
    SUPPORTED_CHALLENGES,
    clean_challenge_output,
    collect_leaderboard,
    make_challenge_world,
)
from wavesleuth_devito.io import save_json
from wavesleuth_devito.world import make_demo_world


def test_challenge_world_has_noise_config() -> None:
    world, settings = make_challenge_world("circle-noisy")
    assert settings["noise_level"] > 0.0
    assert world["medium"]["anomaly"]["kind"] == "circle"


def test_leaderboard_rounds_scores_and_includes_best_candidate(tmp_path) -> None:
    def write_summary(dirname: str, challenge: str, score: float) -> None:
        path = tmp_path / dirname
        path.mkdir()
        save_json(
            {
                "challenge": challenge,
                "difficulty": "easy",
                "experimental": False,
                "score": {"iou": 0.8, "center_error": 0.020396, "normalized_center_error": 0.0144, "radius_error": 0.0},
                "challenge_score": {"supported": True, "score": score, "n_forward_runs": 50},
                "runtime_seconds": 1.200123,
                "best_candidate": {"center_x": 0.546, "center_z": 0.5, "radius": 0.12, "anomaly_velocity": 2.2, "mismatch": 0.01},
            },
            path / "challenge_summary.json",
        )

    write_summary("easy", "circle-easy", 71.94954223860289)
    write_summary("noisy", "circle-noisy", 71.94955126226299)
    rows = collect_leaderboard([tmp_path / "easy", tmp_path / "noisy"])
    assert rows[0]["challenge"] == "circle-easy"
    assert rows[0]["score"] == 71.95
    assert rows[0]["best_candidate"]["center_x"] == 0.546
    assert rows[0]["runtime_seconds"] == 1.2


def test_clean_challenge_output_removes_only_known_artifacts(tmp_path: Path) -> None:
    stale_world = tmp_path / "worlds" / "circle-noisy.json"
    stale_run = tmp_path / "runs" / "circle-noisy_obs.npz"
    stale_recon = tmp_path / "runs" / "circle-noisy_recon.json"
    stale_report_asset = tmp_path / "reports" / "report_assets" / "old.png"
    keep = tmp_path / "notes.txt"
    for path in (stale_world, stale_run, stale_recon, stale_report_asset, keep):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    (tmp_path / "challenge_summary.json").write_text("{}", encoding="utf-8")

    removed = clean_challenge_output(tmp_path)

    assert "worlds/circle-noisy.json" in removed
    assert "runs/circle-noisy_obs.npz" in removed
    assert "runs/circle-noisy_recon.json" in removed
    assert "reports/report_assets" in removed
    assert not stale_world.exists()
    assert not stale_run.exists()
    assert not stale_recon.exists()
    assert not stale_report_asset.exists()
    assert keep.exists()


def test_leaderboard_recomputes_old_runtime_scored_summary(tmp_path: Path) -> None:
    from wavesleuth_devito.challenge import collect_leaderboard

    summary = {
        "challenge": "circle-easy",
        "difficulty": "easy",
        "experimental": False,
        "score": {
            "supported": True,
            "iou": 0.8,
            "center_error": 0.02,
            "normalized_center_error": 0.014,
            "radius_error": 0.0,
        },
        "challenge_score": {
            "supported": True,
            "score": 71.0,
            "n_forward_runs": 50,
            "n_sources": 4,
            "n_receivers": 12,
            "runtime_seconds": 999.0,
            "formula": "old formula with seconds",
        },
        "runtime_seconds": 999.0,
        "best_candidate": {"center_x": 0.5, "center_z": 0.5, "radius": 0.12, "anomaly_velocity": 2.2},
    }
    save_json(summary, tmp_path / "challenge_summary.json")
    rows = collect_leaderboard([tmp_path])
    expected = 100.0 * 0.8 - 20.0 * 0.014 - 0.08 * 50 - 0.75 * 4 - 0.15 * 12
    assert rows[0]["score"] == round(expected, 3)


def test_staged_radius_velocity_challenge_metadata() -> None:
    assert "circle-radius-velocity-staged" in SUPPORTED_CHALLENGES
    _world, settings = make_challenge_world("circle-radius-velocity-staged")
    assert settings["search_strategy"] == "staged"
    assert settings["search_radius"] is True
    assert settings["search_velocity"] is True
    assert settings["top_k_refine"] >= 1


def test_leaderboard_backfills_velocity_error_from_reconstruction(tmp_path) -> None:
    world = make_demo_world()
    recon = {
        "world": world,
        "world_name": world["name"],
        "true_center": {
            "center_x": 0.55,
            "center_z": 0.52,
            "radius": 0.12,
            "anomaly_velocity": 2.2,
        },
        "best_candidate": {
            "center_x": 0.55,
            "center_z": 0.52,
            "radius": 0.12,
            "anomaly_velocity": 2.41,
            "mismatch": 0.1,
        },
        "score": {"supported": True, "iou": 1.0, "center_error": 0.0, "normalized_center_error": 0.0, "radius_error": 0.0},
        "candidate_grid": {"forward_runs": 10},
        "candidates": [
            {"center_x": 0.55, "center_z": 0.52, "radius": 0.12, "anomaly_velocity": 2.41, "mismatch": 0.1}
        ],
        "search": {"search_strategy": "staged"},
        "objective": {},
        "notes": [],
    }
    recon_path = tmp_path / "recon.json"
    save_json(recon, recon_path)
    summary = {
        "challenge": "circle-radius-velocity-staged",
        "difficulty": "hard",
        "experimental": False,
        "reconstruction_path": str(recon_path),
        "score": recon["score"],
        "challenge_score": {
            "supported": True,
            "score": 90.0,
            "n_forward_runs": 10,
            "n_sources": 1,
            "n_receivers": 6,
        },
        "best_candidate": recon["best_candidate"],
    }
    summary_path = tmp_path / "challenge_summary.json"
    save_json(summary, summary_path)
    rows = collect_leaderboard([summary_path])
    assert rows[0]["velocity_error"] == 0.21
    assert rows[0]["relative_velocity_error"] > 0.0


def test_leaderboard_omits_non_applicable_null_shape_fields(tmp_path) -> None:
    summary = {
        "challenge": "circle-easy",
        "difficulty": "easy",
        "experimental": False,
        "runtime_seconds": 1.23,
        "score": {
            "supported": True,
            "iou": 0.8,
            "center_error": 0.02,
            "normalized_center_error": 0.01,
            "radius_error": 0.0,
            "radius_x_error": None,
            "radius_z_error": None,
            "angle_error_degrees": None,
            "velocity_error": 0.0,
            "relative_velocity_error": 0.0,
        },
        "challenge_score": {
            "supported": True,
            "score": 70.0,
            "n_forward_runs": 10,
            "n_sources": 2,
            "n_receivers": 4,
        },
        "best_candidate": {"center_x": 0.5, "center_z": 0.5, "radius": 0.12, "anomaly_velocity": 2.2},
    }
    path = tmp_path / "challenge_summary.json"
    save_json(summary, path)
    rows = collect_leaderboard([path])
    assert len(rows) == 1
    row = rows[0]
    assert "radius_error" in row
    assert "radius_x_error" not in row
    assert "radius_z_error" not in row
    assert "angle_error_degrees" not in row
    assert row["velocity_error"] == 0.0
