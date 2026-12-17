from __future__ import annotations

import re
from pathlib import Path

import pytest

from wavesleuth_devito.io import save_json
from wavesleuth_devito.report import generate_html_report
from wavesleuth_devito.uncertainty import uncertainty_summary
from wavesleuth_devito.world import make_demo_world


def test_report_backfills_velocity_error_and_staged_note(tmp_path) -> None:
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
        "objective": {},
        "search": {"search_strategy": "staged"},
        "candidate_grid": {"forward_runs": 1},
        "candidates": [
            {"center_x": 0.55, "center_z": 0.52, "radius": 0.12, "anomaly_velocity": 2.41, "mismatch": 0.1}
        ],
        "mismatch_map": [[0.1]],
        "notes": [],
    }
    recon_path = tmp_path / "recon.json"
    save_json(recon, recon_path)
    report_path = generate_html_report(recon_path, tmp_path / "report.html")
    html = report_path.read_text(encoding="utf-8")
    assert "velocity_error" in html
    assert "Staged-search note" in html
    assert {p.name for p in (tmp_path / "report_assets").glob("*.png")} == {"world.png", "reconstruction.png", "uncertainty.png"}
    assert "center_effective_candidates" in html


def test_report_backfills_old_duplicate_center_uncertainty() -> None:
    reconstruction = {
        "uncertainty": {
            "center_probabilities": [{"center_x": 0.5, "center_z": 0.5, "probability": 0.9}],
            "effective_candidates": 2.0,
        },
        "candidates": [
            {"center_x": 0.5, "center_z": 0.5, "mismatch": 10.0},
            {"center_x": 0.5, "center_z": 0.5, "mismatch": 10.0},
            {"center_x": 0.55, "center_z": 0.5, "mismatch": 1.0},
        ],
    }
    summary = uncertainty_summary(reconstruction)
    assert summary["center_probability_mode"] == "unique-center-min-mismatch"
    assert summary["center_probabilities"][0]["center_x"] == 0.55


@pytest.mark.parametrize("name,blind", [("circle-easy", False), ("ellipse-easy", True), ("mask-cell-easy", True)])
def test_challenge_reuses_only_public_figures(tmp_path, registered, name, blind, monkeypatch):
    from matplotlib.figure import Figure

    from wavesleuth_devito.challenge import run_challenge
    from wavesleuth_devito.io import load_json
    from wavesleuth_devito.validation import validate_challenge_directory

    rendered = []

    def capture(figure, path, **kwargs):
        rendered.append((Path(path), figure.axes[0].get_title()))
        Path(path).touch()

    monkeypatch.setattr(Figure, "savefig", capture)
    result = run_challenge(name, out_dir=tmp_path, blind=blind, backend="alias",
                           candidate_grid_size=2, refine_levels=0, quiet=True)
    report = Path(result["report_path"])
    images = [(report.parent / src).resolve() for src in re.findall("src='([^']+)'", report.read_text())]
    assert len(images) == 4
    assert set(images) == set((tmp_path / "figures").glob("*.png"))
    assert len(rendered) == (6 if blind else 4)
    assert {path for path, _ in rendered if path.parent.name != "secret"} == set(images)
    assert validate_challenge_directory(tmp_path, strict=True)["ok"]
    if name == "mask-cell-easy":
        recon = load_json(result["reconstruction_path"])
        assert recon["objective"]["normalize_traces"] is False
        assert recon["answer_hidden"] and not recon["score"]["supported"]
        assert "true_mask_centroid" not in report.read_text()
        assert result["physical_score"]["supported"]
        assert dict(rendered)[tmp_path / "figures/reconstruction.png"] == "Reconstructed block mask"
        assert "True mask" in dict(rendered)[tmp_path / "secret/reconstruction_answer.png"]
    if blind:
        assert "secret/" not in report.read_text()
        secret = Path(result["secret_world_path"])
        secret.write_text(secret.read_text() + " ")
        assert not validate_challenge_directory(tmp_path, strict=True)["ok"]
