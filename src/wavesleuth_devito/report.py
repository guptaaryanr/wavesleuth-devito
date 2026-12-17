"""Lightweight HTML reports for WaveSleuth experiments."""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any

from .cellmask import visualize_mask_blocks_reconstruction
from .io import ensure_parent, load_json
from .metadata import ARTIFACT_SCHEMA_VERSION, __version__
from .scoring import score_summary
from .uncertainty import uncertainty_summary
from .visualization import (
    visualize_reconstruction,
    visualize_run,
    visualize_uncertainty,
    visualize_world,
)


def _rel(path: Path, start: Path) -> str:
    return os.path.relpath(path, start=start).replace(os.sep, "/")


def _pretty(data: Any) -> str:
    return html.escape(json.dumps(data, indent=2, sort_keys=True))


def _staged_uncertainty_note(reconstruction: dict[str, Any]) -> str:
    search = reconstruction.get("search", {})
    if not isinstance(search, dict) or search.get("search_strategy") != "staged":
        return ""
    return (
        "<p><strong>Staged-search note:</strong> this reconstruction contains candidates from multiple search stages. "
        "For location ambiguity, <code>center_effective_candidates</code> is usually more interpretable than raw "
        "<code>effective_candidates</code>. Center probabilities use the best mismatch per unique center "
        "so duplicated refinement candidates do not inflate a center.</p>"
    )


def generate_html_report(
    reconstruction_path: str | Path, out_path: str | Path, *, figures: dict[str, Path] | None = None
) -> Path:
    """Link figures from this run or render local assets for a standalone report."""
    recon_path = Path(reconstruction_path)
    reconstruction = load_json(recon_path)
    out = ensure_parent(out_path)
    if figures is not None:
        image_paths = figures
    else:
        assets = out.parent / f"{out.stem}_assets"
        assets.mkdir(parents=True, exist_ok=True)

        image_paths: dict[str, Path] = {}
        world = reconstruction.get("world")
        if isinstance(world, dict):
            image_paths["world"] = visualize_world(world, assets / "world.png")
        plot = visualize_mask_blocks_reconstruction if reconstruction.get("method") == "cell-search" else visualize_reconstruction
        image_paths["reconstruction"] = plot(reconstruction, assets / "reconstruction.png")
        image_paths["uncertainty"] = visualize_uncertainty(reconstruction, assets / "uncertainty.png")

        run_path_raw = reconstruction.get("run_path")
        if isinstance(run_path_raw, str):
            run_path = Path(run_path_raw)
            if not run_path.is_absolute():
                candidate = (recon_path.parent / run_path).resolve()
                run_path = candidate if candidate.exists() else Path(run_path_raw)
            if run_path.exists():
                image_paths["traces"] = visualize_run(run_path, assets / "traces.png")

    title = f"WaveSleuth report: {html.escape(str(reconstruction.get('world_name', recon_path.stem)))}"
    image_html = "\n".join(
        f"<section><h2>{html.escape(label.title())}</h2><img src='{html.escape(_rel(path, out.parent))}' alt='{html.escape(label)}'></section>"
        for label, path in image_paths.items()
    )
    score = score_summary(reconstruction)
    best = reconstruction.get("best_candidate", {})
    objective = reconstruction.get("objective", {})
    search = reconstruction.get("search", {})
    candidate_grid = reconstruction.get("candidate_grid", {})
    try:
        uncertainty = uncertainty_summary(reconstruction)
    except (ValueError, KeyError, TypeError):
        uncertainty = reconstruction.get("uncertainty") or {}

    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 1050px; margin: 2rem auto; padding: 0 1rem; line-height: 1.45; }}
    img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 8px; }}
    pre {{ background: #f6f8fa; padding: 1rem; overflow-x: auto; border-radius: 8px; }}
    table {{ border-collapse: collapse; }}
    td, th {{ border: 1px solid #ddd; padding: 0.4rem 0.6rem; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <p>Generated from <code>{html.escape(str(recon_path))}</code>.</p>

  <h2>Score</h2>
  <pre>{_pretty(score)}</pre>

  <h2>Best candidate</h2>
  <pre>{_pretty(best)}</pre>

  <h2>Objective</h2>
  <pre>{_pretty(objective)}</pre>

  <h2>Search</h2>
  <pre>{_pretty(search)}</pre>

  <h2>Candidate budget</h2>
  <pre>{_pretty(candidate_grid)}</pre>

  <h2>Uncertainty summary</h2>
  {_staged_uncertainty_note(reconstruction)}
  <pre>{_pretty(uncertainty)}</pre>

  {image_html}

  <h2>Notes</h2>
  <pre>{_pretty(reconstruction.get('notes', []))}</pre>
</body>
</html>
"""
    out.write_text(html_text, encoding="utf-8")
    return out


def _html_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "<p>No rows.</p>"
    head = "".join(f"<th>{html.escape(col)}</th>" for col in columns)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(row.get(col, '')))}</td>" for col in columns)
        body_rows.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def generate_suite_report(
    out_path: str | Path,
    *,
    challenge_rows: list[dict[str, Any]],
    active_rows: list[dict[str, Any]],
    validation: dict[str, Any],
) -> Path:
    """Render the same scored rows and validation results used for the suite JSON."""
    out = ensure_parent(out_path)
    challenge_columns = ["challenge", "blind", "difficulty", "score", "iou", "center_error", "forward_runs", "path"]
    active_columns = ["kind", "strategy", "score", "final_reconstruction_score", "score_delta", "round_count", "path"]
    validation_rows = [
        {
            "kind": item.get("kind"),
            "ok": item.get("ok"),
            "path": item.get("path"),
            "errors": "; ".join(item.get("errors", [])),
            "warnings": "; ".join(item.get("warnings", [])),
        }
        for item in validation.get("results", [])
    ]
    html_text = f"""<!doctype html>
<html>
<head>
  <meta charset=\"utf-8\">
  <title>WaveSleuth-Devito v{__version__} Experiment comparison</title>
  <style>
    body {{ font-family: sans-serif; line-height: 1.4; max-width: 1100px; margin: 2rem auto; padding: 0 1rem; }}
    table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
    th, td {{ border: 1px solid #ccc; padding: 0.35rem 0.5rem; text-align: left; }}
    th {{ background: #f3f3f3; }}
    code {{ background: #f5f5f5; padding: 0.1rem 0.25rem; }}
  </style>
</head>
<body>
  <h1>WaveSleuth-Devito v{__version__} Experiment comparison</h1>
  <p>Package version: <code>{html.escape(__version__)}</code>. Schema version: <code>{ARTIFACT_SCHEMA_VERSION}</code>.</p>
  <h2>Challenge leaderboard</h2>
  {_html_table(challenge_rows, challenge_columns)}
  <h2>Active sensing leaderboard</h2>
  {_html_table(active_rows, active_columns)}
  <h2>Artifact validation</h2>
  <p>Overall validation status: <strong>{html.escape(str(validation.get('ok')))}</strong></p>
  {_html_table(validation_rows, ['kind', 'ok', 'path', 'errors', 'warnings'])}
</body>
</html>
"""
    out.write_text(html_text, encoding="utf-8")
    return out
