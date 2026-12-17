"""End-to-end demonstration and acquisition comparisons."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from .backends import DEFAULT_BACKEND, require_forward_backend, summarize_backends
from .inversion import grid_search_circle
from .io import load_world, save_json, save_world
from .report import generate_html_report
from .scoring import budgeted_challenge_score, score_reconstruction
from .simulation import simulate_world
from .visualization import (
    visualize_reconstruction,
    visualize_run,
    visualize_uncertainty,
    visualize_world,
)
from .world import acquisition_preset, make_demo_world, validate_world


def run_demo(
    out_dir: str | Path,
    *,
    candidate_grid_size: int = 5,
    quiet: bool = False,
    refine_levels: int = 1,
    mismatch_mode: str = "differential",
    metric: str = "l2",
    search_strategy: str = "auto",
    top_k_refine: int = 5,
    final_refine_top_k: int = 1,
    search_radius: bool = False,
    search_velocity: bool = False,
    noise_level: float = 0.0,
    backend: str = DEFAULT_BACKEND,
) -> dict[str, Any]:
    """Run the tiny end-to-end WaveSleuth pipeline."""
    require_forward_backend(backend)
    root = Path(out_dir)
    worlds = root / "worlds"
    runs = root / "runs"
    figures = root / "figures"
    reports = root / "reports"
    worlds.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    world = make_demo_world()
    world_path = worlds / "circle_demo.json"
    run_path = runs / "circle_obs.npz"
    recon_path = runs / "circle_recon.json"

    save_world(world, world_path)
    observation_backend = simulate_world(
        world,
        out_path=str(run_path),
        backend=backend,
        save_wavefield=True,
        quiet=quiet,
        shot_mode="sequential",
        noise_level=noise_level,
    ).backend
    reconstruction = grid_search_circle(
        run_path,
        out_path=recon_path,
        backend=backend,
        candidate_grid_size=candidate_grid_size,
        refine_levels=refine_levels,
        mismatch_mode=mismatch_mode,
        metric=metric,
        search_strategy=search_strategy,
        top_k_refine=top_k_refine,
        final_refine_top_k=final_refine_top_k,
        search_radius=search_radius,
        search_velocity=search_velocity,
        quiet=quiet,
    )
    images = {
        "world": visualize_world(world, figures / "circle_world.png"),
        "traces": visualize_run(run_path, figures / "circle_traces.png"),
        "reconstruction": visualize_reconstruction(reconstruction, figures / "circle_recon.png"),
        "uncertainty": visualize_uncertainty(reconstruction, figures / "circle_uncertainty.png"),
    }
    report_path = generate_html_report(recon_path, reports / "circle_report.html", figures=images)
    final_score = score_reconstruction(world, reconstruction)
    return {
        "backend": reconstruction.get("backend", "unknown"),
        "observation_backend": observation_backend,
        "world_path": str(world_path),
        "run_path": str(run_path),
        "reconstruction_path": str(recon_path),
        "figures_dir": str(figures),
        "report_path": str(report_path),
        "score": final_score,
        "objective": reconstruction.get("objective", {}),
        "search": reconstruction.get("search", {}),
        "best_candidate": reconstruction.get("best_candidate", {}),
        "nearest_true_candidate": reconstruction.get("nearest_true_candidate", {}),
    }


def compare_acquisitions(
    world_or_path: dict[str, Any] | str | Path,
    *,
    out_dir: str | Path,
    presets: list[str],
    candidate_grid_size: int = 5,
    refine_levels: int = 0,
    mismatch_mode: str = "differential",
    metric: str = "l2",
    quiet: bool = False,
    backend: str = DEFAULT_BACKEND,
) -> dict[str, Any]:
    """Run the same hidden circle world with several acquisition presets."""
    require_forward_backend(backend)
    base_world = load_world(world_or_path) if isinstance(world_or_path, (str, Path)) else copy.deepcopy(world_or_path)
    root = Path(out_dir)
    worlds = root / "worlds"
    runs = root / "runs"
    figures = root / "figures"
    for directory in (worlds, runs, figures):
        directory.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for preset in presets:
        world = copy.deepcopy(base_world)
        world["name"] = f"{base_world.get('name', 'world')}_{preset}"
        world["acquisition"] = acquisition_preset(preset)
        world.setdefault("simulation", {})["shot_mode"] = "simultaneous" if preset == "single" else "sequential"
        validate_world(world)
        world_path = worlds / f"{preset}.json"
        run_path = runs / f"{preset}_obs.npz"
        recon_path = runs / f"{preset}_recon.json"
        save_world(world, world_path)
        observation_backend = simulate_world(
            world, out_path=str(run_path), save_wavefield=False, quiet=quiet, backend=backend
        ).backend
        reconstruction = grid_search_circle(
            run_path,
            out_path=recon_path,
            backend=backend,
            candidate_grid_size=candidate_grid_size,
            refine_levels=refine_levels,
            mismatch_mode=mismatch_mode,
            metric=metric,
            quiet=quiet,
        )
        visualize_world(world, figures / f"{preset}_world.png")
        figure = visualize_reconstruction(reconstruction, figures / f"{preset}_recon.png")
        score = score_reconstruction(world, reconstruction)
        n_forward = int(reconstruction.get("candidate_grid", {}).get("forward_runs", len(reconstruction.get("candidates", []))))
        row = {
            "preset": preset,
            "figure_path": str(figure),
            "objective": reconstruction["objective"],
            "backend": reconstruction.get("backend", "unknown"),
            "observation_backend": observation_backend,
            "world_path": str(world_path),
            "run_path": str(run_path),
            "reconstruction_path": str(recon_path),
            "n_sources": len(world["acquisition"]["sources"]),
            "n_receivers": len(world["acquisition"]["receivers"]),
            "forward_runs": n_forward,
            "score": score,
            "best_candidate": reconstruction.get("best_candidate"),
            "uncertainty": reconstruction.get("uncertainty"),
            "challenge_score": budgeted_challenge_score(
                score,
                n_forward_runs=n_forward,
                n_sources=len(world["acquisition"]["sources"]),
                n_receivers=len(world["acquisition"]["receivers"]),
            ),
        }
        results.append(row)

    summary = {
        "backend": summarize_backends(r["backend"] for r in results),
        "observation_backend": summarize_backends(r["observation_backend"] for r in results),
        "kind": base_world.get("medium", {}).get("anomaly", {}).get("kind", "unknown"),
        "base_world": base_world.get("name", "unknown"),
        "presets": presets,
        "candidate_grid_size": int(candidate_grid_size),
        "refine_levels": int(refine_levels),
        "mismatch_mode": mismatch_mode,
        "metric": metric,
        "results": results,
    }
    save_json(summary, runs / "acquisition_comparison.json")
    return summary
