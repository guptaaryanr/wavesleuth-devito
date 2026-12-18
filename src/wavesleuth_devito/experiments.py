"""Compare acquisition layouts on a fixed target."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from .backends import DEFAULT_BACKEND, require_forward_backend, summarize_backends
from .inversion import grid_search_circle
from .io import load_world, save_json, save_world
from .scoring import budgeted_challenge_score
from .simulation import simulate_world
from .visualization import visualize_reconstruction, visualize_world
from .world import acquisition_preset, validate_world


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
        score = reconstruction["score"]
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
