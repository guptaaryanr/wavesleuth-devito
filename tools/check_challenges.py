"""Check open challenge artifacts and print a path- and timing-free baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from wavesleuth_devito import cellmask, geometry, io, world
from wavesleuth_devito.challenge import make_challenge_world
from wavesleuth_devito.scoring import budgeted_challenge_score, score_reconstruction

# Rounded canonical references from benchmarks/results/reference/baseline.json.
REFERENCE = {
    "circle-easy": 0.800,
    "ellipse-easy": 0.787,
    "circle-radius-velocity-staged": 0.895,
    "mask-cell-easy": 1.000,
}


def candidate_model(model, candidate):
    kind = world.anomaly_kind(model)
    if kind == "mask-blocks":
        return cellmask.velocity_model_from_mask_blocks_candidate(
            model, active_cells=candidate["active_cells"],
            anomaly_velocity=candidate["anomaly_velocity"], cell_grid_size=candidate["cell_grid_size"]
        )
    params = {k: candidate[k] for k in ("center_x", "center_z", "anomaly_velocity")}
    if kind == "circle":
        trial = world.world_with_circle_candidate(model, **params, radius=candidate["radius"])
    else:
        trial = world.world_with_ellipse_candidate(
            model, **params, radius_x=candidate["radius_x"], radius_z=candidate["radius_z"],
            angle_degrees=candidate["angle_degrees"]
        )
    return world.velocity_model_from_world(trial)


def check(root, name):
    folder = root / name
    model, settings = make_challenge_world(name)
    summary = io.load_json(folder / "challenge_summary.json")
    recon = io.load_json(folder / "runs" / f"{name}_recon.json")
    run = io.load_run_npz(folder / "runs" / f"{name}_obs.npz")
    saved_world = io.load_world(folder / "worlds" / f"{name}.json")
    if summary["blind"] or summary["settings"] != settings or saved_world != model:
        raise ValueError(f"{name}: expected the default open challenge")
    embedded = io.world_from_run(run)
    np.testing.assert_equal(recon["world"], embedded)
    noise = embedded["simulation"].pop("noise")
    np.testing.assert_equal(embedded, model)
    np.testing.assert_equal(noise["seed"], world.DEFAULT_SEED)
    for key in ("noise_level", "receiver_dropout", "amplitude_jitter", "time_jitter"):
        np.testing.assert_equal(noise[key], settings[key])
    np.testing.assert_equal(io.array_string(run["shot_mode"]), "sequential")

    src, rec = geometry.source_coordinates(model), geometry.receiver_coordinates(model)
    nt, dt = model["simulation"]["nt"], model["simulation"]["dt"]
    traces = run["receiver_traces"]
    np.testing.assert_equal(traces.shape, (len(src), nt, len(rec)))
    np.testing.assert_equal(traces.dtype, np.dtype("float32"))
    if not np.isfinite(traces).all() or not np.any(traces):
        raise ValueError(f"{name}: invalid observations")
    np.testing.assert_array_equal(run["time"], np.arange(nt, dtype=np.float32) * dt)
    np.testing.assert_array_equal(run["source_coordinates"], src)
    np.testing.assert_array_equal(run["receiver_coordinates"], rec)
    np.testing.assert_array_equal(run["velocity_model"], world.velocity_model_from_world(model))
    if name != "circle-noisy":
        np.testing.assert_array_equal(traces[:, [0, -1]], 0)

    grid = recon["candidate_grid"]
    candidates = recon["candidates"]
    np.testing.assert_equal(summary["candidate_grid"], grid)
    np.testing.assert_equal(grid["background_forward_runs"], 1)
    distinct = {}
    for c in candidates:
        key = hashlib.sha256(candidate_model(model, c).tobytes()).digest()
        # All these challenges use a single metric and no prior.
        if not np.isfinite(c["mismatch"]) or distinct.setdefault(key, c["mismatch"]) != c["mismatch"]:
            raise ValueError(f"{name}: invalid or inconsistent mismatch for the same velocity field")
    if name == "mask-cell-easy":
        misses = len(candidates)
        winner = min((c for c in candidates if c["stage"] == "add-5"), key=lambda c: c["mismatch"])
        np.testing.assert_equal(recon["best_candidate"]["active_cells"], winner["active_cells"])
    else:
        axes = ("radius_x", "radius_z", "angle_degrees") if name == "ellipse-easy" else ("radius",)
        fields = ("center_x", "center_z", *axes, "anomaly_velocity")
        misses = len({tuple(round(c[k], 8) for k in fields) for c in candidates})
        np.testing.assert_equal(grid["unique_forward_candidates"], misses)
        pool = candidates
        if settings["search_strategy"] == "staged":
            pool = [c for c in candidates if c["stage"] in ("topk-parameter", "final-center-refine")]
        winner = min(pool, key=lambda c: c["mismatch"])
        np.testing.assert_equal(recon["best_candidate"], winner)
    runs = misses + grid["background_forward_runs"]
    physical = score_reconstruction(model, recon)
    budget = budgeted_challenge_score(physical, n_forward_runs=runs, n_sources=len(src), n_receivers=len(rec))
    np.testing.assert_equal(grid["evaluated_candidates"], len(candidates))
    np.testing.assert_equal(grid["forward_runs"], runs)
    best = recon["best_candidate"]
    np.testing.assert_equal(summary["best_candidate"], best)
    np.testing.assert_equal(recon["best_mismatch"], best["mismatch"])
    np.testing.assert_equal(best["mismatch"], winner["mismatch"])
    np.testing.assert_equal(summary["physical_score"], physical)
    for key in ("score", "n_forward_runs", "n_sources", "n_receivers"):
        np.testing.assert_equal(summary["challenge_score"][key], budget[key])
    if name in REFERENCE:
        np.testing.assert_equal(round(physical["iou"], 3), REFERENCE[name])
    params = ("center_x", "center_z", "radius", "radius_x", "radius_z", "angle_degrees",
              "anomaly_velocity", "cell_grid_size", "active_cells")
    result = {
        "trace_shape": list(traces.shape),
        "trace_sha256": hashlib.sha256(traces.astype("<f4", copy=False).tobytes()).hexdigest(),
        "trace_l2": float(np.linalg.norm(traces.astype(np.float64))),
        "best": {key: best[key] for key in params if key in best},
        "best_mismatch": recon["best_mismatch"], "iou": physical["iou"],
        "center_error": physical["center_error"], "score": budget["score"],
        "scored": len(candidates), "candidate_solves": misses, "distinct_models": len(distinct),
        "inversion_runs": runs, "shots_including_observation": (runs + 1) * len(src),
    }
    if "accepted_steps" in recon:
        result["cell_order"] = [c["added_cell"] for c in recon["accepted_steps"]]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--extra", type=Path, help="directory containing the three other named challenges")
    args = parser.parse_args()
    results = {name: check(args.suite, name) for name in REFERENCE}
    if args.extra:
        for name in ("circle-noisy", "circle-limited-angle", "circle-radius-velocity"):
            results[name] = check(args.extra, name)
    print(json.dumps(results, indent=2, allow_nan=False))
