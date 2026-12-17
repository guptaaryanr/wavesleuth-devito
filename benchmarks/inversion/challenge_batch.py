"""Time and verify the complete circle-easy workflow and fixed-observation searches."""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
from dataclasses import asdict
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from wavesleuth_devito.backends import ForwardConfig
from wavesleuth_devito.backends.native import native_module
from wavesleuth_devito.challenge import make_challenge_world, run_challenge
from wavesleuth_devito.inversion import grid_search_circle
from wavesleuth_devito.io import load_json, load_run_npz, save_json, world_from_run
from wavesleuth_devito.scoring import (
    budgeted_challenge_score,
    circle_mask_from_params,
    score_reconstruction,
)
from wavesleuth_devito.simulation import simulate_world
from wavesleuth_devito.world import (
    background_velocity_model_from_world,
    velocity_model_from_world,
    world_with_circle_candidate,
)

METHODS = {
    "optimized": dict(backend="optimized"),
    "cuda": dict(backend="cuda"),
    "candidates": dict(backend="openmp", workload="candidates", batch_size=25, threads=4),
    "batched": dict(backend="cuda", workload="batched", batch_size=25, threads=1),
}
DEFAULT = (5, 1)
EXTENDED = ((5, 2), (5, 3), (9, 1), (13, 1), (17, 1))
PARAMETERS = ("center_x", "center_z", "radius", "anomaly_velocity")
TOLERANCE = 5e-11


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def same_search(expected, actual):
    """Within one implementation, an identical measurement must reproduce every score."""
    for key in ("candidates", "best_candidate", "candidate_grid", "objective"):
        require(expected[key] == actual[key], f"Repeated search changed {key}")


def compare_traces(observed, reference):
    require(observed.shape == reference.shape and observed.dtype == reference.dtype == np.float32,
            "Unexpected trace shape or precision")
    require(np.isfinite(observed).all() and np.any(observed), "Invalid trace values")
    delta = observed.astype(np.float64) - reference
    maximum = float(np.max(np.abs(delta)))
    require(maximum == 0, f"Strict native traces changed by {maximum}")
    return maximum


def audit_traces(world, observation, options, records):
    """Rerun selected candidates outside all timers and independently evaluate differential L2."""
    config = ForwardConfig.from_world(world)
    solver = native_module().Forward32(**asdict(config), execution=options["backend"])
    background = solver.propagate(background_velocity_model_from_world(world))[0]
    parameters = np.array([[row[k] for k in PARAMETERS] for row in records], dtype=np.float64)
    if "workload" in options:
        batch = solver.circles(observation, background, world["medium"]["background_velocity"],
                               strategy=options["workload"], batch_size=options["batch_size"],
                               threads=options["threads"])
        result = batch.evaluate(parameters, metric="l2", extract=list(range(len(records))))
        predicted = result["traces"]
        require(result["stats"]["unique"] == len(records), "Replay extraction lost candidates")
        np.testing.assert_array_equal(result["ranking"], np.argsort(result["l2"], kind="stable"))
    else:
        fields = (world_with_circle_candidate(world, **dict(zip(PARAMETERS, values))) for values in parameters)
        predicted = np.stack([solver.propagate(velocity_model_from_world(field))[0] for field in fields])

    # Both background differences are formed in float32.
    observed = (observation - background).astype(np.float64)
    residual = observed - (predicted - background).astype(np.float64)
    objective = np.sum(residual**2, axis=(1, 2, 3)) / (np.sum(observed**2) + 1e-12)
    expected = np.array([r["mismatch"] for r in records])
    np.testing.assert_allclose(objective, expected, atol=TOLERANCE, rtol=TOLERANCE)
    if "workload" in options:
        np.testing.assert_allclose(result["l2"], expected, atol=TOLERANCE, rtol=TOLERANCE)
    return background, predicted, float(np.max(np.abs(objective - expected)))


def key(record):
    return tuple(round(record[k], 8) for k in PARAMETERS)


def check_workload(recon, options):
    if "workload" not in options:
        return
    stats = recon["workload"]
    require(stats["strategy"] == options["workload"] and stats["capacity"] == options["batch_size"]
            and stats["workers"] == options["threads"], "Unexpected batch or worker configuration")
    budget = recon["candidate_grid"]
    count = budget["evaluated_candidates"]
    distinct = budget["unique_forward_candidates"]
    require(stats["requested"] == stats["evaluated"] == count and stats["unique"] == distinct
            and stats["cache_hits"] == count - distinct and stats["simulations"] == 3 * distinct
            and stats["submissions"] == budget["refine_levels"] + 1,
            "Native search counters disagree with the application")
    if (budget["grid_size"], budget["refine_levels"]) == DEFAULT:
        require(stats["batches"] == 2, "Expected one batch per default refinement level")


def worker(directory, method, quick, default_only):
    """Use one process per CPU affinity and OpenMP configuration."""
    options = METHODS[method]
    backend = options["backend"]
    root = directory / method
    fixed = directory / "fixed.npz"
    run = load_run_npz(fixed)
    world = world_from_run(run)
    with np.errstate(under="ignore"):
        require(np.float32(np.finfo(np.float32).tiny) * np.float32(.5) != 0, "Expected gradual underflow")
    samples = []
    previous = None
    for rep in range(1 + (1 if quick else 3)):
        start = perf_counter_ns()
        summary = run_challenge("circle-easy", out_dir=root / "challenge", quiet=True, **options)
        elapsed = perf_counter_ns() - start
        current = load_json(summary["reconstruction_path"])
        check_workload(current, options)
        require(summary["backend"] == summary["observation_backend"] == backend, "Wrong backend")
        data = load_run_npz(summary["run_path"])
        compare_traces(data["receiver_traces"], run["receiver_traces"])
        for field in ("velocity_model", "time", "source_coordinates", "receiver_coordinates"):
            np.testing.assert_array_equal(data[field], run[field])
        if previous is not None:
            same_search(previous, current)
            samples.append(["challenge", *DEFAULT, rep, elapsed / 1e6, summary["runtime_seconds"] * 1000])
        previous = current

    cases = [DEFAULT]
    if not default_only and method in ("optimized", "batched"):
        cases.extend(EXTENDED)
    for grid, levels in cases:
        default = (grid, levels) == DEFAULT
        repeats = 1 if quick else (5 if default else 3)
        for rep in range(0 if default else 1, repeats + 1):
            start = perf_counter_ns()
            recon = grid_search_circle(fixed, candidate_grid_size=grid, refine_levels=levels,
                                       search_strategy="joint", mismatch_mode="differential",
                                       metric="l2", quiet=True, **options)
            elapsed = perf_counter_ns() - start
            require(recon["observation_backend"] == "optimized" and recon["backend"] == backend,
                    "Wrong provenance in fixed-observation inversion")
            check_workload(recon, options)
            if default or rep > 1:
                same_search(previous, recon)
            previous = recon
            if rep:
                samples.append(["search", grid, levels, rep, elapsed / 1e6, None])

        # Keep the first visit to each physical key, in original evaluation order.
        unique = {}
        for row in recon["candidates"]:
            unique.setdefault(key(row), row)
        selected = list(unique.values()) if default else [recon["best_candidate"]]
        background, predicted, error = audit_traces(world, run["receiver_traces"], options, selected)
        if method == "optimized":
            reference_background, reference_predicted, _ = audit_traces(
                world, run["receiver_traces"], {"backend": "native"}, selected)
            compare_traces(background, reference_background)
            compare_traces(predicted, reference_predicted)
        target = root / f"g{grid}-r{levels}"
        np.savez(target.with_suffix(".npz"), predicted=predicted, background=background)
        save_json({"replay_error": error, "search": recon}, target.with_suffix(".json"))
        print(method, grid, levels, "median search ms", median(row[4] for row in samples
              if row[:3] == ["search", grid, levels]), flush=True)
    save_json({"samples": samples}, root / "samples.json")


def inspect_search(recon, world, grid, levels):
    candidates = recon["candidates"]
    budget = recon["candidate_grid"]
    scores = np.array([row["mismatch"] for row in candidates])
    order = np.argsort(scores, kind="stable")
    require(np.isfinite(scores).all() and candidates[order[0]] == recon["best_candidate"],
            "Winner differs from stable objective minimum")
    require(len(candidates) == budget["evaluated_candidates"] == grid * grid * (levels + 1),
            "Unexpected search budget")
    require(len(recon["search_levels"]) == levels + 1, "Missing search level")
    for level, description in enumerate(recon["search_levels"]):
        rows = candidates[level * grid**2:(level + 1) * grid**2]
        require(description["best_candidate"] == min(rows, key=lambda row: row["mismatch"]),
                "Level ranking failed to preserve the earliest minimum")
    unique, masks = {}, set()
    for row in candidates:
        require(row["mismatch"] == row["data_mismatch"] == unique.setdefault(key(row), row["mismatch"]),
                "Cache failed to reproduce a repeated objective")
        mask = circle_mask_from_params(**world["grid"], **{k: row[k] for k in PARAMETERS[:3]})
        masks.add(np.packbits(mask).tobytes())
    require(len(unique) == budget["unique_forward_candidates"] and budget["background_forward_runs"] == 1
            and budget["forward_runs"] == len(unique) + 1, "Incorrect unique-model or background count")
    physical = score_reconstruction(world, recon)
    score = budgeted_challenge_score(physical, n_forward_runs=budget["forward_runs"], n_sources=3, n_receivers=10)
    best = recon["best_candidate"]
    require(best["mismatch"] == recon["best_mismatch"] and best["radius"] == 0.12
            and best["anomaly_velocity"] == 2.2, "Unexpected winning parameters or objective")
    if (grid, levels) == DEFAULT:
        require(len(unique) == 49 and physical["iou"] == 0.8, "Canonical challenge changed")
        np.testing.assert_allclose([best["center_x"], best["center_z"]], [0.546, 0.5], atol=1e-7, rtol=0)
        np.testing.assert_allclose(best["mismatch"], 0.40706659245341315, atol=TOLERANCE, rtol=TOLERANCE)
    return {
        "records": len(candidates), "unique_candidates": len(unique), "cache_hits": len(candidates) - len(unique),
        "distinct_masks": len(masks), "forward_runs": budget["forward_runs"],
        "final_grid_dx": (budget["xs"][-1] - budget["xs"][0]) / (grid - 1),
        "inversion_shots": 3 * budget["forward_runs"], **{k: best[k] for k in PARAMETERS},
        "center_error": physical["center_error"], "iou": physical["iou"], "score": score["score"],
        "objective": best["mismatch"], "tied_best": int(np.sum(scores == scores.min())),
    }, scores, np.argsort(order) + 1


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def control(directory):
    """Balance position in each triplet when investigating batched GPU timing drift."""
    expected = {n: load_json(directory / "batched" / f"g5-r{n}.json")["search"] for n in (1, 2, 3)}
    fixed = directory / "fixed.npz"
    rows = []
    for cycle, levels in enumerate([(1, 2, 3), *permutations((1, 2, 3))]):
        for position, n in enumerate(levels, start=1):
            start = perf_counter_ns()
            recon = grid_search_circle(fixed, candidate_grid_size=5, refine_levels=n,
                                       search_strategy="joint", mismatch_mode="differential",
                                       metric="l2", quiet=True, **METHODS["batched"])
            elapsed = perf_counter_ns() - start
            same_search(expected[n], recon)
            check_workload(recon, METHODS["batched"])
            if cycle:
                rows.append(dict(cycle=cycle, position=position, refinement=n, elapsed_ms=elapsed / 1e6))
    write_csv(directory / "challenge-control.csv", rows)


def summarize(directory, default_only):
    run = load_run_npz(directory / "fixed.npz")
    world = world_from_run(run)
    require(run["receiver_traces"].shape == (3, 360, 10), "Unexpected circle-easy acquisition")
    solver = native_module().Forward32(**asdict(ForwardConfig.from_world(world)), execution="native")
    observed = solver.propagate(velocity_model_from_world(world))[0]
    compare_traces(run["receiver_traces"], observed)
    rows, ranks, samples = [], [], []
    for method in METHODS:
        for phase, grid, levels, rep, ms, internal in load_json(directory / method / "samples.json")["samples"]:
            samples.append(dict(method=method, phase=phase, grid=grid, refinement=levels,
                                repeat=rep, elapsed_ms=ms, observation_inversion_ms=internal))

    for grid, levels in ([DEFAULT] if default_only else [DEFAULT, *EXTENDED]):
        default = (grid, levels) == DEFAULT
        for method in METHODS if default else ("optimized", "batched"):
            path = directory / method / f"g{grid}-r{levels}"
            data = load_json(path.with_suffix(".json"))
            recon = data["search"]
            stats, scores, rank = inspect_search(recon, world, grid, levels)
            records = recon["candidates"]
            positions = [[r[k] for k in ("level", "index_x", "index_z", *PARAMETERS)] for r in records]
            with np.load(path.with_suffix(".npz")) as arrays:
                predicted, background = arrays["predicted"], arrays["background"]
            if method == "optimized":
                reference = stats.copy()
                reference_scores, reference_rank, reference_positions = scores, rank, positions
                reference_predictions, reference_background = predicted, background
                if default:
                    ranks = [{k: row[k] for k in ("level", "index_x", "index_z", "center_x", "center_z")}
                             for row in records]
            require(positions == reference_positions, "Candidate geometry or refinement order changed")
            for field in reference.keys() - {"objective"}:
                require(stats[field] == reference[field], f"Mismatch in {field}")
            np.testing.assert_allclose(scores, reference_scores, rtol=TOLERANCE, atol=TOLERANCE)
            np.testing.assert_array_equal(rank, reference_rank)
            background_error = compare_traces(background, reference_background)
            maximum = compare_traces(predicted, reference_predictions)
            observation_error = None
            if default:
                summary = load_json(directory / method / "challenge" / "challenge_summary.json")
                observation_error = compare_traces(load_run_npz(summary["run_path"])["receiver_traces"], observed)
                require(summary["challenge_score"]["score"] == stats["score"] and
                        summary["physical_score"]["iou"] == stats["iou"] and
                        summary["physical_score"]["center_error"] == stats["center_error"] and
                        summary["score_summary"]["forward_runs"] == stats["forward_runs"],
                        "Inconsistent challenge score or budget")
                for row, value, index in zip(ranks, scores, rank):
                    row[f"{method}_objective"] = value
                    row[f"{method}_rank"] = index
            times = [r for r in samples if (r["method"], r["grid"], r["refinement"]) == (method, grid, levels)]
            full = [r["elapsed_ms"] for r in times if r["phase"] == "challenge"]
            search = [r["elapsed_ms"] for r in times if r["phase"] == "search"]
            rows.append(dict(method=method, grid=grid, refinement=levels, **stats,
                             batches=recon.get("workload", {}).get("batches"),
                             full_ms=median(full) if full else None, search_ms=median(search),
                             max_objective_delta=float(np.max(np.abs(scores - reference_scores))),
                             rank_changes=int(np.count_nonzero(rank != reference_rank)),
                             replay_objective_error=data["replay_error"], extracted_models=len(predicted),
                             observation_max_abs=observation_error, background_max_abs=background_error,
                             prediction_max_abs=maximum,
                             predictions_sha256=hashlib.sha256(predicted.tobytes()).hexdigest()))
    write_csv(directory / "challenge.csv", rows)
    write_csv(directory / "challenge-times.csv", samples)
    write_csv(directory / "challenge-ranks.csv", ranks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("runs/benchmarks/inversion"))
    parser.add_argument("--quick", action="store_true", help="Run one default repeat per method")
    parser.add_argument("--default-only", action="store_true", help="Use normal repeat counts on the default budget only")
    parser.add_argument("--control", action="store_true", help="Check timing drift after a full benchmark")
    parser.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    default_only = args.default_only or args.quick
    directory = args.directory.resolve()
    if args.worker:
        if args.control:
            control(directory)
        else:
            worker(directory, args.worker, args.quick, default_only)
        return
    # The first native import can pin this process to one core. A worker
    # would then inherit a one-core affinity mask before setting up its team.
    os.environ["OMP_PROC_BIND"] = "false"
    os.environ.pop("OMP_PLACES", None)
    if not args.control:
        directory.mkdir(parents=True, exist_ok=True)
        world, _ = make_challenge_world("circle-easy")
        simulate_world(world, backend="optimized", quiet=True, out_path=str(directory / "fixed.npz"),
                       save_wavefield=False)
    for method in ("batched",) if args.control else METHODS:
        threads = 4 if method == "candidates" else 1
        env = dict(os.environ, OMP_DYNAMIC="false", OMP_NUM_THREADS=str(threads),
                   OMP_PROC_BIND="spread", OMP_PLACES="threads", GOMP_SPINCOUNT="10000",
                   OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")
        for key in ("OMP_WAIT_POLICY", "OMP_THREAD_LIMIT", "OMP_SCHEDULE"):
            env.pop(key, None)
        command = [sys.executable, __file__, "--worker", method, "--directory", str(directory)]
        if default_only:
            command.append("--default-only")
        if args.quick:
            command.append("--quick")
        if args.control:
            command.append("--control")
        if threads == 1:
            command = ["taskset", "-c", "0", *command]
        subprocess.run(command, check=True, env=env)
    if not args.control:
        summarize(directory, default_only)


if __name__ == "__main__":
    main()
