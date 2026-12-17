"""Measure the individual-shot application path for the original circle-easy search."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns as clock
from unittest.mock import patch

from wavesleuth_devito import inversion as inv
from wavesleuth_devito.challenge import make_challenge_world
from wavesleuth_devito.simulation import simulate_world


def search(path, backend):
    return inv.grid_search_circle(path, backend=backend, candidate_grid_size=5, refine_levels=1,
                                  search_strategy="joint", mismatch_mode="differential",
                                  metric="l2", quiet=True)


def validate(result, backend):
    grid = result["candidate_grid"]
    counts = tuple(grid[key] for key in ("evaluated_candidates", "unique_forward_candidates",
                                         "background_forward_runs", "forward_runs"))
    if (result["backend"] != backend or counts != (50, 49, 1, 50)
            or result["score"]["iou"] != 0.8):
        raise RuntimeError(f"Unexpected result on {backend}: {grid}")
    return result["candidates"]


def profile(path, backend):
    """Direct function intervals, two overlapping level windows and the native run timer."""
    times = Counter()
    levels = []
    forward = []
    start_level = None

    def instrument(owner, name):
        original = getattr(owner, name)

        def measured(*args, **kwargs):
            nonlocal start_level
            start = clock()
            value = original(*args, **kwargs)
            end = clock()
            times[name] += end - start
            if name == "run":
                forward.append(args[0].solver.solver.last_run_ns)
            elif name == "_candidate_grid_around":
                start_level = start
            elif name == "_level_summary":
                levels.append(end - start_level)
            return value

        return patch.object(owner, name, measured)

    # Time disjoint calls made directly from inversion.py. Wrapping the imported
    # names avoids charging world helpers called from inside a model twice.
    with ExitStack() as stack:
        for name in ("load_run_npz", "background_velocity_model_from_world",
                     "_candidate_grid_around", "_candidate_key", "world_with_circle_candidate",
                     "velocity_model_from_world", "trace_mismatch", "_parameter_penalty",
                     "_level_summary", "score_circle_reconstruction", "_nearest_true_summary",
                     "candidate_probabilities"):
            stack.enter_context(instrument(inv, name))
        for name in ("__init__", "run"):
            stack.enter_context(instrument(inv.ForwardTraceEngine, name))
        start = clock()
        result = search(path, backend)
        total = clock() - start
    if len(forward) != 50 or len(levels) != 2:
        raise RuntimeError("Expected one background and two cached search levels")
    native = sum(forward)
    parts = dict(load=times["load_run_npz"], setup=times["__init__"],
                 axes=times["_candidate_grid_around"], keys=times["_candidate_key"],
                 worlds=times["world_with_circle_candidate"],
                 models=times["background_velocity_model_from_world"] + times["velocity_model_from_world"],
                 native_background=forward[0], native_candidates=native - forward[0],
                 forward_overhead=times["run"] - native,
                 objective=times["trace_mismatch"] + times["_parameter_penalty"],
                 level_summary=times["_level_summary"],
                 diagnostics=times["score_circle_reconstruction"] + times["_nearest_true_summary"]
                             + times["candidate_probabilities"])
    parts["residual"] = total - sum(parts.values())
    parts.update(profiled=total, coarse=levels[0], refine=levels[1])
    return result, parts


def replay(keys, traces, observed):
    """Isolate cache operations and unlabeled NumPy subtractions outside search timings."""
    background, *candidates = traces
    if len(candidates) != 49 or len(set(keys)) != 49:
        raise RuntimeError("Unexpected cache population")
    start = clock()
    targets = [x - background for x in [observed, *candidates]]
    subtract = clock() - start
    cache = {}
    values = iter(targets[1:])
    start = clock()
    for key in keys:
        if cache.get(key) is None:
            cache[key] = next(values)
    return dict(replay_subtract=subtract, replay_cache=clock() - start)


def measure(path, backend, observed, repeat):
    # Retain outputs only in the warm-up. Timed searches have the usual lifetimes.
    traces = []
    original = inv.ForwardTraceEngine.run

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        traces.append(result.receiver_traces)
        return result

    with patch.object(inv.ForwardTraceEngine, "run", capture):
        warm = search(path, backend)
    candidates = validate(warm, backend)
    keys = [inv._candidate_key(r["center_x"], r["center_z"], r["radius"], r["anomaly_velocity"])
            for r in candidates]
    for trial in range(1, repeat + 1):
        result, parts = profile(path, backend)
        start = clock()
        clean = search(path, backend)
        parts["clean"] = clock() - start
        if any(validate(r, backend) != candidates for r in (result, clean)):
            raise RuntimeError("Profiling changed the candidate records")
        parts.update(replay(keys, traces, observed))
        yield dict(backend=backend, trial=trial, best_mismatch=warm["best_mismatch"],
                   **{f"{k}_ms": v / 1e6 for k, v in parts.items()})


def cuda_trace(path, backend):
    """Summarise one Nsight Systems invocation of --once, including setup copies."""
    order = ["propagate", "acquire"] if backend == "cuda" else ["propagate", "inject", "sample"]
    with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as db:
        kernels = db.execute("""
            SELECT s.value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.shortName=s.id ORDER BY k.start
        """).fetchall()
        copies = db.execute("""
            SELECT copyKind, bytes, count(*), sum(end-start) FROM CUPTI_ACTIVITY_KIND_MEMCPY
            GROUP BY copyKind, bytes ORDER BY copyKind, bytes
        """).fetchall()
        calls = db.execute("""
            SELECT s.value, count(*), sum(end-start) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON r.nameId=s.id GROUP BY s.value ORDER BY s.value
        """).fetchall()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["backend", "scope", "operation", "count", "bytes_each", "sum_ms"])
    times, counts = Counter(), Counter()
    steps = []
    for name, start, end in kernels:
        counts[name] += 1
        times[name] += end - start
        if name != "material":
            steps.append((name, start, end))
    if counts["material"] != (50 if backend == "cuda" else 0) or (
            [name for name, _, _ in steps] != order * (50 * 3 * 358)):
        raise RuntimeError("Unexpected sequence of kernels in trace")
    for name in times:
        writer.writerow([backend, "device", name, counts[name], "", times[name] / 1e6])
    stride = 358 * len(order)
    gaps = 0
    for offset in range(0, len(steps), stride):
        shot = steps[offset:offset + stride]
        gaps += shot[-1][2] - shot[0][1] - sum(end - start for _, start, end in shot)
    writer.writerow([backend, "device", "within_shot_gaps", 150, "", gaps / 1e6])
    for kind, size, count, total in copies:
        writer.writerow([backend, "device", {1: "H2D", 2: "D2H"}[kind], count, size, total / 1e6])
    for label, count, total in calls:
        name = label.split("_v")[0]
        if name in ("cudaLaunchKernel", "cudaMemcpyAsync", "cudaStreamSynchronize"):
            writer.writerow([backend, "host", name, count, "", total / 1e6])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("optimized", "openmp", "cuda", "cuda-baseline"))
    parser.add_argument("--repeat", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="One plain inversion for Nsight Systems")
    mode.add_argument("--sqlite", type=Path, help="Report a SQLite export of --once")
    args = parser.parse_args()
    if args.sqlite:
        cuda_trace(args.sqlite.resolve(), args.backend)
        return
    with TemporaryDirectory() as directory:
        path = str(Path(directory) / "circle.npz")
        world, _ = make_challenge_world("circle-easy")
        obs = simulate_world(world, out_path=path, backend="optimized", save_wavefield=False, quiet=True)
        if args.once:
            validate(search(path, args.backend), args.backend)
            return
        for row in measure(path, args.backend, obs.receiver_traces, args.repeat):
            if row["trial"] == 1:
                writer = csv.DictWriter(sys.stdout, row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
