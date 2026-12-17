"""Compare CUDA summation orders on the same FP32 circle-easy gathers."""

import argparse
import csv
from dataclasses import asdict
import io
import subprocess
import sys

import numpy as np

from wavesleuth_devito.challenge import make_challenge_world
from wavesleuth_devito.geometry import candidate_centers
from wavesleuth_devito.scoring import trace_mismatch
from wavesleuth_devito.simulation import ForwardTraceEngine
from wavesleuth_devito.world import (
    background_velocity_model_from_world,
    velocity_model_from_world,
    world_with_circle_candidate,
)


def cases(world, grid_size, engine):
    observed = engine.run(velocity_model_from_world(world)).receiver_traces
    background = engine.run(background_velocity_model_from_world(world)).receiver_traces
    radius = world["medium"]["anomaly"]["radius"]
    velocity = world["medium"]["anomaly_velocity"]

    def predict(row):
        x, z, r, speed = row
        model = world_with_circle_candidate(
            world, center_x=x, center_z=z, radius=r, anomaly_velocity=speed,
        )
        return engine.run(velocity_model_from_world(model)).receiver_traces

    centers = candidate_centers(world, grid_size, margin=max(1.1 * radius, 0.1))
    grid = np.array([[c["center_x"], c["center_z"], radius, velocity] for c in centers])
    coarse = np.stack([observed, *(predict(row) for row in grid)])
    yield "coarse_raw", grid, coarse, None
    yield "coarse_differential", grid, coarse, background

    # Stress closely ranked predictions with physically distinct float32 models.
    mid = len(centers) // 2
    neighbors = np.repeat(grid[mid:mid + 1], 5, axis=0)
    neighbors[:, 3] += np.arange(-2, 3) * np.spacing(np.float32(velocity))
    near = np.stack([observed, *(coarse[mid + 1] if i == 2 else predict(row)
                                for i, row in enumerate(neighbors))])
    yield "near_raw", neighbors, near, None
    yield "near_differential", neighbors, near, background


def reduce_on_device(program, traces):
    # Binary stdin is a native uint32 shape followed by row-major float32 traces.
    # The observation is row zero. Each remaining row is a complete prediction.
    if traces.ndim != 4 or traces.dtype != np.float32 or not np.isfinite(traces).all():
        raise ValueError("Expected finite float32 traces by model, gather, time and receiver")
    payload = np.asarray(traces.shape, dtype=np.uint32).tobytes() + traces.tobytes()
    output = subprocess.check_output([program], input=payload)
    if subprocess.check_output([program], input=payload) != output:
        raise RuntimeError("GPU reduction changed on replay")
    scores = np.loadtxt(io.BytesIO(output), delimiter=",").reshape(8, len(traces) - 1, 5)
    if not np.isfinite(scores).all():
        raise ValueError("Invalid reduction output")
    return scores


def verify_solver(solver, velocity, models, raw, background, results):
    reference, = (t for t in results if t[0, 0] == 64 and t[0, 2] == 1)
    batch = solver.circles(raw[0], background, velocity, strategy="batched", batch_size=8)
    for column, metric in enumerate(("l2", "correlation"), start=3):
        # Extract every raw gather on the first call and reuse scores for the second.
        extract = list(range(len(models))) if metric == "l2" else []
        result = batch.evaluate(models, metric=metric, extract=extract)
        if extract:
            np.testing.assert_array_equal(result["traces"], raw[1:])
        np.testing.assert_array_equal(result[metric], reference[:, column])
        np.testing.assert_array_equal(result["ranking"], reference[:, column].argsort(kind="stable"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", help="Path to the compiled reductions.cu executable")
    parser.add_argument("--verify-solver", action="store_true", help="Check the CUDA batch solver with FMA off")
    args = parser.parse_args()
    world, settings = make_challenge_world("circle-easy")
    engine = ForwardTraceEngine(world, backend="native", quiet=True)
    if args.verify_solver:
        import wavesleuth_native as native
        solver = native.Forward32(**asdict(engine.config), execution="cuda")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "metric", "bits", "lanes", "order", "candidates", "reference_first", "first", "first_count",
                     "reference_top_gap", "max_abs_error", "rank_changes", "max_shift", "tied_pairs"])
    for case, models, raw, background in cases(world, settings["candidate_grid_size"], engine):
        traces = raw if background is None else raw - background
        results = reduce_on_device(args.executable, traces)
        if args.verify_solver:
            verify_solver(solver, world["medium"]["background_velocity"], models, raw, background, results)
        for column, metric in enumerate(("l2", "correlation"), start=3):
            reference = np.array([trace_mismatch(traces[0], y, metric=metric) for y in traces[1:]])
            order = reference.argsort(kind="stable")
            gap = reference[order[1]] - reference[order[0]]
            for table in results:
                bits, lanes, channels = map(int, table[0, :3])
                layout = "channel" if channels else "flat"
                scores = table[:, column]
                actual = scores.argsort(kind="stable")
                shift = np.abs(order.argsort() - actual.argsort())
                first_count = np.count_nonzero(scores == scores[actual[0]])
                ties = np.count_nonzero(np.triu(scores[:, None] == scores[None, :], k=1))
                writer.writerow([case, metric, bits, lanes, layout, len(scores), order[0], actual[0], first_count, gap,
                                 np.max(np.abs(scores - reference)), np.count_nonzero(shift),
                                 shift.max(), ties])


if __name__ == "__main__":
    main()
