"""Compare complete application calls with one isolated process per backend and team."""

import argparse
import csv
import sys
from pathlib import Path
from statistics import quantiles
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmarks import launch
from wavesleuth_devito.simulation import ForwardTraceEngine
from wavesleuth_devito.world import (
    make_default_world,
    make_demo_world,
    velocity_model_from_world,
)

CPU = (("optimized", 1), ("openmp", 2), ("openmp", 4), ("devito", 1), ("devito", 4), ("devito", 8))
GPU = (("cuda-baseline", 1), ("cuda", 1))
SIDES = (16, 32, 52, 64, 96, 128, 192, 320, 640, 1024, 2048)
STEPS = (48, 120)
REPEATS = 7


def problem(n, steps):
    world = make_default_world()
    world["grid"].update(nx=n, nz=n, extent_x=n - 1, extent_z=n - 1)
    mid = n // 2
    world["simulation"].update(nt=steps + 2, dt=0.25, space_order=4, source_frequency=.1875,
                               boundary="sponge", sponge_width=6, sponge_strength=8., shot_mode="simultaneous")
    world["acquisition"].update(sources=[dict(x=mid + .25, z=mid - .5)],
                                receivers=[dict(x=mid + 1.25, z=mid + r - 4.5) for r in range(10)])
    v = np.full((n, n), 1.5, dtype=np.float32)
    v[mid + 3:] = 2.
    return world, v


def gradual():
    with np.errstate(under="ignore"):
        return bool(np.float32(np.finfo(np.float32).tiny) * np.float32(.5) != 0)


def cases():
    for steps in STEPS:
        for n in SIDES:
            yield f"n{n}_{steps}", *problem(n, steps), False

    # Exercise saved wavefields, awkward extents and multiple sequential shots.
    world, velocity = problem(67, 120)
    world["grid"].update(nz=59, extent_z=58)
    world["simulation"].update(space_order=2, boundary="none")
    yield "odd", world, velocity[:, :59].copy(), True
    world = make_demo_world()
    yield "crossfire", world, velocity_model_from_world(world), True


def check_devito(engine, workers):
    op = engine.solver.operator
    settings = engine.solver.devito.configuration
    if settings["language"] != ("C" if workers == 1 else "openmp"):
        raise RuntimeError("Devito language differs from requested execution")
    if workers > 1:
        args = op.arguments(time=engine.config.nt - 2, dt=engine.config.dt)
        if "#pragma omp parallel" not in str(op.ccode) or any(
            int(args[key]) != workers for key in ("nthreads", "nthreads_nonaffine")
        ):
            raise RuntimeError("Devito did not generate the requested OpenMP team")


def worker(directory, backend, workers):
    """Time complete model-to-traces calls. Save verification arrays outside the timers."""
    if not gradual():
        raise RuntimeError("Start the process with gradual underflow")
    # Initialise lazy imports, runtime and context before the per-case measurements.
    world, velocity = problem(32, 48)
    ForwardTraceEngine(world, backend=backend, quiet=True).run(velocity)
    arrays = {}
    for name, world, velocity, save in cases():
        start = perf_counter()
        engine = ForwardTraceEngine(world, backend=backend, quiet=True, save_wavefield=save)
        setup = perf_counter()
        first = engine.run(velocity)
        done = perf_counter()
        if first.backend != backend or first.shot_mode != world["simulation"]["shot_mode"]:
            raise RuntimeError(f"Incorrect execution metadata for {name}, {backend}")
        if backend == "devito":
            check_devito(engine, workers)
        if backend != "devito" and not gradual():
            raise RuntimeError("Unexpected change to host underflow handling")
        fields = ["receiver_traces", "time", "source_coordinates", "receiver_coordinates"]
        if save:
            fields.extend(["final_wavefield", "snapshots"])
        for field in fields:
            value = getattr(first, field)
            if value.dtype != np.float32 or not np.isfinite(value).all():
                raise RuntimeError(f"Invalid {name} {field} on {backend}")
            arrays[f"{name}_{field}"] = value
        del first
        if backend != "native":
            samples = []
            for _ in range(REPEATS):
                start_run = perf_counter()
                result = engine.run(velocity)
                samples.append(1000 * (perf_counter() - start_run))
                for field in fields:
                    np.testing.assert_array_equal(getattr(result, field), arrays[f"{name}_{field}"])
                del result
            arrays[f"{name}_timing"] = np.array([1000 * (setup - start), 1000 * (done - setup), *samples])
        del engine
    arrays["gradual"] = int(gradual())
    np.savez(directory / f"{backend}-{workers}.npz", **arrays)


def errors(actual, reference, budget):
    if actual.shape != reference.shape or not np.any(reference):
        raise RuntimeError("Backend shape mismatch or degenerate reference")
    ref = reference.astype(np.float64)
    delta = actual - ref
    maximum = np.max(np.abs(delta))
    relative = np.linalg.norm(delta) / np.linalg.norm(ref)
    scaled = maximum / np.max(np.abs(ref))
    if not (relative <= budget and scaled <= 2 * budget):
        raise RuntimeError(f"Error budget {budget} exceeded, relative={relative}, peak={scaled}")
    return relative, maximum, scaled


def summarize(directory, teams, output_dir):
    times, differences = [], []
    with np.load(directory / "native-1.npz") as serial, np.load(directory / "devito-1.npz") as devito:
        for backend, workers in teams:
            with np.load(directory / f"{backend}-{workers}.npz") as out:
                for name, world, velocity, save in cases():
                    steps = world["simulation"]["nt"] - 2
                    traces = out[f"{name}_receiver_traces"]
                    if np.any(traces[..., (0, -1), :]):
                        raise RuntimeError(f"Nonzero trace endpoint for {name}, {backend}")
                    gathers = traces.shape[0] if traces.ndim == 3 else 1
                    case = [name, *velocity.shape, steps, gathers, backend, workers]
                    for field in ("time", "source_coordinates", "receiver_coordinates"):
                        key = f"{name}_{field}"
                        np.testing.assert_array_equal(out[key], serial[key])
                    fields = ["receiver_traces"]
                    if save:
                        fields.extend(["final_wavefield", "snapshots"])
                    # The generated code has its own, previously established rounding budget.
                    native_budget = 4 * max(16, steps) * np.finfo(np.float32).eps
                    budget = 5e-4 if backend == "devito" else native_budget
                    for field in fields:
                        key = f"{name}_{field}"
                        differences.append([*case, field, *errors(out[key], serial[key], budget),
                                            *errors(out[key], devito[key], 5e-4)])
                    setup, first, *samples = out[f"{name}_timing"]
                    q1, median, q3 = quantiles(samples, method="inclusive")
                    rate = steps * gathers * velocity.size / (1000 * median)
                    timing = [setup, first, q1, median, q3, rate, *samples]
                    times.append([*case, int(out["gradual"]), *(round(x, 7) for x in timing)])
    columns = ["case", "nx", "nz", "steps", "gathers", "backend", "host_threads"]
    for filename, extra, rows in (
        ("comparison.csv", ["gradual_after", "setup_ms", "first_ms", "q1_ms", "median_ms", "q3_ms",
                            "million_updates_s", *(f"ms{i+1}" for i in range(REPEATS))], times),
        ("comparison-errors.csv", ["field", "serial_relative_l2", "serial_max_abs", "serial_peak_scaled",
                                   "devito_relative_l2", "devito_max_abs", "devito_peak_scaled"], differences),
    ):
        with (output_dir / filename).open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(columns + extra)
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/benchmarks/forward"))
    parser.add_argument("--group", choices=["cpu", "all"], default="cpu")
    parser.add_argument("--worker", nargs=2, metavar=("BACKEND", "THREADS"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args.out_dir, args.worker[0], int(args.worker[1]))
    else:
        teams = CPU if args.group == "cpu" else CPU + GPU
        with TemporaryDirectory(dir=args.out_dir) as scratch:
            for method, threads in (("native", 1), *teams):
                print(f"Measuring {method} with {threads} host thread(s)", file=sys.stderr, flush=True)
                launch("benchmarks.forward", scratch, threads, method, str(threads))
            summarize(Path(scratch), teams, args.out_dir)
