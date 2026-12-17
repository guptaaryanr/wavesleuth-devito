"""Compare complete application calls with one isolated process per backend and team."""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from statistics import quantiles
from time import perf_counter

import numpy as np

from benchmarks.forward import gradual, problem
from wavesleuth_devito.simulation import ForwardTraceEngine
from wavesleuth_devito.world import make_demo_world, velocity_model_from_world

CPU = (("optimized", 1), ("openmp", 2), ("openmp", 4), ("devito", 1), ("devito", 4), ("devito", 8))
GPU = (("cuda-baseline", 1), ("cuda", 1))
SIDES = (16, 32, 52, 64, 96, 128, 192, 320, 640, 1024, 2048)
STEPS = (48, 120)
REPEATS = 7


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


def launch(directory, backend, workers):
    env = dict(os.environ, OMP_DYNAMIC="FALSE", OMP_PROC_BIND="spread", OMP_PLACES="threads",
               GOMP_SPINCOUNT="10000", OMP_NUM_THREADS=str(workers), OPENBLAS_NUM_THREADS="1",
               DEVITO_LANGUAGE="C" if workers == 1 else "openmp")
    for key in ("OMP_WAIT_POLICY", "OMP_THREAD_LIMIT", "OMP_SCHEDULE", "DEVITO_SAFE_MATH"):
        env.pop(key, None)
    command = [sys.executable, "-m", "benchmarks.cuda.compare_gpu", "--directory", str(directory), "--worker", backend, str(workers)]
    if workers == 1:
        command = ["taskset", "-c", "0", *command]
    print(f"Measuring {backend} with {workers} host thread(s)", file=sys.stderr, flush=True)
    subprocess.run(command, check=True, env=env)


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


def summarize(directory, teams):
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
        with (directory / filename).open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(columns + extra)
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("runs/benchmarks/cuda"))
    parser.add_argument("--group", choices=["cpu", "gpu", "all", "summary"], default="all")
    parser.add_argument("--worker", nargs=2, metavar=("BACKEND", "THREADS"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args.directory, args.worker[0], int(args.worker[1]))
    else:
        if args.group in ("all", "cpu"):
            for method, threads in (("native", 1), *CPU):
                launch(args.directory, method, threads)
        if args.group in ("all", "gpu"):
            for method, threads in GPU:
                launch(args.directory, method, threads)
        summarize(args.directory, CPU if args.group == "cpu" else CPU + GPU)
