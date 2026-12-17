"""Time the application API for Devito and the CPU kernels under matching conditions."""

import csv
import os
from statistics import median, quantiles
import sys
from time import perf_counter

import numpy as np

from scaling import GRIDS
from wavesleuth_devito.simulation import ForwardTraceEngine
from wavesleuth_devito.world import make_default_world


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


def errors(observed, reference):
    delta = observed.astype(np.float64) - reference
    relative = np.linalg.norm(delta) / np.linalg.norm(reference.astype(np.float64))
    peak = np.max(np.abs(delta)) / np.max(np.abs(reference))
    if not (relative <= 5e-4 and peak <= 1e-3):
        raise AssertionError(f"Excessive discrepancy {relative}, {peak}")
    return relative, peak


def probe(out, n):
    """Compare the field and the samples at its four loaded nodes after one update."""
    mid = n // 2
    world, v = problem(n, 1)
    world["simulation"]["source_frequency"] = 6.
    world["acquisition"]["receivers"] = [
        dict(x=mid + i, z=mid + j) for i in (0, 1) for j in (-1, 0)
    ]
    expected = np.array([3, 3, 1, 1], dtype=np.float32) * (.25**2 * 1.5**2 / 8)
    for name in ("optimized", "openmp", "devito"):
        engine = ForwardTraceEngine(world, backend=name, quiet=True, save_wavefield=True)
        result = engine.run(v)
        field = result.final_wavefield[mid:mid + 2, mid - 1:mid + 1].ravel()
        np.testing.assert_array_equal(field, expected)
        received = result.receiver_traces[1]
        if name != "devito":
            np.testing.assert_array_equal(received, expected)
        else:
            config = engine.solver.devito["configuration"]
            out.writerow([n, config["language"], int(config["safe-math"]), *received,
                          np.max(np.abs(received - expected))])


def compare(out, n, steps, threads):
    world, v = problem(n, steps)
    method = "optimized" if threads == 1 else "openmp"
    solver = ForwardTraceEngine(world, backend=method, quiet=True)
    original = solver.run(v).receiver_traces
    devito = ForwardTraceEngine(world, backend="devito", quiet=True)
    op = devito.solver.operator
    settings = devito.solver.devito["configuration"]
    args = op.arguments(time=steps, dt=.25)
    if settings["language"] == "openmp":
        if ("#pragma omp parallel" not in str(op.ccode) or int(args["nthreads"]) != threads
                or int(args["nthreads_nonaffine"]) != threads):
            raise RuntimeError("Devito did not generate the requested parallel operator")
    elif settings["language"] != "C" or threads != 1:
        raise RuntimeError("Expected serial C or OpenMP")
    reference = devito.run(v).receiver_traces
    # The first generated kernel can alter the caller's denormal handling.
    # Warm the native implementation again in that environment.
    native = solver.run(v).receiver_traces
    relative, peak = errors(native, reference)
    mode_change, _ = errors(native, original)
    fingerprint = [native, reference]
    timings = [[], []]
    engines = [solver, devito]
    for trial in range(7):
        for i in ([0, 1] if trial % 2 == 0 else [1, 0]):
            start = perf_counter()
            result = engines[i].run(v)
            timings[i].append(1000 * (perf_counter() - start))
            np.testing.assert_array_equal(result.receiver_traces, fingerprint[i])
            del result
    medians = [median(row) for row in timings]
    paired = quantiles([b / a for a, b in zip(*timings)], method="inclusive")
    out.writerow([n, steps, threads, method, settings["language"], int(gradual()), relative, peak,
                  mode_change, *medians, *paired])
    sys.stdout.flush()


if __name__ == "__main__":
    # Use one new process per (grid, team) so the pre-Devito control is meaningful.
    if not gradual():
        raise RuntimeError("Start with gradual underflow enabled")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if sys.argv[1:] == ["--probe"]:
        writer.writerow(("n", "language", "safe_math", "r0", "r1", "r2", "r3", "max_absolute"))
        for side, _ in GRIDS:
            probe(writer, side)
        sys.exit()
    writer.writerow(("n", "steps", "threads", "native", "language", "gradual_after", "relative_l2",
                     "peak_scaled", "mode_relative_l2", "native_ms", "devito_ms",
                     "ratio_q1", "ratio_median", "ratio_q3"))
    side = int(sys.argv[1])
    compare(writer, side, dict(GRIDS)[side], int(os.environ["OMP_NUM_THREADS"]))
