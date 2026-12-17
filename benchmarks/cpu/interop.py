"""Measure Python call overhead against the native clock inside each call."""

from __future__ import annotations

import csv
import sys
from dataclasses import asdict
from statistics import median, quantiles
from time import perf_counter_ns

import numpy as np
import wavesleuth_native

from wavesleuth_devito.backends import ForwardConfig
from wavesleuth_devito.challenge import make_challenge_world
from wavesleuth_devito.simulation import ForwardTraceEngine
from wavesleuth_devito.world import velocity_model_from_world


def measure(label, create, invoke, clock, traces):
    setup, outer, core, extra = [], [], [], []
    for _ in range(16):
        start = perf_counter_ns()
        engine = create()
        setup.append((perf_counter_ns() - start) / 1e3)
        if len(setup) < 16:
            del engine
    warm = traces(invoke(engine)).copy()
    if not np.any(warm) or not np.isfinite(warm).all():
        raise RuntimeError("Invalid warm-up traces")
    for _ in range(16):
        start = perf_counter_ns()
        output = invoke(engine)
        total_ns = perf_counter_ns() - start
        native_ns = clock(engine)
        outer.append(total_ns / 1e6)
        core.append(native_ns / 1e6)
        extra.append((total_ns - native_ns) / 1e3)
        np.testing.assert_array_equal(traces(output), warm)
        del output
    q1, middle, q3 = quantiles(extra, n=4, method="inclusive")
    return (label, median(setup), median(outer), median(core), middle, q1, q3,
            float(np.linalg.norm(warm.astype(np.float64))))


def main():
    with np.errstate(under="ignore"):
        if np.float32(np.finfo(np.float32).tiny) * np.float32(0.5) == 0:
            raise RuntimeError("Run in a fresh process with gradual underflow enabled")
    world, _ = make_challenge_world("circle-easy")
    kwargs = asdict(ForwardConfig.from_world(world))
    velocity = velocity_model_from_world(world)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("path", "setup_us", "total_ms", "native_ms", "overhead_us",
                     "q1_us", "q3_us", "trace_l2"))
    for cls, dtype in ((wavesleuth_native.Forward32, np.float32),
                       (wavesleuth_native.Forward64, np.float64)):
        field = velocity.astype(dtype, copy=False)
        writer.writerow(measure(cls.__name__, lambda: cls(**kwargs),
                                lambda s: s.propagate(field), lambda s: s.last_run_ns, lambda r: r[0]))
    writer.writerow(measure("application32", lambda: ForwardTraceEngine(world, backend="native"),
                            lambda s: s.run(velocity), lambda s: s.solver.solver.last_run_ns,
                            lambda r: r.receiver_traces))


if __name__ == "__main__":
    main()
