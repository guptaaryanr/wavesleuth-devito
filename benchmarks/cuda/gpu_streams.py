"""Time two independent velocity trials on one or two CUDA workspaces."""

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from time import perf_counter_ns

import numpy as np
from wavesleuth_native import Forward32

from benchmarks.forward import problem
from wavesleuth_devito.backends import ForwardConfig


def measure(n, steps, writer):
    world, v = problem(n, steps)
    config = asdict(ForwardConfig.from_world(world))
    solvers = [Forward32(**config, execution="cuda") for _ in range(2)]
    models = (v, v * np.float32(.95))
    expected = [solvers[0].propagate(model)[0].copy() for model in models]
    assert np.any(expected[0] != expected[1])
    with ThreadPoolExecutor(max_workers=2) as pool:
        for trial in range(-3, 12):
            for count in ((1, 2) if trial % 2 == 0 else (2, 1)):
                start = perf_counter_ns()
                calls = [pool.submit(solvers[i % count].propagate, model)
                         for i, model in enumerate(models)]
                result = [call.result()[0] for call in calls]
                elapsed = perf_counter_ns() - start
                for got, want in zip(result, expected):
                    np.testing.assert_array_equal(got, want)
                if trial >= 0:
                    writer.writerow([n, steps, trial, count, elapsed])


if __name__ == "__main__":
    csv_out = csv.writer(sys.stdout, lineterminator="\n")
    csv_out.writerow(["n", "steps", "repeat", "streams", "pair_ns"])
    for side in (64, 320, 1024, 2048):
        measure(side, 48, csv_out)
