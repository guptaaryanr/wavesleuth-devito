"""Measure the cost of one complete weighted loss and gradient in an isolated process."""

import argparse
import csv
import json
import resource
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np


@dataclass(frozen=True)
class Trial:
    side: int = 65
    steps: int = 192
    shots: int = 3
    bits: int = 64
    backend: str = "native"
    storage: str = "full"
    interval: int = 0
    threads: int = 1
    limit_mib: int = 0
    region: str = "centre"


def experiments(cuda):
    base = Trial()
    for case in (replace(base, side=33, steps=48), replace(base, side=33, steps=96),
                 replace(base, steps=96), base, replace(base, region="all"),
                 replace(base, shots=1), replace(base, bits=32),
                 replace(base, side=129, steps=384)):
        yield case
        yield replace(case, storage="selective")
        yield replace(case, storage="checkpoint")
        if case.side == 33:
            yield replace(case, storage="recompute")
        if case == base:
            for k in (4, 16, 64, 192):
                yield replace(case, storage="checkpoint", interval=k)
        if case == base or case.side == 129:
            parallel = replace(case, backend="openmp", threads=3)
            yield parallel
            yield replace(parallel, storage="checkpoint")
            if case.side == 129:
                for strategy in ("full", "selective", "checkpoint"):
                    yield replace(parallel, limit_mib=56, storage=strategy)
            if cuda:
                yield replace(case, backend="cuda")


def measure(trial):
    import wavesleuth_native as native

    n, shots, nt = trial.side, trial.shots, trial.steps+2
    dtype = np.float64 if trial.bits == 64 else np.float32
    constructor = native.Forward64 if trial.bits == 64 else native.Forward32
    mid = n//2

    def ring(count, radius):
        a = np.arange(count)*2*np.pi/count + 0.4
        return list(zip(mid+radius*np.cos(a), mid+radius*np.sin(a)))

    config = dict(shape=(n, n), extent=(n-1, n-1), dt=.22, nt=nt, space_order=4,
                  frequency=.19, boundary="sponge", sponge_width=5, sponge_strength=8.,
                  sources=ring(shots, 5.), receivers=ring(12, 6.25), shot_mode="sequential")
    solver = constructor(**config, execution=trial.backend)
    reference = constructor(**config)
    i, j = np.ogrid[:n, :n]
    speed = 1.5 + .12*np.exp(-((i-mid+1)**2 + (j-mid-2)**2)/12)
    observed = reference.propagate(speed.astype(dtype))[0]
    mass = np.full((n, n), 1/1.5**2, dtype=dtype)
    weights = np.ones_like(observed)
    weights[:, :, ::3] = .5
    active = np.ones((n, n), dtype=bool)
    if trial.region == "centre":
        active[:] = False
        active[n//4:-(n//4), n//4:-(n//4)] = True
    options = dict(storage=trial.storage, active=active, interval=trial.interval,
                   threads=trial.threads, memory_bytes=trial.limit_mib*1024**2)

    # The reference full history would contaminate the process peak. Compute
    # it only after recording RSS and each of the four independent solves.
    initial = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    times = []
    for index in range(4):
        start = perf_counter_ns()
        result = solver.loss_gradient(mass, observed, weights, **options)
        elapsed = (perf_counter_ns()-start)/1e6
        if index:
            times.append(elapsed)
        else:
            first = result
        for field in ("traces", "residual", "gradient", "loss"):
            if not np.array_equal(result[field], first[field]):
                raise AssertionError(f"Repeated {field} changed")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    control = reference.loss_gradient(mass, observed, weights, active=active)
    for field in ("traces", "residual", "gradient", "loss"):
        np.testing.assert_array_equal(result[field], control[field])
    stats = result["stats"]
    if not (np.linalg.norm(result["gradient"]) > 0 and result["loss"] > 0
            and stats["forward_steps"] == stats["reverse_steps"] == trial.steps*shots
            and (not trial.limit_mib or stats["workspace_bytes"] <= options["memory_bytes"])):
        raise RuntimeError("Invalid loss, step count or memory use")
    if trial.backend == "openmp" and not trial.limit_mib and stats["workers"] != trial.threads:
        raise RuntimeError("OpenMP team did not reach requested size")
    stats["effective_interval"] = stats.pop("interval")
    # Replay the same background outside the measured interval. Count small
    # nonzero values in the sampled incident field of the final shot.
    probe = constructor(**config, save_wavefield=True)
    _, _, frames = probe.propagate(np.full((n, n), 1.5, dtype=dtype))
    tiny = np.count_nonzero((frames != 0) & (np.abs(frames) < np.finfo(dtype).tiny))
    return dict(**asdict(trial), active_cells=int(active.sum()), **stats,
                initial_hwm_kib=initial, peak_rss_kib=peak, loss=result["loss"],
                gradient_norm=float(np.linalg.norm(result["gradient"])),
                sampled_values=frames.size, subnormal_samples=int(tiny),
                trial1_ms=times[0], trial2_ms=times[1], trial3_ms=times[2], median_ms=median(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Include native CUDA full history")
    parser.add_argument("--case", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.case:
        print(json.dumps(measure(Trial(**json.loads(args.case)))))
        return
    for index, trial in enumerate(experiments(args.cuda)):
        print(trial, file=sys.stderr)
        worker = [sys.executable, str(Path(__file__).resolve()), "--case", json.dumps(asdict(trial))]
        result = json.loads(subprocess.check_output(worker, text=True))
        if index == 0:
            writer = csv.DictWriter(sys.stdout, result, lineterminator="\n")
            writer.writeheader()
        writer.writerow(result)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
