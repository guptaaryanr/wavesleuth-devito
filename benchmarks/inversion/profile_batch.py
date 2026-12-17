"""Measure population memory, inversion runtime, sampled GPU load and Nsight Systems activity."""

import argparse
import csv
import ctypes
import resource
import sqlite3
import subprocess
import sys
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from benchmarks.inversion.profile_inversion import validate
from wavesleuth_devito.challenge import make_challenge_world
from wavesleuth_devito.inversion import grid_search_circle
from wavesleuth_devito.simulation import simulate_world


def report(rows):
    for i, row in enumerate(rows):
        if i == 0:
            writer = csv.DictWriter(sys.stdout, row, lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


def memory(side, strategy, slots):
    """Sample after allocation and scoring. All numerical buffers persist until deletion."""
    from benchmarks.inversion.population import Plan, Problem, survey, verify_traffic

    plan = Plan(strategy, 4, slots)
    solvers, obs, bg, rows = survey(Problem(side=side), {plan.backend, "optimized"})
    gpu = plan.backend == "cuda"
    if gpu:
        get_info = ctypes.CDLL("libcuda.so.1").cuMemGetInfo_v2

    def free():
        if gpu:
            remaining, total = ctypes.c_size_t(), ctypes.c_size_t()
            if get_info(ctypes.byref(remaining), ctypes.byref(total)):
                raise RuntimeError("Cannot read free memory on current CUDA device")
            return remaining.value
        return ""

    def high_water():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    before, rss = free(), high_water()
    session = solvers[plan.backend].circles(obs, bg, 1.5, strategy=strategy, threads=4, batch_size=slots)
    ready = free()
    result = session.evaluate(rows)
    end, peak = free(), high_water()
    del session
    stats = result["stats"]
    verify_traffic(obs, plan, stats)
    if stats["capacity"] != slots or stats["unique"] != len(rows):
        raise RuntimeError("Unexpected population")
    return dict(side=side, strategy=strategy, slots=slots, workers=stats["workers"],
                workspace_bytes=stats["workspace_bytes"],
                initial_hwm_kib=rss, peak_rss_kib=peak, free_before=before, free_ready=ready,
                free_end=end, free_released=free(), gpu_growth_bytes=before-min(ready, end) if gpu else "")


def isolated():
    for side in (52, 384):
        for mode in ("candidates", "batched"):
            for slots in (1, 4, 16):
                raw = subprocess.check_output([sys.executable, "-m", "benchmarks.inversion.profile_batch", "one-memory", "--side", str(side),
                                               "--strategy", mode, "--slots", str(slots)], text=True)
                yield next(csv.DictReader(raw.splitlines()))


def inversion(path, slots):
    start = perf_counter()
    result = grid_search_circle(path, backend="cuda", workload="batched", batch_size=slots,
                                candidate_grid_size=5, refine_levels=1, search_strategy="joint",
                                mismatch_mode="differential", metric="l2", quiet=True)
    wall = (perf_counter() - start) * 1e3
    validate(result, "cuda")
    stats = result["workload"]
    if stats["batches"] != ceil(25/slots) + ceil(24/slots) or stats["simulations"] != 147:
        raise RuntimeError("Incorrect work count")
    return dict(wall_ms=wall, **stats)


def utilization(path, slots):
    # Report raw device-wide samples, retaining repeated readings.
    command = ["nvidia-smi", "-i", "0", "--query-gpu=timestamp,utilization.gpu,memory.used",
               "--format=csv,nounits,noheader", "-lms", "100"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as monitor:
        try:
            start, count = perf_counter(), 0
            while perf_counter() - start < 4:
                inversion(path, slots)
                count += 1
        finally:
            monitor.terminate()
        elapsed = perf_counter() - start
        samples, _ = monitor.communicate()
    for stamp, busy, mib in csv.reader(samples.splitlines(), skipinitialspace=True):
        yield dict(timestamp=stamp, gpu_percent=int(busy), used_mib=int(mib), searches=count, seconds=elapsed)


def activity(path, slots):
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        events = db.execute("""
            SELECT s.value,k.start,k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName ORDER BY k.start""").fetchall()
        copies = db.execute("""
            SELECT copyKind,sum(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind""").fetchall()
        waits = db.execute("""
            SELECT count(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
            WHERE s.value LIKE 'cudaStreamSynchronize%'""").fetchone()[0]
    chunks = ceil(25/slots) + ceil(24/slots)
    background = ["material"] + ["propagate", "acquire"] * (3 * 358)
    chunk = ["build_models"] + ["step_jobs", "record_jobs"] * 358 + ["score_jobs"]
    if [name for name, _, _ in events] != background + chunk * chunks:
        raise RuntimeError("Unexpected kernel sequence")
    row = dict(slots=slots, chunks=chunks, launches=len(events), stream_waits=waits,
               h2d=dict(copies)[1], d2h=dict(copies)[2], span_ms=(events[-1][2]-events[0][1])/1e6,
               busy_ms=sum(e-b for _, b, e in events)/1e6)
    for name in dict.fromkeys(background + chunk):
        row[name+"_ms"] = sum(e-b for label, b, e in events if label == name)/1e6
    span = 0
    for pos in range(len(background), len(events), len(chunk)):
        # Exclude the model and reduction just outside each propagation interval.
        span += events[pos+len(chunk)-2][2] - events[pos+1][1]
    row["step_span_ms"] = span/1e6
    row["step_busy_fraction"] = (row["step_jobs_ms"] + row["record_jobs_ms"]) / row["step_span_ms"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("memory", "one-memory", "once", "utilization", "runtime", "trace"))
    parser.add_argument("--side", type=int)
    parser.add_argument("--strategy")
    parser.add_argument("--slots", type=int, default=25)
    parser.add_argument("--sqlite", type=Path)
    args = parser.parse_args()
    if args.mode == "memory":
        return report(isolated())
    if args.mode == "one-memory":
        return report([memory(args.side, args.strategy, args.slots)])
    if args.mode == "trace":
        return report([activity(args.sqlite, args.slots)])
    with TemporaryDirectory() as d:
        path = Path(d) / "observed.npz"
        world, _ = make_challenge_world("circle-easy")
        simulate_world(world, out_path=path, backend="optimized", save_wavefield=False, quiet=True)
        inversion(path, args.slots)
        if args.mode == "runtime":
            report(inversion(path, args.slots) for _ in range(7))
        elif args.mode == "utilization":
            report(utilization(path, args.slots))


if __name__ == "__main__":
    main()
