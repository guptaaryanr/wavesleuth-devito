"""Collect or summarise full-shot scaling and scheduling experiments on Linux."""

import argparse
import csv
import io
import os
import subprocess
import sys
from pathlib import Path
from statistics import median, quantiles

TEAMS = (1, 2, 4, 6, 8, 11, 16, 22)
GRIDS = ((64, 120), (320, 120), (2048, 48))


def run(binary, method, bits, n, steps, threads, count, binding="spread", schedule="", spin="10000"):
    env = dict(os.environ, OMP_PROC_BIND=binding, OMP_PLACES="threads",
               OMP_DYNAMIC="FALSE", OMP_NUM_THREADS=str(threads))
    for name in ("OMP_WAIT_POLICY", "GOMP_SPINCOUNT", "OMP_SCHEDULE", "OMP_THREAD_LIMIT"):
        env.pop(name, None)
    if spin:
        env["GOMP_SPINCOUNT"] = spin
    if schedule:
        env["OMP_SCHEDULE"] = schedule
    command = [binary, method, str(bits), str(n), str(steps), str(count)]
    if method != "openmp":
        command = ["taskset", "-c", "0", *command]
    output = subprocess.check_output(command, env=env, text=True)
    rows = list(csv.DictReader(io.StringIO(output)))
    if len(rows) != count or any(int(r["threads"]) != threads for r in rows):
        raise RuntimeError(f"Unexpected sample or team count for {command}")
    for row in rows:
        yield dict(binding=binding, schedule=schedule or "compiled", spin=spin or "default", **row)


def sweep(directory, policy, confirm):
    static = directory / "openmp/native/wavesleuth_cpu_bench"
    runtime = directory / "schedules/native/wavesleuth_cpu_bench"
    if confirm:
        # Rotate the start position and compare like-for-like in each round.
        for n, steps in ((320, 120), (2048, 48)):
            cases = [(static, "", "10000"), (runtime, "static", "10000"),
                     (runtime, "dynamic,8", "10000"), (static, "", "0"),
                     (static, "", "")]
            for i in range(len(cases)):
                for binary, schedule, spin in cases[i:] + cases[:i]:
                    for row in run(binary, "openmp", 32, n, steps, 8, 1,
                                   schedule=schedule, spin=spin):
                        yield dict(row, repeat=i)
        return
    if policy:
        for n, steps in [(321, 120), (2048, 48)]:
            for schedule in ("static", "static,1", "dynamic,1", "dynamic,8", "guided,8"):
                yield from run(runtime, "openmp", 32, n, steps, 8, 7, schedule=schedule)
            for binding in ("spread", "close", "false"):
                yield from run(static, "openmp", 32, n, steps, 8, 7, binding=binding)
            for spin in ("", "1000"):
                yield from run(static, "openmp", 32, n, steps, 8, 7, spin=spin)
        return
    for bits in (32, 64):
        for n, steps in GRIDS:
            yield from run(static, "reference", bits, n, steps, 1, 3)
            yield from run(static, "prepare", bits, n, steps, 1, 7)
            for teams, count in ((TEAMS, 4), (reversed(TEAMS), 3)):
                yield from run(static, "optimized", bits, n, steps, 1, count)
                for threads in teams:
                    yield from run(static, "openmp", bits, n, steps, threads, count)


def collect(directory, policy, confirm):
    writer = None
    norms = {}
    for row in sweep(directory, policy, confirm):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
            writer.writeheader()
        key = row["bits"], row["n"], row["steps"]
        value = row["trace_l2"]
        if value and norms.setdefault(key, value) != value:
            raise RuntimeError(f"Trace norm changed for {key}")
        writer.writerow(row)
        sys.stdout.flush()


def summarize(path):
    timings = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in ("bits", "n", "steps", "method", "threads", "binding", "schedule", "spin"))
            seconds = float(row["elapsed_ms"]) / 1000 if "elapsed_ms" in row else float(row["seconds"])
            timings.setdefault(key, []).append(seconds)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("bits n steps method threads binding schedule spin ms q1_ms q3_ms "
                  "Mupdates_s GFLOP_s GB_s speedup efficiency omp_speedup omp_efficiency").split())
    for key, samples in timings.items():
        bits, n, steps, method, threads, *_ = key
        low, seconds, high = quantiles(samples, method="inclusive")
        data = [v * 1e3 for v in (seconds, low, high)]
        if method != "prepare":
            rate = int(n)**2 * int(steps) / seconds / 1e9
            data.extend([rate * 1e3, rate * 29, rate * 5 * int(bits) / 8])
            if method == "openmp":
                serial = timings.get((bits, n, steps, "optimized", "1", *key[5:]))
                if serial:
                    one = timings[(*key[:4], "1", *key[5:])]
                    speedup = median(serial) / seconds
                    omp_speedup = median(one) / seconds
                    data.extend([speedup, speedup / int(threads), omp_speedup, omp_speedup / int(threads)])
        out.writerow([*key, *(f"{v:.7g}" for v in data), *([""] * (10 - len(data)))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("build"))
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--policies", action="store_true")
    study.add_argument("--confirm", action="store_true")
    parser.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
    else:
        collect(args.directory, args.policies, args.confirm)
