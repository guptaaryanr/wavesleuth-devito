"""Launch independent MPI jobs. Only the rank-zero benchmark writes a table."""

import argparse
import csv
import io
import os
from pathlib import Path
import random
import subprocess


def jobs(ranks, hybrid):
    for n in ranks:
        for problem in ("small", "medium", "large"):
            for method in ("blocking", "overlap"):
                yield problem, method, "strong", n, 1, "cores"
        for scaling in ("strong", "weak"):
            for problem, method in (("gradient", "full"), ("inverse", "full"), ("ensemble", "cyclic")):
                yield problem, method, scaling, n, 1, "cores"
        yield "medium", "overlap", "weak", n, 1, "cores"
        yield "gradient", "checkpoint", "strong", n, 1, "cores"
        yield "ensemble", "block", "strong", n, 1, "cores"
    if hybrid:
        for problem, method in (("gradient", "full"), ("medium", "overlap")):
            for n, threads in ((1, 8), (2, 4), (4, 2)):
                yield problem, method, "strong", n, threads, "cores"
            for placement in ("free", "siblings", "shared"):
                yield problem, method, "strong", 8, 1, placement


def launch(binary, job, options):
    problem, method, scaling, ranks, threads, placement = job
    binding = {"cores": f"core:{threads}", "siblings": "hwthread", "shared": "user:0,0,2,2,4,4,6,6",
               "free": "none"}[placement]
    cmd = [options.launcher, "-n", str(ranks)]
    if not options.unbound:
        cmd.extend(["-bind-to", binding])
    cmd.extend([str(binary), problem, method, str(threads), str(options.repeats), scaling])
    env = dict(os.environ, OMP_DYNAMIC="FALSE", OMP_NUM_THREADS=str(threads), GOMP_SPINCOUNT="1000",
               OMP_PROC_BIND="close" if threads > 1 else "false", OMP_PLACES="cores")
    run = subprocess.run(cmd, text=True, capture_output=True, env=env, timeout=options.timeout)
    if run.returncode:
        raise RuntimeError(f"{cmd} failed\n{run.stderr}\n{run.stdout}")
    rows = list(csv.DictReader(io.StringIO(run.stdout)))
    if len(rows) != options.repeats:
        raise RuntimeError(run.stdout)
    for row in rows:
        if (row["problem"], row["method"], row["scaling"], int(row["ranks"]), int(row["threads"])) != job[:5]:
            raise RuntimeError(f"Unexpected process layout {row}")
        row["placement"] = "unbound" if options.unbound else placement
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="Path to wavesleuth_mpi_bench")
    parser.add_argument("--launcher", default="mpiexec")
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--controls", action="store_true",
                        help="Relaunch selected strong cases in reverse order to check timing sensitivity.")
    parser.add_argument("--timeout", type=float, default=240.)
    parser.add_argument("--out", type=Path, default=Path("runs/benchmarks/mpi/scaling.csv"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--hybrid", action="store_true", help="Include the eight-worker MPICH placement controls.")
    group.add_argument("--unbound", action="store_true", help="Use the launcher's placement instead of MPICH flags.")
    args = parser.parse_args()
    if min(args.ranks) <= 0 or args.repeats < 1 or 1 not in args.ranks:
        parser.error("Use positive ranks including 1 and at least one repetition.")
    runs = list(jobs(args.ranks, args.hybrid))
    random.Random(7021).shuffle(runs)
    if args.controls:
        runs = [job for job in reversed(runs) if job[2] == "strong" and job[4:] == (1, "cores")
                and (job[0] in {"small", "medium", "large"} or
                     job[0] in {"inverse", "ensemble"} and job[3] in {4, 8})]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", newline="") as stream:
        writer = None
        for i, job in enumerate(runs):
            print(f"{i+1}/{len(runs)}", *job, flush=True)
            rows = launch(args.binary.resolve(), job, args)
            if writer is None:
                writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()


if __name__ == "__main__":
    main()
