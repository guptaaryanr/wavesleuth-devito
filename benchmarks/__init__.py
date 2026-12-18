"""Reproducible WaveSleuth experiments run from the repository root."""

import csv
import os
import subprocess
import sys


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def launch(module, directory, threads, *args):
    """Isolate each measurement from earlier OpenMP teams and Devito kernels."""
    env = dict(os.environ, OMP_DYNAMIC="FALSE", OMP_PROC_BIND="spread", OMP_PLACES="threads",
               GOMP_SPINCOUNT="10000", OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1",
               MPLBACKEND="Agg", DEVITO_LANGUAGE="C" if threads == 1 else "openmp")
    for key in ("OMP_WAIT_POLICY", "OMP_THREAD_LIMIT", "OMP_SCHEDULE", "DEVITO_SAFE_MATH"):
        env.pop(key, None)
    command = [sys.executable, "-m", module, "--out-dir", str(directory), "--worker", *args]
    if threads == 1:
        command = ["taskset", "-c", str(min(os.sched_getaffinity(0))), *command]
    subprocess.run(command, check=True, env=env)
