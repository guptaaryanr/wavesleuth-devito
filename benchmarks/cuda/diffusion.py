"""Compare Jacobi PCG solves and measure kernel fusion in implicit model smoothing."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np
import wavesleuth_native as native


def problem(side, bits):
    dtype = np.float32 if bits == 32 else np.float64
    operator = native.Diffusion32 if bits == 32 else native.Diffusion64
    coefficient = np.full((side, side), .1, dtype=dtype)
    coefficient[:side//2] = 1
    rhs = np.random.default_rng(42).standard_normal(coefficient.shape).astype(dtype)
    return operator(coefficient, 1., 1.), coefficient, rhs, 1.e-5 if bits == 32 else 1.e-10


def reference_error(d, rhs, result, tau):
    # Rebuild the residual in FP64 from pairwise fluxes without the native apply.
    x = result["x"].astype(float)
    residual = x - rhs
    for axis in (0, 1):
        u, k, r = (np.swapaxes(a, axis, 0) for a in (x, d.astype(float), residual))
        flux = 2*tau*(u[1:]-u[:-1])/(1/k[1:] + 1/k[:-1])
        r[1:] += flux
        r[:-1] -= flux
    return np.linalg.norm(residual)/np.linalg.norm(rhs.astype(float))


def timings(control=False):
    gpu = [("cuda", 1, False), ("cuda", 1, True)]
    for n in ((65, 1025) if control else (65, 513, 1025)):
        modes = [("native", 1, True), ("openmp", 4, True), *gpu]
        if control:
            modes = [("openmp", 2, True), ("openmp", 4, True)] if n == 65 else gpu
        for bits in (32, 64):
            a, d, b, tol = problem(n, bits)
            for trial in range(9 if control else 5):
                for mode, threads, fused in (modes if trial%2 else reversed(modes)):
                    begin = perf_counter_ns()
                    fit = a.solve(b, .75, execution=mode, rtol=tol, fused=fused, threads=threads)
                    ms = (perf_counter_ns() - begin)/1e6
                    if fit["status"] != "converged" or fit["restarts"]:
                        raise RuntimeError("Expected convergence without a restart")
                    if trial:
                        error = reference_error(d, b, fit, .75)
                        if not error <= tol:
                            raise RuntimeError("Independent true residual exceeds tolerance")
                        yield dict(n=n, bits=bits, execution=mode, threads=threads, fused=fused, trial=trial,
                                   rtol=tol, iterations=len(fit["residuals"])-1, applications=fit["applications"],
                                   reported_relative=fit["true_residual"]/fit["residuals"][0],
                                   independent_relative=error, elapsed_ms=ms)
                    del fit


def precision():
    for bits in (32, 64):
        a, d, b, _ = problem(65, bits)
        for tol in (1.e-5, 1.e-6, 1.e-7, 1.e-8, 1.e-10):
            fit = a.solve(b, .75, execution="cuda", rtol=tol)
            norms = fit["residuals"]
            true = fit["true_residual"]/norms[0]
            if (fit["status"] == "converged") != (true <= tol):
                raise RuntimeError("Explicit residual violated the stopping criterion")
            yield dict(bits=bits, rtol=tol, status=fit["status"], iterations=len(norms)-1,
                       restarts=fit["restarts"], applications=fit["applications"],
                       recursive_relative=norms[-1]/norms[0], reported_relative=true,
                       independent_relative=reference_error(d, b, fit, .75))


def profile_cases():
    for n in (65, 1025):
        for bits in (32, 64):
            for trial in range(4):
                for fused in (False, True) if trial%2 else (True, False):
                    yield n, bits, trial, fused


def worker():
    for n, bits, _, fused in profile_cases():
        a, _, b, tol = problem(n, bits)
        fit = a.solve(b, .75, execution="cuda", rtol=tol, fused=fused)
        if fit["status"] != "converged" or fit["restarts"]:
            raise RuntimeError("Expected convergence without a restart")


def profile():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "diffusion"
        subprocess.run(["nsys", "profile", "--sample=none", "--cpuctxsw=none", "--trace=cuda", "-o", root,
                        sys.executable, __file__, "--worker"], check=True, stdout=subprocess.DEVNULL)
        path = root.with_suffix(".sqlite")
        subprocess.run(["nsys", "export", "--type=sqlite", "-o", path, root.with_suffix(".nsys-rep")],
                       check=True, stdout=subprocess.DEVNULL)
        yield from analyse(path)


def analyse(path):
    db = sqlite3.connect(path)
    events = list(db.execute("""
        SELECT s.value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.shortName=s.id ORDER BY k.start
    """))
    copies = list(db.execute("""
        SELECT copyKind, bytes, start, end, correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start
    """))
    api = list(db.execute("""
        SELECT r.correlationId, s.value, r.end-r.start FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON r.nameId=s.id
        WHERE s.value LIKE 'cudaStreamSynchronize%' OR s.value LIKE 'cudaMemcpyAsync%' ORDER BY r.start
    """))
    db.close()

    # Host and device timestamps can drift relative to one another.
    # Match each scalar transfer to its host call and the ensuing wait.
    waits = {copy[0]: copy[2]+sync[2] for copy, sync in zip(api, api[1:])
             if copy[1].startswith("cudaMemcpyAsync") and sync[1].startswith("cudaStreamSynchronize")}

    for side, bits, trial, fused in profile_cases():
        # Three uploads, initial residual, recursive checks, final residual and solution.
        size = side*side*bits//8
        if any(c[:2] != (1, size) for c in copies[:3]):
            raise RuntimeError("Unexpected upload")
        count = next(i for i, c in enumerate(copies) if c[:2] == (2, size))
        start, stop = copies[2][3], copies[count][2]
        reads = copies[3:count]
        steps = len(reads)-2
        if any(c[:2] != (2, 24) for c in reads):
            raise RuntimeError("Unexpected scalar read")
        host = sum(waits[c[4]] for c in reads)
        copies = copies[count+1:]
        kernels = [(key.split("::")[-1], t, end) for key, t, end in events if start <= t < stop]
        expected = Counter(residual=2, collect=steps+2, stencil_product=steps,
                           step_length=steps, update=steps, direction=steps-1)
        if not fused:
            expected["separate_product"] = steps
        if Counter(key for key, _, _ in kernels) != expected:
            raise RuntimeError("Unexpected PCG kernel sequence")
        if trial:
            elapsed = Counter()
            for key, t, end in kernels:
                elapsed[key] += end-t
            product = elapsed["stencil_product"] + elapsed["separate_product"]
            logical_bytes = ((2 if fused else 4)*side**2 + 2*side*(side-1))*bits//8
            yield dict(n=side, bits=bits, trial=trial, fused=fused, iterations=steps, launches=len(kernels),
                       readbacks=len(reads), scalar_copy_ns=sum(c[3]-c[2] for c in reads),
                       host_copy_sync_ns=host,
                       kernels_ns=sum(elapsed.values()), product_ns=product,
                       effective_GB_s=steps*logical_bytes/product,
                       reduce_ns=elapsed["collect"]+elapsed["step_length"], update_ns=elapsed["update"],
                       span_ns=reads[-1][3]-kernels[0][1])
    if copies:
        raise RuntimeError("Unexpected additional transfers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--control", action="store_true", help="Repeat paired OpenMP and isolated CUDA variants")
    mode.add_argument("--profile", action="store_true", help="Use Nsight Systems for a separate activity trace")
    mode.add_argument("--precision", action="store_true", help="Compare recursive and explicit residuals")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker()
        return
    rows = precision() if args.precision else profile() if args.profile else timings(args.control)
    for index, row in enumerate(rows):
        if not index:
            writer = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
