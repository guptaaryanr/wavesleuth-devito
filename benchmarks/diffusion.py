"""Compare Jacobi PCG solves and measure kernel fusion in implicit model smoothing."""

import argparse
import csv
import sys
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


def timings():
    modes = [("native", 1, True), ("openmp", 4, True), ("cuda", 1, False), ("cuda", 1, True)]
    for n in (65, 513, 1025):
        for bits in (32, 64):
            a, d, b, tol = problem(n, bits)
            for trial in range(5):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", action="store_true", help="Check explicit residuals near the precision limit")
    args = parser.parse_args()
    for i, row in enumerate(precision() if args.precision else timings()):
        if i == 0:
            writer = csv.DictWriter(sys.stdout, row, lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
