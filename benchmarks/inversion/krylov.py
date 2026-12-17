"""Isolate conditioning, precision and reduction costs before adding wave solves."""

import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from numpy.linalg import norm
from scipy.sparse import diags
from scipy.sparse.linalg import cg

import wavesleuth_native as native


def time_us(call, repeats=1):
    call()
    times = []
    for _ in range(5):
        start = perf_counter_ns()
        for _ in range(repeats):
            call()
        times.append((perf_counter_ns()-start) / repeats / 1000)
    return dict(median_us=median(times), min_us=min(times), max_us=max(times))


def inner_products(threads):
    rng = np.random.default_rng(741)
    for bits in (32, 64):
        for n, repeats in [(4093, 400), (65537, 100), (2**22+3, 3)]:
            x, y = rng.uniform(-1, 1, size=(2, n)).astype(f"float{bits}")
            reference = np.dot(x.astype(float), y.astype(float))
            scale = norm(x.astype(float)) * norm(y.astype(float))
            for method, count in [("numpy", 1), ("native", 1), ("native", threads)]:
                def run():
                    if method == "numpy":
                        return np.dot(x, y)
                    return native.dot(x, y, threads=count)
                timing = time_us(run, repeats)
                error = abs(float(run()) - reference) / scale
                if error > (1e-6 if method == "numpy" and bits == 32 else 1e-13):
                    raise AssertionError("Inner product disagrees with FP64 BLAS")
                yield dict(bits=bits, n=n, method=method, thread_limit=count, calls_per_sample=repeats,
                           scaled_error=error, **timing, input_GB_s=(x.nbytes+y.nbytes)/timing["median_us"]/1e3)


def systems():
    rng = np.random.default_rng(82)
    n = 64
    q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    b = rng.normal(size=n)
    for top in (10, 1000, 100000):
        a = (q * np.geomspace(1, top, n)) @ q.T
        yield f"rotated_{top}", (a+a.T)/2, b
    # Two decades of diagonal scaling on each side of a mild correlation.
    scale = np.geomspace(1, 100, n)
    a = (q * np.geomspace(1, 3, n)) @ q.T
    yield "scaled", (a+a.T)/2 * np.outer(scale, scale), b


def diagnostics(result, a, b, solution):
    p = result["directions"].astype(float)
    ap = p @ a
    lengths = np.sqrt(np.sum(p*ap, axis=1))
    bnorm = norm(b)
    for i in range(len(p)):
        if i+1 not in {1, 2, 4, 8, 16, 32, 64, 128, 256, len(p)}:
            continue
        x = result["iterates"][i].astype(float)
        r = b - a @ x
        cosine = (p[:i] @ ap[i]) / (lengths[:i] * lengths[i])
        yield dict(step=i+1, recursive=result["residuals"][i+1]/bnorm, external=norm(r)/bnorm,
                   drift=norm(r-result["residual_vectors"][i])/bnorm,
                   solution_error=norm(x-solution)/norm(solution),
                   max_conjugacy_error=np.max(abs(cosine), initial=0))


def solve(name, a, b, jacobi, history):
    # Use one FP64 LAPACK solution of the actual stored arrays as truth.
    exact_a, exact_b = a.astype(float), b.astype(float)
    solution = np.linalg.solve(exact_a, exact_b)
    bits = a.itemsize * 8
    tol = 2e-5 if bits == 32 else 1e-10
    budget = 500
    d = np.sqrt(np.diag(exact_a)) if jacobi else np.ones(len(b))
    spectrum = np.linalg.eigvalsh(exact_a / np.outer(d, d))
    assert spectrum[0] > 0
    case = dict(system=name, bits=bits, jacobi=int(jacobi))
    params = dict(jacobi=jacobi, max_iterations=budget, rtol=tol)
    result = native.dense_cg(a, b, record=True, **params)
    history.extend(dict(**case, **row) for row in diagnostics(result, exact_a, exact_b, solution))
    if result["status"] == "breakdown":
        raise AssertionError("Unexpected breakdown on SPD system")
    if result["status"] == "converged" and result["true_residual"] > tol*norm(exact_b):
        raise AssertionError("Convergence without a passing residual check")

    def scipy_solve(callback=None):
        inverse = diags(1/np.diag(a), format="csr") if jacobi else None
        return cg(a, b, M=inverse, rtol=tol, atol=0., maxiter=budget, callback=callback)

    steps = []
    scipy_x, info = scipy_solve(lambda x: steps.append(1))
    if info < 0:
        raise AssertionError("SciPy breakdown")
    for method, x, count, status, recurrence, true, resets, call in [
        ("native", result["x"], len(result["residuals"])-1, result["status"], result["residuals"][-1]/norm(exact_b),
         result["true_residual"]/norm(exact_b), result["restarts"], lambda: native.dense_cg(a, b, **params)),
        ("scipy", scipy_x, len(steps), "iteration_limit" if info else "converged", "", "", "", scipy_solve),
        ("numpy", np.linalg.solve(a, b), "", "direct", "", "", "", lambda: np.linalg.solve(a, b)),
    ]:
        if method == "numpy" and jacobi:
            continue  # The direct control solves the untransformed system once.
        error = norm(x-solution)/norm(solution)
        residual = norm(exact_b-exact_a @ x)/norm(exact_b)
        if name == "rotated_10" and (error > 10*tol or residual > 2*tol):
            raise AssertionError("Well-conditioned reference disagreement")
        yield dict(**case, condition=spectrum[-1]/spectrum[0], solver=method, rtol=tol, steps=count,
                   status=status, recursive=recurrence, checked=true, external=residual, restarts=resets,
                   solution_error=error, **time_us(call))


def write(path, rows):
    with path.open("w", newline="") as stream:
        for i, row in enumerate(rows):
            if not i:
                writer = csv.DictWriter(stream, row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/benchmarks/krylov"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if "openmp" not in native.forward_backends or args.threads <= 1:
        parser.error("Use an OpenMP build and request at least two threads")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    rows = (row for name, a, b in systems() for dtype in (np.float64, np.float32)
            for jacobi in (False, True)
            for row in solve(name, a.astype(dtype), b.astype(dtype), jacobi, history))
    write(args.out_dir / "krylov.csv", rows)
    write(args.out_dir / "krylov-history.csv", history)
    write(args.out_dir / "dot.csv", inner_products(args.threads))


if __name__ == "__main__":
    main()
