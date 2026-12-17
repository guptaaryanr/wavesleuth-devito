"""Compare face stencils, compressed sparse rows and SciPy on the same implicit system."""

import csv
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import LinearOperator, cg

from benchmarks.cuda.diffusion import problem, reference_error


def reference_matrix(d, tau):
    """Build five diagonals from interface resistances in NumPy."""
    n = d.shape[1]
    diagonal = np.ones_like(d)
    faces = []
    for axis in (0, 1):
        v, a = (np.swapaxes(t, 0, axis) for t in (d, diagonal))
        w = 2*tau/(1/v[:-1] + 1/v[1:])
        a[:-1] += w
        a[1:] += w
        f = np.zeros_like(v)
        f[:-1] = -w
        faces.append(f.swapaxes(0, axis).ravel())
    x, z = faces
    return diags((x[:-n], z[:-1], diagonal.ravel(), z[:-1], x[:-n]),
                 (-n, -1, 0, 1, n), shape=(d.size, d.size), format="csr", dtype=d.dtype)


def timed(fn):
    start = perf_counter_ns()
    result = fn()
    return result, (perf_counter_ns()-start)/1.e6


def samples(n, bits):
    a, d, b, tol = problem(n, bits)
    matrix, scipy_setup = timed(lambda: reference_matrix(d, .75))
    csr, native_setup = timed(lambda: a.assemble(shift=1., scale=.75))
    values, cols, ptr = csr.csr()
    np.testing.assert_array_equal(cols, matrix.indices)
    np.testing.assert_array_equal(ptr, matrix.indptr)
    np.testing.assert_allclose(values, matrix.data, rtol=5*np.finfo(d.dtype).eps, atol=0)
    native_bytes = values.nbytes + cols.nbytes + ptr.nbytes
    scipy_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    del values, cols, ptr
    control = matrix @ b.ravel()
    kernels = [("scipy_csr", 1, lambda: matrix @ b.ravel(), scipy_bytes)]
    for threads in (1, 4):
        kernels.extend([
            ("stencil", threads, lambda t=threads: a.apply(b, shift=1., scale=.75, threads=t), 2*b.nbytes),
            ("native_csr", threads, lambda t=threads: csr.apply(b, threads=t), native_bytes),
        ])
    for trial in range(6):
        for name, threads, kernel, payload in (kernels if trial % 2 else reversed(kernels)):
            result, elapsed = timed(kernel)
            error = np.linalg.norm(result.ravel()-control)/np.linalg.norm(control)
            if error > 5*np.finfo(d.dtype).eps:
                raise RuntimeError("Sparse product mismatch")
            if trial:
                yield dict(n=n, bits=bits, method=name, threads=threads, trial=trial, elapsed_ms=elapsed,
                           payload_bytes=payload, useful_gbs=(payload+2*b.nbytes)/(elapsed*1e6),
                           relative_error=float(error), iterations="", assembly_ms="")
    for name, setup, payload in (("scipy_csr", scipy_setup, scipy_bytes), ("native_csr", native_setup, native_bytes)):
        yield dict(n=n, bits=bits, method=name+"_assembly", threads=1, trial=1, elapsed_ms="",
                   payload_bytes=payload, useful_gbs="", relative_error="", iterations="", assembly_ms=setup)

    def solve():
        calls = []
        inverse = 1 / matrix.diagonal()
        pc = LinearOperator(matrix.shape, matvec=lambda x: inverse*x, dtype=b.dtype)
        x, info = cg(matrix, b.ravel(), M=pc, rtol=tol, atol=0., maxiter=100, callback=lambda _: calls.append(1))
        if info:
            raise RuntimeError("SciPy failed to converge")
        return x.reshape(d.shape), len(calls)

    for trial in range(5):
        (x, iterations), elapsed = timed(solve)
        error = reference_error(d, b, {"x": x}, .75)
        if error > tol:
            raise RuntimeError("SciPy residual exceeded the requested tolerance")
        if trial:
            yield dict(n=n, bits=bits, method="scipy_pcg", threads=1, trial=trial, elapsed_ms=elapsed,
                       payload_bytes=scipy_bytes, useful_gbs="", relative_error=error, iterations=iterations,
                       assembly_ms="")


if __name__ == "__main__":
    writer = None
    for side in (65, 513, 1025):
        for precision in (32, 64):
            rows = list(samples(side, precision))
            if writer is None:
                writer = csv.DictWriter(sys.stdout, rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            print(side, precision, "SciPy CG ms",
                  median(row["elapsed_ms"] for row in rows if row["method"] == "scipy_pcg"), file=sys.stderr)
