"""Sweep perturbation sizes to find the quadratic regime and rounding floor."""

import argparse
import csv
from itertools import groupby
import sys

import numpy as np


def measure(constructor, dtype, execution):
    solver = constructor(
        shape=(17, 21), extent=(1., 1.5), dt=1/128, nt=101, frequency=8.5,
        space_order=4, boundary="sponge", sponge_width=3, sponge_strength=8.,
        shot_mode="sequential", execution=execution,
        sources=((0.07, 0.114), (0.371, 1.373), (0.957, 0.748)),
        receivers=((0.115, 0.101), (0.277, 0.144), (0.433, 0.811), (0.817, 0.537), (0.762, 1.32)),
    )
    x, z = np.mgrid[0:1:17j, 0:1:21j] * np.pi
    speed = 1.56 + 0.12*np.sin(x)*np.cos(z)
    truth = speed * (1 + 0.07*np.cos(x/2)*np.cos(z) + 0.06*np.cos(x))
    m = (1 / speed**2).astype(dtype)
    observed = solver.propagate(truth.astype(dtype))[0]
    weights = np.ones_like(observed)
    weights[0, :, 2] = 0
    weights[1, :, 1:4] = 0.5
    weights[2, :, -1] = 1.5

    # Form the data misfit independently at every step. W multiplies the
    # residual, so the cotangent has two factors of W.
    def loss(data):
        residual = data - observed.astype(np.float64)
        return 0.5 * np.sum((weights * residual)**2)

    threads = 2 if execution == "openmp" else 1
    base = solver.predict_mass(m, threads=threads).astype(np.float64)
    phi = loss(base)
    result = solver.loss_gradient(m, observed, weights, threads=threads)
    np.testing.assert_allclose(result["loss"], phi, atol=0, rtol=2e-6 if dtype == np.float32 else 2e-13)
    gradient = result["gradient"].astype(np.float64)

    rng = np.random.default_rng(2048)
    w = rng.standard_normal(observed.shape).astype(dtype)
    transpose = solver.vjp(m, w, threads=threads).astype(np.float64)
    directions = {"smooth": np.cos(x)*np.cos(z), "random": rng.uniform(-1., 1., m.shape)}
    powers = [*range(2, 15), 16, 18, 20, 22, 24, 26, 30, 36, 42, 48, 52, 55]
    for label, pattern in directions.items():
        v = (pattern * m).astype(dtype)
        tangent = solver.jvp(m, v, threads=threads).astype(np.float64)
        a, b = np.sum(w * tangent), np.sum(transpose * v)
        dot_error = abs(a-b) / max(abs(a), abs(b))
        derivative = np.sum(gradient * v)
        if not np.isfinite(dot_error) or derivative == 0:
            raise RuntimeError("Degenerate direction")
        for power in powers:
            h = 2.0**(-power)
            plus = solver.predict_mass(m + h*v, threads=threads).astype(np.float64)
            minus = solver.predict_mass(m - h*v, threads=threads).astype(np.float64)
            linear = np.linalg.norm(plus - base - h*tangent)
            taylor = abs(loss(plus) - phi - h*derivative)
            j_error = np.linalg.norm((plus-minus)/(2*h) - tangent) / np.linalg.norm(tangent)
            d_error = abs((loss(plus)-loss(minus))/(2*h) - derivative) / abs(derivative)
            yield dict(execution=execution, dtype=dtype.__name__, direction=label, power=power,
                       changed_nodes=np.count_nonzero(m + h*v != m), dot_error=dot_error,
                       loss=phi, derivative=derivative, linear=linear, taylor=taylor,
                       central_jvp_error=j_error, central_gradient_error=d_error)


def verify(rows):
    """Check a fixed range before tiny steps are dominated by cancellation."""
    single = rows[0]["dtype"] == "float32"
    if not rows[0]["dot_error"] < (5e-5 if single else 1e-11):
        raise AssertionError("Adjoint dot product failed")
    for field in ("linear", "taylor"):
        errors = [r[field] for r in rows if 5 <= r["power"] <= 8]
        orders = -np.diff(np.log2(errors))
        if not np.all((1.8 < orders) & (orders < 2.2)):
            raise AssertionError(f"Unexpected {field} orders {orders}")
    for field in ("central_jvp_error", "central_gradient_error"):
        errors = np.array([r[field] for r in rows])
        if not np.isfinite(errors).all() or errors.min() > (2e-3 if single else 3e-8):
            raise AssertionError(f"{field} fails to converge")
        if rows[-1]["changed_nodes"] or errors[-1] != 1:
            raise AssertionError("Smallest step should round to zero")


def main():
    import wavesleuth_native as native

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution", choices=("native", "openmp", "cuda"), default="native")
    args = parser.parse_args()
    writer = None
    for dtype, constructor in ((np.float32, native.Forward32), (np.float64, native.Forward64)):
        samples = measure(constructor, dtype, args.execution)
        for _, group in groupby(samples, lambda row: row["direction"]):
            rows = list(group)
            verify(rows)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
