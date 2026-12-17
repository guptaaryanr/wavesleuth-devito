"""Independent dense controls for conjugacy, stopping and reduction behaviour."""

import math

import numpy as np
import pytest

pytestmark = pytest.mark.native


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("jacobi", [False, True])
def test_spd_iterates_minimise_energy(native, dtype, jacobi):
    rng = np.random.default_rng(18)
    design = rng.standard_normal((32, 13))
    matrix = (design.T @ design + 5 * np.eye(13)).astype(dtype)
    b = rng.standard_normal(13).astype(dtype)
    reference = np.linalg.solve(matrix.astype(float), b)
    single = dtype == np.float32
    tol = 2e-5 if single else 1e-11
    result = native.dense_cg(matrix, b, jacobi=jacobi, rtol=tol, record=True)
    assert result["status"] == "converged"
    steps = len(result["residuals"]) - 1
    assert result["applications"] == steps + 1 + result["restarts"]
    assert result["true_residual"] <= tol * np.linalg.norm(b)
    assert result["x"].dtype == dtype
    np.testing.assert_array_equal(result["x"], result["iterates"][-1])
    gap = result["iterates"] - reference
    energy = np.sum(gap * (gap @ matrix), axis=1)
    assert np.all(np.diff(energy) <= (1e-11 if single else 1e-24))
    assert np.linalg.norm(gap[-1]) <= 5 * tol * np.linalg.norm(reference)
    # Adjacent and non-adjacent search directions in the early subspace.
    p = result["directions"][:5].astype(float)
    gram = p @ matrix @ p.T
    norm = np.sqrt(np.diag(gram))
    np.testing.assert_allclose(gram / np.outer(norm, norm), np.eye(5), atol=2e-5 if single else 1e-12)
    np.testing.assert_allclose(np.linalg.norm(result["residual_vectors"].astype(float), axis=1),
                               result["residuals"][1:], rtol=1e-13, atol=0)


def test_diagonal_preconditioner_removes_scale(native):
    scales = 2.**np.arange(-12, 13)
    matrix, rhs = np.diag(scales), np.ones_like(scales)
    unscaled = native.dense_cg(matrix, rhs, rtol=1e-10, max_iterations=25)
    scaled = native.dense_cg(matrix, rhs, rtol=1e-10, max_iterations=25, jacobi=True)
    assert unscaled["status"] == "iteration_limit"
    assert scaled["status"] == "converged" and len(scaled["residuals"]) == 2
    np.testing.assert_array_equal(scaled["x"], 1 / scales)


def test_rounded_iterate_cannot_claim_recursive_convergence(native):
    matrix = np.array([[6, 1], [1, 1]], dtype=np.float32)
    rhs = np.array([1, 2], dtype=np.float32)
    result = native.dense_cg(matrix, rhs, rtol=1e-13, max_iterations=16, record=True)
    assert result["status"] == "stagnation" and result["restarts"] > 0
    assert result["true_residual"] > 1e-8
    assert min(result["residuals"]) < 1e-13
    np.testing.assert_array_equal(result["iterates"][-1], result["iterates"][-2])


def test_stopping_and_breakdown(native):
    rhs = np.array([1., 0.])
    a = np.array([[1., 0.25], [0.25, 1.]])
    for scale in (1.e-10, 1., 1.e10):
        result = native.dense_cg(a, scale*rhs, rtol=0.25, max_iterations=2)
        assert result["status"] == "converged" and len(result["residuals"]) == 2
    initial = native.dense_cg(a, rhs, atol=1., rtol=0., record=True)
    assert initial["status"] == "converged" and initial["directions"].shape == (0, 2)
    stopped = native.dense_cg(a, rhs, max_iterations=0)
    assert stopped["status"] == "iteration_limit" and stopped["applications"] == 0
    # Positive diagonal alone cannot guarantee positive direction curvature.
    indefinite = np.array([[1., 2.], [2., 1.]])
    for jacobi in [False, True]:
        failed = native.dense_cg(indefinite, rhs, jacobi=jacobi)
        assert failed["status"] == "breakdown"
        np.testing.assert_allclose(failed["true_residual"], np.linalg.norm(rhs-indefinite @ failed["x"]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dot_matches_fsum_and_repeats_over_workers(native, dtype):
    rng = np.random.default_rng(147)
    x, y = rng.uniform(-1, 1, (2, 16391)).astype(dtype)
    exact = math.fsum(x.astype(float)*y)
    values = [native.dot(x, y, threads=n) for n in (1, 2, 4, 1)]
    assert all(x == values[0] for x in values)
    assert values[0] == pytest.approx(exact, rel=5e-13, abs=1e-13)


def test_invalid_system_and_buffers(native):
    matrix = np.eye(3)
    b = np.ones(3)
    for invalid in [matrix[:-1], np.triu(np.ones((3, 3))), np.full((3, 3), np.inf), matrix.astype(np.float32)]:
        with pytest.raises((ValueError, TypeError)):
            native.dense_cg(invalid, b)
    for kwargs in [dict(threads=0), dict(rtol=-1), dict(atol=np.nan), dict(rtol=np.inf)]:
        with pytest.raises(ValueError):
            native.dense_cg(matrix, b, **kwargs)
    with pytest.raises(ValueError):
        native.dense_cg(matrix, b*np.inf)
    with pytest.raises(ValueError):
        native.dense_cg(-matrix, b, jacobi=True)
    misaligned = np.ndarray(3, dtype=np.float64, buffer=bytearray(25), offset=1)
    for invalid in [b[::2], b.reshape(3, 1), b[:-1], misaligned]:
        with pytest.raises((ValueError, TypeError)):
            native.dot(b, invalid)
