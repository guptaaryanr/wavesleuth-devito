"""Control-volume flux, implicit integration and sparse storage checks."""

import numpy as np
import pytest

pytestmark = pytest.mark.native


def face_gradient(d, dx, dz):
    """Explicit weighted incidence matrix, using resistances in series."""
    index = np.arange(d.size).reshape(d.shape)
    rows = []
    for axis, h in enumerate((dx, dz)):
        for a, b in zip(np.moveaxis(index, axis, 0), np.moveaxis(index, axis, 0)[1:]):
            for i, j in zip(a, b, strict=True):
                if min(d.flat[i], d.flat[j]) > 0:
                    resistance = .5 / float(d.flat[i]) + .5 / float(d.flat[j])
                    row = np.zeros(d.size)
                    row[i], row[j] = -1., 1.
                    rows.append(row / (h*np.sqrt(resistance)))
    return np.array(rows).reshape(-1, d.size)


def test_interface_flux_and_impermeable_barrier(native):
    d = np.array([[1., 4., 0., 2.]])
    op = native.Diffusion64(d, .25, 2.)
    # Half-cell resistances 1 and 1/4, face current 2/1.25 per unit area.
    x = np.array([[2., 0., 12., 3.]])
    np.testing.assert_allclose(op.apply(x), [[.8, -.8, 0., 0.]])
    np.testing.assert_allclose(op.solve(x, 1., rtol=1e-13)["x"], [[14/9, 4/9, 12., 3.]])
    np.testing.assert_array_equal(op.apply(np.ones_like(x)), 0.)
    np.testing.assert_array_equal(op.assemble(shift=1., scale=0.).apply(x), x)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(5, 7), (1, 8), (9, 1), (1, 1)])
def test_assembled_stencil_and_implicit_step(native, dtype, shape):
    rng = np.random.default_rng(91)
    d = rng.uniform(.2, 1.7, shape).astype(dtype)
    d[0, 0] = 0
    rhs = rng.normal(size=shape).astype(dtype)
    gradient = face_gradient(d, .375, .625)
    matrix = gradient.T @ gradient
    tau = .25
    implicit = np.eye(d.size) + tau*matrix
    single = dtype == np.float32
    op = (native.Diffusion32 if single else native.Diffusion64)(d, .375, .625)
    d.fill(0.)  # The operator owns its face weights.
    tol = 3e-6 if single else 2e-13
    lap = op.apply(rhs)
    np.testing.assert_allclose(lap.ravel(), matrix @ rhs.ravel(), rtol=tol, atol=tol)
    assert abs(lap.sum(dtype=float)) <= tol*max(1, np.linalg.norm(lap))
    sparse = op.assemble(shift=1., scale=tau)
    values, columns, offsets = sparse.csr()
    assembled = np.zeros_like(implicit)
    for i, (a, b) in enumerate(zip(offsets, offsets[1:])):
        assert np.all(columns[a:b][1:] > columns[a:b][:-1])
        assembled[i, columns[a:b]] = values[a:b]
    np.testing.assert_allclose(assembled, implicit, atol=tol, rtol=tol)
    np.testing.assert_array_equal(assembled, assembled.T)
    np.testing.assert_allclose(sparse.apply(rhs), op.apply(rhs, shift=1., scale=tau), rtol=tol, atol=tol)
    result = op.solve(rhs, tau, rtol=tol)
    assert result["status"] == "converged" and result["true_residual"] <= tol*np.linalg.norm(rhs)
    y = result["x"].ravel()
    np.testing.assert_allclose(y, np.linalg.solve(implicit, rhs.ravel()), rtol=5*tol, atol=5*tol)
    assert np.linalg.norm(y) <= np.linalg.norm(rhs)*(1+tol)
    assert abs(y.mean()-rhs.mean()) < 5*tol


def test_neumann_cosine_second_order_in_space_and_backward_euler_in_time(native):
    spatial = []
    for n in (12, 24, 48, 96):
        mode = np.cos(np.pi*(np.arange(n)+.5)/n)[:, None]
        op = native.Diffusion64(np.ones_like(mode), 1/n, .5)
        spatial.append(np.linalg.norm(op.apply(mode)-np.pi**2*mode) / np.linalg.norm(mode))
    np.testing.assert_allclose(-np.diff(np.log2(spatial)), 2, atol=.005)
    eigenvalue = (2*n*np.sin(np.pi/(2*n)))**2
    errors = []
    for steps in (8, 16, 32, 64):
        u = mode.copy()
        for _ in range(steps):
            r = op.solve(u, .1/steps, max_iterations=200, rtol=1e-12)
            assert r["status"] == "converged"
            u = r["x"]
        errors.append(np.linalg.norm(u - np.exp(-.1*eigenvalue)*mode) / np.linalg.norm(mode))
    np.testing.assert_allclose(-np.diff(np.log2(errors)), 1, atol=.08)
    print("Neumann errors", spatial, errors)


def test_parallel_fluxes_and_convergence(native):
    if "openmp" not in native.forward_backends:
        pytest.skip("OpenMP unavailable")
    rng = np.random.default_rng(9)
    d = rng.uniform(.2, 1.7, (97, 101))
    x = rng.normal(size=d.shape)
    op = native.Diffusion64(d, 1., 1.)
    for apply in (op.apply, op.assemble().apply):
        np.testing.assert_array_equal(apply(x, threads=3), apply(x))
    parallel = op.solve(x, .7, execution="openmp", threads=3)
    assert parallel["status"] == "converged"
    np.testing.assert_array_equal(parallel["x"], op.solve(x, .7)["x"])


@pytest.mark.parametrize("dtype,weight,load", [(np.float32, 1.e-34, 1.e-13), (np.float64, 1.e306, 1.e3)])
def test_reciprocal_face_and_step_scales(native, dtype, weight, load):
    # Raw weight times difference would underflow or overflow in these
    # two cases, but tau*weight is one and the condition number is three.
    b = np.array([[load], [-load]], dtype=dtype)
    tau = 1/weight
    op = (native.Diffusion32 if dtype == np.float32 else native.Diffusion64)(np.full_like(b, weight), 1., 1.)
    np.testing.assert_allclose(op.apply(b, shift=1., scale=tau), 3*b, rtol=1e-6)
    np.testing.assert_allclose(op.assemble(shift=1., scale=tau).apply(b), 3*b, rtol=1e-6)
    modes = ["native"]
    if "cuda" in native.forward_backends and native.cuda_status()["available"]:
        modes.append("cuda")
    for mode in modes:
        fit = op.solve(b, tau, execution=mode)
        assert fit["status"] == "converged"
        np.testing.assert_allclose(fit["x"], b/3, rtol=1e-6)


def test_zero_smoothing_excludes_large_faces_from_ssor(native):
    solver = native.Forward64(shape=(5, 5), extent=(4., 4.), dt=.25, nt=3, space_order=2,
                              frequency=6., sources=[(2., 2.)], receivers=[(2., 2.)])
    mass = np.full((5, 5), .5)
    data = np.array([[[1.], [1000.], [1.]]])
    options = dict(smoothness=0., magnitude=1., diffusivity=np.full_like(mass, 1.e306))
    cg = solver.solve_change(mass, data, **options)
    fit = solver.solve_change(mass, data, preconditioner="ssor", **options)
    assert cg["status"] == fit["status"] == "converged"
    np.testing.assert_array_equal(fit["delta_mass"], cg["delta_mass"])


def test_invalid_diffusion_inputs(native):
    d = np.ones((4, 5))
    for bad in (-d, d * np.nan, d[::2], d.T, d[:0]):
        with pytest.raises(ValueError):
            native.Diffusion64(bad, 1., 1.)
    with pytest.raises(ValueError):
        native.Diffusion64(d, 0., 1.)
    op = native.Diffusion64(d, 1., 1.)
    for options in (dict(tau=-.1), dict(tau=.1, rtol=-1.), dict(tau=.1, threads=0)):
        with pytest.raises(ValueError):
            op.solve(d, **options)
    with pytest.raises(ValueError):
        op.assemble(scale=np.inf)
    with pytest.raises(ValueError):
        op.solve(d * np.inf, 1.)
    with pytest.raises(TypeError):
        op.apply(d.astype(np.float32))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cuda_implicit_stopping_uses_explicit_residual(native, dtype):
    if "cuda" not in native.forward_backends or not native.cuda_status()["available"]:
        pytest.skip("CUDA unavailable")
    d = np.full((65, 65), .1, dtype=dtype)
    d[:32] = 1
    b = np.random.default_rng(42).standard_normal(d.shape).astype(dtype)
    op = (native.Diffusion32 if dtype == np.float32 else native.Diffusion64)(d, 1., 1.)
    tol = 1.e-8
    for fused in (False, True):
        fit = op.solve(b, .75, execution="cuda", rtol=tol, fused=fused)
        initial = fit["residuals"][0]
        measured = np.linalg.norm((op.apply(fit["x"], shift=1., scale=.75)-b).astype(float))
        if dtype == np.float32:
            # The recursive norm crosses tolerance, even though b - A x cannot.
            assert min(fit["residuals"]) < tol*initial
            assert fit["status"] in {"iteration_limit", "stagnation"} and fit["restarts"] > 0
            assert min(measured, fit["true_residual"]) > tol*initial
        else:
            assert fit["status"] == "converged" and not fit["restarts"]
            assert max(measured, fit["true_residual"]) <= tol*initial
        assert fit["applications"] == len(fit["residuals"]) + fit["restarts"]
