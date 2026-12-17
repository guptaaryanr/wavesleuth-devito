"""Compare the matrix-free model derivatives with an independent dense wave equation."""

import numpy as np
import pytest

pytestmark = pytest.mark.native

# The first source straddles a wall, the next two coincide, the last is on
# the far corner. Coincident receivers must add in the transpose operation.
SURVEY = dict(
    shape=(6, 7), extent=(0.75, 1.125), dt=0.0275, nt=37, frequency=5.0,
    sources=((0.026, 0.284), (0.529, 0.777), (0.529, 0.777), (0.75, 1.125)),
    receivers=((0.026, 0.284), (0.283, 0.426), (0.75, 1.125), (0.38, 0.99), (0.38, 0.99)),
    sponge_width=2, sponge_strength=6.0,
)


def dense_jacobian(cfg, mass):
    """Complex-step all 42 columns of a tiny, separately discretised forward map."""
    nx, nz = mass.shape
    lx, lz = cfg["extent"]
    k, nt = cfg["dt"], cfg["nt"]
    wall = cfg["boundary"] == "dirichlet"

    def axis(nodes, length):
        n = nodes - 2 if wall else nodes
        stiffness = 2 * np.eye(n) - np.eye(n, k=-1) - np.eye(n, k=1)
        if cfg["space_order"] == 4:
            fourth = stiffness @ stiffness
            if not wall:
                # Squaring the truncated operator loses two exterior paths.
                fourth[0, 0] += 1
                fourth[-1, -1] += 1
            stiffness += fourth / 12
        lap = -stiffness * ((nodes - 1) / length)**2
        return np.pad(lap, 1) if wall else lap

    lap = np.kron(axis(nx, lx), np.eye(nz)) + np.kron(np.eye(nx), axis(nz, lz))
    i, j = np.indices((nx, nz))
    distance = np.minimum(np.minimum(i, nx-1-i), np.minimum(j, nz-1-j)).ravel()
    damping = np.zeros(mass.size)
    if cfg["boundary"] == "sponge":
        damping = cfg["sponge_strength"] * np.maximum(1 - distance / cfg["sponge_width"], 0)**2

    def hat(x, z):
        a = np.maximum(0, 1 - abs(i - x * (nx - 1) / lx))
        b = np.maximum(0, 1 - abs(j - z * (nz - 1) / lz))
        return (a * b).ravel()

    loads = np.array([hat(*p) for p in cfg["sources"]])
    if cfg["shot_mode"] == "simultaneous":
        loads = loads.sum(axis=0, keepdims=True)
    sampling = np.array([hat(*p) for p in cfg["receivers"]])
    arg = np.pi * (cfg["frequency"] * k * np.arange(nt) - 1.5)
    signal = k**2 * (1 - 2*arg**2) * np.exp(-arg**2)

    # Each column uses its own imaginary perturbation. No tangent or
    # reverse-time equation is needed to extract these derivatives.
    h = 1e-24
    m = mass.astype(np.float64).reshape(-1, 1) + 1j * h * np.eye(mass.size)
    b = m + k * damping[:, None]
    data = np.zeros((len(loads), nt, len(sampling), mass.size), dtype=complex)
    for shot, load in enumerate(loads):
        old = np.zeros_like(m)
        current = np.zeros_like(m)
        for n in range(1, nt-1):
            rhs = (m + b) * current - m * old + k**2 * (lap @ current)
            new = rhs / b + signal[n] * load[:, None] / m
            if wall:
                new[distance == 0] = 0
            data[shot, n] = sampling @ new
            old, current = current, new
    return data[..., 0].real, data.imag.reshape(-1, mass.size) / h


def medium(dtype):
    i, j = np.indices(SURVEY["shape"])
    velocity = (1.53 + 0.03*i + 0.18*(j >= 3) + 0.04*np.sin(i+j)).astype(dtype)
    return velocity, 1 / (velocity * velocity)


def relative_error(x, y):
    delta = np.linalg.norm(x.astype(np.float64) - y.astype(np.float64))
    scale = np.linalg.norm(y.astype(np.float64))
    assert scale > 0
    return delta / scale


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("boundary", ["none", "sponge", "dirichlet"])
@pytest.mark.parametrize("order,mode", [(2, "simultaneous"), (4, "sequential")])
def test_dense_jacobian(native, dtype, boundary, order, mode):
    cfg = dict(SURVEY, boundary=boundary, space_order=order, shot_mode=mode)
    solver = (native.Forward32 if dtype == np.float32 else native.Forward64)(**cfg)
    speed, m = medium(dtype)
    expected, jacobian = dense_jacobian(cfg, m)
    prediction = solver.predict_mass(m)
    np.testing.assert_array_equal(prediction, solver.propagate(speed)[0])
    assert prediction.dtype == dtype and prediction.shape == expected.shape
    assert not np.any(prediction[:, [0, -1]])

    basis = np.eye(m.size, dtype=dtype).reshape(m.size, *m.shape)
    tangents = np.column_stack([solver.jvp(m, v).ravel() for v in basis])
    assert tangents.dtype == dtype
    rng = np.random.default_rng(617)
    w = rng.normal(size=prediction.shape).astype(dtype)
    adjoint = solver.vjp(m, w)
    assert adjoint.dtype == dtype and adjoint.shape == m.shape
    if boundary == "dirichlet":
        wall = np.ones(m.shape, bool)
        wall[1:-1, 1:-1] = False
        assert not np.any(adjoint[wall]) and not np.any(tangents[:, wall.ravel()])

    # The observed residual can be nonzero at both constant endpoint rows.
    observed = (0.7 * prediction + 0.001 * w).astype(dtype)
    weights = rng.uniform(0.2, 1.8, size=prediction.shape).astype(dtype)
    weights[:, 4:12, 0] = 0
    out = solver.loss_gradient(m, observed, weights)
    np.testing.assert_array_equal(out["traces"], prediction)
    np.testing.assert_array_equal(out["residual"], prediction - observed)
    residual = expected - observed
    loss = 0.5 * np.sum((weights * residual)**2)
    gradient = jacobian.T @ (weights.astype(float)**2 * residual).ravel()
    errors = [
        relative_error(prediction, expected),
        relative_error(tangents, jacobian),
        relative_error(adjoint.ravel(), jacobian.T @ w.ravel()),
        abs(out["loss"] - loss) / loss,
        relative_error(out["gradient"].ravel(), gradient),
    ]
    print(dtype.__name__, order, boundary, *(f"{x:.6g}" for x in errors))
    assert np.all(np.array(errors) < (5e-5 if dtype == np.float32 else 1e-12))


@pytest.mark.parametrize("boundary", ["none", "sponge", "dirichlet"])
def test_single_update_injection_and_endpoint_rows(native, boundary):
    # Only the kick contributes to the first and last valid recording in
    # this three-row trace. A sponge must not enter its mass denominator.
    nodes = ((0., 0.), (0.5, 0.5))
    solver = native.Forward64(shape=(5, 5), extent=(1., 1.), dt=0.05, nt=3, frequency=30,
                              sources=nodes, receivers=nodes, space_order=4, boundary=boundary,
                              sponge_width=1, sponge_strength=15.)
    m = np.full((5, 5), 0.4)
    expected = np.zeros((1, 3, 2))
    expected[0, 1] = -0.05**2 / 0.4**2
    if boundary == "dirichlet":
        expected[0, 1, 0] = 0
    tangent = solver.jvp(m, np.ones_like(m))
    np.testing.assert_allclose(tangent, expected, rtol=1e-14, atol=0)
    w = np.full_like(tangent, 1e9)
    w[0, 1] = (3., -2.)
    grad = np.zeros_like(m)
    grad[0, 0], grad[2, 2] = expected[0, 1] * w[0, 1]
    np.testing.assert_allclose(solver.vjp(m, w), grad, rtol=1e-14, atol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("boundary", ["none", "sponge", "dirichlet"])
def test_projected_dot_product_and_central_differences(native, dtype, boundary):
    cfg = dict(SURVEY, boundary=boundary, space_order=4, shot_mode="sequential")
    solver = (native.Forward32 if dtype == np.float32 else native.Forward64)(**cfg)
    speed, m = medium(dtype)
    observed = solver.propagate(speed * dtype(1.05))[0]
    rng = np.random.default_rng(841)
    w = rng.standard_normal(observed.shape).astype(dtype)
    active = rng.random(m.shape) < 0.6
    transpose = solver.vjp(m, w, active=active)
    result = solver.loss_gradient(m, observed, active=active)
    gradient = result["gradient"]
    assert not np.any(transpose[~active]) and not np.any(gradient[~active])
    np.testing.assert_array_equal(result["traces"], solver.predict_mass(m))
    np.testing.assert_allclose(result["loss"], 0.5 * np.sum(result["residual"].astype(float)**2),
                               rtol=5e-13, atol=0)

    def pairing(a, b):
        return np.sum(a.astype(float) * b.astype(float))

    def loss(trace):
        return 0.5 * np.sum((trace - observed)**2)

    single = dtype == np.float32
    h = 2.**(-8 if single else -18)
    fd_limit = 2e-3 if single else 2e-8
    for _ in range(3):
        v = (rng.uniform(-1, 1, m.shape) * m * active).astype(dtype)
        tangent = solver.jvp(m, v)
        lhs, rhs = pairing(tangent, w), pairing(v, transpose)
        scale = np.linalg.norm(w) * np.linalg.norm(tangent) + np.linalg.norm(v) * np.linalg.norm(transpose)
        assert abs(lhs-rhs) < (2e-6 if single else 2e-13) * scale

        plus = solver.predict_mass(m + h*v).astype(float)
        minus = solver.predict_mass(m - h*v).astype(float)
        assert relative_error((plus-minus) / (2*h), tangent) < fd_limit
        slope = (loss(plus) - loss(minus)) / (2*h)
        assert abs(slope - pairing(v, gradient)) < fd_limit * np.linalg.norm(v) * np.linalg.norm(gradient)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_linearisation_and_taylor_order(native, dtype):
    cfg = dict(SURVEY, boundary="sponge", space_order=4, shot_mode="sequential")
    solver = (native.Forward32 if dtype == np.float32 else native.Forward64)(**cfg)
    _, m = medium(dtype)
    observed = solver.predict_mass(m * dtype(1.01))
    result = solver.loss_gradient(m, observed)
    rng = np.random.default_rng(3924)
    for v in (m, (m * rng.uniform(-1, 1, m.shape)).astype(dtype)):
        tangent = solver.jvp(m, v).astype(float)
        slope = np.sum(result["gradient"].astype(float) * v)
        errors = []
        for h in (1/32, 1/64, 1/128, 1/256):
            plus = solver.predict_mass(m + h*v).astype(float)
            phi = 0.5 * np.sum((plus - observed)**2)
            errors.append([np.linalg.norm(plus - result["traces"] - h*tangent),
                           abs(phi - result["loss"] - h*slope)])
        rates = -np.diff(np.log2(errors), axis=0)
        assert np.all((1.8 < rates) & (rates < 2.2)), rates


def test_sequential_gradient_is_sum_of_independent_shots(native):
    cfg = dict(SURVEY, boundary="sponge", space_order=2, shot_mode="sequential")
    solver = native.Forward64(**cfg)
    speed, m = medium(np.float64)
    data = solver.propagate(speed * 0.91)[0]
    total = solver.loss_gradient(m, data)
    parts = []
    for shot, source in enumerate(cfg["sources"]):
        one = native.Forward64(**(cfg | {"sources": [source]}))
        parts.append(one.loss_gradient(m, data[shot:shot+1]))
    assert total["loss"] == pytest.approx(sum(p["loss"] for p in parts), rel=1e-13, abs=0)
    assert relative_error(total["gradient"], sum(p["gradient"] for p in parts)) < 5e-13


@pytest.mark.parametrize("execution", ["openmp", "cuda"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("boundary", ["none", "dirichlet", "sponge"])
@pytest.mark.parametrize("order,mode", [(2, "simultaneous"), (4, "sequential")])
def test_accelerated_derivatives(native, execution, dtype, boundary, order, mode):
    if execution not in native.forward_backends or execution == "cuda" and not native.cuda_status()["available"]:
        pytest.skip(f"{execution} unavailable")
    cfg = dict(SURVEY, boundary=boundary, space_order=order, shot_mode=mode)
    solver = (native.Forward32 if dtype == np.float32 else native.Forward64)(execution=execution, **cfg)
    _, m = medium(dtype)
    traces, jacobian = dense_jacobian(cfg, m)
    rng = np.random.default_rng(98)
    w = rng.normal(size=traces.shape).astype(dtype)
    active = rng.random(m.shape) < 0.65
    v = (active * rng.normal(size=m.shape)).astype(dtype)
    weights = rng.uniform(0.1, 1.9, size=traces.shape).astype(dtype)
    data = (traces + 0.001 * w).astype(dtype)
    threads = 2 if execution == "openmp" else 1
    limit = 5e-5 if dtype == np.float32 else 1e-12
    tangent = solver.jvp(m, v, threads=threads)
    assert relative_error(tangent.ravel(), jacobian @ v.ravel()) < limit
    assert relative_error(solver.predict_mass(m, threads=threads), traces) < limit
    residual = traces - data
    adjoint = jacobian.T @ w.ravel()
    gradient = jacobian.T @ (weights.astype(float)**2 * residual).ravel()
    options = ["full"] if execution == "cuda" else ["full", "selective", "checkpoint", "recompute"]
    for storage in options:
        kwargs = dict(storage=storage, threads=threads, active=active)
        jt = solver.vjp(m, w, **kwargs)
        assert relative_error(jt, adjoint.reshape(m.shape) * active) < limit
        assert not np.any(jt[~active])
        result = solver.loss_gradient(m, data, weights, **kwargs)
        assert relative_error(result["traces"], traces) < limit
        assert relative_error(result["gradient"], gradient.reshape(m.shape) * active) < limit
        assert not np.any(result["gradient"][~active])
        assert result["loss"] == pytest.approx(0.5 * np.sum((weights * residual)**2), rel=limit, abs=0)


def test_derivative_inputs_rejected_before_reuse(native):
    solver = native.Forward64(**SURVEY, boundary="sponge", space_order=4)
    speed, m = medium(np.float64)
    observations = solver.propagate(speed)[0]
    active = np.ones(m.shape, bool)
    rejects = (ValueError, TypeError, OverflowError)
    for invalid in (m.astype(np.float32), m[:-1], m[:, ::-1], np.full_like(m, np.nan),
                    np.zeros_like(m), np.full_like(m, -1.), np.full_like(m, 1e-5)):
        with pytest.raises(rejects):
            solver.predict_mass(invalid)
    for invalid in (m.astype(np.float32), m[:-1], m[:, ::-1], np.full_like(m, np.inf)):
        with pytest.raises(rejects):
            solver.jvp(m, invalid)
    for invalid in (observations.astype(np.float32), observations[0], observations[:, ::-1],
                    np.full_like(observations, np.nan)):
        with pytest.raises(rejects):
            solver.loss_gradient(m, invalid)
        with pytest.raises(rejects):
            solver.loss_gradient(m, observations, invalid)
        with pytest.raises(rejects):
            solver.vjp(m, invalid)
    with pytest.raises(rejects):
        solver.loss_gradient(m, observations, -np.ones_like(observations))
    for invalid in (active.astype(np.uint8), active[:-1], active[:, ::-1]):
        with pytest.raises(rejects):
            solver.vjp(m, observations, active=invalid)
    with pytest.raises(rejects):
        solver.vjp(m, observations, storage="sparse")
    with pytest.raises(rejects):
        solver.loss_gradient(m, observations, threads=0)
    with pytest.raises(rejects):
        solver.vjp(m, observations, memory_bytes=1)
    np.testing.assert_array_equal(solver.predict_mass(m), observations)


def test_derivative_results_own_storage(native):
    solver = native.Forward64(**SURVEY, boundary="none", space_order=4)
    speed, m = medium(np.float64)
    observations = solver.propagate(speed * 0.9)[0]
    observations.flags.writeable = m.flags.writeable = False
    result = solver.loss_gradient(m, observations)
    arrays = [result["traces"], result["gradient"], result["residual"], solver.jvp(m, m),
              solver.vjp(m, observations)]
    saved = [a.copy() for a in arrays]
    solver.loss_gradient(m * 0.95, observations)
    del solver, result
    for a, copy in zip(arrays, saved):
        assert a.flags.c_contiguous and a.flags.writeable
        assert not np.shares_memory(a, m) and not np.shares_memory(a, observations)
        np.testing.assert_array_equal(a, copy)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("execution", ["native", "openmp", "cuda"])
def test_regularised_product_and_solutions_against_augmented_matrix(native, dtype, execution):
    """Check masking before and after the product, including fixed neighbours."""
    if execution not in native.forward_backends or execution == "cuda" and not native.cuda_status()["available"]:
        pytest.skip(f"{execution} unavailable")
    cfg = dict(SURVEY, boundary="sponge", space_order=4, shot_mode="sequential")
    single = dtype == np.float32
    solver = (native.Forward32 if single else native.Forward64)(**cfg, execution=execution)
    _, m = medium(dtype)
    traces, j = dense_jacobian(cfg, m)
    rng = np.random.default_rng(109)
    d = rng.uniform(.2, 2, m.shape).astype(dtype)
    d[3] = 0
    mask = rng.uniform(size=m.shape) < .65
    v = rng.standard_normal(m.shape).astype(dtype)
    delta = (.001*rng.standard_normal(traces.shape)).astype(dtype)
    lam, mu = 2e-6, .0001
    # Use tensor differences and independent face weights on the full
    # grid. Restrict columns only after the boundary rows are in place.
    nx, nz = m.shape
    gx = np.kron(np.diff(np.eye(nx), axis=0), np.eye(nz)) / (.75/(nx-1))
    gz = np.kron(np.eye(nx), np.diff(np.eye(nz), axis=0)) / (1.125/(nz-1))

    def root(a, b):
        a, b = a.astype(float), b.astype(float)
        return np.sqrt(2*lam*a*b / np.where(a+b == 0, 1, a+b)).reshape(-1, 1)

    design = np.vstack((j, gx * root(d[:-1], d[1:]), gz * root(d[:, :-1], d[:, 1:]),
                        np.sqrt(mu)*np.eye(m.size)))[:, mask.ravel()]
    target = np.pad(delta.ravel().astype(float), (0, len(design)-delta.size))
    reference = np.linalg.lstsq(design, target, rcond=None)[0]
    options = dict(smoothness=lam, magnitude=mu, active=mask, diffusivity=d,
                   threads=2 if execution == "openmp" else 1)
    product = solver.normal(m, v, **options)
    assert not np.any(product[~mask])
    assert relative_error(product[mask], design.T @ (design @ v[mask])) < (1e-5 if single else 1e-12)
    for preconditioner in ("none", "jacobi", "ssor"):
        tol = 2e-6 if single else 1e-11
        result = solver.solve_change(m, delta, **options, preconditioner=preconditioner,
                                     max_iterations=100, rtol=tol)
        x = result["delta_mass"]
        assert result["status"] == "converged" and not np.any(x[~mask])
        assert relative_error(x[mask], reference) < (2e-4 if single else 2e-9)
        assert relative_error(result["predicted"].ravel(), j @ x.ravel()) < (2e-5 if single else 1e-12)
        assert result["true_residual"] <= tol*result["residuals"][0]
        explicit = design.T @ (target - design @ x[mask])
        assert np.linalg.norm(explicit) <= (1.e-4 if single else 2.e-11)*result["residuals"][0]
        print(dtype.__name__, execution, preconditioner, np.linalg.cond(design),
              relative_error(x[mask], reference), relative_error(product[mask], design.T @ (design @ v[mask])))


def test_normal_rejects_overflow_of_finite_terms(native):
    solver = native.Forward64(shape=(5, 5), extent=(4e40, 4e40), dt=.25, nt=3, space_order=2,
                              frequency=6., sources=[(0., 0.)], receivers=[(0., 0.)])
    m = np.full((5, 5), 1.e-76)
    with pytest.raises(OverflowError):
        solver.normal(m, np.ones_like(m), smoothness=0., magnitude=np.finfo(float).max)
