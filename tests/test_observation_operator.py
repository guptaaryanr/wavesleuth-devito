"""Test masked, profiled and joint normal solves against rectangular least squares."""

import numpy as np
import pytest

pytestmark = pytest.mark.native

SURVEY = dict(
    shape=(6, 7), extent=(1., 1.2), dt=.04, nt=25, frequency=5.,
    sources=((.25, .32), (.71, .48)), receivers=((.5, .52), (.65, .3), (.8, .8)),
    shot_mode="sequential", space_order=4, boundary="sponge", sponge_width=1, sponge_strength=4.,
)


def explicit_system(native, m, active):
    """Build independent finite-difference columns using only the speed API."""
    solver = native.Forward64(**SURVEY)
    p = np.eye(m.size)[:, active.ravel()].reshape(*m.shape, -1)
    g = np.vstack([np.diff(p, axis=i).reshape(-1, p.shape[-1]) / .2 for i in (0, 1)])
    jac = []
    for col in np.moveaxis(p, -1, 0):
        h = 1.e-6
        plus = solver.propagate((m+h*col)**-.5)[0]
        minus = solver.propagate((m-h*col)**-.5)[0]
        jac.append((plus-minus).ravel() / (2*h))
    return np.column_stack(jac), g


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("execution", ["native", "openmp", "cuda"])
@pytest.mark.parametrize("ridge", [0., 4.e-5], ids=["projection", "joint"])
def test_schur_complement_and_covariance_action(native, dtype, execution, ridge):
    if execution not in native.forward_backends or execution == "cuda" and not native.cuda_status()["available"]:
        pytest.skip(f"{execution} unavailable")
    single = dtype == np.float32
    solver = (native.Forward32 if single else native.Forward64)(execution=execution, **SURVEY)
    rng = np.random.default_rng(73)
    m = rng.uniform(.38, .42, SURVEY["shape"]).astype(dtype)
    active = np.zeros_like(m, bool)
    active[1:-1, 2:-2] = True
    active[2, 3] = False
    full, g = explicit_system(native, m.astype(float), active)
    observed = rng.random((2, 25, 3)) > .2
    observed[1, :, 0] = False
    j = full[observed.ravel()]
    n = j.shape[1]
    # Deliberately non-identifiable. Two physical modes can be fitted as
    # nuisance changes, and the third nuisance column is redundant.
    b = np.column_stack([j[:, 1], j[:, 4], j[:, 1] - 2*j[:, 4]])
    d = rng.normal(scale=.001, size=observed.shape).astype(dtype)
    u, s, _ = np.linalg.svd(b, full_matrices=False)
    assert np.linalg.matrix_rank(b) == 2
    rows = np.zeros((2, *observed.shape), dtype=dtype)
    rows[:, observed] = u[:, :2].T
    attenuation = (s[:2]**2 / (s[:2]**2 + ridge)).astype(dtype)

    # Reference keeps the original three nuisance columns, solves jointly
    # and never constructs a trace projector. For zero ridge the SVD leaves
    # only nuisance coefficients ambiguous. The model block is unique.
    lam, mu = 1.e-7, 2.e-6
    prior = np.vstack((np.sqrt(lam)*g, np.sqrt(mu)*np.eye(n)))
    design = np.block([
        [j, b],
        [prior, np.zeros((len(prior), 3))],
        [np.zeros((3, n)), np.sqrt(ridge)*np.eye(3)],
    ])
    target = np.pad(d[observed].astype(float), (0, len(design)-len(j)))
    inverse = np.linalg.pinv(design)[:n]
    covariance = inverse @ inverse.T
    settings = dict(smoothness=lam, magnitude=mu, active=active, observed=observed,
                    nuisance=rows, attenuation=attenuation, threads=2 if execution == "openmp" else 1)
    solve = dict(max_iterations=60, rtol=2.e-6 if single else 1.e-11, preconditioner="ssor")
    v = rng.standard_normal(m.shape).astype(dtype)
    product = solver.normal(m, v, **settings)
    fit = solver.solve_change(m, d, **settings, **solve)
    probe = solver.solve_normal(m, rhs=v, **settings, **solve)
    assert fit["status"] == probe["status"] == "converged"
    for result, extra in ((fit, 1), (probe, 0)):
        assert result["stats"]["jvp_calls"] == result["stats"]["vjp_calls"] == result["applications"] + extra
    assert all(not x[~active].any() for x in (product, probe["x"], fit["delta_mass"]))

    def relative(x, ref):
        return np.linalg.norm(x-ref) / np.linalg.norm(ref)

    errors = [
        relative(product[active], np.linalg.solve(covariance, v[active])),
        relative(probe["x"][active], covariance @ v[active]),
        relative(fit["delta_mass"][active], inverse @ target),
        relative(fit["predicted"].ravel(), full @ (inverse @ target)),
    ]
    print(dtype.__name__, execution, ridge, *errors)
    assert max(errors) < (5.e-5 if single else 5.e-8)
    d[~observed] = 1.e15
    repeat = solver.solve_change(m, d, **settings, **solve)
    np.testing.assert_array_equal(fit["delta_mass"], repeat["delta_mass"])


def test_missing_records_and_prior_only_solve(native):
    solver = native.Forward64(**SURVEY)
    m = np.full(SURVEY["shape"], .4)
    opts = dict(smoothness=0., magnitude=.25)
    d = np.ones((2, 25, 3))
    empty = dict(nuisance=np.empty((0, *d.shape)), attenuation=np.empty(0))
    mask = np.zeros_like(d, dtype=bool)
    fit = solver.solve_change(m, d, observed=mask, **opts, **empty)
    assert fit["status"] == "converged" and fit["applications"] == 0
    assert not fit["delta_mass"].any()
    np.testing.assert_array_equal(solver.solve_normal(m, m, observed=mask, **opts)["x"], 4*m)
    np.testing.assert_array_equal(solver.normal(m, m, **empty, **opts), solver.normal(m, m, **opts))
    with pytest.raises(ValueError, match="workspace"):
        solver.solve_normal(m, m, memory_bytes=1, **opts)
    active = np.zeros_like(m, bool)
    active[1] = True
    rhs = np.where(active, 0., 1.)
    probe = solver.solve_normal(m, rhs, active=active, **opts)
    assert probe["status"] == "converged" and not probe["x"].any()
    assert probe["stats"]["vjp_calls"] == probe["stats"]["jvp_calls"] == 0
    # Model validation must run even when no iterations are needed.
    with pytest.raises(ValueError):
        solver.solve_normal(-m, rhs, active=active, **opts)


def test_invalid_observation_metric(native):
    solver = native.Forward64(**SURVEY)
    m = np.full(SURVEY["shape"], .4)
    d = np.ones((2, 25, 3))
    rows = np.zeros((2, *d.shape))
    rows[0, 0, 3, 1] = rows[1, 0, 4, 1] = 1
    mask = d.astype(bool)
    a = np.array([1., .25])
    opts = dict(smoothness=0., magnitude=.25, observed=mask, nuisance=rows, attenuation=a)
    unaligned = np.ndarray(a.shape, buffer=bytearray(a.nbytes+1), offset=1)
    unaligned[:] = a
    for bad in (dict(nuisance=None), dict(attenuation=None), dict(observed=d), dict(observed=mask[0]),
                dict(observed=mask[:, ::-1]), dict(observed=~mask), dict(nuisance=rows[0]),
                dict(nuisance=rows[::-1]), dict(nuisance=rows[:, :, :, :2].copy()),
                dict(nuisance=rows.astype(np.float32)), dict(nuisance=rows[[0, 0]]), dict(nuisance=.9*rows),
                dict(nuisance=rows*np.nan), dict(attenuation=a[:1]), dict(attenuation=a[:, None]),
                dict(attenuation=unaligned), dict(attenuation=np.array([-1., 0.])),
                dict(attenuation=np.array([0., np.inf])), dict(attenuation=a*1.1)):
        with pytest.raises((ValueError, TypeError)):
            solver.normal(m, m, **(opts | bad))
    with pytest.raises(ValueError):
        solver.solve_change(m, d*np.nan, **opts)
    with pytest.raises(ValueError):
        solver.solve_normal(m, m*np.inf, **opts)
