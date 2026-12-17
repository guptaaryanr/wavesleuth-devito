"""Conditional sampling errors, spatial response and failure to identify a contrast."""

import numpy as np
import pytest

from wavesleuth_devito.exceptions import ValidationError, WaveSleuthError
from wavesleuth_devito.monitoring.imaging import Imager, prepare
from wavesleuth_devito.monitoring.observations import Pair
from wavesleuth_devito.monitoring.resolution import resolution

pytestmark = pytest.mark.native


def problem(native):
    cfg = dict(shape=(6, 7), extent=(1., 1.5), dt=.04, nt=27, frequency=4., space_order=2,
               sources=[(.1, .4), (.9, 1.35)], receivers=[(.25, .35), (.8, 1.1)],
               shot_mode="sequential", boundary="sponge", sponge_width=1, sponge_strength=4.)
    solver = native.Forward64(**cfg)
    i, j = np.indices(cfg["shape"])
    mass = .45 + .02*np.sin(i+j)
    active = (i > 0) & (i < 5) & (j > 0) & (j < 6)
    contrast = np.zeros_like(mass)
    contrast[2, 3], contrast[3, 4] = 1., -.5
    options = dict(active=active, smoothness=2.e-5, magnitude=1.e-4, rtol=1.e-12)
    return solver, mass, contrast, options


def test_influence_from_independently_differenced_traces(native):
    solver, m, f, options = problem(native)
    active = options["active"]
    shape = solver.predict_mass(m).shape
    observed = np.ones(shape, dtype=bool)
    observed[1, :, 0] = False
    observed[0, 6:12] = False
    samples = int(observed.sum())
    # Central differences use only the nonlinear forward problem.
    eye = np.eye(m.size).reshape(m.size, *m.shape)
    h = 1.e-6
    j = np.column_stack([
        ((solver.predict_mass(m+h*p)-solver.predict_mass(m-h*p))/(2*h))[observed] for p in eye
    ])
    a = j[:, active.ravel()]
    signatures = np.stack([a[:, 4], a[:, 6]], axis=1)
    u = np.linalg.qr(signatures)[0].T
    basis = np.zeros((2, *shape))
    basis[:, observed] = u
    attenuation = np.array([1., .4])
    w = np.eye(samples) - u.T @ np.diag(attenuation) @ u
    gx = np.diff(eye, axis=1).reshape(m.size, -1).T / .2
    gz = np.diff(eye, axis=2).reshape(m.size, -1).T / .25
    g = np.vstack((gx, gz))[:, active.ravel()]
    prior = options["smoothness"]*g.T @ g + options["magnitude"]*np.eye(active.sum())
    inverse = np.linalg.solve(a.T @ w @ a + prior, a.T @ w)
    q = f[active] @ inverse
    result = resolution(solver, m, f, observed=observed, nuisance=basis,
                        attenuation=attenuation, storage="checkpoint", **options)
    assert result.iterations > 0 and result.relative_residual <= options["rtol"]
    assert not result.influence[~observed].any()
    np.testing.assert_allclose(result.influence[observed], q, rtol=2.e-7, atol=2.e-8)
    np.testing.assert_allclose(result.kernel.ravel(), q @ j, rtol=2.e-7, atol=2.e-10)
    assert np.linalg.norm(result.kernel[~active]) > 0
    sigma = .003
    covariance = sigma**2*np.eye(samples) + signatures @ signatures.T
    expected = np.sqrt(f[active] @ inverse @ covariance @ inverse.T @ f[active])
    modes = np.zeros_like(basis)
    modes[:, observed] = signatures.T
    assert result.standard_error(sigma, modes) == pytest.approx(expected, rel=1.e-8)
    # Form the temporal covariance before deleting the missing samples.
    taps = np.array([.7, -.2, .4])
    t = np.arange(shape[1])
    corr = np.correlate(taps, taps, mode="full")[len(taps)-1:]
    temporal = np.pad(corr, (0, len(t)))[abs(t[:, None] - t[None])]
    noise = np.kron(np.eye(shape[0]), np.kron(temporal, np.eye(shape[2])))
    covariance = sigma**2*noise[observed.ravel()][:, observed.ravel()] + signatures @ signatures.T
    expected = np.sqrt(q @ covariance @ q)
    assert result.standard_error(sigma, modes, temporal_filter=taps) == pytest.approx(expected, rel=1.e-8)
    # A full projection rejects the first error, a soft weight passes the second.
    assert result.standard_error(0., modes[:1]) < 1.e-12
    assert result.standard_error(0., modes[1:]) > 1.e-5


def test_repeated_fits_match_contrast_and_sampling_error(native):
    solver, mass, f, options = problem(native)
    info = resolution(solver, mass, f, **options)
    sigma = .005
    rng = np.random.default_rng(235)
    clean = solver.predict_mass(mass + .002*f) - solver.predict_mass(mass)
    values = []
    for _ in range(256):
        traces = clean + sigma*rng.standard_normal(clean.shape)
        fit = solver.solve_change(mass, traces, max_iterations=100, **options)
        assert fit["status"] == "converged"
        value = np.vdot(f, fit["delta_mass"])
        assert info.estimate(traces) == pytest.approx(value, abs=2.e-11)
        values.append(value)
    errors = (np.array(values) - info.estimate(clean)) / info.standard_error(sigma)
    assert abs(np.mean(errors)) < .2
    assert abs(np.std(errors, ddof=1)-1.) < .15


def test_unobserved_data_has_zero_sampling_variance(native):
    solver, m, f, options = problem(native)
    none = np.zeros_like(solver.predict_mass(m), bool)
    info = resolution(solver, m, f, observed=none, **options)
    assert not info.influence.any() and not info.kernel.any()
    assert info.standard_error(1.) == 0.


def test_fixed_joint_weights_use_the_pilot_adjusted_data(native):
    imager = Imager()
    cfg, wave, mass = imager.config, imager.wave, imager.mass
    baseline = wave.predict_mass(mass)
    mask = np.ones_like(baseline, bool)
    mask[0, :, 3] = False
    pilot = np.full((len(cfg.sources), 2), .01)
    change = np.zeros_like(mass)
    change[24, 20] = .001
    monitor = 1.01*baseline + wave.jvp(mass, change)
    weights = prepare(Pair(baseline, monitor, mask, pilot), "joint")
    options = dict(active=change > 0, smoothness=.2, magnitude=.02, **weights.options())
    info = resolution(wave, mass, change/.001, **options)
    fit = wave.solve_change(mass, weights.data, **options)
    expected = fit["delta_mass"][24, 20]
    assert info.estimate(weights.data) == pytest.approx(expected, rel=1.e-10)
    assert abs(info.estimate(monitor-baseline)-expected) > 1.e-9


def test_reject_invalid_contrasts_and_unconverged_solves(native):
    solver, m, f, options = problem(native)
    for bad in (f[:-1], np.ones_like(m), np.zeros_like(m), f*np.nan, f*1j):
        with pytest.raises(ValidationError):
            resolution(solver, m, bad, **options)
    with pytest.raises(WaveSleuthError, match="did not converge"):
        resolution(solver, m, f, max_iterations=1, **options)
    info = resolution(solver, m, f, **options)
    for bad in (-1., np.nan, 1j, [1.]):
        with pytest.raises(ValidationError):
            info.standard_error(bad)
    with pytest.raises(ValidationError):
        info.standard_error(.01, modes=info.influence)
    with pytest.raises(ValidationError):
        info.standard_error(.01, temporal_filter=[])
    with pytest.raises(ValidationError):
        info.estimate(info.influence[0])
