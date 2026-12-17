"""Acquisition utilities, nuisance immunity and information available at each decision."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from wavesleuth_devito.active import SensitivityDesign
from wavesleuth_devito.backends import ForwardConfig
from wavesleuth_devito.exceptions import ValidationError


@pytest.fixture
def survey():
    config = ForwardConfig((8, 7), (7., 6.), .18, 26, 2, .8,
                           ((1., 1.), (1., 3.), (1., 5.)), ((6., 1.), (6., 3.), (6., 5.)),
                           "sequential", "none", 0, 0., False)
    return config, np.full(config.shape, 2.3), np.array([[3., 1.], [3., 5.], [5., 3.]])


def design(config, speed, centers, **options):
    kwargs = dict(speed_scale=.15, widths=(.9, .8), noise_std=.001)
    return SensitivityDesign(config, speed, centers, **(kwargs | options))


def test_sensitivity_requires_separate_available_sources(survey):
    c, v, centers = survey
    for bad in (replace(c, shot_mode="simultaneous"), replace(c, sources=c.sources*2), replace(c, nt=6)):
        with pytest.raises(ValidationError):
            design(bad, v, centers)
    for invalid in (dict(noise_std=0), dict(noise_std=[.01]), dict(speed_scale=np.nan), dict(widths=(1., -1.)),
                    dict(active=np.ones_like(v)), dict(active=np.zeros_like(v, bool))):
        with pytest.raises(ValidationError):
            design(*survey, **invalid)
    for invalid in (centers[:0], -centers, np.vstack((centers, centers)), centers + 1j):
        with pytest.raises(ValidationError):
            design(c, v, invalid)


def change_modes(survey):
    config, speed, centers = survey
    x, z = np.indices(config.shape)
    return np.stack([.3/speed**3 * np.exp(-.5*((x-cx)**2/.9**2+(z-cz)**2/.8**2))
                     for cx, cz in centers])


@pytest.mark.native
def test_scores_against_explicit_conditional_gaussians(native, survey):
    """Build dense likelihoods and predictive covariances using independent differences."""
    config, speed, centers = survey
    solver = native.Forward64(**asdict(config))
    mass = speed**-2
    b = solver.predict_mass(mass)
    noise = .004
    modes = change_modes(survey)
    eps = 1.e-5
    responses = [(solver.predict_mass(mass+eps*v) - solver.predict_mass(mass-eps*v))/(2*eps)
                 for v in modes]
    records = {0: responses[0][0], 1: .75*responses[1][1]}
    matrices = []
    observations = []
    for i, trace in enumerate(b):
        rate = np.gradient(trace[1:-1], axis=0)[2:-2]
        q = np.linalg.qr(np.array([trace[3:-3].ravel(), rate.ravel()]).T, mode="complete")[0][:, 2:]
        matrices.append(q.T @ np.column_stack([v[i, 3:-3].ravel() for v in responses])/noise)
        if i in records:
            observations.append(q.T @ records[i][3:-3].ravel()/noise)
    data = np.concatenate(observations)
    expected = np.zeros((3, 3))
    mixture_mean = np.zeros(3)
    conditional_variance = []
    likelihood = []
    for k, direction in enumerate(np.vstack(matrices[:2]).T):
        covariance = np.eye(len(data)) + np.outer(direction, direction)
        logdet = np.linalg.slogdet(covariance)[1]
        mean = direction @ np.linalg.solve(covariance, data)
        variance = 1 - direction @ np.linalg.solve(covariance, direction)
        likelihood.append(np.exp(-.5*(logdet + data @ np.linalg.solve(covariance, data))))
        expected[k, k] = variance + mean**2
        conditional_variance.append(variance)
        mixture_mean[k] = mean
    weights = likelihood / np.sum(likelihood)
    mixture_mean *= weights
    covariance = weights*expected - np.outer(mixture_mean, mixture_mean)
    scores = [np.trace(a @ covariance @ a.T) for a in matrices]
    within = [np.trace(a @ np.diag(weights*conditional_variance) @ a.T) for a in matrices]
    result = design(*survey, noise_std=noise).estimate(records)
    np.testing.assert_allclose(result.probabilities, weights, rtol=1.e-8)
    np.testing.assert_allclose(result.scores, scores, rtol=1.e-8)
    np.testing.assert_allclose(result.amplitude_scores, within, rtol=1.e-8)
    np.testing.assert_allclose(result.delta_mass, np.einsum("k,kij->ij", mixture_mean, modes), atol=1.e-10)


@pytest.mark.native
def test_source_follows_data_but_ignores_nominal_gain_and_delay(native, survey):
    c, speed, _ = survey
    solver = native.Forward64(**asdict(c))
    base = solver.predict_mass(speed**-2)[1]
    policy = design(*survey)
    for expected, mode in zip((0, 2), change_modes(survey)[:2]):
        observed = solver.jvp(speed**-2, mode)[1]
        filled = observed + .13*base - .1*np.gradient(base, axis=0)
        assert policy.next_source({1: observed}) == policy.next_source({1: filled}) == expected
        np.testing.assert_allclose(policy.estimate({1: observed}).scores, policy.estimate({1: filled}).scores)
        filled[:3] = np.nan
        filled[-3:] = 1.e9
        np.testing.assert_allclose(policy.estimate({1: observed}).scores, policy.estimate({1: filled}).scores)
        np.testing.assert_allclose(policy.estimate({1: observed}).delta_mass, policy.estimate({1: filled}).delta_mass)
    for history in ({3: base}, {-1: base}, {0: base.T}, {0: np.full_like(base, np.nan)},
                    {0: base, 1: base, 2: base}):
        with pytest.raises(ValidationError):
            policy.next_source(history)


@pytest.mark.native
@pytest.mark.parametrize("backend", ["native", "openmp", "cuda"])
def test_sensitivity_backends_and_hidden_records(native, survey, backend):
    if backend not in native.forward_backends or backend == "cuda" and not native.cuda_status()["available"]:
        pytest.skip(f"{backend} unavailable")
    from benchmarks.monitoring.acquisition import replay

    c, speed, _ = survey
    solver = native.Forward64(**asdict(c))
    mask = np.indices(c.shape)[0] < 6
    records = solver.jvp(speed**-2, change_modes(survey)[0])
    policy = design(*survey, backend=backend, threads=2 if backend == "openmp" else 1, active=mask)
    calls = []

    def read(i):
        assert i not in calls
        calls.append(i)
        return records[i]

    selected, estimate = replay(policy, read, "sensitivity", (1, 2))
    assert tuple(calls) == selected == (1, 0)
    assert not estimate.delta_mass[~mask].any()
    records[2] = np.nan
    control = design(*survey, active=mask)
    repeat, expected = replay(control, records.__getitem__, "sensitivity", (1, 2))
    assert repeat == selected
    np.testing.assert_allclose(estimate.delta_mass, expected.delta_mass, rtol=1.e-10, atol=1.e-14)
    for method in ("uncertainty", "spread", "opposite-best", "sensitivity", "fixed"):
        selection, _ = replay(policy, lambda i: np.zeros(c.trace_shape[1:]), method, (1, 2, 0))
        assert selection[0] == 1 and sorted(selection) == [0, 1, 2]
