"""Prescribed media, acquisition errors and identifiability of repeated measurements."""

import numpy as np
import pytest

from wavesleuth_devito.exceptions import ValidationError
from wavesleuth_devito.monitoring.environment import anomaly, background, history, region, survey
from wavesleuth_devito.monitoring.imaging import Imager, prepare
from wavesleuth_devito.monitoring.observations import Instrument, Pair, Recorder, shift


def test_same_physical_survey_after_refinement():
    coarse, fine = survey(), survey(True)
    assert fine.sources == coarse.sources and fine.receivers == coarse.receivers
    assert coarse.trace_shape == fine.trace_shape == (4, 261, 13)
    assert fine.receivers[0][0]-fine.sources[0][0] == 30.
    for actual in (False, True):
        y = background(fine, actual=actual)
        np.testing.assert_allclose(background(coarse, actual=actual), y[::2, ::2])
        fine.check_stability(y)
    assert not np.allclose(background(coarse), background(coarse, actual=True))
    changes = []
    for epoch in history():
        change = epoch.change(coarse)
        np.testing.assert_allclose(epoch.change(fine)[::2, ::2], change)
        assert not np.any(change[~region(coarse)]) and change.max() <= 0
        assert np.all(background(coarse)+change > 0)
        changes.append(-change)
    assert not np.any(changes[:3])
    centres = [np.unravel_index(a.argmax(), a.shape)[0] for a in changes[3:6]]
    assert centres[0] < centres[1] < centres[2]
    area = [np.sum(a > a.max()/2) for a in changes]
    assert area[3] < area[4] < area[5] < area[-1]
    assert (np.diff((changes[-2].max(axis=1) > .06).astype(int)) == 1).sum() == 2
    with pytest.raises(ValidationError):
        anomaly(fine, "unknown", amplitude=.05, center=(23., 21.))


def test_fractional_delay_exact_for_cubics_and_no_wrap():
    t = np.arange(25.)
    traces = np.tile((t**3)[None, :, None], (2, 1, 2))
    d = np.array([.1, -.45])
    shifted = shift(traces, d)
    np.testing.assert_allclose(shifted[:, 2:-2, 0], (t[None, 2:-2]-d[:, None])**3, atol=1e-11)
    assert not shift(traces, 2)[:, :2].any()
    assert not shift(traces, -2)[:, -2:].any()
    with pytest.raises(ValidationError):
        shift(traces, np.nan)


def test_unobserved_samples_and_unwritten_endpoints_cannot_enter_the_fit():
    rng = np.random.default_rng(7)
    b = rng.normal(size=survey().trace_shape)
    valid = rng.random(b.shape) > .05
    valid[0, :, 2] = False
    first = prepare(Pair(b, b*.99, valid, None), "project")
    poisoned = np.where(valid, b, np.nan)
    poisoned[:, [0, -1]] = 1e12
    second = prepare(Pair(poisoned, .99*poisoned, valid, None), "project")
    assert not first.observed[:, :3].any() and not first.observed[:, -3:].any()
    assert not first.observed[0, :, 2].any()
    assert np.all(first.modes[:, ~first.observed] == 0)
    for name in ("data", "observed", "attenuation"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    # An SVD can flip signs. Compare the subspace and the physical coefficients.
    u, v = (t.modes.reshape(len(t.modes), -1) for t in (first, second))
    np.testing.assert_allclose((u @ v.T) @ v, u, atol=1e-13)
    np.testing.assert_allclose(first.offsets(b), second.offsets(b), atol=1e-13)


def test_profile_recovers_linear_clock_gain_and_handles_lost_shot():
    rng = np.random.default_rng(823)
    b = rng.normal(size=survey().trace_shape)
    derivative = np.zeros_like(b)
    # Fit the slope independently from five local polynomial samples.
    samples = np.lib.stride_tricks.sliding_window_view(b, 5, axis=1)
    derivative[:, 2:-2] = -(samples @ np.linalg.pinv(np.vander(np.arange(-2., 3.), 2))[0])
    delta = .1*derivative+.02*b
    valid = np.ones_like(b, dtype=bool)
    valid[0] = False
    t = prepare(Pair(b, b+delta, valid, None), "project")
    assert len(t.modes) == 6
    offsets = t.offsets(np.zeros_like(b))
    np.testing.assert_allclose(offsets[1:], np.tile([.1, .02], (3, 1)), atol=1e-12)
    np.testing.assert_array_equal(offsets[0], 0.)
    basis = t.modes.reshape(6, -1)
    np.testing.assert_allclose(basis @ basis.T, np.eye(6), atol=1.e-12)
    np.testing.assert_allclose(t.data.ravel(), basis.T @ (basis @ t.data.ravel()), atol=1.e-12)
    with pytest.raises(ValidationError):
        prepare(Pair(b, b+delta, valid, None), "joint")


@pytest.mark.native
def test_repeatable_instrument_and_independent_noise(native):
    r = Recorder()
    settings = Instrument(noise=.01, delay=.1, gain=.025, receiver_depth=.015, source_depth=.03,
                          bandwidth=.002, loss=.1, shot_jitter=.01, shot_gain=.01)
    zero = np.zeros_like(r.speed)
    a, b = (r.measure(zero, settings, np.random.default_rng(44)) for _ in range(2))
    np.testing.assert_array_equal(a.monitor, b.monitor)
    np.testing.assert_array_equal(a.observed, b.observed)
    np.testing.assert_array_equal(a.pilot, b.pilot)
    assert .7 < a.observed.mean() < 1 and not np.any(a.monitor[~a.observed])
    assert not np.allclose(a.pilot, [.1, .025])
    c = r.measure(zero, Instrument(noise=.015), np.random.default_rng(5))
    variance = (.015*r.scale)**2
    assert np.mean((c.baseline-c.monitor)**2) == pytest.approx(2*variance, rel=.07)
    assert np.mean((c.baseline-r.clean)*(c.monitor-r.clean)) == pytest.approx(0., abs=.04*variance)
    with pytest.raises(ValidationError):
        r.measure(zero, settings, np.random.default_rng(4), reference=c.baseline[:1])


@pytest.mark.native
def test_clock_only_pair_is_not_a_physical_change(native):
    r = Recorder()
    s = Imager()
    pair = r.measure(np.zeros_like(r.speed), Instrument(delay=.1), np.random.default_rng(13))
    raw, corrected = (s.reconstruct(pair, method) for method in ("raw", "project"))
    assert raw.status == corrected.status == "converged"
    assert np.max(np.abs(raw.delta_speed)) > .004
    assert np.max(np.abs(corrected.delta_speed)) < .0004
    assert corrected.offsets[:, 0].mean() == pytest.approx(.1, abs=.005)


@pytest.mark.native
@pytest.mark.devito
def test_refinement_preserves_integrated_source_and_independent_signal(native):
    pytest.importorskip("devito")
    coarse, fine = Recorder(fine=False), Recorder()
    independent = Recorder(backend="devito")
    norm = np.linalg.norm
    assert .9 < norm(fine.clean)/norm(coarse.clean) < 1.1
    assert .01 < norm(fine.clean-coarse.clean)/norm(coarse.clean) < .15
    signals = []
    for recorder in (independent, fine):
        pair = recorder.measure(history()[4].change(recorder.config), Instrument(), np.random.default_rng(10))
        signals.append(pair.monitor-pair.baseline)
    assert norm(signals[0]-signals[1])/norm(signals[0]) < .001
