"""Check native circle scores against the application's existing trace definitions."""

import numpy as np
import pytest

from wavesleuth_devito.scoring import trace_mismatch

pytestmark = pytest.mark.native

SURVEY = dict(
    shape=(17, 19), extent=(1.0, 1.125), dt=1 / 128, nt=53, space_order=4, frequency=16,
    sources=((0.25, 0.25), (0.75, 0.625)),
    receivers=((0.25, 0.25), (0.625, 0.4375), (0.75, 0.625), (0.5, 0.5), (0.9375, 1.0)),
)
REDUCTIONS = [("optimized", "serial"), ("cuda", "batched")]
BACKGROUND = 1.5
CIRCLES = np.array([
    [0.25, 0.25, 0.125, 1.75],
    [0.6875, 0.625, 0.1875, 2.0],
    [0.5, 0.5, 0.125, 1.5],
    [0.25, 0.25, 0.125, 1.75],  # Deliberate tie with row zero.
    [0.5, 0.375, 0.1875, 1.25],
])


@pytest.fixture(scope="module")
def native():
    return pytest.importorskip("wavesleuth_native")


def solver(native, dtype, execution, mode="sequential", **options):
    if execution not in native.forward_backends:
        pytest.skip(f"Build lacks {execution}")
    if execution == "cuda" and not native.cuda_status()["available"]:
        pytest.skip("CUDA device unavailable")
    constructor = native.Forward32 if dtype == np.float32 else native.Forward64
    return constructor(**(SURVEY | options), execution=execution, shot_mode=mode)


def predict(reference, row, dtype):
    # The two axes use exact 1/16 spacing, including nodes on the circles.
    x, z = np.indices(SURVEY["shape"]) / 16
    cx, cz, radius, speed = row
    velocity = np.where((x - cx)**2 + (z - cz)**2 <= radius**2, speed, BACKGROUND)
    return reference.propagate(velocity.astype(dtype))[0]


@pytest.mark.parametrize(("execution", "strategy"), [
    ("optimized", "serial"), ("openmp", "candidates"), ("openmp", "shots"),
    ("openmp", "spatial"), ("openmp", "hybrid"), ("cuda", "batched"),
])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("differential", [True, False])
@pytest.mark.parametrize("normalize", [True, False])
def test_windowed_scores_and_cached_metric(native, execution, strategy, dtype, differential, normalize):
    engine = solver(native, dtype, execution)
    reference = solver(native, dtype, "native")
    predicted = np.stack([predict(reference, row, dtype) for row in CIRCLES])
    background = predicted[2] if differential else None
    observed = predicted[1].copy()
    observed[0, :, 0] = 0
    observed[1, :, 0] *= -0.25
    observed[1, :, 2] *= 7
    observed[0, :, 3] = 3e-14
    begin, end = 9, 48
    observed[:, [begin - 1, end], :] = 1  # Large arrivals just outside the window.
    batch = engine.circles(
        observed, background, BACKGROUND, strategy=strategy, batch_size=2, threads=4,
        normalize=normalize, begin=begin, end=end, reference_radius=0.125,
        reference_velocity=2, radius_weight=0.1, velocity_weight=0.2,
    )
    extract = [4, 0, 2, 3, 1]
    first = batch.evaluate(CIRCLES, metric="l2", extract=extract)
    traces = first["traces"][np.argsort(extract)]
    assert traces.dtype == dtype
    np.testing.assert_allclose(traces, predicted, rtol=0,
                               atol=8 * SURVEY["nt"] * np.finfo(dtype).eps * np.max(np.abs(predicted)))
    np.testing.assert_array_equal(traces[0], traces[3])
    # Isolate reduction error from any propagation differences.
    x = observed - background if differential else observed
    y = traces - background if differential else traces
    time = np.arange(SURVEY["nt"], dtype=np.float32) * SURVEY["dt"]
    prior = 0.1 * ((CIRCLES[:, 2] - 0.125) / 0.125)**2 + 0.2 * ((CIRCLES[:, 3] - 2) / 2)**2
    replay = batch.evaluate(CIRCLES, metric="correlation")
    assert replay["stats"]["unique"] == 0
    for metric, result in (("l2", first), ("correlation", replay)):
        expected = np.array([
            trace_mismatch(x, candidate, metric=metric, time=time, time_min=time[begin],
                           time_max=time[end - 1], normalize_traces=normalize)
            for candidate in y
        ])
        assert first[metric].dtype == np.float64
        np.testing.assert_allclose(first[metric], expected, rtol=2e-12, atol=2e-14)
        np.testing.assert_array_equal(first[metric], replay[metric])
        np.testing.assert_allclose(result["penalties"], prior, rtol=1e-14)
        np.testing.assert_allclose(result["mismatch"], expected + prior, rtol=2e-12, atol=2e-14)
        np.testing.assert_array_equal(result["ranking"], np.argsort(expected + prior, kind="stable"))


@pytest.mark.parametrize(("execution", "strategy"), REDUCTIONS)
@pytest.mark.parametrize("normalize", [False, True])
def test_last_channel_beyond_first_128(native, execution, strategy, normalize):
    receivers = SURVEY["receivers"] * 14
    engine = solver(native, np.float32, execution, receivers=receivers)
    observed = np.zeros((2, SURVEY["nt"], len(receivers)), np.float32)
    # Channel 137 is the only observed arrival. A single CUDA block must
    # include it in the energy and dot product even with only 128 lanes.
    observed[-1, 12, -3] = 0.001
    batch = engine.circles(observed, None, BACKGROUND, strategy=strategy, normalize=normalize)
    result = batch.evaluate(CIRCLES[:1], metric="correlation", extract=[0])
    for metric in ("l2", "correlation"):
        expected = trace_mismatch(observed, result["traces"][0], metric=metric, normalize_traces=normalize)
        assert expected != 1
        assert result[metric][0] == pytest.approx(expected, rel=2e-12)


@pytest.mark.parametrize(("execution", "strategy"), REDUCTIONS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_zero_energy_and_small_channel_norms(native, execution, strategy, dtype):
    engine = solver(native, dtype, execution, "simultaneous")
    zeros = np.zeros((1, SURVEY["nt"], len(SURVEY["receivers"])), dtype=dtype)
    # The first simulated trace row is identically zero for any velocity.
    for amplitude in (0, 1e-13):
        observed, background = zeros.copy(), zeros.copy()
        observed[0, 0, 0] = 3 * amplitude
        background[0, 0, 0] = -2 * amplitude
        prediction = engine.circles(observed, background, BACKGROUND, strategy=strategy,
                                    begin=0, end=1, normalize=True).evaluate(CIRCLES, metric="l2")
        x = float((observed - background)[0, 0, 0]) / 1e-12
        y = -float(background[0, 0, 0]) / 1e-12
        np.testing.assert_allclose(prediction["l2"], (x - y)**2 / (x*x + 1e-12), atol=1e-15, rtol=1e-13)
        np.testing.assert_allclose(prediction["correlation"], 1 - x*y / (x*y + 1e-12),
                                   atol=1e-15, rtol=1e-13)
        np.testing.assert_array_equal(prediction["ranking"], np.arange(len(CIRCLES)))


@pytest.mark.parametrize(("execution", "strategy"), REDUCTIONS)
def test_differential_subtraction_precedes_widening(native, execution, strategy):
    engine = solver(native, np.float32, execution)
    observed = np.full((2, SURVEY["nt"], len(SURVEY["receivers"])), 0.001, np.float32)
    background = np.full_like(observed, 2**20)
    batch = engine.circles(observed, background, BACKGROUND, strategy=strategy)
    result = batch.evaluate(CIRCLES[:1], metric="l2", extract=[0])
    raw = result["traces"][0]
    assert np.any(raw) and np.any(observed != raw)
    # Both differences round to -2**20. Early promotion or cancelling the
    # common background would leave a nonzero residual.
    np.testing.assert_array_equal(observed - background, raw - background)
    assert result["l2"][0] == 0


@pytest.mark.parametrize(("execution", "strategy"), REDUCTIONS)
def test_almost_identical_and_opposite_targets(native, execution, strategy):
    engine = solver(native, np.float64, execution)

    def score(observed):
        population = engine.circles(observed, None, BACKGROUND, strategy=strategy)
        return population.evaluate(CIRCLES[:1], metric="l2", extract=[0])

    raw = score(np.zeros((2, SURVEY["nt"], len(SURVEY["receivers"]))))["traces"][0]
    near = raw.copy()
    i = np.argmax(abs(raw))
    near.flat[i] = np.nextafter(near.flat[i], np.inf)
    # An energy expansion A + B - 2P loses this one-ULP perturbation.
    expected = trace_mismatch(near, raw)
    assert 0 < expected < 1e-30
    assert score(near)["l2"][0] == pytest.approx(expected, rel=1e-12, abs=0)
    anti = trace_mismatch(-raw, raw, metric="correlation")
    assert 1 < anti < 2
    assert score(-raw)["correlation"][0] == pytest.approx(anti, rel=1e-14)
    with pytest.raises(OverflowError):
        score(np.full_like(raw, 1e200))


def test_invalid_window_and_trace_inputs(native):
    engine = solver(native, np.float32, "optimized")
    observed = np.zeros((2, SURVEY["nt"], len(SURVEY["receivers"])), np.float32)
    for begin, end in ((10, 10), (5, 2), (0, SURVEY["nt"] + 1)):
        with pytest.raises(ValueError):
            engine.circles(observed, None, BACKGROUND, begin=begin, end=end)
    with pytest.raises(TypeError):
        engine.circles(observed.astype(np.float64), None, BACKGROUND)
    for invalid in (observed[0], observed[:1], observed[:, ::-1], np.full_like(observed, np.inf)):
        with pytest.raises(ValueError):
            engine.circles(invalid, None, BACKGROUND)
        with pytest.raises(ValueError):
            engine.circles(observed, invalid, BACKGROUND)


@pytest.mark.parametrize(("execution", "strategy"), REDUCTIONS)
def test_circle_raster_near_boundary(native, execution, strategy):
    # Contracting either square with the add includes (15,18) by a single ULP.
    x = np.linspace(0, 1, 44, dtype=np.float32)
    d = (x - 0.5)**2
    mask = d[:, None] + d[None, :] <= 0.171684**2
    assert not mask[15, 18]
    node = (float(x[15]), float(x[18]))
    engine = solver(native, np.float32, execution, shape=(44, 44), extent=(1., 1.),
                    dt=0.004, sources=[node], receivers=[node])
    trace = engine.propagate(np.where(mask, 2., BACKGROUND).astype(np.float32))[0]
    session = engine.circles(trace, None, BACKGROUND, strategy=strategy)
    result = session.evaluate(np.array([[0.5, 0.5, 0.171684, 2.]]), extract=[0])
    np.testing.assert_array_equal(result["traces"][0], trace)


@pytest.mark.parametrize(("execution", "strategy"), REDUCTIONS)
def test_empty_raster_checks_only_present_speeds(native, execution, strategy):
    engine = solver(native, np.float32, execution)
    trace = engine.propagate(np.full(SURVEY["shape"], BACKGROUND, np.float32))[0]
    session = engine.circles(trace, None, BACKGROUND, strategy=strategy)
    # The same inadmissible speed matters only if a grid point samples it.
    with pytest.raises(ValueError, match="CFL"):
        session.evaluate(np.array([[0.5, 0.5, 0.01, 10.]]))
    result = session.evaluate(np.array([[0.53125, 0.53125, 0.01, 10.]]), extract=[0])
    np.testing.assert_array_equal(result["traces"][0], trace)
