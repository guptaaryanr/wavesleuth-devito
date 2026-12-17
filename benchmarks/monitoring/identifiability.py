"""Separate forward-model discrepancy, acquisition drift and ambiguity in change imaging."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from wavesleuth_devito.monitoring.environment import Epoch
from wavesleuth_devito.monitoring.imaging import Imager, METHODS, prepare
from wavesleuth_devito.monitoring.observations import Instrument, Recorder, repeat_settings

from . import write

norm = np.linalg.norm


def compare_generation(imager):
    """Change a single ingredient at a time before combining the discrepancies."""
    event = Epoch(1, "plume", .075, (22., 20.))
    nominal = event.change(imager.config)
    linear = imager.wave.jvp(imager.mass, (imager.reference+nominal)**-2-imager.mass)
    settings = dict(source_depth=.03, receiver_depth=.04, bandwidth=.002)
    for name, backend, fine, actual, moved in (
        ("same", "native", False, False, False),
        ("independent", "devito", False, False, False),
        ("refined", "native", True, False, False),
        ("both", "devito", True, False, False),
        ("background", "native", False, True, False),
        ("positions_wavelet", "native", False, False, True),
        ("combined", "devito", True, True, True),
    ):
        recorder = Recorder(backend=backend, fine=fine, actual=actual)
        acquisition = Instrument(**settings) if moved else Instrument()
        pair = recorder.measure(event.change(recorder.config), acquisition, np.random.default_rng(219))
        data = pair.monitor - pair.baseline
        if name == "same":
            reference, baseline = data, pair.baseline
        fit = imager.reconstruct(pair, "raw")
        if fit.status != "converged":
            raise RuntimeError("Unconverged discrepancy trial")
        yield dict(case=name, backend=backend, spacing_m=.5 if fine else 1.,
                   true_structure=actual, acquisition_error=moved,
                   baseline_difference=norm(pair.baseline-baseline)/norm(baseline),
                   difference_mismatch=norm(data-reference)/norm(reference),
                   linearisation_error=norm(data-linear)/norm(data),
                   residual=norm(data-fit.predicted)/norm(data),
                   model_error=norm(fit.delta_speed-nominal)/norm(nominal),
                   estimated_peak_m_s=-1000*np.min(fit.delta_speed),
                   iterations=fit.iterations, relative_normal=fit.relative_residual)


def controlled(record):
    """Shared waveforms and paired random draws for every method."""
    events = [Epoch(1, "unchanged"), Epoch(2, "plume", .015), Epoch(3, "broad", .015)]
    for event in events:
        for delta in ([0., .01, .05, .1, .25, .5] if event.kind == "unchanged" else [0., .1]):
            settings = Instrument(delay=delta)
            yield "clock", event, delta, 0, record.measure(event.change(record.config), settings,
                                                            np.random.default_rng(703))
        for label, settings in (
            ("gain", Instrument(gain=.02)),
            ("source", Instrument(bandwidth=.002, source_depth=.04)),
            ("receivers", Instrument(receiver_depth=.05)),
            ("noise", Instrument(noise=.015)),
            ("missing", Instrument(loss=.35)),
        ):
            yield label, event, settings.delay, 0, record.measure(
                event.change(record.config), settings, np.random.default_rng(392))
        for i in range(16):
            rng = np.random.default_rng([1158, i])
            settings = repeat_settings(rng)
            yield "mixture", event, settings.delay, i, record.measure(
                event.change(record.config), settings, rng)


def fit_trial(trial):
    label, event, delay, seed, pair = trial
    imager = Imager()
    truth = event.change(imager.config)
    norm2 = np.sum(truth**2)
    rows = []
    for method in METHODS:
        fit = imager.reconstruct(pair, method)
        if fit.status != "converged":
            raise RuntimeError("Unconverged drift trial")
        treatment = prepare(pair, method)
        usable = treatment.observed
        data = np.where(usable, pair.monitor-pair.baseline, 0.)
        fraction = None
        if norm(data) and treatment.modes.size:
            overlaps = treatment.modes.reshape(len(treatment.modes), -1) @ data.ravel()
            fraction = np.sum(treatment.attenuation*overlaps**2)/np.sum(data**2)
        recovered = fit.delta_speed[imager.active]
        rows.append(dict(
            target=event.kind, error=label, offset_samples=delay, seed=seed, method=method,
            coverage=float(pair.observed.mean()), downweighted_fraction=fraction,
            estimated_offset_samples=np.mean(fit.offsets[:, 0]), estimated_gain=np.mean(fit.offsets[:, 1]),
            image_peak_m_s=1000*np.max(np.abs(recovered)), image_rms_m_s=1000*np.sqrt(np.mean(recovered**2)),
            rms_error_m_s=1000*np.sqrt(np.mean((fit.delta_speed[imager.active]-truth[imager.active])**2)),
            recovered_fraction=np.sum(truth*fit.delta_speed)/norm2 if norm2 else None,
            relative_error=norm(fit.delta_speed-truth)/norm(truth) if norm2 else None,
            iterations=fit.iterations, relative_normal=fit.relative_residual))
    return rows


def visibility(imager):
    """What remains of a physical tangent after exact clock and gain removal?"""
    record = Recorder(fine=False, actual=False)
    pair = record.measure(np.zeros_like(record.speed), Instrument(), np.random.default_rng(1))
    for kind in ("plume", "broad"):
        direction = -Epoch(1, kind, .015).change(imager.config)
        h = imager.tangent(direction)
        for method in ("project", "trace"):
            t = prepare(pair, method)
            masked = (h*t.observed).ravel()
            u = t.modes.reshape(len(t.modes), -1)
            component = u @ masked
            remainder = masked - component @ u
            assert np.isclose(norm(masked)**2, norm(component)**2+norm(remainder)**2)
            # Match a uniform time shift alone, without a gain column.
            b = record.clean
            gradient = np.zeros_like(b)
            gradient[:, 2:-2] = (2*b[:, :-4]+b[:, 1:-3]-b[:, 3:-1]-2*b[:, 4:])/10
            gradient[~t.observed] = 0.
            delay = gradient.ravel()
            equivalent = (delay @ masked)/(delay @ delay)
            yield dict(target=kind, method=method, modes=len(u), clock_samples=equivalent,
                       clock_only_retained=norm(masked-equivalent*delay)**2/norm(masked)**2,
                       retained_energy=norm(remainder)**2/norm(masked)**2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/benchmarks/monitoring"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(exist_ok=True, parents=True)
    imager = Imager()
    write(out/"visibility.csv", list(visibility(imager)))
    write(out/"generation.csv", list(compare_generation(imager)))
    # Devito supplies independent observations in the generation controls.
    # Use refined native acquisition for the larger ensemble of repeated fits.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        trials = pool.map(fit_trial, controlled(Recorder()))
        rows = [row for fits in trials for row in fits]
    write(out/"drift.csv", rows)


if __name__ == "__main__":
    main()
