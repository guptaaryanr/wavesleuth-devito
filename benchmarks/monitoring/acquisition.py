"""Replay three-shot policies on the same noisy crosswell repeats."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks import write
from wavesleuth_devito.active import SensitivityDesign
from wavesleuth_devito.monitoring.environment import anomaly, coordinates, region
from wavesleuth_devito.monitoring.observations import (
    NOMINAL_NOISE,
    Recorder,
    repeat_settings,
)

POOL = tuple((9., float(z)) for z in range(8, 33, 2))
FIXED = (6, 2, 10)  # Depths 20, 12, 28 m.
METHODS = ("fixed", "spread", "opposite-best", "uncertainty", "frozen", "sensitivity")


def replay(design, acquire, strategy, schedule=FIXED):
    """Ask for one measured difference only after committing to the source."""
    records = {}
    for i in range(len(schedule)):
        if i == 0 or strategy in ("fixed", "frozen"):
            index = schedule[i]
        else:
            index = design.next_source(records, strategy=strategy)
        if index in records:
            raise RuntimeError("Repeated acquisition")
        records[index] = acquire(index)
    return tuple(records), design.estimate(records)


def measurements(camera, trial, kind, displaced):
    """Reserve all repeat records in an oracle for paired policy comparisons."""
    target = np.random.default_rng([3847, trial])
    center = target.uniform((15., 11.), (33., 29.))
    amplitude = target.uniform(.012, .080) if kind == "plume" else .030
    kwargs = dict(amplitude=amplitude, radius=target.uniform(2.5, 5.), center=center)
    rng = np.random.default_rng([3848, trial])
    instrument = replace(repeat_settings(rng), loss=0., pilot=False)
    if not displaced:
        instrument = replace(instrument, source_depth=0., receiver_depth=0., bandwidth=0.)
    pair = camera.measure(anomaly(camera.config, kind, **kwargs), instrument, rng)
    return lambda index: pair.monitor[index] - pair.baseline[index], kwargs


def ideal_measurements(config, solver, centers, speed, noise, trial):
    """Deliberate inverse crime. Match both the prior and likelihood exactly."""
    rng = np.random.default_rng([3850, trial])
    center = centers[rng.integers(len(centers))]
    x, z = coordinates(config)
    bump = np.exp(-.5*(((x-center[0])/3.4)**2 + ((z-center[1])/2.4)**2))
    delta = -.05 * rng.normal() * bump * region(config)
    responses = solver.jvp(1/speed**2, -2*delta/speed**3)
    responses += noise*rng.standard_normal(responses.shape)
    return responses.__getitem__, dict(center=center, change=delta)


def experiment(trials):
    from wavesleuth_native import Forward64

    nominal = Recorder(fine=False, actual=False, sources=POOL)
    fine = Recorder(sources=POOL)
    centers = np.array([(x, z) for x in range(14, 35, 5) for z in range(10, 31, 5)])
    noise = np.sqrt(2)*NOMINAL_NOISE*nominal.scale
    solver = Forward64(**asdict(nominal.config))
    start = perf_counter()
    design = SensitivityDesign(
        nominal.config, nominal.speed, centers, widths=(3.4, 2.4), active=region(nominal.config),
        speed_scale=.05, noise_std=noise,
    )
    prior_order = np.argsort(-design.estimate({}).scores)
    frozen = (FIXED[0], *(int(i) for i in prior_order if i != FIXED[0]))[:len(FIXED)]
    setup = perf_counter() - start
    print(f"Nominal design setup {setup:.3f} s, frozen depth order {[POOL[i][1] for i in frozen]}")
    profiles = [
        ("ideal", nominal, "linear", False),
        ("nominal", nominal, "plume", False),
        ("fine", fine, "plume", False),
        ("displaced", fine, "plume", True),
        ("broad", fine, "broad", True),
        ("unchanged", fine, "unchanged", True),
    ]
    for profile, source, kind, displaced in profiles:
        for trial in range(trials):
            if kind == "linear":
                acquire, kwargs = ideal_measurements(nominal.config, solver, centers, nominal.speed, noise, trial)
            else:
                acquire, kwargs = measurements(source, trial, kind, displaced)
            estimates = {}
            for method in METHODS if trial % 2 else reversed(METHODS):
                start = perf_counter()
                selected, fit = replay(design, acquire, method, frozen if method == "frozen" else FIXED)
                estimates[method] = selected, fit, perf_counter() - start

            # Hidden states are accessed for scoring only after all policies have finished.
            truth = kwargs["change"] if kind == "linear" else anomaly(nominal.config, kind, **kwargs)
            first = design.estimate({FIXED[0]: acquire(FIXED[0])})
            for method in METHODS:
                selected, fit, elapsed = estimates[method]
                speed = -.5 * nominal.speed**3 * fit.delta_mass
                j = selected[1]
                row = dict(profile=profile, trial=trial, strategy=method, second_m=int(POOL[j][1]),
                           third_m=int(POOL[selected[2]][1]), relative_error="", rmse_m_s="", peak_m_s="",
                           center_error_m="", first_probability="", first_error_m="", amplitude_share="")
                if method == "sensitivity":
                    row["first_probability"] = first.probabilities.max()
                    row["amplitude_share"] = first.amplitude_scores[j]/first.scores[j]
                if kind == "linear":
                    row["rmse_m_s"] = 1000*np.sqrt(np.mean((speed-truth)[region(nominal.config)]**2))
                elif kind == "unchanged":
                    row["peak_m_s"] = 1000*np.max(abs(speed))
                else:
                    row["relative_error"] = np.linalg.norm(speed-truth)/np.linalg.norm(truth)
                if kind in ("plume", "linear"):
                    row["center_error_m"] = np.linalg.norm(fit.center-kwargs["center"])
                    if method == "sensitivity":
                        row["first_error_m"] = np.linalg.norm(first.center-kwargs["center"])
                yield row, elapsed


def summary(results):
    """Pair methods by trial. Percentile intervals resample entire repeats."""
    for profile in dict.fromkeys(row["profile"] for row, _ in results):
        observations = {m: [(r, t) for r, t in results if r["profile"] == profile and r["strategy"] == m]
                        for m in METHODS}
        count = len(observations["fixed"])
        if any([r["trial"] for r, _ in group] != list(range(count)) for group in observations.values()):
            raise RuntimeError("Cannot compare policies without paired trials")
        draws = np.random.default_rng(3849).integers(count, size=(5000, count))
        for metric in ("relative_error", "center_error_m", "peak_m_s", "rmse_m_s"):
            if observations["fixed"][0][0][metric] == "":
                continue
            values = {m: np.array([row[metric] for row, _ in observations[m]]) for m in METHODS}
            for m in METHODS:
                delta = values["sensitivity"] - values[m]
                lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
                choices = {(r["second_m"], r["third_m"]) for r, _ in observations[m]}
                yield dict(profile=profile, metric=metric, strategy=m, trials=count, mean=values[m].mean(),
                           sensitivity_minus_method=delta.mean(), low=lo, high=hi, distinct_paths=len(choices),
                           median_replay_ms=1000*np.median([t for _, t in observations[m]]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/benchmarks/monitoring"))
    options = parser.parse_args()
    results = list(experiment(64))
    options.out_dir.mkdir(exist_ok=True, parents=True)
    write(options.out_dir / "acquisition.csv", [r for r, _ in results])
    write(options.out_dir / "acquisition-summary.csv", list(summary(results)))
