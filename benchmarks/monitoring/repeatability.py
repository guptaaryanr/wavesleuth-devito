"""Isolate instrument changes on matched unchanged pairs with frozen calibration.

After running benchmarks.monitoring.detection --stage evaluate, run
OPENBLAS_NUM_THREADS=1 python -m benchmarks.monitoring.repeatability
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from wavesleuth_devito.monitoring.detection import Detector
from wavesleuth_devito.monitoring.imaging import Imager
from wavesleuth_devito.monitoring.observations import Recorder

from . import write
from .detection import PEAKS, draw, wilson


# The shifted null follows the nominal null, the plume sweep and two broad cases.
SPLIT = 2 + 1 + len(PEAKS) + 2
STRESS = dict(source_depth=.12, receiver_depth=.15, bandwidth=.004)
CASES = {"nominal": {}, **{name: {name: value} for name, value in STRESS.items()}, "combined": STRESS}


def draws(recorder, i):
    """Reset the complete random stream so only the selected scales change."""
    zero = np.zeros_like(recorder.speed)
    baseline = None
    for name, changes in CASES.items():
        rng, _, nominal = draw(SPLIT, i)
        settings = replace(nominal, **changes)
        pair = recorder.measure(zero, settings, rng)
        if baseline is None:
            baseline = pair
        else:
            for field in ("observed", "baseline", "pilot"):
                np.testing.assert_array_equal(getattr(pair, field), getattr(baseline, field))
        yield name, settings, pair


def summarise(name, settings, outcomes, nominal):
    hit = np.asarray(outcomes) == "detected"
    n = len(hit)
    count = int(hit.sum())
    low, high = wilson(count, n)
    added = np.count_nonzero(hit & ~nominal)
    lost = np.count_nonzero(~hit & nominal)
    # Paired bootstrap of the rate difference. Resampling the observed
    # (-1, 0, +1) counts is equivalent to resampling whole repeat pairs.
    p = np.array([lost, n-lost-added, added])/n
    down, _, up = np.random.default_rng(7231).multinomial(n, p, size=10000).T
    lower, upper = np.quantile((up-down)/n, [.025, .975])
    return dict(case=name, source_sd_m=settings.source_depth, receiver_sd_m=settings.receiver_depth,
                frequency_sd_fraction=settings.bandwidth, trials=n, detected=count,
                inconclusive=outcomes.count("inconclusive"), fraction=count/n, lower95=low, upper95=high,
                added_false_alarms=added, lost_false_alarms=lost, difference=(added-lost)/n,
                paired_lower95=lower, paired_upper95=upper)


def evaluate(directory):
    null = np.genfromtxt(directory/"unchanged.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(null["repeat"], np.arange(499))
    detector = Detector.crosswell(Imager(), null["score"])
    recorder = Recorder()
    with (directory/"evaluation.csv").open(newline="") as stream:
        previous = [r for r in csv.DictReader(stream) if r["case"] == "shifted_null"]
    np.testing.assert_array_equal([int(r["repeat"]) for r in previous], np.arange(400))

    outcomes = {name: [] for name in CASES}
    options = {}
    for i, original in enumerate(previous):
        for name, settings, pair in draws(recorder, i):
            options[name] = settings
            result = detector.decide(pair)
            outcomes[name].append(result.outcome)
            if name == "combined":
                if result.outcome != original["outcome"]:
                    raise RuntimeError(f"Changed decision on shifted null repeat {i}")
                if original["score"]:
                    np.testing.assert_allclose(result.score, float(original["score"]), atol=1.e-11, rtol=1.e-9)
    nominal = np.asarray(outcomes["nominal"]) == "detected"
    return [summarise(name, options[name], values, nominal) for name, values in outcomes.items()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path("runs/benchmarks/monitoring")
    parser.add_argument("--input-dir", type=Path, default=default)
    parser.add_argument("--out", type=Path, default=default/"repeatability.csv")
    args = parser.parse_args()
    rows = evaluate(args.input_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, rows)
