"""Split the choice of statistic, null calibration and independent operating curve."""

import argparse
from dataclasses import replace
from math import log, sqrt
from pathlib import Path

import numpy as np

from wavesleuth_devito.monitoring.detection import CORRECTION, WIDTH, Detector, Scanner
from wavesleuth_devito.monitoring.environment import anomaly
from wavesleuth_devito.monitoring.imaging import Imager
from wavesleuth_devito.monitoring.observations import Recorder, repeat_settings

from . import write


def draw(split, index):
    """Keep all calibration and evaluation streams distinct from development."""
    rng = np.random.default_rng([84219 if split == 0 else 61583, split, index])
    center = tuple(rng.uniform([15., 13.], [33., 27.]))
    settings = repeat_settings(rng)
    return rng, center, settings


def trial(recorder, split, index, peak, kind="plume", stress=False):
    """Each pair has fresh errors in both surveys. Coordinates are reserved for scoring."""
    rng, center, settings = draw(split, index)
    if stress:
        settings = replace(settings, source_depth=.12, receiver_depth=.15, bandwidth=.004)
    change = anomaly(recorder.config, kind, amplitude=peak/1000, center=center)
    return recorder.measure(change, settings, rng), center


def develop(out):
    """Choose among eight scans using only paired development examples."""
    imager, recorder = Imager(), Recorder()
    candidates = {w: Scanner(imager, w) for w in (2., 4.)}
    scores = {(w, m): [] for w in candidates for m in ("raw", "calibrate", "project", "joint")}
    for i in range(160):
        peak = 0 if i < 80 else (12 if i < 120 else 25)
        pair, _ = trial(recorder, 0, i, peak, kind="broad" if i%4 == 0 else "plume")
        for (width, method), values in scores.items():
            values.append(candidates[width].scan(pair, method).score)
    rows = []
    for (width, method), values in scores.items():
        differences = np.subtract.outer(values[80:], values[:80])
        auc = np.mean((differences > 0) + .5*(differences == 0))
        rows.append(dict(width=width, method=method, auc=auc))
    write(out/"development.csv", rows)
    print(*sorted(rows, key=lambda x: -x["auc"]), sep="\n")


def wilson(hits, n):
    z = 1.959963984540054
    p = hits/n
    centre = (p+z*z/(2*n))/(1+z*z/n)
    half = z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return (0. if hits == 0 else centre-half), (1. if hits == n else centre+half)


PEAKS = (2, 4, 6, 8, 10, 12, 15, 20, 30, 50, 80)


def evaluate(out):
    imager, recorder = Imager(), Recorder()
    scanner = Scanner(imager, WIDTH)
    # Use every null pair, including any low-coverage cases. Abstention
    # at evaluation can only reduce the unconditional rejection rate.
    calibration = [scanner.scan(trial(recorder, 1, i, 0)[0], CORRECTION).score for i in range(499)]
    write(out/"unchanged.csv", [dict(repeat=i, score=s) for i, s in enumerate(calibration)])
    detector = Detector(scanner, CORRECTION, calibration)
    cases = [("unchanged", 0, 800)]
    cases.extend(("plume", a, 250) for a in PEAKS)
    cases.extend([("broad", 5, 200), ("broad", 15, 200), ("shifted_null", 0, 400),
                  ("shifted_plume", 20, 200)])
    rows, summary = [], []
    for group, (kind, peak, n) in enumerate(cases):
        for i in range(n):
            pair, center = trial(recorder, 2+group, i, peak,
                                 kind="broad" if kind == "broad" else "plume",
                                 stress=kind.startswith("shifted"))
            result = detector.decide(pair)
            distance = None
            if result.location is not None and peak and kind != "broad":
                distance = float(np.linalg.norm(np.subtract(result.location, center)))
            rows.append(dict(case=kind, peak_m_s=peak, repeat=i, outcome=result.outcome,
                             score=result.score, p_value=result.p_value, location_error_m=distance))
        batch = rows[-n:]
        hits = sum(r["outcome"] == "detected" for r in batch)
        low, high = wilson(hits, n)
        loc = [r["location_error_m"] for r in batch if r["location_error_m"] is not None]
        row = dict(case=kind, peak_m_s=peak, trials=n, detected=hits,
                   inconclusive=sum(r["outcome"] == "inconclusive" for r in batch),
                   fraction=hits/n, lower95=low, upper95=high, located=len(loc),
                   median_m=None, median_low=None, median_high=None, within_5m=None)
        if loc:
            # Resample detected pairs only. Also report a joint success
            # fraction with all trials, including missed detections.
            rng = np.random.default_rng([3873, group])
            medians = np.median(rng.choice(loc, (2000, len(loc))), axis=1)
            row.update(median_m=np.median(loc), median_low=np.quantile(medians, .025),
                       median_high=np.quantile(medians, .975), within_5m=sum(e <= 5 for e in loc)/n)
        summary.append(row)
        print(kind, peak, hits, n, row["inconclusive"], row["median_m"], flush=True)
    write(out/"evaluation.csv", rows)
    write(out/"operating.csv", summary)
    margin = sqrt(log(2*len(PEAKS)/.05)/(2*250))
    for delta in (0., margin):
        reliable = [r["peak_m_s"] for r in summary if r["case"] == "plume" and r["fraction"]-delta >= .80]
        print("80% power, margin", delta, "first tested peak", min(reliable, default=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/benchmarks/monitoring"))
    parser.add_argument("--stage", choices=("develop", "evaluate", "both"), default="both")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage != "evaluate":
        develop(args.out_dir)
    if args.stage != "develop":
        evaluate(args.out_dir)


if __name__ == "__main__":
    main()
