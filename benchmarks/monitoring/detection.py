"""Calibrate and evaluate nominal and displacement-aware monitoring on disjoint samples."""

import argparse
from dataclasses import replace
from math import log, sqrt
from pathlib import Path

import numpy as np

from benchmarks import write
from wavesleuth_devito.monitoring.detection import CORRECTION, WIDTH, Detector, Scanner
from wavesleuth_devito.monitoring.environment import anomaly
from wavesleuth_devito.monitoring.imaging import Imager
from wavesleuth_devito.monitoring.observations import Recorder, repeat_settings


def draw(split, index):
    """Use independent streams for each cohort and survey."""
    rng = np.random.default_rng([61583, split, index])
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

    return calibration, summary


def assess(out, nominal, summary):
    scanner = Scanner(Imager(), WIDTH)
    recorder = Recorder()
    stress = [scanner.scan(trial(recorder, 60, i, 0, stress=True)[0], CORRECTION).score for i in range(499)]
    write(out/"displaced.csv", [dict(repeat=i, score=s) for i, s in enumerate(stress)])
    detector = Detector(scanner, CORRECTION, nominal, stress_scores=stress)
    rows = []
    for group, (backend, moved, peaks) in enumerate((
        ("native", False, (0, 10, 20, 40, 60, 80, 100)),
        ("native", True, (0, 10, 20, 40, 60, 80, 100)),
        ("devito", False, (0, 80)),
    )):
        recorder = Recorder(backend=backend)
        for peak in peaks:
            n = (400 if peak == 0 else 160) if backend == "native" else 100
            split = 1000*(group+1)+peak
            detected = nominal_hits = ambiguous = 0
            distances = []
            for i in range(n):
                pair, centre = trial(recorder, split, i, peak, stress=moved)
                decision = detector.decide(pair)
                nominal_hits += decision.nominal_p is not None and decision.nominal_p <= .05
                detected += decision.outcome == "detected"
                ambiguous += decision.outcome == "inconclusive"
                if peak and decision.location is not None:
                    distances.append(float(np.linalg.norm(np.subtract(decision.location, centre))))
            low, high = wilson(detected, n)
            rows.append(dict(backend=backend, displaced=moved, peak_m_s=peak, split=split, trials=n,
                             nominal_detected=nominal_hits, detected=detected, inconclusive=ambiguous,
                             fraction=detected/n, lower95=low, upper95=high,
                             median_m=np.median(distances) if distances else None))
            print(backend, moved, peak, nominal_hits, detected, ambiguous, n, flush=True)
    write(out/"robustness.csv", rows)
    plot(out, rows, summary)


def plot(out, rows, summary):
    import matplotlib.pyplot as plt

    nominal = [r for r in summary if r["case"] in ("unchanged", "plume")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")

    def curve(ax, series, color, label):
        x, p, lo, hi = ([float(r[k]) for r in series] for k in ("peak_m_s", "fraction", "lower95", "upper95"))
        ax.fill_between(x, lo, hi, color=color, alpha=.15, linewidth=0)
        ax.plot(x, p, "o-", color=color, markersize=4, label=label)

    teal, rust = "#087b74", "#b64c1b"
    curve(axes[0], [r for r in nominal if float(r["peak_m_s"]) <= 20], teal, "Nominal repeats")
    axes[0].set_title("A   Nominal calibration", loc="left", weight="bold")
    axes[0].set_xticks(range(0, 21, 4))
    axes[0].set_ylabel("Fraction declared changed")
    axes[1].set_title("B   Both calibrations must agree", loc="left", weight="bold")
    for moved, color, label in [(False, teal, "Nominal repeats"), (True, rust, "Displaced repeats")]:
        curve(axes[1], [r for r in rows if r["backend"] == "native" and r["displaced"] == moved],
              color, label)
    for ax in axes:
        ax.set_ylim(-.03, 1.04)
        ax.set_xlabel("Peak speed decrease (m/s)")
        ax.axhline(.8, color="#728695", ls="--", lw=1)
        ax.grid(axis="y", color="#dce4ea")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right", frameon=False)
    fig.savefig(out/"operating.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/benchmarks/monitoring"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    calibration, summary = evaluate(args.out_dir)
    assess(args.out_dir, calibration, summary)


if __name__ == "__main__":
    main()
