"""Test the more conservative two-population rule on fresh survey pairs."""

import argparse
import csv
from pathlib import Path

import numpy as np

from wavesleuth_devito.monitoring.detection import CORRECTION, WIDTH, Detector, Scanner
from wavesleuth_devito.monitoring.imaging import Imager
from wavesleuth_devito.monitoring.observations import Recorder

from . import write
from .detection import trial, wilson


def assess(out):
    scanner = Scanner(Imager(), WIDTH)
    recorder = Recorder()
    with (out/"unchanged.csv").open() as stream:
        nominal = [float(row["score"]) for row in csv.DictReader(stream)]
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
    plot(out, rows)


def plot(out, rows):
    import matplotlib.pyplot as plt

    with (out/"operating.csv").open() as f:
        nominal = [r for r in csv.DictReader(f) if r["case"] in ("unchanged", "plume")]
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/benchmarks/monitoring"))
    assess(parser.parse_args().out_dir)
