"""Plot the matched-budget and expanded-budget parts of the challenge study."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=Path(__file__).resolve().parents[1] / "results/inversion/challenge.csv")
    parser.add_argument("--out", type=Path, default=Path("runs/benchmarks/challenge.png"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.source.open() as file:
        rows = list(csv.DictReader(file))
    default = [r for r in rows if r["grid"] == "5" and r["refinement"] == "1"]
    trials = [r for r in rows if r["method"] == "batched"]
    labels = {"optimized": "Serial CPU", "cuda": "Individual CUDA",
              "candidates": "4 CPU workers", "batched": "Batched CUDA"}
    teal, blue, ochre, ink = "#007768", "#395395", "#b45617", "#233349"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.titlecolor": ink})
    figure, (time, quality) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for ax in (time, quality):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
    time.set_title("A   Same 50 solves, different execution", loc="left", fontweight="bold", pad=15)
    time.grid(axis="x", color="#dde4eb")
    time.set_yticks(range(len(default)), [labels[r["method"]] for r in default])
    time.invert_yaxis()
    for offset, field, label, color in ((-.18, "search_ms", "Search", teal),
                                        (.18, "full_ms", "Whole challenge", blue)):
        bars = time.barh([i+offset for i in range(len(default))],
                         [float(r[field]) for r in default], height=.29, label=label, color=color)
        time.bar_label(bars, fmt="%.0f", padding=4, fontsize=9)
    time.set(xlim=(0, 1.2 * max(float(r["full_ms"]) for r in default)), xlabel="Median wall time (ms)")
    quality.set_title("B   More solves, same search algorithm", loc="left", fontweight="bold", pad=15)
    quality.grid(axis="y", color="#dde4eb")
    for key, value, color, marker, label in (("grid", "5", teal, "o", "More refinements"),
                                              ("refinement", "1", ochre, "s", "Wider grids")):
        subset = [r for r in trials if r[key] == value]
        quality.plot([int(r["forward_runs"]) for r in subset], [float(r["iou"]) for r in subset],
                     lw=2, color=color, marker=marker, markersize=7, label=label)
    ticks = [int(r["forward_runs"]) for r in trials]
    quality.set(xscale="log", xticks=ticks, xticklabels=ticks, ylim=(.78, 1.01),
                yticks=[.8, .85, .9, .95, 1], xlabel="Forward solves including background (log scale)",
                ylabel="Intersection over union")
    quality.xaxis.set_minor_locator(NullLocator())
    for ax in (time, quality):
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncols=2, frameon=False)
    figure.savefig(args.out, dpi=160)


if __name__ == "__main__":
    main()
