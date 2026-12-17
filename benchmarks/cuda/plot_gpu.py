"""Plot the end-to-end crossover and observed spread from compare_gpu.py."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path, nargs="?", default=Path(__file__).resolve().parents[1] / "results/cuda/comparison.csv")
parser.add_argument("--out", type=Path, default=Path("runs/benchmarks/crossover.png"))
args = parser.parse_args()
args.out.parent.mkdir(parents=True, exist_ok=True)
with args.source.open() as stream:
    rows = [r for r in csv.DictReader(stream) if r["case"].startswith("n")]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True, layout="constrained")
fig.suptitle("Warm forward calls on the RTX 4070 Laptop GPU and Core Ultra 9 185H",
             weight="bold", color="#142e44", fontsize=13)
for ax, steps in zip(axes, ("48", "120")):
    cases = [r for r in rows if r["steps"] == steps]
    side = sorted({int(r["nx"]) for r in cases})
    for name, label, color, marker in (
        ("cpu", "Fastest tested CPU", "#8b458a", "s"),
        ("cuda-baseline", "CUDA baseline", "#bc530c", "^"),
        ("cuda", "Optimised CUDA", "#046b79", "o"),
    ):
        data = [min((r for r in cases if int(r["nx"]) == n and
                     (r["backend"] == name or (name == "cpu" and not r["backend"].startswith("cuda")))),
                    key=lambda r: float(r["median_ms"])) for n in side]
        x, y = side, [float(r["median_ms"]) for r in data]
        ax.fill_between(x, [float(r["q1_ms"]) for r in data], [float(r["q3_ms"]) for r in data],
                        color=color, alpha=.15, linewidth=0)
        ax.plot(x, y, label=label, lw=1.8, color=color, marker=marker, ms=4)
    ax.set_title(steps + " time steps", loc="left", fontsize=11)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.axvspan(128, 192, color="#8d9caf", alpha=.15, lw=0)
    ax.text(157, 235, "128–192", ha="center", fontsize=8, color="#40516a")
    ax.set_xticks(side[::2], [str(n) for n in side[::2]])
    ax.set_yticks([.1, 1, 10, 100], [".1", "1", "10", "100"])
    ax.set_ylim(.04, 450)
    ax.set_xlabel("Nodes per side")
    ax.grid(axis="y", color="#d6dfe7")
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(which="both", length=0, pad=6)
axes[0].set_ylabel("Median time per call (ms)")
axes[0].legend(loc="upper left", frameon=False, fontsize=8, bbox_to_anchor=(0, .98))
fig.savefig(args.out, dpi=150)
