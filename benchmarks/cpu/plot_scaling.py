"""Render strong scaling from the summary produced by scaling.py."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path, nargs="?", default=Path(__file__).resolve().parents[1] / "results/cpu/speed.csv")
parser.add_argument("--out", type=Path, default=Path("runs/benchmarks/scaling.png"))
args = parser.parse_args()
args.out.parent.mkdir(parents=True, exist_ok=True)
with args.source.open() as stream:
    rows = [r for r in csv.DictReader(stream) if r["method"] == "openmp"]
fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey="row")
for col, bits in enumerate(("32", "64")):
    axes[0, col].set_title("Float" + bits, loc="left", weight="bold")
    for n, color, marker in [("64", "#8e5097", "o"), ("320", "#bf540a", "^"), ("2048", "#006a81", "s")]:
        case = [r for r in rows if r["bits"] == bits and r["n"] == n]
        teams = [int(r["threads"]) for r in case]
        for ax, key in zip(axes[:, col], ("speedup", "efficiency")):
            ax.plot(teams, [float(r[key]) for r in case], label=n + " × " + n,
                    lw=1.8, markersize=5, color=color, marker=marker)
    axes[0, col].set_ylim(-.08, 3.8)
    axes[1, col].set_ylim(-.03, 1.12)
    axes[1, col].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, col].set_xlabel("OpenMP workers")
    for ax in axes[:, col]:
        ax.set_xticks(teams)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", color="#dbe1e7")
        ax.axhline(1, ls="--", color="#68737b", lw=1, zorder=0)
        ax.tick_params(length=0, pad=6)
axes[0, 0].set_ylabel("Speedup over optimised serial")
axes[1, 0].set_ylabel("Parallel efficiency")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, .94))
fig.savefig(args.out, dpi=150)
