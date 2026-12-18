"""Reduce per-repetition MPI measurements and check the partition cost model."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np


def breakdown(path):
    runs = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["problem"], row["method"], row["scaling"], int(row["ranks"]),
                   int(row["threads"]), row["placement"])
            runs[key].append(row)
    for key, rows in runs.items():
        if sorted(int(r["repeat"]) for r in rows) != list(range(len(rows))):
            raise ValueError(f"Incomplete or repeated trials for {key}")
        problem, method, scaling, ranks, threads, placement = key
        control = "unbound" if placement == "unbound" else "cores"
        # The reverse-order controls intentionally omit some one-rank jobs.
        base = runs.get((problem, method, scaling, 1, 1, control))

        def series(field, batch=rows):
            return np.array([float(r[field]) for r in batch])

        wall = series("wall_s")
        t = np.median(wall)
        t1 = np.median(series("wall_s", base)) if base else None
        workers = ranks*threads
        speedup = t1/t if base and scaling == "strong" else None
        efficiency = None
        if base:
            efficiency = speedup/workers if scaling == "strong" else t1/t
        predict = None
        if base and scaling == "strong" and threads == 1 and placement == control:
            if problem == "ensemble":
                count = int(rows[0]["tasks"])
                order = np.arange(count)
                costs = np.where(order < 3*count//4, 1, 5)
                loads = (np.array_split(costs, ranks) if method == "block"
                         else [costs[i::ranks] for i in range(ranks)])
                predict = t1*max(map(sum, loads))/sum(costs)
            elif problem in ("gradient", "inverse"):
                shots = int(rows[0]["tasks"])
                predict = t1*((shots+ranks-1)//ranks)/shots
            else:
                # Calibrate one exposed face on the two-rank blocking pair.
                pair = runs.get((problem, "blocking", scaling, 2, 1, control))
                if pair:
                    faces = min(2, ranks-1)
                    send = faces*np.median(series("mean_halo_s", pair))
                    predict = (t1/ranks + send if method == "blocking" else max(t1/ranks, send))
        yield dict(problem=problem, method=method, scaling=scaling, ranks=ranks,
                   threads=threads, placement=placement, repetitions=len(rows),
                   median_ms=1.e3*t, min_ms=1.e3*min(wall), max_ms=1.e3*max(wall),
                   speedup=speedup, efficiency=efficiency,
                   prediction_ms=None if predict is None else 1.e3*predict,
                   imbalance=np.median(series("max_work_s")/series("mean_work_s"))-1.,
                   mpi_fraction=np.median((series("mean_collective_s")+series("mean_halo_s"))/wall),
                   barrier_ms=np.median(series("max_barrier_s"))*1.e3,
                   peak_mib=max(series("max_rss_KiB"))/1024, workspace_mib=max(series("max_workspace_B"))/2**20,
                   relative_error=max(series("relative_error")))


def plot(rows, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), layout="constrained")
    series = [("ensemble", "cyclic", "Ensemble", "#008077", "o"),
              ("gradient", "full", "Gradient", "#35579a", "s"),
              ("inverse", "full", "CG solve", "#bb521f", "D"),
              ("medium", "overlap", "Slabs", "#793f83", "^")]
    for ax, study in zip(axes, ("strong", "weak")):
        ranks = set()
        for case, mode, label, color, marker in series:
            curve = sorted((r for r in rows if r["problem"] == case and r["method"] == mode
                            and r["scaling"] == study and r["placement"] in ("cores", "unbound")
                            and r["threads"] == 1), key=lambda r: r["ranks"])
            if not curve:
                continue
            x = [r["ranks"] for r in curve]
            ranks.update(x)
            y = np.array([r["speedup"] if study == "strong" else 100*r["efficiency"] for r in curve])
            ax.plot(x, y, label=label, color=color, marker=marker, markersize=5, linewidth=1.8)
        ax.set_xticks(sorted(ranks))
        if study == "strong":
            ax.plot([1,max(ranks)], [1,max(ranks)], "--", color="#617381", linewidth=.9)
        else:
            ax.axhline(100, ls="--", color="#617381", linewidth=.9)
        ax.set_ylim(bottom=0.)
        ax.set_xlabel("MPI ranks on one node")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dce4ea")
    axes[0].set_title("A   Fixed total work", loc="left", weight="bold")
    axes[0].set_ylabel("Speedup over one rank")
    axes[1].set_title("B   Fixed input size per rank", loc="left", weight="bold")
    axes[1].set_ylabel("Weak scaling efficiency (%)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.savefig(output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path("runs/benchmarks/mpi")
    parser.add_argument("--input", type=Path, default=default/"scaling.csv")
    parser.add_argument("--out-dir", type=Path, default=default)
    args = parser.parse_args()
    fields = ("problem", "method", "scaling", "ranks", "threads", "placement")
    table = sorted(breakdown(args.input), key=lambda row: tuple(row[name] for name in fields))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir/"summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    if {row["scaling"] for row in table} == {"strong", "weak"} and all(
            row["efficiency"] is not None for row in table):
        plot(table, args.out_dir/"scaling.png")
