"""Rare false alarms under imperfect crosswell repeatability, one complete pair per task."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile
from zlib import error as CompressionError

import numpy as np

from benchmarks import write
from wavesleuth_devito.monitoring import detection, environment, imaging, observations

from . import detection as experiments

# Cohorts, counts and peak speed decreases in m/s. Keep the nominal scan frozen.
CASES = (("calibration", 19999, 0), ("nominal", 20000, 0), ("source", 4000, 0),
         ("plume10", 4000, 10), ("plume15", 4000, 15))
TOTAL = sum(n for _, n, _ in CASES)
LEVELS = (50, 10, 1)  # per thousand surveys


def observe(index, recorder, scanner):
    """Use global experiment indices only. Truth steers generation, never the scan."""
    for split, (case, count, peak) in enumerate(CASES, 4001):
        if index < count:
            rng, center, settings = experiments.draw(split, index)
            if case == "source":
                settings = replace(settings, source_depth=.033)
            change = environment.anomaly(recorder.config, "plume", amplitude=peak/1000, center=center)
            pair = recorder.measure(change, settings, rng)
            score = scanner.scan(pair, detection.CORRECTION).score
            return score, float(detection.quality_issue(pair) is None)
        index -= count
    raise IndexError("Experiment outside the specified cohorts.")


def signature():
    """Reject stale checkpoints when the compiled solver or experiment changes."""
    import wavesleuth_native

    h = sha256(np.__version__.encode())
    for module in (wavesleuth_native, experiments, detection, environment, imaging, observations):
        h.update(Path(module.__file__).read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def valid(data, count):
    return (data.shape == (count, 2) and data.dtype == np.float64 and np.isfinite(data).all()
            and np.isin(data[:, 1], [0., 1.]).all())


def save(path, **arrays):
    """Publish one complete compressed archive by renaming on the same filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".tmp.npz")
    np.savez_compressed(staging, **arrays)
    staging.replace(path)


def cached(path, first, count, key):
    try:
        with np.load(path, allow_pickle=False) as previous:
            if previous["first"].item() == first and previous["key"].item() == key:
                data = previous["data"]
                if valid(data, count):
                    return data
    except (OSError, ValueError, TypeError, EOFError, KeyError, BadZipFile, CompressionError):
        pass  # A missing, corrupt or incompatible batch is computed again.
    return None


@contextmanager
def collective_status(mpi):
    """Report local preparation or I/O failures before entering the next MPI call."""
    try:
        yield
    except Exception:
        mpi.agree(False)
        raise
    else:
        mpi.agree(True)


def simulate(mpi, out, batch, limit, schedule):
    """Resume on any rank count. Only rank zero touches the output filesystem."""
    root = mpi.rank == 0
    mpi.barrier()
    start = perf_counter()
    with collective_status(mpi):
        if root:
            key = signature()
            rows = np.empty((limit, 2))
            produced = 0
    recorder = scanner = None

    def task(index):
        nonlocal recorder, scanner
        if scanner is None:
            recorder = observations.Recorder()
            scanner = detection.Scanner(imaging.Imager(), detection.WIDTH)
        return observe(index, recorder, scanner)

    for first in range(0, limit, batch):
        count = min(limit-first, batch)
        path = out/"rare-chunks"/f"{first:05d}.npz"
        with collective_status(mpi):
            data = cached(path, first, count, key) if root else None
        if not mpi.broadcast(data is not None):
            data = mpi.run(count, 2, task, first=first, schedule=schedule)
            with collective_status(mpi):
                if root:
                    if not valid(data, count):
                        raise ValueError("Invalid score batch.")
                    save(path, first=first, key=key, data=data)
                    produced += count
        if root:
            rows[first:first+count] = data
    mpi.barrier()
    if root:
        print(f"Ranks {mpi.size}, {produced} new and {limit-produced} cached pairs, "
              f"{perf_counter()-start:.3f} s, SHA-256 {sha256(rows.tobytes()).hexdigest()}", flush=True)
        return rows


def cutoff(calibration, level):
    """p <= level/1000 iff score strictly exceeds the k-th largest null score."""
    k = (len(calibration)+1)*level//1000
    return float(np.partition(calibration, -k)[-k]) if k else None


def estimates(data):
    if not valid(data, TOTAL):
        raise ValueError("Expected a finite score and a binary eligibility flag per survey.")
    groups = {}
    start = 0
    for case, count, _ in CASES:
        groups[case] = data[start:start+count]
        start += count
    calibration = groups.pop("calibration")[:, 0]
    rates, small = [], []
    for level in LEVELS:
        cut = cutoff(calibration, level)
        for case, group in groups.items():
            scores, eligible = group.T
            hits = int(np.count_nonzero((scores > cut) & (eligible > 0)))
            n = len(scores)
            low, high = experiments.wilson(hits, n)
            rates.append(dict(case=case, alpha=level/1000, cutoff=cut, trials=n, detected=hits,
                              vetoed=int(n-eligible.sum()), fraction=hits/n, lower95=low, upper95=high))
        scores, eligible = groups["nominal"].T
        for i, catalog in enumerate(calibration[:40*499].reshape(40, 499)):
            cut = cutoff(catalog, level)
            hits = 0 if cut is None else int(np.count_nonzero((scores > cut) & (eligible > 0)))
            small.append(dict(catalog=i, alpha=level/1000, cutoff=cut, trials=len(scores),
                              detected=hits, fraction=hits/len(scores)))
    return rates, small


def figure(path, rates):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    for ax, series in zip(axes, (("nominal", "source"), ("plume10", "plume15"))):
        for case, shift, color in zip(series, (-.08, .08), ("#067c73", "#bc521e")):
            rows = [r for r in rates if r["case"] == case]
            x = np.arange(len(rows)) + shift
            p, lo, hi = (100*np.array([r[k] for r in rows]) for k in ("fraction", "lower95", "upper95"))
            label = {"nominal": "2.2 cm", "source": "3.3 cm", "plume10": "10 m/s", "plume15": "15 m/s"}[case]
            ax.errorbar(x, p, yerr=[p-lo, hi-p], fmt="o", capsize=4, color=color, label=label)
        ax.set_xticks(range(len(LEVELS)), [f"{a/10:g}%" for a in LEVELS])
        ax.set_xlim(-.4, len(LEVELS)-.6)
        ax.set_xlabel("Per-survey significance level")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dce4ea")
    axes[0].set_title("A   Unchanged rock", loc="left", weight="bold")
    axes[0].set_yscale("log")
    axes[0].set_yticks([.1, 1., 10.], ["0.1", "1", "10"])
    axes[0].set_ylabel("False alarms (%)")
    axes[0].legend(title="Source depth SD", frameon=False)
    axes[1].set_title("B   Plume, nominal instruments", loc="left", weight="bold")
    axes[1].set_ylabel("Detection probability (%)")
    axes[1].set_ylim(58, 102)
    axes[1].legend(title="Peak speed loss", frameon=False)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/benchmarks/monitoring"))
    parser.add_argument("--scores", type=Path, help="Analyse saved scores in a single process without MPI.")
    parser.add_argument("--batch", type=int, default=500, help="Pairs per atomic checkpoint.")
    parser.add_argument("--limit", type=int, default=TOTAL, help="Stop after this many pairs for a partial run.")
    parser.add_argument("--schedule", choices=("cyclic", "block"), default="cyclic")
    args = parser.parse_args()
    out = args.out_dir
    if args.scores:
        with np.load(args.scores, allow_pickle=False) as archive:
            data = archive["data"]
    else:
        if not 1 <= args.limit <= TOTAL or args.batch <= 0:
            parser.error("Use a positive batch size and a limit within the study.")
        import wavesleuth_mpi as mpi

        data = simulate(mpi, out, args.batch, args.limit, args.schedule)
        if mpi.rank or args.limit < TOTAL:
            return
        save(out/"rare-scores.npz", data=data)
    rates, small = estimates(data)
    out.mkdir(parents=True, exist_ok=True)
    write(out/"rare-events.csv", rates)
    write(out/"rare-calibration.csv", small)
    figure(out/"rare-events.png", rates)


if __name__ == "__main__":
    main()
