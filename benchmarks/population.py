"""Time fresh, uncached native populations with controlled survey and execution changes."""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
import math
import random
from statistics import median, quantiles
import sys
from time import perf_counter_ns

import numpy as np
import wavesleuth_native as native


@dataclass(frozen=True)
class Problem:
    side: int = 52
    steps: int = 96
    sources: int = 3
    receivers: int = 10
    count: int = 16
    bits: int = 32


@dataclass(frozen=True)
class Plan:
    strategy: str
    threads: int
    batch_size: int = 16
    memory_kib: int = 256 * 1024

    @property
    def backend(self):
        return {"serial": "optimized", "batched": "cuda"}.get(self.strategy, "openmp")


def sweep():
    base = Problem()
    # Hold batch capacity fixed when changing the number of requested models.
    for problem in [base, *(replace(base, **{axis: v}) for axis, values in (
        ("side", [32, 104]), ("steps", [48, 192]), ("sources", [1, 6]),
        ("receivers", [1, 128]), ("count", [1, 2, 4, 8]), ("bits", [64]),
    ) for v in values)]:
        plans = [Plan("serial", 1), Plan("batched", 1)]
        for mode in ("candidates", "shots", "spatial", "hybrid"):
            threads = (1, 2, 4, 8) if problem == base else (4,)
            plans.extend(Plan(mode, team) for team in threads)
        if problem == base:
            for p in (Plan("candidates", 4), Plan("batched", 1)):
                plans.extend(replace(p, batch_size=b) for b in (1, 2, 4, 8))
                plans.extend(replace(p, memory_kib=k) for k in (256, 512, 1024))
        yield "axis", problem, plans

    # Four single-source problems with the same number of dense point updates.
    for n in (52, 104, 208, 416):
        count = (416 // n)**2
        plans = [Plan("serial", 1, count), Plan("batched", 1, count)]
        plans.extend(Plan(mode, 4, count) for mode in ("candidates", "spatial", "hybrid"))
        yield "equal", replace(base, side=n, sources=1, count=count), plans


def survey(problem, backends, *, save=False):
    n, g, nr = problem.side, problem.sources, problem.receivers
    mid = n // 2

    def ring(count, radius, phase):
        angles = phase + np.arange(count) * (2 * np.pi / count)
        return list(zip(mid + radius * np.cos(angles), mid + radius * np.sin(angles)))

    constructor = native.Forward32 if problem.bits == 32 else native.Forward64
    dtype = np.float32 if problem.bits == 32 else np.float64
    config = dict(shape=(n, n), extent=(n-1, n-1), dt=0.25, nt=problem.steps + 2,
                  frequency=0.1875, space_order=4, boundary="sponge", sponge_width=6,
                  sponge_strength=8., sources=ring(g, 5., 0.37), receivers=ring(nr, 6.25, 0.14),
                  shot_mode="sequential", save_wavefield=save)
    solvers = {name: constructor(**config, execution=name) for name in sorted(backends)}
    # Dyadic coordinates and unit spacing avoid marginal changes of mask at FP32.
    x, z = np.ogrid[:n, :n]
    radius = 4.125
    truth = (x - mid - 0.25)**2 + (z - mid + 0.625)**2 <= radius**2
    speed = np.full((n, n), 1.5, dtype=dtype)
    background = solvers["optimized"].propagate(speed)[0]
    speed[truth] = 2.2
    observed = solvers["optimized"].propagate(speed)[0]
    if not np.any(observed != background):
        raise RuntimeError("No observable scattered field")
    ids = (37 * np.arange(problem.count) + 3) % 64
    rows = np.array([[mid + i%8 - 3.5, mid + i//8 - 3.5, radius, 2.2] for i in ids])
    masks = {np.packbits((x-cx)**2 + (z-cz)**2 <= r*r).tobytes() for cx, cz, r, _ in rows}
    if len(masks) != problem.count:
        raise RuntimeError("Two different parameters produced the same medium")
    return solvers, observed, background, rows


def count_subnormals(problem):
    """Untimed check of the wave fronts in the single-source, equal-work family."""
    solvers, _, _, rows = survey(problem, {"optimized"}, save=True)
    x, z = np.ogrid[:problem.side, :problem.side]
    tiny = np.finfo(np.float32).tiny
    small = total = 0
    for cx, cz, radius, speed in rows:
        grid = np.where((x-cx)**2 + (z-cz)**2 <= radius**2, speed, 1.5).astype(np.float32)
        frames = solvers["optimized"].propagate(grid)[2]
        small += np.count_nonzero((frames != 0) & (np.abs(frames) < tiny))
        total += frames.size
    return problem.side, problem.count, total, small


def verify_traffic(observed, plan, stats):
    copies = (stats["setup_h2d"], stats["h2d"], stats["d2h"])
    if plan.backend == "cuda":
        # One inclusion (four field scalars) up and two doubles back per
        # candidate. Return the error flag once per chunk, with no traces.
        count = stats["unique"]
        expected = (stats["setup_h2d"], 4 * observed.itemsize * count,
                    16 * count + 4 * stats["batches"])
        if copies != expected or copies[0] < 2 * observed.nbytes:
            raise RuntimeError(f"Incorrect GPU transfer count: {copies}")
    elif any(copies):
        raise RuntimeError(f"Unexpected CPU transfers: {copies}")


def run(inputs, plan):
    solvers, observed, background, rows = inputs
    solver = solvers[plan.backend]
    start = perf_counter_ns()
    session = solver.circles(observed, background, 1.5, strategy=plan.strategy, threads=plan.threads,
                             batch_size=plan.batch_size, memory_bytes=plan.memory_kib * 1024)
    ready = perf_counter_ns()
    result = session.evaluate(rows, metric="l2")
    end = perf_counter_ns()
    stats = result["stats"]
    verify_traffic(observed, plan, stats)
    count = len(rows)
    cap = stats["capacity"]
    if not (stats["requested"] == stats["evaluated"] == stats["unique"] == count
            and stats["cache_hits"] == 0 and stats["simulations"] == count * len(observed)
            and 0 < cap <= plan.batch_size and stats["batches"] == math.ceil(count / cap)
            and 0 < stats["workspace_bytes"] <= plan.memory_kib * 1024
            and result["traces"].size == 0):
        raise RuntimeError(f"Wrong budget or capacity: {stats}")
    return result, dict(setup_ms=(ready-start)/1e6, evaluate_ms=(end-ready)/1e6,
                        first_ms=(end-start)/1e6, **stats)


def compare(result, reference):
    errors = {}
    for field in ("l2", "correlation"):
        scores = result[field]
        if not np.all(np.isfinite(scores)):
            raise RuntimeError(f"Nonfinite {field}")
        np.testing.assert_allclose(scores, reference[field], rtol=2e-11, atol=2e-13)
        errors[f"max_{field}_error"] = np.max(np.abs(scores - reference[field]))
    np.testing.assert_array_equal(result["ranking"], np.argsort(result["l2"], kind="stable"))
    np.testing.assert_array_equal(result["ranking"], reference["ranking"])
    return errors


def measure(problem, plans, rng):
    inputs = survey(problem, {"optimized", *(p.backend for p in plans)})
    reference, _ = run(inputs, Plan("serial", 1, plans[0].batch_size))
    for plan in plans:
        if plan.strategy == "serial":
            continue
        compare(run(inputs, plan)[0], reference)
    samples = {p: [] for p in plans}
    order = plans.copy()
    for _ in range(5):
        rng.shuffle(order)
        for plan in order:
            result, data = run(inputs, plan)
            samples[plan].append(data | compare(result, reference))
    for plan in plans:
        draws = samples[plan]
        times = [d["evaluate_ms"] for d in draws]
        q1, middle, q3 = quantiles(times, method="inclusive")
        row = asdict(problem) | asdict(plan)
        for key in draws[0]:
            values = [d[key] for d in draws]
            if key.endswith("_ms"):
                row[key] = round(median(values), 6)
            elif key.endswith("_error"):
                row[key] = max(values)
            elif len(set(values)) == 1:
                row[key] = values[0]
            else:
                raise RuntimeError(f"Inconsistent accounting for {key}")
        best = int(reference["ranking"][0])
        cx, cz = inputs[-1][best, :2] - problem.side // 2
        row.update(best=best, best_l2=reference["l2"][best],
                   center_error=round(math.hypot(cx-0.25, cz+0.625), 6),
                   candidates_s=round(problem.count * 1000 / middle, 3),
                   simulations_s=round(row["simulations"] * 1000 / middle, 3),
                   q1_ms=q1, q3_ms=q3)
        row.update({f"run{i+1}_ms": t for i, t in enumerate(times)})
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu-only", action="store_true")
    mode.add_argument("--gpu-block", action="store_true", help="Exclude interleaved CPU timings")
    mode.add_argument("--subnormals", action="store_true", help="Count subnormals in saved frames")
    parser.add_argument("--quick", action="store_true", help="Run only the first problem and six strategies")
    args = parser.parse_args()
    if args.subnormals:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["side", "count", "samples", "subnormals"])
        for group, problem, _ in sweep():
            if group == "equal":
                writer.writerow(count_subnormals(problem))
        return
    rng = random.Random(4089)
    writer = None
    for group, problem, plans in sweep():
        if args.quick:
            plans = [p for p in plans if p.batch_size == 16 and p.memory_kib == 256*1024
                     and (p.threads == 4 or p.strategy in ("serial", "batched"))]
        if args.cpu_only:
            plans = [p for p in plans if p.backend != "cuda"]
        if args.gpu_block:
            plans = [p for p in plans if p.backend == "cuda"]
        print(group, problem, file=sys.stderr, flush=True)
        for data in measure(problem, plans, rng):
            row = {"group": group, **data}
            if writer is None:
                writer = csv.DictWriter(sys.stdout, row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
        sys.stdout.flush()
        if args.quick:
            break


if __name__ == "__main__":
    main()
