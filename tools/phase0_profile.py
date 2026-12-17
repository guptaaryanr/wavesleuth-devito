"""Measure v1's real challenge path on a serial Devito CPU, without solver edits.

Run in a fresh process with an empty TMPDIR for a cold JIT. Timings are
inclusive unless explicitly differenced. See docs/phase0 for interpretation.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from wavesleuth_devito import cellmask, challenge, inversion, simulation
from wavesleuth_devito.release import DEFAULT_RELEASE_CHALLENGES
from wavesleuth_devito.world import velocity_model_from_world


@contextmanager
def measure():
    """Time actual calls, including nested calls. Restore every hook on exit."""
    from devito import Operator
    from devito.arch.compiler import Compiler
    from devito.types.dense import DiscreteFunction

    stats = Counter()
    with ExitStack() as hooks:
        def watch(owner, method, label, record=None):
            original = getattr(owner, method)

            def timed(*args, **kwargs):
                start = perf_counter()
                result = original(*args, **kwargs)
                stats[label + "_ms"] += 1000 * (perf_counter() - start)
                if record:
                    record(args, result)
                return result

            hooks.enter_context(patch.object(owner, method, timed))

        def allocation(args, result):
            stats["field_allocations"] += 1
            stats["field_bytes"] += int(args[0]._data.nbytes)

        def engine_built(args, result):
            timers = args[0].solver.operator._profiler.py_timers
            stats["lowering_ms"] += 1000 * timers["op-compile"]

        def compile_event(args, result):
            stats["compiles" if result[0] else "jit_hits"] += 1
            # Reject a changed section mapping before labeling its timings.
            for i, token in enumerate(("damp[", "src[time]", "rec[time]")):
                section = args[2].partition(f"START(section{i})")[2].split("STOP(")[0]
                if token not in section:
                    raise RuntimeError("Inspect generated C before interpreting section timers")

        def operator_event(args, result):
            stats["shots"] += 1
            timers = args[0]._profiler.py_timers
            stats["c_call_ms"] += 1000 * timers["apply"]
            stats["arguments_ms"] += 1000 * (
                timers["arguments-preprocess"] + timers["arguments-postprocess"]
            )
            sections = {key.name: entry.time for key, entry in result.items()}
            if len(sections) != 3:
                raise RuntimeError("Expected three serial CPU sections")
            for i, name in enumerate(("stencil", "injection", "sampling")):
                stats[name + "_ms"] += 1000 * sections[f"section{i}"]

        watch(DiscreteFunction, "_create_data", "field_allocation", allocation)
        watch(Compiler, "jit_compile", "compiler", compile_event)
        watch(Operator, "_jit_compile", "jit")
        watch(Operator, "apply", "operator", operator_event)
        watch(simulation.ForwardTraceEngine, "__init__", "engine_build", engine_built)
        watch(simulation.ForwardTraceEngine, "run", "engine_run")
        watch(simulation, "save_run_npz", "save_npz")
        watch(challenge, "simulate_world", "observation")
        for method in ("grid_search_circle", "grid_search_ellipse", "greedy_cell_search_mask_blocks"):
            watch(challenge, method, "inversion")
        for module in (cellmask, inversion):
            watch(module, "trace_mismatch", "objective")
            watch(module, "load_run_npz", "load_npz")
            watch(module, "save_json", "save_reconstruction")
        for method in ("world_with_circle_candidate", "world_with_ellipse_candidate",
                       "velocity_model_from_world"):
            watch(inversion, method, "candidate_model")
        watch(cellmask, "velocity_model_from_mask_blocks_candidate", "candidate_model")
        watch(challenge, "generate_html_report", "report")
        for method in ("visualize_world", "visualize_run", "visualize_reconstruction",
                       "visualize_mask_blocks_reconstruction", "visualize_uncertainty"):
            watch(challenge, method, "figures")
        start = perf_counter()
        yield stats
        stats["wall_ms"] = 1000 * (perf_counter() - start)
        stats["shot_overhead_ms"] = stats["engine_run_ms"] - stats["operator_ms"]
        stats["dispatch_ms"] = stats["operator_ms"] - stats["jit_ms"] - stats["c_call_ms"]
        for key in stats:
            if key.endswith("_ms"):
                stats[key] = round(stats[key], 3)


def profile_challenge(name, directory):
    with measure() as stats:
        summary = challenge.run_challenge(name, out_dir=directory, quiet=True)
    budget = summary["challenge_score"]
    expected = (1 + budget["n_forward_runs"]) * budget["n_sources"]
    if stats["shots"] != expected or stats["compiles"] + stats["jit_hits"] != 2:
        raise RuntimeError(f"Unexpected operator counts for {name}: {stats}")
    stats["iou"] = summary["physical_score"]["iou"]
    return stats


def profile_forward(n, nt, repeat):
    """Cost probe with nt * dt = 0.54, same three shots, no plotting or search."""
    world, _ = challenge.make_challenge_world("circle-easy")
    world["grid"].update(nx=n, nz=n)
    world["simulation"].update(nt=nt, dt=0.54 / nt)
    velocity = velocity_model_from_world(world)
    engine = simulation.ForwardTraceEngine(world, quiet=True)
    first = engine.run(velocity).receiver_traces
    if not np.isfinite(first).all() or not np.any(first):
        raise RuntimeError("Invalid warm-up traces")
    runs = []
    for _ in range(repeat):
        with measure() as stats:
            traces = engine.run(velocity).receiver_traces
        np.testing.assert_array_equal(traces, first)
        if stats["shots"] != 3 or stats["jit_ms"] or stats["field_allocations"]:
            raise RuntimeError("Expected three shots with reused operators and fields")
        runs.append(stats)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=3, help="number of warm samples")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")

    start = perf_counter()
    import devito
    config = devito.configuration
    if config["language"] != "C" or config["mpi"] or config["profiling"] != "basic":
        parser.error("Use the default serial C backend with basic profiling")
    results = {
        "devito_import_ms": round(1000 * (perf_counter() - start), 3),
        "python": platform.python_version(), "numpy": np.__version__, "devito": devito.__version__,
        "platform": str(config["platform"]), "cflags": config["compiler"].cflags,
        "threads": {k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        results["first_circle"] = profile_challenge("circle-easy", path / "first")
        warm = {name: [] for name in DEFAULT_RELEASE_CHALLENGES}
        for sample in range(args.repeat):
            for name in warm:
                print(f"Sample {sample + 1}: {name}", file=sys.stderr)
                warm[name].append(profile_challenge(name, path / str(sample) / name))
        results["challenges"] = warm
        results["reused_engine"] = {
            f"{n}x{n}x{nt}": profile_forward(n, nt, args.repeat)
            for n, nt in [(52, 360), (512, 1800)]
        }
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
