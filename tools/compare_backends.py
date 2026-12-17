"""Check the two acoustic backends against each other and the independent dense model."""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import wavesleuth_native
from check_forward_contract import reference

from wavesleuth_devito.backends import ForwardConfig
from wavesleuth_devito.challenge import make_challenge_world
from wavesleuth_devito.simulation import ForwardTraceEngine
from wavesleuth_devito.world import make_default_world, velocity_model_from_world


def cases():
    for name in ("circle-easy", "ellipse-easy", "mask-cell-easy", "circle-limited-angle"):
        yield name, make_challenge_world(name)[0]
    rect = make_default_world()
    rect["grid"].update(nx=17, nz=13, extent_z=0.5)
    rect["medium"].update(background_velocity=1.5, anomaly_velocity=1.5)
    rect["simulation"].update(nt=100, dt=0.005, space_order=2, source_frequency=10.0,
                              boundary="sponge", sponge_width=3, sponge_strength=12.0)
    rect["acquisition"].update(
        sources=[{"x": 0.076, "z": 0.163}, {"x": 0.31, "z": 0.178}],
        receivers=[{"x": 0.08, "z": 0.16}, {"x": 0.39, "z": 0.18}, {"x": 0.75, "z": 0.28}],
    )
    yield "homogeneous-simultaneous", copy.deepcopy(rect)
    rect["simulation"].update(shot_mode="sequential", boundary="none")
    rect["acquisition"]["sources"] = rect["acquisition"]["sources"][:1]
    yield "homogeneous-single", rect


def discrepancy(observed, target, *, double=False):
    # Predefined scale and limits in docs/verification.md.
    np.testing.assert_equal(observed.shape, target.shape)
    delta = observed.astype(np.float64) - target.astype(np.float64)
    peak, norm = np.max(np.abs(target)), np.linalg.norm(target.astype(np.float64))
    if not peak > 0 or not norm > 0:
        raise AssertionError("Reference must have a measurable signal")
    absolute = float(np.linalg.norm(delta))
    maximum = float(np.max(np.abs(delta)))
    relative, scaled_peak = float(absolute / norm), float(maximum / peak)
    limit = 2e-11 if double else 5e-4
    if not (relative <= limit and scaled_peak <= 2 * limit):
        raise AssertionError(f"relative L2={relative}, scaled peak={scaled_peak}, norm limit={limit}")
    return dict(absolute_l2=absolute, relative_l2=relative, max_absolute=maximum, scaled_peak=scaled_peak)


def run_backend(world, backend, v, config):
    for save in (True, False):
        result = ForwardTraceEngine(world, backend=backend, quiet=True, save_wavefield=save).run(v)
        if result.backend != backend or result.shot_mode != config.shot_mode:
            raise AssertionError("Incorrect backend or shot mode")
        traces = result.receiver_traces
        np.testing.assert_equal(traces.dtype, np.dtype("float32"))
        np.testing.assert_array_equal(traces[..., [0, -1], :], 0)
        if save:
            saved = result
        else:
            np.testing.assert_array_equal(traces, saved.receiver_traces)
            if result.final_wavefield is not None or result.snapshots is not None:
                raise AssertionError("Unrequested fields")
    return saved


def check_native(world):
    v = velocity_model_from_world(world)
    config = ForwardConfig.from_world(world, save_wavefield=True)
    # Use identical rounded acquisition positions for the independent double solve.
    physical = copy.deepcopy(world)
    for key, coords in (("sources", config.sources), ("receivers", config.receivers)):
        physical["acquisition"][key] = [dict(x=x, z=z) for x, z in coords]
    independent, field = reference(physical, v)
    fp64 = wavesleuth_native.Forward64(**asdict(config)).propagate(v.astype(np.float64))
    traces64 = fp64[0] if independent.ndim == 3 else fp64[0][0]
    metrics = {
        "double_vs_dense": discrepancy(traces64, independent, double=True),
        "double_final_vs_dense": discrepancy(fp64[1], field[-1], double=True),
        "double_frames_vs_dense": discrepancy(fp64[2], field[::max(1, config.nt // 12)], double=True),
    }
    saved = run_backend(world, "native", v, config)
    metrics["native_vs_dense"] = discrepancy(saved.receiver_traces, independent)
    return config, v, saved, independent, metrics


def compare(world, config, v, a, independent, metrics):
    b = run_backend(world, "devito", v, config)
    metrics["devito_vs_dense"] = discrepancy(b.receiver_traces, independent)
    for attr in ("time", "velocity_model", "source_coordinates", "receiver_coordinates"):
        np.testing.assert_array_equal(getattr(a, attr), getattr(b, attr))
    for attr in ("receiver_traces", "final_wavefield", "snapshots"):
        metrics[attr] = discrepancy(getattr(a, attr), getattr(b, attr))
    repeated = ForwardTraceEngine(world, backend="native").run(v)
    metrics["native_after_devito_vs_before"] = discrepancy(repeated.receiver_traces, a.receiver_traces)
    return metrics


def gradual_underflow():
    with np.errstate(under="ignore"):
        return bool(np.float32(np.finfo(np.float32).tiny) * np.float32(0.5) != 0)


def reconstruction_checks(native_results: Path):
    baseline = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "reference" / "baseline.json"
    ref = json.loads(baseline.read_text())
    actual = json.loads(native_results.read_text())
    np.testing.assert_equal(sorted(actual), sorted(ref))
    report = {}
    for name, expected in ref.items():
        for key, value in expected.items():
            if key not in {"trace_sha256", "trace_l2", "best_mismatch"}:
                np.testing.assert_equal(actual[name][key], value, err_msg=f"{name} {key}")
        report[name] = {"mismatch_delta": actual[name]["best_mismatch"] - expected["best_mismatch"],
                        "score": actual[name]["score"], "inversion_runs": actual[name]["inversion_runs"]}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-results", type=Path, help="Seven-case JSON from check_challenges.py")
    args = parser.parse_args()
    # A generated kernel can change the thread's underflow mode persistently.
    # Collect every native reference before the first Devito call.
    worlds = dict(cases())
    before = gradual_underflow()
    native = {name: check_native(world) for name, world in worlds.items()}
    report = {"forward": {name: compare(world, *native[name]) for name, world in worlds.items()}}
    report["gradual_underflow"] = {"before_devito": before, "after_devito": gradual_underflow()}
    if args.native_results:
        report["reconstruction"] = reconstruction_checks(args.native_results)
    print(json.dumps(report, indent=2, allow_nan=False))
