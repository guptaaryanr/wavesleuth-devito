"""Exercise native populations inside dependent application searches."""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wavesleuth_devito.backends import backend_capabilities
from wavesleuth_devito.challenge import run_challenge
from wavesleuth_devito.cli import main
from wavesleuth_devito.exceptions import ValidationError
from wavesleuth_devito.inversion import grid_search_circle
from wavesleuth_devito.io import load_json
from wavesleuth_devito.simulation import simulate_world
from wavesleuth_devito.world import make_default_world


def observation(tmp_path, mode):
    world = make_default_world(acquisition="crossfire")
    world["grid"].update(nx=27, nz=33)
    world["simulation"].update(nt=146, dt=0.004, boundary="sponge", sponge_width=4,
                               sponge_strength=10, shot_mode=mode)
    path = tmp_path / "obs.npz"
    simulate_world(world, out_path=path, backend="optimized", save_wavefield=False, quiet=True)
    return path


def compare_record(expected, found):
    assert expected.keys() == found.keys()
    for name, value in expected.items():
        if name in ("mismatch", "data_mismatch", "prior_penalty"):
            assert found[name] == pytest.approx(value, rel=1e-11, abs=5e-14)
        else:
            assert found[name] == value


@pytest.mark.native
@pytest.mark.parametrize(("backend", "strategy"), [
    ("optimized", "serial"), ("openmp", "candidates"), ("cuda", "batched"),
])
@pytest.mark.parametrize(("mode", "search"), [
    ("sequential", dict(search_strategy="staged", center_metric="correlation", top_k_refine=2,
                        radius_values=[0.095, 0.12], anomaly_velocity_values=[1.7, 2.1],
                        parameter_prior="reference", radius_prior_weight=0.13, velocity_prior_weight=0.2,
                        final_refine_top_k=1, time_min=0.04, time_max=0.55, normalize_traces=True)),
    ("simultaneous", dict(search_strategy="joint", mismatch_mode="raw", metric="correlation",
                          max_candidates=14)),
])
def test_population_search(native, tmp_path, backend, strategy, mode, search):
    if backend not in native.forward_backends or backend == "cuda" and not native.cuda_status()["available"]:
        pytest.skip(f"{backend} unavailable")
    path = observation(tmp_path, mode)
    options = dict(candidate_grid_size=3, refine_levels=1, quiet=True, **search)
    # Isolate batching from differences in the optional CUDA FMA build.
    ref = grid_search_circle(path, backend=backend, **options)
    actual = grid_search_circle(path, backend=backend, workload=strategy, batch_size=4, threads=2, **options)
    assert "workload" not in ref
    for key in ("candidate_grid", "objective", "search", "observation_backend"):
        assert actual[key] == ref[key]
    stats = actual["workload"]
    budget = actual["candidate_grid"]
    assert stats["evaluated"] == budget["evaluated_candidates"] == len(ref["candidates"])
    assert stats["unique"] == budget["unique_forward_candidates"]
    assert stats["cache_hits"] == stats["evaluated"] - stats["unique"] > 0
    assert stats["simulations"] == stats["unique"] * (3 if mode == "sequential" else 1)
    assert stats["submissions"] == len(actual["search_levels"])
    assert stats["capacity"] == 4 and stats["batches"] > 1
    if "max_candidates" in search:
        assert stats["requested"] == 18 and stats["evaluated"] == search["max_candidates"]
    else:
        assert actual["candidates"][-1]["stage"] == "final-center-refine"
    compare_record(ref["best_candidate"], actual["best_candidate"])
    for truth, record in zip(ref["candidates"], actual["candidates"], strict=True):
        compare_record(truth, record)
    for expected, found in zip(ref["search_levels"], actual["search_levels"], strict=True):
        compare_record(expected["best_candidate"], found["best_candidate"])
        np.testing.assert_allclose(np.array(found["mismatch_map"], float),
                                   np.array(expected["mismatch_map"], float), rtol=1e-11, atol=5e-14)


@pytest.mark.native
def test_cli_population(native, tmp_path):
    capabilities = backend_capabilities()
    assert capabilities["optimized"]["workloads"] == ["serial"]
    assert "circle_grid" in capabilities["optimized"]["operations"]
    assert ("workloads" in capabilities["cuda"]) == ("cuda" in native.forward_backends)
    assert "workloads" not in capabilities["cuda-baseline"]
    path = observation(tmp_path, "sequential")
    out = tmp_path / "reconstruction.json"
    assert main(["invert", str(path), "--out", str(out), "--candidate-grid-size", "3",
                 "--backend", "optimized", "--workload", "serial", "--batch-size", "2", "--quiet"]) == 0
    stats = load_json(out)["workload"]
    assert stats["capacity"] == 2 and stats["strategy"] == "serial"
    assert stats["evaluated"] == 9 and stats["batches"] == 5


@pytest.mark.parametrize("options", [
    dict(workload="candidates"), dict(workload="unknown"), dict(batch_size=2),
    dict(workload="serial", threads=0), dict(workload="serial", memory_mib=-1),
])
def test_invalid_workload_precedes_file_access(options, tmp_path):
    with pytest.raises(ValidationError):
        grid_search_circle(tmp_path / "missing.npz", backend="optimized", **options)


@pytest.mark.native
def test_invalid_challenge_preserves_existing_results(native, tmp_path):
    existing = tmp_path / "runs" / "example.npz"
    existing.parent.mkdir()
    existing.write_bytes(b"keep")
    with pytest.raises(ValidationError, match="circle grid searches"):
        run_challenge("ellipse-easy", out_dir=tmp_path, backend="optimized", workload="serial")
    assert existing.read_bytes() == b"keep"


@pytest.mark.native
def test_circle_easy_budget_and_ranking(native, tmp_path):
    # Devito can change the caller's handling of subnormals. Reproduce the
    # strict benchmark in a fresh process, independent of test order.
    subprocess.run([
        sys.executable, "-m", "wavesleuth_devito.cli", "challenge", "circle-easy",
        "--backend", "optimized", "--workload", "serial", "--out-dir", str(tmp_path), "--quiet",
    ], check=True)
    result = load_json(tmp_path / "runs" / "circle-easy_recon.json")
    stats = result["workload"]
    assert (stats["evaluated"], stats["unique"], stats["cache_hits"], stats["simulations"]) == (50, 49, 1, 147)
    assert result["candidate_grid"]["forward_runs"] == 50
    assert result["score"]["iou"] == pytest.approx(0.8)
    winner = result["best_candidate"]
    assert (winner["center_x"], winner["center_z"]) == pytest.approx((0.546, 0.500))
    assert winner["mismatch"] == pytest.approx(0.40706659245, abs=5e-11)

    evidence = Path(__file__).resolve().parents[1] / "benchmarks/results/inversion/challenge-ranks.csv"
    with evidence.open() as stream:
        expected = list(csv.DictReader(stream))
    values = [candidate["mismatch"] for candidate in result["candidates"]]
    ranks = np.argsort(np.argsort(values, kind="stable")) + 1
    np.testing.assert_array_equal(ranks, [int(row["optimized_rank"]) for row in expected])
    np.testing.assert_allclose(values, [float(row["optimized_objective"]) for row in expected],
                               rtol=5e-11, atol=5e-11)
