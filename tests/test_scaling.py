"""Distinguish work imbalance, measured efficiency and missing controls."""

import csv

import pytest

from benchmarks.mpi.analyse import breakdown


def measure(tmp_path, *observations):
    path = tmp_path/"times.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("problem method scaling ranks threads placement repeat tasks wall_s mean_work_s "
                        "max_work_s mean_collective_s mean_halo_s max_barrier_s max_rss_KiB "
                        "max_workspace_B relative_error".split())
        for scaling, ranks, threads, seconds, repeat in observations:
            writer.writerow(["gradient", "full", scaling, ranks, threads, "cores", repeat,
                             8 if scaling == "strong" else 2*ranks, seconds, 1, 1, 0, 0, 0, 1, 1, 0])
    return list(breakdown(path))


def test_scaling_uses_matching_baselines_and_the_busiest_rank(tmp_path):
    _, uneven, hybrid, _, weak = measure(
        tmp_path, ("strong", 1, 1, 8, 0), ("strong", 3, 1, 4, 0),
        ("strong", 2, 2, 4, 0), ("weak", 1, 1, 2, 0), ("weak", 4, 1, 3, 0))
    # Three ranks own 3, 3 and 2 shots, at one second per shot in the baseline.
    assert uneven["prediction_ms"] == 3000
    assert uneven["speedup"] == 2 and uneven["efficiency"] == pytest.approx(2/3)
    assert hybrid["efficiency"] == .5
    assert weak["efficiency"] == pytest.approx(2/3) and weak["speedup"] is None


def test_controls_can_lack_baselines_but_repetitions_must_be_complete(tmp_path):
    only, = measure(tmp_path, ("strong", 4, 1, 1, 0), ("strong", 4, 1, 2, 1))
    assert only["median_ms"] == 1500
    assert only["speedup"] is only["efficiency"] is only["prediction_ms"] is None
    with pytest.raises(ValueError, match="Incomplete or repeated"):
        measure(tmp_path, ("strong", 4, 1, 1, 1))
