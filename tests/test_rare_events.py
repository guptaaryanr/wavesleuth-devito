"""Rare-event ranks, abstention and the checks needed for safe ensemble restarts."""

import numpy as np
import pytest

from benchmarks.monitoring.rare_events import LEVELS, TOTAL, cached, cutoff, estimates, save
from wavesleuth_devito.monitoring.detection import rank_probability


def test_tail_cutoffs_preserve_ties_and_unattainable_levels():
    rng = np.random.default_rng(319)
    for n in (499, 19999):
        scores = rng.integers(0, 1000, n)
        for level in LEVELS:
            cut = cutoff(scores, level)
            if cut is None:
                assert level == 1 and n == 499
                assert rank_probability(scores, 1001.) > level/1000
            else:
                for x in (cut-1, cut, cut+1):
                    assert (x > cut) == (rank_probability(scores, x) <= level/1000)


def test_calibration_and_validation_are_disjoint_and_vetoes_count_as_misses():
    data = np.ones((TOTAL, 2))
    data[:19999, 0] = np.arange(19999.)
    data[19999:, 0] = 1.e6
    data[19999, 1] = 0.
    rates, small = estimates(data)
    for row in rates:
        veto = int(row["case"] == "nominal")
        assert row["vetoed"] == veto
        assert row["detected"] == row["trials"]-veto
        assert row["fraction"] == (1-veto/row["trials"])
    assert len(small) == 3*40
    assert all(r["detected"] == (0 if r["alpha"] == .001 else 19999) for r in small)
    data[-1, 1] = .5
    with pytest.raises(ValueError):
        estimates(data)


def test_only_valid_checkpoints_with_matching_identity_are_reused(tmp_path):
    path = tmp_path/"chunk.npz"
    assert cached(path, 0, 2, "a") is None
    data = np.array([[.1, 0.], [.7, 1.]])
    save(path, data=data, first=0, key="a")
    np.testing.assert_array_equal(cached(path, 0, 2, "a"), data)
    for identity in [(1, 2, "a"), (0, 1, "a"), (0, 2, "b")]:
        assert cached(path, *identity) is None
    path.write_bytes(path.read_bytes()[:32])
    assert cached(path, 0, 2, "a") is None
    data[0, 0] = np.nan
    save(path, data=data, first=0, key="a")
    assert cached(path, 0, 2, "a") is None
