"""Shared fixtures for native and runtime-independent tests."""

import numpy as np
import pytest

from wavesleuth_devito import backends
from wavesleuth_devito.world import make_demo_world


class RecordingBackend:
    name = "recording"

    def __init__(self, config, *, quiet):
        self.config = config
        self.calls = 0

    def propagate(self, velocity):
        self.calls += 1
        assert velocity.flags.c_contiguous and velocity.flags.aligned
        assert velocity.dtype == np.float32
        return backends.ForwardOutput(np.full(self.config.trace_shape, velocity.mean(), dtype=np.float32))


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setitem(backends.FORWARD_BACKENDS, "alias", RecordingBackend)


@pytest.fixture(scope="module")
def native():
    return pytest.importorskip("wavesleuth_native")


@pytest.fixture
def staged_reconstruction():
    """An older result without velocity diagnostics, read by both report and leaderboard."""
    world = make_demo_world()
    truth = {"center_x": 0.55, "center_z": 0.52, "radius": 0.12, "anomaly_velocity": 2.2}
    best = dict(truth, anomaly_velocity=2.41, mismatch=0.1)
    return {
        "world": world, "world_name": world["name"], "true_center": truth,
        "best_candidate": best, "candidates": [best], "mismatch_map": [[0.1]],
        "score": dict(supported=True, iou=1., center_error=0., normalized_center_error=0., radius_error=0.),
        "candidate_grid": {"forward_runs": 10}, "search": {"search_strategy": "staged"},
        "objective": {}, "notes": [],
    }
