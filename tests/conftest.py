"""Shared fixtures for native and runtime-independent tests."""

import numpy as np
import pytest

from wavesleuth_devito import backends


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
