from __future__ import annotations

import numpy as np
import pytest

from wavesleuth_devito.simulation import (
    apply_trace_noise,
    simulate_world,
    sponge_damping_model,
)
from wavesleuth_devito.world import make_default_world, make_demo_world


@pytest.mark.devito
def test_tiny_devito_forward_if_available() -> None:
    pytest.importorskip("devito")
    world = make_demo_world()
    world["grid"].update({"nx": 20, "nz": 20, "extent_x": 0.30, "extent_z": 0.30})
    world["medium"]["anomaly"].update({"center_x": 0.15, "center_z": 0.15, "radius": 0.035})
    world["acquisition"]["sources"] = [{"x": 0.08, "z": 0.08}]
    world["acquisition"]["receivers"] = [{"x": 0.14, "z": 0.20}, {"x": 0.20, "z": 0.20}]
    world["simulation"].update({"nt": 30, "dt": 0.0008, "source_frequency": 25.0, "space_order": 2})
    result = simulate_world(world, save_wavefield=False, quiet=True)
    assert result.receiver_traces.shape == (30, 2)


def test_ring_acquisition_and_sponge_profile() -> None:
    world = make_default_world("circle", acquisition="ring")
    assert len(world["acquisition"]["sources"]) == 4
    assert len(world["acquisition"]["receivers"]) >= 12
    world["simulation"].update({"boundary": "sponge", "sponge_width": 5, "sponge_strength": 12.0})
    damp = sponge_damping_model(world)
    assert damp.shape == (world["grid"]["nx"], world["grid"]["nz"])
    assert float(damp.max()) > 0.0
    assert float(damp[world["grid"]["nx"] // 2, world["grid"]["nz"] // 2]) == 0.0


def test_trace_noise_is_deterministic() -> None:
    traces = np.ones((2, 8, 3), dtype=np.float32)
    a = apply_trace_noise(traces, dt=0.001, noise_level=0.05, amplitude_jitter=0.02, seed=123)
    b = apply_trace_noise(traces, dt=0.001, noise_level=0.05, amplitude_jitter=0.02, seed=123)
    assert a.shape == traces.shape
    assert np.allclose(a, b)
    assert not np.allclose(a, traces)
