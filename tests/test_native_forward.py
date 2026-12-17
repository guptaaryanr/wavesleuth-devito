"""Ownership and interoperability of the optional serial wave solver."""

import gc
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np
import pytest

from wavesleuth_devito.backends import ForwardConfig
from wavesleuth_devito.cli import main
from wavesleuth_devito.exceptions import ValidationError
from wavesleuth_devito.io import load_json, load_run_npz, save_world
from wavesleuth_devito.simulation import ForwardTraceEngine, simulate_world
from wavesleuth_devito.world import make_default_world, velocity_model_from_world

pytestmark = pytest.mark.native


@pytest.fixture
def module():
    return pytest.importorskip("wavesleuth_native")


@pytest.fixture
def world():
    w = make_default_world(acquisition="crossfire")
    w["grid"].update(nx=31, nz=23)
    w["simulation"].update(nt=110, dt=0.003, boundary="sponge", sponge_width=4, sponge_strength=12)
    return w


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_owned_results_outlive_all_inputs(module, world, dtype):
    config = ForwardConfig.from_world(world, save_wavefield=True)
    cls = module.Forward32 if dtype == np.float32 else module.Forward64
    solver = cls(**asdict(config))
    speed = velocity_model_from_world(world).astype(dtype)
    speed.flags.writeable = False
    reference = weakref.ref(speed)
    received, final, frames = solver.propagate(speed)
    assert solver.last_run_ns > 0
    assert received.shape == config.trace_shape
    assert final.shape == config.shape
    assert frames.shape == (13, *config.shape)
    for result in (received, final, frames):
        assert result.dtype == dtype and result.flags.c_contiguous and result.flags.writeable
        assert not np.shares_memory(result, speed)
        assert np.any(result) and np.isfinite(result).all()
    assert not np.shares_memory(final, frames)
    original = [a.copy() for a in (received, final, frames)]
    changed = solver.propagate(speed * dtype(0.9))[0]
    assert not np.array_equal(changed, received)
    del speed
    gc.collect()
    assert reference() is None
    del solver
    gc.collect()
    for field, expected in zip((received, final, frames), original):
        np.testing.assert_array_equal(field, expected)
    received.fill(0)
    assert np.any(changed)


def test_reject_invalid_and_recover(module, world):
    kwargs = asdict(ForwardConfig.from_world(world))
    for key, invalid in (("boundary", "pml"), ("shot_mode", "bad"), ("sources", ()),
                         ("receivers", ((3.0, 4.0),)), ("dt", np.nan), ("space_order", 6)):
        with pytest.raises(ValueError):
            module.Forward32(**{**kwargs, key: invalid})
    solver = module.Forward32(**kwargs)
    v = velocity_model_from_world(world)
    for invalid in (v.astype(np.float64), v.astype(">f4") if sys.byteorder == "little" else v.astype("<f4"),
                    v.tolist()):
        with pytest.raises(TypeError):
            solver.propagate(invalid)
    for invalid in (v.ravel(), v.T, v[::-1], v[:, ::-1], v * 0, v * np.nan, v * 100):
        with pytest.raises(ValueError):
            solver.propagate(invalid)
    traces, final, frames = solver.propagate(v)
    assert final is None and frames is None and np.isfinite(traces).all()
    world["simulation"]["space_order"] = 6
    with pytest.raises(ValidationError, match="order"):
        ForwardTraceEngine(world, backend="native")


def test_concurrent_calls_cannot_mix_workspaces(module, world):
    solver = module.Forward32(**asdict(ForwardConfig.from_world(world)))
    v = velocity_model_from_world(world)
    models = [v * s for s in (0.8, 0.9, 1.0, 1.1)]
    expected = [solver.propagate(vm)[0] for vm in models]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result, desired in zip(pool.map(solver.propagate, models), expected):
            np.testing.assert_array_equal(result[0], desired)


def test_native_cli_observation_and_inversion_without_devito(module, world, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "devito", None)
    world_path = save_world(world, tmp_path / "world.json")
    path, out = tmp_path / "obs.npz", tmp_path / "recon.json"
    assert main(["simulate", str(world_path), "--out", str(path), "--backend", "native"]) == 0
    archived = load_run_npz(path)
    assert archived["backend"].item() == "native"
    assert archived["receiver_traces"].shape == (3, 110, 10)
    assert main(["invert", str(path), "--out", str(out), "--candidate-grid-size", "3",
                 "--backend", "native", "--quiet"]) == 0
    recon = load_json(out)
    assert recon["observation_backend"] == recon["backend"] == "native"
    assert recon["candidate_grid"]["forward_runs"] == 10


@pytest.mark.parametrize("extent", [1.0, 1.1])
def test_upper_edge_and_single_source(module, world, extent):
    world["grid"]["extent_x"] = extent
    world["acquisition"]["sources"] = [{"x": extent, "z": 0.5}]
    world["acquisition"]["receivers"] = [{"x": extent, "z": 0.5}]
    result = simulate_world(world, backend="native", save_wavefield=False)
    assert result.receiver_traces.shape == (110, 1)
    assert np.isfinite(result.receiver_traces).all() and np.any(result.receiver_traces)
    assert result.final_wavefield is None and result.snapshots is None
    world["acquisition"]["sources"][0]["x"] = extent + 1e-10
    with pytest.raises(ValidationError, match="outside"):
        simulate_world(world, backend="native")
