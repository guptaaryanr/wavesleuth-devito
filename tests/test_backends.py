"""Forward contract and dispatch tests, including optional runtime checks."""

from dataclasses import FrozenInstanceError
import sys

import numpy as np
import pytest

from wavesleuth_devito import backends, io
from wavesleuth_devito.challenge import run_challenge
from wavesleuth_devito.cli import main
from wavesleuth_devito.exceptions import DevitoUnavailableError, ValidationError, WaveSleuthError
from wavesleuth_devito.inversion import grid_search_circle
from wavesleuth_devito.release import doctor_report
from wavesleuth_devito.simulation import DevitoAcoustic2D, ForwardTraceEngine, simulate_world
from wavesleuth_devito.world import make_default_world, velocity_model_from_world


@pytest.fixture
def world():
    model = make_default_world()
    model["grid"].update(nx=23, nz=19)
    model["simulation"].update(nt=80, dt=0.003, source_frequency=25.0)
    model["acquisition"]["sources"] = [{"x": 0.25, "z": 0.2}, {"x": 0.75, "z": 0.2}]
    model["acquisition"]["receivers"] = [{"x": 0.25, "z": 0.35}, {"x": 0.75, "z": 0.35}]
    return model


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


@pytest.mark.parametrize("mode,nsrc,shape", [
    ("simultaneous", 2, (80, 2)),
    ("sequential", 1, (80, 2)),
    ("sequential", 2, (2, 80, 2)),
])
def test_one_backend_call_per_model(world, registered, mode, nsrc, shape):
    world["acquisition"]["sources"] = world["acquisition"]["sources"][:nsrc]
    engine = ForwardTraceEngine(world, backend="alias", shot_mode=mode)
    assert engine.config.shape == (23, 19)
    with pytest.raises(FrozenInstanceError):
        engine.config.nt = 90
    world["acquisition"]["sources"][0]["x"] = 0.9
    assert engine.config.sources[0][0] == 0.25
    assert not hasattr(engine.config, "medium")
    vm = np.full((19, 23), 1.5, dtype=np.float64).T
    first = engine.run(vm)
    assert engine.solver.calls == 1
    assert first.receiver_traces.shape == shape
    assert first.shot_mode == mode and first.backend == "recording"
    vm.fill(2.0)
    first.world.clear()
    second = engine.run(vm)
    assert engine.solver.calls == 2 and second.world["grid"]["nx"] == 23
    np.testing.assert_array_equal(first.velocity_model, 1.5)
    np.testing.assert_array_equal(first.receiver_traces, 1.5)
    np.testing.assert_array_equal(second.receiver_traces, 2.0)


def test_cli_provenance_and_active_archive_compatibility(world, registered, tmp_path):
    world["acquisition"]["sources"] = world["acquisition"]["sources"][:1]
    world_path = io.save_world(world, tmp_path / "world.json")
    path = tmp_path / "run.npz"
    assert main(["simulate", str(world_path), "--out", str(path), "--backend", "alias",
                 "--no-wavefield", "--shot-mode", "sequential"]) == 0
    run = io.load_run_npz(path)
    assert run["backend"].item() == "recording"
    # Re-invert the promoted one-shot active layout with independent prediction provenance.
    run["receiver_traces"] = run["receiver_traces"][None, ...]
    run["backend"] = np.asarray("archived")
    np.savez(path, **run)
    out = tmp_path / "recon.json"
    assert main(["invert", str(path), "--out", str(out), "--backend", "alias",
                 "--candidate-grid-size", "2", "--quiet"]) == 0
    result = io.load_json(out)
    assert result["backend"] == "recording" and result["observation_backend"] == "archived"
    del run["backend"], run["shot_mode"]
    np.savez(path, **run)
    legacy = grid_search_circle(path, candidate_grid_size=2, backend="alias", quiet=True)
    assert legacy["observation_backend"] == "unknown"
    assert legacy["objective"]["shot_mode"] == "sequential"


def test_reject_bad_model_before_backend_call(world, registered):
    engine = ForwardTraceEngine(world, backend="alias")
    for vm in (np.ones((19, 23)), np.zeros((23, 19)), np.full((23, 19), np.nan),
               np.full((23, 19), 1000.0)):
        with pytest.raises(ValidationError):
            engine.run(vm)
    assert engine.solver.calls == 0
    world["simulation"]["dt"] = float("nan")
    with pytest.raises(ValidationError):
        ForwardTraceEngine(world, backend="alias")


def test_noisy_run_preserves_shot_override(world, registered, tmp_path):
    path = tmp_path / "noisy.npz"
    result = simulate_world(world, shot_mode="sequential", noise_level=0.01, out_path=path,
                            save_wavefield=False, backend="alias")
    assert world["simulation"]["shot_mode"] == "simultaneous"
    assert result.shot_mode == result.world["simulation"]["shot_mode"] == "sequential"
    assert io.world_from_run(io.load_run_npz(path)) == result.world


def test_backend_must_obey_output_contract(world, registered):
    config = backends.ForwardConfig.from_world(world)
    for traces in (np.zeros(config.trace_shape), np.zeros((80, 2), np.float32),
                   np.zeros((1, 80, 4), np.float32)[:, :, ::2]):
        with pytest.raises(ValidationError, match="traces"):
            backends.ForwardOutput(traces).validate(config)
    engine = ForwardTraceEngine(world, backend="alias", save_wavefield=True)
    with pytest.raises(ValidationError, match="final_wavefield"):
        engine.run(velocity_model_from_world(world))


def test_operation_discovery_and_no_fallback(world, monkeypatch, tmp_path):
    capabilities = doctor_report()["backends"]
    assert capabilities["devito"]["operations"] == ["forward"]
    assert capabilities["native"]["operations"] == ["squared_slowness", "forward"]
    assert capabilities["numpy"]["module_found"]
    preserved = tmp_path / "challenge_summary.json"
    preserved.write_text("preserve me")
    with pytest.raises(ValidationError, match="unknown-engine"):
        run_challenge("circle-easy", out_dir=tmp_path, backend="unknown-engine")
    assert preserved.read_text() == "preserve me"
    monkeypatch.setitem(sys.modules, "devito", None)
    monkeypatch.setitem(sys.modules, "wavesleuth_native", None)
    with pytest.raises(WaveSleuthError, match="WAVESLEUTH_BUILD_PYTHON"):
        run_challenge("circle-easy", out_dir=tmp_path, backend="native")
    assert preserved.read_text() == "preserve me"
    with pytest.raises(DevitoUnavailableError):
        simulate_world(world)
    with pytest.raises(WaveSleuthError, match="WAVESLEUTH_BUILD_PYTHON"):
        backends.squared_slowness(np.ones((1, 2), dtype=np.float32), backend="native")


def test_numpy_material_contract():
    v = np.array([[1, 2, 4]], dtype=np.float32)
    np.testing.assert_array_equal(backends.squared_slowness(v), [[1.0, 0.25, 0.0625]])
    with pytest.raises(ValidationError):
        backends.squared_slowness(v, backend="devito")
    with pytest.raises(TypeError):
        backends.squared_slowness(v.astype(np.float64))
    for invalid in (v[:, ::-1], v * 0, v * 1e20, v * 1e-20):
        with pytest.raises(ValueError):
            backends.squared_slowness(invalid)


@pytest.mark.native
def test_native_dispatch_matches_numpy():
    pytest.importorskip("wavesleuth_native")
    class CustomArray(np.ndarray):
        def __mul__(self, other):
            raise AssertionError("material conversion must use the underlying buffer")

    v = np.random.default_rng(42).uniform(0.1, 4.0, (31, 17)).astype(np.float32)
    v = v.view(CustomArray)
    np.testing.assert_array_equal(backends.squared_slowness(v, backend="native"),
                                  backends.squared_slowness(v, backend="numpy"))


@pytest.mark.devito
def test_reference_reuse_and_legacy_single_shots(world):
    pytest.importorskip("devito")
    vm = velocity_model_from_world(world)
    engine = ForwardTraceEngine(world, shot_mode="sequential", quiet=True, save_wavefield=True)
    result = engine.run(vm)
    assert result.backend == "devito"
    assert np.any(result.receiver_traces) and np.isfinite(result.receiver_traces).all()
    np.testing.assert_array_equal(result.receiver_traces[:, [0, -1]], 0)
    assert result.snapshots.shape == (14, 23, 19)
    assert not np.shares_memory(result.final_wavefield, engine.solver.u.data)
    assert not np.shares_memory(result.snapshots, engine.solver.u.data)
    assert not np.shares_memory(result.receiver_traces, engine.solver.rec.data)
    engine.run(vm * 0.8)
    again = engine.run(vm)
    np.testing.assert_array_equal(result.receiver_traces, again.receiver_traces)
    np.testing.assert_array_equal(result.snapshots, again.snapshots)

    second = world["acquisition"]["sources"].pop()
    world["simulation"]["shot_mode"] = "sequential"
    direct = DevitoAcoustic2D(world, save_wavefield=True, quiet=True)
    moved = direct.run_for_source(vm, [second["x"], second["z"]])
    assert moved.world["simulation"]["shot_mode"] == moved.shot_mode == "simultaneous"
    assert moved.world["acquisition"]["sources"][0]["x"] == second["x"]
    np.testing.assert_array_equal(moved.receiver_traces, result.receiver_traces[1])
    np.testing.assert_array_equal(moved.final_wavefield, result.final_wavefield)
    direct.u.data_with_halo[:] = np.nan
    np.testing.assert_array_equal(direct.run(vm).receiver_traces, result.receiver_traces[0])
