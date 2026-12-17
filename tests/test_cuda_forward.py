"""CUDA selection, lifetime, stream isolation and model validation."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import sys

import numpy as np
import pytest

from wavesleuth_devito.backends import ForwardConfig, backend_capabilities
from wavesleuth_devito.challenge import run_challenge
from wavesleuth_devito.cli import main
from wavesleuth_devito.exceptions import WaveSleuthError
from wavesleuth_devito.io import load_run_npz, save_world
from wavesleuth_devito.world import make_default_world, velocity_model_from_world

MODES = ("cuda-baseline", "cuda")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("compiled", [False, True])
def test_preflight_before_cleanup(mode, compiled, monkeypatch, tmp_path):
    class Extension:
        forward_backends = MODES if compiled else ("native",)
        Forward32 = object

        @staticmethod
        def cuda_status():
            assert compiled
            return {"available": False, "description": "CUDA device hidden"}

    monkeypatch.setitem(sys.modules, "wavesleuth_native", Extension())
    previous = tmp_path / "challenge_summary.json"
    previous.write_text("keep")
    reason = "device hidden" if compiled else "WAVESLEUTH_ENABLE_CUDA=ON"
    with pytest.raises(WaveSleuthError, match=reason):
        run_challenge("circle-easy", out_dir=tmp_path, backend=mode)
    assert previous.read_text() == "keep"


@pytest.fixture
def world():
    value = make_default_world(acquisition="crossfire")
    value["grid"].update(nx=33, nz=29)
    value["simulation"].update(nt=37, dt=.003, source_frequency=42., shot_mode="sequential")
    return value


@pytest.mark.native
@pytest.mark.parametrize("mode", MODES)
def test_device_discovery_and_archive(world, mode, tmp_path):
    module = pytest.importorskip("wavesleuth_native")
    info = backend_capabilities()[mode]
    assert info["forward_compiled"] == (mode in module.forward_backends)
    assert info["available"] == module.cuda_status()["available"]
    assert info["description"]
    cfg = asdict(ForwardConfig.from_world(world))
    if not info["available"]:
        with pytest.raises((ValueError, RuntimeError), match="CUDA"):
            module.Forward32(**cfg, execution=mode)
        return

    ref = module.Forward32(**cfg).propagate(velocity_model_from_world(world))[0]
    path = save_world(world, tmp_path / "world.json")
    out = tmp_path / "gpu.npz"
    assert main(["simulate", str(path), "--backend", mode, "--out", str(out)]) == 0
    archived = load_run_npz(out)
    assert archived["backend"].item() == mode
    np.testing.assert_allclose(archived["receiver_traces"], ref, atol=1e-5 * np.max(abs(ref)))


@pytest.mark.native
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cuda_streams_and_owned_outputs(world, dtype):
    module = pytest.importorskip("wavesleuth_native")
    if not module.cuda_status()["available"]:
        pytest.skip("No accessible device")
    cls = module.Forward32 if dtype == np.float32 else module.Forward64
    config = asdict(ForwardConfig.from_world(world, save_wavefield=True))
    solvers = [cls(**config, execution=mode) for mode in MODES]
    velocity = velocity_model_from_world(world).astype(dtype)
    velocity.flags.writeable = False
    models = [velocity * dtype(factor) for factor in (1., .8, .9, 1.1)]
    expected = [cls(**config).propagate(v) for v in models]

    for value in (0, -1, np.inf, np.nan, np.finfo(dtype).max, np.finfo(dtype).tiny, 200):
        invalid = velocity.copy()
        invalid[-1, -1] = value
        for solver in solvers:
            with pytest.raises(ValueError):
                solver.propagate(invalid)
    del solver
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(solvers[i % 2].propagate, v) for i, v in enumerate(models * 3)]
        actual = [f.result() for f in futures]
    del solvers, models, futures
    tolerance = 4 * config["nt"] * np.finfo(dtype).eps
    for i, arrays in enumerate(actual):
        for field, ref in zip(arrays, expected[i % len(expected)]):
            assert field.flags.c_contiguous and field.dtype == dtype
            np.testing.assert_allclose(field, ref, rtol=0, atol=2 * tolerance * np.max(abs(ref)))
    for first, replay in zip(actual[:4], actual[4:8]):
        for field, repeat in zip(first, replay):
            np.testing.assert_array_equal(field, repeat)
            assert not np.shares_memory(field, repeat)


@pytest.mark.native
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cuda_material_limits(dtype):
    module = pytest.importorskip("wavesleuth_native")
    if not module.cuda_status()["available"]:
        pytest.skip("No accessible device")
    # Reciprocal spacings 3 and 4 give an exact physical CFL of 1 at v=1.
    cls = module.Forward32 if dtype == np.float32 else module.Forward64
    cfg = dict(shape=(7, 5), extent=(2., 1.), dt=.2, space_order=2, nt=4, frequency=7.5,
               sources=[(1., .5)], receivers=[(1., .5)])
    gpu, reference = cls(**cfg, execution="cuda"), cls(**cfg)
    velocity = np.full((7, 5), .75, dtype=dtype)
    for value in (1., np.nextafter(dtype(1), dtype(0)), .99):
        velocity[-1, -1] = value
        try:
            expected = reference.propagate(velocity)[0]
        except ValueError:
            with pytest.raises(ValueError, match="CFL"):
                gpu.propagate(velocity)
        else:
            assert value < 1.
            np.testing.assert_allclose(gpu.propagate(velocity)[0], expected, rtol=2e-6)
