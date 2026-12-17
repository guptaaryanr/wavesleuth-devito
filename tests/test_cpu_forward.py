"""Check CPU solver selection at the application boundary."""

from dataclasses import asdict
import sys

import numpy as np
import pytest

from wavesleuth_devito.backends import ForwardConfig, backend_capabilities
from wavesleuth_devito.challenge import run_challenge
from wavesleuth_devito.cli import main
from wavesleuth_devito.exceptions import WaveSleuthError
from wavesleuth_devito.io import load_run_npz, save_world
from wavesleuth_devito.simulation import ForwardTraceEngine
from wavesleuth_devito.world import make_default_world, velocity_model_from_world


def test_openmp_missing_before_output_cleanup(tmp_path, monkeypatch):
    class SerialBuild:
        forward_backends = ("native", "optimized")
        Forward32 = object

    monkeypatch.setitem(sys.modules, "wavesleuth_native", SerialBuild())
    path = tmp_path / "challenge_summary.json"
    path.write_text("keep")
    with pytest.raises(WaveSleuthError, match="WAVESLEUTH_ENABLE_OPENMP=ON"):
        run_challenge("circle-easy", out_dir=tmp_path, backend="openmp")
    assert path.read_text() == "keep"


@pytest.mark.native
@pytest.mark.parametrize("name", ["optimized", "openmp"])
def test_cpu_api_and_archive(tmp_path, name):
    module = pytest.importorskip("wavesleuth_native")
    world = make_default_world(acquisition="crossfire")
    world["grid"].update(nx=27, nz=33)
    world["simulation"].update(nt=11, dt=.004, source_frequency=60.)
    compiled = name in module.forward_backends
    assert backend_capabilities()[name]["forward_compiled"] is compiled
    config = asdict(ForwardConfig.from_world(world, save_wavefield=True))
    if not compiled:
        assert name == "openmp"
        with pytest.raises(ValueError, match="WAVESLEUTH_ENABLE_OPENMP=ON"):
            module.Forward32(**config, execution=name)
        return

    v = velocity_model_from_world(world)
    reference = ForwardTraceEngine(world, backend="native", save_wavefield=True).run(v)
    candidate = ForwardTraceEngine(world, backend=name, save_wavefield=True).run(v)
    assert candidate.backend == name
    for key in ("receiver_traces", "snapshots", "final_wavefield", "time", "source_coordinates"):
        np.testing.assert_array_equal(getattr(candidate, key), getattr(reference, key))
    speed = v.astype(np.float64)
    baseline = module.Forward64(**config).propagate(speed)
    results = module.Forward64(**config, execution=name).propagate(speed)
    for observed, expected in zip(results, baseline):
        np.testing.assert_array_equal(observed, expected)
    source = save_world(world, tmp_path / "world.json")
    path = tmp_path / "obs.npz"
    assert main(["simulate", str(source), "--out", str(path), "--backend", name]) == 0
    data = load_run_npz(path)
    assert data["backend"].item() == name
    np.testing.assert_array_equal(data["receiver_traces"], reference.receiver_traces)
