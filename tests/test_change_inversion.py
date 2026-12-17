"""Behaviour of the public paired-survey reconstruction and its archived evidence."""

from dataclasses import asdict
import json

import numpy as np
import pytest

from wavesleuth_devito.backends import ForwardConfig
from wavesleuth_devito.change import invert_change, reconstruct_change
from wavesleuth_devito.cli import main
from wavesleuth_devito.exceptions import ValidationError
from wavesleuth_devito.simulation import simulate_world
from wavesleuth_devito.validation import validate_artifact_path
from wavesleuth_devito.world import make_default_world


@pytest.fixture
def world():
    cfg = make_default_world("circle", acquisition="crossfire")
    cfg["grid"].update(nx=19, nz=21)
    cfg["simulation"].update(dt=.009, nt=92, source_frequency=5., boundary="sponge",
                             sponge_width=2, sponge_strength=6.)
    cfg["medium"]["anomaly_velocity"] = 1.56
    return cfg


def test_change_controls_fail_before_native_call(world):
    cfg = ForwardConfig.from_world(world)
    data = np.zeros(cfg.trace_shape)
    options = dict(smoothness=.1, magnitude=.2)
    for bad in (dict(smoothness=-1.), dict(magnitude=0.), dict(magnitude=np.nan), dict(atol=-.1),
                dict(rtol=np.inf), dict(max_iterations=-1), dict(preconditioner="ilu"),
                dict(diffusivity=np.zeros((8, 9))), dict(diffusivity=-1.), dict(active=np.zeros(cfg.shape, bool)),
                dict(active=np.ones(cfg.shape)), dict(memory_bytes=-1), dict(interval=3),
                dict(backend="devito"), dict(storage="recompute", backend="cuda")):
        with pytest.raises(ValidationError):
            reconstruct_change(cfg, data, 1.5, **(options | bad))
    for invalid in (0., np.nan, 1j, np.ones((7, 7)), 20.):
        with pytest.raises(ValidationError):
            reconstruct_change(cfg, data, invalid, **options)
    with pytest.raises(ValidationError):
        reconstruct_change(cfg, data[0], 1.5, **options)


@pytest.mark.native
def test_checkpointed_change_and_iteration_limit(native, world):
    cfg = ForwardConfig.from_world(world)
    survey = native.Forward64(**asdict(cfg))
    i, j = np.indices(cfg.shape)
    active = (i > 4) & (i < 13) & (j > 5) & (j < 14)
    c = 1.5 + .02*np.sin(i)
    m = c**-2
    data = survey.jvp(m, np.where(active, .005*np.sin(j), 0.))
    options = dict(smoothness=1e-10, magnitude=1e-9, active=active, max_iterations=4,
                   diffusivity=np.where(i > 10, 1., .05), preconditioner="ssor")
    full = reconstruct_change(cfg, data, c, **options)
    assert full.status == "iteration_limit" and len(full.residuals) == 5
    assert full.stats["jvp_calls"] == full.stats["vjp_calls"] == full.applications+1
    assert full.stats["preconditioner_bytes"] == m.nbytes
    assert not full.delta_mass[~active].any()
    assert np.linalg.norm(data-full.predicted) < np.linalg.norm(data)
    for method in ("checkpoint", "selective"):
        fit = reconstruct_change(cfg, data, c, **options, storage=method)
        np.testing.assert_array_equal(fit.delta_mass, full.delta_mass)
        np.testing.assert_array_equal(fit.residuals, full.residuals)
        assert fit.stats["wave_workspace_bytes"] < full.stats["wave_workspace_bytes"]
    zero = reconstruct_change(cfg, data*0, c, **options)
    assert zero.status == "converged" and zero.applications == zero.true_residual == 0


@pytest.mark.native
def test_signed_survey_difference_and_archive_validation(native, world, tmp_path):
    before, after, out = (tmp_path / f"{name}.npz" for name in ("before", "after", "fit"))
    for path, speed in ((after, 1.56), (before, 1.5)):
        world["medium"]["anomaly_velocity"] = speed
        simulate_world(world, out_path=path, backend="native", quiet=True)
        with np.load(path) as f:
            public = {k: f[k] for k in f.files if k not in {"velocity_model", "snapshots", "final_wavefield"}}
        np.savez(path, **public)
    options = ["--smoothness", "1e-10", "--magnitude", "1e-9", "--iterations", "5",
               "--storage", "checkpoint", "--preconditioner", "ssor"]
    def solve(a, b, path):
        return main(["invert-change", str(a), str(b), "--out", str(path), *options])

    assert solve(before, after, out) == 0
    assert main(["validate", "--strict", str(out)]) == 0
    with np.load(out) as f:
        archive = dict(f)
    assert "world_json" not in archive and "anomaly" not in archive["survey_json"].item()
    assert np.linalg.norm(archive["delta_mass"]) > 0
    assert solve(after, before, out) == 0
    with np.load(out) as r:
        for k in ("delta_data", "predicted", "delta_mass"):
            np.testing.assert_array_equal(-r[k], archive[k])
    for edit in (dict(magnitude=0.), dict(delta_mass=np.ones_like(archive["delta_mass"])),
                 dict(true_residual=-1.), dict(applications=1000), dict(stats_json="{}"),
                 dict(delta_data=np.zeros_like(archive["delta_data"])), dict(background_speed=1.e-300),
                 dict(residuals=np.zeros_like(archive["residuals"])), dict(background_speed=[1.5]),
                 dict(delta_data=np.zeros(2)), dict(schema_version="unknown")):
        np.savez(out, **(archive | edit))
        assert not validate_artifact_path(out, strict=True)["ok"]
    assert solve(before, before, out) == 0
    assert validate_artifact_path(out, strict=True)["ok"]
    assert solve(before, after, before) == 2
    with np.load(after) as f:
        modified = dict(f)
    metadata = json.loads(modified["world_json"].item())
    metadata["simulation"]["source_frequency"] *= 1.1
    np.savez(after, **(modified | {"world_json": json.dumps(metadata)}))
    assert solve(before, after, tmp_path/"mismatch.npz") == 2
    assert not (tmp_path/"mismatch.npz").exists()


@pytest.mark.native
def test_measured_surveys_need_no_anomaly_metadata(native, world, tmp_path):
    base, monitor, out = (tmp_path / f"{name}.npz" for name in ("base", "monitor", "fit"))
    survey = {k: world[k] for k in ("grid", "simulation", "acquisition")}
    for path, speed in ((base, 1.5), (monitor, 1.56)):
        world["medium"]["anomaly_velocity"] = speed
        run = simulate_world(world, backend="native", quiet=True, save_wavefield=False)
        np.savez(path, world_json=json.dumps(survey), time=run.time, shot_mode=run.shot_mode,
                 source_coordinates=run.source_coordinates, receiver_coordinates=run.receiver_coordinates,
                 receiver_traces=run.receiver_traces)
    args = ["invert-change", str(base), str(monitor), "--out", str(out),
            "--smoothness", "1e-10", "--magnitude", "1e-9", "--iterations", "2"]
    assert main(args) == 2
    with pytest.raises(ValidationError, match="scalar"):
        invert_change(base, monitor, out, smoothness=1e-10, magnitude=1e-9,
                      background_speed=np.full((19, 21), 1.5))
    assert not out.exists()
    assert main([*args, "--background-speed", "1.5"]) == 0
    assert validate_artifact_path(out, strict=True)["ok"]
    with np.load(out) as archive:
        expected = archive["delta_mass"]
    assert np.any(expected)
    with np.load(base) as run:
        arrays = dict(run)
    survey["medium"] = {"background_velocity": 1.5}
    with pytest.raises(ValidationError, match="anomaly"):
        ForwardConfig.from_world(survey | {"name": "observed"})
    np.savez(base, **(arrays | {"world_json": json.dumps(survey)}))
    assert main(args) == 0
    with np.load(out) as archive:
        np.testing.assert_array_equal(archive["delta_mass"], expected)
