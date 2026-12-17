"""Verify constrained model updates, misfit history and the measurement-only CLI."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from wavesleuth_devito.backends import ForwardConfig
from wavesleuth_devito.blind import blind_observed_run, public_world_from_secret
from wavesleuth_devito.cli import main
from wavesleuth_devito.exceptions import ValidationError
from wavesleuth_devito.field import reconstruct_field
from wavesleuth_devito.simulation import simulate_world
from wavesleuth_devito.validation import validate_artifact_path
from wavesleuth_devito.world import make_default_world


@pytest.fixture
def survey():
    world = make_default_world("circle", acquisition="crossfire")
    world["grid"].update(nx=19, nz=21)
    world["simulation"].update(dt=0.009, nt=88, source_frequency=5., boundary="sponge",
                               sponge_width=2, sponge_strength=6.)
    return world


@pytest.mark.native
def test_projected_steps_match_weighted_residual_and_free_cells(native, survey):
    cfg = ForwardConfig.from_world(survey)
    solver = native.Forward64(**asdict(cfg))
    x, z = np.indices(cfg.shape)
    start = 1.45 + x / 1000
    mask = (x > 4) & (x < 13) & (z > 4) & (z < 16)
    measured = solver.propagate(start + 0.12 * mask)[0]
    weights = np.full_like(measured, 0.35)
    weights[0] = 0
    weights[:, :, 3] = 1
    reference = solver.loss_gradient(1 / start**2, measured, weights)
    gradient = reference["gradient"]
    models = []
    result = reconstruct_field(
        cfg, measured, start, active=mask, weights=weights, iterations=5,
        min_speed=1.4, max_speed=1.51, max_step=.08,
        on_step=lambda speed, loss: models.append(speed),
    )
    assert len(result.loss) == len(models) == len(result.steps) + 1
    assert len(result.steps) and result.trials >= len(result.steps)
    assert np.all(np.diff(result.loss) < 0)
    np.testing.assert_array_equal(result.mass[~mask], result.initial_mass[~mask])
    np.testing.assert_array_equal(result.velocity, models[-1])
    np.testing.assert_array_equal(result.predicted, solver.predict_mass(result.mass))
    # Reproduce the first update using the chain rule and check the actual
    # projected slope rather than the (steeper) unconstrained direction.
    direction = np.where(mask, -gradient / start**2, 0.)
    trial = (1 + result.steps[0] * direction / np.max(np.abs(direction))) / start**2
    m1 = np.clip(trial, 1 / 1.51**2, 1 / 1.4**2)
    np.testing.assert_allclose(1 / models[1]**2, m1, rtol=2e-14)
    assert result.loss[1] <= result.loss[0] + 1e-4 * np.sum(gradient * (m1 - 1 / start**2))
    for model, recorded in zip(models, result.loss, strict=True):
        assert np.min(model) >= 1.4 - 1e-14 and np.max(model) <= 1.51 + 1e-14
        residual = weights * (solver.predict_mass(1 / model**2) - measured)
        assert recorded == pytest.approx(0.5 * np.sum(residual**2), rel=1e-11, abs=0)


@pytest.mark.native
def test_stationary_model_in_single_gather_and_checkpointed_descent(native, survey):
    cfg = ForwardConfig.from_world(survey, shot_mode="simultaneous")
    solver = native.Forward64(**asdict(cfg))
    observed = solver.predict_mass(np.full(cfg.shape, 1 / 1.5**2))[0]
    exact = reconstruct_field(cfg, observed, 1.5)
    assert exact.stop == "stationary" and exact.trials == 0
    np.testing.assert_array_equal(exact.loss, [0.])
    full = reconstruct_field(cfg, observed, 1.48, iterations=2, max_step=1.)
    replay = reconstruct_field(cfg, observed, 1.48, iterations=2, max_step=1.,
                               storage="checkpoint", interval=11)
    assert len(full.steps) == 2 and full.trials > len(full.steps)
    np.testing.assert_array_equal(full.mass, replay.mass)
    np.testing.assert_array_equal(full.loss, replay.loss)


@pytest.mark.native
@pytest.mark.parametrize(("backend", "threads"), [("openmp", 3), ("cuda", 1)])
def test_accelerated_reconstruction_matches_serial(native, survey, backend, threads):
    if backend not in native.forward_backends or (backend == "cuda" and not native.cuda_status()["available"]):
        pytest.skip(f"{backend} unavailable")
    cfg = ForwardConfig.from_world(survey)
    solver = native.Forward64(**asdict(cfg))
    active = np.zeros(cfg.shape, bool)
    active[5:-5, 5:-5] = True
    observed = solver.propagate(1.5 + .06 * active)[0]
    serial = reconstruct_field(cfg, observed, 1.5, active=active, iterations=3)
    parallel = reconstruct_field(cfg, observed, 1.5, active=active, iterations=3, backend=backend, threads=threads)
    np.testing.assert_allclose(parallel.mass, serial.mass, rtol=1e-11, atol=0)
    np.testing.assert_allclose(parallel.loss, serial.loss, rtol=1e-10, atol=0)
    np.testing.assert_array_equal(parallel.steps, serial.steps)
    np.testing.assert_array_equal(parallel.mass[~active], serial.initial_mass[~active])


@pytest.fixture
def saved_run(native, survey, tmp_path):
    raw = tmp_path / "run.npz"
    simulate_world(survey, out_path=raw, backend="native", save_wavefield=False, quiet=True)
    return raw


@pytest.mark.native
def test_invert_field_uses_only_public_survey_and_data(saved_run, survey, tmp_path):
    raw, blind = saved_run, tmp_path / "blind.npz"
    blind_observed_run(raw, blind, public_world_from_secret(survey))
    paths = []
    for run in (raw, blind):
        out = tmp_path / f"field-{run.name}"
        assert main(["invert-field", str(run), "--out", str(out), "--iterations", "2",
                     "--fixed-border", "3"]) == 0
        assert main(["validate", "--strict", str(out)]) == 0
        assert validate_artifact_path(out)["kind"] == "field"
        paths.append(out)
    with np.load(paths[0]) as data, np.load(paths[1]) as other:
        for key in ("initial_mass", "mass", "predicted", "steps", "loss"):
            np.testing.assert_array_equal(data[key], other[key])
        assert "world_json" not in data and "anomaly" not in data["survey_json"].item()
        assert data["active"].sum() == (19 - 6) * (21 - 6)
        assert len(data["loss"]) == 3
        edited = dict(data)
    edited["mass"][0, 0] *= 1.01
    edited["predicted"] *= 0
    bad = tmp_path / "bad.npz"
    np.savez(bad, **edited)
    report = validate_artifact_path(bad)
    assert not report["ok"] and "a fixed cell changed" in report["errors"]
    assert "final loss disagrees with receiver residuals" in report["errors"]
    with np.load(paths[0]) as data:
        np.savez(bad, **(dict(data) | {"schema_version": "unknown"}))
    assert validate_artifact_path(bad)["ok"]
    assert "incompatible field schema" in validate_artifact_path(bad, strict=True)["errors"]
    assert main(["invert-field", str(raw), "--out", str(raw)]) == 2


@pytest.mark.native
def test_strict_field_validation_rejects_inconsistent_metadata_and_data(saved_run, tmp_path):
    out = tmp_path / "field.npz"
    assert main(["invert-field", str(saved_run), "--out", str(out), "--iterations", "1"]) == 0
    assert validate_artifact_path(out, strict=True)["ok"]
    with np.load(out) as data:
        archive = dict(data)
    survey = json.loads(archive["survey_json"].item())
    outside = [[-1., 0.], *survey["sources"][1:]]
    for setting in (dict(sources=outside), dict(boundary="invalid"), dict(dt=-1.),
                    dict(frequency=-2.), dict(save_wavefield=True)):
        np.savez(out, **(archive | {"survey_json": json.dumps(survey | setting)}))
        assert not validate_artifact_path(out, strict=True)["ok"], setting
    for change in (
        dict(threads=1.5), dict(iterations=1.5), dict(interval=-1), dict(memory_bytes=-1),
        dict(max_step=np.inf), dict(trials=9999), dict(observed=archive["observed"].astype(complex)),
    ):
        np.savez(out, **(archive | change))
        assert not validate_artifact_path(out, strict=True)["ok"], list(change)


@pytest.mark.native
def test_invalid_observations_and_options_leave_no_output(saved_run, survey, tmp_path, capsys):
    out = tmp_path / "field.npz"
    args = ["invert-field", str(saved_run), "--out", str(out)]
    for flags in (["--threads", "0"], ["--storage", "checkpoint", "--interval", "-1"], ["--memory-mib", "-1"]):
        assert main(args + flags) == 2
        error = capsys.readouterr().err
        assert "array(" not in error and 0 < len(error) < 300
    with np.load(saved_run) as data:
        run = dict(data)
    survey["simulation"]["nt"] = np.inf
    for change in (
        dict(time=run["time"] + 1.), dict(shot_mode="unknown"),
        dict(receiver_traces=run["receiver_traces"] + 1j), dict(world_json=json.dumps(survey)),
    ):
        np.savez(saved_run, **(run | change))
        assert main(args) == 2, list(change)
    saved_run.write_bytes(b"")
    assert main(args) == 2
    assert not out.exists()


@pytest.mark.parametrize("bad", [
    dict(min_speed=-1), dict(max_speed=1.4), dict(max_speed=5), dict(iterations=0), dict(max_step=0),
    dict(threads=0), dict(threads=2**32), dict(interval=1), dict(memory_bytes=-1), dict(memory_bytes=2**64),
    dict(storage="checkpoint", interval=-1), dict(storage="checkpoint", interval=87),
    dict(backend="cuda", storage="selective"), dict(iterations=2**64),
    dict(active=np.zeros((19, 21), bool)), dict(active=np.ones((19, 21))), dict(active=np.ones((5, 5), bool)),
    dict(weights=np.zeros((3, 88, 10))), dict(weights=np.full((3, 88, 10), -1.)), dict(weights=np.ones((2, 3))),
])
def test_invalid_field_constraints_fail_before_native_call(survey, bad):
    cfg = ForwardConfig.from_world(survey)
    with pytest.raises(ValidationError):
        reconstruct_field(cfg, np.ones(cfg.trace_shape), 1.5, **bad)
