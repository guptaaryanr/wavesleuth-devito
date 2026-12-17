"""Linearised imaging of squared-slowness changes from aligned surveys."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .backends import ForwardConfig
from .backends.native import require_native_forward
from .exceptions import ValidationError, WaveSleuthError
from .field import check_survey, read_observation, survey_traces, validate_field_execution, variable_region
from .io import ensure_parent
from .metadata import base_metadata


@dataclass
class ChangeResult:
    delta_mass: np.ndarray
    predicted: np.ndarray
    residuals: np.ndarray
    true_residual: float
    status: str
    applications: int
    restarts: int
    stats: dict[str, float | int]


def _grid(values, config: ForwardConfig, label: str, *, positive: bool) -> np.ndarray:
    if np.asarray(values).dtype.kind not in "iuf":
        raise ValidationError(f"{label} must be real.")
    grid = np.asarray(values, dtype=np.float64)
    if grid.ndim == 0:
        grid = np.full(config.shape, grid.item())
    if (grid.shape != config.shape or not np.isfinite(grid).all()
            or np.any(grid <= 0 if positive else grid < 0)):
        raise ValidationError(f"Invalid {label} values or grid shape.")
    return np.require(grid, requirements=["C", "A"])


def validate_change_controls(smoothness, magnitude, preconditioner, max_iterations, rtol, atol):
    if (not np.isfinite([smoothness, magnitude, rtol, atol]).all()
            or smoothness < 0 or magnitude <= 0 or min(rtol, atol) < 0):
        raise ValidationError("Use finite nonnegative smoothing and tolerances, and positive magnitude.")
    if type(max_iterations) is not int or not 0 <= max_iterations <= np.iinfo(np.intp).max:
        raise ValidationError("Use a nonnegative integer iteration limit.")
    if preconditioner not in {"none", "jacobi", "ssor"}:
        raise ValidationError("Choose none, jacobi or ssor for the preconditioner.")


def baseline_mass(config: ForwardConfig, speed: np.ndarray) -> np.ndarray:
    """Check stability and representability for a baseline grid or archived scalar."""
    config.check_stability(speed)
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        mass = 1 / np.square(speed, dtype=np.float64)
    if not np.all(np.isfinite(mass) & (mass >= np.finfo(float).tiny)):
        raise ValidationError("Unrepresentable baseline squared slowness.")
    return np.asarray(mass)


def reconstruct_change(
    config: ForwardConfig,
    delta_data: np.ndarray,
    background_velocity: float | np.ndarray,
    *,
    smoothness: float,
    magnitude: float,
    active: np.ndarray | None = None,
    diffusivity: np.ndarray | None = None,
    preconditioner: str = "none",
    max_iterations: int = 30,
    rtol: float = 1.e-6,
    atol: float = 0.,
    backend: str = "native",
    threads: int = 1,
    storage: str = "full",
    interval: int = 0,
    memory_bytes: int = 0,
) -> ChangeResult:
    """Fit monitor minus baseline data using the Jacobian at the supplied baseline.

    The solution is a signed increment in squared slowness. No positivity
    projection is applied. The residual history measures the normal equations.
    """
    check_survey(config)
    validate_field_execution(config, backend, threads, storage, interval, memory_bytes)
    validate_change_controls(smoothness, magnitude, preconditioner, max_iterations, rtol, atol)
    speed = _grid(background_velocity, config, "baseline velocity", positive=True)
    mass = baseline_mass(config, speed)
    if active is not None:
        active = np.require(active, requirements=["C", "A"])
        if active.shape != config.shape or active.dtype != bool or not active.any():
            raise ValidationError("Expected a Boolean mask with at least one active cell.")
    if diffusivity is not None:
        diffusivity = _grid(diffusivity, config, "diffusivity", positive=False)
    data = survey_traces(delta_data, config, "Trace changes")
    native = require_native_forward(backend)
    if not hasattr(native.Forward64, "solve_change"):
        raise WaveSleuthError("Rebuild wavesleuth_native with change reconstruction support.")
    try:
        solver = native.Forward64(**(asdict(config) | {"save_wavefield": False}), execution=backend)
        result = solver.solve_change(
            mass, data, smoothness=smoothness, magnitude=magnitude, diffusivity=diffusivity, active=active,
            storage=storage, interval=interval, threads=threads, memory_bytes=memory_bytes,
            preconditioner=preconditioner, max_iterations=max_iterations, rtol=rtol, atol=atol,
        )
    except (ValueError, RuntimeError, OverflowError, TypeError) as exc:
        raise WaveSleuthError(f"Change reconstruction failed. {exc}") from exc
    result["residuals"] = np.asarray(result["residuals"])
    return ChangeResult(**result)


def invert_change(
    baseline_path: str | Path,
    monitor_path: str | Path,
    out_path: str | Path,
    *,
    smoothness: float,
    magnitude: float,
    background_speed: float | None = None,
    fixed_border: int = 1,
    preconditioner: str = "none",
    max_iterations: int = 30,
    rtol: float = 1.e-6,
    atol: float = 0.,
    backend: str = "native",
    threads: int = 1,
    storage: str = "full",
    interval: int = 0,
    memory_bytes: int = 0,
) -> ChangeResult:
    """Subtract two measured surveys, using a public constant reference speed."""
    base, monitor, output = map(Path, (baseline_path, monitor_path, out_path))
    if output.suffix != ".npz" or (output.exists() and any(p.exists() and output.samefile(p) for p in (base, monitor))):
        raise ValidationError("Use a separate .npz output for change reconstruction.")
    cfg, before, first, speed = read_observation(base)
    other, after, second, _ = read_observation(monitor)
    if cfg != other:
        raise ValidationError("Baseline and monitor must share the same survey and simulation settings.")
    if background_speed is not None:
        speed = background_speed
    if speed is None or np.ndim(speed) != 0:
        raise ValidationError("Supply a scalar background speed for a change archive.")
    active = variable_region(cfg, fixed_border)
    difference = np.subtract(after, before, dtype=np.float64)
    options = dict(smoothness=smoothness, magnitude=magnitude, preconditioner=preconditioner,
                   max_iterations=max_iterations, rtol=rtol, atol=atol, backend=backend, threads=threads,
                   storage=storage, interval=interval, memory_bytes=memory_bytes)
    fit = reconstruct_change(cfg, difference, speed, active=active, **options)
    if fit.status == "breakdown":
        raise WaveSleuthError("Krylov breakdown. Check the data scale and regularisation strengths.")
    try:
        np.savez_compressed(
            ensure_parent(output), **base_metadata(), **options, method="invert-change",
            baseline_backend=first, monitor_backend=second, survey_json=json.dumps(asdict(cfg), sort_keys=True),
            background_speed=speed, active=active, delta_data=difference, predicted=fit.predicted,
            delta_mass=fit.delta_mass, residuals=fit.residuals, true_residual=fit.true_residual,
            status=fit.status, applications=fit.applications, restarts=fit.restarts,
            stats_json=json.dumps(fit.stats, sort_keys=True),
        )
    except OSError as exc:
        raise WaveSleuthError(f"Cannot save change reconstruction {output}. {exc}") from exc
    return fit
