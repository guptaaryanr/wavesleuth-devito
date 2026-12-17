"""Projected least squares on a continuous field of squared slowness."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable
from zipfile import BadZipFile

import numpy as np

from .backends import ForwardConfig
from .backends.native import require_native_forward
from .exceptions import ValidationError, WaveSleuthError
from .io import backend_from_run, ensure_parent
from .metadata import base_metadata

MAX_LINE_TRIALS = 16


@dataclass
class FieldResult:
    initial_mass: np.ndarray
    mass: np.ndarray
    active: np.ndarray
    predicted: np.ndarray
    loss: np.ndarray
    steps: np.ndarray
    trials: int
    stop: str

    @property
    def velocity(self) -> np.ndarray:
        return 1 / np.sqrt(self.mass)


def survey_traces(data, config: ForwardConfig, label: str) -> np.ndarray:
    if np.asarray(data).dtype.kind not in "iuf":
        raise ValidationError(f"{label} must be real numeric samples.")
    traces = np.require(data, dtype=np.float64, requirements=["C", "A"])
    if config.trace_shape[0] == 1 and traces.shape == config.trace_shape[1:]:
        traces = traces[None]
    if traces.shape != config.trace_shape or not np.isfinite(traces).all():
        raise ValidationError(f"{label} must contain finite values of shape {config.trace_shape}.")
    return traces


def validate_field_execution(config: ForwardConfig, backend: str, threads: int, storage: str,
                             interval: int, memory_bytes: int) -> None:
    """Check native options before crossing the binding or trusting saved settings."""
    if backend not in {"native", "openmp", "cuda"}:
        raise ValidationError("Field inversion requires a native, openmp or cuda solver.")
    if (storage not in {"full", "selective", "checkpoint", "recompute"}
            or (backend == "cuda" and storage != "full")):
        raise ValidationError(f"Unsupported field storage for {backend}.")
    if type(threads) is not int or not 1 <= threads <= np.iinfo(np.intc).max:
        raise ValidationError("Threads must be a positive native integer.")
    if type(interval) is not int or not 0 <= interval <= (config.nt - 2 if storage == "checkpoint" else 0):
        raise ValidationError("Only checkpoint storage allows a nonzero interval, from 1 to nt-2.")
    if type(memory_bytes) is not int or not 0 <= memory_bytes <= np.iinfo(np.uintp).max:
        raise ValidationError("Memory limit must be a nonnegative number of bytes within the platform range.")


def validate_field_limits(iterations: int, max_step: float) -> None:
    if (type(iterations) is not int or not 1 <= iterations <= np.iinfo(np.intp).max
            or not (np.isfinite(max_step) and max_step > 0)):
        raise ValidationError("Supply a positive iteration limit and a finite positive step.")


def check_survey(config: ForwardConfig) -> None:
    """Directly constructed and archived surveys can bypass world validation."""
    if (len(config.shape) != 2 or any(type(n) is not int or n < 5 for n in config.shape)
            or type(config.nt) is not int or config.nt < 3 or len(config.extent) != 2
            or not all(np.isfinite(x) and x > 0 for x in (*config.extent, config.dt, config.frequency))):
        raise ValidationError("Invalid field grid, time sampling or source frequency.")
    if (config.shot_mode not in {"simultaneous", "sequential"}
            or type(config.space_order) is not int or config.space_order not in {2, 4}
            or config.boundary not in {"none", "sponge", "dirichlet"}
            or type(config.sponge_width) is not int or config.sponge_width < 0
            or not np.isfinite(config.sponge_strength) or config.sponge_strength < 0):
        raise ValidationError("Invalid field shot mode, spatial order or boundary settings.")
    for points in (config.sources, config.receivers):
        xy = np.asarray(points)
        if xy.ndim != 2 or xy.shape[1] != 2 or not xy.size or not np.all((0 <= xy) & (xy <= config.extent)):
            raise ValidationError("Field sources and receivers must be coordinate pairs within the grid.")


def mass_bounds(config: ForwardConfig, min_speed: float, max_speed: float) -> tuple[float, float]:
    """Check the survey and convert the stable speed box to squared slowness."""
    check_survey(config)
    if not (np.isfinite(max_speed) and 0 < min_speed < max_speed):
        raise ValidationError("Speed bounds must be positive, finite and increasing.")
    config.check_stability(np.asarray(max_speed))
    with np.errstate(over="ignore", divide="ignore", under="ignore"):
        lower, upper = 1 / np.square([float(max_speed), float(min_speed)])
    if lower < np.finfo(float).tiny or not np.isfinite(upper):
        raise ValidationError("Speed bounds are outside the supported squared slowness range.")
    return float(lower), float(upper)


def reconstruct_field(
    config: ForwardConfig,
    observed: np.ndarray,
    initial_velocity: float | np.ndarray,
    *,
    active: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    min_speed: float = 1.,
    max_speed: float = 2.5,
    iterations: int = 8,
    max_step: float = 0.05,
    backend: str = "native",
    threads: int = 1,
    storage: str = "full",
    interval: int = 0,
    memory_bytes: int = 0,
    on_step: Callable[[np.ndarray, float], None] | None = None,
) -> FieldResult:
    """Fit receiver data in FP64. The optional observer gets speed and loss
    initially and after each accepted update. Weights multiply residuals.
    """
    lower, upper = mass_bounds(config, min_speed, max_speed)
    validate_field_limits(iterations, max_step)
    validate_field_execution(config, backend, threads, storage, interval, memory_bytes)
    if np.iscomplexobj(initial_velocity):
        raise ValidationError("Initial speeds must be real.")
    speed = np.asarray(initial_velocity, dtype=np.float64)
    if speed.ndim == 0:
        speed = np.full(config.shape, float(speed))
    if speed.shape != config.shape or not np.all((min_speed <= speed) & (speed <= max_speed)):
        raise ValidationError("Initial speeds must lie within the bounds and match the grid.")
    if active is None:
        active = np.ones(config.shape, bool)
    active = np.require(active, requirements=["C", "A"])
    if active.shape != config.shape or active.dtype != bool or not active.any():
        raise ValidationError("Use a boolean grid mask with at least one active cell.")
    data = survey_traces(observed, config, "Observations")
    if weights is not None:
        weights = survey_traces(weights, config, "Weights")
        if np.any(weights < 0) or not np.any(weights):
            raise ValidationError("Weights must be nonnegative with at least one positive sample.")
    native = require_native_forward(backend)
    if not hasattr(native.Forward64, "loss_gradient"):
        raise WaveSleuthError("Rebuild wavesleuth_native with field inversion support.")

    # Work in mass for exact masking and physical bounds. The direction is
    # steepest descent in the relative perturbation p = (mass - m0) / m0.
    m0 = np.ascontiguousarray(1 / np.square(speed))
    mass = m0.copy()
    losses, steps = [], []
    trials, stop = 0, "iteration_limit"
    try:
        solver = native.Forward64(**(asdict(config) | {"save_wavefield": False}), execution=backend)
        for iteration in range(iterations):
            result = solver.loss_gradient(
                mass, data, weights, active=active, threads=threads, storage=storage,
                interval=interval, memory_bytes=memory_bytes,
            )
            if not losses:
                predicted = result["traces"]
                losses.append(result["loss"])
                if on_step:
                    on_step(1 / np.sqrt(mass), losses[-1])
            gradient = result["gradient"]
            workers = result["stats"]["workers"]
            scaled = m0 * gradient
            scaled[~active | ((mass <= lower) & (scaled > 0)) | ((mass >= upper) & (scaled < 0))] = 0
            norm = np.max(np.abs(scaled))
            if norm == 0:
                stop = "stationary"
                break
            direction = -m0 * (scaled / norm)
            step = max_step
            for _ in range(MAX_LINE_TRIALS):
                candidate = np.clip(mass + step * direction, lower, upper)
                slope = float(np.sum(gradient * (candidate - mass)))
                if slope >= 0:
                    break
                # Respect the team limit selected under the gradient scratch cap.
                traces = solver.predict_mass(candidate, threads=workers)
                trials += 1
                residual = traces - data
                if weights is not None:
                    residual *= weights
                loss = 0.5 * float(np.sum(np.square(residual)))
                if loss < losses[-1] and loss <= losses[-1] + 1e-4 * slope:
                    mass, predicted = candidate, traces
                    losses.append(loss)
                    steps.append(step)
                    if on_step:
                        on_step(1 / np.sqrt(mass), loss)
                    break
                step *= 0.5
            if len(steps) == iteration:
                stop = "line_search"
                break
    except (ValueError, TypeError, OverflowError, RuntimeError) as exc:
        raise WaveSleuthError(f"Field inversion failed. {exc}") from exc
    return FieldResult(m0, mass, active, predicted, np.asarray(losses), np.asarray(steps), trials, stop)


def read_observation(path: Path) -> tuple[ForwardConfig, np.ndarray, str, float | None]:
    """Read the public survey and data without accessing any hidden model."""
    try:
        with np.load(path, allow_pickle=False) as run:
            world = json.loads(run["world_json"].item())
            observed = run["receiver_traces"]
            # Infer the layout only for older runs missing the shot mode.
            inferred = "sequential" if observed.ndim == 3 else "simultaneous"
            mode = run["shot_mode"].item() if "shot_mode" in run else inferred
            origin = backend_from_run(run)
            config = ForwardConfig.from_survey(world, shot_mode=mode)
            background = world.get("medium", {}).get("background_velocity")
            if background is not None:
                background = float(background)
                if not np.isfinite(background) or background <= 0:
                    raise ValidationError("Expected a finite positive public background velocity.")
            if observed.shape[-2:] != config.trace_shape[1:]:
                raise ValidationError("Observation dimensions disagree with the survey metadata.")
            for key, expected in (("time", config.time_axis()), ("source_coordinates", config.sources),
                                  ("receiver_coordinates", config.receivers)):
                if not np.array_equal(run[key], np.asarray(expected, dtype=np.float32)):
                    raise ValidationError(f"Observation {key} disagrees with the survey metadata.")
    except (OSError, EOFError, ValueError, TypeError, KeyError, AttributeError, OverflowError, BadZipFile) as exc:
        raise ValidationError(f"Cannot read observed run {path}. {exc}") from exc
    survey_traces(observed, config, "Observations")
    return config, observed.reshape(config.trace_shape), origin, background


def variable_region(config: ForwardConfig, fixed_border: int) -> np.ndarray:
    if not isinstance(fixed_border, int) or fixed_border < 0 or 2 * fixed_border >= min(config.shape):
        raise ValidationError("Fixed border must be nonnegative and leave some cells active.")
    active = np.zeros(config.shape, bool)
    interior = slice(fixed_border, -fixed_border or None)
    active[interior, interior] = True
    return active


def invert_field(
    run_path: str | Path,
    out_path: str | Path,
    *,
    initial_speed: float | None = None,
    fixed_border: int = 1,
    min_speed: float = 1.,
    max_speed: float = 2.5,
    iterations: int = 8,
    max_step: float = 0.05,
    backend: str = "native",
    threads: int = 1,
    storage: str = "full",
    interval: int = 0,
    memory_bytes: int = 0,
) -> FieldResult:
    """Reconstruct from a saved run without loading its model or wavefields."""
    path, output = Path(run_path), Path(out_path)
    if output.suffix != ".npz" or (path.exists() and output.exists() and path.samefile(output)):
        raise ValidationError("Use a separate .npz output for field inversion.")
    config, observed, origin, background = read_observation(path)
    if initial_speed is None:
        if background is None:
            raise ValidationError("Supply an initial speed when the survey omits the background.")
        initial_speed = background
    active = variable_region(config, fixed_border)
    options = dict(min_speed=min_speed, max_speed=max_speed, iterations=iterations, max_step=max_step,
                   backend=backend, threads=threads, storage=storage, interval=interval, memory_bytes=memory_bytes)
    result = reconstruct_field(config, observed, initial_speed, active=active, **options)
    try:
        np.savez_compressed(
            ensure_parent(output), **base_metadata(), **options, method="invert-field",
            observation_backend=origin, survey_json=json.dumps(asdict(config), sort_keys=True),
            initial_mass=result.initial_mass, mass=result.mass, active=result.active, velocity=result.velocity,
            predicted=result.predicted, observed=observed,
            loss=result.loss, steps=result.steps, trials=result.trials, stop=result.stop,
        )
    except OSError as exc:
        raise WaveSleuthError(f"Cannot save field reconstruction {output}. {exc}") from exc
    return result
