"""Forward simulation, observation noise and the v1 compatibility API."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from .backends import DEFAULT_BACKEND, ForwardConfig, create_forward_backend
from .backends.devito import DevitoBackend, ricker_wavelet, sponge_damping
from .exceptions import ValidationError
from .geometry import check_points_inside_domain
from .io import save_run_npz
from .world import validate_world, velocity_model_from_world


@dataclass
class SimulationResult:
    """In-memory result of one forward simulation."""

    receiver_traces: np.ndarray
    time: np.ndarray
    velocity_model: np.ndarray
    source_coordinates: np.ndarray
    receiver_coordinates: np.ndarray
    final_wavefield: np.ndarray | None
    snapshots: np.ndarray | None
    world: dict[str, Any]
    backend: str = "unknown"
    shot_mode: str = "simultaneous"


def estimate_cfl(world: dict[str, Any], velocity_model: np.ndarray | None = None) -> float:
    """Estimate the 2D CFL number for a world."""
    config = ForwardConfig.from_world(world)
    return config.cfl(velocity_model if velocity_model is not None else velocity_model_from_world(world))


def validate_stability(world: dict[str, Any], velocity_model: np.ndarray | None = None) -> None:
    """Apply the historical CFL screen."""
    config = ForwardConfig.from_world(world)
    config.check_stability(velocity_model if velocity_model is not None else velocity_model_from_world(world))


def sponge_damping_model(world: dict[str, Any]) -> np.ndarray:
    """Return the reference quadratic sponge for a world."""
    return sponge_damping(ForwardConfig.from_world(world))


def _shift_1d_with_zeros(trace: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0:
        return trace.copy()
    out = np.zeros_like(trace)
    if shift > 0:
        out[shift:] = trace[:-shift]
    else:
        out[:shift] = trace[-shift:]
    return out


def apply_trace_noise(
    traces: np.ndarray,
    *,
    dt: float,
    noise_level: float = 0.0,
    receiver_dropout: float = 0.0,
    amplitude_jitter: float = 0.0,
    time_jitter: float = 0.0,
    seed: int = 20260203,
) -> np.ndarray:
    """Apply deterministic synthetic observation imperfections to traces.

    `noise_level` is relative to global trace RMS. `receiver_dropout` zeros a
    fraction of receiver channels. `amplitude_jitter` applies multiplicative
    per-channel gains. `time_jitter` shifts each shot/receiver trace by a small
    integer number of samples derived from seconds.
    """
    arr = np.asarray(traces, dtype=np.float32).copy()
    if arr.ndim not in {2, 3}:
        raise ValidationError(f"Trace noise supports 2D or 3D trace arrays, got shape {arr.shape}.")
    if noise_level < 0.0 or receiver_dropout < 0.0 or amplitude_jitter < 0.0 or time_jitter < 0.0:
        raise ValidationError("Noise parameters must be non-negative.")
    if receiver_dropout >= 1.0:
        raise ValidationError("receiver_dropout must be less than 1.0.")
    rng = np.random.default_rng(int(seed))

    if amplitude_jitter > 0.0:
        if arr.ndim == 2:
            gains = rng.normal(loc=1.0, scale=float(amplitude_jitter), size=(1, arr.shape[1]))
        else:
            gains = rng.normal(loc=1.0, scale=float(amplitude_jitter), size=(arr.shape[0], 1, arr.shape[2]))
        arr = (arr * gains.astype(np.float32)).astype(np.float32)

    if time_jitter > 0.0:
        max_shift = int(round(float(time_jitter) / float(dt)))
        if max_shift > 0:
            if arr.ndim == 2:
                for irec in range(arr.shape[1]):
                    shift = int(rng.integers(-max_shift, max_shift + 1))
                    arr[:, irec] = _shift_1d_with_zeros(arr[:, irec], shift)
            else:
                for ishot in range(arr.shape[0]):
                    for irec in range(arr.shape[2]):
                        shift = int(rng.integers(-max_shift, max_shift + 1))
                        arr[ishot, :, irec] = _shift_1d_with_zeros(arr[ishot, :, irec], shift)

    if receiver_dropout > 0.0:
        nrec = arr.shape[-1]
        keep = rng.random(nrec) >= float(receiver_dropout)
        if not bool(np.any(keep)):
            keep[int(rng.integers(0, nrec))] = True
        if arr.ndim == 2:
            arr[:, ~keep] = 0.0
        else:
            arr[:, :, ~keep] = 0.0

    if noise_level > 0.0:
        rms = float(np.sqrt(np.mean(arr * arr))) if np.any(arr) else 1.0
        scale = float(noise_level) * max(rms, 1.0e-12)
        arr = (arr + rng.normal(0.0, scale, size=arr.shape).astype(np.float32)).astype(np.float32)
    return arr.astype(np.float32)


def noise_config_from_world(world: dict[str, Any]) -> dict[str, float | int]:
    """Return normalized noise settings from world metadata."""
    noise = world.get("simulation", {}).get("noise", {}) or {}
    return {
        "noise_level": float(noise.get("noise_level", 0.0)),
        "receiver_dropout": float(noise.get("receiver_dropout", 0.0)),
        "amplitude_jitter": float(noise.get("amplitude_jitter", 0.0)),
        "time_jitter": float(noise.get("time_jitter", 0.0)),
        "seed": int(noise.get("seed", 20260203)),
    }


class DevitoAcoustic2D(DevitoBackend):
    """Legacy direct solver. All configured sources fire together."""

    def __init__(self, world: dict[str, Any], *, save_wavefield: bool = False, quiet: bool = False) -> None:
        config = ForwardConfig.from_world(world, shot_mode="simultaneous", save_wavefield=save_wavefield)
        self.world = copy.deepcopy(world)
        self.world["simulation"]["shot_mode"] = config.shot_mode
        super().__init__(config, quiet=quiet)

    def run_for_source(self, velocity_model: np.ndarray, source_coordinate: np.ndarray | list[float] | tuple[float, float]) -> "SimulationResult":
        """Run a single-source shot by updating the sparse source coordinate."""
        if self.src_coords.shape[0] != 1:
            raise ValidationError("run_for_source requires a solver constructed with exactly one source point.")
        coord = np.asarray(source_coordinate, dtype=np.float32).reshape(1, 2)
        check_points_inside_domain(self.world, coord, label="sources")
        self.src.coordinates.data[:, :] = coord
        old = self.src_coords.copy()
        self.src_coords = coord.copy()
        try:
            result = self.run(velocity_model)
            result.world["acquisition"]["sources"] = [{"x": float(coord[0, 0]), "z": float(coord[0, 1])}]
            return result
        finally:
            self.src_coords = old
            self.src.coordinates.data[:, :] = old

    def run(self, velocity_model: np.ndarray) -> SimulationResult:
        vm = self.config.prepare_velocity(velocity_model)
        output = self.propagate(vm)
        return SimulationResult(
            receiver_traces=output.traces[0],
            time=self.time.copy(),
            velocity_model=vm.copy(),
            source_coordinates=self.src_coords.copy(),
            receiver_coordinates=self.rec_coords.copy(),
            final_wavefield=output.final_wavefield,
            snapshots=output.snapshots,
            world=copy.deepcopy(self.world),
            backend=self.name,
        )


class ForwardTraceEngine:
    """Reusable forward trace engine for repeated candidate simulations."""

    def __init__(
        self,
        world: dict[str, Any],
        *,
        shot_mode: str | None = None,
        save_wavefield: bool = False,
        quiet: bool = False,
        backend: str = DEFAULT_BACKEND,
    ) -> None:
        self.config = ForwardConfig.from_world(world, shot_mode=shot_mode, save_wavefield=save_wavefield)
        self.mode = self.config.shot_mode
        self.world = copy.deepcopy(world)
        self.world["simulation"]["shot_mode"] = self.mode
        self.src_coords = np.asarray(self.config.sources, dtype=np.float32)
        self.rec_coords = np.asarray(self.config.receivers, dtype=np.float32)
        self.nt, self.dt = self.config.nt, self.config.dt
        self.time = self.config.time_axis()
        self.save_wavefield = self.config.save_wavefield
        self._single_gather = self.mode == "simultaneous" or self.src_coords.shape[0] == 1
        self.solver = create_forward_backend(backend, self.config, quiet=quiet)
        self.backend = self.solver.name

    def run(self, velocity_model: np.ndarray) -> SimulationResult:
        """Borrow one model and return independent arrays in the v1 layout."""
        vm = self.config.prepare_velocity(velocity_model)
        output = self.solver.propagate(vm)
        output.validate(self.config)
        return SimulationResult(
            receiver_traces=output.traces[0] if self._single_gather else output.traces,
            time=self.time.copy(),
            velocity_model=vm.copy(),
            source_coordinates=self.src_coords.copy(),
            receiver_coordinates=self.rec_coords.copy(),
            final_wavefield=output.final_wavefield,
            snapshots=output.snapshots,
            world=copy.deepcopy(self.world),
            shot_mode=self.mode,
            backend=self.backend,
        )


def simulate_traces_for_velocity_model(
    world: dict[str, Any],
    velocity_model: np.ndarray,
    *,
    shot_mode: str | None = None,
    quiet: bool = False,
    backend: str = DEFAULT_BACKEND,
) -> np.ndarray:
    """Return receiver traces for a supplied velocity model."""
    engine = ForwardTraceEngine(world, shot_mode=shot_mode, save_wavefield=False, quiet=quiet, backend=backend)
    return engine.run(velocity_model).receiver_traces


def simulate_velocity_model(
    world: dict[str, Any],
    velocity_model: np.ndarray,
    *,
    shot_mode: str | None = None,
    save_wavefield: bool = True,
    quiet: bool = False,
    backend: str = DEFAULT_BACKEND,
) -> SimulationResult:
    """Run a supplied velocity model and return a complete simulation result."""
    engine = ForwardTraceEngine(
        world, shot_mode=shot_mode, save_wavefield=save_wavefield, quiet=quiet, backend=backend
    )
    return engine.run(velocity_model)


def _merge_noise_overrides(world: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(world)
    base = noise_config_from_world(merged)
    explicitly_requested = False
    for key, value in overrides.items():
        if value is not None:
            base[key] = value
            explicitly_requested = True
    if explicitly_requested or any(float(base[k]) > 0.0 for k in ("noise_level", "receiver_dropout", "amplitude_jitter", "time_jitter")):
        merged.setdefault("simulation", {})["noise"] = {
            "noise_level": float(base["noise_level"]),
            "receiver_dropout": float(base["receiver_dropout"]),
            "amplitude_jitter": float(base["amplitude_jitter"]),
            "time_jitter": float(base["time_jitter"]),
            "seed": int(base["seed"]),
        }
    return merged


def simulate_world(
    world: dict[str, Any],
    *,
    out_path: str | None = None,
    save_wavefield: bool = True,
    quiet: bool = False,
    backend: str = DEFAULT_BACKEND,
    shot_mode: str | None = None,
    noise_level: float | None = None,
    receiver_dropout: float | None = None,
    amplitude_jitter: float | None = None,
    time_jitter: float | None = None,
    noise_seed: int | None = None,
) -> SimulationResult:
    """Create the velocity model, simulate traces, optionally add observation noise, and save a `.npz`."""
    world_for_run = _merge_noise_overrides(
        world,
        {
            "noise_level": noise_level,
            "receiver_dropout": receiver_dropout,
            "amplitude_jitter": amplitude_jitter,
            "time_jitter": time_jitter,
            "seed": noise_seed,
        },
    )
    validate_world(world_for_run)
    velocity_model = velocity_model_from_world(world_for_run)
    result = simulate_velocity_model(
        world_for_run,
        velocity_model,
        shot_mode=shot_mode,
        save_wavefield=save_wavefield,
        quiet=quiet,
        backend=backend,
    )
    noise = noise_config_from_world(world_for_run)
    if any(float(noise[k]) > 0.0 for k in ("noise_level", "receiver_dropout", "amplitude_jitter", "time_jitter")):
        result.receiver_traces = apply_trace_noise(
            result.receiver_traces,
            dt=float(result.time[1] - result.time[0]) if result.time.shape[0] > 1 else float(world_for_run["simulation"]["dt"]),
            noise_level=float(noise["noise_level"]),
            receiver_dropout=float(noise["receiver_dropout"]),
            amplitude_jitter=float(noise["amplitude_jitter"]),
            time_jitter=float(noise["time_jitter"]),
            seed=int(noise["seed"]),
        )
    if out_path is not None:
        save_simulation_result(result, out_path)
    return result


def save_simulation_result(result: SimulationResult, path: str) -> None:
    """Save a `SimulationResult` to disk."""
    save_run_npz(
        path,
        receiver_traces=result.receiver_traces,
        time=result.time,
        velocity_model=result.velocity_model,
        source_coordinates=result.source_coordinates,
        receiver_coordinates=result.receiver_coordinates,
        final_wavefield=result.final_wavefield,
        snapshots=result.snapshots,
        world_json=json.dumps(result.world, sort_keys=True),
        shot_mode=result.shot_mode,
        backend=result.backend,
    )
