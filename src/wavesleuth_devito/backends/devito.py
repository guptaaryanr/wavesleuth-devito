"""Independent Devito implementation of the v1 acoustic operator."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..exceptions import DevitoUnavailableError, ValidationError
from .contract import ForwardConfig, ForwardOutput


def _import_devito() -> dict[str, Any]:
    """Import Devito lazily so non-simulation commands work without it."""
    try:
        from devito import Eq, Function, Grid, Operator, SparseTimeFunction, TimeFunction, configuration, solve
    except Exception as exc:
        raise DevitoUnavailableError(
            "The Devito backend could not be imported. Install it with "
            "python -m pip install -e '.[devito]' or select --backend native "
            "if you built the C++ extension."
        ) from exc
    return {
        "Eq": Eq,
        "Function": Function,
        "Grid": Grid,
        "Operator": Operator,
        "SparseTimeFunction": SparseTimeFunction,
        "TimeFunction": TimeFunction,
        "configuration": configuration,
        "solve": solve,
    }


def ricker_wavelet(frequency: float, time: np.ndarray, *, t0: float | None = None) -> np.ndarray:
    """Return a Ricker wavelet sampled at `time`."""
    frequency = float(frequency)
    if frequency <= 0.0:
        raise ValidationError("Ricker frequency must be positive.")
    if t0 is None:
        t0 = 1.5 / frequency
    arg = np.pi * frequency * (np.asarray(time, dtype=np.float64) - float(t0))
    arg2 = arg * arg
    return ((1.0 - 2.0 * arg2) * np.exp(-arg2)).astype(np.float32)


def sponge_damping(config: ForwardConfig) -> np.ndarray:
    """Quadratic edge damping in grid cells."""
    nx, nz = config.shape
    width, strength = config.sponge_width, config.sponge_strength
    if config.boundary != "sponge" or width <= 0 or strength <= 0:
        return np.zeros(config.shape, dtype=np.float32)
    width = min(width, max(1, min(nx, nz) // 2 - 1))
    ix = np.minimum(np.arange(nx), nx - 1 - np.arange(nx))[:, None]
    iz = np.minimum(np.arange(nz), nz - 1 - np.arange(nz))[None, :]
    dist = np.minimum(ix, iz).astype(np.float32)
    taper = np.clip((float(width) - dist) / float(width), 0.0, 1.0)
    return (strength * taper * taper).astype(np.float32)


class DevitoBackend:
    """One compiled operator and a mutable set of buffers per acquisition."""

    name = "devito"

    def __init__(self, config: ForwardConfig, *, quiet: bool = False) -> None:
        self.config = config
        self.quiet = quiet
        self.nt, self.dt = config.nt, config.dt
        self.save_wavefield = config.save_wavefield
        self.space_order = config.space_order
        self.frequency = config.frequency
        self.time = config.time_axis()
        sources = config.sources if config.shot_mode == "simultaneous" else config.sources[:1]
        self.src_coords = np.asarray(sources, dtype=np.float32)
        self.rec_coords = np.asarray(config.receivers, dtype=np.float32)
        self.velocity_shape, self.extent = config.shape, config.extent
        self.devito = _import_devito()
        self._build_operator()

    def _build_operator(self) -> None:
        d = self.devito
        if self.quiet:
            try:
                d["configuration"]["log-level"] = "ERROR"
            except Exception:
                pass

        Grid = d["Grid"]
        Function = d["Function"]
        TimeFunction = d["TimeFunction"]
        SparseTimeFunction = d["SparseTimeFunction"]
        Eq = d["Eq"]
        Operator = d["Operator"]
        solve = d["solve"]

        self.grid = Grid(shape=self.velocity_shape, extent=self.extent, dtype=np.float32)
        self.m = Function(name="m", grid=self.grid, space_order=self.space_order)
        self.damp = Function(name="damp", grid=self.grid, space_order=0)
        self.damp.data[:, :] = sponge_damping(self.config)
        u_kwargs: dict[str, Any] = {
            "name": "u",
            "grid": self.grid,
            "time_order": 2,
            "space_order": self.space_order,
        }
        if self.save_wavefield:
            u_kwargs["save"] = self.nt
        self.u = TimeFunction(**u_kwargs)

        self.src = SparseTimeFunction(name="src", grid=self.grid, npoint=self.src_coords.shape[0], nt=self.nt)
        self.src.coordinates.data[:, :] = self.src_coords
        source_signal = ricker_wavelet(self.frequency, self.time)
        self.src.data[:, :] = source_signal[:, None]

        self.rec = SparseTimeFunction(name="rec", grid=self.grid, npoint=self.rec_coords.shape[0], nt=self.nt)
        self.rec.coordinates.data[:, :] = self.rec_coords

        pde = self.m * self.u.dt2 + self.damp * self.u.dt - self.u.laplace
        stencil = Eq(self.u.forward, solve(pde, self.u.forward))
        src_term = self.src.inject(field=self.u.forward, expr=self.src * (self.dt**2) / self.m)
        rec_term = self.rec.interpolate(expr=self.u.forward)
        self.operator = Operator([stencil] + src_term + rec_term, name="wavesleuth_acoustic_forward")

    def propagate(self, velocity: np.ndarray) -> ForwardOutput:
        """Run all shots using the independent v1 coefficient calculation."""
        self.m.data[:, :] = 1.0 / (velocity * velocity)
        traces = np.empty(self.config.trace_shape, dtype=np.float32)
        try:
            for shot, gather in enumerate(traces):
                if self.config.shot_mode == "sequential":
                    self.src.coordinates.data[0, :] = self.config.sources[shot]
                # Also discard halo writes left by a preceding boundary source.
                self.u.data_with_halo[:] = 0.0
                self.rec.data[:] = 0.0
                self.operator(time=self.nt - 2, dt=self.dt)
                gather[:] = self.rec.data
        finally:
            if self.config.shot_mode == "sequential":
                self.src.coordinates.data[:, :] = self.src_coords

        if not self.save_wavefield:
            return ForwardOutput(traces)
        full = np.asarray(self.u.data, dtype=np.float32)
        return ForwardOutput(traces, full[-1].copy(), full[::max(1, self.nt // 12)].copy())
