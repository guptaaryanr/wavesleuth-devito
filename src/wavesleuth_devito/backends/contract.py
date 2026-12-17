"""Numerical inputs and outputs for one complete, noise-free forward call."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from ..exceptions import ValidationError
from ..geometry import grid_extent, grid_shape, receiver_coordinates, source_coordinates
from ..world import validate_survey, validate_world


@dataclass(frozen=True)
class ForwardConfig:
    """Fixed geometry and sampling, independent of model values and experiment metadata."""

    shape: tuple[int, int]
    extent: tuple[float, float]
    dt: float
    nt: int
    space_order: int
    frequency: float
    sources: tuple[tuple[float, float], ...]
    receivers: tuple[tuple[float, float], ...]
    shot_mode: str
    boundary: str
    sponge_width: int
    sponge_strength: float
    save_wavefield: bool

    @classmethod
    def from_world(
        cls, world: dict[str, Any], *, shot_mode: str | None = None, save_wavefield: bool = False
    ) -> ForwardConfig:
        validate_world(world)
        return cls._from_metadata(world, shot_mode, save_wavefield)

    @classmethod
    def from_survey(cls, survey: dict[str, Any], *, shot_mode: str | None = None) -> ForwardConfig:
        """Build a trace-only configuration from public experiment settings."""
        validate_survey(survey)
        return cls._from_metadata(survey, shot_mode, False)

    @classmethod
    def _from_metadata(cls, world: dict[str, Any], shot_mode: str | None, save_wavefield: bool) -> ForwardConfig:
        sim = world["simulation"]
        mode = sim.get("shot_mode", "simultaneous") if shot_mode is None else shot_mode
        if mode not in {"simultaneous", "sequential"}:
            raise ValidationError("shot_mode must be 'simultaneous' or 'sequential'.")
        extent = grid_extent(world)

        def positions(points: np.ndarray) -> tuple[tuple[float, float], ...]:
            # Keep rounded float32 coordinates but pin an endpoint to its true extent.
            # For example, float32(1.1) lies just outside a length of 1.1.
            x_end, z_end = np.asarray(extent, dtype=np.float32)
            return tuple((extent[0] if x == x_end else float(x),
                          extent[1] if z == z_end else float(z)) for x, z in points)

        config = cls(
            shape=grid_shape(world), extent=extent,
            dt=float(sim["dt"]), nt=int(sim["nt"]), space_order=int(sim["space_order"]),
            frequency=float(sim["source_frequency"]),
            sources=positions(source_coordinates(world)),
            receivers=positions(receiver_coordinates(world)),
            shot_mode=mode, boundary=sim.get("boundary", "none"),
            sponge_width=int(sim.get("sponge_width", 0)),
            sponge_strength=float(sim.get("sponge_strength", 0.0)),
            save_wavefield=bool(save_wavefield),
        )
        if not np.all(np.isfinite((*config.extent, config.dt, config.frequency, config.sponge_strength))):
            raise ValidationError("Grid extents, time step, source frequency and sponge strength must be finite.")
        return config

    @property
    def trace_shape(self) -> tuple[int, int, int]:
        gathers = len(self.sources) if self.shot_mode == "sequential" else 1
        return gathers, self.nt, len(self.receivers)

    def time_axis(self) -> np.ndarray:
        return np.arange(self.nt, dtype=np.float32) * self.dt

    def cfl(self, velocity: np.ndarray) -> float:
        nx, nz = self.shape
        dx, dz = self.extent[0] / (nx - 1), self.extent[1] / (nz - 1)
        return float(np.max(velocity)) * self.dt * float(np.sqrt(1.0 / dx**2 + 1.0 / dz**2))

    def check_stability(self, velocity: np.ndarray) -> None:
        # High-order stencils can require a lower limit.
        cfl = self.cfl(velocity)
        if cfl > 0.85:
            raise ValidationError(
                f"Estimated CFL number is {cfl:.3f}, which is too high for this simple solver. "
                "Decrease simulation.dt, decrease velocity, or use a coarser/smaller model."
            )

    def prepare_velocity(self, velocity: np.ndarray) -> np.ndarray:
        vm = np.require(velocity, dtype=np.float32, requirements=["C", "A", "E"])
        if vm.shape != self.shape:
            raise ValidationError(f"Velocity model shape {vm.shape} does not match world grid {self.shape}.")
        if not np.all(np.isfinite(vm)) or float(np.min(vm)) <= 0.0:
            raise ValidationError("Velocity model must contain finite positive velocities.")
        self.check_stability(vm)
        return vm


@dataclass
class ForwardOutput:
    """Caller-owned arrays. Wavefields refer to the last gather."""

    traces: np.ndarray
    final_wavefield: np.ndarray | None = None
    snapshots: np.ndarray | None = None

    def validate(self, config: ForwardConfig) -> None:
        def check(name: str, field: np.ndarray | None, shape: tuple[int, ...]) -> None:
            if (not isinstance(field, np.ndarray) or field.shape != shape
                    or field.dtype != np.float32 or not field.flags.c_contiguous):
                raise ValidationError(f"Backend must return {name} as C-contiguous float32 {shape}.")

        check("traces", self.traces, config.trace_shape)
        if config.save_wavefield:
            frames = len(range(0, config.nt, max(1, config.nt // 12)))
            check("final_wavefield", self.final_wavefield, config.shape)
            check("snapshots", self.snapshots, (frames, *config.shape))
        elif self.final_wavefield is not None or self.snapshots is not None:
            raise ValidationError("Backend returned unrequested wavefields.")


class ForwardBackend(Protocol):
    """A reusable, single-caller workspace for a fixed ForwardConfig."""

    name: str

    def propagate(self, velocity: np.ndarray) -> ForwardOutput:
        """Borrow a validated velocity field for all configured shots."""
        ...
