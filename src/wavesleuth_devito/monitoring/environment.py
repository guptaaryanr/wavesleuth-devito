"""Prescribed crosswell material fields in metres and milliseconds.

No saturation or flow law is implied. The independent input to reconstruction
is the smooth reference, never the acquisition model or a scenario descriptor.
"""

from dataclasses import dataclass
import math

import numpy as np

from ..backends import ForwardConfig
from ..exceptions import ValidationError


def survey(fine: bool = False) -> ForwardConfig:
    """Fixed nominal wells 30 m apart, 26 ms of samples per source."""
    return ForwardConfig(
        shape=(97, 81) if fine else (49, 41), extent=(48., 40.), dt=.1, nt=261,
        space_order=4, frequency=.20, boundary="sponge", sponge_width=14 if fine else 7,
        sponge_strength=.30, shot_mode="sequential", save_wavefield=False,
        sources=tuple((9., z) for z in (9., 16., 24., 31.)),
        receivers=tuple((39., float(z)) for z in range(8, 33, 2)),
    )


def coordinates(config: ForwardConfig) -> tuple[np.ndarray, np.ndarray]:
    """Metres from the upper left corner, depth increasing downwards."""
    return np.meshgrid(*(np.linspace(0., length, n) for length, n in zip(config.extent, config.shape)),
                       indexing="ij")


def region(config: ForwardConfig) -> np.ndarray:
    """A public interwell region, identical for every hypothesis."""
    x, z = coordinates(config)
    return (x >= 10.) & (x <= 38.) & (z >= 8.) & (z <= 32.)


def background(config: ForwardConfig, *, actual: bool = False) -> np.ndarray:
    """Nominal dipping sand and a smoother overburden, with optional unresolved structure."""
    x, z = coordinates(config)
    layer = z - 20. + .16*(x-24.)
    sand = .5*(np.tanh((layer+4.)/1.25) - np.tanh((layer-4.)/1.25))
    speed = 2.70 - .05*sand + .01*(z-20.)/20.
    if actual:
        speed += .026*np.sin(.31*x+.13*z)*np.cos(.43*z) - .018*np.exp(-((layer+2.)/1.8)**2)
    return speed


def anomaly(config: ForwardConfig, kind: str, *, amplitude: float, center: tuple[float, float],
            radius: float = 4.) -> np.ndarray:
    """Signed speed perturbation in m/ms. Amplitude is a continuous peak scale."""
    if (not 0 <= amplitude <= .5 or not math.isfinite(radius) or radius <= 0
            or len(center) != 2 or any(not 0 <= p <= end for p, end in zip(center, config.extent))):
        raise ValidationError("Expected a peak decrease of 0 to 0.5 m/ms, a positive radius and an interior centre.")
    x, z = coordinates(config)
    u = x-center[0]
    v = z-center[1]+.16*u

    def bell(dx, dz, width, height):
        return np.exp(-.5*((dx/width)**2 + (dz/height)**2))

    if kind == "plume":
        fraction = bell(u, v, radius, .58*radius)
    elif kind == "split":
        fraction = bell(u+5., v-3., .74*radius, .52*radius) + .8*bell(u-5., v+3., .7*radius, .53*radius)
    elif kind == "broad":
        fraction = bell(u, v, 15., 9.)
    elif kind == "unchanged":
        return np.zeros_like(x)
    else:
        raise ValidationError("Choose unchanged, plume, split or broad.")
    return -amplitude*np.minimum(fraction, 1.)*region(config)


@dataclass(frozen=True)
class Epoch:
    """A snapshot for synthetic acquisition and scoring only."""
    day: int
    kind: str
    amplitude: float = 0.
    center: tuple[float, float] = (24., 20.)
    radius: float = 4.

    def change(self, config: ForwardConfig) -> np.ndarray:
        return anomaly(config, self.kind, amplitude=self.amplitude, center=self.center, radius=self.radius)


def history() -> tuple[Epoch, ...]:
    """A prescribed sequence with quiet repeats, migration and later broadening."""
    return (
        Epoch(0, "unchanged"), Epoch(1, "unchanged"), Epoch(2, "unchanged"),
        Epoch(3, "plume", .025, (16., 21.3), 2.4),
        Epoch(5, "plume", .080, (20., 20.6), 3.6),
        Epoch(7, "plume", .100, (25., 19.8), 5.),
        Epoch(9, "split", .100, (26., 19.), 4.5),
        Epoch(12, "broad", .030, (24., 20.)),
    )
