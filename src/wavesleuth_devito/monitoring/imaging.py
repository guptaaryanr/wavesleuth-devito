"""Measurement nuisance regression and regularised imaging, without access to scenario labels."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..backends.native import require_native_forward
from ..exceptions import ValidationError, WaveSleuthError
from .environment import background, region, survey
from .observations import NOMINAL_NOISE, PILOT_SD, Pair, complete_windows

METHODS = ("raw", "project", "calibrate", "joint", "trace")


@dataclass(frozen=True)
class Treatment:
    """SVD factors for profiling out timing and gain offsets."""
    data: np.ndarray
    observed: np.ndarray
    scale: float
    modes: np.ndarray
    attenuation: np.ndarray
    mean: np.ndarray
    regression: np.ndarray

    def options(self):
        options = {"observed": self.observed}
        if self.modes.size:
            options.update(nuisance=self.modes, attenuation=self.attenuation)
        return options

    def offsets(self, prediction: np.ndarray) -> np.ndarray:
        """Conditional minimiser of the nuisance terms given Jx."""
        if not self.modes.size:
            return self.mean.copy()
        residual = (self.data-prediction).ravel()
        coefficients = self.modes.reshape(len(self.modes), -1) @ residual
        return self.mean + (self.regression @ coefficients).reshape(self.mean.shape)


def prepare(pair: Pair, method: str) -> Treatment:
    """Work on a common five-sample support, in the recorded amplitude convention."""
    config = survey()
    pair.check(config)
    if method not in METHODS:
        raise ValidationError(f"Unknown repeat correction {method!r}.")
    calibrated = method in ("calibrate", "joint")
    if calibrated and pair.pilot is None:
        raise ValidationError("Calibrated methods require independent pilot readings.")
    b = np.ascontiguousarray(np.where(pair.observed, pair.baseline, 0.), dtype=float)
    usable = np.zeros_like(b, dtype=bool)
    usable[:, 3:-3] = complete_windows(pair.observed)
    if not usable.any():
        raise ValidationError("No complete measurement windows.")
    scale = float(np.sqrt(np.mean(b[usable]**2)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValidationError("A nonzero reference record is required.")
    # A local slope fit suppresses high-frequency noise in the estimated delay mode.
    delay = np.zeros_like(b)
    delay[:, 3:-3] = (2*b[:, 1:-5]+b[:, 2:-4]-b[:, 4:-2]-2*b[:, 5:-1])/10.
    design = np.where(usable[..., None], np.stack((delay, b), axis=-1), 0.)
    data = np.ascontiguousarray(np.where(usable, pair.monitor, 0.), dtype=float) - b*usable
    ns, nt, nr = b.shape
    individual = method == "trace"
    blocks = ns*nr if individual else ns
    mean = np.array(pair.pilot, dtype=float) if calibrated else np.zeros((blocks, 2))
    if calibrated:
        data -= np.sum(design*mean[:, None, None, :], axis=-1)
    if method in ("raw", "calibrate"):
        return Treatment(data, usable, scale, np.empty((0, *b.shape)), np.empty(0), mean, np.empty((0, 0)))

    # The two columns in each block have disjoint support from all other
    # blocks. Factor them locally instead of assembling a full design.
    prior = np.asarray(PILOT_SD) if method == "joint" else np.ones(2)
    # Long-period variance factor for the [1,2,1]/sqrt(6) noise filter.
    # This is a working scale, not an exact whitening model.
    sigma = scale*NOMINAL_NOISE*np.sqrt(2*16/6) if method == "joint" else 0.
    modes = np.zeros((2*blocks, *b.shape))
    shrink = np.empty(2*blocks)
    regression = np.zeros((2*blocks, 2*blocks))
    k = 0
    for j in range(blocks):
        shot, receiver = divmod(j, nr) if individual else (j, slice(None))
        cols = design[shot, :, receiver].reshape(-1, 2)
        left, values, right = np.linalg.svd(cols*prior, full_matrices=False)
        for l, s in enumerate(values):
            if s <= values[0]*max(cols.shape)*np.finfo(float).eps:
                continue
            row = modes[k, shot, :, receiver]
            row[:] = left[:, l].reshape(row.shape)
            row[~usable[shot, :, receiver]] = 0.
            shrink[k] = 1./(1.+(sigma/s)**2)
            regression[2*j:2*j+2, k] = prior*right[l]*(shrink[k]/s)
            k += 1
    return Treatment(data, usable, scale, modes[:k], shrink[:k], mean, regression[:, :k])


@dataclass(frozen=True)
class Image:
    delta_mass: np.ndarray
    delta_speed: np.ndarray
    predicted: np.ndarray
    offsets: np.ndarray
    status: str
    relative_residual: float
    iterations: int


class Imager:
    """Nominal coarse-grid model for every epoch, shared by imaging and detection."""

    def __init__(self, backend: str = "native", threads: int = 1):
        if backend not in {"native", "openmp", "cuda"} or type(threads) is not int or threads < 1:
            raise ValidationError("Choose native, openmp or cuda with a positive worker limit.")
        self.config = survey()
        self.reference = background(self.config)
        self.mass = self.reference**-2
        self.active = region(self.config)
        self.threads = threads if backend == "openmp" else 1
        module = require_native_forward(backend)
        if not hasattr(module.Forward64, "solve_normal"):
            raise WaveSleuthError("Rebuild wavesleuth_native with observation weighting support.")
        self.wave = module.Forward64(**asdict(self.config), execution=backend)

    def tangent(self, speed_decrease: np.ndarray) -> np.ndarray:
        """Response to a positive, infinitesimal speed decrease measured in m/ms."""
        direction = np.where(self.active, 2*speed_decrease/self.reference**3, 0.)
        return self.wave.jvp(self.mass, direction, threads=self.threads)

    def reconstruct(self, pair: Pair, method: str = "joint", *, smoothness: float = .2,
                    magnitude: float = .02, rtol: float = 1e-5, limit: int = 100) -> Image:
        metric = prepare(pair, method)
        fit = self.wave.solve_change(self.mass, metric.data, active=self.active, smoothness=smoothness,
                                     magnitude=magnitude, max_iterations=limit, rtol=rtol,
                                     threads=self.threads, **metric.options())
        updated = self.mass + fit["delta_mass"]
        if fit["status"] == "breakdown" or not np.all(updated > 0):
            raise WaveSleuthError("Invalid linearised fit. Check the measurements and penalties.")
        norm = fit["residuals"][0]
        return Image(fit["delta_mass"], updated**-.5-self.reference, fit["predicted"],
                     metric.offsets(fit["predicted"]), fit["status"],
                     fit["true_residual"]/norm if norm else 0., len(fit["residuals"])-1)
