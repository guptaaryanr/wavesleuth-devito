"""Public waveform pairs and a synthetic instrument for crosswell monitoring."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from ..backends import ForwardConfig
from ..backends.native import require_native_forward
from ..exceptions import ValidationError
from .environment import background, survey


def complete_windows(available: np.ndarray) -> np.ndarray:
    """Both outer time rows are unwritten and cannot support a derivative."""
    return np.lib.stride_tricks.sliding_window_view(available[:, 1:-1], 5, axis=1).all(axis=-1)


def shift(data: np.ndarray, delay: float | np.ndarray) -> np.ndarray:
    """Cubic Lagrange delay in samples, one clock per shot, zero outside the record."""
    traces = np.asarray(data, dtype=float)
    if traces.ndim != 3 or not np.isfinite(traces).all():
        raise ValidationError("Expected finite (shot, time, receiver) waveforms.")
    ns, nt, _ = traces.shape
    d = np.broadcast_to(np.asarray(delay, dtype=float), (ns,))
    if not np.isfinite(d).all() or np.any(np.abs(d) >= nt):
        raise ValidationError("Offsets must lie within the recording duration.")
    # Evaluate at k - delay on the four knots i-1, i, i+1, i+2.
    i = np.floor(-d).astype(int)
    f = -d-i
    weights = (-f*(f-1)*(f-2)/6, (f+1)*(f-1)*(f-2)/2,
               -(f+1)*f*(f-2)/2, (f+1)*f*(f-1)/6)
    result = np.zeros_like(traces)
    for shot in range(ns):
        for knot, weight in enumerate(weights, -1):
            delta = i[shot]+knot
            a, b = max(0, -delta), min(nt, nt-delta)
            if a < b:
                result[shot, a:b] += weight[shot]*traces[shot, a+delta:b+delta]
    return result


@dataclass(frozen=True)
class Pair:
    """Inputs available at decision time. Each pilot row holds delay and fractional gain."""
    baseline: np.ndarray
    monitor: np.ndarray
    observed: np.ndarray
    pilot: np.ndarray | None

    def check(self, config: ForwardConfig) -> None:
        if self.observed.shape != config.trace_shape or self.observed.dtype != bool:
            raise ValidationError("Supply a Boolean sample availability mask on the nominal survey.")
        for a in (self.baseline, self.monitor):
            if a.shape != config.trace_shape or a.dtype.kind != "f" or not np.isfinite(a[self.observed]).all():
                raise ValidationError("Expected real finite observed trace samples on the nominal survey.")
        if self.pilot is not None:
            if (self.pilot.shape != (config.trace_shape[0], 2) or self.pilot.dtype.kind != "f"
                    or not np.isfinite(self.pilot).all()):
                raise ValidationError("Supply a timing and gain reading per shot.")


def save_pair(path: Path, pair: Pair) -> None:
    """Write only observables on the documented fixed crosswell layout."""
    pair.check(survey())
    readings = {} if pair.pilot is None else {"pilot": pair.pilot}
    np.savez_compressed(path, baseline=np.where(pair.observed, pair.baseline, 0.),
                        monitor=np.where(pair.observed, pair.monitor, 0.), observed=pair.observed, **readings)


def load_pair(path: Path) -> Pair:
    """The acquisition geometry and sample units are fixed by the crosswell protocol."""
    with np.load(path, allow_pickle=False) as data:
        pair = Pair(data["baseline"], data["monitor"], data["observed"], data.get("pilot"))
    pair.check(survey())
    return pair


@dataclass(frozen=True)
class Instrument:
    """Synthetic settings. Delay is in samples, depth errors in m, all other errors fractional."""
    delay: float = 0.
    gain: float = 0.
    shot_jitter: float = 0.
    shot_gain: float = 0.
    source_depth: float = 0.
    receiver_depth: float = 0.
    bandwidth: float = 0.
    noise: float = 0.
    loss: float = 0.
    pilot: bool = True

    def __post_init__(self):
        if (not np.isfinite([self.delay, self.gain]).all()
                or not all(0 <= value < np.inf for value in (
                    self.shot_jitter, self.shot_gain, self.source_depth, self.receiver_depth,
                    self.bandwidth, self.noise, self.loss)) or self.loss > 1):
            raise ValidationError("Invalid drift, instrument error scale or loss probability.")


# The pilot is a noisy, separate measurement of trigger time and source amplitude.
PILOT_SD = (.012, .003)
NOMINAL_NOISE = .015


def repeat_settings(rng: np.random.Generator) -> Instrument:
    """Distribution used for independent null calibration and power evaluation."""
    return Instrument(delay=rng.uniform(-.18, .18), gain=rng.uniform(-.03, .03),
                      shot_jitter=.025, shot_gain=.005, source_depth=.022, receiver_depth=.025,
                      bandwidth=.001, noise=NOMINAL_NOISE, loss=.08)


class Recorder:
    """Generate data only. Never pass this object or its setup to an estimator."""

    def __init__(self, *, fine: bool = True, backend: str = "native", actual: bool = True,
                 sources: tuple[tuple[float, float], ...] | None = None):
        self.config = survey(fine)
        if sources is not None:
            self.config = replace(self.config, sources=sources)
        self.backend = backend
        self.speed = background(self.config, actual=actual)
        self._engine = self._make_engine(self.config)
        self.clean = self._record(self.config, self.speed)
        self.scale = float(np.sqrt(np.mean(self.clean**2)))

    def _make_engine(self, cfg: ForwardConfig):
        if self.backend == "devito":
            from ..backends.devito import DevitoBackend
            return DevitoBackend(cfg, quiet=True)
        if self.backend not in {"native", "openmp", "cuda"}:
            raise ValidationError("Expected devito, native, openmp or cuda acquisition.")
        native = require_native_forward(self.backend)
        return native.Forward64(**asdict(cfg), execution=self.backend)

    def _record(self, cfg: ForwardConfig, speed: np.ndarray) -> np.ndarray:
        cfg.check_stability(speed)
        engine = self._engine if cfg == self.config else self._make_engine(cfg)
        if self.backend == "devito":
            traces = engine.propagate(cfg.prepare_velocity(speed)).traces.astype(float)
        else:
            traces = engine.predict_mass(1./speed**2, threads=4 if self.backend == "openmp" else 1)
        # Native and independent injections omit inverse cell area. Keep
        # the integrated point load fixed when refining the acquisition grid.
        area = np.prod(np.asarray(cfg.extent)/(np.asarray(cfg.shape)-1))
        return traces/area

    def reference(self, rng: np.random.Generator, noise: float) -> np.ndarray:
        if not np.isfinite(noise) or noise < 0:
            raise ValidationError("Expected a nonnegative noise level.")
        return self.clean + self.scale*noise*_noise(rng, self.clean.shape)

    def measure(self, change: np.ndarray, instrument: Instrument, rng: np.random.Generator,
                *, reference: np.ndarray | None = None) -> Pair:
        """Record a repeat at displaced positions with a slightly different source signature."""
        a, cfg = instrument, self.config
        if (change.shape != cfg.shape or change.dtype.kind not in "fiu"
                or not np.isfinite(change).all() or np.min(self.speed+change) <= 0):
            raise ValidationError("Expected a valid acquisition-grid change.")
        if reference is not None and (reference.shape != cfg.trace_shape or reference.dtype.kind != "f"
                                      or not np.isfinite(reference).all()):
            raise ValidationError("Expected a finite reference on this survey.")

        def moved(points, sd):
            return tuple((x, z+sd*rng.normal()) for x, z in points)

        geometry = replace(cfg, sources=moved(cfg.sources, a.source_depth),
                           receivers=moved(cfg.receivers, a.receiver_depth),
                           frequency=cfg.frequency*(1.+a.bandwidth*rng.normal()))
        if (geometry.frequency <= 0 or any(not 0 <= z <= cfg.extent[1]
                                           for _, z in geometry.sources+geometry.receivers)):
            raise ValidationError("Instrument perturbation exceeded the physical survey.")
        response = self._record(geometry, self.speed+change) if geometry != cfg or np.any(change) else self.clean
        shots, _, receivers = cfg.trace_shape
        delay = a.delay + a.shot_jitter*rng.normal(size=shots)
        gain = a.gain + a.shot_gain*rng.normal(size=shots)
        # A time shift due to changing the wavelet's peak frequency is not
        # measured by the trigger pilot. It remains an unmodelled effect.
        pilot = np.column_stack((delay, gain)) + rng.normal(size=(shots, 2))*PILOT_SD
        monitor = shift(response, delay)*(1+gain[:, None, None])
        monitor += self.scale*a.noise*_noise(rng, monitor.shape)
        if reference is None:
            reference = self.reference(rng, a.noise)
        available = rng.random((shots, 1, receivers)) >= a.loss
        mask = np.broadcast_to(available, cfg.trace_shape).copy()
        return Pair(np.where(mask, reference, 0.), np.where(mask, monitor, 0.), mask,
                    pilot if a.pilot else None)


def _noise(rng, shape):
    """Short-correlated electronic noise with unit point variance before scaling."""
    white = rng.standard_normal((shape[0], shape[1]+2, shape[2]))
    return (white[:, :-2] + 2*white[:, 1:-1] + white[:, 2:])/np.sqrt(6.)
