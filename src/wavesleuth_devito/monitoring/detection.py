"""A one-sided scan for local speed decreases, calibrated on independent unchanged pairs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from ..exceptions import ValidationError
from .environment import coordinates
from .imaging import METHODS, Imager, prepare
from .observations import Pair, complete_windows

WIDTH = 2.
CORRECTION = "project"
LOCATIONS = tuple(product(range(12, 37, 4), range(10, 31, 4)))


@dataclass(frozen=True)
class Scan:
    score: float
    location: tuple[float, float]


@dataclass(frozen=True)
class Decision:
    outcome: str
    reason: str
    score: float | None = None
    p_value: float | None = None
    location: tuple[float, float] | None = None
    nominal_p: float | None = None


def quality_issue(pair: Pair) -> str | None:
    """Check the support of a validated pair before declaring a detection."""
    available = complete_windows(pair.observed)
    if np.min(available.mean(axis=(1, 2))) < .5 or available.mean() < .70:
        return "insufficient coverage"
    if not np.all(np.any(available & (pair.baseline[:, 3:-3] != 0), axis=(1, 2))):
        return "silent reference shot"
    return None


def rank_probability(null_scores: np.ndarray, score: float) -> float:
    """Finite-sample upper-tail rank. Treat ties conservatively."""
    null = np.asarray(null_scores, dtype=float)
    if null.ndim != 1 or not null.size or not np.isfinite(null).all() or not np.isfinite(score):
        raise ValidationError("Provide finite calibration scores and a finite test score.")
    return float((1+np.count_nonzero(null >= score))/(1+null.size))


class Scanner:
    """A frozen bank of broad sensitivity patterns, independent of observations."""

    def __init__(self, imager: Imager, width: float):
        if not np.isfinite(width) or width <= 0:
            raise ValidationError("Specify a positive spatial scale.")
        self.config = imager.config
        self.locations = LOCATIONS
        x, z = coordinates(self.config)
        patterns = [imager.tangent(np.exp(-.5*((x-cx)**2+(z-cz)**2)/width**2))
                    for cx, cz in self.locations]
        self.signatures = np.array(patterns).reshape(len(patterns), -1)
        self.power = self.signatures**2

    def scan(self, pair: Pair, method: str) -> Scan:
        """Maximise h'Wy / sqrt(h'Wh) after profiling. Include the full search in calibration."""
        metric = prepare(pair, method)
        y = metric.data.ravel()
        power = self.power @ metric.observed.ravel()
        weighted = y
        if metric.modes.size:
            modes = metric.modes.reshape(len(metric.modes), -1)
            attenuation = metric.attenuation
            weighted = y - (attenuation*(modes @ y)) @ modes
            power -= ((self.signatures @ modes.T)**2) @ attenuation
        numerators = self.signatures @ weighted
        usable = power > 1.e-12*np.max(self.power.sum(axis=1))
        if not usable.any():
            raise ValidationError("The scan has no observable directions.")
        values = np.full(len(power), -np.inf)
        values[usable] = numerators[usable]/np.sqrt(power[usable])/metric.scale
        winner = int(np.argmax(values))
        return Scan(float(values[winner]), self.locations[winner])


class Detector:
    """Apply a predeclared test per survey. The pilot and coverage checks can abstain."""

    def __init__(self, scanner: Scanner, method: str, null_scores: np.ndarray,
                 *, stress_scores: np.ndarray | None = None):
        if method not in METHODS:
            raise ValidationError("Unknown detection treatment.")
        self.scanner = scanner
        self.method = method
        self.null = self._scores(null_scores)
        self.stress = None if stress_scores is None else self._scores(stress_scores)

    @staticmethod
    def _scores(values):
        scores = np.array(values, dtype=float, copy=True)
        rank_probability(scores, 0.)
        if scores.size < 19:
            raise ValidationError("At least 19 independent unchanged pairs are needed to resolve 5%.")
        scores.setflags(write=False)
        return scores

    @classmethod
    def crosswell(cls, imager: Imager, null_scores: np.ndarray, *, stress_scores: np.ndarray | None = None):
        """The statistic fixed by the crosswell development experiment."""
        return cls(Scanner(imager, WIDTH), CORRECTION, null_scores, stress_scores=stress_scores)

    def decide(self, pair: Pair) -> Decision:
        pair.check(self.scanner.config)
        reason = quality_issue(pair)
        if reason is not None:
            return Decision("inconclusive", reason)
        if self.method in ("joint", "calibrate") and pair.pilot is None:
            return Decision("inconclusive", "no independent instrument pilot")
        trial = self.scanner.scan(pair, self.method)
        nominal = p = rank_probability(self.null, trial.score)
        if self.stress is not None:
            p = max(p, rank_probability(self.stress, trial.score))
        if p <= .05:
            return Decision("detected", "upper 5% of unchanged repeats", trial.score, p, trial.location, nominal)
        if nominal <= .05:
            return Decision("inconclusive", "depends on instrument repeatability", trial.score, p, nominal_p=nominal)
        if p <= .20:
            return Decision("inconclusive", "borderline rank", trial.score, p, nominal_p=nominal)
        return Decision("no detection", "consistent with unchanged repeats", trial.score, p, nominal_p=nominal)
