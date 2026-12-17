"""Sampling uncertainty and averaging kernels for fixed linear contrasts."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..exceptions import ValidationError, WaveSleuthError


def _array(value, shape, label):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValidationError(f"{label} must be finite and real, with shape {shape}.")
    return np.require(a, dtype=np.float64, requirements=["A", "C"])


@dataclass(frozen=True)
class Resolution:
    """One row of the reconstruction map in data space and in model space."""

    influence: np.ndarray
    kernel: np.ndarray
    iterations: int
    relative_residual: float

    def estimate(self, difference: np.ndarray) -> float:
        """Apply this contrast to another difference with the same design and weights."""
        d = _array(difference, self.influence.shape, "Trace difference")
        return float(np.vdot(self.influence, d))

    def standard_error(self, sample_std: float, modes: np.ndarray | None = None, *,
                       temporal_filter: np.ndarray | None = None) -> float:
        """Propagate a filtered white difference and optional independent error modes.

        Each row of modes is the recorded trace perturbation for one standard
        deviation of a shared error, shaped (mode, gather, time, receiver).
        The optional filter acts on consecutive windows of independent samples
        with standard deviation sample_std, before masking and nuisance fitting.
        Use unit Euclidean filter norm to preserve the pointwise noise variance.
        """
        if (np.asarray(sample_std).dtype.kind not in "fiu" or np.ndim(sample_std)
                or not math.isfinite(sample_std) or sample_std < 0):
            raise ValidationError("Expected a finite nonnegative standard deviation.")
        q = self.influence
        if temporal_filter is not None:
            taps = np.asarray(temporal_filter)
            if taps.ndim != 1 or not taps.size:
                raise ValidationError("Use one nonempty vector of temporal weights.")
            taps = _array(taps, taps.shape, "Temporal filter")
            ns, nt, nr = q.shape
            # Apply the filter transpose. Neighbouring samples may share
            # noise even across a gap in the observations.
            q = np.zeros((ns, nt+len(taps)-1, nr))
            for i, h in enumerate(taps):
                q[:, i:i+nt] += h*self.influence
        white = float(sample_std) * float(np.linalg.norm(q))
        if modes is None:
            return white
        if np.ndim(modes) != 4:
            raise ValidationError("Use an array of (mode, gather, time, receiver) trace errors.")
        rows = _array(modes, (len(modes), *self.influence.shape), "Trace error modes")
        shared = rows.reshape(len(rows), self.influence.size) @ self.influence.ravel()
        return math.hypot(white, np.linalg.norm(shared))


def resolution(
    solver,
    mass: np.ndarray,
    contrast: np.ndarray,
    *,
    smoothness: float,
    magnitude: float,
    active: np.ndarray | None = None,
    diffusivity: np.ndarray | None = None,
    observed: np.ndarray | None = None,
    nuisance: np.ndarray | None = None,
    attenuation: np.ndarray | None = None,
    preconditioner: str = "none",
    max_iterations: int = 300,
    rtol: float = 1.e-8,
    threads: int = 1,
    storage: str = "full",
    interval: int = 0,
    memory_bytes: int = 0,
) -> Resolution:
    """Diagnose a fixed weighted sum of the converged squared-slowness change.

    Pass a native Forward64 instance, its reference mass and the same controls
    as solve_change. The contrast must vanish on fixed cells. The returned
    kernel includes the response to actual changes outside the active region.
    No monitor observation or synthetic truth enters this calculation.
    """
    if not hasattr(solver, "solve_normal"):
        raise WaveSleuthError("Rebuild wavesleuth_native with normal-equation solves.")
    if not 0 < rtol < 1:
        raise ValidationError("Expected a relative tolerance strictly between zero and one.")
    f = _array(contrast, np.shape(mass), "Contrast")
    if not np.any(f):
        raise ValidationError("A contrast must contain a nonzero weight.")
    if active is not None:
        mask = np.asarray(active)
        if mask.shape != f.shape or mask.dtype != bool or np.any(f[~mask]):
            raise ValidationError("Supply a Boolean active mask containing the contrast.")

    reverse = dict(threads=threads, storage=storage, interval=interval, memory_bytes=memory_bytes)
    fit = solver.solve_normal(
        mass, f, smoothness=smoothness, magnitude=magnitude, active=active, diffusivity=diffusivity,
        observed=observed, nuisance=nuisance, attenuation=attenuation, preconditioner=preconditioner,
        max_iterations=max_iterations, rtol=rtol, **reverse,
    )
    if fit["status"] != "converged":
        raise WaveSleuthError(f"Resolution solve did not converge ({fit['status']}).")

    # q = W J z. The native solver has validated the masked orthonormal basis.
    q = solver.jvp(mass, fit["x"], threads=threads)
    if observed is not None:
        q[~observed] = 0.
    if nuisance is not None and len(nuisance):
        u = nuisance.reshape(len(nuisance), q.size)
        q -= (u.T @ (attenuation * (u @ q.ravel()))).reshape(q.shape)
    kernel = solver.vjp(mass, q, **reverse)
    return Resolution(q, kernel, len(fit["residuals"]) - 1, fit["true_residual"] / fit["residuals"][0])
