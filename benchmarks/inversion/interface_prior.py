"""Test a known interface as a spatial prior for changes in a layered baseline."""

from dataclasses import asdict, replace
import csv
import sys

import numpy as np
from wavesleuth_native import Diffusion64, Forward64

from .field_reconstruction import survey


def proximal(solver, mass, data, operator, lam, mu, execution):
    """Proximal gradient with a quadratic upper bound checked along each trial."""
    x = np.zeros_like(mass)
    r = -data
    step = None
    trials = inner = 0
    for _ in range(16):
        gradient = solver.vjp(mass, r)
        if step is None:
            step = np.sum(gradient**2)/np.sum(solver.jvp(mass, gradient)**2)
        for _ in range(32):
            trials += 1
            divisor = 1 + step*mu
            fit = operator.solve((x-step*gradient)/divisor, step*lam/divisor,
                                 execution=execution, rtol=1e-10, max_iterations=200)
            if fit["status"] != "converged":
                raise RuntimeError("Unreliable proximal update")
            inner += len(fit["residuals"])-1
            trial = fit["x"]
            residual = solver.jvp(mass, trial)-data
            if step*np.sum((residual-r)**2) <= np.sum((trial-x)**2):
                x, r = trial, residual
                break
            step *= .5
        else:
            raise RuntimeError("No admissible step found")
    return x, trials, inner


def samples(execution):
    n = 24
    h = 1/(n-1)
    cfg = replace(survey(), shape=(n, n), nt=175, dt=.005, frequency=6., sponge_width=3)
    solver = Forward64(**asdict(cfg))
    i, j = np.indices(cfg.shape)
    base = np.where(i < n//2, 1.5, 1.58)
    mass = 1/base**2
    before = solver.predict_mass(mass)
    # Use only the known baseline to position the lower face conductance.
    edge = np.flatnonzero(np.diff(base[:, 0]))[0]
    prior = np.where((i == edge) | (i == edge+1), .02, 1.)
    weights = dict(uniform=np.ones_like(mass), interface=prior, displaced=np.roll(prior, 4, axis=0))
    envelope = .05*np.exp(-((i*h-.5)**2+(j*h-.52)**2)/.015)
    mu = 1.e-9
    for target in ("jump", "crossing"):
        change = envelope*(np.where(i <= edge, 1., -1.) if target == "jump" else 1.)
        clean = solver.predict_mass(1/(base+change)**2)-before
        for seed in (7, 11, 19):
            rng = np.random.default_rng(seed)
            # Instrument noise independently corrupts both records.
            noise = rng.normal(size=clean.shape)-rng.normal(size=clean.shape)
            data = clean + noise*np.linalg.norm(clean)/np.linalg.norm(noise)
            for lam in (1.e-11, 1.e-10):
                for label, d in weights.items():
                    op = Diffusion64(d, h, h)
                    options = dict(diffusivity=d, smoothness=lam, magnitude=mu, rtol=1.e-7)
                    cg = solver.solve_change(mass, data, **options, max_iterations=300)
                    if cg["status"] != "converged":
                        raise RuntimeError("Unreliable change reference")
                    # 15 CG updates plus setup, prediction and residual check
                    # cost 34 wave actions, versus 34 to 36 for the proximal run.
                    early = solver.solve_change(mass, data, **options, max_iterations=15)
                    if early["status"] != "iteration_limit":
                        raise RuntimeError("Expected 15 CG steps for the budget control")
                    x, trials, inner = proximal(solver, mass, data, op, lam, mu, execution)
                    for method, solve in (("cg", cg), ("cg15", early), ("proximal", None)):
                        estimate = x if solve is None else solve["delta_mass"]
                        residual = solver.jvp(mass, estimate)-data
                        cost = (np.sum(residual**2) + mu*np.sum(estimate**2)
                                + lam*np.sum(estimate*op.apply(estimate))) / np.sum(data**2)
                        if method == "cg":
                            minimum = cost
                        if not minimum*(1-1e-10) <= cost < 1:
                            raise RuntimeError("Inconsistent objective")
                        if not np.all(mass+estimate > 0):
                            raise RuntimeError("Invalid fitted slowness")
                        recovered = (mass+estimate)**-.5-base
                        error = np.linalg.norm(recovered-change)/np.linalg.norm(change)
                        yield dict(
                            target=target, seed=seed, smoothness=lam, diffusivity=label, method=method,
                            iterations=len(solve["residuals"])-1 if solve else 16,
                            jvp_calls=solve["stats"]["jvp_calls"] if solve else 1+trials,
                            vjp_calls=solve["stats"]["vjp_calls"] if solve else 16,
                            diffusion_steps=0 if solve else inner, cost_ratio=cost, relative_speed_error=error,
                            relative_data_error=np.linalg.norm(residual)/np.linalg.norm(data),
                        )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proximal-backend", choices=("native", "cuda"), default="native")
    rows = list(samples(parser.parse_args().proximal_backend))
    writer = csv.DictWriter(sys.stdout, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
