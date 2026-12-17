"""Measure loss of resolution and numerical accuracy on a small acoustic design."""

import csv
import sys

import numpy as np
from scipy.sparse.linalg import lsqr
from wavesleuth_native import Forward64


def experiment(line):
    n, h = 13, 1/12
    locations = np.linspace(.15, .85, 5)
    sources = [(0.5, .1), (.5, .9)] if line else [(.1, .1), (.9, .9)]
    receivers = [(.5, z) for z in locations] if line else [(.1, .9), (.9, .1), (.5, .1), (.9, .5), (.1, .5)]
    solver = Forward64(shape=(n, n), extent=(1., 1.), dt=1/64, nt=82, space_order=4, frequency=3.,
                       boundary="sponge", sponge_width=2, sponge_strength=8., sources=sources,
                       receivers=receivers, shot_mode="sequential")
    i, j = np.indices((n, n))
    active = (abs(i-6) <= 3) & (abs(j-6) <= 3)
    m = np.full((n, n), 1/1.5**2)
    truth = .01*np.exp(-((i-4)**2 + (j-7)**2)/4)*active
    observations = solver.predict_mass(m+truth)-solver.predict_mass(m)
    noise = np.random.default_rng(137).normal(size=observations.shape)
    observations += .01*np.linalg.norm(observations)*noise/np.linalg.norm(noise)

    # Only the diagnostic assembles 49 columns. The native solve sees
    # the original solver, the mask and the signed observations.
    p = np.eye(m.size)[:, active.ravel()]
    jac = np.column_stack([solver.jvp(m, col.reshape(m.shape).copy()).ravel() for col in p.T])
    g = np.vstack([np.diff(p.reshape(n, n, -1), axis=k).reshape(-1, p.shape[1])/h for k in (0, 1)])
    scale = np.linalg.norm(jac, 2)**2
    rank = np.linalg.matrix_rank(jac)
    if line and rank > 28:
        raise AssertionError("Mirror symmetry should leave at least 21 directions invisible")
    for ratio in (1.e-2, 1.e-5, 1.e-8, 1.e-11, 1.e-14, 1.e-17):
        mu = ratio*scale
        lam = .2*mu*h*h
        b = np.vstack((jac, np.sqrt(lam)*g, np.sqrt(mu)*np.eye(p.shape[1])))
        target = np.pad(observations.ravel(), (0, len(b)-jac.shape[0]))
        ref, _, full, singular = np.linalg.lstsq(b, target, rcond=None)
        assert full == p.shape[1]
        normal = b.T @ b
        rhs = b.T @ target
        try:
            gram_error = np.linalg.norm(np.linalg.solve(normal, rhs)-ref)/np.linalg.norm(ref)
        except np.linalg.LinAlgError:
            gram_error = "singular"
        fit = solver.solve_change(m, observations, active=active, smoothness=lam, magnitude=mu,
                                  max_iterations=500, rtol=1.e-11)
        x = fit["delta_mass"][active]
        alternative = lsqr(b, target, atol=1.e-12, btol=1.e-12, conlim=0, iter_lim=500)
        z = alternative[0]
        def diagnostics(answer):
            return (np.linalg.norm(answer-ref)/np.linalg.norm(ref),
                    np.linalg.norm(b.T @ (target-b @ answer))/np.linalg.norm(rhs),
                    np.linalg.norm(answer-truth[active])/np.linalg.norm(truth))

        cg_err, cg_res, cg_physical = diagnostics(x)
        ls_err, ls_res, ls_physical = diagnostics(z)
        if ratio >= 1.e-5 and max(cg_err, ls_err) > 2.e-6:
            raise RuntimeError("Discrepancy against augmented least squares at moderate conditioning")
        yield dict(geometry="line" if line else "surrounding", rank=rank, ratio=ratio, magnitude=mu,
                   smoothness=lam, condition=singular[0]/singular[-1], gram_condition=np.linalg.cond(normal),
                   gram_error=gram_error, cg_status=fit["status"], cg_steps=len(fit["residuals"])-1,
                   cg_error=cg_err, cg_residual=cg_res, cg_model_error=cg_physical,
                   lsqr_flag=alternative[1], lsqr_steps=alternative[2], lsqr_error=ls_err,
                   lsqr_residual=ls_res, lsqr_model_error=ls_physical, reference_model_error=diagnostics(ref)[2])


if __name__ == "__main__":
    rows = [*experiment(False), *experiment(True)]
    writer = csv.DictWriter(sys.stdout, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
