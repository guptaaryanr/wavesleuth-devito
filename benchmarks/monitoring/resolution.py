"""Crosswell averaging kernels and conditional uncertainty at fixed model contrasts."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from wavesleuth_native import Forward64

from benchmarks import write
from wavesleuth_devito.monitoring.environment import (
    anomaly,
    background,
    coordinates,
    region,
    survey,
)
from wavesleuth_devito.monitoring.observations import (
    NOMINAL_NOISE,
    Recorder,
    repeat_settings,
)
from wavesleuth_devito.monitoring.resolution import resolution

SAMPLES = 512
FILTER = np.array([1., 2., 1.])/np.sqrt(6.)
CENTRE = (24., 20.)
PENALTY = .2


def signatures(baseline, observed):
    """One standard deviation of additive gain and clock drift on the whole array."""
    modes = np.stack([.01*baseline, -.1*np.gradient(baseline, axis=1)])
    rows = np.zeros_like(modes)
    rows[:, observed] = np.linalg.qr(modes[:, observed].T)[0].T
    return modes, rows


def contrasts(config, active):
    x, z = coordinates(config)
    yield "point", ((x == CENTRE[0]) & (z == CENTRE[1])).astype(float)
    yield "uniform", active.astype(float)
    yield "interwell", active*np.cos(2*np.pi*(x-CENTRE[0])/12)
    yield "depth", active*np.cos(2*np.pi*(z-CENTRE[1])/12)
    yield "alternating", active*np.cos(np.pi*x)


def diagnose(solver, config, mass, observed, basis):
    """Precompute all contrasts from the design and nominal model only."""
    active = region(config)
    x, z = coordinates(config)
    # Convert squared slowness increments to first-order speed losses in m/s.
    scale = 500*mass**-1.5
    points, rows = {}, []
    for name, mode in contrasts(config, active):
        f = scale*mode/np.sum(mode**2)
        direction = mode/scale
        signal = solver.jvp(mass, direction)[observed]
        u = basis[:, observed]
        strength = np.linalg.norm(signal)/np.linalg.norm(mode)
        settings = ((PENALTY, 0.), (PENALTY, 1.))
        if name == "point":
            settings += ((PENALTY, .9), (.02, 1.), (2., 1.))
        for lam, attenuation in settings:
            params = dict(active=active, observed=observed, nuisance=basis, attenuation=np.full(2, attenuation),
                          smoothness=lam, magnitude=.1*lam, rtol=1.e-8, max_iterations=400)
            info = resolution(solver, mass, f, **params)
            kernel = info.kernel/scale
            weighted = signal - attenuation*(u.T @ (u @ signal))
            keep = np.linalg.norm(weighted)/np.linalg.norm(signal)
            sx = sz = ""
            if name == "point":
                energy = (kernel*active)**2
                sx, sz = [np.sqrt(np.sum(energy*(a-centre)**2)/energy.sum())
                          for a, centre in zip((x, z), CENTRE)]
                points[lam, attenuation] = (info, kernel, params)
            rows.append(dict(
                contrast=name, smoothness=lam, attenuation=attenuation, iterations=info.iterations,
                normal_residual=info.relative_residual, sensitivity=strength, retained_norm=keep,
                gain=np.vdot(kernel, mode), rms_x_m=sx, rms_z_m=sz,
                outside_fraction=np.sum(kernel[~active]**2)/np.sum(kernel**2),
            ))
    return rows, points


def bias_controls(solver, mass, baseline, points):
    """Separate finite-amplitude errors from averaging, and test leakage from a fixed well."""
    cfg = survey()
    x, z = coordinates(cfg)
    # A local speed decrease at the upper source lies entirely outside the active region.
    well = -.01*np.exp(-((x-9.)**2+(z-9.)**2)/2)*(x <= 9.)
    changes = {"well": well}
    for fraction in (.125, .25, .5, 1.):
        changes[f"plume_{fraction:g}"] = anomaly(cfg, "plume", amplitude=.075*fraction, center=CENTRE)
    for name, dc in changes.items():
        nonlinear = solver.predict_mass((mass**-.5 + dc)**-2)-baseline
        for (lam, attenuation), (info, kernel, _) in points.items():
            if attenuation == 1.:
                yield dict(case=name, smoothness=lam, input_mps=-1.e3*dc.min(),
                           linear_mps=np.vdot(kernel, -1.e3*dc), nonlinear_mps=info.estimate(nonlinear))


def trials(solver, mass, baseline, modes, points):
    """Reuse each noisy survey pair across all estimators after fixing their weights."""
    rng = np.random.default_rng(65127)
    cfg = survey()
    plume = dict(kind="plume", amplitude=.075, center=CENTRE)
    speed_change = anomaly(cfg, **plume)
    linear = solver.jvp(mass, -2*speed_change*mass**1.5)
    nonlinear = solver.predict_mass((mass**-.5+speed_change)**-2)-baseline
    fine = Recorder(fine=True, actual=True)
    change = anomaly(fine.config, **plume)
    sigma = NOMINAL_NOISE*np.sqrt(2*np.mean(baseline**2))
    shape = baseline.shape
    responses = np.stack([p[0].influence.ravel() for p in points.values()])
    errors = np.empty((len(points), SAMPLES))
    stress = np.empty_like(errors)
    for i in range(SAMPLES):
        # The difference of two independent Gaussian records has sqrt(2) times the input SD.
        white = rng.standard_normal((shape[0], shape[1]+2, shape[2]))
        shared = rng.standard_normal(2) @ modes.reshape(2, -1)
        noise = sigma*(white[:, :-2] + 2*white[:, 1:-1] + white[:, 2:])/np.sqrt(6.)
        errors[:, i] = responses @ (noise.ravel()+shared)
        instrument = replace(repeat_settings(rng), loss=0.)
        pair = fine.measure(change, instrument, rng)
        difference = pair.monitor - pair.baseline
        stress[:, i] = responses @ difference.ravel()
        if i == 0:
            check_native_fit(solver, mass, points, difference, stress[:, i])

    rows = []
    for i, ((lam, attenuation), (info, _, _)) in enumerate(points.items()):
        std = info.standard_error(sigma, modes, temporal_filter=FILTER)
        white_std = info.standard_error(sigma)
        sd = errors[i].std(ddof=1)
        if not .88 <= sd/std <= 1.12:
            raise AssertionError("Conditional standard deviation missed repeated observations")
        for case, offset, target in (("quiet", 0., 0.), ("linear", info.estimate(linear), 75.),
                                     ("nonlinear", info.estimate(nonlinear), 75.), ("stress", None, 75.)):
            values = stress[i] if offset is None else errors[i]+offset
            rows.append(dict(
                case=case, smoothness=lam, attenuation=attenuation, trials=len(values), target_mps=target,
                expected_mps=offset if offset is not None else "", mean_mps=values.mean(), std_mps=values.std(ddof=1),
                predicted_std_mps=std, white_only_std_mps=white_std,
                mean_covered="" if offset is None else np.count_nonzero(abs(values-offset) <= 1.96*std),
                target_covered=np.count_nonzero(abs(values-target) <= 1.96*std),
            ))
    return rows


def check_native_fit(solver, mass, points, difference, values):
    """Independently reconstruct a full noisy grid for each distinct weight and prior."""
    for (_, _, params), value in zip(points.values(), values):
        fit = solver.solve_change(mass, difference, **params)
        if fit["status"] != "converged":
            raise RuntimeError("Unreliable full-grid control")
        index = tuple(int(v) for v in CENTRE)
        loss = 500*mass[index]**-1.5*fit["delta_mass"][index]
        np.testing.assert_allclose(loss, value, rtol=1.e-5, atol=1.e-4)


def plot(path, points):
    """Compare the signed impulse responses on a common scale."""
    x, z = coordinates(survey())
    cases = [((PENALTY, 0.), "No projection"), ((PENALTY, 1.), "Clock and gain removed"),
             ((2., 1.), "Stronger smoothing")]
    limit = max(np.max(abs(points[p][1])) for p, _ in cases)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.85), sharey=True, layout="constrained")
    for ax, (p, title) in zip(axes, cases):
        kernel = points[p][1]
        image = ax.pcolormesh(x, z, kernel, cmap="RdBu_r", vmin=-limit, vmax=limit, shading="nearest")
        ax.set(xlim=(7., 41.), ylim=(35., 5.), xlabel="Distance (m)", title=title)
        ax.plot(*CENTRE, marker="+", color="black")
        for well in (9, 39):
            ax.axvline(well, color="0.25", lw=.9, ls="--")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Depth (m)")
    fig.colorbar(image, ax=axes, label="Weight", shrink=.77)
    fig.suptitle("Which cells contribute to the speed estimate at the midpoint?", weight="bold")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/benchmarks/monitoring"))
    out = parser.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)
    cfg = survey()
    solver = Forward64(**asdict(cfg))
    mass = background(cfg)**-2
    baseline = solver.predict_mass(mass)
    observed = np.ones(cfg.trace_shape, bool)
    observed[:, :2] = observed[:, -2:] = False
    observed[:, :, 4] = False
    modes, basis = signatures(baseline, observed)
    rows, points = diagnose(solver, cfg, mass, observed, basis)
    write(out/"resolution.csv", rows)
    plot(out/"resolution.png", points)
    write(out/"resolution-bias.csv", list(bias_controls(solver, mass, baseline, points)))
    write(out/"resolution-repeats.csv", trials(solver, mass, baseline, modes, points))


if __name__ == "__main__":
    main()
