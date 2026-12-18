"""Compare reconstruction error and complete solve costs on matched receiver traces."""

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from wavesleuth_native import Forward64

from benchmarks import write
from wavesleuth_devito.change import reconstruct_change
from wavesleuth_devito.field import reconstruct_field

from .field_reconstruction import limited_angles, simulate, survey

BACKGROUND = 1.5
ACTIVE = np.zeros((29, 29), bool)
ACTIVE[6:-6, 6:-6] = True
LAMBDA = 1e-11
MU = 1e-10
RTOL = 1e-5
PENALTIES = (1e-14, 1e-13, 1e-12, LAMBDA, 1e-10, 1e-9)


@dataclass(frozen=True)
class Case:
    target: str = "pair"
    geometry: str = "ring"
    noise: float = 1.
    seed: int = 7
    start: float = BACKGROUND
    frequency: float = 7.5


@dataclass(frozen=True)
class Solve:
    method: str = "cg"
    limit: int = 180
    smoothness: float = LAMBDA
    magnitude: float = MU
    backend: str = "native"


def plans(backends):
    """Use the same regularisation strengths and active region across acquisitions."""
    pair = Case()
    grid = Solve("grid", 9, 0., 0.)
    descent = Solve("descent", 11, 0., 0.)
    cg, ssor = Solve(), Solve("ssor")
    for width in (5, 9, 13):
        yield pair, replace(grid, limit=width)
    for steps in (2, 4, 8, 11, 18):
        yield pair, replace(descent, limit=steps)
    for steps in (2, 4, 8, 12, 18):
        yield pair, replace(cg, limit=steps)
        yield pair, replace(ssor, limit=steps)
        yield pair, replace(cg, limit=steps, smoothness=PENALTIES[0])

    # Prefixes of the above sequences and full solves inform different questions.
    for case in (pair, replace(pair, noise=0.)):
        for strength in PENALTIES:
            yield case, replace(cg, smoothness=strength)
    for strength in PENALTIES[2:]:
        for method in ("jacobi", "ssor"):
            yield pair, Solve(method, smoothness=strength)
    for strength in (1e-8, 1e-6):
        yield pair, replace(cg, magnitude=strength)

    for case in (pair, replace(pair, noise=0.), replace(pair, seed=11), replace(pair, seed=19),
                 replace(pair, geometry="limited"), replace(pair, geometry="limited", noise=0.),
                 replace(pair, start=1.47), replace(pair, start=1.53)):
        yield case, descent
        yield case, replace(cg, limit=18)
        yield case, Solve("refine", 8)
    circle = Case("circle")
    for case in (circle, replace(circle, noise=0.), replace(circle, geometry="limited")):
        for plan in (grid, descent, replace(cg, limit=18), replace(ssor, limit=18)):
            yield case, plan
    for frequency in (4.5, 7.5):
        for strength in (1e-12, LAMBDA, 1e-10):
            yield Case("twins", noise=0., frequency=frequency), replace(cg, smoothness=strength)
    for backend in backends:
        for plan in (grid, descent, replace(cg, limit=8), replace(ssor, limit=8)):
            yield circle, replace(plan, backend=backend)


def circle(cx, cz):
    x, z = np.mgrid[0:1:29j, 0:1:29j]
    return np.where((x-cx)**2 + (z-cz)**2 <= .12**2, 1.56, BACKGROUND)


def target(name):
    if name == "circle":
        return circle(.456, .519)
    x, z = np.mgrid[0:1:29j, 0:1:29j]

    def bump(cx, cz, radius):
        return .5*(1 + np.cos(np.pi*np.minimum(np.hypot(x-cx, z-cz)/radius, 1)))

    if name == "twins":
        radius = 2/28
        return BACKGROUND + .06*(bump(.5-radius, .5, radius) + bump(.5+radius, .5, radius))
    return BACKGROUND + .06*(bump(.42, .44, .155) - bump(.62, .59, .14))


def acquisition(geometry):
    cfg = replace(survey(), shape=ACTIVE.shape, dt=.005, nt=176, sponge_width=4)
    if geometry == "limited":
        return limited_angles(cfg)
    if geometry == "held":
        return replace(cfg, sources=((.5, .15), (.85, .5), (.5, .85), (.15, .5)),
                       receivers=((.15, .15), (.85, .15), (.15, .85), (.85, .85)))
    return cfg


def measurements(case, cfg, truth):
    clean = simulate(cfg, truth)
    reference = simulate(cfg, np.full(cfg.shape, BACKGROUND))
    signal = np.linalg.norm(clean - reference)
    sample = np.random.default_rng(case.seed).standard_normal(clean.shape)
    return clean + case.noise * signal * sample / np.linalg.norm(sample), signal


def run(plan, cfg, observed, initial):
    """No access to target or clean data. Charge the initial forward solve to CG."""
    threads = 4 if plan.backend == "openmp" else 1
    if plan.method == "grid":
        mode = {"native": "optimized", "openmp": "openmp", "cuda": "cuda"}[plan.backend]
        strategy = {"native": "serial", "openmp": "candidates", "cuda": "batched"}[plan.backend]
        solver = Forward64(**asdict(cfg), execution=mode)
        search = solver.circles(observed, None, BACKGROUND, strategy=strategy, threads=threads)
        axis = np.linspace(.35, .65, plan.limit)
        scores = search.grid(axis, axis, [.12], [1.56])
        winner = scores["ranking"][0]
        estimate = circle(axis[winner % plan.limit], axis[winner // plan.limit])
        return estimate, None, None, scores

    linear, descent = None, None
    estimate = initial
    if plan.method != "descent":
        solver = Forward64(**asdict(cfg), execution=plan.backend)
        delta = observed - solver.predict_mass(1 / initial**2, threads=threads)
        method = plan.method if plan.method in ("jacobi", "ssor") else "none"
        linear = reconstruct_change(
            cfg, delta, initial, active=ACTIVE, smoothness=plan.smoothness, magnitude=plan.magnitude,
            preconditioner=method, max_iterations=plan.limit, rtol=RTOL, backend=plan.backend, threads=threads,
        )
        estimate = 1 / np.sqrt(1 / initial**2 + linear.delta_mass)
    if plan.method in ("descent", "refine"):
        descent = reconstruct_field(
            cfg, observed, estimate, active=ACTIVE, iterations=plan.limit if plan.method == "descent" else 5,
            min_speed=1.2, max_speed=1.9, backend=plan.backend, threads=threads,
        )
        estimate = descent.velocity
    return estimate, linear, descent, None


def check_normal_residual(cfg, plan, initial, difference, linear):
    """Replay the tangent and explicit optimality condition independently of CG."""
    control = Forward64(**asdict(cfg))
    mass = 1 / initial**2
    dm = linear.delta_mass
    np.testing.assert_array_equal(dm[~ACTIVE], 0)
    scattered = control.jvp(mass, dm)
    np.testing.assert_allclose(scattered, linear.predicted, rtol=1e-10, atol=1e-16)
    rhs = control.vjp(mass, difference)
    residual = control.vjp(mass, scattered) + plan.magnitude * dm - rhs
    for axis in (0, 1):
        h = cfg.extent[axis] / (cfg.shape[axis]-1)
        residual -= plan.smoothness * np.diff(dm, 2, axis, prepend=0., append=0.) / h**2
    np.testing.assert_allclose(np.linalg.norm(rhs[ACTIVE]), linear.residuals[0], rtol=1e-10, atol=0)
    np.testing.assert_allclose(np.linalg.norm(residual[ACTIVE]), linear.true_residual,
                               atol=1e-11*linear.residuals[0], rtol=0)


def evaluate(case, plan):
    cfg, held = acquisition(case.geometry), acquisition("held")
    if case.target == "twins":
        # Extend both records to capture the later arrivals of the lower-frequency source.
        cfg = replace(cfg, frequency=case.frequency, nt=275)
        held = replace(held, frequency=case.frequency, nt=275)
    initial = np.where(ACTIVE, case.start, BACKGROUND)
    truth = target(case.target)
    observed, signal = measurements(case, cfg, truth)
    warm = run(plan, cfg, observed, initial)
    timings, results = [], []
    for _ in range(3):
        start = perf_counter()
        result = run(plan, cfg, observed, initial)
        timings.append(1000*(perf_counter()-start))
        np.testing.assert_array_equal(result[0], warm[0])
        results.append(result)
    median = np.argsort(timings)[1]
    speed, linear, descent, grid = results[median]
    np.testing.assert_array_equal(speed[~ACTIVE], initial[~ACTIVE])
    prediction = simulate(cfg, speed)
    residual = np.linalg.norm(prediction-observed)
    held_truth = simulate(held, truth)
    held_signal = np.linalg.norm(held_truth-simulate(held, np.full(held.shape, BACKGROUND)))
    change = truth - BACKGROUND
    row = dict(**asdict(case), **asdict(plan), trial1_ms=timings[0], trial2_ms=timings[1], trial3_ms=timings[2],
               median_ms=timings[median], speed_error=np.linalg.norm(speed-truth) / np.linalg.norm(change),
               speed_rmse=np.sqrt(np.mean((speed[ACTIVE]-truth[ACTIVE])**2)),
               contrast_gain=np.vdot(speed-BACKGROUND, change) / np.vdot(change, change),
               train_error=residual/signal, held_error=np.linalg.norm(simulate(held, speed)-held_truth) / held_signal)
    row["midpoint_dip"] = ""
    if case.target == "twins":
        row["midpoint_dip"] = (min(speed[12, 14], speed[16, 14]) - speed[14, 14]) / .06
    gradients = trials = candidates = 0
    if grid:
        candidates = grid["stats"]["unique"]
        if candidates != plan.limit**2:
            raise RuntimeError("Grid size changed")
        np.testing.assert_allclose(np.min(grid["l2"]), residual**2 / (np.vdot(observed, observed) + 1e-12),
                                   atol=0., rtol=1e-9)
    if descent:
        np.testing.assert_allclose(prediction, descent.predicted, rtol=1e-10, atol=1e-16)
        if descent.stop != "iteration_limit":
            raise RuntimeError("Descent stopped early")
        gradients, trials = len(descent.steps), descent.trials
    row.update(candidates=candidates, gradients=gradients, trials=trials, cg_steps=0, status="",
               true_residual="", relative_residual="", tangent_error="", jvp_calls=0, vjp_calls=0,
               jvp_ms="", vjp_ms="", setup_us="", apply_us="", preconditioner_bytes="")
    if linear:
        if linear.status not in {"converged", "iteration_limit"}:
            raise RuntimeError(f"Unexpected Krylov termination {linear.status}")
        difference = observed - simulate(cfg, initial)
        check_normal_residual(cfg, plan, initial, difference, linear)
        stats = linear.stats
        row.update(cg_steps=len(linear.residuals)-1, status=linear.status, true_residual=linear.true_residual,
                   relative_residual=linear.true_residual / linear.residuals[0],
                   tangent_error=np.linalg.norm(linear.predicted - difference) / signal,
                   jvp_calls=stats["jvp_calls"], vjp_calls=stats["vjp_calls"], jvp_ms=1000*stats["jvp_seconds"],
                   vjp_ms=1000*stats["vjp_seconds"], setup_us=1e6*stats["setup_seconds"],
                   apply_us=1e6*stats["apply_seconds"], preconditioner_bytes=stats["preconditioner_bytes"])
        if plan.limit == 180 and row["relative_residual"] > RTOL:
            raise RuntimeError("Full solve failed its explicit residual check")
    row["passes"] = candidates + trials + 2*gradients + int(linear is not None) + 2*(row["jvp_calls"]+row["vjp_calls"])
    return row, speed


def check_solutions(rows, models):
    """Check recovered fields at equal work and at equal algebraic tolerance."""
    for (case, plan), model in models.items():
        if plan.backend != "native":
            cpu = models[case, replace(plan, backend="native")]
            np.testing.assert_allclose(model, cpu, atol=2e-10, rtol=0)
        if plan.limit == 180 and plan.method != "cg":
            control = models[case, replace(plan, method="cg")]
            # The regularised problem is strictly convex. Within tolerances
            # all three methods must reach the same medium.
            np.testing.assert_allclose(model, control, atol=5e-5, rtol=0)
    if not all(r["passes"] > 0 and r["median_ms"] > 0 and np.isfinite(r["speed_error"]) for r in rows):
        raise RuntimeError("Invalid measurements")


def plot(path, rows, models):
    ink, teal, rust, purple = "#233349", "#007768", "#ae5012", "#664e9d"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.titlecolor": ink})
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.3), layout="constrained", height_ratios=(1.25, 1))
    pair = Case()
    for ax, title, speed in zip(
        axes[0], ("A   True speed", r"B   Weak smoothing  $\lambda=10^{-14}$",
                  r"C   Moderate smoothing  $\lambda=10^{-11}$"),
        (target("pair"), models[pair, Solve(smoothness=PENALTIES[0])], models[pair, Solve()]), strict=True,
    ):
        lo, hi = 5.5/28, 22.5/28
        image = ax.imshow(speed[6:-6, 6:-6].T, extent=(lo, hi, lo, hi), origin="lower",
                          cmap="RdBu_r", vmin=1.44, vmax=1.56, interpolation="nearest")
        ax.set(xlabel="x", ylabel="z", xticks=[.25, .5, .75], yticks=[.25, .5, .75])
        ax.set_title(title, loc="left", fontweight="bold", pad=10)
    fig.colorbar(image, ax=list(axes[0]), label="Speed", shrink=.9, extend="both")
    budget, sweep, timing = axes[1]
    for ax, title in zip(axes[1], ("D   Early stopping", "E   Penalty strength", "F   Time to tolerance"),
                         strict=True):
        ax.set_title(title, loc="left", fontweight="bold", pad=10)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#dbe3eb")
        ax.set_ylabel("Relative speed error")

    def subset(**opts):
        conditions = asdict(pair) | {"backend": "native"} | opts
        return [r for r in rows if all(r[k] == v for k, v in conditions.items())]

    for method, lam, color, label in (
        ("cg", PENALTIES[0], rust, r"CG, $\lambda=10^{-14}$"),
        ("cg", LAMBDA, teal, r"CG, $\lambda=10^{-11}$"),
        ("descent", 0., purple, "Descent"),
    ):
        data = subset(method=method, smoothness=lam)
        data = sorted((r for r in data if r["limit"] != 180 and r["magnitude"] in (0., MU)), key=lambda r: r["passes"])
        budget.plot([r["passes"] for r in data], [r["speed_error"] for r in data], "o-", color=color, label=label)
    budget.set(xlabel="Wave passes per shot")
    budget.legend(frameon=False, fontsize=9)
    for noise, color in ((0., teal), (1., rust)):
        data = subset(method="cg", noise=noise, limit=180, magnitude=MU)
        sweep.semilogx([r["smoothness"] for r in data], [r["speed_error"] for r in data], "o-",
                       color=color, label="Noisy" if noise else "Clean")
    sweep.legend(frameon=False, fontsize=9)
    sweep.set(xlabel=r"Smoothness $\lambda$")
    for method, color in (("cg", teal), ("ssor", rust)):
        data = [r for r in subset(method=method, limit=180, magnitude=MU) if r["smoothness"] >= PENALTIES[2]]
        timing.semilogx([r["smoothness"] for r in data], [r["median_ms"] for r in data], "o-",
                        color=color, label="CG" if method == "cg" else "SSOR-PCG")
    timing.set(xlabel=r"Smoothness $\lambda$", ylabel="Median wall time (ms)")
    timing.legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/benchmarks/change"))
    parser.add_argument("--accelerated", nargs="+", default=[], choices=("openmp", "cuda"))
    args = parser.parse_args()
    rows, models = [], {}
    for case, plan in dict.fromkeys(plans(["native", *args.accelerated])):
        row, models[case, plan] = evaluate(case, plan)
        rows.append(row)
        print(case, plan, f'{row["median_ms"]:.2f} ms', flush=True)
    check_solutions(rows, models)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write(args.out_dir / "change-study.csv", rows)
    plot(args.out_dir / "change.png", rows, models)


if __name__ == "__main__":
    main()
