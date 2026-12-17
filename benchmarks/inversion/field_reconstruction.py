"""Compare field recovery, coverage, wave-cycle ambiguity and reflection symmetry."""

import argparse
import csv
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from wavesleuth_devito.backends import ForwardConfig
from wavesleuth_devito.field import reconstruct_field
from wavesleuth_devito.world import make_default_world
from wavesleuth_native import Forward64


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def survey():
    world = make_default_world("circle", acquisition="ring")
    world["grid"].update(nx=37, nz=37)
    world["simulation"].update(dt=0.004, nt=220, source_frequency=7.5,
                               boundary="sponge", sponge_width=5, sponge_strength=12)
    return ForwardConfig.from_world(world)


def targets():
    x, z = np.mgrid[0:1:37j, 0:1:37j]

    def bump(cx, cz, radius):
        distance = np.hypot(x-cx, z-cz) / radius
        return 0.5 * (1 + np.cos(np.pi * np.minimum(distance, 1)))

    return 1.5 + 0.18*bump(.42, .44, .16) - 0.11*bump(.62, .59, .14)


def limited_angles(base):
    # Keep exactly the same number of source and receiver samples.
    return replace(base, sources=tuple((x, .16) for x in np.linspace(.22, .78, 4)),
                   receivers=tuple((x, .84) for x in np.linspace(.14, .86, 12)))


def simulate(config, speed):
    """Generate observations with the existing velocity API."""
    return Forward64(**asdict(config), execution="native").propagate(speed)[0]


def evaluate_cases(backend, threads):
    base = survey()
    truth = targets()
    active = np.zeros_like(truth, bool)
    active[8:-8, 8:-8] = True
    quiet = active & (truth == 1.5)
    held = replace(base, sources=((.5, .15), (.85, .5), (.5, .85), (.15, .5)),
                   receivers=((.15, .15), (.85, .15), (.15, .85), (.85, .85)))
    test = simulate(held, truth)
    cases = {
        "ring": (base, 1.5, .05, 1.9),
        "limited": (limited_angles(base), 1.5, .05, 1.9),
        "slow_start": (base, 1.35, .05, 1.9),
        "fast_start": (base, 1.7, .05, 1.9),
        "small_step": (base, 1.5, .005, 1.9),
        "tight_box": (base, 1.5, .05, 1.55),
    }
    fields, rows = {}, []
    for name, (config, start, step, ceiling) in cases.items():
        data = simulate(config, truth)
        initial = np.where(active, start, 1.5)
        history = []

        def record(speed, loss):
            error = speed - truth
            history.append(dict(
                case=name, iteration=len(history), loss=loss, loss_ratio=loss / history[0]["loss"] if history else 1.,
                speed_rmse=np.sqrt(np.mean(error[active]**2)), spurious_rms=np.sqrt(np.mean(error[quiet]**2)),
                max_speed=speed.max(), at_ceiling=int(np.count_nonzero(speed >= ceiling - 1e-12)),
                step="", trial_solves="", held_out_relative_l2="",
            ))

        result = reconstruct_field(
            config, data, initial, active=active, min_speed=1.2, max_speed=ceiling, iterations=16,
            max_step=step, backend=backend, threads=threads, on_step=record,
        )
        np.testing.assert_array_equal(result.velocity[~active], initial[~active])
        if len(result.loss) != 17 or np.any(np.diff(result.loss) >= 0):
            raise RuntimeError(f"Failed to descend on {name} at step {len(result.steps)}")
        np.testing.assert_allclose(simulate(config, result.velocity), result.predicted, rtol=1e-10, atol=1e-16)
        for row, value in zip(history[1:], result.steps, strict=True):
            row["step"] = value
        for row, model in ((history[0], initial), (history[-1], result.velocity)):
            row["held_out_relative_l2"] = np.linalg.norm(simulate(held, model) - test) / np.linalg.norm(test)
        history[-1]["trial_solves"] = result.trials
        rows.extend(history)
        fields[name] = result.velocity
    return truth, fields, rows


def gradient_scaling(truth):
    """Rescale all weights together without changing the minimiser."""
    cfg = survey()
    data = simulate(cfg, truth)
    solver = Forward64(**asdict(cfg), execution="native")
    mass = np.full(cfg.shape, 1 / 1.5**2)
    active = np.zeros(cfg.shape, bool)
    active[8:-8, 8:-8] = True
    rows = []
    for weight in (1., .001, 1000.):
        weights = np.full_like(data, weight)
        result = solver.loss_gradient(mass, data, weights, active=active)
        norm = np.max(np.abs(mass * result["gradient"]))
        first = reconstruct_field(cfg, data, 1.5, active=active, iterations=1, weights=weights)
        if weight == 1:
            reference, fixed_step = first.mass, .05 / norm
        np.testing.assert_allclose(first.mass, reference, rtol=1e-12, atol=0)
        rows.append(dict(weight=weight, loss=result["loss"], relative_gradient_inf=norm,
                         fixed_step_proposal_inf=fixed_step*norm, accepted_step=first.steps[0],
                         max_mass_difference=np.max(np.abs(first.mass-reference))))
    return rows


def ambiguity(truth):
    """Reflect the true field about the line through every instrument."""
    base = survey()
    reflected = truth[::-1].copy()
    rows = []
    for x in (.5, .4):
        cfg = replace(base, sources=((x, .16), (x, .84)),
                      receivers=tuple((x, z) for z in np.linspace(.23, .77, 9)))
        a, b = simulate(cfg, truth), simulate(cfg, reflected)
        rows.append(dict(instrument_x=x, speed_l2=np.linalg.norm(truth-reflected),
                         signal_l2=np.linalg.norm(a), relative_trace_l2=np.linalg.norm(a-b)/np.linalg.norm(a)))
    if rows[0]["relative_trace_l2"] > 1e-12 or rows[1]["relative_trace_l2"] <= 1e-6:
        raise RuntimeError("Reflection experiment failed to separate the two geometries")
    return rows


def uniform_scan():
    """Sample a one-dimensional slice and bracket stationary points with the adjoint."""
    cfg = replace(survey(), shape=(65, 65), dt=.003, nt=258, frequency=11.,
                  sources=((.2, .5),), receivers=((.8, .5),), sponge_width=9)
    solver = Forward64(**asdict(cfg), execution="native")
    target = simulate(cfg, np.full(cfg.shape, 1.5))
    peak = np.argmax(np.abs(target))
    rows = []
    for speed in np.linspace(1.1, 2.1, 101):
        traces = solver.predict_mass(np.full(cfg.shape, 1 / speed**2))
        lag = (np.argmax(np.abs(traces)) - peak) * cfg.dt
        rows.append(dict(speed=speed, loss=0.5*np.sum((traces-target)**2),
                         peak_lag_cycles=lag*cfg.frequency, derivative=""))
    trapped = False
    for i in range(1, len(rows)-1):
        left, here, right = rows[i-1:i+2]
        if here["loss"] < min(left["loss"], right["loss"]):
            for row in (left, here, right):
                c = row["speed"]
                gradient = solver.loss_gradient(np.full(cfg.shape, 1/c**2), target)["gradient"]
                row["derivative"] = -2 * np.sum(gradient) / c**3
            if left["derivative"] < 0 < right["derivative"] and abs(here["peak_lag_cycles"]) > .5:
                trapped = True
    if not trapped:
        raise RuntimeError("No secondary minimum with peak shift over half a period")
    return rows


def plot(path, truth, fields, rows, scan):
    """Use a common colour scale for true and reconstructed fields."""
    ink, teal, rust, purple = "#233349", "#007768", "#b45617", "#664e9d"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.titlecolor": ink})
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.5), layout="constrained", height_ratios=(1.3, 1))
    for ax, title, speed in zip(
        axes[0], ("A   True speed", "B   Surrounding array", "C   Limited angles"),
        (truth, fields["ring"], fields["limited"]), strict=True,
    ):
        im = ax.imshow(speed.T, origin="lower", extent=(-1/72, 1+1/72, -1/72, 1+1/72),
                       cmap="RdBu_r", norm=TwoSlopeNorm(1.5, 1.38, 1.68), interpolation="nearest")
        ax.set(xticks=[0, .5, 1], yticks=[0, .5, 1], xlabel="x", ylabel="z")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.add_patch(plt.Rectangle((7.5/36, 7.5/36), 21/36, 21/36, fill=False, ec=ink, ls="--", lw=.9))
    for ax, cfg in zip(axes[0, 1:], (survey(), limited_angles(survey())), strict=True):
        ax.scatter(*zip(*cfg.sources), marker="*", s=95, color=ink)
        ax.scatter(*zip(*cfg.receivers), marker="o", s=20, facecolor="none", edgecolor=ink)
    fig.colorbar(im, ax=list(axes[0]), label="Speed", shrink=.94)
    loss, rmse, slice_plot = axes[1]
    for ax, title in zip(axes[1], ("D   Receiver fit", "E   Speed error", "F   Uniform speed scan"), strict=True):
        ax.set_title(title, loc="left", fontweight="bold", pad=11)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#dbe3eb")
        ax.set_axisbelow(True)
    for name, label, style, color in (("ring", "Surrounding", "-", teal), ("limited", "Limited", "--", rust),
                                      ("slow_start", "Slow start", ":", purple), ("tight_box", "Tight box", "-.", ink)):
        case = [row for row in rows if row["case"] == name]
        for ax, key in ((loss, "loss_ratio"), (rmse, "speed_rmse")):
            ax.semilogy([r[key] for r in case], style, lw=2.1, color=color, label=label)
            ax.set(xticks=[0, 4, 8, 12, 16], xlabel="Accepted updates")
    loss.set_ylabel("Loss / initial loss")
    rmse.set_ylabel("Active region RMSE")
    loss.legend(frameon=False, fontsize=9)
    slice_plot.plot([r["speed"] for r in scan], [r["loss"]*1e9 for r in scan], lw=2, color=ink)
    for a, r, b in zip(scan, scan[1:], scan[2:]):
        if r["loss"] < min(a["loss"], b["loss"]):
            color = teal if abs(r["speed"]-1.5) < 1e-8 else rust
            slice_plot.scatter(r["speed"], r["loss"]*1e9, color=color, s=38, zorder=3)
    slice_plot.set(xlabel="Uniform speed", ylabel=r"Least-squares loss ($\times 10^{-9}$)")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/benchmarks/field"))
    parser.add_argument("--backend", default="native", choices=("native", "openmp", "cuda"))
    parser.add_argument("--threads", default=1, type=int)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    truth, fields, rows = evaluate_cases(args.backend, args.threads)
    scan = uniform_scan()
    write(out / "field-history.csv", rows)
    write(out / "field-scaling.csv", gradient_scaling(truth))
    write(out / "field-symmetry.csv", ambiguity(truth))
    write(out / "field-scan.csv", scan)
    plot(out / "field.png", truth, fields, rows, scan)


if __name__ == "__main__":
    main()
