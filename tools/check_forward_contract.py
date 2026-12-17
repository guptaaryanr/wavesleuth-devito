"""Compare the v1 CPU solver with a small independent float64 discrete model."""

from __future__ import annotations

import argparse

import numpy as np

from wavesleuth_devito.challenge import make_challenge_world
from wavesleuth_devito.simulation import ForwardTraceEngine
from wavesleuth_devito.world import make_default_world, velocity_model_from_world


def second_derivative(n, h, order):
    """Dense 1D matrix with zero extension beyond the end nodes."""
    coefficients = {2: (-2, 1), 4: (-5 / 2, 4 / 3, -1 / 12)}
    matrix = np.zeros((n, n))
    for offset, weight in enumerate(coefficients[order]):
        matrix += weight * np.eye(n, k=offset)
        if offset:
            matrix += weight * np.eye(n, k=-offset)
    return matrix / h**2


def reference(world, velocity):
    """Use tensor-product hats for acquisition and dense matrix products for space."""
    grid, sim, acq = world["grid"], world["simulation"], world["acquisition"]
    nx, nz = velocity.shape
    hx, hz = grid["extent_x"] / (nx - 1), grid["extent_z"] / (nz - 1)
    dx = second_derivative(nx, hx, sim["space_order"])
    dz = second_derivative(nz, hz, sim["space_order"])
    i, j = np.ogrid[:nx, :nz]

    def hat(point):
        wx = np.maximum(0, 1 - abs(i - point["x"] / hx))
        wz = np.maximum(0, 1 - abs(j - point["z"] / hz))
        return wx * wz

    src = np.stack([hat(p) for p in acq["sources"]])
    rec = np.stack([hat(p).ravel() for p in acq["receivers"]])
    nt, dt, f = sim["nt"], sim["dt"], sim["source_frequency"]
    arg2 = (np.pi * (f * dt * np.arange(nt) - 1.5)) ** 2
    signal = (1 - 2 * arg2) * np.exp(-arg2)
    m = velocity.astype(np.float64) ** -2
    damp = np.zeros_like(m)
    width = min(sim["sponge_width"], min(nx, nz) // 2 - 1)
    if sim["boundary"] == "sponge" and width > 0:
        distance = np.minimum(np.minimum(i, nx - 1 - i), np.minimum(j, nz - 1 - j))
        damp = sim["sponge_strength"] * np.maximum(0, 1 - distance / width) ** 2

    separate = sim["shot_mode"] == "sequential" and len(src) > 1
    shots = src if separate else [src.sum(axis=0)]
    traces = np.zeros((len(shots), nt, len(rec)))
    for shot, weights in enumerate(shots):
        u = np.zeros((nt, nx, nz))
        for n in range(1, nt - 1):
            laplace = dx @ u[n] + u[n] @ dz.T
            increment = (m * (u[n] - u[n - 1]) + dt**2 * laplace) / (m + dt * damp)
            u[n + 1] = u[n] + increment + dt**2 * signal[n] * weights / m
            traces[shot, n] = rec @ u[n + 1].ravel()
    return (traces if separate else traces[0]), u


def compare(actual, expected):
    np.testing.assert_equal(actual.shape, expected.shape)
    np.testing.assert_equal(actual.dtype, np.dtype("float32"))
    error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    if not error < 5e-4:
        raise AssertionError(f"Relative L2 error {error:.3g} exceeds the forward check tolerance")
    return error


def check(label, world):
    velocity = velocity_model_from_world(world)
    traces, u = reference(world, velocity)
    for save in (False, True):
        engine = ForwardTraceEngine(world, quiet=True, save_wavefield=save)
        result = engine.run(velocity)
        data = result.receiver_traces
        np.testing.assert_array_equal(data[..., [0, -1], :], 0)
        error = compare(data, traces)
        print(f"{label:18} save={save!s:5} traces={error:.3g}", end="")
        if save:
            field = compare(np.asarray(engine.solver.u.data), u)
            compare(result.final_wavefield, u[-1])
            compare(result.snapshots, u[::max(1, len(u) // 12)])
            print(f"  field={field:.3g}", end="")
        print()


def probe_limits():
    """Report two v1 failure modes separately from the numerical equivalence checks."""
    world = make_default_world()
    world["grid"].update(nx=17, nz=17)
    world["simulation"].update(nt=80, dt=0.005)
    edge = {"x": 1.0, "z": 0.5}
    centre = {"x": 0.5, "z": 0.5}
    world["acquisition"].update(sources=[edge], receivers=[edge, centre])
    result = ForwardTraceEngine(world, quiet=True).run(velocity_model_from_world(world))
    print("Upper-edge source, nonfinite samples", np.count_nonzero(~np.isfinite(result.receiver_traces)))

    world["grid"].update(nx=41, nz=41)
    world["medium"]["anomaly_velocity"] = 1.5
    world["acquisition"].update(sources=[centre], receivers=[centre])
    world["simulation"].update(nt=128, dt=0.84 / (1.5 * 40 * 2**0.5), source_frequency=6.0)
    for order in (4, 6):
        world["simulation"]["space_order"] = order
        result = ForwardTraceEngine(world, quiet=True).run(velocity_model_from_world(world))
        print(f"CFL 0.84, order {order}, peak", np.max(np.abs(result.receiver_traces)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-limits", action="store_true", help=probe_limits.__doc__)
    args = parser.parse_args()
    for name in ("circle-easy", "mask-cell-easy"):
        check(name, make_challenge_world(name)[0])

    # Unequal spacings, one source in the sponge and another across a velocity jump.
    small = make_default_world()
    small["grid"].update(nx=17, nz=13, extent_z=0.5)
    small["medium"]["anomaly"].update(center_x=0.39, center_z=0.18, radius=0.08)
    small["simulation"].update(nt=100, dt=0.005, space_order=2, source_frequency=10.0,
                               boundary="sponge", sponge_width=3, sponge_strength=12.0)
    small["acquisition"].update(
        sources=[{"x": 0.076, "z": 0.163}, {"x": 0.31, "z": 0.178}],
        receivers=[{"x": 0.08, "z": 0.16}, {"x": 0.39, "z": 0.18}, {"x": 0.75, "z": 0.28}],
    )
    check("simultaneous", small)
    small["simulation"]["shot_mode"] = "sequential"
    small["acquisition"]["sources"] = small["acquisition"]["sources"][:1]
    check("single sequential", small)
    if args.probe_limits:
        probe_limits()
