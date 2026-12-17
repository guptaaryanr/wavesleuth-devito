"""Shared single-shot input for CPU, CUDA and Devito timing comparisons."""

import numpy as np

from wavesleuth_devito.world import make_default_world


def problem(n, steps):
    world = make_default_world()
    world["grid"].update(nx=n, nz=n, extent_x=n - 1, extent_z=n - 1)
    mid = n // 2
    world["simulation"].update(nt=steps + 2, dt=0.25, space_order=4, source_frequency=.1875,
                               boundary="sponge", sponge_width=6, sponge_strength=8., shot_mode="simultaneous")
    world["acquisition"].update(sources=[dict(x=mid + .25, z=mid - .5)],
                                receivers=[dict(x=mid + 1.25, z=mid + r - 4.5) for r in range(10)])
    v = np.full((n, n), 1.5, dtype=np.float32)
    v[mid + 3:] = 2.
    return world, v


def gradual():
    with np.errstate(under="ignore"):
        return bool(np.float32(np.finfo(np.float32).tiny) * np.float32(.5) != 0)
