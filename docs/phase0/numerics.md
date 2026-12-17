# The v1 forward model

These measurements apply to revision `d4d293e`, Devito 4.8.23, NumPy 2.4.3
and the default single-process C target on this machine. The contract below
follows [simulation.py](../../src/wavesleuth_devito/simulation.py) and the
generated operators for both wavefield storage modes. Regenerate the evidence
from the repository root with the Devito extra installed.

```bash
OPENBLAS_NUM_THREADS=1 python tools/check_forward_contract.py --probe-limits
python - <<'PY'
from wavesleuth_devito.simulation import ForwardTraceEngine
from wavesleuth_devito.world import make_demo_world
for save in (False, True):
    s = ForwardTraceEngine(make_demo_world(), save_wavefield=save, quiet=True).solver
    args = s.operator.arguments(time=s.nt - 2, dt=s.dt)
    print({k: args[k] for k in ("time_m", "time_M", "x_m", "x_M", "y_m", "y_M")})
    for a in (s.u, s.m, s.damp, s.src, s.rec, s.src.coordinates, s.rec.coordinates):
        print(a.name, a.shape, a.shape_allocated, a.data.strides)
    print(s.u.dt.evaluate, s.u.dt2.evaluate, s.u.laplace.evaluate)
    print(s.operator.ccode)
PY
```

## From the equation to one discrete step

[Geometry](../../src/wavesleuth_devito/geometry.py) places nodes at
$(i h_x,j h_z)$ from zero through both physical extents inclusive, with
$h_x=L_x/(N_x-1)$ and $h_z=L_z/(N_z-1)$. Devito calls the second axis
`y`. The [world model](../../src/wavesleuth_devito/world.py) evaluates
shape tests on a float32 `ij` mesh. The input to the kernel is the pointwise
squared slowness $m=1/v^2$ for a positive, finite velocity array of shape
`(nx,nz)`. With damping $d$, the source-free scalar equation is

$$
m u_{tt} + d u_t - \nabla^2 u = 0.
$$

For each axis the order-four second derivative uses coefficients
$(-1,16,-30,16,-1)/(12h^2)$ at offsets $-2$ to $2$. Order two uses
$(1,-2,1)/h^2$. Add the two axis contributions to obtain $L_h$.
The canonical challenges all use order four. The validator accepts integer
orders starting at two. Devito generated the next lower even stencil for
3, 5 and 7 here.

Write $k=\Delta t$. Devito's `time_order=2` gives a centered acceleration
and a **forward** first difference for the damping term. Substitution gives

$$
m (u^{n+1}-2u^n+u^{n-1}) + k d (u^{n+1}-u^n) = k^2 L_h u^n.
$$

Collect the terms multiplying the new field. The resulting update,
including WaveSleuth's subsequent source injection and sampling, is

$$
\begin{aligned}
\tilde u^{n+1} &= u^n + \frac{m (u^n-u^{n-1})+k^2 L_h u^n}{m+kd},\\
u^{n+1} &= \tilde u^{n+1} + \frac{k^2}{m}\sum_s W_s q_s(nk),\\
r_p[n] &= W_p^T u^{n+1}.
\end{aligned}
$$

All divisions by spatial fields are pointwise. In particular, a source in
the sponge still uses $k^2/m$. The generated code embeds the **construction**
value of $k^2$ as a float literal (`2.25e-6F` on the challenges), while
the stencil takes a runtime `dt`. A different time step requires rebuilding
the source samples and operator. The acceleration is second-order in time
for smooth fields. The damping difference is first-order wherever $d>0$.

* **Space and boundaries.** Every physical node, including an edge, gets
  updated. With interior sources, exterior halo values stay zero. The plain
  boundary therefore reflects waves. For `sponge`, let $b$ be the minimum
  node distance to the four edges and $w$ the requested integer width capped
  at $\lfloor\min(N_x,N_z)/2\rfloor-1$. For positive width and strength
  $A$, $d=A\max(0,1-b/w)^2$. All other cases give zero. This taper acts
  inside the physical grid and can still reflect. The circle and ellipse
  challenges use $w=5$, $A=12$. The mask challenge disables the sponge.
* **Acquisition.** For a point at fractional grid indices $(i+a,j+b)$
  with integer floors $i,j$, weights are the outer product
  $(1-a,a)\otimes(1-b,b)$ on four neighbouring nodes. This is independent
  of the nearest-node helper. Source and receiver loops use the same
  bilinear construction, with possible float rounding differences. There
  is no area factor. Every source uses the same Ricker signal
  $q(t)=(1-2p^2)\exp(-p^2)$ with $p=\pi f(t-1.5/f)$. Time samples are
  float32, the wavelet expression runs in float64 and its result is cast
  to float32.
* **Indexing.** Start with $u^0=u^1=0$ and a zero receiver array. The
  operator runs $n=1,\ldots,N_t-2$ inclusive. Trace row $n$ is labelled
  $nk$ but samples the **newly injected field at index $n+1$**. Source
  samples 0 and $N_t-1$ are unused. Trace rows 0 and $N_t-1$ stay zero
  before observation noise. For `circle-easy` the final field is at index
  359 and the final computed receiver row is 358. This offset matters for
  arrival times, compatibility tests and any future discrete adjoint.

## Storage and shot semantics

Devito generated C with float32 fields, coordinates, arithmetic and scalar
parameters. The local compiler flags included `-O3 -march=native -ffast-math`
and the kernel enabled denormal flushing. Expect rounding differences across
compilers. The dense loop traverses `x` then contiguous `z`, followed by sparse
injection and receiver loops **every step**. The three loops correspond to
Devito profiler sections 0, 1 and 2.

| Devito buffer for one circle-easy shot | Allocated float32 shape | Bytes |
| --- | --- | ---: |
| `u` rolling or saved | (3,60,60) or (360,60,60) | 43,200 or 5,184,000 |
| `m` | (60,60) | 14,400 |
| `damp` | (52,52) | 10,816 |
| `src`, `rec` | (360,1), (360,10) | 1,440 + 14,400 |
| Point coordinates | (1,2), (10,2) | 8 + 80 |

These arrays alone total 84,344 or 5,225,144 bytes. The four-node halo on
each side of `m` and `u` exceeds the stencil radius of two. The wavefield
view has byte strides (14,400, 240, 4). With saving off, plane indices
wrap modulo three. With saving on, all times are allocated even though
only a copy of the last field and snapshots every `max(1, nt // 12)` steps
from index zero are returned.

`ForwardTraceEngine` reuses a single solver. Simultaneous sources inject
into one field and yield `(nt,nrec)`. Sequential mode with one source also
returns 2D. With multiple sequential sources, coordinates are replaced
one at a time. Each shot revalidates velocity and CFL, recomputes and
assigns `m`, clears the physical `u` and `rec` views, calls the operator,
then copies traces, coordinates, time, velocity, world and optional field
outputs. The engine stacks traces and casts again to float32, returning
`(nshot,nt,nrec)` and **only the last shot's** field outputs. The crossfire
setup in `circle-easy` yields 3 × 358 × 52² = 2,904,096 dense node updates
per model. For `mask-cell-easy` it yields 3 × 338 × 54² = 2,956,824.

One lower-level reuse hazard is visible outside the engine. On a default
single-source world, calling `DevitoAcoustic2D.run_for_source(v, [0.55, 0.55])`
then `run(v)` produced identical traces, even though the second result
reported the original point (0.20, 0.12). The first method restores the
Python coordinate attribute but leaves the Devito coordinate buffer changed.
The sequential engine writes each new coordinate before every shot.

`simulate_world` applies any observation errors after propagation using
a seeded NumPy generator, in order of multiplicative gains per shot/channel,
integer zero-filled shifts per trace, receiver dropout shared across shots
(at least one kept), then additive Gaussian noise scaled by global RMS.
The RMS for entirely zero input defaults to 1, otherwise the scale uses
a floor of $10^{-12}$. Dropped channels can therefore contain noise.
Direct engine calls used for candidate predictions stay clean.
[NPZ storage](../../src/wavesleuth_devito/io.py) compresses float32 arrays,
using empty arrays for absent fields, plus the world JSON and shot mode.

## Independent check and its limits

[The check](../../tools/check_forward_contract.py) takes the same input
velocity array and implements the discrete equations in float64 with dense
one-dimensional derivative matrices and tensor-product hats. It checks
shape, dtype, trace endpoints and relative Euclidean errors for the traces,
the last shot's full wavefield, its final plane and returned snapshots.
The comparison threshold is $5\times10^{-4}$ for these cases. This allows
margin for float32 accumulation but still distinguishes both a one-sample
shift (0.147 trace error on the circle) and replacing the injection
denominator with $m+kd$ (0.0451 on the simultaneous case), measured by
perturbing the reference separately.

| Input | Rolling trace error | Saved trace error | Full field error |
| --- | ---: | ---: | ---: |
| circle-easy | 1.68e-5 | 1.68e-5 | 1.59e-5 |
| mask-cell-easy | 2.23e-5 | 2.23e-5 | 1.86e-5 |
| 17 × 13, unequal spacing, order two, simultaneous sources | 2.26e-6 | 2.26e-6 | 4.28e-6 |
| Same grid, one sequential source | 1.51e-6 | 1.51e-6 | 5.06e-6 |

The existing optional [Devito smoke test](../../tests/test_inversion.py)
checks the 2D trace shape. [Other tests](../../tests/test_v03_features.py)
exercise the sponge profile and noise repeatability. Discrete agreement
still leaves continuum convergence, reflection strength, dispersion and
experimental validity open. For example, background velocity 1.5 at
frequency 18 gives just 4.25 grid intervals per peak wavelength on the
52 × 52 unit grid. A stable run can have substantial phase error.

### Two reproducible failures outside the canonical presets

The optional `--probe-limits` flag reports diagnostics separately from
the agreement checks.

1. **Upper-edge injection.** Validation allows a source at $(1,0.5)$ on
   a 17 × 17 unit grid. The sparse guard allows a neighbour one node beyond
   the domain. Even a zero-weight contribution can divide by the zero
   `m` halo there and contaminate the field. The probe returned 152
   nonfinite trace samples out of 160. Later work should define the edge
   policy explicitly and test finite output or a clear input error.
2. **High-order instability.** Validation rejects
   $C=v_{\max} k\sqrt{h_x^{-2}+h_z^{-2}}>0.85$ irrespective of order.
   For a homogeneous undamped Fourier mode with $-L_h$ eigenvalue
   $\lambda$, the recurrence requires $k^2v^2\lambda\le4$.
   Evaluating each one-dimensional stencil at alternating signs gives
   $h^2\lambda_{\max}$ of $4$, $16/3$ and $272/45$ for orders 2, 4
   and 6 on the infinite grid. Hence the corresponding limits on $C$
   are 1, 0.8660 and 0.8135. In the 41 × 41 constant-velocity probe at
   $C=0.84$, peak receiver magnitude over 128 samples was 0.0002447 at
   order four and $1.60\times10^{13}$ at order six. Both passed the
   guard. The true challenge models use order four at $C=0.2380$
   (circle and ellipse) or 0.2473 (mask). Future stability checks should
   depend on the actual stencil.
