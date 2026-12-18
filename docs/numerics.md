# Numerical model

## Forward map

[ForwardSolver](../native/include/wavesleuth/acoustic.hpp) advances pressure
on an endpoint-inclusive Cartesian grid with constant density and squared
slowness $m=c^{-2}$. Write $M=\mathrm{diag}(m)$, $k=\Delta t$,
$E=k\,\mathrm{diag}(\eta)$ for damping and $D=M+E$. With bilinear source
weights $W_s$, source samples $q_s$ and receiver interpolation $R$,

$$
\begin{aligned}
a_n &= k^2 M^{-1}\sum_s W_s q_s(nk),\\
u^{n+1} &= u^n+D^{-1}\left[M(u^n-u^{n-1})+k^2 L u^n\right]+a_n,\\
F(m)_n &= R u^{n+1}.
\end{aligned}
$$

Start at $u^0=u^1=0$. Update $n=1,\ldots,N_t-2$. Row $n$ samples the
**new field after injection** and is labelled $nk$. Both endpoint rows
stay zero before observation noise. The sparse kick uses the local
$k^2/m$ even inside the sponge. Coincident sources add in input order.

* $L$ sums centred second differences in x and z. For fourth order use
  $(16\delta_1-\delta_2)/(12h^2)$ on each axis, where
  $\delta_j=u_{i-j}-2u_i+u_{i+j}$. Acceleration is second order in time.
  The backward damping difference is first order.
* Zero exterior values reflect waves. The optional sponge tapers damping
  quadratically to zero inside the physical grid. Native Dirichlet walls
  fix edge values at zero and use odd reflection for the outer neighbour.
* For $C=c_{\max} k\sqrt{h_x^{-2}+h_z^{-2}}$, native second and fourth
  order require $C<1$ and $C<\sqrt{3/4}$ respectively. The application
  also rejects $C>0.85$. For Devito comparisons use interior sources and
  orders two or four. Exact upper-edge injection can yield nonfinite
  samples and order six can be unstable at $C=0.84$. Reproduce these
  limits with `python tools/check_forward_contract.py --probe-limits`.

The scalar [reference](../native/src/acoustic.cpp), [SIMD and OpenMP](../native/src/cpu.cpp),
[CUDA](../native/src/cuda.cu) and [Devito](../src/wavesleuth_devito/backends/devito.py)
paths share the sampling convention. CUDA baseline separates injection
and sampling. The optimised version combines them in one block with a
barrier. A solver owns mutable workspace. Use separate instances for
concurrent calls. Python inputs to the direct bindings must be aligned
C-contiguous arrays in the selected precision. Returned fields own their storage.

## Tangent and adjoint

The [derivative API](../native/include/wavesleuth/adjoint.hpp) takes squared
slowness directly. For a direction $v$, differentiate the time update with
$A=I+D^{-1}(M+k^2 L)$ and $B=-D^{-1}M$.

$$
\begin{aligned}
H_n &= (u^n-u^{n-1})-(u^{n+1}-u^n)-EM^{-1}a_n,\\
z^{n+1} &= Az^n+Bz^{n-1}+D^{-1}(H_n\odot v),\\
(Jv)_n &= Rz^{n+1}.
\end{aligned}
$$

The last term in $H_n$ accounts for the mass dependence of the sparse
kick in damped cells. With zero terminal planes and Euclidean inner
products, scale the adjoint by $D^{-1}$ and step backwards.

$$
\lambda_n=A\lambda_{n+1}+B\lambda_{n+2}+D^{-1}R^T w_n,\qquad
J^Tw=\sum_{\mathrm{shots},n} H_n\odot\lambda_n .
$$

$R^T$ adds residuals at the same four interpolation nodes. For loss
$\tfrac12\|W(F(m)-d)\|^2$, use $w=W^TW(F(m)-d)$. The following check
keeps the gather axis even for one shot.

```python
from dataclasses import asdict
import numpy as np
from wavesleuth_native import Forward64
from wavesleuth_devito.backends import ForwardConfig
from wavesleuth_devito.world import make_demo_world

cfg = ForwardConfig.from_world(make_demo_world())
solver = Forward64(**asdict(cfg))
m = np.full(cfg.shape, 1 / 1.5**2)
rng = np.random.default_rng(7)
v = rng.standard_normal(m.shape)
w = rng.standard_normal(cfg.trace_shape)
np.testing.assert_allclose(np.vdot(solver.jvp(m, v), w),
                           np.vdot(v, solver.vjp(m, w)), rtol=1e-10)
```

CPU reverse storage can retain every plane (`full`), save local
sensitivities on active cells (`selective`), replay intervals from
saved plane pairs (`checkpoint`), or replay from the start for every
reverse step (`recompute`). CUDA requires `full`. The active mask
restricts model changes while the wave crosses the entire domain.

## Matrix-free change inversion

Let $d$ be the difference between surveys, $J$ the Jacobian at the
baseline, $P$ zero extension from free cells and $G$ face differences
divided by spacing. The [normal operator](../native/src/change_system.hpp)
solves for $\delta m=Px$ using

$$
P^T(J^TWJPx+\lambda G^TD_fGPx+\mu Px)=P^TJ^TWd .
$$

$D_f$ weights faces, $\lambda$ penalises roughness and $\mu>0$ controls
poorly observed directions. $W=I$ for the ordinary paired fit.
For a Boolean data mask $Q$, clock and gain columns $U$ and nuisance
penalty $C$, eliminating the fitted offsets gives
$W=Q-QU(U^TQU+C)^\dagger U^TQ$. Any physical signal aligned with
these columns can also be suppressed. Large changes violate the
linear approximation.

[Conjugate gradients](../native/src/krylov.cpp) check the explicit
residual against $\max(\mathrm{atol},\mathrm{rtol}\|b\|_2)$ at predicted
convergence and exit. A false convergence restarts from the explicit
residual when budget remains. A small residual measures the accuracy
of the solve, independently of model bias.

## Verification and distribution

* [Modes](../native/tests/test_modes.cpp) test convergence, energy and
  phase. [Pulses](../native/tests/test_pulses.cpp) test arrival, reflection
  and absorption. [CPU and GPU comparisons](../native/tests/forward_checks.hpp)
  bound relative L2 error by $4\max(16,N_t-2)\epsilon$ and peak-scaled
  error by twice that. This allows accumulated rounding across time steps.
* [Derivative tests](../tests/test_derivatives.py) check finite differences,
  transposes, masks and storage strategies. [Independent comparisons](../tools/compare_backends.py)
  use relative L2 limits of $5\times10^{-4}$ for FP32 and
  $2\times10^{-11}$ for FP64, with twice the allowance at the peak.
* [MPI](../native/include/wavesleuth/mpi/) distributes independent trials
  by index, sums per-shot derivatives within one global inverse solve,
  or splits a single grid into x slabs with one or two halo rows.
  The prior enters once per solve. An internal slab edge exchanges wave
  values with its neighbour. Physical boundary rules apply only at
  the global edges. MPI transfers use host buffers. The Python
  `wavesleuth_mpi` module exposes ensemble execution.
