# Testing the serial wave update with smooth fields

These are independent checks of `WaveStepper`. The only inputs from the
solver are the previous and current planes. All reference fields, spatial
symbols and error reductions use double precision. Tests run in float32
and float64 for both spatial orders. No shot interpolation or external
solver is involved.

## Criteria fixed before running the experiments

Measure the final absolute grid norm
$E_2=(h_xh_z\sum |u-u_*|^2)^{1/2}$, its ratio to the reference norm
and the maximum absolute error $E_\infty$. The observed rate is
$\log_2(e_{\rm coarse}/e_{\rm fine})$ using the relative grid norm.
Use all adjacent pairs of three levels. Pressures have order-one scale.

| Experiment | Rate on each pair | Additional limits |
|---|---|---|
| Space, second order | 1.8–2.2 | Finest relative error < 0.01 and maximum < 0.025 |
| Space, fourth order | 3.65–4.25 | Finest relative error < 0.0001 and maximum < 0.00025 |
| Time, no loss | 1.8–2.2 | Finest relative error < 0.001 and maximum < 0.001 |
| Time, sponge loss | 0.75–1.25 | Finest relative error < 0.01 and maximum < 0.025 |
| Standing waves | Compare measured phase speed with the discrete symbol to 0.00003 in float32 or 5e-12 in float64, relative to physical speed | At the finest spacing, maximum continuous field error < 0.06 for order two or 0.01 for order four |
| Free evolution | 4,000 intervals, sample every 20 | Relative energy drift < 5e-4 in float32 or 2e-11 in float64. Maximum discrete field error < 0.002 or 2e-10 respectively |
| Free decay with sponge | 300 updates, sample every step | Maximum energy budget defect relative to initial energy < 2e-4 in float32 or 5e-12 in float64. Energy stays positive and decreases by at least 10% overall |

The rate bands allow higher terms at the coarsest wavelength of six
intervals and the first interval supplied exactly. The finest spatial
test has $\theta_x=\pi/12$ and $\theta_z=\pi/20$. From the Taylor
coefficients in [the derivation](method.md), the leading fractional
eigenvalue errors are about 0.0044 and 0.000036. The spatial limits
allow for propagation of this residual over about one third of a period.
The lossless time test reaches a modal phase near 2.2 radians with
32 steps. Expanding $2\arcsin(\omega k/2)$ predicts a relative field
error near 0.0006. The sponge limit allows a percent at the last level
for a first-order loss term. Frequency recovery inverts a cosine with
smallest step phase about 0.125. Its relative sensitivity is about 64,
so the phase tolerances allow several times that factor times machine
epsilon. Over 4,000 steps the single-precision accumulation scale
$4000\epsilon$ is about 0.00048. The field allows extra phase drift
and double-precision checks allow roundoff in computing the reference.
For the shorter decay run allow several times $300\epsilon$ for field
and damping arithmetic and more for double-precision reductions. The
wave travels several domain lengths through a wide loss region, so the
10% floor requires a measurable signal for checking the energy budget.
These are experiment-specific checks, without a universal roundoff bound.

## Reproduction

Run [test_modes.cpp](../../native/tests/test_modes.cpp) from the repository
root. Verbose CTest prints every level and both precisions. GCC 13.3 on
the Phase 0 CPU produced the rounded measurements below in Release mode.
A separate build with AddressSanitizer and UndefinedBehaviorSanitizer
gave the same printed values.

```bash
cmake -S . -B build/phase1-modes -DCMAKE_BUILD_TYPE=Release -DWAVESLEUTH_BUILD_APPS=OFF
cmake --build build/phase1-modes --target wavesleuth_modes -j 2
ctest --test-dir build/phase1-modes -R '^wavesleuth_modes$' -V
```

## Separating space, time and damping

Let $L_x=1.2$, $L_z=0.8$, $X=x/L_x$, $Z=z/L_z$ and
$\phi=\sin(4\pi X)\sin(2\pi Z)$. Both initial planes are sampled from the
specified solution. A run with $N$ time intervals advances $N-1$ times.
All Dirichlet edges start at exactly zero. Dense loads use $t_n=n k$.

**Continuous manufactured solution.** Choose
$c=1+0.1\cos(2\pi X)\cos(\pi Z)$, $f(t)=1+t+20t^2$ and
$u=\phi f$. With $\lambda=(4\pi/L_x)^2+(2\pi/L_z)^2$, the PDE requires

$$
s(x,z,t)=\phi(x,z)[40/c(x,z)^2+\lambda f(t)].
$$

The centred time difference of a quadratic is exact. Fix $T=0.15$ s and
$k=T/16$, then refine both axes from 12 × 10 through 24 × 20 to 48 × 40
**intervals**. These are unequal spacings. The largest CFL is about 0.66.
Only the spatial operator has a truncation residual on the exact solution.

**Time integration.** Hold the 12 × 10 grid fixed with $c=1$ and
Dirichlet walls. Use the exact continuous-time solution of the *spatially
discretised* problem, $u=\phi\cos(\sqrt{\lambda_h}\,t)$, with
$\lambda_h$ from the spatial symbol for each order. This removes the
spatial error floor. Take 8, 16 and 32 intervals up to $T=0.17$ s.

**Forward damping.** On the same fixed grid restore the variable speed
and add a three-interval quadratic sponge with strength 5 and zero
exterior. Prescribe $u=f(t)$ at all physical nodes, including the edge.
To isolate damping, use the exact spatially discrete forcing

$$
s=40/c^2+\eta(1+40t)+(K_h\mathbf{1}) f(t).
$$

Only missing neighbours contribute to $K_h\mathbf{1}$. Per axis their
weights divided by $h^2$ are 1 at an endpoint for second order, or
$4/3-1/12$ at the endpoint and $-1/12$ one node inside for fourth order.
The remaining differential residual is exactly $20\eta k$ in real
arithmetic. Use 12, 24 and 48 intervals up to $T=0.15$ s.

| Float64 test | Spatial order | Relative errors, coarse to fine | Pairwise rates | Finest $E_2$ | Finest $E_\infty$ |
|---|---:|---|---|---:|---:|
| Space | 2 | 0.06668, 0.01682, 0.004214 | 1.987, 1.997 | 0.003303 | 0.007170 |
| Space | 4 | 0.008039, 0.0005375, 0.00003418 | 3.903, 3.975 | 2.68e-5 | 5.82e-5 |
| Time | 2 | 0.008726, 0.002326, 0.0006001 | 1.908, 1.954 | 1.60e-4 | 2.70e-4 |
| Time | 4 | 0.008291, 0.002210, 0.0005701 | 1.908, 1.954 | 1.68e-4 | 2.82e-4 |
| Damped time | 2 | 0.003125, 0.001623, 0.0008265 | 0.945, 0.973 | 0.001414 | 0.002270 |
| Damped time | 4 | 0.003028, 0.001571, 0.0007995 | 0.947, 0.974 | 0.001368 | 0.002151 |

Float32 yielded spatial rates 1.987 and 1.997 for order two, 3.903 and
3.977 for order four. Time rates ranged from 1.908 to 1.960 without
loss and from 0.945 to 0.978 with loss. Increasing spatial order leaves
the first-order damping error in place. The spatial results apply to a
smooth medium and exact wall data. Discontinuous speed jumps and point
injection need separate tests.

## Directional phase speed

On a unit square with $c=1$, the exact continuous pressure is
$\sin(a\pi x)\sin(b\pi z)\cos(\omega t)$ with
$\omega=\pi\sqrt{a^2+b^2}$. Use the same wavelength for modes (1,7)
and (5,5), tilted 8.13° and 45° from the z axis. The four travelling
components of each standing wave share one discrete frequency by
reflection symmetry. Set $h=1/N$, $k=0.36h$ and $T=0.54$ s.

Project each computed plane onto its initial sine shape to obtain $A_n$.
Fit the scalar recurrence by least squares to avoid dividing by a single
near-zero sample. The measured frequency $\widehat\omega$ obeys

$$
\cos(k\widehat\omega)=
\frac{\sum_n A_n (A_{n-1}+A_{n+1})}{2\sum_n A_n^2}.
$$

The table reports $\widehat\omega/\omega$ in float64 and the accumulated
phase error $(\widehat\omega-\omega)T$ in radians. This measures the
frequency difference, excluding the initial phase offset from seeding
two continuous planes. The separate field error includes that offset.

| Order | $N$ | Intervals per wavelength | Speed (1,7) | Speed (5,5) | Directional difference | Phase errors (1,7), (5,5) |
|---|---:|---:|---:|---:|---:|---|
| 2 | 16 | 4.53 | 0.933125 | 0.969788 | 0.03666 | −0.8022, −0.3624 |
| 2 | 32 | 9.05 | 0.983297 | 0.992533 | 0.009236 | −0.2004, −0.08957 |
| 2 | 64 | 18.10 | 0.995827 | 0.998139 | 0.002312 | −0.05006, −0.02233 |
| 4 | 16 | 4.53 | 0.993617 | 1.005811 | 0.01219 | −0.07657, +0.06971 |
| 4 | 32 | 9.05 | 1.001447 | 1.002303 | 0.0008559 | +0.01735, +0.02762 |
| 4 | 64 | 18.10 | 1.000576 | 1.000632 | 0.00005516 | +0.006915, +0.007577 |

Maximum absolute discrepancy from the fully discrete phase-speed symbol
was 2.73e-14 in float64 and 1.56e-8 in float32. The finest continuous
field maximum errors across directions were 0.0278 and 0.00403 for
orders two and four. The fourth-order near-axis wave changes from
lagging to leading as the spatial phase deficit shrinks faster than
the time discretisation's phase advance. The two directions' difference
shrinks by roughly 16 per doubling near the fine end for order four.
A single direction at one Courant number can therefore hide dispersion.

## Long runs and energy loss

Use the [half-step energy](method.md) with effective mass $m+k\eta/2$.
Independently evaluate its cross-time stiffness product with the
dimensionless three-point negative second difference $B$. For each axis,
use $a^T B b / h^2$ for successive planes $a,b$, adding
$(B a)^T(B b)/(12h^2)$ at order four. This factorisation holds on the
Dirichlet interior. With zero extension, include one additional product
$a_i b_i/(12h^2)$ at each endpoint because the exterior neighbour has
$B a=-a_i$ there. Include cell area throughout.

For free oscillation choose 24 × 20 intervals, $k=0.015$, the original
rectangle, $c=1$, Dirichlet walls and the exact **fully discrete**
solution $\phi\cos(n\theta)$, $\theta=2\arcsin(k\sqrt{\lambda_h}/2)$.
This isolates roundoff over 60 seconds, about 124–125 periods. Compare
energy with the initial half-step and pressure with the discrete mode
every 20 intervals through index 4,000.

For free decay use the heterogeneous sponge grid from the damped
refinement test, $k=0.02$, $u^0=u^1=\phi$ and no forcing. Accumulate
$Q$ by adding $k h_x h_z\sum\eta[(u^{n+1}-u^{n-1})/(2k)]^2$ at each of
300 updates. The defect is the largest $|(E+Q)/E_0-1|$.

| Precision | Order | Peak relative drift, free | Peak field error, free | Final $E/E_0$, damped | Peak budget defect |
|---|---:|---:|---:|---:|---:|
| float32 | 2 | 1.33e-6 | 9.00e-6 | 1.69e-5 | 2.36e-7 |
| float32 | 4 | 3.54e-6 | 6.80e-6 | 1.31e-5 | 2.27e-7 |
| float64 | 2 | 3.11e-15 | 1.46e-13 | 1.69e-5 | 1.11e-15 |
| float64 | 4 | 2.11e-15 | 9.10e-14 | 1.31e-5 | 1.33e-15 |

Float32 resolves the refinement trends here, but its accumulated error
is much larger than float64 on the same discrete trajectory. Use double
precision for reference energy diagnostics. The integrated loss accounts
for the measured decay. Reflection from the lossy region is a distinct
question addressed by the [pulse experiments](pulses.md).
