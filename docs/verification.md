# Verification of the acoustic model

Build and test as in [build.md](build.md). Run `ctest --test-dir build/release -V`
for the raw errors from the analytical experiments. The independent serial
implementation, dense matrix model and Devito check different sources of
error. [Full comparison metrics](../benchmarks/results/reference/comparison.json)
supplement the rounded values below.

## Testing the serial wave update with smooth fields

These are independent checks of `WaveStepper`. The only inputs from the
solver are the previous and current planes. All reference fields, spatial
symbols and error reductions use double precision. Tests run in float32
and float64 for both spatial orders. No shot interpolation or external
solver is involved.

### Criteria fixed before running the experiments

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
coefficients in [the derivation](numerics.md), the leading fractional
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

### Separating space, time and damping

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

### Directional phase speed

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

### Long runs and energy loss

Use the [half-step energy](numerics.md) with effective mass $m+k\eta/2$.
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
question addressed by the pulse experiments.

## Pulse travel times, reflection and absorption

These are independent checks of the complete serial forward call in
[test_pulses.cpp](../native/tests/test_pulses.cpp). They use the
[discrete time convention](numerics.md) and an analytical solution for
the *continuous* wave equation. They require only C++.

### What arrives at a receiver?

A 2D point source produces a trailing response. Its peak is a poor marker
of geometrical travel time. Instead, fire identical grid loads
simultaneously at every interior z node on one vertical line. Before the
ends influence the midline the solution is independent of z there.
The load occupies one column of width $h_x$, so its 1D distributional
strength is $h_x q(t)$ for the unscaled grid injection.

Let $t_0=1.5/f$ and $F(\tau)=\tau\exp[-(\pi f\tau)^2]$. The Ricker
signal is $q(t)=F'(t-t_0)$. Multiplying the wave equation by $c^2$
and integrating the 1D wave Green function gives the outgoing pressure

$$
u(t)=\frac{h_x c_1}{2}\,A\,F(t-t_0-T).
$$

Here $T$ is the sum of path lengths divided by their respective speeds.
The direct factor $A$ is one. The omitted initial tail $|F(-t_0)|$ is
below $10^{-8}$ of peak $|F|$. For a planar speed jump, continuity of
pressure and its normal derivative gives $1+R=A_t$ and
$(1-R)/c_1=A_t/c_2$. Thus $R=(c_2-c_1)/(c_2+c_1)$ and
$A_t=1+R$. A zero-pressure wall instead gives $R=-1$.

The predicted arrival is the central zero crossing at $t_0+T$, bracketed
by opposite-signed lobes. Trace row $n$ stores field $u^{n+1}$, so use
$(n+1)\Delta t$ as field time. Interpolate linearly between the two
samples bracketing the crossing. No time or amplitude fitting is used
for the waveform comparison.

### Geometry and wall position

Use double precision, spatial order four, 177 × 81 nodes,
$h_x=1/128$, $h_z=1/8$, $\Delta t=1/512$, 676 time samples and $f=5$.
All distances use the same length unit and times are in seconds. The
emitting column is at $x_s=48h_x$. The receivers are at $56h_x$ and
$112h_x$, both at $z=5$. The coarse transverse spacing is deliberate.
Only the uniform transverse mode is needed. Even the start of the
transverse sponge is two length units from the receivers. The fastest
case without that sponge has $c_2=1.5$ and five units to each transverse
wall. Neither end contributes a physical arrival during these records.

The uniform medium has $c_1=1$. The layered test sets $c_2=1.5$ from
column 84 onward and places the continuum interface halfway between
columns 83 and 84. Check the transmitted pulse at the far receiver and
the positive reflection at the near one. The other runs use the near
receiver for the left-wall echo. All measurement windows precede the
corresponding right-wall returns.

The pressure-release boundary fixes $u_0=0$. With zero exterior values,
the fourth-order stencil instead has $u_{-1}=u_{-2}=0$. Its long-wave
wall location follows from the zero-frequency recurrence. The characteristic
polynomial is proportional to $(r-1)^2(r^2-14r+1)$, so the bounded
correction to a unit-slope profile is $u_i=i+\mu+B r^i$ with
$r=7-4\sqrt{3}$. Imposing both zeros gives $B=r^2/(1-r)$ and
$\mu=1-r/(1-r)$. The outer profile extrapolates to zero at
$x=-\mu h_x$. Use this low-frequency prediction for the echo, allowing
for finite-frequency dispersion. The two wall times differ by about
7.38 samples.

### Acceptance criteria set before execution

- In each gate of half-width 0.15 s about the predicted crossing,
  require arrival error below half a time step and relative waveform
  $L^2$ error below 2.5% in the uniform medium or 4.5% at the interface.
  Compare signed pressures with the absolute analytical normalization.
  Report the phase difference of the gated Fourier coefficients at $f$.
  No sample shift or rescaling is allowed.
- At 25.6 nodes per dominant wavelength and 102.4 samples per period,
  the [dispersion symbol](numerics.md) gives an axial phase-speed error
  around $1.4\times10^{-4}$ at $f$ in the first medium. A half-step
  allows for bandwidth and wall extrapolation while detecting a full-row
  indexing error. The wider waveform allowance at the jump accounts for
  representing a discontinuity halfway between material samples.
- Use a 24-node quadratic sponge of strength 80. Check the early direct
  wave against the same analytical pulse, then require the near-receiver
  trace norm from 0.5625 s through the last computed row to be below
  25% of the undamped zero-exterior norm in that interval. This allows
  at most 6.25% of the late squared pressure integral. The interval
  includes returns from the start of the damping layer and the wall.
  Weak-loss transport predicts a two-way amplitude factor
  $\exp(-c_1\eta_{\max} W/3)=\exp(-5)$ for width $W=24h_x$. This is
  only a scale estimate because loss near the wall is strong. The
  acceptance limit allows appreciable reflection from the taper itself.

### Measurements

GCC 13.3, double precision. Arrival error is measured minus predicted.
Phase is the argument of the measured Fourier coefficient times the
conjugate of the predicted one, using a negative exponential. The last
column projects measured pressure onto the unit-factor analytical pulse
as a separate amplitude diagnostic.

| Pulse | Predicted s | Measured s | Error in steps | Relative $L^2$ | Phase rad | Measured factor |
|---|---:|---:|---:|---:|---:|---:|
| Uniform, far | 0.800000 | 0.799919 | −0.0413 | 0.00231 | 0.00206 | 1.00021 |
| Pressure-release wall | 1.112500 | 1.112369 | −0.0671 | 0.00374 | 0.00334 | −1.00020 |
| Transmitted | 0.725781 | 0.725704 | −0.0393 | 0.00213 | 0.00182 | 1.19995 |
| Interface reflection | 0.792188 | 0.792112 | −0.0385 | 0.00890 | 0.00110 | 0.20108 |
| Zero exterior | 1.126916 | 1.126813 | −0.0528 | 0.00301 | 0.00278 | −1.00021 |
| Sponge, near direct | 0.362500 | 0.362490 | −0.0052 | 0.00044 | 0.00026 | 1.00021 |

The positive interface echo and the stronger transmitted wave agree
with the predicted factors 0.2 and 1.2. Both wall reflections reverse
polarity. The sponge left **16.84%** of the undamped return norm, or
2.84% of the late squared pressure integral at this receiver.

The remaining signal is much larger than the weak-loss estimate. To
separate the wall from the taper, repeat with 24 extra nodes on every
side, shifting the original sources and receivers by the same offset.
Double the sponge width and quadruple its strength. At distance $d$
nodes from the original edge, the damping is unchanged because
$320[(48-d-24)/48]^2=80[(24-d)/24]^2$ inside the original sponge.
The extended wall's nominal echo now centres at 1.502 s, beyond the
record. The late traces differ by only 1.94% of the bare-wall norm.
Most of the residual therefore persists when the wall is moved away,
consistent with backscatter from the damping profile. This result applies
to this pulse at normal incidence. It gives no general reflection bound
for a point source, oblique incidence or other sponge settings.

## Discrete checks and backend agreement

The [near-limit test](../native/tests/test_acoustic.cpp) uses the highest
Dirichlet mode on a square with 64 intervals per axis. At 99.9% of the
respective limits, maximum centre errors against the exact recurrence
through time index 400 were 1.46e−13 and 6.90e−13. At 101%, the predicted
growth factors are 1.321 and 1.319 per step. The solver rejects both
configurations. A separate 3–4–5 spacing test exercises exact equality.

Use the [shot convention](numerics.md) including the row offset, sparse
kick and corner masses. Check interpolation weights and impulse scaling
within 100 units of machine epsilon at the relevant scale.

For clean, nonzero float32 traces, final fields and saved-frame stacks,
require relative Euclidean error at most **0.0005** for each array and
maximum absolute discrepancy at most **0.001 times its reference peak**.
Use the [independent check](../tools/check_forward_contract.py)
as the norm budget. Over 360 steps $360\epsilon_{32}\simeq4.3\times10^{-5}$
sets a useful accumulation scale. The factor of about twelve allows for
different arithmetic ordering, coordinate rounding and generated fast
math. Twice the norm budget allows a localised peak error. These are
engineering tolerances for the selected well-resolved, finite runs, not a
general forward error bound. Avoid pointwise relative errors at zero
crossings. Require exact shapes, dtype, shot order, zero clean end rows,
time and coordinate metadata. Check both storage modes, heterogeneous
and homogeneous media, unequal spacings, both shot modes and boundaries.
Report absolute discrepancies as well as normalised errors.

For the separate double-precision check against dense float64 difference
matrices, use the same positions, arithmetic precision and pulse convention.
Allow relative norm error up to $2\times10^{-11}$ and peak-scaled error
up to $4\times10^{-11}$. At 360 steps the norm allowance is about
250 times $360\epsilon_{64}$, covering the dense matrix reductions,
subtractive cancellation in the stencil and weak signals in limited
aperture geometry. A one-row indexing error would be much larger.

For the four canonical reconstructions compare winning geometry or mask
and solve counts exactly. Report mismatch changes and any change of
winner even when individual traces agree. Noise and inversion can amplify
small floating-point changes. A trace bound alone gives no bound on model
error. Preserve the seven-case Devito regression separately.

[The check](../tools/check_forward_contract.py) takes the same input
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

### Forward errors

The first three numeric columns give native float32 errors relative to
Devito float32 using $\|a-b\|_2/\|b\|_2$ over each entire array. The
last three use the [independent dense float64 model](../tools/check_forward_contract.py)
as the reference for receiver traces. It uses tensor-product hats for
acquisition and two dense matrix products per step, with the same
application coordinates and velocity samples as the solvers.

| Case | Traces | Final field | Frames | Native32 vs dense | Devito vs dense | Native64 vs dense |
|---|---:|---:|---:|---:|---:|---:|
| Circle | 1.656e−5 | 3.162e−5 | 1.531e−5 | 1.712e−6 | 1.661e−5 | 7.215e−15 |
| Ellipse | 1.683e−5 | 3.111e−5 | 1.506e−5 | 1.557e−6 | 1.690e−5 | 7.395e−15 |
| Mask | 2.237e−5 | 3.079e−5 | 1.908e−5 | 1.453e−6 | 2.234e−5 | 8.050e−15 |
| Limited angle | 5.795e−5 | 3.310e−5 | 1.589e−5 | 7.594e−7 | 5.750e−5 | 1.683e−14 |
| Uniform simultaneous | 3.362e−6 | 1.120e−5 | 6.105e−6 | 5.390e−7 | 3.474e−6 | 8.566e−16 |
| Uniform single | 3.570e−6 | 1.141e−5 | 7.175e−6 | 7.064e−7 | 3.731e−6 | 1.127e−15 |

The first four cases use heterogeneous models and fourth-order space.
The last two use a rectangular homogeneous model with unequal spacings
and second-order space. Saving fields gave identical traces to using
rolling buffers alone in each backend. Coordinate arrays, times and
velocity models agreed exactly. Across backends the largest absolute
sample differences were 1.033e−9 for traces, 2.525e−9 for the final
field and 2.503e−9 for snapshots. The largest difference normalised by
the Devito array peak was 8.009e−5. All stayed within the preset limits.

#### Where the differences arise

The native solver uses neighbour differences, forming the fourth-order
numerator as 16 times the near difference minus the far difference.
It rounds the inverse squared spacing once from double precision and
adds an increment to the current field. The inspected Devito 4.8.23
generated C combined weighted neighbour sums, formed reciprocals from
float32 spacings and step size and evaluated the algebraic equivalent

$$
\frac{(\eta/k)u^n + L_hu^n + (m/k^2)(2u^n-u^{n-1})}
     {m/k^2+\eta/k}.
$$

The compiler used fast math for that generated kernel. Floating-point
rounding therefore differs even before sparse operations. Native computes
fractional cell positions in double before casting. Devito constructs
them in generated single-precision arithmetic. At limited angle the
Devito discrepancy from the dense reference is 5.75e−5 and the native
float32 discrepancy is 7.59e−7. The double-precision check reduces the
latter to 1.68e−14. This supports a rounding explanation. The experiment
does not assign the entire difference to a particular operation.

On this x86-64 host a Devito call also left gradual underflow disabled
on the calling thread. The script collects **all** native results first,
then repeats each native solve after Devito. The largest relative trace
change was 7.35e−7. This is small compared with the difference between
solvers, although the [runtime effect](performance.md) is large. Use a
fresh process for performance comparisons.

### Inversion results

Replaying Devito reproduced the [seven-case baseline](../benchmarks/results/reference/baseline.json)
exactly on this host. Native trace hashes changed. All seven native runs
gave the same winning parameters or mask, physical scores, game scores,
candidate counts and forward counts. The table gives the native best
mismatch minus the Devito best mismatch. Each solver generated its own
observations and model predictions.

| Challenge | Inversion runs | Physical IoU | Mismatch change |
|---|---:|---:|---:|
| `circle-easy` | 50 | 0.800000 | −5.737e−6 |
| `ellipse-easy` | 50 | 0.786667 | −7.950e−6 |
| `circle-radius-velocity-staged` | 200 | 0.895161 | −2.896e−6 |
| `mask-cell-easy` | 171 | 1.000000 | 0 |
| `circle-noisy` | 50 | 0.800000 | −6.062e−6 |
| `circle-limited-angle` | 50 | 0.738806 | +1.351e−8 |
| `circle-radius-velocity` | 226 | 0.011111 | −6.855e−6 |

The joint radius and velocity search still selected a poor reconstruction.
The staged search on the same data recovered a substantially better
geometry with 26 fewer runs. Agreement on the poor result illustrates
why a forward solver check alone cannot establish inverse accuracy.

As an additional check, native inversion of the Devito circle observation
kept the same winner and 50 runs. The mismatch became 0.40709456.
The result retained `observation_backend=devito` and `backend=native`.
A native blind ellipse run kept only the background velocity and no
saved fields in its public observation. The blind score and a two-round
active sensing run both passed strict validation.

## CPU equivalence and concurrency

The [CPU tests](../native/tests/test_cpu.cpp) compare each path with serial
C++ before comparing team sizes and schedules.

### Acceptance criteria set before running

For each of the traces, final plane and snapshot stack, require the
reference shape and finite values. With reference array $u$, difference
$e$, $N=n_t-2$ updates per shot and machine epsilon $\epsilon$, require

$$
\|e\|_2 \le B\|u\|_2,\qquad
\|e\|_\infty \le 2B\|u\|_\infty,\qquad
B=4\max(16,N)\epsilon .
$$

An all-zero reference must stay exactly zero. The two norms detect
distributed phase drift and local outliers respectively. A change in
the rounding of a few arithmetic operations per stable step can give
coherent phase differences proportional to $N\epsilon$. Allow four
times that scale and a 64-epsilon floor for forming coefficients,
injection and interpolation. Allow twice as much at a single peak.
These are regression budgets for the specified small tests. They
are tighter than the Devito comparison
because both CPU paths share the same material, pulse and stencils
for sparse points. They give no general forward error bound.

Within one executable the OpenMP runs must also match their one-worker
run **bit for bit**, including signed zeros. Each update depends only on
the preceding planes, with a fixed addition order for coincident source
loads. Partitioning rows therefore has no numerical reason to change
the result. Apply the same exact check to repeated calls after model
changes, disabled sampling and exceptions.

### Test design

Exercise both precisions, both spatial orders and all three boundaries.
Five-node dimensions expose stencils with only a narrow interior.
Odd lengths exercise vector tails, uneven partitions and workers with
no interior rows. Use unequal spacings, a clipped sponge, discontinuous
speeds, coincident sources and receivers, fractional coordinates,
endpoints, simultaneous and sequential shots, and both snapshot modes.
Compare the shortest legal shot and a 241-level run at 99% of each
order's conservative CFL limit. Each precision covers the following
seven cases for each combination of order and boundary.

| Grid | Levels | Shots | Saved fields |
|---|---:|---|---|
| 5 × 5 | 3 | Simultaneous | Yes |
| 5 × 23 | 27 | Sequential | Yes |
| 19 × 5 | 41 | Simultaneous | Yes |
| 32 × 32 | 60 | Sequential | No |
| 35 × 43 | 79 | Simultaneous | Yes |
| 67 × 65 | 31 | Simultaneous | No |
| 19 × 19 | 241 | Simultaneous | Yes |

Run with 1, 2 and 4 workers and include 6 on a narrow grid. Switch
between static and dynamic scheduling in the runtime control variable.
Only builds using `schedule(runtime)` follow that variable. Also call
two distinct solver instances from an enclosing OpenMP team with
only one active level allowed. No two callers share a mutable solver.
Repeated runs deliberately store the input velocity first in the
final plane and then in the trace buffer. This checks that the model
has been consumed before outputs are overwritten or resized.

To check numerical failures without violating CFL, take
$k=\sqrt{\mathrm{max}_{\rm finite}}/16$, spacing $6k$ on both axes,
speed 1.5, order two and a pulse peaking on the first step. With 128
coincident sources the injection alone reaches $128(1.5)^2/256=1.125$
times the largest finite field value. With 80 sources it reaches only
0.703125 of that value. The next homogeneous update at the centre
multiplies this by $2-4(1.5/6)^2=1.75$, exceeding the range before
the negligible second pulse. Both failures must escape as exceptions
on the caller thread. Reusing the same solver at speed 0.5 must recover.

### Results

GCC 13.3 Release on WSL 2 produced the following results. Counts are
per precision. Each OpenMP build compares both optimized serial and
one-worker OpenMP against the serial reference. It then compares the
multi-worker results bytewise against the one-worker result.

| Build | Comparisons per precision | Worst relative $L^2$ | Worst relative peak | Bitwise team checks |
|---|---:|---:|---:|---|
| Serial only | 42 | 0 | 0 | Unavailable mode rejected |
| OpenMP static | 84 | 0 | 0 | Passed |
| OpenMP runtime | 84 | 0 | 0 | Passed |

The OpenMP runtime formed teams of 1, 2, 4 and 6 in the test's
team-size probe. In the runtime build the two-worker calls used
dynamic scheduling with a one-row chunk. Four and six workers used
cyclic static scheduling with the same chunk. Both builds passed the
nested and repeated calls. In a further 35 × 43 replay, the test set
downward rounding on non-primary workers immediately before the solve.
Both builds preserved the caller's rounding mode and reproduced the
one-worker arrays bit for bit. OpenMP can replace pool threads between
regions, so this check exercises the available runtime's behaviour.
All builds rejected the invalid models and both overflows and
reproduced the healthy controls on reuse.

### Synchronization review

In [the CPU kernel](../native/src/cpu.cpp), a worker reads the
current plane and updates the previous plane at indices belonging
only to its assigned rows. No neighbour reads use that destination.
The loop barrier completes all stores and combines the integer error
flag before the primary thread injects, samples and saves. An explicit
barrier then publishes the updated field and shared stop decision.
Workers rotate private pointers in the same order. The next loop's
join prevents the primary thread from overwriting the stop flag
before every worker has read it. Errors propagate after the parallel
region. Invocations inside an active team use the optimized serial
path, avoiding another active team.

### Race detection limits

On this WSL 2 host, GCC 13.3 and libgomp did not yield a usable
ThreadSanitizer control. A four-worker static parallel loop wrote
$a_i=2i$ for $0\le i<256$ to distinct elements. After the parallel
region the main thread summed the array. Three ordinary runs returned
65,280. With `-O1 -g -fopenmp -fsanitize=thread` three runs failed
with an unexpected memory mapping. Adding `-fno-pie -no-pie` produced
one mapping error, one segmentation fault and one race report on the
read after the implicit join. These failures concern the control
program. They provide no evidence about races in the solver.
Bitwise repeatability can expose a race but cannot prove race freedom.

LLVM 18.1.3 with libomp and Archer supplied the missing OpenMP
synchronisation semantics. The disjoint control returned 65,280. A
deliberately conflicting write to the same element produced a TSan
data race report and exit status 66. With the detector active, both
static and runtime builds passed the full CPU test with no race report.
The instrumented application code is covered. The runtime itself and
other uninstrumented modules are excluded from this check.

For an instrumented check with Clang 18, ThreadSanitizer, libomp and
Archer, adjust the library location to match your installation.

```bash
set -e
mkdir -p build
export OMP_TOOL_LIBRARIES="$(clang++-18 -print-resource-dir)/../../libarcher.so"
test -f "$OMP_TOOL_LIBRARIES"
export TSAN_OPTIONS=ignore_noninstrumented_modules=1:halt_on_error=1
export ARCHER_OPTIONS=verbose=1 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=false
for mode in static runtime; do
  flags=()
  if [ "$mode" = runtime ]; then flags+=(-DWAVESLEUTH_RUNTIME_SCHEDULE); fi
  clang++-18 -std=c++20 -O1 -g -ffp-contract=off -fsanitize=thread -fopenmp \
    -I native/include "${flags[@]}" native/src/{material,acoustic,cpu}.cpp \
    native/tests/test_cpu.cpp -o "build/tsan-$mode"
  "build/tsan-$mode"
done
```

## CUDA equivalence

### Criteria fixed before running

Run the [mode suite](../native/tests/test_modes.cpp) and
[pulse suite](../native/tests/test_pulses.cpp) on both CUDA paths.
Supplying no argument still exercises the serial reference. Supplying
`cuda-baseline` or `cuda` selects a GPU path for the entire experiment.
An unavailable device returns 77 so CTest can report a skip.

Keep the mode criteria and
pulse criteria unchanged. This includes
three-level space, time and loss refinement, the manufactured load
in a heterogeneous medium, two propagation directions, 4,000 intervals
of free evolution, the damped energy budget, transmitted and reflected
arrival times, pressure polarity and sponge attenuation. These compare
to analytical or independently evaluated discrete predictions.

The [CUDA suite](../native/tests/test_cuda.cpp) also tests the highest
Dirichlet sine mode on 65 × 65 unit-spaced nodes at 99.9% of each
order's CFL limit. The sine product with mode indices (63, 63)
has eigenvalue $\lambda=8q(1+\alpha q)$, where
$q=\sin^2(63\pi/128)$ and $\alpha=0$ or $1/3$.
With unit speed, use the fully discrete pressure factor
$\cos(n\theta)$ with $\cos\theta=1-k^2\lambda/2$.
Through interval 400, require maximum absolute pressure error below
$10^{-10}$ in double precision or 0.005 in single precision. The
double limit follows the serial stability test. In single precision
the phase is sensitive to rounding near the repeated root. The scale
$8\times400\epsilon/|\sin\theta|$ is about 0.004. A speed making
the CFL number 101% of the limit must be rejected before stepping.

For complete shots use the [CPU regression budgets](verification.md)
on each of the receiver traces, final field and snapshot stack separately.
Given $B=4\max(16,n_t-2)\epsilon$, require relative Euclidean error at
most $B$ and maximum absolute discrepancy at most $2B$ times the
reference peak. A zero array must remain zero. Compare each CUDA
variant against serial C++ and, when enabled, OpenMP. Keep the same
budgets in the experiment allowing fused multiply-add. A fused
operation rounds once where a separate product and sum round twice.
These budgets allow a few rounding errors per step while exposing
incorrect indexing and timing. Repeating the same device computation
in one build must reproduce its arrays exactly.

### Coverage

The shot matrix uses two precisions, two orders and all three boundary
conditions with unequal spacings and nonuniform speeds. This gives
42 cases per CUDA variant and precision. OpenMP uses two workers.

| Grid | Levels | Acquisition | Saved planes |
|---|---:|---|---|
| 5 × 5 | 3 | Simultaneous | Yes |
| 5 × 35 | 29 | Sequential | Yes |
| 37 × 5 | 26 | Sequential | No |
| 31 × 33 | 46 | Simultaneous, dense | Yes |
| 32 × 64 | 71 | Sequential | Yes |
| 65 × 67 | 97 | Simultaneous | No |
| 32 × 64, decimal spacing | 71 | Sequential | Yes |

The dimensions span a minimal stencil, thin grids, partial blocks
along each axis and full blocks. Sparse coordinates include duplicate
sources and receivers, an exact upper corner, fractional points in
the sponge and a source touching a fixed wall. The dense case places
257 additional loads on the same four nodes and samples 263 receivers.
On this grid, change models, reject an invalid model, reuse output
buffers as velocity inputs and disable and restore sampling. Check the
bytes of every requested array on replay.

The near-limit test swaps the two starting planes through their borrowed
views and moves the stepper before propagation. The unstable model and
nonfinite load must leave the valid state intact. A finite initial field
at the numerical range limit must cause an overflow exception during
the update. Reset and check recovery from rest. The
[two shot overflow controls](verification.md)
separately exercise injection and propagation, with the only receiver
away from the offending node. Verify a subsequent healthy shot exactly.

For device debugging, `wavesleuth_test_cuda --quick` keeps the geometry,
boundary and precision matrix, limits the shots to five time levels
and shortens the near-CFL check to five intervals. Full CTest uses
the original lengths. Passing `cuda-baseline` or `cuda` instead runs
the full matrix for just that implementation.

#### Experimental launch checks

The `cuda-baseline` suite also exercises the benchmark launch controls.
These comparisons are separate from the 42 cases above. On the dense
31 × 33 grid, select a 32 × 8 shared-memory tile, a transposed mapping
and a fused source and receiver kernel in turn. Both dimensions leave
partial blocks. The fused kernel must make the source updates visible
to all readers and cover 263 receivers with 128 threads. For each launch,
compare traces, final fields and snapshots against the serial reference
with both precisions, both orders and all three boundaries.

A separate 65,537 × 5 test sets one x row per block and 32 lanes along z.
The grid caps the block-row count at 65,535. Blocks 0 and 1 must load
a second shared tile for rows 65,535 and 65,536. With zero exterior
values, unit speed and spacing, set $k=1/4$ and $f=6$. The first
source kick at node $(65\,535,2)$ has amplitude $k^2$. The receiver at
$(65\,536,2)$ must see zero in trace row 1, then $a_1 k^4$ in row 2,
where $a_1=1$ or $4/3$ is the nearest-neighbour coefficient.
Only propagation can reach the receiver. Check the full trace against
the CPU and require this sample to agree with the prediction within
eight machine epsilons relative, allowing for the fourth-order division.

### Results on the GPU

Both CUDA paths in strict and FMA builds passed the analytical tests
with the serial tolerances. Each pair below gives the measured order on successive grid or
time refinements, using relative $L^2$ error. The finest double-precision
spatial errors were 0.004214 and 0.00003418. Forward damping still
limited time accuracy to first order.

| Precision | Spatial order | FMA | Space | Time | Damped time |
|---|---:|---|---|---|---|
| FP64 | 2 | Both | 1.987, 1.997 | 1.908, 1.954 | 0.945, 0.973 |
| FP64 | 4 | Both | 3.903, 3.975 | 1.908, 1.954 | 0.947, 0.974 |
| FP32 | 2 | Both | 1.987, 1.997 | 1.908, 1.960 | 0.945, 0.976 |
| FP32 | 4 | Off | 3.903, 3.977 | 1.908, 1.951 | 0.947, 0.978 |
| FP32 | 4 | On | 3.903, 3.974 | 1.908, 1.951 | 0.947, 0.978 |

“Both” means the two runs round to the same displayed rates.
The table below gives the largest errors over the two orders. The
near-limit and 4,000-interval columns are maximum absolute pressure
errors against the discrete modes. Drift and loss defect are relative
to initial energy in the free and damped runs respectively.

| Precision | FMA | Near limit | 4,000 intervals | Energy drift | Loss defect |
|---|---|---:|---:|---:|---:|
| FP32 | Off | 1.58e−4 | 9.00e−6 | 3.54e−6 | 2.36e−7 |
| FP32 | On | 1.58e−4 | 9.21e−6 | 3.57e−6 | 3.68e−7 |
| FP64 | Off | 1.60e−13 | 1.46e−13 | 3.11e−15 | 1.33e−15 |
| FP64 | On | 1.61e−13 | 1.45e−13 | 3.00e−15 | 1.33e−15 |

Across both builds and directions, measured phase speeds differed from
the discrete symbol by at most 1.59e−8 in FP32 and 4.87e−14 in FP64.
The FP64 pulse checks gave a maximum arrival discrepancy of 0.0671
steps and a maximum relative waveform error of 0.00890. The measured
interface reflection and transmission factors were 0.20108 and 1.19995.
Both wall echoes reversed sign. At normal incidence the sponge returned
16.84% of the undamped late norm. Extending the layer changed the late
signal by 1.94% of that same norm, consistent with the
serial experiment.

#### Rounding in complete shots

For each CUDA path with `--fmad=false`, all 42 configurations per precision matched the
serial and OpenMP arrays with zero numerical discrepancy. Replays
were byte-identical in each build. With `--fmad=true`, the two CPU
comparisons gave the same maxima below. Each column takes its own
maximum over the 42 cases. The peak ratio uses the largest absolute
reference value within that case.

| Precision | Output | Relative $L^2$ | Peak ratio | Maximum absolute error |
|---|---|---:|---:|---:|
| FP32 | Traces | 3.56e−7 | 2.58e−7 | 1.86e−9 |
| FP32 | Final field | 7.98e−7 | 8.55e−7 | 5.09e−11 |
| FP32 | Snapshots | 5.62e−7 | 3.85e−7 | 5.82e−11 |
| FP64 | Traces | 6.27e−16 | 6.61e−16 | 3.47e−18 |
| FP64 | Final field | 2.71e−15 | 2.31e−15 | 1.12e−19 |
| FP64 | Snapshots | 1.07e−15 | 9.87e−16 | 1.49e−19 |

The first six grids used $h_x=1/32$, $h_z=3/64$ and $k=1/128$.
Enabling contraction initially changed the traces but gave at most
7.49e−31 relative $L^2$ change in the FP32 final fields and zero
in FP64. Multiplication by $1/h_x^2$ or $k^2$ scales the binary
exponent exactly while the result remains normal. This can hide the
rounding effect of fusing a product with a sum. To investigate, repeat
the 32 × 64 case with $h_x=0.031$, $h_z=0.047$ and $k=0.008$,
keeping node counts, velocity, fractional positions and acceptance
limits fixed. The six extra cases produced every maximum relative
error in the table. Each comparison uses identical physical inputs on
CPU and GPU. The experiment shows sensitivity to coefficient choice.
Several instructions can contribute to the differences.

The experimental tiled, transposed and fused launches and the tall-grid
case also passed against the serial reference in both builds. All four
controls gave zero discrepancy with contraction off. The guarded
build repeated these checks with poisoned allocations.

### Device memory checks

Run `bash tools/cuda_diagnostics.sh -DCMAKE_CUDA_ARCHITECTURES=89`
with the toolkit options in [build.md](build.md), then
`build/diagnostic/native/wavesleuth_test_cuda` for the long cases.
Guards add synchronisation, 8 KiB per allocation and copies. Keep them
disabled for timing.

The script builds Release with OpenMP and CUDA FMA contraction disabled,
runs `--quick`, then tests three deliberate faults in separate processes.
It requires both the expected status and message for each fault.

Both lengths passed for `cuda-baseline` and `cuda` in FP32 and FP64.
Each combination covered 42 forward cases against serial C++ as well
as near-CFL, overflow and recovery tests. No guard changed and no
unexpected nonfinite value reached the checked fields or traces.

| Injected fault | Observed result |
| --- | --- |
| Device store one byte before the payload | Prefix overwritten, exit 86 |
| Device store one byte after the payload | Suffix overwritten, exit 86 |
| Skip floating-point buffer clears | Nonfinite CUDA wavefield or acquisition on the first 5 × 5 case, exit 1 |

[The guard code](../native/src/cuda_guards.cuh) fills fresh payloads
with `0xff` bytes, a NaN for both floating formats. It checks every byte
of the 4096-byte prefix (`0xa5`) and suffix (`0x5a`) before freeing each
allocation. The two deliberate stores stay within those padded allocations.
Only a guarded build reads `WAVESLEUTH_CUDA_TEST_FAULT`.

The checks can miss reads outside a buffer, writes beyond the padding,
in-buffer indexing errors and overwritten bytes restored before teardown.
Poison detects missing initialisation only when it affects a checked
result. Reused storage may contain finite values. Additional synchronisation
can hide ordering errors. Race, barrier and shared-memory errors still
require separate investigation.

The four Compute Sanitizer tools (`memcheck`, `initcheck`, `racecheck`
and `synccheck`) all failed to initialise the WDDM debugger when run
on `wavesleuth_test_cuda --quick`. The test process can still print
successful comparisons in this case. None counts as a clean sanitizer
run. To repeat on a supported host with the tools on `PATH`, use

```bash
set -e
for tool in memcheck initcheck racecheck synccheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 1 \
        build/cuda/native/wavesleuth_test_cuda --quick
done
```


## Discrete Jacobian and gradient

### Independent matrix check

The [derivative tests](../tests/test_derivatives.py) differentiate a
second implementation of the forward map. The tiny reference uses a
dense Kronecker sum for space, tensor-product hats for sources and
receivers, and a separate complex-valued recurrence. Using the
[discrete model](numerics.md#derivatives-with-respect-to-squared-slowness)
with $D=M+k\,\mathrm{diag}(\eta)$, advance by

$$
D u^{n+1} = (M+D+k^2L)u^n-Mu^{n-1}+D a_n.
$$

Here $a_n$ is the deposited kick proportional to $1/m$. Use the
tridiagonal matrix $B$ with diagonal 2 and off-diagonals −1 for each
axis. At fourth order replace $B$ by $B+B^2/12$ before multiplying by
$-1/h^2$. A Dirichlet wall uses only the free interior. For zero
extension, add one to each endpoint diagonal of $B^2$ before scaling.
This restores the stencil paths that would leave the grid and return.
Sponge damping varies spatially on the zero-extended domain.

Every operation in this reference is analytic near the positive model.
With $\epsilon=10^{-24}$ take each column from

$$
J_{:,i} = \operatorname{Im}F(m+\mathrm{i}\epsilon e_i)/\epsilon
          + O(\epsilon^2).
$$

The imaginary channel carries the perturbation without subtracting two
nearly equal real traces. This calculation uses neither a tangent nor
an adjoint solve. Compare the full matrix against every native basis
action, then compare its literal transpose and $J^TW^2 r$ against the
native reverse action and weighted gradient. A dot product alone could
miss a shared error in the two matrix-free implementations.

The grid has 6 × 7 nodes with spacings 0.15 and 0.1875, heterogeneous
speed, 37 trace rows, four sources and five receivers. Some points
coincide, one load straddles the wall and another sits on a corner.
Order two sums sources into one gather and order four records four
gathers independently. The matrix has 42 columns and 185 or 740 rows.
Check both field precisions with zero extension, a two-cell sponge and
fixed walls. Require relative errors below 5e−5 in FP32 and 1e−12 in
FP64, using Euclidean norms for vectors and the Frobenius norm for
matrices. Also require exact equality between traces generated from
velocity and its stored squared slowness by the serial solver.

A three-row survey isolates the only kick. A colocated receiver on a
free grid node must give derivative $-k^2 q_1/m^2$ even at a damped source. Both
endpoint residuals have zero derivative. Other tests sum single-shot
gradients, project onto a random set of free model entries and check
the transpose identity and centred differences in three directions.

The largest relative errors across the six serial cases per precision
were as follows. The columns can attain their maxima on different
problems.

| Field | Predicted traces | Entire Jacobian | Transpose action | Weighted loss | Weighted gradient |
|---|---:|---:|---:|---:|---:|
| FP32 | 7.60e−7 | 5.06e−7 | 5.76e−7 | 6.88e−7 | 1.86e−6 |
| FP64 | 1.72e−15 | 2.09e−15 | 4.10e−15 | 7.23e−16 | 6.74e−15 |

### Linearisation, dot products and Taylor tests

The [perturbation experiment](../benchmarks/inversion/verify_derivatives.py)
uses a separate 17 × 21 grid, a smooth variable speed, three shots, five
receivers, fourth-order differences and a three-cell sponge. Generate
observations in a second medium with the original velocity solver.
Mute one channel and apply amplitude weights of 0.5 and 1.5 to others.
The model directions are $v=m\cos(\pi X)\cos(\pi Z)$ in normalised
coordinates and $v=m\,\xi$ with independent uniform $\xi$ on $[-1,1]$.
A separate random Gaussian trace seed $w$ tests the unweighted Jacobian.

Define $a=\langle Jv,w\rangle$ and $b=\langle v,J^Tw\rangle$. Check
$|a-b|/\max(|a|,|b|)$ below 5e−5 in FP32 and 1e−11 in FP64. Measure

$$
L(h)=\|F(m+hv)-F(m)-hJv\|_2,\qquad
R(h)=|\Phi_W(m+hv)-\Phi_W(m)-h\langle\nabla\Phi_W,v\rangle|.
$$

Evaluate the two forward terms separately in field precision and the
misfit and checks in double precision. For $h=2^{-p}$ with $p=5,6,7,8$,
require every adjacent $\log_2(e(h)/e(h/2))$ between 1.8 and 2.2
for both errors. Independently form centred differences of $F$ and
$\Phi_W$ and compare with the tangent and gradient pairing. Each must
reach relative error below 2e−3 in FP32 or 3e−8 in FP64 somewhere in
the sweep. These checks separate quadratic convergence on a chosen
interval from the best derivative approximation across step sizes.

| Field and direction | Dot error | Orders of $L$ | Orders of $R$ | Best centred $Jv$ error ($p$) | Best centred slope error ($p$) |
|---|---:|---:|---:|---:|---:|
| FP32 smooth | 2.30e−7 | 1.988–1.994 | 1.916–1.988 | 8.42e−5 (9) | 2.53e−6 (9) |
| FP32 random | 1.59e−6 | 1.998–2.002 | 1.993–2.000 | 1.08e−4 (8) | 1.67e−5 (10) |
| FP64 smooth | 2.61e−15 | 1.988–1.997 | 1.916–1.980 | 1.16e−10 (18) | 4.25e−11 (20) |
| FP64 random | 3.86e−15 | 2.001–2.002 | 1.993–1.997 | 2.03e−10 (18) | 9.48e−11 (24) |

For example, the smooth FP64 $R$ fell from 6.35e−10 through 1.68e−10
and 4.33e−11 to 1.10e−11 over three halvings. The
[serial sweep](../benchmarks/results/inversion/derivatives.csv) also
shows where smaller steps fail. At $p=2$ the smooth centred tangent
error was 0.247 in both precisions. Truncation dominates there.
Rounding errors in subtracting the two traces can grow as $1/h$ in
the difference quotient. In FP32 the same tangent error climbed from
8.42e−5 at $p=9$ to 0.172 at $p=20$. By $p=26$ every updated input
rounded back to the original model. This occurred by $p=55$ in FP64.
The centred differences then vanished, giving unit relative errors.
Both raw remainders still shrank linearly with $h$ because only the
subtracted first-order term remained. Small absolute remainders alone
can therefore give misleading evidence of a correct gradient.

### Repeating the checks

The same dense matrices also check individual tangent, transpose and
weighted gradient actions with a random active region on each accelerated
backend. OpenMP uses up to two simultaneous shots with each of the four
storage strategies. CUDA uses full storage. All 50 tests passed in the
combined build. The two-worker OpenMP and strict CUDA sweeps each
reproduced all 100 serial rows exactly apart from the execution label.
This agreement is specific to these inputs and builds.

The [native storage tests](../native/tests/test_adjoint.cpp) cover
short records, partial final blocks, automatic checkpoint selection and
workspace limits. The [storage experiment](performance.md#reverse-mode-storage)
also compares complete weighted gradients with serial full history at
larger sizes. An exact fit with weights of $10^{200}$ checks that the
seed applies $W$ twice to the residual. Forming $W^2$ first can overflow
even when the residual and the correct gradient are zero.

With the [native extension](build.md#native-python-openmp-and-cuda)
on `PYTHONPATH`, reproduce the matrix checks and perturbation sweeps.
Omit any backends that were not built.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE OMP_NUM_THREADS=2
python -m pytest tests/test_derivatives.py -q -s
mkdir -p runs/benchmarks
for mode in native openmp cuda; do
  python -m benchmarks.inversion.verify_derivatives --execution "$mode" > "runs/benchmarks/derivatives-$mode.csv"
done
```

## Krylov convergence and rounding

The [native checks](../native/tests/test_krylov.cpp) solve the SPD
system with rows $(4,1),(1,3)$ and right hand side $(1,2)$.
CG and Jacobi PCG both recover $(1,7)/11$ in two steps in both
precisions. Zero loads, absolute and relative thresholds, zero and one
step budgets, invalid curvature and a negative inverse preconditioner
exercise all early exits except stagnation. The [Python tests](../tests/test_krylov.py)
also check random shifted Gram matrices against a double LAPACK solve,
monotone energy decrease and the first five search directions'
$A$-orthogonality. The dense interface saves directions and iterates
only on request. Wave solves use the [same solver](../native/src/krylov.cpp)
with a callable for each operator and scalar convergence history.

**Why check the residual again?** With rows $(6,1),(1,1)$ and load
$(1,2)$, asking FP32 for relative tolerance $10^{-13}$ produced a
recursive residual below target after four updates. Reapplying the
operator triggered a restart. At update six the recursive norm reached
zero, yet $x$ no longer changed and $\|b-Ax\|_2$ was $2.67\times10^{-7}$.
The solver reported stagnation. The [derivation and stopping rule](numerics.md#conjugate-gradients)
explain the distinction.

### Effect of the spectrum

The [experiment](../benchmarks/inversion/krylov.py) rotates geometric
spectra by one seeded orthogonal matrix on 64 unknowns. A fourth case
scales both sides of a mild SPD matrix by a diagonal ranging from 1
to 100. Every solver sees the same rounded matrix and right hand side
for its precision. Limit both iterative methods to 500 steps with zero
absolute tolerance and a relative threshold of $10^{-10}$ in FP64 or
$2\times10^{-5}$ in FP32. The [results](../benchmarks/results/inversion/krylov.csv)
distinguish the recursive norm, the native check in field precision and
an external FP64 residual. All three are relative to $\|b\|_2$.
Solution error is relative to an FP64 direct solve of the stored system.

| System | FP64 CG steps | FP64 Jacobi steps | FP32 CG steps | FP32 Jacobi steps | FP64 CG solution error |
|---|---:|---:|---:|---:|---:|
| Rotated, $\kappa=10$ | 33 | 33 | 17 | 17 | 9.79e−11 |
| Rotated, $\kappa=10^3$ | 141 | 137 | 123 | 118 | 7.01e−12 |
| Rotated, $\kappa=10^5$ | 359 | 366 | 500 (limit) | 500 (limit) | 7.97e−12 |
| Scaled | 217 | 20 | 278 | 11 | 4.79e−13 |

The [sampled history](../benchmarks/results/inversion/krylov-history.csv)
measures drift $\|r_k-(b-Ax_k)\|_2/\|b\|_2$ and the largest absolute
$A$-cosine between the current direction and any earlier one. For CG
at $\kappa=10^5$, by step 16 this cosine reached 0.512 in FP32 versus
$5.78\times10^{-9}$ in FP64. By step 64 it reached 0.772 even in
FP64. Loss of conjugacy explains why the exact 64-step guarantee fails.
The FP32 Jacobi run ended with recursive relative norm 0.00154,
external norm 0.00346 and drift 0.00257. SciPy CG also exhausted both
FP32 budgets on that system. At $\kappa=10^3$, both native FP32 runs
restarted once. SciPy reported convergence with Jacobi but the external
residual was $2.76\times10^{-5}$, above the requested tolerance.

For the scaled FP64 system, diagonal preconditioning reduced the
spectral condition number from 12,272 to 2.97 and the median native
time from 439 to 48 µs. For the last rotated FP64 system it left
$\kappa$ above 90,000 and increased iterations. Native and SciPy CG
took 776 and 4,010 µs there without preconditioning, while NumPy's
direct solve took 23 µs. These timings cover Python calls with the
matrix already supplied. Native calls include symmetry checks and
the final residual. SciPy's Jacobi calls include constructing a
diagonal sparse matrix. Count SciPy iterations in a separate callback
run. Neither timing includes diagnostic iterate capture. A direct solve
is attractive on these tiny dense problems. Forming a dense wave
Jacobian would incur a separate cost absent from this comparison.

### CPU reductions

The [inner products](../benchmarks/results/inversion/dot.csv) use fixed
blocks of 4,096 entries, SIMD within blocks, static OpenMP scheduling
and an ordered sum of block totals. The number of workers is bounded
by the number of blocks. For 4,093 FP64 entries both native limits
use one thread and take about 3.3 µs versus 0.97 µs for NumPy. For
4,194,307 FP64 entries the useful input rates were 20.3 GB/s with
one native worker, 31.5 with four and 24.6 with single-thread NumPy.
Count both input arrays once per call. This includes Python and
synchronisation costs and does not measure physical memory traffic.
FP32 inputs have different accumulation precision. Against a double
BLAS dot, absolute errors divided by the product of input norms stayed
below $2.1\times10^{-17}$ for the native double accumulator and
$3.7\times10^{-9}$ for NumPy's single precision call.

Use the [OpenMP Release build](build.md#native-python-openmp-and-cuda)
on the [measurement host](performance.md#measurement-host-and-calibration).
Timings report five samples after one warm-up. For the reductions each
sample averages the number of calls recorded in the CSV. SciPy is
needed only for the benchmark.

```bash
python -m pip install -c benchmarks/constraints.txt scipy==1.18.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_DYNAMIC=false
export OMP_PLACES=threads OMP_PROC_BIND=spread GOMP_SPINCOUNT=1000
unset OMP_WAIT_POLICY OMP_THREAD_LIMIT
python -m pytest -q tests/test_krylov.py
python benchmarks/inversion/krylov.py --out-dir runs/benchmarks/krylov
```

## Conditioning of a measured change

The [independent matrix check](../tests/test_derivatives.py) combines
a complex-step acoustic Jacobian, tensor-product differences, harmonic
face weights and an irregular Boolean mask. Build all difference rows
before restricting columns so fixed neighbours still contribute. Compare
[normal products](numerics.md#regularised-imaging-of-a-change) with
$B^T(Bv)$ and fitted increments with an FP64 rectangular least-squares
solve. Check the predicted change and recompute the normal residual
from this separate design. For serial, OpenMP and CUDA with plain CG,
Jacobi and SSOR, require relative product and solution errors below
$10^{-12}$ and $2\times10^{-9}$ in FP64, or $10^{-5}$ and
$2\times10^{-4}$ in FP32. All fixed entries must be exactly zero.
Across all three backends the largest product and solution errors
were $1.65\times10^{-16}$ and $5.37\times10^{-12}$ in FP64,
and $5.37\times10^{-8}$ and $8.82\times10^{-7}$ in FP32.

The [conditioning experiment](../benchmarks/inversion/conditioning.py)
asks a different question. Build the 49 tangent columns for the central
7 × 7 cells of a 13 × 13 model. Use two shots and five receivers,
a nonlinear change from a uniform background and Gaussian noise with
norm 1% of the clean change. For spacing $h$ set
$\mu=\rho\|JP\|_2^2$ and $\lambda=0.2\mu h^2$. In FP64 compare the
matrix-free solve with a direct solve of the assembled Gram matrix,
an SVD least-squares reference on the augmented design $B$ and SciPy
LSQR on that same rectangular matrix.

| Survey | $\rho$ | $\kappa_2(B)$ | CG steps | CG discrepancy from SVD | CG model error |
|---|---:|---:|---:|---:|---:|
| Surrounding | $10^{-2}$ | 7.52 | 40 | 4.49e−11 | 0.133 |
| Surrounding | $10^{-8}$ | 2,359 | 196 | 3.67e−9 | 0.945 |
| Centre line | $10^{-2}$ | 9.39 | 30 | 7.41e−12 | 0.658 |
| Centre line | $10^{-14}$ | 9.33e6 | 34 | 4.04e−6 | 0.655 |
| Centre line | $10^{-17}$ | 2.95e8 | 34 | 3.66e−3 | 0.655 |

Both errors use relative Euclidean norms in squared slowness. The
first compares to the reference increment and the second to truth.
The [full sweep](../benchmarks/results/inversion/conditioning.csv)
shows rank 49 for the surrounding Jacobian. On the centre line, pairs
of reflected cells have identical responses. The 21 antisymmetric
directions are invisible, leaving rank 28. Even a well-conditioned
regularised system cannot locate the change on the correct side.

At $\rho=10^{-14}$ on the line, the measured Gram condition number
was $8.71\times10^{13}$ and explicitly solving it gave relative
discrepancy 0.00177. At $10^{-17}$ that solve reported a singular
matrix. CG still reached a relative normal residual of
$2.19\times10^{-15}$. CG and LSQR agreed to the displayed accuracy
against the SVD in both cases. The reference is itself sensitive to
rounding on these weakly penalised modes. CG uses a relative normal
residual threshold of $10^{-11}$, while LSQR uses `atol=btol=1e-12`
with its own stopping tests. LSQR reduced some discrepancies on the
surrounding array but did not materially improve physical recovery.
Keep it as a diagnostic comparator here. The experiment does not
establish equal computational cost or rule out LSQR for other spectra.

## Checking model smoothing independently

The [finite-volume tests](../tests/test_diffusion.py) check the
[flux balance](numerics.md#finite-volume-regularisation) without
using acoustic data. With two cells of width 2 and diffusivities 1
and 4, the field $(2,0)$ produces $(0.8,-0.8)$ under $L$ and
$(14/9,4/9)$ after an implicit step of length 1. A zero diffusivity
disconnects adjacent cells. An independently weighted incidence matrix
checks general grids, including one-cell dimensions. Compare explicit
sparse rows, matrix-free products and direct solves, and check symmetry,
mean preservation, constant states and contraction.

Check reciprocal scales with two unit cells, $\tau D=1$ and an
antisymmetric load. The implicit eigenvalue is 3. Computing the raw
flux before multiplying by $\tau$ originally gave a spurious zero
residual for $D=10^{-34}$ and load amplitude $10^{-13}$ in FP32.
In FP64, $D=10^{306}$ and amplitude 1,000 overflowed the raw flux.
Scaling the shared face first gives the expected solution on CPU and
GPU in both cases. The two SSOR sweeps use the same ordering.

For unit diffusivity and zero exterior flux on the unit interval,
sample $u(x)=\cos(\pi x)$ at cell centres. The relative spatial errors
$\|Lu-\pi^2u\|/\|u\|$ were 0.05624, 0.01408, 0.003523 and 0.000881
with 12, 24, 48 and 96 cells. For 96 cells the exact semi-discrete
decay is $\exp[-t(2n\sin(\pi/(2n)))^2]$. At $t=0.1$ the errors
relative to the initial norm were 0.02158, 0.01106, 0.005600 and
0.002818 in 8, 16, 32 and 64 steps. The tests require spatial order
$2\pm0.005$ and temporal order $1\pm0.08$.

Run these checks with the [native extension](build.md#native-python-openmp-and-cuda).
Only the conditioning driver uses SciPy.

```bash
python -m pytest -s tests/test_derivatives.py tests/test_diffusion.py
python -m pip install -c benchmarks/constraints.txt scipy
OPENBLAS_NUM_THREADS=1 python -m benchmarks.inversion.conditioning
```

## What does one reconstructed value measure?

Fix a model contrast $f$ **before seeing the monitor data**. Examples
include the mean change over a patch and the difference between two
depths. Write $P$ for extension by zero outside the inversion region,
$A=JP$, $W$ for the symmetric data weight after missing samples and
nuisance fitting, and $R$ for the regularisation Hessian on free cells.
For a converged [linearised solve](numerics.md#regularised-imaging-of-a-change)
the fitted increment is $\hat x=H^{-1}A^TWd$, where
$H=A^TWA+R$. The matrix-free [resolution calculation](../src/wavesleuth_devito/monitoring/resolution.py)
uses one normal solve and two wave actions per contrast.

$$
Hz=P^Tf,\qquad q=W A z,\qquad k=J^T q.
$$

By symmetry $f^TP\hat x=q^Td$. For noiseless linear data from a true
increment $u$, the expected fitted value is $k^Tu$. The row $k$ is
an averaging kernel. Its negative lobes can subtract distant changes
and even fixed cells can influence the answer. Compare $k^Tu$ to
$f^Tu$ to measure bias. With spatial smoothing, interchanging the
target and the input perturbation can give different results because
$H^{-1}A^TWA$ need not be symmetric.

For independent sample noise of standard deviation $\sigma$ in the
**difference**, a temporal filter $T$ and additional independent
unit-variance disturbances with trace signatures $b_i$, the conditional
sampling variance is

$$
\operatorname{Var}(q^Td)=\sigma^2\|T^Tq\|^2+\sum_i(b_i^Tq)^2.
$$

This uses $W$ twice when propagating white noise. Replacing $W^2$ by
$W$ would fail for partial attenuation. A posterior variance would
need an additional probability model for the physical increment.
In particular, with no measurements both $k$ and the sampling
variance vanish even though the physical change is unknown.
These formulas exclude uncertainty in the reference, sensor mask,
fitted basis, tuning and model choice. Early stopping is generally
nonlinear in the data, so the diagnostic rejects unconverged solves.

The [small checks](../tests/test_resolution.py) assemble all 42
Jacobian columns from centred differences of nonlinear simulations,
form a dense inverse on 20 free cells, and construct the noise
covariance before removing missing samples. This verifies $q$, $k$,
partial attenuation and the propagated standard error independently
of the matrix-free products. In a separate test 256 complete noisy
inversions must agree with $q^Td$ within $2\times10^{-11}$ and
their sample standard deviation must be within 15% of prediction.
For joint inversion use `prepare(pair, "joint").options()` as keyword
arguments to `resolution` and its pilot-adjusted `data` for `estimate`.

### Crosswell resolution

![Signed averaging kernels at the midpoint](../benchmarks/results/monitoring/resolution.png)

The [experiment](../benchmarks/monitoring/resolution.py) fixes the
nominal crosswell model and a missing receiver at depth 16 m. Exclude
the first and last two samples. Use the clean nominal baseline $b$
to define two global nuisance signatures, $b$ and its negative centred
time difference in sample units. This controlled problem isolates the
effect of fitting **one common clock and gain**. The operational
shot-specific correction also has to estimate its basis from noisy
data. Here $W$ removes a fraction $a$ of the orthogonal projection
onto the two signatures, with $a=1$ for full removal.

At each cell convert a squared-slowness increment to a first-order
speed loss in m/s by multiplying by $500c_0^3$ with $c_0$ in m/ms.
The panels show weights on true speed losses for a single estimate
at $(24,20)$ m. Dashed lines locate the wells. Use
$\lambda=0.2$ in the first two panels and 2 in the third, always
with $\mu=0.1\lambda$. The [kernel statistics](../benchmarks/results/monitoring/resolution.csv)
weight squared distances from the midpoint by squared response in
the active region. In the middle panel the RMS extents are 5.05 m
across the wells and 3.41 m in depth. A change confined to the
midpoint contributes only 2.71% of its amplitude to this estimate.
These widths include distant side lobes and are specific to this
design and regularisation.

To probe directionality, give the active grid a speed loss proportional
to a cosine, peaking at the midpoint and with wavelength 12 m. Project
the recovered field onto the same cosine and divide by its squared
norm. At $\lambda=0.2$ with nuisance removal the fitted fraction was
0.922 for variation in depth and 0.089 for variation along the
interwell axis. Before projection, the response norm per unit input
norm was already 2.80 times larger for the depth pattern. Projection
retained 99.8% of its trace norm but just 24.1% for the interwell
pattern. Alternating signs at adjacent horizontal nodes gave a fitted
fraction below 0.001. The source and receiver geometry and the removal
of arrival-time information both limit what can be learned.

### Sampling error and physical bias

The [repeat study](../benchmarks/results/monitoring/resolution-repeats.csv)
uses 512 independent Gaussian noise realisations, paired across
estimators. Each epoch has pointwise noise SD 1.5% of the baseline RMS,
filtered by $(1,2,1)/\sqrt6$. Add linear gain and delay signatures with
independent Gaussian coefficients of SD 1% and 0.1 samples. Compute
each estimate with $q^Td$. For the first stress trial also reconstruct
the entire field for each setting, requiring agreement to $10^{-4}$
m/s absolute plus $10^{-5}$ relative tolerance.

| $\lambda$ | Removal $a$ | Predicted SD (m/s) | Matched SD (m/s) | Stress SD (m/s) | Mean under linear data (m/s) |
|---:|---:|---:|---:|---:|---:|
| 0.2 | 0 | 7.57 | 7.70 | 13.21 | 49.21 |
| 0.2 | 0.9 | 2.04 | 2.08 | 2.73 | 48.95 |
| 0.2 | 1 | 1.23 | 1.22 | 2.69 | 48.72 |
| 0.02 | 1 | 3.63 | 3.71 | 6.79 | 57.55 |
| 2 | 1 | 0.44 | 0.43 | 1.12 | 33.55 |

The last column is the predicted mean for a prescribed Gaussian plume
with peak speed loss 75 m/s at the midpoint. At $\lambda=0.2$, $a=1$,
intervals of the form $q^Td\pm1.96\,\mathrm{SD}$ covered the expected
estimate in 486 of 512 trials and the true peak in **none**. The same
noise gives 486 of 512 covers of zero for an unchanged medium. These
intervals describe repeatability around a blurred estimate. For the
stress column the [recorder](../src/wavesleuth_devito/monitoring/observations.py)
instead repeats full nonlinear measurements on the fine grid with
unresolved structure, displaced instruments, altered source bandwidth,
shot variability and timing and amplitude drift. Use `repeat_settings`
with random trace loss disabled to keep the mask fixed. All five
conditional predictions underestimated the actual spread there.

Why did weaker smoothing improve the linear mean yet leave a similar
estimate on nonlinear data? In the [amplitude sweep](../benchmarks/results/monitoring/resolution-bias.csv)
hold geometry and background fixed and change only the plume strength.
At $\lambda=0.02$ the gap between tangent and nonlinear estimates grew
from 0.18 to 0.72, 2.94 and 12.22 m/s as the peak doubled from 9.375
to 75 m/s. At the largest amplitude both $\lambda=0.02$ and 0.2
returned about 45.35 m/s. Amplifying linearisation error cancelled the
benefit of reducing smoothing. The weaker penalty also increased
sensitivity to fixed cells. A 10 m/s loss around the upper source,
restricted to $x\le9$ m, induced a spurious midpoint loss of 0.40 m/s
at $\lambda=0.02$ versus 0.15 at 0.2.

Reproduce with the [native extension](build.md#native-python-openmp-and-cuda).

```bash
python -m pytest -q tests/test_resolution.py
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python -m benchmarks.monitoring.resolution
```

## Testing the inverse crime

How much does reconstruction benefit when synthetic acquisition
shares assumptions with the inverse model? In the [generation controls](../benchmarks/monitoring/identifiability.py)
hold the inversion fixed at 1 m, with the smooth reference, no
drift correction and the [same regularisation](inversion.md#clock-errors-and-identifiability).
Place a dipping plume at $(22,20)$ m with peak speed loss 75 m/s.
All surveys use nonlinear propagation. The most favourable control
shares the solver, grid, background and acquisition geometry, but
the inversion still linearises the wave equation.

Write $d$ for a monitor-minus-baseline record, $d_0$ for the
favourable control and $v$ for the prescribed speed increment on
the coarse grid. Form $u=(c_0+v)^{-2}-c_0^{-2}$. The three columns
below are relative Euclidean norms, $\|d-d_0\|/\|d_0\|$,
$\|d-Ju\|/\|d\|$ and $\|\hat v-v\|/\|v\|$. The first two use the
whole record, while the fit uses the common interior time window.

| Change to acquisition | Difference mismatch | Tangent error | Speed error |
|---|---:|---:|---:|
| None, C++ FP64 | 0 | 0.0635 | 0.388 |
| Independent Devito FP32 | 0.000072 | 0.0635 | 0.388 |
| C++ with 0.5 m cells | 0.0833 | 0.0916 | 0.385 |
| Devito with 0.5 m cells | 0.0833 | 0.0916 | 0.385 |
| Unresolved background | 0.0658 | 0.120 | 0.440 |
| Moved instruments and changed pulse | 0.290 | 0.332 | 0.457 |
| Devito, 0.5 m, structure and acquisition errors | 0.305 | 0.352 | 0.472 |

The [results](../benchmarks/results/monitoring/generation.csv)
include baseline mismatch, peak estimates and solver residuals.
Scale the point impulse by inverse cell area on both grids. In the
moved cases use one matched draw (seed 219) with depth SDs of 3 cm
for sources and 4 cm for receivers and relative frequency SD 0.2%.
There is no added recording noise. Refinement changed the data
substantially yet slightly improved the speed error in this example.
Even in the favourable control the recovered peak was only 46.9 m/s.
Agreement between implementations cannot remove blur or linearisation
bias. Both implementations share the same simplified acoustic physics.

## Calibrating change detection

### A survey-level test

For a possible speed loss $g_k$ use the masked tangent signature
$h_k=J(2g_k/c_0^3)$ with $g_k$ restricted to the public interwell
region. Search 42 circular Gaussians with centres every 4 m from
12 to 36 m across the wells and 10 to 30 m down. For baseline $b$,
difference $d$ and the [shot timing and gain projection](numerics.md#separating-acquisition-errors-from-material-changes)
$W$, use the one-sided statistic

$$
S=\max_k\frac{h_k^TWd}{\sqrt{h_k^TWh_k}\,\mathrm{RMS}(b)}.
$$

The numerator is the improvement direction for a positive amplitude
and the denominator accounts for observable template length and
common instrument scale. Use only centres of complete five-sample
windows away from the padded endpoints. The basis itself depends on
the noisy baseline. Calibrate the **maximum over the entire search**
on synthetic unchanged pairs, avoiding a Gaussian assumption for $S$.

The [experiment](../benchmarks/monitoring/detection.py) separates
random streams by stage, case and repeat. Development uses root 84219
and stream 0. It compares widths 2 and 4 m and four nuisance treatments
on 80 unchanged pairs and 40 each at 12 and 25 m/s, a quarter broad.
The [development AUC](../benchmarks/results/monitoring/development.csv)
favoured a 2 m standard deviation and projection per shot (0.9955
versus 0.9895 for joint fitting). Freeze those choices. The pilot
can help with imaging but plays no role in the selected scan.

Use root 61583, stream 1 for [499 separate unchanged pairs](../benchmarks/results/monitoring/unchanged.csv)
and streams 2–17 for evaluation. Each pair has new baseline and
repeat errors on one fixed heterogeneous earth. Compute

$$
p=\frac{1+\#\{i:S_i\ge S\}}{n+1}.
$$

Under exchangeability with the calibration scores, the test rank
is uniform without ties and conservative with ties. The 5% rejection
rate bound is marginal over calibration and test draws. It does not
guarantee that every saved calibration has conditional size 5%.
Call $p\le0.05$ detected, $0.05<p\le0.20$ inconclusive and larger
values no detection. A silent reference shot, less than 70% usable
coverage overall or less than 50% on any shot forces an inconclusive
outcome. Absence of detection cannot establish stability of the medium.

### Sensitivity under nominal repeatability

The [4,550 evaluation records](../benchmarks/results/monitoring/evaluation.csv)
include unchanged pairs, 11 plume amplitudes, two broad changes
and a displacement challenge. Draw centres uniformly in
$[15,33]\times[13,27]$ m. The dipping Gaussian has horizontal
and depth scales of 4 and 2.32 m, or 15 and 9 m for a broad
change. Peak means the continuous amplitude parameter. The
[operating curve](../benchmarks/results/monitoring/operating.csv)
counts abstentions in the denominator. Intervals for proportions
are pointwise 95% Wilson intervals conditional on the saved calibration.

| Peak loss (m/s) | Detected | Inconclusive | Detection rate (95% interval) | Detected within 5 m, all trials |
|---:|---:|---:|---:|---:|
| 0 | 25/800 | 128 | 3.1% (2.1–4.6%) | — |
| 4 | 58/250 | 85 | 23.2% (18.4–28.8%) | 16.4% |
| 6 | 135/250 | 74 | 54.0% (47.8–60.1%) | 48.4% |
| 8 | 210/250 | 28 | 84.0% (78.9–88.0%) | 80.0% |
| 10 | 245/250 | 5 | 98.0% (95.4–99.1%) | 96.0% |

The first tested peak reaching 80% empirical power was **8 m/s**.
The median distance from the winning scan centre to the true centre
among its 210 detections was 1.84 m (95% percentile interval 1.65–2.10 m,
2,000 bootstrap samples). This excludes missed changes. A simultaneous
Hoeffding bound across all 11 plume amplitudes subtracts
$\sqrt{\log(2\cdot11/0.05)/(2\cdot250)}=0.1103$ from each fraction.
The first tested peak clearing 80% with this margin was **10 m/s**.
Neither result yields a continuous detection threshold. Broad changes
gave 163/200 detections at 5 m/s and 200/200 at 15 m/s. A large
integrated response can survive severe fractional information loss.

### What breaks when the instruments move?

Apply the same nominal rule with [larger displacement errors](inversion.md#what-enters-the-estimate).
It detected 199/200 plumes at 20 m/s but also **390/400 unchanged
pairs**. In a [paired replay](../benchmarks/results/monitoring/repeatability.csv)
vary one error scale at a time with identical random draws. The
matched nominal control gave 17 false alarms. Increasing only the
source depth SD gave 368, only the receiver depth SD gave 333 and
only the frequency SD gave 23. The increase from source displacement was 87.75
percentage points (95% paired bootstrap interval 84.5–91.0 points,
10,000 resamples). Timing and gain projection leaves changes in the
relative arrivals along different paths.

After this failure, retain the same scan and add a second
[unchanged calibration](../benchmarks/results/monitoring/displaced.csv)
of 499 displaced repeats on stream 60. The public `monitor` uses
the larger of the two ranks. If the nominal test detects a change
and the second test disagrees, abstain. Under either calibrated
population rejection requires rejection by its valid test. This
does not cover arbitrary intermediate conditions or other geology.

![Pointwise Wilson intervals and detection rates under the two rules](../benchmarks/results/monitoring/operating.png)

Use [fresh trials](../benchmarks/results/monitoring/robustness.csv)
for this revised rule, with stream numbers 1000, 2000 or 3000 plus
the peak in m/s. The panels above use different horizontal scales.

| Peak (m/s) | Nominal instruments, detected | Displaced instruments, detected | Displaced, inconclusive |
|---:|---:|---:|---:|
| 0 | 0/400 | 22/400 | 368 |
| 10 | 0/160 | 8/160 | 148 |
| 20 | 0/160 | 22/160 | 137 |
| 40 | 153/160 | 131/160 | 29 |
| 60 | 160/160 | 157/160 | 3 |

With displaced instruments the nominal test alone again gave
390/400 false alarms. Requiring agreement reduced the rate to 5.5%
(3.7–8.2%). Under nominal conditions the upper interval endpoint
for 0/400 was 0.95%, but **all** nominal 20 m/s changes became
inconclusive. At 40 m/s both fractions first exceeded 80% on this
grid. The displaced interval still spans 75.2–87.1%. Independent
Devito acquisition under nominal conditions yielded 0/100 false
alarms and 100/100 detections at 80 m/s. These checks vary the
numerics and measurements on one synthetic earth.

All tests here concern a single visit. For seven planned visits
`history.csv` also gives $\min(1,7p)$, a Bonferroni adjustment
valid even with a shared baseline **if** each visit's rank is valid.
The [demo](inversion.md#reading-the-seven-repeat-surveys) deliberately
changes error distributions and coverage, so those values illustrate
the calculation without establishing sequence-wide error control.

Run these commands in order with the [native extension and Devito](build.md#native-python-openmp-and-cuda).
They recreate the acquisition controls, drift comparisons, calibration,
[paired displacement study](../benchmarks/monitoring/repeatability.py)
and [revised evaluation](../benchmarks/monitoring/robustness.py)
in `runs/benchmarks/monitoring`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -m benchmarks.monitoring.identifiability
python -m benchmarks.monitoring.detection
python -m benchmarks.monitoring.repeatability
python -m benchmarks.monitoring.robustness
```

## Distributed solver checks

Run `ctest --test-dir build/mpi -R '^mpi_' -V` after the
[MPI build](build.md#distributed-execution). The
[shot tests](../native/tests/test_shots.cpp) use three sources,
four receivers and 42 samples on a heterogeneous 12 × 13 grid.
They check a centred derivative of the traces and weighted loss
to relative tolerance $10^{-7}$, the global dot identity and
normal symmetry to $10^{-11}$, and the final increment and
predicted data against the serial solution to $10^{-7}$.

Across 1, 2, 3 and 5 ranks, including split communicators and
three preconditioning choices, each CPU build checked 45 fits.
The largest relative difference in the increment was
$1.18\times10^{-12}$ or less with Open MPI 5.0.11 and zero with
MPICH 4.3.2 and OpenMP. Both used GCC 13.3 on one node.
The fits took 17–23 updates with relative true residual below
$5.34\times10^{-10}$. The larger [scaling problems](performance.md#distributed-scaling)
use a looser stopping criterion and show larger differences.

The [spatial comparisons](numerics.md#spatial-domain-decomposition)
include seven ranks, so some partitions are narrower than a halo
or empty. Both CPU MPI implementations passed. The combined
CUDA build also passed a two-rank full-history shot solve with
one RTX 4070 Laptop GPU and one CPU rank. All MPI transfers used
host buffers. Multi-node and multi-GPU execution remain untested.

## Rare false alarms

Can tighter significance levels control false alarms when source
placement is slightly less repeatable than expected? The smallest
possible rank with 499 unchanged pairs is $1/500=0.002$. Testing at
0.1% would miss every change. The [MPI experiment](../benchmarks/monitoring/rare_events.py)
keeps the [nominal scan](#a-survey-level-test) fixed and calibrates
it on 19,999 new unchanged pairs. This is a study of the nominal test
alone. The `monitor` command continues to require agreement under
both instrument regimes at 5%.

Use separate streams 4001–4005 under root 61583. The
[score archive](../benchmarks/results/monitoring/rare-scores.npz)
stores one row per pair in `data`. Its columns are the scan maximum
and a binary flag for sufficient data. Calibration includes every
score. A vetoed evaluation pair counts as a missed detection if a
plume is present and stays in the denominator in every case.

| Start row (zero-based) | Pairs | Environment | Source depth SD |
|---:|---:|---|---:|
| 0 | 19,999 | Unchanged, calibration | 2.2 cm |
| 19,999 | 20,000 | Unchanged, evaluation | 2.2 cm |
| 39,999 | 4,000 | Unchanged, evaluation | 3.3 cm |
| 43,999 | 4,000 | Dipping plume, 10 m/s | 2.2 cm |
| 47,999 | 4,000 | Dipping plume, 15 m/s | 2.2 cm |

Only the source placement distribution changes in the third row.
The recorder uses the same fine heterogeneous medium, noise model,
independent baseline per pair and random centre distribution as the
[earlier evaluation](#sensitivity-under-nominal-repeatability).
These are synthetic per-visit tests on one earth.

### How much does calibration size matter?

For $n$ calibration scores and level $\alpha$, set
$k=\lfloor(n+1)\alpha\rfloor$. Reject only for scores strictly above
the $k$-th largest calibration score. If $k=0$ rejection is impossible.
For independent continuous null scores, applying their survival
function gives independent uniform variables. The conditional
false-alarm probability before the coverage veto is the $k$-th
smallest such variable. Its distribution over fresh calibrations
is $\mathrm{Beta}(k,n+1-k)$, with mean $q=k/(n+1)$ and standard
deviation $\sqrt{q(1-q)/(n+2)}$. At the 1% level, increasing $n$
from 499 to 19,999 reduces this standard deviation from 0.445 to
0.070 percentage points. At 0.1% the larger catalogue provides
20 tail ranks, with standard deviation 0.022 percentage points.
These calculations require exchangeability with a continuous,
independently sampled null and cannot account for systematic
instrument mismatch.

To check the predicted spread, split the first 19,960 calibration
scores into [40 disjoint catalogues](../benchmarks/results/monitoring/rare-calibration.csv)
of length 499. Apply each to the same 20,000 nominal evaluation pairs.
At the 1% level the resulting false-alarm rates ranged from 0.15% to
1.85% with sample standard deviation 0.455 percentage points. These
rates share the same finite evaluation sample. They illustrate the
effect of drawing a different calibration for a fixed evaluation set.

### A small positioning error in the tail

![Rates at three significance levels with pointwise Wilson intervals](../benchmarks/results/monitoring/rare-events.png)

At the 0.1% level, [the larger calibration](../benchmarks/results/monitoring/rare-events.csv)
gave 20 false alarms in 20,000 nominal repeats (0.10%, 95% Wilson
interval 0.065–0.154%). Increasing the source depth SD by just
1.1 cm gave 88 false alarms in 4,000 unchanged repeats (2.20%,
1.79–2.70%). With the same threshold the observed false-alarm rate
increased by a factor of 22. Shot-level gain and timing correction
leaves changes in *relative* arrivals between receivers. Better
tail estimation cannot compensate for the wrong positioning model.
Intervals condition on the saved calibration and include no allowance
for choosing among the levels after looking at the results.

Tightening the level from 5% to 0.1% reduced detection of 10 m/s
plumes from 3,853 to 2,871 out of 4,000 (71.8%, 70.4–73.1% at
the stricter level). For 15 m/s plumes the stricter rule detected
3,953/4,000 (98.8%, 98.4–99.1%). The left panel uses a logarithmic
axis. The right panel focuses on the upper part of the probability
scale. Four calibration pairs and one nominal evaluation pair failed
the data quality check. All other evaluation pairs passed.

### Compute budget and restart

On a Core Ultra 9 185H under WSL2, three rounds repeated the same
first 1,000 pairs with one, four and eight MPICH ranks. Each rank
used one guest core. Rotate the starting rank count between rounds
and start each job with an empty output directory. The [timings and
score digests](../benchmarks/results/monitoring/rare-timings.csv)
include building 42 tangent signatures once per active process,
simulation, scanning, collection and batch output. They exclude
process startup, imports and final summary production.

| Ranks | Median | Range | Speedup |
|---:|---:|---:|---:|
| 1 | 22.350 s | 22.018–22.569 s | 1.00× |
| 4 | 7.572 s | 6.526–7.993 s | 2.95× |
| 8 | 6.263 s | 4.952–6.858 s | 3.57× |

All nine jobs reproduced the first 1,000 rows of the saved archive.
Two independent launches of the complete 51,999-pair experiment on
eight ranks took 297.113 and 280.936 s and produced identical scores.
At the matched one-rank rate of 44.7 pairs/s, 281 s would cover
about 12,600 pairs, fewer than the calibration set alone. This
estimate assumes similar cost across cohorts. Longer jobs amortise
signature construction, and other activity on the shared host varied.
The speedups use only the matched runs.

Each worker records and processes complete surveys locally. Collecting
two FP64 values per trial gives 831,984 bytes across all batches,
including rank zero's own results. Gathering both waveform arrays
would require 10.5 GiB before masks and pilots. Rank zero writes one
compressed archive per 500 pairs by atomic rename. On restart it
checks the experiment and native module fingerprint, batch range,
archive integrity, dimensions and values, then broadcasts the decision
to skip or recompute the batch. A three-rank restart
with block scheduling reused the first 500, repaired a truncated
second batch and recovered the same scores.

With the [MPI and Python modules](build.md#distributed-execution) on the import path,
run from a checkout. Use a fresh output directory for timing. To
resume, rerun the same command on a compatible build with the same
batch size and output path. The rank count and schedule can change.
Use `--limit 1000` for the pilot and the matched timings. The launcher
option `-bind-to core` here is specific to MPICH.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
mpiexec -n 8 -bind-to core python -m benchmarks.monitoring.rare_events
```

To reproduce the two statistical tables and figure from the retained
scores with the base Python dependencies, use a single process.

```bash
python -m benchmarks.monitoring.rare_events \
  --scores benchmarks/results/monitoring/rare-scores.npz
```
