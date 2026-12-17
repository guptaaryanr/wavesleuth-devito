# Pulse travel times, reflection and absorption

These are independent checks of the complete serial forward call in
[test_pulses.cpp](../../native/tests/test_pulses.cpp). They use the
[discrete time convention](method.md) and an analytical solution for
the *continuous* wave equation. They require only C++.

## What arrives at a receiver?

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

## Geometry and wall position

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

## Acceptance criteria set before execution

- In each gate of half-width 0.15 s about the predicted crossing,
  require arrival error below half a time step and relative waveform
  $L^2$ error below 2.5% in the uniform medium or 4.5% at the interface.
  Compare signed pressures with the absolute analytical normalization.
  Report the phase difference of the gated Fourier coefficients at $f$.
  No sample shift or rescaling is allowed.
- At 25.6 nodes per dominant wavelength and 102.4 samples per period,
  the [dispersion symbol](method.md) gives an axial phase-speed error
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

## Measurements

Reproduce the checks from the repository root with a C++20 compiler.

```bash
cmake -S . -B build/phase1-pulses -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/phase1-pulses --target wavesleuth_pulses
ctest --test-dir build/phase1-pulses -R '^wavesleuth_pulses$' -V
```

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
