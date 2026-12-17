# Acceptance criteria set before comparing implementations

The independent tests must pass first. Use both orders with exact pressure
release walls to isolate stencil error, the dense load to test the PDE, and
a pulse on the zero-exterior and sponge grids to measure arrival and return.
A short, nearly Nyquist mode should remain bounded just below each CFL
limit. A time step at or above the conservative limit must fail before a
shot. The symbol predicts exponential growth above the actual modal limit.
Use float64 for convergence estimates and long-run energy diagnostics.
Check the individual bilinear weights and impulse scaling within 100 units
of machine epsilon at the relevant scale, ample for the small number of
operations. Require deterministic repeated shots and storage-mode parity.

## Matching the application reference

The [derived scheme](method.md) treats a dense source as part of the PDE.
The existing [v1 convention](../phase0/numerics.md) instead adds a kick
$k^2 q_n w/m$ **after** the damped step. For the same nominal grid load
this scales its response by $1+k\eta/m$ in a sponge. The shot solver
follows this convention without an area factor. In a variable medium
each corner uses its own $m$. The reference samples the new $u^{n+1}$
into row $n$ for $1\le n\le n_t-2$, with zero outer rows. Test this
offset explicitly. Use zero extension for v1 and reserve odd reflection
for wall experiments. Compare only supported orders 2 and 4 and interior
sources. An upper endpoint in the native solver must be finite and must
deposit exactly on the endpoint. The old nonfinite upper-edge case is a
documented reference failure, unsuitable as numerical truth.

For clean, nonzero float32 traces, final fields and saved-frame stacks,
require relative Euclidean error at most **0.0005** for each array and
maximum absolute discrepancy at most **0.001 times its reference peak**.
Use the [Phase 0 independent check](../../tools/check_forward_contract.py)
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
error. Preserve the original seven-case Devito regression separately.
