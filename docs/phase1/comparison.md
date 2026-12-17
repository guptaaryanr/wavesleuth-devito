# Comparison with Devito

The independent [mode](modes.md), [pulse](pulses.md) and
[acquisition](../../native/tests/test_acoustic.cpp) tests ran before the
backend comparison. The [acceptance criteria](criteria.md) specify the
error budgets. The [full results](comparison.json) include absolute
norms, peak errors, the underflow diagnostic and reconstruction changes.

## Discrete contract

The [derivation](method.md) puts dense forcing $s$ in the undivided
equation. The [v1 operator](../phase0/numerics.md) adds sparse loads after
the damped update. Both shot solvers implement the following convention.

* The acceleration is centred, with a forward velocity in the damping
  term. The lossless time order measured 1.91–1.95. With the forward
  damping term it fell to 0.945–0.974 in the float64 manufactured test.
* The sparse increment at each corner is $k^2 w q_n/m$ using that corner's
  squared slowness and bilinear weight. This is a grid load. A physical
  delta source would require area normalisation. In a sponge the increment
  is larger by $1+k\eta/m$ than the same load inside the damped equation.
  The exact impulse test uses four distinct weights in a lossy region.
* Start at rest with two zero planes. Clean trace rows $1$ through $n_t-2$
  interpolate the new field **after** injection. Row $n$ has label $nk$
  and field time $(n+1)k$. The first and last trace rows remain zero.
  Snapshots follow field time. Noise is a separate application operation.
* Both implementations update edge nodes, using exterior zeros for
  interior sources. The quadratic sponge acts inside the model. The
  native pressure-release wall is an additional experimental closure.

## Forward errors

The first three numeric columns give native float32 errors relative to
Devito float32 using $\|a-b\|_2/\|b\|_2$ over each entire array. The
last three use the [independent dense float64 model](../../tools/check_forward_contract.py)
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

### Where the differences arise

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
solvers, although the [runtime effect](benchmark.md) is large. Use a
fresh process for performance comparisons.

The [v1 limit probes](../phase0/numerics.md) remain separate. An exact
upper-edge source produced 152 nonfinite samples in Devito here. Native
uses the last legal cell with fraction one, with tests for exact endpoints
and a domain length of 1.1 that rounds up in float32. At CFL 0.84 the
Devito order-six probe reached a peak of 1.60e13, compared with 2.45e−4
for order four. The native solver rejects unsupported spatial orders.

## Inversion results

Replaying Devito reproduced the [seven-case baseline](../phase0/baseline.json)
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

## Reproduce

Use the [Python build](README.md#python-and-the-playground) with both
solvers. Run the independent C++ checks first and use Bash from the
repository root. Each invocation starts a fresh Python process. The comparison script also
works without `--native-results` for just the six forward experiments.

```bash
set -e
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=runs/phase1-replay
for backend in devito native; do
  wavesleuth-devito challenge-suite --backend "$backend" --quiet --out-dir "$out/$backend"
  wavesleuth-devito challenge-suite --backend "$backend" --quiet --out-dir "$out/$backend-extra" \
    --challenges circle-noisy,circle-limited-angle,circle-radius-velocity
  python tools/phase0_baseline.py "$out/$backend" --extra "$out/$backend-extra" > "$out/$backend.json"
done
wavesleuth-devito validate --strict \
  "$out"/native/{circle-easy,ellipse-easy,circle-radius-velocity-staged,mask-cell-easy} \
  "$out"/native-extra/{circle-noisy,circle-limited-angle,circle-radius-velocity}
python tools/phase1_compare.py --native-results "$out/native.json" > "$out/comparison.json"
wavesleuth-devito challenge ellipse-easy --backend native --blind --quiet --out-dir "$out/blind"
wavesleuth-devito score-challenge "$out/blind"
wavesleuth-devito active-demo --backend native --strategy uncertainty --rounds 2 --quiet --out-dir "$out/active"
wavesleuth-devito validate --strict "$out"/{blind,active}
diff -u docs/phase0/baseline.json "$out/devito.json"
```

The last diff tests exact repeatability in the recorded environment.
Different compilers, underflow settings and package versions can change
low bits. Use the [comparison script](../../tools/phase1_compare.py) to
check array errors, then inspect winning models and physical scores.
