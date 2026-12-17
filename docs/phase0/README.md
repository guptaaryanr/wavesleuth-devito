# Phase 0 · WaveSleuth v1 baseline and architecture decision

Measured on 17 December 2026 at `d4d293e7f36872071a391159595b833ab7ead3d0`,
package and schema 1.0.0. The application, solver and scoring rules are
unchanged. The new probes live outside the package.

**Decision.** Keep Devito as the reference. Put the first optional native
implementation behind a reusable, multi-shot forward call. On the small
circle, engine construction took 61% of the observation and inversion
time, with only 6% in the dense stencil. On a warmed 512² forward run,
the stencil took 97.8%. A backend must address both call overhead and
numerical throughput. Measure time to a reconstruction at matched quality,
including acquisition, setup and transfers.

| Evidence | What it establishes |
|---|---|
| [Forward contract](numerics.md) | Equation, discrete update, source and receiver indexing, precision, storage, independent reference and failure probes |
| [Reconstruction walkthrough](reconstruction.md) | World to score, candidate order, cache semantics, objectives and failure cases |
| [CPU profile](performance.md) and [samples](profile.json) | Hardware limits, cold and warm costs, memory use and scaling |
| [CUDA check](cuda.md) | Isolated compiler setup and a verified kernel with host/device transfers |
| [Numerical results](baseline.json) | Full-precision winners, trace hashes, norms, costs and scores |

## Reproduced results

The first four rows match the [release references](../V1_RELEASE_NOTES.md)
to their published precision. The last three are additional named challenges.
All use the unchanged default settings. IoU measures area overlap on the
fine grid. Runs count inversion models including background. Shots count
actual sequential propagations including truth acquisition.

| Challenge | IoU | Best mismatch | Game score | Scored | Runs | Shots |
|---|---:|---:|---:|---:|---:|---:|
| `circle-easy` | 0.800000 | 0.407072 | 71.962 | 50 | 50 | 153 |
| `ellipse-easy` | 0.786667 | 0.526984 | 70.632 | 50 | 50 | 153 |
| `circle-radius-velocity-staged` | 0.895161 | 0.263873 | 69.627 | 220 | 200 | 603 |
| `mask-cell-easy` | 1.000000 | 0 | 82.570 | 170 | 171 | 516 |
| `circle-noisy` | 0.800000 | 0.687430 | 71.962 | 50 | 50 | 153 |
| `circle-limited-angle` | 0.738806 | 0.013567 | 66.959 | 50 | 50 | 102 |
| `circle-radius-velocity` | 0.011111 | 1.192745 | −23.463 | 225 | 226 | 681 |

The staged and joint searches saw identical observations. Staging recovered
a much better circle for fewer solves but overestimated velocity by 0.21.
The mask result depends on a known cell budget, a matching grid and
amplitude-sensitive traces. All targets use the same discrete model to
generate and fit data. This establishes a synthetic regression baseline.
It leaves model error and real measurement accuracy open.

Holding the easy circle and search settings fixed, the five acquisition
presets gave the following trade-off. The first pass selects where to
refine. Mismatches across acquisitions have different denominators.
Compare geometry and cost directly.

| Preset | Sources × receivers | Shots including truth | IoU | Game score |
|---|---:|---:|---:|---:|
| single | 1 × 6 | 51 | 0.112 | 3.221 |
| top-only | 2 × 7 | 102 | 0.739 | 66.959 |
| left-right | 3 × 6 | 153 | 0.800 | 72.562 |
| crossfire | 3 × 10 | 153 | 0.800 | 71.962 |
| ring | 4 × 12 | 204 | 0.800 | 70.912 |

## Reproduce

Use the repository root and Bash. The [constraints](constraints.txt) record
the tested CPython 3.12.3 Linux environment, including Devito 4.8.23,
NumPy 2.4.3 and Matplotlib 3.11.1. They apply only to this replay. The host
also needs a C compiler. A fresh non-editable wheel installation was checked
separately from the existing editable environment.

```bash
env_dir="$(mktemp -d)"
python3.12 -m venv "$env_dir/venv"
source "$env_dir/venv/bin/activate"
python -m pip install -c docs/phase0/constraints.txt ".[devito,test]"
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tools/release_gate.py --with-devito
python tools/check_forward_contract.py --probe-limits

out=runs/phase0
wavesleuth-devito challenge-suite --out-dir "$out/suite" --quiet
wavesleuth-devito validate --strict "$out"/suite/{circle-easy,ellipse-easy,circle-radius-velocity-staged,mask-cell-easy}
wavesleuth-devito challenge-suite --out-dir "$out/extra" --quiet \
  --challenges circle-noisy,circle-limited-angle,circle-radius-velocity
python tools/phase0_baseline.py "$out/suite" --extra "$out/extra" > "$out/baseline.json"
diff -u docs/phase0/baseline.json "$out/baseline.json"
```

[The baseline check](../../tools/phase0_baseline.py) verifies the input
model, coordinates, time vector, finite nonzero data, shape, candidate
consistency, counts, rescoring and rounded canonical IoUs. It hashes
little-endian float32 trace bytes in C order, excluding paths, timestamps
and ZIP metadata. The diff tests exact local repeatability. A different
compiler, CPU or Devito version can change low bits. Investigate differences
with the independent forward check and compare the winning models and
physical errors before accepting any new baseline. The optional limit
probes deliberately demonstrate two v1 failures.

To replay the wider audit and acquisition comparison, continue with

```bash
WAVESLEUTH_AUDIT_ROOT="$out/audit" bash collect_wavesleuth_v1_audit.sh
(cd "$out/audit" && sha256sum --check --quiet checksums.sha256)
wavesleuth-devito compare-acquisition "$out/suite/circle-easy/worlds/circle-easy.json" \
  --presets single,crossfire,ring,top-only,left-right --refine-levels 1 \
  --out-dir "$out/acquisition" --quiet
```

The collector continues after failures. Inspect `audit_summary.json` for
failed commands, release validation, both blind checks and the active trace
rows. Keep the audit private. It includes answer keys, local paths and Git
state. The [profile](performance.md) and [CUDA probe](cuda.md) have separate
commands. No CUDA installation is needed for the CPU results.

## What the checks cover

- The [release gate](../../tools/release_gate.py) passed, including all
  119 tests in 34 files, dependency checks, a tiny sequential simulation
  and wheel smoke. The wheel smoke uses system packages and skips dependency
  installation. The fresh install above independently reproduced all seven
  result records. The [CI matrix](../../.github/workflows/ci.yml) tests
  Python 3.10–3.12 without Devito. Only 3.12 was exercised here.
- The full audit recorded 65 commands, zero failures, valid release outputs
  and matching checksums. The canonical replay matched every NPZ array
  and candidate record. The demo's saved-field traces matched the rolling
  circle. All ten default world families gave finite, nonzero crossfire
  observations in a separate forward sweep.
- [Blind ellipse](../../src/wavesleuth_devito/blind.py) reproduced the
  open traces and winner. It replaced the public centre with (0.5, 0.5)
  and velocity with 1.5 everywhere, emptied saved fields and retained
  known axes, angle and velocity hints. The secret file hash matched.
  Only the designated public files are shareable. For blind masks,
  cell search scores the public placeholder before the challenge scores
  against the secret. Use the latter.
- [Active acquisition](../../src/wavesleuth_devito/active.py) re-simulates
  cumulative sequential shots, changing the noise seed each round. All 12
  saved arrays across four demos were shaped (round, 340, 12) for rounds
  1–3. Final circle IoUs were 0.550 (uncertainty), 0.424 (spread) and
  0.599 (opposite-best). Ellipse uncertainty reached 0.787. Re-inverting
  the first saved observation fails because the engine produces (340, 12)
  while the file was promoted to (1, 340, 12) after inversion.
- The existing Devito pytest checks shape. Staged and ellipse tests mock
  the forward call. Other tests cover geometry, models, scoring, noise,
  I/O, CLI, redaction, reporting and version compatibility. Some check
  source strings. Strict challenge validation primarily checks references
  and blind hashes. It cannot establish trace accuracy or detect the
  [edge-source and high-order stability failures](numerics.md).
  The largest observed relative trace error against the independent
  discrete model was 2.23 × 10⁻⁵ in the tested cases. Continuum convergence,
  boundary reflection, adjoints and field data remain unvalidated.

## Architecture selected for later implementation

Keep the Python playground installable without native tools. Use one
optional C++20 library built with CMake, with a thin Python binding at
`ForwardTraceEngine`. Make the numerical unit of work **one velocity
model and its complete shot set**. Keep the time loop and sparse sampling
inside the backend. This removes a Python crossing per shot and allows
one model update to serve the entire acquisition.

| Action | Scope and reason |
|---|---|
| Retain | Keep world generation, geometry, CLI, schema, blind split, deterministic noise, scores, search baselines and accessible plots. Preserve the existing Devito operator and the separate float64 check for cross-validation. |
| Refactor | Separate immutable grid, timing and acquisition inputs from mutable work buffers. Normalize trace rank internally and adapt at the v1 boundary. Separate observation metadata from truth. Share the candidate evaluator across searches and expose both logical budgets and actual solves. |
| Replace incrementally | Replace repeated field preparation, full result copies and per-shot dispatch on the optional fast path. Bound trace cache memory. Use a verified raster identity within a fixed experiment if reuse justifies hashing. Preserve the original counting rules for v1 comparisons. |
| Extend | Start with a scalar CPU implementation of the derived update. Compare traces, fields and winners before adding SIMD and OpenMP, then native CUDA. Extend validation with order-specific stability, boundary cases, convergence, adjoint dot products and gradient checks as those capabilities appear. |

Use contiguous float32 (x, z) inputs with z fastest and explicit shapes,
strides and ownership at the binding. Borrow input arrays during the call.
One workspace owns its aligned rolling planes, coefficients, precomputed
bilinear weights and trace storage. Give each concurrent worker its own
mutable state. Return independent (shot, time, receiver) data and request
saved fields explicitly. Preserve the legacy sample offset and exactly
define the upper-edge policy before changing it. Keep float64 objective
reductions and stable candidate order.

For large grids, keep fields and acquisition geometry resident on the GPU,
send one velocity update per trial and copy back traces or requested
diagnostics. Measure transfers and end-to-end latency before choosing a
backend. Use a matrix-free stencil for this regular grid. Assembled sparse
operators, finite volumes and MPI need separate evidence of benefit.
The GPU smoke check establishes feasibility only. No native wave solver
or speedup is claimed in Phase 0.

Keep [challenge.py](../../src/wavesleuth_devito/challenge.py) authoritative.
The CLI uses [examples.py](../../src/wavesleuth_devito/examples.py) for
the demo and [experiments.py](../../src/wavesleuth_devito/experiments.py)
for acquisition comparisons. Their overlapping older helpers and active
metadata wrappers are future consolidation candidates. Reuse rendered
assets where equivalent and keep performance measurements separate from
the versioned game score.
