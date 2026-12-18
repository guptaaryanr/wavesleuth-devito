# Artifact reference

[Package metadata](../src/wavesleuth_devito/metadata.py) supplies the version
and artifact schema. Run `wavesleuth-devito validate --strict PATH ...`
on individual worlds, NPZ files, reconstructions or challenge and active
directories. Strict validation warns on manifest version differences. Strict checks
also require a manifest for blind runs. Keep relative paths anchored at
the working directory used to generate the run. WaveSleuth 2.0 keeps
the 1.0.0 artifact schema. The package version records which code
created a file and can change independently of its schema.

## World and observation

A world JSON describes the endpoint-inclusive grid and extents, medium
and anomaly, source and receiver coordinates, and simulation settings.
The [loader](../src/wavesleuth_devito/io.py) reads compressed NPZ files
without pickle. Spatial arrays use x then z, with contiguous z.
Observation files store floating-point arrays as float32.

| NPZ member | Meaning |
|---|---|
| `world_json`, `shot_mode`, `backend` | Embedded world, simultaneous or sequential acquisition, solver identity |
| `receiver_traces`, `time` | (time, receiver) for a single gather or (shot, time, receiver) for several, and a 1D time axis |
| `source_coordinates`, `receiver_coordinates` | (point, 2) in physical x, z units |
| `velocity_model` | (nx, nz), background only in blind public files |
| `final_wavefield`, `snapshots` | Last gather only, (nx, nz) and (frame, nx, nz), empty when absent |

Simultaneous sources share one gather. Sequential active rounds retain
the shot axis even with one source. Inversion accepts both single-gather
layouts. See [time indexing and noise](numerics.md).

## Field reconstruction NPZ

[`invert-field`](inversion.md#continuous-field-reconstruction) writes a
separate, pickle-free archive. Its `survey_json` contains the geometry
and numerical settings of a `ForwardConfig`. This archive omits the
source world's anomaly description, truth arrays and saved wavefields.
It includes both `backend` and `observation_backend`.

| NPZ member | Meaning |
|---|---|
| `initial_mass`, `mass`, `velocity` | Initial and fitted squared slowness and final speed, float64 grids ordered (x, z) |
| `active` | Boolean grid, true where updates are allowed |
| `observed`, `predicted` | Observation and FP64 final prediction, both (gather, time, receiver) |
| `loss`, `steps` | Initial and accepted half squared residual norms, and step caps accepted after backtracking |
| `iterations`, `trials`, `stop` | Update limit, number of line search predictions and termination reason |
| `min_speed`, `max_speed`, `max_step` | Speed box and initial relative perturbation cap |
| `threads`, `storage`, `interval`, `memory_bytes` | Requested execution options |

Validation checks the speed box, fixed cells, field consistency, trace
shapes, monotone decrease and the final unit-weight loss. Strict validation
also checks the current field schema, provenance, execution settings and
FP64 array types. Neither check requires a new simulation or ground truth.

## Change reconstruction NPZ

[`invert-change`](inversion.md#recover-a-change-between-surveys) writes
one FP64 fit per aligned survey pair. The file contains the difference
and the linearisation point. It omits the individual observations,
source-world anomaly descriptions and wavefields.

| NPZ member | Meaning |
|---|---|
| `method`, `survey_json` | `invert-change` and the common trace-only `ForwardConfig` |
| `backend`, `baseline_backend`, `monitor_backend` | Solver and input provenance, with `unknown` allowed on imported data |
| `background_speed`, `active` | Scalar reference speed and Boolean free-cell mask |
| `delta_mass` | Signed squared-slowness increment on the (x, z) grid, zero on fixed cells |
| `delta_data`, `predicted` | Monitor minus baseline traces and fitted $J\delta m$, both (gather, time, receiver) |
| `smoothness`, `magnitude`, `preconditioner` | $\lambda$, $\mu$ and `none`, `jacobi` or `ssor` |
| `max_iterations`, `rtol`, `atol` | Update budget and normal-equation tolerances |
| `residuals`, `true_residual` | Initial and subsequent recursive normal residual norms, then a separately checked final norm |
| `status`, `applications`, `restarts` | Termination reason, normal operator calls including checks, and residual replacements |
| `stats_json` | Counts, timings and workspace use for wave actions and preconditioning |
| `threads`, `storage`, `interval`, `memory_bytes` | Execution and wave storage controls |

Validation checks dimensions, fixed cells, finite values, controls and
consistency of the stopping reason with the reported norms and budget.
Strict checks also cover provenance, schema and work counters. A valid
`iteration_limit` result can still have a large residual. Validation
does not repeat propagation or guarantee positive final squared slowness.

## Crosswell records and decisions

`monitor` accepts a pickle-free NPZ on the
[fixed survey](inversion.md#what-enters-the-estimate). Arrays use
the same source order, receiver order, time origin and point-load
normalisation as the simulator. There is no resampling, unit
detection or independent normalisation of each visit.

| Member | Shape | Meaning |
|---|---|---|
| `baseline`, `monitor` | (4, 261, 13) | Floating-point reference and repeat amplitudes, indexed by shot, time and receiver |
| `observed` | (4, 261, 13) | Boolean, true where **both** observations are available and finite |
| `pilot` (optional) | (4, 2) | Independent instrument readings per shot, delay in 0.1 ms sample units (positive means later) and fractional gain |

The [writer](../src/wavesleuth_devito/monitoring/observations.py)
zeros masked samples. The estimator ignores those entries and does
not read epoch labels, true positions, anomaly parameters or fields.
`coverage` is the raw fraction present. The decision uses a stricter
check on complete windows.

`--calibration` names a directory with `unchanged.csv` and
`displaced.csv`. Each file has header `repeat,score`, consecutive
indices from zero and at least 19 finite scores. To recalibrate,
use the [frozen scanner](../src/wavesleuth_devito/monitoring/detection.py)
`Scanner(Imager(), WIDTH)` and record `scanner.scan(pair, CORRECTION).score`
once per independent known-unchanged pair under each instrument
regime. Keep evaluation pairs separate. A new geometry or source
convention requires revisiting the forward model and calibration.

The [decision JSON](../src/wavesleuth_devito/monitoring/workflow.py)
contains the backend, project metadata and each calibration count
and SHA-256 digest of the ordered scores as little-endian FP64.
`decision` gives the outcome, reason, scan maximum, `nominal_p` and
conservative `p_value`. Only detections include a location in metres
$(x,z)$. Failed coverage or silent shots give null scores, ranks
and image. Otherwise `image` reports iterations, relative normal
residual, fitted offsets in pilot units and `speed_loss_m_s` on
the (49, 41) grid. Positive values mean slower propagation. Values
outside the active region are zero. With a pilot the image uses
`joint`, otherwise `project`. Images are diagnostics even when the
outcome is inconclusive.

`validate --strict` checks the pair and report structure, rank and
decision consistency, solve diagnostics and calibration identity
format. It cannot establish that a pair came from the calibrated
population or that a report belongs to a particular pair. Replaying
the [command](../README.md#monitor-a-changing-reservoir) recomputes
the estimate. The demo's `history.csv` and `history.png` also use
truth for evaluation and must stay out of estimation.

## Reconstruction JSON

`backend` identifies the predictor and `observation_backend` identifies
the source of the observations. Loading an observation leaves solver
selection to the caller. Aggregates can report `mixed`. Missing provenance
reads as `unknown`. The options are `devito`, `native`, `optimized`,
`openmp`, `cuda-baseline` and `cuda`.

The reconstruction contains objective settings, search levels, candidates
or selected cells, best parameters, misfit, and uncertainty and physical
diagnostics where available. The last mismatch map need not include the
global winner. For [native circle searches](inversion.md), `workload`
records requested limits, capacity, workers, workspace bytes, submissions,
timings and transfer bytes. `requested` counts submissions before budget
truncation. `evaluated` includes `cache_hits`. `unique` counts new keys and
`simulations` counts their independent gathers. `candidate_grid.forward_runs`
includes any separate background solve.

## Challenge directories and sharing

* `challenge_manifest.json` lists the public inputs, difficulty and blind
  status. **Only distribute the files listed in `shareable_public_files`.**
  Keep `secret/`, scoring output and the rest of the directory private.
* Public blind worlds set `blind` and `answer_hidden`, include
  `blind_schema_version` and describe redactions in `blind_public_metadata`.
  Shape hints can remain visible. Public observations omit saved fields.
  The [redaction code](../src/wavesleuth_devito/blind.py) stores separate
  SHA-256 hashes for file bytes and compact sorted-key JSON. The legacy
  `secret_world_sha256` denotes the file digest when a file exists.
* `challenge_summary.json` separates `physical_score` (also `score`) from
  `challenge_score`, which charges for acquisition and inversion work.
  Reports can recover missing velocity errors from stored parameters.
* `suite_summary.json` collects results for `standard-challenge-suite`.
  `suite_report.html` presents its validation and scores.
* `active_summary.json` records source history, per-round trace shapes,
  scores, uncertainty, final score and change. Its project, version,
  schema, artifact schema and creation time also appear in the meta tags
  of `reports/active_report.html`. Active demos include the answer.
