# Responsibility audit for WaveSleuth v1

The reference is Git tag `v1.0.0`, commit
`d4d293e7f36872071a391159595b833ab7ead3d0`. The [Phase 0 measurements](../phase0/README.md)
belong to that revision. Keep the tag and [numerical records](../phase0/baseline.json)
fixed when comparing later revisions.

In Phase 0.5 Python controls experiments. A shared forward interface
selects an implementation for a complete shot set. **Devito remains the
only wave solver.** C++ and Python can call the same new native operation
to convert velocity to squared slowness independently of Devito.

## Module and operation inventory

Mixed modules appear once per responsibility. Module names refer to
[`src/wavesleuth_devito`](../../src/wavesleuth_devito) at the v1 tag.

| v1 location | Decision | Responsibility and reason |
|---|---|---|
| `__init__.py`, `metadata.py`, `exceptions.py` | Retain in Python | Public exports, package and schema versions, timestamps and application errors. |
| `cli.py` | Retain in Python | Options, defaults, overrides, dispatch, JSON output and exit status. |
| `world.py` | Retain in Python | Generate and validate ten families and five acquisition presets. Build backgrounds, masks, rasterized velocities and candidate worlds. |
| `geometry.py` | Retain in Python | Vectors, meshes, nearest-node lookup, candidate axes and ordered centres. |
| `geometry.py`, `world.py`, `simulation.py` | Refactor into a shared interface | Project world metadata onto grid shape, extent, timing, order, source/receiver coordinates, shot mode, boundary and output requests. Keep file paths and scoring policy outside kernels. |
| `simulation.py` | Retain in Python | Prepare the model. Apply seeded gains, shifts, dropout and RMS noise once after propagation. Save observations. |
| `simulation.py` | Refactor into a shared interface | Centralize selection, capabilities, errors, layout and backend identity behind `ForwardTraceEngine.run(velocity_model)` and `SimulationResult`. |
| `simulation.py` | Retain as a Devito reference implementation | Lazy Devito import, grid and sparse objects, Ricker samples, CFL check, damping field, coefficient preparation, symbolic derivatives, operator construction, JIT, field resets, source placement, time marching, injection, interpolation and saved fields. Preserve independent arithmetic. |
| `inversion.py` | Retain in Python | Circle joint and staged search, ellipse centre and shape search, parameter ranges, priors, refinement, tie order, search maps, nearest-truth diagnostics and candidate budgets. |
| `cellmask.py` | Retain in Python | Coarse cell indexing, inclusive masks, centroids, candidate construction, greedy additions, first-step map, scoring and mask plots. The fixed cell budget is part of the game. |
| `inversion.py`, `cellmask.py` | Refactor into a shared interface | Share shot-mode inference and trace layout handling through `io.observed_traces`. Use the same clean forward call for backgrounds and trials. Preserve search order, target subtraction, cache policy and solve accounting. |
| `scoring.py` | Retain in Python | Time gates, channel normalization, L2 and correlation reference objectives, shape masks, IoU, geometry and contrast errors, level probabilities and budgeted scores. These provide independent checks on future fused computations. |
| `uncertainty.py` | Retain in Python | Filter finite candidates, estimate temperature, weight trials and unique centres, compute entropy and effective counts, export summaries. The weights are qualitative. |
| `challenge.py` | Retain in Python | Authoritative presets, output cleanup, open/blind orchestration, search selection, scoring against the answer, manifests, summaries and leaderboard ordering. |
| `blind.py` | Retain in Python | Public placeholders and known hints, redacted NPZ, blind flags, canonical JSON and file-byte digests. Keep access to secrets outside the numerical backend. |
| `active.py` | Retain in Python | Candidate pools, source heuristics, cumulative rounds, active trace promotion, per-round metrics, distinct active score, leaderboard and report. |
| `examples.py`, `experiments.py` | Retain in Python | The CLI uses `examples.run_demo` and `experiments.compare_acquisitions`. Preserve the workflows and file locations. |
| `io.py` | Retain in Python | Path creation, JSON and compressed NPZ I/O, metadata extraction and world validation. |
| `visualization.py`, `report.py` | Retain in Python | Plot velocity, geometry, traces, reconstructions and uncertainty with Matplotlib. Generate HTML with local assets and historical score/uncertainty backfills. |
| `release.py` | Retain in Python | Environment doctor, version and artifact checks, legacy score aliases, standard challenge suite and release reports. |
| `tests/`, `tools/*gate.py`, `tools/release_hygiene.py` | Retain in Python | Pytest, imports, wheel smoke and repository checks. CI and `collect_wavesleuth_v1_audit.sh` remain external drivers. |
| Phase 0 Python probes in `tools/` | Retain in Python | Independent float64 calculation in `check_forward_contract.py`, artifact replay in `phase0_baseline.py` and Devito instrumentation in `phase0_profile.py`. |

### Additional implementations and retirement decisions

| Operation | Decision | Timing and boundary |
|---|---|---|
| Material preparation in `DevitoAcoustic2D.run` | Reimplement in native C++ | In Phase 0.5 [`squared_slowness`](../../native/include/wavesleuth/material.hpp) computes $m=1/(v\cdot v)$ on contiguous float32 fields. The reference keeps its NumPy calculation. |
| Source weights, time loop, stencil, sponge, sampling, shot and snapshot buffers | Reimplement in native C++ | Later, check a scalar CPU path with reusable workspace, one material update per model and clear state between shots. |
| Repeated trial propagation and objective reduction | Reimplement in native C++ | Later, if profiling justifies it, accept whole batches or iterations without per-trial Python callbacks. Preserve order, precision and counters. |
| Device-resident field updates, injection, sampling, optional reductions and transfers | Reimplement in CUDA C++ | After CPU parity, measure total transfer and execution cost. The existing `tools/cuda_smoke.cu` checks device access, a scalar transform and transfers only. |
| Duplicate mask defaults, active metadata rewrites and duplicate report renders | Remove if demonstrably redundant | Defer consolidation pending output comparison. No v1 entry point is retired here. |

The [CPU profile](../phase0/performance.md) explains this order. Engine
construction took 61% of observation plus inversion for the small circle.
The stencil took 97.8% of a warmed 512² forward run. Reuse and a complete
shot call matter on small cases. Dense kernels matter at larger scales.
The material demonstration alone makes no speed claim.

## Coupling and duplication to address

- The **Python package** requires NumPy and Matplotlib.
  Devito loads on demand. The native core must build without Python,
  NumPy, pybind11, Devito or a GPU. Only the extension translates arrays,
  lifetimes and native failures at the Python boundary.
- The **CLI**, examples, active sensing and challenges call
  simulation and inversion directly. Inversion opens an NPZ and rebuilds
  acquisition from its embedded world. Open observations carry truth.
  Candidate generation uses shape and velocity hints, even to centre the
  staged search axes. The saved true velocity array is unnecessary for
  prediction. Keep public observation inputs distinct from scoring truth.
- `world` and `scoring` locally import
  `cellmask`, which imports both of them. Shape tests also occur in
  scoring and plotting. Preserve an independent scoring check while
  isolating cell geometry from search and plotting. On each cache miss
  the code copies world dictionaries and returns full model copies even
  when only traces are consumed.
- Circle and ellipse **cache** complete trace targets keyed by
  parameters rounded to eight decimals within one fixed experiment.
  Hits still consume the candidate budget. The staged example scored 220
  trials with 199 misses and 189 distinct rasterized models. Mask search
  has no such cache. Any cross-run reuse must distinguish grid, time,
  acquisition, source, damping, precision, backend and background.
  Active rounds also change noise seeds. Cache clean predictions only.
- `experiments.run_challenge` has older presets,
  counting and report paths. `examples.compare_acquisitions` uses a
  different output structure from the CLI. Neither is a drop-in alias.
  `active.py` updates JSON through compatibility wrappers after writing
  HTML with a historical version. The challenge and report render assets
  separately, and their mask plots differ. Check consumers before merging.

## Compatibility checks

1. Preserve **Python import paths** and existing calls
   to `make_default_world`, `simulate_world`, `simulate_velocity_model`,
   `simulate_traces_for_velocity_model`, `ForwardTraceEngine`,
   `grid_search_circle`, `grid_search_ellipse`, `greedy_cell_search_mask_blocks`,
   `score_reconstruction` and I/O helpers. Keep default Devito
   use independent of the extension. Keep the `wavesleuth-devito` demo,
   generate/simulate/invert/visualize/score/report flow, acquisition
   comparison, challenges, blind rescoring, active demos, both leaderboards,
   doctor, self-test, validation and release suite usable.
2. Follow the [discrete reference](../phase0/numerics.md).
   Nodes include endpoints, arrays use `(nx, nz)` with z fastest, and
   coordinates share the extent units. Preserve float32 propagation,
   bilinear coupling, forward-difference damping, injection by
   $\Delta t^2/m$, and sampling the updated field at trace row $n$.
   Clean endpoint rows stay zero. The v1 CFL cutoff and edge-source
   failures are documented limitations to test explicitly.
3. Preserve [schema 1.0.0](../SCHEMA.md) and historical readers,
   JSON worlds, reconstruction candidates and scores, manifests, challenge,
   active and suite summaries, PNGs and HTML. Keep NPZ keys
   `receiver_traces`, `time`, `velocity_model`, `source_coordinates`,
   `receiver_coordinates`, `final_wavefield`, `snapshots`, `world_json`
   and optional `shot_mode`. Absent fields use empty arrays. Sequential
   multi-shot traces have shape `(shot, time, receiver)`. Simultaneous and
   ordinary one-source results are 2D. Active files promote even one shot
   to 3D after inversion. Saved fields describe the last shot. Read older
   files without a backend marker. Keep blind public outputs redacted.
4. Preserve [candidate ordering and objectives](../phase0/reconstruction.md),
   float32 background subtraction before float64 reductions, inclusive gates,
   first-minimum ties and mask calibration. Unnormalized differential L2
   changes the denominator while the common background cancels in the
   numerator in exact arithmetic. Preserve physical `score` aliases,
   challenge costs per model including background, and runtime as a
   diagnostic. Report actual shots separately.
5. Replay the [Phase 0 commands](../phase0/README.md#reproduce).
   The canonical IoUs in suite order round to 0.800, 0.787, 0.895 and
   1.000 with 50, 50, 200 and 171 inversion runs. Compare trace hashes,
   winners, mismatches, budgets and scores for all seven recorded cases,
   including the poor joint-search result. Check the five acquisition
   presets, blind ellipse equivalence and active source histories and trace
   shapes. Compare the independent discrete model on both storage modes.
   Exact hashes apply to the recorded environment. Timing and compiler
   variation require separate interpretation. The v1 shape smoke test and
   artifact validator alone cannot establish numerical agreement.
