# Recovering geometry and material fields from receiver traces

The named problems are synthetic. Observations and trials use the same
discretisation and often share known shape parameters. Correct recovery
here does not demonstrate robustness to model error or uniqueness.

For `circle-easy`, three sequential sources and ten receivers give a
3 × 360 × 10 observation on a 52 × 52 medium. A 5 × 5 centre grid
is followed by another 5 × 5 grid around its best point. One centre
repeats. The 49 distinct models require 147 candidate shots. Add the
background to get 50 inversion solves and 150 shots. Acquiring the
observation costs three more shots. The best native trial has centre
(0.546, 0.500), radius 0.12 and speed 2.2. Its objective is 0.40706659245
and mask IoU is 0.800. [Per-candidate scores and ranks](../benchmarks/results/inversion/challenge-ranks.csv)
show the distance to the next best trial.

## What candidate selection minimizes

Write $D$ for measured traces, $F(v)$ for predicted traces and $B$ for
the fixed background. Raw inputs are $(D,F(v))$. Differential inputs are
$(D-B,F(v)-B)$ with float32 subtraction. For layered backgrounds the
background helper preserves the layers. [scoring.py](../src/wavesleuth_devito/scoring.py)
promotes both inputs to float64, applies inclusive time bounds on the stored
time axis and optionally divides each shot/receiver channel by the larger of
its windowed Euclidean norm and $\epsilon=10^{-12}$. Let $x,y$ denote
the flattened results. The two objectives are

$$
J_{L2}=\frac{\|x-y\|_2^2}{\|x\|_2^2+\epsilon},\qquad
J_{\rm corr}=1-\frac{x^T y}{\|x\|_2\|y\|_2+\epsilon}.
$$

Correlation uses the entire array without subtracting means. An empty
window is an error. Circle searches can add the reference prior
$\sum_{p\in\{r,v\}} w_p[(p-p_0)/\max(|p_0|,\epsilon)]^2$.
All named challenges use differential L2 without channel normalization,
time gates or priors. **Background subtraction cancels from the numerator**
in exact arithmetic. Without normalization or priors this changes the scale,
leaving the L2 ranking unchanged. On `circle-easy` all 50 records ranked in
the same order under raw L2. Differential/raw mismatch ratios ranged from
79.6017495 to 79.6017514. Channel normalization, correlation or an added
penalty can change the ranking.

## Other searches and measured failure cases

- **Circle.** The margin is the larger of 1.1 times the largest radius
  and 10% of the shorter extent, capped at 45% for the initial axes.
  `auto` stages searches with multiple radii or velocities. The two
  radius/velocity challenges explicitly select different strategies on
  identical traces. Both use radii (0.09, 0.12, 0.15) and velocities
  (1.99, 2.20, 2.41), derived from the **true** reference radius and
  contrast. These are informed searches.
- **Joint.** The coarse grid tries 25 × 3 × 3 tuples without local
  refinement. The true centre lies off-grid. At the nearest centre,
  (0.5, 0.5), the true radius and velocity rank sixth at 1.28660.
  The winner at (0.5, 0.3325) uses radius 0.09 and velocity 1.99.
  Its scattered trace norm is only 44% of the observed one. Even its
  1.19274 mismatch exceeds the 0.99784 obtained by predicting the
  background alone, which is absent from the search set.
- **Staged.** Score 25 nominal centres, refine the best five distinct
  centres with 125 trials, try nine parameter pairs at each of the
  best five centres from the combined pool, then refine the best pair
  with 25 local trials. The 220 records include 21 hits. Axis searches
  prefer parameter and final refinement records when choosing the minimum.
  Comparing different `final_metric` and main metrics directly can mix
  incompatible scales. Here both use L2. The final grid holds velocity
  at 2.41, 0.21 too high (30% contrast error). Better location and a
  correct radius give high IoU without correct velocity. This comparison
  changes refinement as well as search order.
- **Ellipse.** Rotate coordinates by the negative specified angle and
  threshold the unit ellipse in scaled axes. Search centres like the
  joint circle case with a 1.15 axis margin multiplier. The canonical
  semi-axes (0.17, 0.095), angle 25° and velocity 2.2 remain public.
  Optional shape axes, angles and velocities multiply the grid size.
- **Mask.** [cellmask.py](../src/wavesleuth_devito/cellmask.py) uses
  inclusive physical cell bounds on 54² nodes, no damping and 340 samples.
  Try every inactive cell in row order and keep the least mismatched
  addition even if it worsens the previous step. The five rounds cost
  36+35+34+33+32 solves, plus background. There is no prediction cache.
  The stored map depicts the first round. The chosen five cells reproduce
  truth exactly. Changing only `normalize_traces` to true (the direct
  Python function's default) reduces IoU to 0.111. The CLI and calibrated
  challenge use false.

With individual solves, both parametric searches cache target arrays per
inversion keyed by
physical parameters rounded to eight decimal places, including both radii
and angle for ellipses. On a miss they deep-copy the world, rasterize, run
all shots and optionally subtract the background. A hit still recomputes the
metric and counts against `max_candidates`. The key omits acquisition and
time settings because the engine is fixed for the whole search. In the
staged run, 199 keys gave **189 distinct float32 velocity grids**, verified
by re-rasterizing every record. Repeated grids had identical objectives.

## Scoring and uncertainty

The physical reconstruction score is mask intersection over union (IoU),
with two empty masks assigned 1. It reports Euclidean centre error,
shape errors and available velocity/contrast errors separately. Ellipse
angle error is modulo 180°. Masks use their grid centroids. With centre
error $e$ divided by the domain diagonal, inversion model runs $R$,
sources $S$ and receivers $P$, the game score is

$$100\,\mathrm{IoU}-20e-0.08R-0.75S-0.15P.$$

The fallback for missing centre error is normalized mask error or
$1-\mathrm{IoU}$. For the easy circle, $e=0.0144222$ and the score is
71.96156. Runtime, velocity error and trace mismatch have no separate
terms. The charged run count excludes truth acquisition. An additional
source increases the number of sequential solves in every run.

[Uncertainty](../src/wavesleuth_devito/uncertainty.py) normalizes
$\exp[-(J-J_{\min})/T]$ with an interquartile spread and fallbacks for
tiny or flat sets. It reports candidate weights and the best mismatch per
unique rounded centre. Centre effective count is $1/\sum p_i^2$.
Level maps instead use the median positive shift by default. These are
heuristic diagnostics. The last display grid may omit the actual winner.

## Native scoring

Form the residual directly to avoid cancellation from subtracting
energies. With all-zero inputs L2 gives zero and correlation gives one.
Native sessions compute both terms with double accumulation and cache
the pair per key. Priors and metric selection are applied after lookup.
See [execution and ownership](architecture.md) for the cache lifetime,
memory limits and stable tie handling.

## Choosing a strategy

`challenge` and `invert` accept the following pairs for circle grids,
including joint and staged parameter searches. The same names work
with `run_challenge` and `grid_search_circle` in Python. Omitting
`workload` leaves individual solves enabled. Devito remains the
default. Ellipses, masks, active experiments and suite commands retain
their existing paths.

| Backend | Workload | Work distributed |
|---|---|---|
| `optimized` | `serial` | Native serial population, useful as a control |
| `openmp` | `candidates` | Complete models across workers |
| `openmp` | `shots` | Independent gathers across workers |
| `openmp` | `spatial` | Rows of one simulation at a time |
| `openmp` | `hybrid` | Rows of all active simulations across one team |
| `cuda` | `batched` | Models and gathers in the same kernel launches |

Start with `candidates` on CPU when there are enough models to keep
the team busy. With very few models and several shots, try `shots`.
The measured GPU crossover shifted with scheduling and device state.
See [throughput](population-performance.md) before choosing a slot count.

* `--threads` limits the population team to four by default. Set
  `OMP_NUM_THREADS` as well for individual OpenMP observations and
  background runs. For a serial or GPU population the host uses
  one worker.
* `--batch-size` defaults to 25 model slots. `--memory-mib` defaults
  to 256 MiB for persistent numerical workspace. The solver clips the
  capacity to fit the limit and rejects a limit below one slot.
  Reserve extra memory for the parent solver, runtime, Python data,
  score cache and any trace exports. [Measured peaks](population-performance.md)
  illustrate the difference.
* The [reconstruction JSON](schema.md) records
  the requested and effective sizes, work counts and numerical timings.
  CUDA reports separate one-time `setup_h2d` and submission `h2d` and
  `d2h` bytes. Event intervals include stream gaps and exclude host
  orchestration. CPU intervals use a monotonic wall clock.

## Direct interface

Use [`CircleBatch<float>` or `CircleBatch<double>`](../native/include/wavesleuth/batch.hpp)
from C++ or call `circles` on an existing `Forward32` or `Forward64`
with `save_wavefield=False`. Supply C-contiguous, aligned arrays
of shape `(gather, time, receiver)` and matching field precision. Use
`None` for the background to score raw traces. Optional `begin` and
`end` are a half-open time index range.

```python
from dataclasses import asdict
import numpy as np
from wavesleuth_native import Forward32
from wavesleuth_devito.backends import ForwardConfig
from wavesleuth_devito.challenge import make_challenge_world
from wavesleuth_devito.world import background_velocity_model_from_world, velocity_model_from_world

world, _ = make_challenge_world("circle-easy")
config = ForwardConfig.from_world(world)
solver = Forward32(**asdict(config), execution="cuda")
observed = solver.propagate(velocity_model_from_world(world))[0]
background = solver.propagate(background_velocity_model_from_world(world))[0]
session = solver.circles(observed, background, 1.5, strategy="batched", batch_size=8)
models = np.array([[0.55, 0.52, 0.12, 2.2], [0.50, 0.50, 0.12, 2.2]], dtype=np.float64)
scores = session.evaluate(models, metric="l2", extract=[0])
first_trace = scores["traces"][0]
other_metric = session.evaluate(models, metric="correlation")
assert other_metric["stats"]["unique"] == 0
level = session.grid([0.45, 0.55], [0.50, 0.52], [0.12], [2.2], "l2")
winner_index = level["ranking"][0]
```

For a CPU control, use `execution="optimized"` and `strategy="serial"`.
Parameter columns are x, z, radius and velocity.
Order trace exports with `extract` on the first evaluation of a key.
The cache retains only data scores.

## Continuous field reconstruction

To fit a field to an existing run, use the [native extension](build.md).
For example, generate an observation from a familiar geometric model.

```bash
d=runs/field
wavesleuth-devito generate-world --kind circle --acquisition-preset ring --out "$d/world.json"
wavesleuth-devito simulate "$d/world.json" --backend native --no-wavefield --out "$d/obs.npz"
wavesleuth-devito invert-field "$d/obs.npz" --out "$d/field.npz" \
  --iterations 8 --fixed-border 14 --storage checkpoint
wavesleuth-devito validate --strict "$d/field.npz"
```

The [field archive](schema.md#field-reconstruction-npz) contains the
fitted velocities, squared slowness and loss history. This example
started at the public background speed of 1.5. After eight updates the
receiver loss dropped by 69%, while the speed error in the active region
barely moved, from 0.2461 to 0.2444 RMS. The optimiser uses measured
traces, the survey and the starting speed. It never reads the archived
velocity grid, saved wavefields or secret answer. Compare against truth
separately only for experiments where it is available.

Use `--initial-speed` to override the starting speed, `--min-speed`
and `--max-speed` for the admissible box and `--max-step` for the
relative update cap. The CLI uses unit weights. In Python,
[`reconstruct_field`](../src/wavesleuth_devito/field.py) accepts a
`ForwardConfig`, observations and a scalar or spatial initial velocity.
Pass a boolean `active` grid and sample-wise `weights` to change the
allowed cells and the data norm. Both interfaces use FP64 for the solve.
The serial CPU is the default. `--backend openmp --threads 4` distributes
independent shots and `--backend cuda` requests GPU execution, which
currently requires `--storage full`.
`--memory-mib` limits [numerical scratch](performance.md#reverse-mode-storage)
for the native computation. Use `--interval 0` for automatic checkpoint spacing.
Reserve additional memory for the solver, input and output arrays,
optimiser and runtime. Zero leaves the scratch budget uncapped.

### Projected updates

Choose a positive initial speed field $c_0$ and a set $A$ of cells
allowed to change. Treat $m_0=c_0^{-2}$ as the background and use
dimensionless perturbations $p$ with

$$m=m_0(1+p),\quad p_i=0\ (i\notin A),\qquad
c_{\max}^{-2}\le m_i\le c_{\min}^{-2}.$$

Products and bounds act entry by entry. The upper speed must satisfy the
application CFL screen of 0.85. The search never takes derivatives of a
geometric mask. For observations $d$ and fixed nonnegative sample weights
$W$, minimise

$$\Phi=\tfrac12\|W(F(m)-d)\|_2^2,\qquad
g_m=J^TW^2(F(m)-d),\qquad g_p=m_0g_m.$$

Unit weights give ordinary least squares. Zero weights exclude dropped
samples, and inverse standard deviations can express different noise
levels. The [discrete gradient](numerics.md#derivatives-with-respect-to-squared-slowness)
uses a second factor of $W$ from differentiating
the weighted residual. Scaling by $m_0$ follows from
$\delta m=m_0\delta p$.

Remove fixed components of $g_p$ and those that would step out of
an active bound. Initialise each search with
$\delta p=-s\,g_p/\|g_p\|_\infty$ where $s=0.05$ by default. Thus
the largest proposed change in squared slowness is at most 5% of
the local background, independent of the source amplitude.
Project $m+m_0\delta p$ into the box and call the actual displacement
$\Delta m$. Componentwise clipping can shorten a step, but cannot
reverse a component. Each nonzero component therefore contributes
negatively to $g_m^T\Delta m$.

Accept only a strict decrease satisfying the Armijo condition

$$\Phi(m+\Delta m)\le\Phi(m)+10^{-4}g_m^T\Delta m.$$

Otherwise halve the trial perturbation and project again. The test
uses the feasible displacement because the unprojected slope can
overstate the achievable decrease at a bound. Stop on a vanishing
projected gradient, a failed line search after 16 trials or the
iteration limit. Accepted losses include the initial value.

### How well do the recovered fields predict new observations?

![True speed, two recovered fields, convergence and a scan across uniform media](../benchmarks/results/inversion/field.png)

The [experiment](../benchmarks/inversion/field_reconstruction.py) uses
two smooth, compact cosine bumps of opposite sign on a 37 × 37 grid.
Inside the dashed square 441 independent parameters can change. The
eight-cell border stays at speed 1.5. Stars mark sources and circles
mark receivers. Each survey uses four shots, twelve receivers, a
7.5 Hz Ricker pulse, 220 samples at 0.004 s, fourth-order space and a
five-cell sponge. All runs take 16 updates. The observations use the
same discretisation and no noise, so this is a favourable synthetic
test. There is no explicit smoothing or regularisation.

The [history](../benchmarks/results/inversion/field-history.csv)
records loss, active-region speed RMSE and spurious RMS speed changes
where the true speed equals the background. The last column below is
relative trace $L^2$ error on four other sources and four other
receivers excluded from the inversion. Trials count forward predictions
in the line search, in addition to the 16 gradient evaluations.

| Change from surrounding array | Trials | Final / initial loss | Speed RMSE | Held-out error |
|---|---:|---:|---:|---:|
| Baseline | 51 | 0.002406 | 0.00529 | 0.00573 |
| Limited angles | 69 | 0.002255 | 0.02449 | 0.06147 |
| Start active cells at 1.35 | 25 | 0.000694 | 0.01944 | 0.02554 |
| Start active cells at 1.70 | 21 | 0.000651 | 0.01368 | 0.01742 |
| Step cap 0.005 | 16 | 0.231511 | 0.02622 | 0.06069 |
| Upper speed 1.55 | 55 | 0.108241 | 0.02805 | 0.03665 |

* The baseline starts at 1.5 with speed bounds [1.2, 1.9]. It reduces
  speed RMSE from 0.04119 to 0.00529. Limited angles reach a similar
  fraction of their own initial loss, but smear both features vertically
  and give ten times the error on new data. Spurious RMS changes increase
  from 0.00468 to 0.01489. Different initial losses make ratios alone
  unsuitable for comparing physical quality across experiments.
* The tighter box excludes the true peak. After update four the loss
  falls another 29% while the speed RMSE rises from 0.02516 to 0.02805.
  At the end 69 cells touch the upper bound. Both offset starts also
  leave higher error after the same number of updates.
* [Rescaling all weights](../benchmarks/results/inversion/field-scaling.csv)
  by $10^{-3}$ and $10^3$ multiplies the gradient norm by $10^{-6}$ and
  $10^6$. A fixed multiplier calibrated for a 5% initial update would
  propose relative changes of $5\times10^{-8}$ and $5\times10^4$ before
  projection. Normalisation gives the same first mass update within
  $5.6\times10^{-17}$. A tenfold smaller step cap needs fewer trials
  but leaves much more signal unexplained after 16 updates.

### Non-uniqueness and cycle skipping

With all instruments on $x=0.5$, reflection of the entire medium across
that line leaves every path mirrored and the recordings unchanged.
The [symmetry control](../benchmarks/results/inversion/field-symmetry.csv)
measured **zero trace difference** for two fields separated by 1.217
in Euclidean speed norm. Moving the instrument line to $x=0.4$ gave
a relative trace difference of 0.344. More iterations cannot resolve
the first ambiguity from those measurements.

Panel F shows a [uniform-speed slice](../benchmarks/results/inversion/field-scan.csv)
of the objective for a separate 65 × 65 model. An 11 Hz source and one
receiver sit 0.6 units apart. The true speed of 1.5 gives zero loss.
Other minima appear near **1.18 and 1.88**. The recorded peak in absolute
amplitude is respectively 1.254 periods late and 0.891 periods early.
These shifts exceed half a period, a warning for cycle skipping.
At both secondary minima the directional derivative
$-2\sum_i(g_m)_i/c^3$ changes from negative to positive across the
neighbouring samples. A local search restricted to uniform speeds can
therefore settle on the wrong arrival. This scan establishes minima
along one direction only. The full field offers other directions.

Reproduce the synthetic checks with the serial binding on `PYTHONPATH`.
Use `--backend openmp --threads 3` or `--backend cuda` to repeat the
six inversions with acceleration. Both repeated the serial history file
byte for byte in the default build. The independent symmetry, scaling
and scan controls stay serial.

```bash
python benchmarks/inversion/field_reconstruction.py --out-dir runs/benchmarks/field
```

## Active acquisition

[Active sensing](../src/wavesleuth_devito/active.py) re-simulates the
cumulative sequential survey each round. The next source comes from an
unused boundary pool. The spread policy ranks the minimum and mean
distances to previous sources. The opposite-best policy also uses
distance from the estimated centre. The uncertainty policy boosts
the weight of minimum separation as the effective centre count rises.
Distances are normalised by the domain diagonal. Coordinates break ties
in ascending x then z order. These heuristics do not optimise information
gain. The active leaderboard uses its own score, $100\,\mathrm{IoU}-20e-0.25S$.

## Recover a change between surveys

Use `invert-change` for a small change between two surveys with the
same geometry, shot mode, time axis, source and modelling settings.
The following [native build](build.md#native-python-openmp-and-cuda)
example records a uniform baseline and a faster inclusion. Only the
simulation uses the inclusion's shape and speed.

```bash
mkdir -p runs/change
python - <<'PY'
from wavesleuth_devito.simulation import simulate_world
from wavesleuth_devito.world import make_default_world

world = make_default_world("circle", acquisition="ring")
world["grid"].update(nx=29, nz=29)
world["simulation"].update(dt=.005, nt=176, source_frequency=7.5,
                           boundary="sponge", sponge_width=4, sponge_strength=12.)
for name, speed in [("base", 1.5), ("monitor", 1.56)]:
    world["medium"]["anomaly_velocity"] = speed
    simulate_world(world, out_path=f"runs/change/{name}.npz", backend="native",
                   save_wavefield=False, quiet=True)
PY
wavesleuth-devito invert-change runs/change/base.npz runs/change/monitor.npz \
  --smoothness 1e-11 --magnitude 1e-10 --fixed-border 6 --iterations 18 \
  --out runs/change/fit.npz
wavesleuth-devito validate --strict runs/change/fit.npz
python - <<'PY'
import numpy as np

with np.load("runs/change/fit.npz") as fit:
    m = 1 / fit["background_speed"]**2 + fit["delta_mass"]
    if np.all(m > 0):
        speed = 1 / np.sqrt(m)
        print(speed.min(), speed.max())
    print(np.linalg.norm(fit["predicted"]-fit["delta_data"]) / np.linalg.norm(fit["delta_data"]))
PY
```

The fit uses the monitor traces minus the baseline traces. At 18
steps this example reached `iteration_limit`, with a data residual
about 0.129 times the observed change. The CLI reports the norm of
the residual of the [normal equations](numerics.md#regularised-imaging-of-a-change).
That norm measures solver progress. For the data fit, compare
`predicted` to `delta_data` in the [archive](schema.md#change-reconstruction-npz).
The fitted increment is signed. If any updated mass is nonpositive,
reconsider the linearisation point or penalties before converting to
speed.

For imported NPZ observations supply `receiver_traces`, `time`,
`source_coordinates`, `receiver_coordinates` and `world_json` with
the grid, acquisition and simulation settings. Time and coordinate
arrays must match the survey rounded to FP32. Include `shot_mode`
to disambiguate a single recorded gather. Use `--background-speed`
to set a constant linearisation speed or include `medium.background_velocity`
in the baseline metadata. No anomaly parameters, truth grids or saved
wavefields are needed. Misregistration, source drift and timing errors
can all masquerade as a material change.

* `--fixed-border` fixes a strip of cells to zero change on each side.
  `--smoothness` weights the squared spatial differences per unit
  distance and `--magnitude` must be positive. These values depend on
  the grid and amplitude conventions. See the [scaling discussion](numerics.md#identifiability-conditioning-and-scale).
* Set `--rtol` and `--atol` for a checked normal residual, or stop
  early with `--iterations`. Start with plain CG. Compare
  `--preconditioner ssor` for strong smoothing. The
  [derivation](numerics.md#fixed-preconditioners) also covers Jacobi.
* For an array-valued reference speed, a Boolean active region or a
  spatial prior, call `wavesleuth_devito.change.reconstruct_change`
  with a trace-only `ForwardConfig`, the difference array, speed,
  `smoothness` and `magnitude`. Optional `active` and `diffusivity`
  arrays follow the (x, z) grid. It returns a `ChangeResult` in memory.
  See the [direct operator examples](architecture.md#matrix-free-solves)
  for individual products and implicit solves.
