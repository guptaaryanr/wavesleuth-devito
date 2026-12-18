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
For repeat surveys, [sensitivity-based acquisition](#choosing-the-next-crosswell-source)
uses native wave derivatives and a restricted model of what might change.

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
  [cost comparison](#when-does-preconditioning-pay) also covers Jacobi.
* For an array-valued reference speed, a Boolean active region or a
  spatial prior, call `wavesleuth_devito.change.reconstruct_change`
  with a trace-only `ForwardConfig`, the difference array, speed,
  `smoothness` and `magnitude`. Optional `active` and `diffusivity`
  arrays follow the (x, z) grid. It returns a `ChangeResult` in memory.
  See the [direct operator examples](architecture.md#matrix-free-solves)
  for individual products and implicit solves.

## Comparing change reconstructions

![Two speed features, early stopping, regularisation and time to tolerance](../benchmarks/results/inversion/change.png)

The [comparison](../benchmarks/inversion/change_reconstruction.py)
generates one FP64 observation per case. Every algorithm sees the
same samples and the same survey in a case. Four sequential shots
illuminate twelve receivers on a unit square. Use the surrounding
array or the limited angles above, 29 × 29 nodes, fourth-order space,
a four-cell sponge, 176 samples at 0.005 s and a 7.5 Hz Ricker pulse.
The change lies inside the central 17 × 17 cells. All methods know
the exterior speed of 1.5. The test uses the same discretisation for
generation and reconstruction.

Let $F_b$ and $F_*$ be the predictions for uniform speed 1.5 and
the changed medium. Add a Gaussian vector normalised to length
$\|F_*-F_b\|_2$ for 0 dB change signal-to-noise ratio, or use clean
data. Noise affects only the changed survey here. The linearised
methods subtract a prediction at the starting model from this common
observation. This equals subtraction of the noise-free reference when
the starting model is exact. A biased start changes both the difference
and the Jacobian. This control tests model error in estimating a change
from a single observation.

Report $\|\hat c-c_*\|_2/\|c_*-1.5\|_2$ using speed fields, so
predicting no change scores 1. For prediction errors use the full
nonlinear solver and divide the residual norm by the clean change
norm for that survey. The held-out survey has four new sources and
four new receivers, with no added noise. The
[results](../benchmarks/results/inversion/change-study.csv)
also record the linearised data residual, the normal-equation
residual and the projection of estimated speed change onto truth
divided by the squared norm of the true change.

### What each method knows

* The circle grid searches two coordinates in $[0.35,0.65]^2$. It
  knows the radius 0.12, the inside speed 1.56 and the circular
  shape for the circle at (0.456, 0.519). The true centre is off
  the grid. Apply this same search to the two smooth features of
  opposite sign in panel A as an explicit test of a wrong prior.
  It cannot express a decrease in speed or return an empty model.
* Descent updates 289 squared slownesses using the nonlinear
  [projected steps](#projected-updates) with speed bounds [1.2, 1.9].
* CG and PCG solve the [same linearised problem](numerics.md#regularised-imaging-of-a-change)
  for the same 289 unknowns without imposing a speed box. The default
  comparison takes $\lambda=10^{-11}$ and $\mu=10^{-10}$. These were
  selected after a pilot on the synthetic examples and held fixed
  across acquisitions. The refinement variant follows eight CG steps
  with five nonlinear descent updates, dropping both penalties.

### Recovery at limited cost

Count advances of one wavefield over a full record as a pass. The
table compares the surrounding array with noise seed 7. Each row
uses at most 81 passes per shot. Speed errors are relative.

| Method | Pair passes | Pair error | Pair held-out error | Circle passes | Circle error |
|---|---:|---:|---:|---:|---:|
| 9 × 9 circle grid | 81 | 1.140 | 1.005 | 81 | 0.414 |
| 11 descent updates | 64 | 0.282 | 0.122 | 57 | 0.357 |
| 8 CG steps | 41 | 0.209 | 0.097 | 41 | 0.374 |
| 18 CG steps | 81 | 0.204 | 0.097 | 81 | 0.382 |
| 18 SSOR-PCG steps | 81 | 0.204 | 0.097 | 81 | 0.382 |

* With **limited angles**, circle error rose to 0.689 for descent
  and 0.694 for CG at 18 steps. The circle grid still scored 0.414.
  Its strong prior helped here. On the pair even a 13 × 13 grid
  scored 1.088, worse than returning the unchanged medium.
* Across noise seeds 7, 11 and 19 the pair error ranged from 0.204
  to 0.225 for 18 CG steps, compared with 0.282 to 0.298 for 11
  descent updates. Limited angles gave 0.582 for CG at seed 7.
  These few draws illustrate sensitivity. They do not determine a
  population error distribution.
* With the **clean** pair, eight CG steps followed by five descent
  updates scored 0.096 in 80 passes. CG alone at 18 steps scored
  0.147 in 81. With noise the refinement took 81–82 passes and left
  larger speed errors than the 18-step solve for all three seeds,
  despite achieving smaller training residuals.
* Starting all active cells at 1.47 or 1.53 instead of 1.5 gave
  errors of 1.397 and 1.082 at 18 CG steps. The linearised model
  struggled to correct an offset spanning the whole region. Nonlinear
  refinement gave 0.821 and 0.600. Descent from the original starts
  did better at 0.352 and 0.328 in 58 passes each.

### Noise amplification and spatial resolution

For the noisy pair with $\lambda=10^{-14}$, speed error fell to
0.316 after eight CG steps, then rose to 1.015 by convergence at
step 135. Over this interval the relative normal residual fell
from 0.0205 to $8.49\times10^{-6}$. Early stopping suppressed some
poorly constrained components. Moderate smoothing further reduced
sensitivity to iteration count. Excessive smoothing at $10^{-9}$
retained only 33% of the true contrast by projection. Increasing
$\mu$ alone from $10^{-10}$ to $10^{-6}$ at $\lambda=10^{-11}$
left just 10% and reduced CG from 22 to five steps.

The `twins` control places two positive cosine bumps of height 0.06
four grid spacings apart along $x$, each of radius two spacings.
Use clean data and extend both records to 275 samples for the later
arrival of the lower-frequency pulse. Measure the lower of the two
speeds at the known centres minus the midpoint speed, divided by
0.06. The true dip is 1. At 7.5 Hz it fell from 0.931 to 0.635
to 0.186 as $\lambda$ rose from $10^{-12}$ to $10^{-11}$ to
$10^{-10}$. At 4.5 Hz the corresponding values were 0.867, 0.562
and 0.154. The penalty had a larger effect here than the frequency
change. This tests resolution at one known separation and fixed
source amplitude. Changing the wavelet also changes data sensitivity.

### When does preconditioning pay?

For the noisy pair with the surrounding array, require the true
relative normal residual to reach $10^{-5}$. Numbers in each
method column give iterations and median serial milliseconds.
At each strength the three converged speed fields agree within
$5\times10^{-5}$ per cell.

| $\lambda$ | CG | Jacobi PCG | SSOR-PCG | CG speed error |
|---|---:|---:|---:|---:|
| $10^{-12}$ | 41 / 307 | 41 / 302 | 64 / 461 | 0.351 |
| $10^{-11}$ | 22 / 172 | 22 / 166 | 27 / 199 | 0.204 |
| $10^{-10}$ | 16 / 125 | 16 / 130 | 14 / 114 | 0.343 |
| $10^{-9}$ | 26 / 195 | 26 / 204 | 11 / 94 | 0.700 |

Both [preconditioners](numerics.md#fixed-preconditioners) stored
6,728 extra bytes. At $\lambda=10^{-11}$ diagonal setup took
3.3 µs for Jacobi and 3.8 µs for SSOR. Their applications totalled
7.8 and 102.1 µs respectively. Extra wave solves dominated the cost
of slower convergence. In the plain CG solve, 24 tangent calls took
86.1 ms and 24 transpose calls took 83.4 ms, together 98.7% of
the total. Jacobi simply rescales every active cell by the same
number here, so avoid it on this grid. Use plain CG at the moderate
penalty. SSOR cut time substantially only when the prior was strong
enough to cause severe bias in this example.

### Hardware comparison

These medians in milliseconds use the noisy circle with the
surrounding array. The accelerated reconstructions agreed with
serial within $2\times10^{-10}$ per cell.

| Method | Serial | OpenMP, four workers | CUDA |
|---|---:|---:|---:|
| 9 × 9 circle grid | 111.51 | 33.44 | 44.21 |
| 11 descent updates | 93.34 | 46.69 | 879.77 |
| 8 CG steps | 72.70 | 38.93 | 776.34 |
| 8 SSOR-PCG steps | 69.63 | 36.31 | 799.28 |

Grid search batches candidates. The field methods distribute shots
with OpenMP. In CUDA imaging, CG runs on the host and each wave
action runs on the GPU one shot at a time. Ten tangent and ten
transpose calls took 338.0 and 425.2 ms respectively for plain CG
on CUDA, including transfer costs. The small 29² wave grids gave
too little work per launch to benefit. Timing ranges overlap for
some CPU cases. These measurements support choosing the CPU for
this small field problem on the [test laptop](performance.md#measurement-host-and-calibration).

### Accounting for work

Each wave pass advances one field over the whole record for one shot.
A grid candidate or descent line-search trial costs one pass per shot.
One gradient costs two, as does each $Jv$ or $J^T w$ with full history.
The linear solver uses an initial forward prediction, a transpose for
the right-hand side, both actions per CG iteration, both again for the
explicit residual check, and a final tangent for predicted data. This
gives $4k+9$ passes per shot after $k$ iterations without restarts.
A pass count measures wave work only. Injection, storage, transfers
and batching change its time cost.

For each configuration, warm once and repeat three times with fresh
solvers. The timer includes construction, candidate scoring, all
iterates, conversions to speed and any device transfers. It excludes
observation generation, independent residual checks, scoring against
truth and rendering. Report the median wall time and counters of that
same trial. The driver checks repeated models for exact equality,
compares accelerated fields to serial and recomputes the normal
residual from serial wave actions and NumPy differences.

Use the [native extension](build.md#native-python-openmp-and-cuda)
and run from the checkout root. Omit `--accelerated openmp cuda`
for serial only.

```bash
export OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads GOMP_SPINCOUNT=1000
export OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=false MPLBACKEND=Agg
unset OMP_THREAD_LIMIT OMP_WAIT_POLICY
python -m benchmarks.inversion.change_reconstruction --accelerated openmp cuda
```

## Does a known interface help?

The [layered experiment](../benchmarks/inversion/interface_prior.py)
uses a known baseline speed of 1.5 on one side of the domain and 1.58
on the other. Centre a Gaussian speed change of peak amplitude 0.05
near the interface. In the **jump** case the sign reverses there.
In the **crossing** case the bump is smooth across the layers. Both
use all 24 × 24 cells as unknowns, four surrounding shots, twelve
receivers, 175 samples at 0.005 s and a 6 Hz wavelet. Subtract two
nonlinear records with independent Gaussian noise, scaling the noise
difference to the clean change norm.

Use uniform diffusivity 1, reduce it to 0.02 on the two columns
straddling the known boundary, or displace that strip by four cells.
The strip weakens smoothing along the boundary as well as across it.
Its position comes from the baseline. The inversion gets no target
shape, sign or amplitude. Here are median relative speed errors over
seeds 7, 11 and 19 at $\lambda=10^{-10}$ and $\mu=10^{-9}$.

| Target | Prior | 15 CG steps | 16 proximal steps | CG to tolerance | CG steps to tolerance |
|---|---|---:|---:|---:|---:|
| Jump | Uniform | 0.432 | 0.525 | 0.438 | 61 |
| Jump | Interface | 0.226 | 0.431 | 0.271 | 122 |
| Jump | Displaced | 0.503 | 0.539 | 0.560 | 116 |
| Crossing | Uniform | 0.219 | 0.391 | 0.235 | 59 |
| Crossing | Interface | 0.286 | 0.391 | 0.364 | 118 |
| Crossing | Displaced | 0.286 | 0.394 | 0.337 | 108 |

Allowing a jump helped when the target respected the interface but
roughly doubled the CG work to a relative normal residual of $10^{-7}$.
Misplacing the strip or allowing a jump in a smooth feature hurt the
converged recovery. With a weaker penalty of $10^{-11}$ the jump
improvement shrank from 0.167 to 0.023. These
[108 fits](../benchmarks/results/inversion/interface-prior.csv)
support using spatial weights only with a specific reason to expect
a change along the known boundary.

The [implicit proximal step](numerics.md#finite-volume-regularisation)
uses Jacobi PCG with relative tolerance $10^{-10}$. Start at zero and
initialise the step with $\|g\|^2/\|Jg\|^2$ for data gradient $g$.
Halve $s$ until the actual update $p$ satisfies
$s\|Jp\|^2\le\|p\|^2$, which bounds the quadratic data term by the
local model. Reuse that step for the next trial. Each trajectory uses
16 transpose and 18–20 tangent actions, including trial rejections.
The 15-step CG control uses 17 of each. Objective ratios compare
against the zero model within a given prior and penalty.

For the aligned jump the proximal method took a median of 136 inner
PCG iterations. Its relative error of 0.431 exceeded the 15-step CG
error of 0.226 despite similar wave work. Using CUDA for those inner
solves changed the reported errors by less than $10^{-14}$. The
weighted stencil is useful directly in the normal operator. These
examples give no reason to insert a separate implicit solve into
every production update.

```bash
python -m benchmarks.inversion.interface_prior
python -m benchmarks.inversion.interface_prior --proximal-backend cuda
```

## Monitoring a storage interval between two wells

Would the same instruments have produced this image if nothing in the
rock had changed? WaveSleuth poses this question for a synthetic saline
reservoir. It tests for **decreases in acoustic P-wave speed** between
repeat surveys. In a porous sand, replacement of brine by a more
compressible fluid can lower the bulk modulus and hence the P-wave
speed. Pressure, stress, temperature and changes in the rock frame
can also affect speed. These data alone cannot identify the fluid,
infer saturation, certify containment or establish a leak.

### Physical scale and model limits

* At the Frio field experiment in Texas, two wells about 30 m apart
  imaged a change at about 1.5 km depth. Crosswell tomography found
  local P-wave reductions of roughly 500 m/s and a feature about 5 m
  thick. Its distribution followed the dipping beds. See
  [Daley et al., Environmental Geology](https://escholarship.org/uc/item/9tj8w9s0)
  and their [survey and interpretation](https://escholarship.org/content/qt9tj8w9s0/qt9tj8w9s0_noSplash_e58c11556893227fd1080338a14eec08.pdf).
* For a separate Frio-II **modelling** study, [Huang and Zhu](https://doi.org/10.1093/gji/ggaa337)
  used a log-informed model with speeds of 2,650–2,765 m/s in the
  sand and 2,700 m/s outside it. Their [crosswell example](https://bpb-us-e1.wpmucdn.com/sites.psu.edu/dist/1/57960/files/2020/07/HuangZhu2020_RealTimeMonitoring.pdf)
  used a 250 Hz Ricker wavelet. Here a 200 Hz pulse and a 2,700 m/s
  reference give a dominant wavelength of 13.5 m. A 1 m inversion
  grid does not confer 1 m resolving power.
* The [prescribed fields](../src/wavesleuth_devito/monitoring/environment.py)
  span a local 48 × 40 m window with depth increasing downwards. The
  reference has a weak vertical trend and a smooth 50 m/s reduction
  in an 8 m band dipping towards smaller $x$. Observations add
  structure absent from the inversion model. The seven repeats use
  peak parameters up to 100 m/s to test smaller signals in the
  linearised regime. The times, shapes and amplitudes are experimental
  choices. No field records, flow model or rock-physics conversion
  enter the simulation.

Use metres, milliseconds and m/ms in code. Thus $c=2.7$ means
2,700 m/s, $m=c^{-2}$ has units ms²/m² and the frequency argument
0.20 means 200 Hz. Four sources at $x=9$ m and depths 9, 16, 24
and 31 m illuminate 13 receivers at $x=39$ m every 2 m from depth 8
to 32 m. The 261-row records span 26 ms, with a 0.1 ms interval.
Both grids use fourth-order space, a 7 m sponge with peak damping
0.30 ms/m², and the same time step. The forward solves omit geometric
spreading in the third dimension, intrinsic attenuation, density
contrast, elastic conversions, borehole response and coupling.
Reflections from this finite window can affect late arrivals.

### What enters the estimate

The [recorder](../src/wavesleuth_devito/monitoring/observations.py)
uses 0.5 m cells. Divide each trace by the cell area in m² to keep
the integrated point impulse fixed under refinement. The inversion
uses a **different**, smooth 1 m model. The same 725 cells at
$10\le x\le38$ m, $8\le z\le32$ m can change in every case,
including the null. Restricting truth to this region supplies
support information. The [resolution controls](verification.md#sampling-error-and-physical-bias)
also test changes outside it. Trace amplitude is in the simulator's
source convention. A common gain changes the fitted speed scale
even if it cancels from the detection statistic.

The reference experiment for [crosswell acquisition by Daley et al.](https://www.gseis.rice.edu/Reprints/R057_DaleyEL10HandbookChapter.pdf)
reported temperature-correlated timing variations of order 1 µs on a
30 m path. The 0.1-sample challenge here is **10 µs**. Instrument
scales below are sensitivity tests, not estimates of Frio instrument
performance.

| Error source | Nominal repeat model | Displaced repeat model |
|---|---|---|
| Trigger delay | Uniform ±0.18 samples plus Gaussian shot SD 0.025 samples | Same |
| Fractional gain | Uniform ±3% plus Gaussian shot SD 0.5% | Same |
| Source and receiver depth SD | 0.022 m and 0.025 m | 0.12 m and 0.15 m |
| Ricker frequency SD | 0.1% | 0.4% |
| Sample noise SD per epoch | 1.5% of global clean reference RMS | Same |
| Missing shot–receiver trace | Independent probability 8% | Same |

Move each source and receiver before propagation. Receiver positions
stay fixed across shots of a given repeat. Draw one Gaussian frequency
perturbation per repeat. This changes both the signature and the
Ricker peak time. Apply a cubic fractional delay and gain, add
independent Gaussian noise filtered by $(1,2,1)/\sqrt6$ in time,
and retain only common samples. The trigger and gain pilot adds
independent Gaussian errors with SDs 0.012 samples and 0.003 respectively
to the shot settings. It cannot observe the geology, source spectrum
or displaced coordinates. This extra instrument is an assumption of
the calibrated and joint image fits. The detector uses no pilot.

### Clock errors and identifiability

For a path of length $L$ a single travel-time observation
$t=L/c+t_0$ cannot separate speed from a clock error. At 30 m and
2,700 m/s, adding 10 µs gives exactly the same arrival as reducing
the uniform speed by about 2.43 m/s. Waveforms and paths of different
lengths can help only to the extent that the changes have different
signatures. The [normal equations with nuisance parameters](numerics.md#separating-acquisition-errors-from-material-changes)
quantify the distinction.

The [five image fits](../src/wavesleuth_devito/monitoring/imaging.py)
share $J$, the observed samples, $\lambda=0.2$, $\mu=0.02$,
unit diffusivity and a $10^{-5}$ relative normal residual tolerance.
Estimate the delay column as the negative least-squares slope of
five baseline samples in sample units, and the gain column as the
central sample. A window touching missing data or either unwritten
endpoint is excluded. Differentiating into the padded final zero
introduced a fictitious timing response in preliminary testing.
An [endpoint regression](../tests/test_crosswell.py) now perturbs
those rows and checks the profiled subspace.

| Method | Treatment of the difference |
|---|---|
| `raw` | Ordinary differential inversion |
| `calibrate` | Subtract predicted drift from the two pilot readings per shot |
| `joint` | Fit the residual drift around those same readings with finite penalties |
| `project` | Eliminate an unrestricted delay and gain per shot |
| `trace` | Eliminate an unrestricted delay and gain for every trace |

For `joint` use $C=\sigma^2\operatorname{diag}(s_t^{-2},s_g^{-2})$
per shot, with pilot SDs $s_t,s_g$ above. Set
$\sigma=0.015\,\mathrm{RMS}(b)\sqrt{2\,(16/6)}$ using available
baseline centres. The factor two accounts for differencing and 16/6
is the squared DC gain of the noise filter. This working scale
approximates low-frequency noise and ignores errors in the fitted
basis. The [sampling checks](verification.md#what-does-one-reconstructed-value-measure)
show why a conditional error bar cannot absorb arbitrary model errors.

For a 15 m/s change, the [tangent visibility test](../benchmarks/results/monitoring/visibility.csv)
finds the closest global delay in sample units by scalar least
squares. A compact plume resembles 0.064 samples and a broad change
0.427. Projecting out shot timing and gain retains 43.7% and 6.44%
of their respective tangent energies. Per-trace projection retains
10.8% and 0.89%. Near alignment can cost most of the information
even when the penalised system has a unique solution.

In the [controlled fits](../benchmarks/results/monitoring/drift.csv)
a 0.1-sample delay alone produced a false peak of 5.97 m/s.
Peaks here measure the largest absolute speed error of either
sign on an unchanged medium. At 0.01 and 0.5 samples the peaks
were 0.585 and 32.47 m/s. A 2% gain
alone produced 36.04 m/s. With delay 0.1 and a real broad change
the per-trace fit estimated a mean delay of 0.314, assigning part
of the rock response to the clock. The gain column below measures
$\langle\widehat{\Delta c},\Delta c\rangle/\|\Delta c\|^2$ for
this broad change. The last two columns use medians over 16 separate
draws of **all** nominal errors.

| Method | False peak at 0.1 samples (m/s) | Broad recovery gain at 0.1 | Null peak, mixture (m/s) | Broad relative error, mixture |
|---|---:|---:|---:|---:|
| Raw | 5.97 | 1.166 | 34.71 | 0.749 |
| Calibrate | 5.36 | 0.959 | 11.77 | 0.398 |
| Joint | 1.39 | 0.939 | 7.57 | 0.323 |
| Project | 0.17 | 0.775 | 7.81 | 0.404 |
| Per trace | 0.14 | 0.512 | 6.19 | 0.495 |

The noisy independent pilot can hurt when the only error is a pure
delay. Per-trace fitting helps on unchanged records and damages
extended changes. Even the joint estimator had median relative
error 0.978 for a **compact** 15 m/s feature with mixed errors.
The nominal scan detected all 250 separate 15 m/s plume trials.
That success does not imply reliable amplitude recovery.

### Reading the seven repeat surveys

![Synthetic monitoring sequence with observations withheld at low coverage](../benchmarks/results/monitoring/history.png)

The [sequence](../benchmarks/results/monitoring/history.csv) shares
one noisy day-zero baseline. The command writes each pair to disk,
reloads only [public measurements](schema.md#crosswell-records-and-decisions)
and saves a decision and diagnostic estimate before scoring against
the prescribed field. The top row is available to the evaluator only.
Each later image fits a difference from day zero independently.
No temporal regulariser or estimate of fluid motion is used.

Days 1 and 2 were unchanged. On day 2, adding 0.1 samples of drift
and 2% gain raised raw RMSE to 8.86 m/s. Joint fitting reduced it
to 1.44 m/s. Day 3 was detectable only under the nominal calibration.
The [conservative test](verification.md#calibrating-change-detection)
therefore abstained. The growing and migrating feature on days 5
and 7 and two features on day 9 were detected. A single scan maximum
cannot enumerate features. On day 12 only 27% of the record remained.
The deliberate loss of coverage precluded an image despite a real
extensive change. The seven visits illustrate behaviour, and are
excluded from calibration and rate estimates.

The [replay commands](../README.md#monitor-a-changing-reservoir) use
native reconstruction. For this figure, add `--acquisition devito` to
`monitor-demo` to use the independent forward implementation. See the
[model mismatch controls](verification.md#testing-the-inverse-crime)
and [active acquisition study](#choosing-the-next-crosswell-source)
for effects of prior information and measurement budgets.

## Choosing the next crosswell source

[`SensitivityDesign`](../src/wavesleuth_devito/active.py) answers a
sequential question. Given the paired traces collected so far, which
unused source would best distinguish changes still plausible under
the design model? Construct it from the public `ForwardConfig` with
all candidate shots, reference speed, possible centres, spatial widths,
speed scale, difference noise level and optional active mask. Pass
`next_source(records)` a mapping from acquired source indices to
monitor-minus-baseline arrays of shape (time, receiver). It returns
the next index. `estimate(records)` gives the model average, centre
probabilities and all source scores. A complete receiver gather is
required at each acquired position. For both simulated and measured
inputs, restrict the model responses, gain and timing modes, and
observations to `[3:-3]` in time. This excludes both unwritten
endpoints and keeps two recorded neighbours on each side for cubic
shifts below one sample. Differentiating across the padded last
sample would introduce spurious timing information.

The design prior supposes one local feature. Choose its centre $k$
uniformly, and its signed amplitude $a$ from a standard normal.
For a Gaussian bell $g_k$ of unit peak and speed scale $s_c$, use
$v_k=2s_c g_k/c_0^3$ on active cells so that $\delta m=a v_k$
represents a speed change $-a s_c g_k$ to first order. For each
candidate source $i$, remove the span of its predicted baseline and
sample derivative with an orthogonal projector $P_i$. This allows a
small independent gain and timing error per source. Compute columns
$f_{ik}=P_i J_i v_k/\sigma$ with native tangents. Assume independent
Gaussian difference noise with standard deviation $\sigma$ before
projection. On the retained subspace the noise then has unit variance.

For acquired shots only, define $p_k=1+\sum_i\|f_{ik}\|^2$ and
$b_k=\sum_i f_{ik}^T\delta d_i/\sigma$. Completing the square gives
conditional mean $u_k=b_k/p_k$ and variance $1/p_k$ for $a$. Integrating
out the amplitude gives centre weights
$w_k\propto p_k^{-1/2}\exp(b_k^2/(2p_k))$. For a proposed source,
two possible models predict Gaussian records with equal covariance.
Their Kullback–Leibler divergence is half the squared distance between
their whitened predictions. Average over two independent posterior
draws to obtain the score

$$
U_i = \sum_k w_k\|f_{ik}\|^2(1/p_k+u_k^2)
      -\left\|\sum_k w_k u_k f_{ik}\right\|^2 .
$$

Maximise $U_i$ over unused shots. The $1/p_k$ part measures amplitude
uncertainty within centres. The rest measures disagreement across
centres. Both can increase the score. The criterion has no guarantee
of reducing location error. [Small-system tests](../tests/test_survey_design.py)
use finite differences, an explicit complement basis and dense
Gaussian covariances to check the weights and both score components.
They also replace unused traces with invalid values and verify that
the selected shots and final estimate are unchanged.

### Equal budgets and a failure of adaptive sampling

The [replay](../benchmarks/monitoring/acquisition.py) assumes a shared
baseline archive at 13 source depths from 8 to 32 m in 2 m increments.
Each policy can request **three monitor shots**, starting at 20 m.
Each shot yields 13 traces of 261 samples, of which 255 are used.
For each trial all policies
draw from the same noisy records. A source is selected before its
paired data become available. All use the same estimator. The geometric
policies use the original distance scores and the updated centre mean
and effective count $1/\sum w_k^2$ when needed. Fixed adds 12 and
28 m. Frozen adds 22 and 18 m by ranking the prior scores once.

Use 25 possible centres spaced every 5 m over $x=14$–34 m and
$z=10$–30 m, widths of 3.4 and 2.4 m, and $s_c=50$ m/s. The assumed
difference noise standard deviation is $\sqrt{2}$ times 1.5% of the
nominal baseline RMS. The [instrument](../src/wavesleuth_devito/monitoring/observations.py)
actually introduces temporal correlation and repeat drift. Disable
the pilot and dropouts here. Generate off-grid dipping plumes with
uniformly drawn centres in $[15,33]\times[11,29]$ m, peak decreases
12–80 m/s and horizontal widths 2.5–5 m. The displaced profile uses
a 0.5 m observation grid, unresolved background structure, source
and receiver position errors and a varying wavelet. Here `displaced`
in the acquisition tables means nominal jitter (2.2 cm source SD,
2.5 cm receiver SD, 0.1% frequency SD). The separate **detection**
stress test increases those scales to 12 cm, 15 cm and 0.4%.
Reconstruct on the nominal 1 m grid. Compare the first-order speed change to the
prescribed field sampled on that grid.

| Policy | Mean relative speed error | Mean centre error (m) | Distinct shot sequences |
|---|---:|---:|---:|
| Fixed | 0.589 | 2.72 | 1 |
| Spread | 0.581 | 2.55 | 1 |
| Opposite-best | 0.644 | 3.08 | 4 |
| Uncertainty | 0.581 | 2.55 | 2 |
| Frozen | 0.682 | 3.28 | 1 |
| Sensitivity | 0.661 | 3.18 | 23 |

In 64 paired displaced trials, the sensitivity policy increased mean
relative error by 0.080 versus spread. A 95% percentile interval from
5,000 paired bootstrap samples was [0.046, 0.119]. The two uncertainty
sequences just swapped the end shots. The [trial records](../benchmarks/results/monitoring/acquisition.csv)
explain why adaptation struggled. After one shot the model put over
95% weight on a single centre in 59 trials. In 23 of those, its mean
centre was over 4 m from truth. In 52 trials the amplitude term
accounted for over 99% of the second shot's utility. Median total
depth span was 6 m versus 24 m for spread.

The [controls and paired intervals](../benchmarks/results/monitoring/acquisition-summary.csv)
show the limits of that conclusion. With the same coarse propagation
model and fixed geometry, sensitivity still gave 0.621 versus 0.561
for spread. An ideal control deliberately sampled from the exact
linear prior and white likelihood. No first-shot estimate with over
95% weight on one centre missed by over 4 m. Mean active-region
speed RMSE was 0.111 m/s for sensitivity and 0.113 m/s for spread,
with a paired difference interval spanning zero. Under displaced
acquisition a broad 30 m/s change gave relative error 0.904 for
sensitivity. The ranking reversed on unchanged media, where the
mean apparent peak was 3.77 m/s for sensitivity and 4.84 m/s for
spread. For plume imaging favour spread on this geometry. Treat
the centre weights as design assumptions, never as detection confidence.

The shared estimator caches 13 nominal predictions and 325 shot
tangents, or 663 single-field wave passes. No additional propagation
is needed for decisions. Median serial replay of the adaptive policy
on displaced trials took 0.72 ms on a shared machine, excluding setup
and record generation. Reproduce with the [native build](build.md#native-python-openmp-and-cuda).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.monitoring.acquisition
```
