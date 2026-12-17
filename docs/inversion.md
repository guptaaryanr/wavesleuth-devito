# Recovering geometry from receiver traces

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
