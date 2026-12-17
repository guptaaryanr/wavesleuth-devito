# From a hidden circle to a score

## Follow one run

1. [cli.py](../../src/wavesleuth_devito/cli.py) sends `challenge-suite` through
   [release.py](../../src/wavesleuth_devito/release.py) to the same
   [run_challenge](../../src/wavesleuth_devito/challenge.py) used by
   `challenge`. For `circle-easy`, `make_challenge_world` starts with
   `make_demo_world`. This overrides the 70² single-source default with a
   52² unit square, three sequential crossfire shots and ten receivers.
   The world JSON contains the true medium in open mode.
2. [world.py](../../src/wavesleuth_devito/world.py) and
   [geometry.py](../../src/wavesleuth_devito/geometry.py) validate the
   fields, convert acquisition points to float32 physical coordinates and
   build an endpoint-inclusive mesh. Nodes with
   $(x-0.55)^2+(z-0.52)^2\le0.12^2$ get velocity 2.2, the rest 1.5.
   The coordinates are in consistent simulation units. Preset positions
   are literal coordinates, so changing extents can invalidate them.
3. [simulate_world](../../src/wavesleuth_devito/simulation.py) uses
   `nt=360`, `dt=0.0015`, frequency 18, spatial order 4 and a five-node
   sponge of strength 12. The challenge disables saved fields.
   The [forward contract](numerics.md) derives the emitted update, sparse
   weights, time offset and buffer layout. The compressed observation
   contains a 3 × 360 × 10 array and the input metadata. Even zero noise
   overrides are recorded in the embedded world. The noisy variant uses
   seed 20260203, 0.035 RMS noise, 0.035 gain jitter, ±1 sample timing
   jitter and zero dropout.
4. [grid_search_circle](../../src/wavesleuth_devito/inversion.py) reloads
   the NPZ, extracts the embedded world and reads the shot mode (falling
   back to trace rank). A new engine predicts the homogeneous background
   once. Inversion starts from measured traces and metadata. It does not
   read the saved velocity field to generate candidates.
5. The first 5 × 5 grid spans [0.132, 0.868] on both axes. Sweep z outside
   x, then radius and velocity. A refinement grid spans **one** previous
   step (0.184) around (0.5, 0.5), clipped to the search region. The local
   spacing is 0.046. The minimum over both levels wins, with ties going
   to the first record. Of 50 scored records, 49 need a forward solve.
   The repeated centre uses cached traces. Together with the background
   this costs 50 inversion runs or 150 shots. Include acquisition of the
   truth for **153 operator calls**.
6. The winning centre is (0.546, 0.500), radius 0.12, velocity 2.2.
   The objective is 0.407072. The reconstruction JSON contains the
   candidate list, search levels, final display map, uncertainty and
   score. The challenge renders figures, creates an HTML report, scores
   again against truth, then writes a manifest and summary. Use the
   summary for circle velocity diagnostics. The inversion's own score
   omits the predicted velocity.

## What candidate selection minimizes

Write $D$ for measured traces, $F(v)$ for predicted traces and $B$ for
the fixed background. Raw inputs are $(D,F(v))$. Differential inputs are
$(D-B,F(v)-B)$ with float32 subtraction. For layered backgrounds the
background helper preserves the layers. [scoring.py](../../src/wavesleuth_devito/scoring.py)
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
- **Mask.** [cellmask.py](../../src/wavesleuth_devito/cellmask.py) uses
  inclusive physical cell bounds on 54² nodes, no damping and 340 samples.
  Try every inactive cell in row order and keep the least mismatched
  addition even if it worsens the previous step. The five rounds cost
  36+35+34+33+32 solves, plus background. There is no prediction cache.
  The stored map depicts the first round. The chosen five cells reproduce
  truth exactly. Changing only `normalize_traces` to true (the direct
  Python function's default) reduces IoU to 0.111. The CLI and calibrated
  challenge use false.

Both parametric searches cache full target arrays per inversion, keyed by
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

[Uncertainty](../../src/wavesleuth_devito/uncertainty.py) normalizes
$\exp[-(J-J_{\min})/T]$ with an interquartile spread and fallbacks for
tiny or flat sets. It reports candidate weights and the best mismatch per
unique rounded centre. Centre effective count is $1/\sum p_i^2$.
Level maps instead use the median positive shift by default. These are
heuristic diagnostics. The last display grid may omit the actual winner.
