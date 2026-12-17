# Circle localisation at a fixed and expanded budget

The batched GPU search was **11.84× faster** than the individual
optimised CPU search on the [test laptop](../phase3/hardware.md).
The complete challenge including report generation sped up by
**1.30×**. With the time saved, three refinements on the same
5 × 5 search grid reduced centre error from **0.02040 to 0.00175**.
Every execution method recovered the same centre at a fixed budget.

## Default challenge

Warm median wall times in milliseconds compare three timer boundaries.
Each speedup uses the corresponding individual CPU median.

| Execution | Fixed-data search | Search speedup | Observation + inversion | Whole challenge | Whole speedup |
|---|---:|---:|---:|---:|---:|
| Individual CPU | 889.06 | 1.00× | 930.37 | 2,524.32 | 1.00× |
| Individual CUDA | 1,022.76 | 0.87× | 1,073.69 | 2,712.85 | 0.93× |
| CPU over candidates | 263.53 | 3.37× | 293.64 | 2,162.52 | 1.17× |
| Batched CUDA | 75.06 | 11.84× | 83.43 | 1,946.09 | 1.30× |

Batching on the GPU gave **13.62×** the individual CUDA search speed.
In the batched challenge a median 1,861 ms per trial fell outside the
observation and inversion timer. This includes four plots, reporting,
world and summary output, and cleanup. Together they dominated elapsed
time even with warm imports.

All four methods selected (0.546, 0.500), attaining intersection over
union (IoU) 0.800 and budgeted score 71.96. The winning objective
was 0.40706659245341315 and the runner-up scored 0.8294089032852848.
The [50 records](challenge-ranks.csv) retained exactly the same ranks.
Maximum absolute objective differences against individual CPU were
zero for individual CUDA, 2.13 × 10⁻¹⁴ for OpenMP and 2.84 × 10⁻¹⁴
for batched CUDA. The maximum absolute trace difference was zero for
the observations, backgrounds and all 529,200 replayed prediction
samples per method. The two population methods each needed two batches.

## Spending the time saved

These are fixed-data searches. Each row reports joint search width per
axis, additional refinement count, model solves including background,
final centre spacing and the same physical results for CPU and GPU.

| Width | Refinements | Solves | Spacing | Centre error | IoU | Objective | Score | CPU ms | Batched GPU ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 1 | 50 | 0.046 | 0.020396 | 0.80000 | 0.407067 | 71.96 | 889.06 | 75.06 |
| 5 | 2 | 74 | 0.0115 | 0.008078 | 0.92623 | 0.145745 | 82.84 | 1,319.06 | 60.88 |
| 5 | 3 | 98 | 0.002875 | 0.001754 | 0.95833 | 0.078367 | 84.22 | 1,740.15 | 64.79 |
| 9 | 1 | 162 | 0.0115 | 0.009394 | 0.90244 | 0.147733 | 73.40 | 2,884.98 | 104.07 |
| 13 | 1 | 338 | 0.005111 | 0.001197 | 0.95833 | 0.078367 | 65.03 | 6,115.34 | 170.59 |
| 17 | 1 | 578 | 0.002875 | 0.002971 | 0.98319 | 0.003597 | 48.29 | 10,535.86 | 268.97 |

The [original GPU trials](challenge-times.csv) for one refinement fell
from 92.32 ms to 46.31 ms between first and last, making the extra work
appear cheaper. An [order control](challenge-control.csv) warmed each
width-five case once and timed all six permutations of one, two and
three refinements. Each case appeared twice in each position. Medians
were **47.74, 61.90 and 66.92 ms** respectively. The observed drift
makes small timing differences unreliable. Even the slowest 98-solve
GPU trial finished within the default individual CPU search time.

At 98 solves the winner was (0.55175, 0.520125). This gave the best
budgeted score of the cases tested. The 9 × 9 search had the same final
spacing as two 5 × 5 refinements, yet the true x coordinate lay outside
its refinement interval [0.454, 0.546]. The 13 × 13 winner was closer
to truth than the 98-solve winner, but both rasterised to the same
mask and yielded identical receiver samples.

The 17 × 17 search improved IoU further, yet worsened centre error
compared with 13 × 13. Its 577 unique parameter keys gave 559 distinct
masks. Parameter resolution can exceed what this material grid can
distinguish. All expanded searches preserved ranks, with maximum
absolute objective change below 1.71 × 10⁻¹³ and zero difference in
the winning predicted traces. The changes in accuracy came from
evaluating more centres with the existing search. This noise-free,
known-radius example gives no estimate of robustness under model
error or measurement noise.

## Experiment

Run the existing `circle-easy` challenge with four choices of execution.
The individual paths use one optimised CPU core or CUDA for each model
and the original Python candidate loop. The other paths submit one
population per level to four OpenMP workers over candidates or to CUDA
with capacity for 25 candidates. The survey and forward recurrence
stay fixed. The true centre is (0.55, 0.52) in a unit square, with
known radius 0.12 and known speed 2.2 in a background of 1.5.
The estimator receives three noise-free shots, 360 time samples per
shot and ten receivers. Only the centre is unknown.

The joint search starts with 5 × 5 centres. It ranks them by
[differential L2](method.md#objective) and places another 5 × 5 grid
across one coarse spacing around the winner. The default requests 50
scores and reuses the centre of the refinement grid. This leaves
49 candidate solves and one background solve, each with three shots.
Generating the observation takes a further three shots outside the
inversion budget. For the expanded searches, vary just the number of
refinements or the number of centres along each axis. Count distinct
circle masks separately from the eight-decimal parameter cache. A
finer search can produce centres that are indistinguishable on the
52 × 52 wave grid.

## Checks and timing

* Require exact numerical agreement of all float32 observations,
  backgrounds and replayed predictions with the serial reference in
  the strict build. Replay all 49 unique default models and the winner
  for each expanded search. Extraction uses a fresh workspace outside
  the timers. The CSV includes SHA-256 of C-order prediction bytes.
* Recompute the objective from raw traces after float32 background
  subtraction. Check every reported score against individual CPU
  evaluation and every replay against its reported objective with
  absolute and relative tolerances of `5e-11`. A sequential sum of
  10,800 nonnegative terms has first-order relative rounding bound
  about `1.2e-12` in double. This margin covers two such sums,
  division and changes in reduction order across implementations.
* Require identical candidate sequences, stable ranks including ties
  and winners. Check the physical score and counts independently
  against the saved challenge summary and native counters. The
  [budgeted score](../../src/wavesleuth_devito/scoring.py) here is
  $100\,\mathrm{IoU}-20e/\sqrt 2-0.08N-3.75$ for Euclidean centre
  error $e$ and inversion model count $N$. Elapsed time carries no
  score penalty.
* Measure the whole `run_challenge` call with a monotonic host clock,
  including output cleanup, world, observation, inversion, plots,
  HTML and scoring. Retain its shorter internal observation plus
  inversion timer too. Separately time `grid_search_circle` on one
  fixed optimised observation NPZ including the file read and all
  search setup, without writing a reconstruction. This matches
  [the original profiling boundary](workload.md).
* Each method runs in a fresh process. Discard one warm-up per
  default timer then take medians of three challenges and five
  searches. The extended cases follow the default searches in the
  same warmed process with three trials each. Trials are sequential
  and unrandomised. Small differences can reflect clock and load
  variation.

## Reproduction

Use the [local CUDA environment](../phase3/hardware.md) and a Release
build of `wavesleuth_native` with OpenMP, CUDA and Python enabled,
`-O3 -march=native -DNDEBUG` for C++, architecture 89 and CUDA FMA
disabled. The [benchmark](../../benchmarks/challenge_batch.py)
pins single-threaded hosts to logical CPU 0 with `taskset` and lets
OpenMP spread four threads over the available hardware threads.
OpenBLAS has one thread. The script sets `GOMP_SPINCOUNT=10000`,
disables OpenMP dynamic teams and unsets `OMP_WAIT_POLICY`.

```bash
export PYTHONPATH="$PWD/build/phase4/cuda/native:$PWD/src"
python benchmarks/challenge_batch.py --directory build/phase4/challenge
python benchmarks/challenge_batch.py --directory build/phase4/challenge --control
```

The output directory holds each final challenge report and its
artifacts, the fixed observation, replay arrays, [summary](challenge.csv),
[individual times](challenge-times.csv) and [default ranks](challenge-ranks.csv).
Ranks are one-based and stable over the concatenated level records.
Use `--quick` with a separate output directory for one default trial
per method.
