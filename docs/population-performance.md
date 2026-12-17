# Candidate populations and inversion costs

These component studies use the [hardware and source revisions](performance.md)
recorded with the measurements. The [matched-budget challenge](performance.md)
times the current application separately. For execution semantics see
[native sessions](architecture.md) and [search policy](inversion.md).

## Individual inversion profile

The [probe](../benchmarks/inversion/profile_inversion.py) times
`grid_search_circle` from loading a fixed NPZ through the returned
reconstruction, including engine setup, background, both levels, scores,
uncertainty and workspace disposal. It excludes creating the observation,
writing reconstruction JSON and generating reports. This is narrower
than the [challenge timer](performance.md). The fixed
observation was generated with `optimized`, no wavefield and zero noise.
Every run recovered (0.546, 0.500), radius 0.12, velocity 2.2, IoU 0.8
and relative squared mismatch 0.40706659245341315.

One fresh process per backend ran one warm-up, then five instrumented
and five uninstrumented inversions in alternating order. The
[raw trials](../benchmarks/results/inversion/workload.csv) retain outliers. Rates below use 49 uncached
candidates and 150 total shots divided by the median clean time.

| Backend | Median ms | Range ms | Candidates/s | Shots/s |
|---|---:|---:|---:|---:|
| Optimised serial | 1,103.49 | 915.76–1,122.15 | 44.4 | 135.9 |
| OpenMP, four workers per shot | 563.78 | 560.42–789.21 | 86.9 | 266.1 |
| CUDA, individual shots | 961.05 | 958.72–1,012.47 | 51.0 | 156.1 |

The following values are medians in milliseconds over the instrumented
inversions. Individual medians need not add to the median total.

| Component | Serial | OpenMP | CUDA |
|---|---:|---:|---:|
| NPZ load and engine construction | 1.25 | 1.56 | 2.11 |
| Axis generation | 0.085 | 0.071 | 0.104 |
| Rounded cache keys | 0.520 | 0.352 | 0.562 |
| Candidate world copies and validation | 4.06 | 3.67 | 4.35 |
| Velocity models including background | 8.47 | 6.92 | 8.93 |
| Native background call | 23.33 | 10.31 | 20.04 |
| Native candidate calls | 969.22 | 530.14 | 928.38 |
| Remainder of Python forward calls | 9.33 | 5.88 | 8.89 |
| Mismatch and prior evaluation | 4.39 | 3.25 | 4.65 |
| Level maps and summaries | 0.48 | 0.47 | 0.48 |
| Physical score, nearest candidate and uncertainty | 0.55 | 0.65 | 0.66 |
| Remaining search and instrumentation | 3.31 | 2.36 | 3.84 |
| **Total instrumented** | **1,026.13** | **566.70** | **984.44** |

Scoped wrappers use wall time on disjoint functions. The binding's
`last_run_ns` measures C++ model preparation, allocation of results,
reset, propagation, acquisition and any transfers and waits. Subtract
it from `ForwardTraceEngine.run` for validation, binding, wrapping the
result and copying model and metadata. The residual includes loops,
dictionary operations, subtraction, record creation, selection,
teardown and wrapper overhead. The probe checks every record against
that backend's warm-up. Wall times vary with scheduling and clocks.

Let $f$ be the median per-trial ratio of candidate C++ time to profiled
inversion time. Accelerating those calls by a factor $s$ with everything
else fixed predicts $S=1/(1-f+f/s)$. For serial $f=0.946297$, giving
**3.445×** at $s=4$ and a limiting speedup of **18.62×**. With
equal-cost candidate jobs on four workers, the two levels need at
least $\lceil25/4\rceil+\lceil24/4\rceil=13$ groups. Substituting
$s=49/13$ gives **3.281×** before contention or launch overhead.
Splitting each candidate into three independent shots changes this
granularity. Accelerating model construction or the background changes
the fraction too.

| Baseline | Candidate C++ fraction | Including background |
|---|---:|---:|
| Optimised serial | 0.946297 | 0.968207 |
| OpenMP | 0.937310 | 0.954742 |
| CUDA | 0.943056 | 0.963012 |

The candidate calls dominate this individual search. A population reduces
both launch count and transfers. For other searches, Python loops choose
trial shapes, cells and levels. Native solvers or Devito perform propagation.
This profile does not measure a comparable gain from moving the remaining
ellipse or mask policy into C++.

### Dependencies and budgets across challenges

The [recorded counts](../benchmarks/results/reference/baseline.json) also matched the
native regression. All seven challenges
subtract one background. Runs count uncached candidate models and this
background, excluding observation. Shots here count inversion only.

| Challenge | Scored | Cache hits | Runs | Shots |
|---|---:|---:|---:|---:|
| circle-easy | 50 | 1 | 50 | 150 |
| circle-noisy | 50 | 1 | 50 | 150 |
| circle-limited-angle | 50 | 1 | 50 | 100 |
| circle-radius-velocity | 225 | 0 | 226 | 678 |
| circle-radius-velocity-staged | 220 | 21 | 200 | 600 |
| ellipse-easy | 50 | 1 | 50 | 150 |
| mask-cell-easy | 170 | 0 | 171 | 513 |

## Population throughput

### Experimental design

The [sweep](../benchmarks/inversion/population.py) times the native population
API from Python. It fixes the survey and measured data before each
comparison. Each sample creates a **fresh score cache**, submits an
ordered array of distinct circular models and returns both objectives
and a stable L2 ranking. The complete inversion also
includes observation loading, background solves, refinement and physical
scoring. The measurements here isolate one population.

* The default uses 52² nodes, 96 updates (98 trace rows), three sequential
  shots, ten receivers, 16 candidates and 16 slots. Use FP32 fields,
  the fourth-order stencil, spacing one, step 0.25, Ricker frequency
  0.1875 and a six-node sponge of strength 8. The anomaly speed is 2.2
  against 1.5. CFL is 0.778. FP64 cases regenerate traces in FP64.
* Source and receiver rings of radii 5 and 6.25 surround the middle
  node. The true circle of radius 4.125 has offset (0.25, −0.625).
  Candidates sample an 8 × 8 lattice of half-integer offsets in a
  fixed permuted order. Larger populations keep all earlier candidates.
  The probe rejects duplicate rasterised masks. The serial forward
  solver supplies clean observations and background traces.
* One change at a time covers grid size, time steps, sources, receivers,
  candidate count, batch size, CPU workers and field precision. The
  CPU paths use optimised serial, OpenMP across candidates or shots,
  spatial rows within one shot, or rows across all active shots
  (hybrid). CUDA processes all candidate-shot pairs in each chunk.
* Each problem warms up every strategy once. Then five rounds shuffle
  the order with a fixed seed. The [130 configurations](../benchmarks/results/inversion/throughput.csv)
  include all five evaluation times and their median and quartiles.
  `setup_ms` measures construction of the session and fixed uploads,
  `evaluate_ms` measures the call with the candidate array, and
  `first_ms` measures both together. Each is a separate median.
  Parent solver construction, generating data, verification and
  destruction are outside those intervals.
* Evaluate through returned arrays, with no trace export. The probe
  checks the full L2 and correlation vectors against the serial
  population at $2\times10^{-13}$ absolute plus $2\times10^{-11}$ relative
  tolerance. Every L2 ranking must match exactly, including the
  independent stable sort of the returned values. Counts must agree
  with the candidate and shot budgets and there must be zero cache hits.

All 650 timed submissions passed. Maximum absolute discrepancies from
serial were 8.88e−16 for L2 and 7.77e−16 for correlation. Precision
affects both propagation and differential subtraction. Objective
accumulators use doubles in every case. Comparisons are within
precision. The [separate reduction tests](#objective-reductions) examine
rounding near ties.

### CPU scheduling

For the default population, serial took 26.79 ms. The table gives
median evaluation time in milliseconds by requested worker count.
The shots path caps its team at three. Candidate parallelism divides
16 independent models, each with three shots, among the workers.

| Strategy | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Candidates | 27.31 | 15.87 | 8.69 | 7.83 |
| Shots | 27.24 | 18.54 | 10.37 | 10.08 |
| Spatial | 29.43 | 39.83 | 255.47 | 549.41 |
| Hybrid | 28.04 | 16.44 | 14.42 | 19.59 |

Candidate parallelism at four workers delivered 3.08× serial speed,
or 77% parallel efficiency. Eight workers raised speedup to 3.42×
and reduced efficiency to 43%. At four workers spatial scheduling
makes two team joins per step for each of 48 shots, or 9,216 joins.
Hybrid shares those joins across all 48 jobs, requiring 192. The
independent shot and candidate loops can finish a shot without a
team join per step.

The high spatial time prompted a [CPU-only repeat](../benchmarks/results/inversion/throughput-controls.csv).
Raising `GOMP_SPINCOUNT` from 10,000 to 300,000 changed the spatial
median from 275.46 to 266.80 ms, with overlapping ranges. Candidate
times remained 7.58 and 7.57 ms. The large difference persisted after
removing GPU work and increasing the wait before workers sleep. These
tests isolate no single cause for the cost per join on this guest.

### Batch size and memory

For the default 16 candidates, this table changes only the requested
capacity. CPU numbers use candidate scheduling with up to four workers.
A single slot still groups the three source shots on CUDA. Rates count
completed evaluations of unique models and their source simulations
per second of `evaluate_ms`.

| Slots | Chunks | Workspace KiB | CPU ms | CUDA ms | CUDA models/s | CUDA shots/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 120.4 | 26.73 | 38.01 | 421 | 1,263 |
| 2 | 8 | 205.8 | 14.70 | 19.46 | 822 | 2,467 |
| 4 | 4 | 376.7 | 9.19 | 9.12 | 1,754 | 5,262 |
| 8 | 2 | 718.6 | 9.21 | 4.84 | 3,303 | 9,910 |
| 16 | 1 | 1,402.2 | 8.69 | 3.33 | 4,803 | 14,410 |

At four slots the interquartile intervals overlap, CPU [8.72, 12.27] and CUDA
[8.65, 12.35] ms. At eight slots they separate, CPU [7.70, 11.55]
and CUDA [4.66, 5.42] ms. Larger batches amortise launch, transfer
and synchronisation costs. CPU candidate scheduling already has
enough independent work to fill four workers at four slots.

For $N$ grid nodes, $G$ shots, $R$ receivers, $T$ time samples and
$b$ bytes per field scalar, each slot budgets

$$b[(1+2G)N+GTR+4]+16$$

bytes. This includes a mass plane, two planes per shot, trace data,
four material parameters and two double scores. For the default case,
87,504 bytes per slot plus 35,772 fixed bytes gives the reported
1,435,836 bytes at 16 slots. `workspace_bytes` is the native numerical
budget. It excludes the parent solver, runtime, caller arrays, score
cache and temporary host metadata. The GPU allocates these numerical
buffers on the device. A cap below the default forces smaller chunks.

| Cap KiB | Effective slots | Chunks | Workspace KiB | CPU ms | CUDA ms |
|---:|---:|---:|---:|---:|---:|
| 256 | 2 | 8 | 205.8 | 14.83 | 19.81 |
| 512 | 5 | 4 | 462.2 | 13.23 | 11.03 |
| 1,024 | 11 | 2 | 974.9 | 9.89 | 5.23 |

The cap limits memory even when 16 slots were requested. Five slots
divide 16 requests into 5, 5, 5 and 1. With static scheduling, the
busiest worker must handle seven models across those four chunks.
Four slots assign four models to each worker.
The smaller four-slot CPU configuration was faster.

At 16 slots the GPU uploads 35,768 fixed bytes at setup. Each
submission transfers 256 bytes of parameters to the device, then
returns 256 bytes of scores plus four status bytes. The equivalent
full FP32 traces would occupy 188,160 bytes. At one slot the 16
status flags raise the return payload to 320 bytes. Neither run
copies wavefields to the host.

### Components and sensitivity to the survey

All times below are median milliseconds. CPU component timers use
wall time including team costs. CUDA events bracket operations on
one stream, including any gaps between kernels. Preparation builds
models and clears fields. Propagation includes injection and sampling.
The objective forms both metrics. Transfer covers evaluation uploads,
score copies and flags. Host key construction, budget checks, sorting,
cache insertion and returning arrays are included in evaluation.
Individually computed medians need not sum to the median total.

| Method | Session setup | Prepare | Propagate | Objective | Transfer | Evaluate | Setup + evaluate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Serial | 0.061 | 0.212 | 26.411 | 0.089 | 0 | 26.792 | 26.850 |
| Candidates, 4 workers | 0.087 | 0.330 | 7.993 | 0.138 | 0 | 8.689 | 8.809 |
| CUDA | 0.392 | 0.096 | 2.645 | 0.110 | 0.155 | 3.331 | 3.735 |
| CUDA, one slot | 0.369 | 0.569 | 31.859 | 1.831 | 2.812 | 38.015 | 38.492 |
| CUDA, 128 receivers | 3.945 | 0.060 | 9.302 | 3.183 | 0.298 | 14.237 | 17.984 |

Timing applications that alternate CPU and GPU strategies produced
large changes even in small, fixed-size CUDA operations. A second
[control](../benchmarks/results/inversion/throughput-controls.csv) omitted CPU timings and ran GPU
trials together, retaining the CPU reference for each new problem.
The next table shows both schedules. Each row changes one default.

| Change | Serial | Candidates, 4 workers | CUDA interleaved | CUDA grouped |
|---|---:|---:|---:|---:|
| Default | 26.792 | 8.689 | 3.331 | 2.699 |
| 32² nodes | 7.745 | 2.979 | 6.866 | 2.199 |
| 104² nodes | 390.347 | 102.850 | 38.469 | 3.686 |
| 48 updates | 20.858 | 6.296 | 6.481 | 1.213 |
| 192 updates | 40.411 | 11.776 | 20.114 | 3.785 |
| 1 source | 9.257 | 3.124 | 7.190 | 2.249 |
| 6 sources | 55.825 | 17.627 | 17.324 | 3.175 |
| 1 receiver | 27.091 | 7.550 | 10.261 | 1.901 |
| 128 receivers | 29.231 | 8.231 | 14.237 | 2.374 |
| FP64 fields | 22.216 | 8.061 | 65.167 | 7.556 |

For 104² the CUDA median changed by a factor of 10.44. Grouping
submissions also reduced the 128-receiver objective from 3.18 to
0.29 ms. `nvidia-smi` sampled 210 MHz SM and 405 MHz memory clocks
before the grouped process and 2,370 MHz and 7,001 MHz after it.
Boost, scheduling, thermal state and the display load could all vary.
Two clock samples cannot identify the operating point of an individual
trial. The controls show why a hardware-independent crossover estimate
would be misleading.

### When candidate parallelism pays

Hold capacity at 16 and change the length of the candidate prefix.
CPU times use the lowest median with up to four workers. The final two
columns use the serial winner and centre error in grid spacings.

| Models | Best CPU ms | CUDA interleaved ms | CUDA grouped ms | L2 | Centre error |
|---:|---:|---:|---:|---:|---:|
| 1 | Shots 1.149 | 5.828 | 1.548 | 0.8170 | 2.971 |
| 2 | Shots 1.572 | 6.171 | 1.732 | 0.8170 | 2.971 |
| 4 | Candidates 2.268 | 7.334 | 1.636 | 0.4585 | 2.253 |
| 8 | Candidates 4.306 | 7.936 | 1.965 | 0.4585 | 2.253 |
| 16 | Candidates 8.689 | 3.331 | 2.699 | 0.1528 | 1.152 |

The first lower CUDA median appears at 16 models when interleaved
and four when grouped. With one or two candidates there are more
shots than models to distribute. The improving centre estimates
result from testing additional geometries. Changing the execution
strategy alone left the ranking unchanged.

### One large simulation or many small ones?

Fix one shot per model, ten receivers and 96 updates. Each row
computes exactly 16,613,376 spatial updates. Fit every model in
one batch. Acquisition, model construction and objective work vary
with population. CPU methods request four workers.

| Grid | Models | Candidates ms | Spatial ms | Hybrid ms | CUDA interleaved ms | CUDA grouped ms | Subnormal samples |
|---|---:|---:|---:|---:|---:|---:|---:|
| 52² | 64 | 11.144 | 342.667 | 17.012 | 12.119 | 2.125 | 12,757 |
| 104² | 16 | 39.496 | 141.294 | 42.247 | 17.187 | 3.038 | 120,361 |
| 208² | 4 | 16.342 | 41.972 | 24.005 | 13.342 | 2.603 | 73,301 |
| 416² | 1 | 19.410 | 14.625 | 14.801 | 11.529 | 2.482 | 18,307 |

Spatial scheduling beat candidate scheduling only on the single
416² model, where the latter uses one worker. GPU batching kept the
grouped medians within 2.13–3.04 ms across these shapes. For 416² the
interleaved CUDA evaluation beat the spatial CPU time, but including
session setup reversed the medians to 15.16 and 14.74 ms respectively.

The CPU slowdown at 104² motivated a separate untimed replay with
the optimised single-model solver. Every row saved 2,249,728 FP32
samples across 13 frames per model. The final column counts nonzero
magnitudes below the smallest positive normal value. Their highest
incidence coincided with the largest serial time, 138.89 ms at 104².
The [underflow control](propagation-performance.md)
found sensitivity to handling these values. These snapshot counts
alone cannot quantify the resulting instruction cost.

## Activity and memory

The [individual trace](../benchmarks/results/inversion/workload-cuda.csv) and [population traces](../benchmarks/results/inversion/activity.csv)
cover a single inversion each. All include one ordinary three-shot
background solve, 49 uncached candidates and one cache hit. The original
individual path brings the predictions back to Python for scoring.
With one population slot, each stencil
launch already advances three shots. With 25 slots, it advances 75
and then 72 independent shots for successive levels.

| Population slots | Chunks | All kernels | Stream waits | Uploaded bytes | Returned bytes | Stencil ms | Acquisition ms | Objective ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Individual | — | 107,450 | 102 | 553,680 | 2,160,400 | 144.88 | 172.87 | CPU |
| 1 | 49 | 37,331 | 54 | 124,176 | 44,188 | 40.81 | 47.40 | 18.81 |
| 5 | 10 | 9,329 | 15 | 124,176 | 44,032 | 22.91 | 17.47 | 5.93 |
| 25 | 2 | 3,585 | 7 | 124,176 | 44,000 | 14.58 | 6.55 | 1.19 |

These are sums of kernel durations from Nsight Systems, including
the background. Each chunk launches one model kernel, 358 pairs of
update and recording kernels and one score reduction. The background
adds 2,149 kernels. CUDA stream synchronisations include setup and
validation. The phase with 25 slots has only two explicit waits for
candidate work. Host copies from pageable memory can also block.

Of the 44,000 returned bytes, 43,208 belong to the background. Only
784 bytes of descriptors go up and **792 bytes** of score pairs and
flags come back during the two candidate submissions. The other
uploads are 23,696 bytes for the original solver and model plus
99,696 bytes for persistent population data.

Within each chunk, measure from the first step start through the last
recording kernel end. The sum of those intervals fell from 362.87 to
91.83 to 23.89 ms across the three capacities. The fraction occupied
by the kernels rose from 23.0% to 36.3% to 58.9%. This fraction excludes
time between chunks. The 25-slot trace had 22.33 ms of kernel execution
in 60.15 ms from the first background kernel to the final reduction.
Profiling adds overhead, especially when launches are frequent.

A separate [device monitor](../benchmarks/results/inversion/utilization.csv) sampled `nvidia-smi`
every 100 ms during 102 fresh searches in 4.03 s. The 37 device-wide
GPU utilisation readings had median 55% and range 14–59%. Peak reported
memory use was 1,435 MiB including other GPU users. Driver sampling
windows can overlap. Neither this figure nor timeline activity measures
SM occupancy or memory bandwidth. The [counter access
limits](performance.md) still apply.

### Peak memory

Each [measurement](../benchmarks/results/inversion/memory.csv) used a fresh Linux process and the
[throughput survey](performance.md) with 16 models. Only grid size,
strategy and capacity changed. Host columns are the process resident
high-water marks after scoring, including Python, the original solver,
inputs and any CUDA runtime. Device growth is the decrease in free
device memory from before session construction to the lower of two
readings, just after construction and after scoring. The numerical
buffers stay allocated throughout. All figures are MiB.

| Grid | Slots | Workspace budget used | CPU peak RSS | CUDA process peak RSS | Device growth |
|---|---:|---:|---:|---:|---:|
| 52² | 1 | 0.12 | 41.57 | 146.39 | 0 |
| 52² | 4 | 0.37 | 42.09 | 146.23 | 0 |
| 52² | 16 | 1.37 | 42.93 | 146.33 | 0 |
| 384² | 1 | 4.54 | 52.99 | 149.45 | 4 |
| 384² | 4 | 16.38 | 65.27 | 149.45 | 20 |
| 384² | 16 | 63.77 | 112.60 | 149.37 | 66 |

Driver allocation granularity and reuse obscure small changes. A zero
reading is consistent with using previously reserved space. The device
readings returned to their initial values after session deletion in
every case. They cannot detect transient driver allocations. Provision
headroom beyond the numerical workspace. For the actual 360-sample
inversion, 25 slots used 3,073,300 bytes of numerical workspace.

The [runtime samples](../benchmarks/results/inversion/runtime.csv) contain
the wall time and device intervals for repeated batched inversions. Device
events can include gaps. A sampled utilisation percentage cannot resolve
individual kernels.

## Objective reductions

**Use FP64 totals for both objectives, even with FP32 wavefields.**
All tested summation orders preserved the full initial `circle-easy`
ranking. When five candidates differed by just a few representable
velocity increments, FP32 accumulation changed the raw correlation
winner. Stable sorting resolves exact ties reproducibly, but a rounding
error can also create a tie.

### Isolating the sums

The [driver](../benchmarks/inversion/reductions.py) generated the observation,
homogeneous background and 25 initial candidates with the serial native
FP32 solver. Each gather set contains 3 shots × 360 times × 10 receivers.
It passed the same samples to [Python scoring](../src/wavesleuth_devito/scoring.py)
and an [independent CUDA probe](../benchmarks/inversion/reductions.cu), once raw
and once after FP32 background subtraction. Both used the full time axis
without channel normalisation or parameter penalties.

The probe forms products and residuals in FP64. Each addition rounds the
running sum to the chosen precision. The [final formulas](inversion.md)
always use FP64. This isolates accumulation and ordering with propagation
held fixed. One block handles each candidate. A single lane traverses
samples in storage order. The 32- and 256-lane variants stride through
flattened samples, then halve the number of partial sums at each tree
stage. The 128-lane variant follows the solver's channel order, summing
times within each shot and receiver before the tree. Here only 30 lanes
have channels. Relaunching the probe in a second process reproduced the
scores exactly.

### Results

The [CSV](../benchmarks/results/inversion/reductions.csv) records maximum absolute differences from Python,
stable rank changes and exact tie counts. Candidate indices start at zero.
For the initial differential L2 objective the winner was index 12, with
a 0.4701 gap to second place.

| Order | Worst error with FP32 totals | Worst error with FP64 totals |
| --- | ---: | ---: |
| Flat, 1 lane | 9.19e-5 | 2.56e-13 |
| Flat, 32 lanes | 9.52e-6 | 4.26e-14 |
| Flat, 256 lanes | 8.95e-6 | 7.11e-15 |
| Channels, 128 lanes | 3.54e-5 | 2.84e-14 |

The stress case fixed the centre at (0.5, 0.5) and radius at 0.12.
Rows 0 through 4 use the five consecutive FP32 velocities centred on
2.2, spaced by about 2.38e-7. Python's raw correlation scores placed
row 1 ahead of row 0 by 3.52e-9. The table shows how many rows
shared the minimum score before stable tie-breaking.

| Order | FP32 winner | Rows tied for minimum in FP32 | FP64 winner |
| --- | ---: | ---: | ---: |
| Flat, 1 lane | 3 | 2 | 1 |
| Flat, 32 lanes | 1 | 1 | 1 |
| Flat, 256 lanes | 0 | 4 | 1 |
| Channels, 128 lanes | 0 | 2 | 1 |

FP64 preserved all ranks in this study. These are numerical differences
for fixed sampled traces. They do not establish that such small physical
velocity differences can be resolved from measurements.

### Production checks

With `--verify-solver` and the default CUDA contraction setting, the
production batch solver returned exactly the same raw traces as the
serial generator for all four populations. Both objectives agreed
exactly with the probe's FP64 channel sums, including all rank positions.
The solver used batches of eight, extracted all predictions on the first
call and ranked the same cached candidates by correlation on the second.

[Direct tests](../tests/test_batch_objective.py) compare the selected raw
traces to serial propagation. They then score those returned traces in
Python to separate reduction errors from wavefield differences. The main
matrix checks a window, per-channel normalisation, both field precisions,
both metrics, prior penalties, cached metric changes and stable duplicate
ranking. It allows relative score error 2e-12 plus absolute error 2e-14
on 390 retained samples. Separate controls cover a one-ULP residual,
opposite signals, zero and sub-threshold norms, background subtraction
before promotion and a signal beyond the first 128 channels. Four
additional cases check masks next to a rounding boundary and circles
that miss every grid node. Run `python -m pytest tests/test_batch_objective.py` with OpenMP and CUDA
enabled.

## Reproduction

Use the [strict CUDA build](build.md) with OpenMP and Python and put
`nvcc` and `nsys` on `PATH`. Run these blocks in order. The first profiles
the individual search. For the recorded individual timings use the driver
from `7d52cbc` with the installed Python source and extension from `031a8a9`.
The current checkout also supports this unbatched path.

```bash
set -eo pipefail
d="$PWD/runs/benchmarks/inversion"
mkdir -p "$d"
export PYTHONPATH="$PWD/build/cuda/native" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_PROC_BIND=spread OMP_PLACES=threads GOMP_SPINCOUNT=10000 OMP_DYNAMIC=false
unset OMP_WAIT_POLICY
for backend in optimized cuda openmp; do
  if [ "$backend" = openmp ]; then
    OMP_NUM_THREADS=4 python -m benchmarks.inversion.profile_inversion "$backend"
  else
    taskset -c 0 python -m benchmarks.inversion.profile_inversion "$backend"
  fi
done | awk 'NR==1 || $0 !~ /^backend,/' > "$d/workload.csv"
for backend in cuda-baseline cuda; do
  nsys profile --sample=none --cpuctxsw=none --trace=cuda --force-overwrite=true \
    -o "$d/$backend" python -m benchmarks.inversion.profile_inversion "$backend" --once
  nsys export --type=sqlite --force-overwrite=true -o "$d/$backend.sqlite" "$d/$backend.nsys-rep"
  python -m benchmarks.inversion.profile_inversion "$backend" --sqlite "$d/$backend.sqlite" > "$d/$backend-profile.csv"
done
awk 'NR==1 || $0 !~ /^backend,/' "$d"/{cuda-baseline,cuda}-profile.csv > "$d/workload-cuda.csv"
```

The population sweep varies one input at a time. Use `--quick` for a
single survey and `--cpu-only` for CPU strategies. The reduction study
requires a CUDA compiler and the strict solver.

```bash
export OMP_NUM_THREADS=4 OMP_PLACES=threads OMP_PROC_BIND=spread GOMP_SPINCOUNT=10000
export OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
unset OMP_WAIT_POLICY OMP_THREAD_LIMIT
python -m benchmarks.inversion.population > "$d/throughput.csv"
for spin in 10000 300000; do
  GOMP_SPINCOUNT=$spin python -m benchmarks.inversion.population --quick --cpu-only > "$d/cpu-$spin.csv"
done
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu --format=csv
python -m benchmarks.inversion.population --gpu-block > "$d/gpu-block.csv"
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu --format=csv
awk 'FNR == 1 {if (NR==1) print "control," $0; next}
     {tag=FILENAME; sub(/^.*\//, "", tag); sub(/\.csv$/, "", tag); print tag "," $0}' \
  "$d"/{cpu-10000,cpu-300000,gpu-block}.csv > "$d/throughput-controls.csv"
python -m benchmarks.inversion.population --subnormals
nvcc -std=c++20 -O3 -arch=sm_89 --fmad=false benchmarks/inversion/reductions.cu -o "$d/reductions"
python -m benchmarks.inversion.reductions "$d/reductions" --verify-solver > "$d/reductions.csv"
```

Run activity and memory studies with a lower spin count. The scripts extract
CSV summaries from transient profiler databases. Raw profiles can be large.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_DYNAMIC=false
export OMP_PROC_BIND=spread OMP_PLACES=threads GOMP_SPINCOUNT=1000
for mode in memory runtime utilization; do
  python -m benchmarks.inversion.profile_batch "$mode" > "$d/$mode.csv"
  head -2 "$d/$mode.csv"
done
for slots in 1 5 25; do
  nsys profile --sample=none --cpuctxsw=none --trace=cuda --force-overwrite=true \
    -o "$d/$slots" python -m benchmarks.inversion.profile_batch once --slots "$slots" > "$d/nsys-$slots.log" 2>&1
  nsys export --type=sqlite --force-overwrite=true -o "$d/$slots.sqlite" "$d/$slots.nsys-rep" >> "$d/nsys-$slots.log" 2>&1
  python -m benchmarks.inversion.profile_batch trace --slots "$slots" --sqlite "$d/$slots.sqlite" > "$d/$slots.csv"
done
awk 'NR==1 || $0 !~ /^slots,/' "$d"/{1,5,25}.csv > "$d/activity.csv"
```

For the independent [Devito cost profile](../benchmarks/results/reference/profile.json),
start with an empty temporary directory and a serial Devito JIT. One cold
circle challenge precedes three warm trials per case. The profile includes
a reused-engine comparison on 52² and 512² grids. Its stored HTML timing
includes a separate figure pass at the recorded revision.

```bash
mkdir -p "$d/jit"
TMPDIR="$d/jit" DEVITO_LANGUAGE=C OMP_NUM_THREADS=1 python -m benchmarks.inversion.profile_devito > "$d/profile.json"
```
