# Population throughput and workspace limits

On the [tested laptop](../phase3/hardware.md), one 16-model CUDA batch
scored 48 shots in **3.33 ms**. With capacity limited to one model,
scoring the same 48 shots took **38.01 ms**. Four CPU workers took
**8.69 ms** distributing models. For a single model the CPU did best distributing its three
shots. The crossover depends on how often the GPU receives work.

## Experimental design

The [sweep](../../benchmarks/population.py) times the native population
API from Python. It fixes the survey and measured data before each
comparison. Each sample creates a **fresh score cache**, submits an
ordered array of distinct circular models and returns both objectives
and a stable L2 ranking. The [complete inversion](workload.md) also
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
  the order with a fixed seed. The [130 configurations](throughput.csv)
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
precision. The [separate reduction tests](reductions.md) examine
rounding near ties.

## CPU scheduling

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

The high spatial time prompted a [CPU-only repeat](throughput-controls.csv).
Raising `GOMP_SPINCOUNT` from 10,000 to 300,000 changed the spatial
median from 275.46 to 266.80 ms, with overlapping ranges. Candidate
times remained 7.58 and 7.57 ms. The large difference persisted after
removing GPU work and increasing the wait before workers sleep. These
tests isolate no single cause for the cost per join on this guest.

## Batch size and memory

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

## Components and sensitivity to the survey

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
[control](throughput-controls.csv) omitted CPU timings and ran GPU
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

## When candidate parallelism pays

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

## One large simulation or many small ones?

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
The [earlier underflow control](../phase1/benchmark.md#subnormal-arithmetic-diagnostic)
found sensitivity to handling these values. These snapshot counts
alone cannot quantify the resulting instruction cost.

## Reproduce

Use a current Release build of the native Python module with
[the Phase 3 host and CUDA flags](../phase3/comparison.md#reproduce),
setting `dir=build/phase4/cuda` in those build instructions.
Use Python 3.12, NumPy 2.4.3, pybind11 3.1.0, GCC 13.3 and NVCC
13.3.73. The measurements used the same WSL 2 machine throughout.
Use `--quick` for the six default methods or `--cpu-only` to omit CUDA.

```bash
set -eo pipefail
d="$PWD/build/phase4/pops"
mkdir -p "$d"
export PYTHONPATH="$PWD/build/phase4/cuda/native"
export OMP_NUM_THREADS=4 OMP_PLACES=threads OMP_PROC_BIND=spread GOMP_SPINCOUNT=10000
export OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
unset OMP_WAIT_POLICY OMP_THREAD_LIMIT
python benchmarks/population.py > "$d/throughput.csv"
for spin in 10000 300000; do
  GOMP_SPINCOUNT=$spin python benchmarks/population.py --quick --cpu-only > "$d/cpu-$spin.csv"
done
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu --format=csv
python benchmarks/population.py --gpu-block > "$d/gpu-block.csv"
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu --format=csv
awk 'FNR == 1 {if (NR==1) print "control," $0; next}
     {tag=FILENAME; sub(/^.*\//, "", tag); sub(/\.csv$/, "", tag); print tag "," $0}' \
  "$d"/{cpu-10000,cpu-300000,gpu-block}.csv > "$d/throughput-controls.csv"
python benchmarks/population.py --subnormals
```
