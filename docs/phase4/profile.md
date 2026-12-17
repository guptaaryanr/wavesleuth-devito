# From GPU activity to challenge runtime

The main gain came from scheduling many jobs per kernel launch.
On the [test machine](../phase3/hardware.md), the [Phase 3 kernel
study](../phase3/performance.md) found that optimising individual
FP32 shots moved a 320² case from 3.796 to 2.497 ms. At 64² the same
changes moved 2.677 to 2.792 ms, a slight slowdown. On the 52²
`circle-easy` inversion, holding the optimised stencil fixed and
batching candidates and shots brought the [median search](challenge.md)
from 1,022.76 to 75.06 ms compared with individual CUDA execution.

## What changed on the GPU?

The [original trace](workload-cuda.csv) and [population traces](activity.csv)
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

A separate [device monitor](utilization.csv) sampled `nvidia-smi`
every 100 ms during 102 fresh searches in 4.03 s. The 37 device-wide
GPU utilisation readings had median 55% and range 14–59%. Peak reported
memory use was 1,435 MiB including other GPU users. Driver sampling
windows can overlap. Neither this figure nor timeline activity measures
SM occupancy or memory bandwidth. The [counter access
limits](../phase3/hardware.md#reproduction-and-profiler-access) still apply.

## Peak memory

Each [measurement](memory.csv) used a fresh Linux process and the
[throughput survey](throughput.md) with 16 models. Only grid size,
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

## Amdahl check

Use $S=1/(1-f+f/s)$ for a fraction $f$ accelerated by $s$.
Two different time boundaries explain the measured speedups.

* The [individual CUDA profile](workload.md#amdahl-prediction) attributed
  94.31% to candidate calls. Their median was 928.38 ms. In [seven
  additional trials](runtime.csv), the median sum of the four CUDA
  event intervals for population work was 19.66 ms. Propagation alone
  had median 18.11 ms, scoring 1.14 ms. Using 47.22× as a rough
  replacement factor predicts **13.00×**, with a ceiling of 17.56×
  if the rest is unchanged. The controlled challenge experiment saw
  **13.62×** for the search. The intervals differ in scope. Native
  batching also absorbs rasterisation and scoring, and the CUDA events
  exclude host preparation. The separate seven-trial median search time
  was 43.12 ms. Comparing it directly to the older 961.05 ms clean
  baseline gives 22.29×, above that fixed-remainder ceiling. Changed
  orchestration and [timing drift](challenge.md#spending-the-time-saved)
  rule out assuming a constant remainder across runs.
* For the full application the [paired timer data](challenge-times.csv)
  give a CPU observation and inversion median of 930.37 ms out of
  2,524.32 ms. With $f=0.369$ the ceiling is only **1.58×**. Reducing
  this part to 83.43 ms predicts **1.50×**. The actual **1.30×**
  reflects an increase in time outside this interval. Per-trial
  differences had a median of about 1.59 s on the CPU and 1.86 s
  on batched CUDA, including plotting and file output.

## Reproduce

Use the [Release build](README.md#build-and-run), Python 3.12, NumPy
2.4.3, CUDA device 0 and Nsight Systems on `PATH`. The probe validates
the work count and IoU on each inversion and checks the order of all
traced kernels. The CPU generates the fixed observation outside the
search timer.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_DYNAMIC=false
export OMP_PROC_BIND=spread OMP_PLACES=threads GOMP_SPINCOUNT=1000
d="$PWD/build/phase4/activity"
mkdir -p "$d"
for mode in memory runtime utilization; do
  python benchmarks/profile_batch.py "$mode" > "$d/$mode.csv"
  head -2 "$d/$mode.csv"
done
for slots in 1 5 25; do
  nsys profile --sample=none --cpuctxsw=none --trace=cuda --force-overwrite=true \
    -o "$d/$slots" python benchmarks/profile_batch.py once --slots "$slots" > "$d/nsys-$slots.log" 2>&1
  nsys export --type=sqlite --force-overwrite=true -o "$d/$slots.sqlite" "$d/$slots.nsys-rep" >> "$d/nsys-$slots.log" 2>&1
  python benchmarks/profile_batch.py trace --slots "$slots" --sqlite "$d/$slots.sqlite" > "$d/$slots.csv"
done
awk 'NR==1 || $0 !~ /^slots,/' "$d"/{1,5,25}.csv > "$d/activity.csv"
cat "$d/activity.csv"
```
