# Strong scaling and CPU policy

On this WSL 2 machine, **two workers** gave the lowest median for the
64² shots and **four workers** for both larger grids. The best large-grid
speedups were 2.62× in float32 and 2.83× in float64 relative to optimised
serial. Using all 22 virtual processors was especially expensive for
short rows. These recommendations describe the [measured host](hardware.md).

![OpenMP speedup and efficiency by grid size and precision](scaling.png)

## Fixed workloads

The [C++ benchmark](../../benchmarks/cpu.cpp) runs an actual forward
call. It includes model validation and conversion, reset, propagation,
boundary work, finite checks, source injection and ten receivers. It
excludes solver construction, snapshots, file I/O and trace checks.
Use unit spacing, $k=0.25$, fourth-order space, Ricker frequency 0.1875
and a six-node sponge of strength 8. Velocity increases from 1.5 to 2
three rows past the centre. CFL is 0.7071. The fractional source and
nearby receivers sample the pulse and interface at every size.
The large case deliberately stops before the front fills the grid.
Every step still visits every node. The [layout control](layout.md)
also measures fields that vary throughout the grid.

| Grid | Steps | Updates | Active FP32 / FP64 | Intended regime |
|---|---:|---:|---|---|
| 64² | 120 | 491,520 | 64 / 128 KiB | Private cache |
| 320² | 120 | 12,288,000 | 1.56 / 3.12 MiB | Shared cache or private partitions |
| 2048² | 48 | 201,326,592 | 64 / 128 MiB | Beyond the 24 MiB last-level cache |

The active footprint counts two wave planes, mass and damping. The input
model and a spare staging plane also occupy memory during the call.
Both optimised and OpenMP cases execute the same stencil in the same
Release build with gradual underflow, including subnormal values.

## Measurements

[Raw samples](scaling.csv) and [summary including every team size](speed.csv)
come from GCC 13.3, `-O3 -march=native -DNDEBUG -ffp-contract=off`.
For the main sweep, pin serial to CPU 0 and set OpenMP to spread binding,
individual hardware threads, fixed team size, and `GOMP_SPINCOUNT=10000`.
The spin setting bounds busy waiting on WSL. It is an experimental
control. The library leaves it to the runtime. Test all eight worker
counts with four repeats in ascending and three in descending order.
Remeasure optimised serial before each pass. Each invocation starts
a new process, warms up once and reuses the solver and result storage.
The reference has one warm-up and three timed calls. `prepare` times
seven material conversions and resets separately. Repeated traces must
match. Across configurations, the runner also checks the trace norm.

For the same fixed grid and update count define $S_p=T_1/T_p$ and
$E_p=S_p/p$. The figure and the next table use the optimised single-thread
median for $T_1$. The last column uses the one-worker OpenMP median as
a second baseline. The CSV supplies both efficiencies, quartiles and
node rates. A value slightly above one for one worker reflects timing
variation and differences between the separately compiled loops.

| Grid | Bits | Reference ms | Optimised ms | Serial gain | Best workers | OpenMP ms | $S_p$ | $E_p$ | $T_{\rm omp,1}/T_p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64² | 32 | 5.59 | 2.60 | 2.15× | 2 | 2.41 | 1.08 | 54% | 1.13 |
| 64² | 64 | 3.64 | 1.65 | 2.20× | 2 | 1.03 | 1.61 | 80% | 1.68 |
| 320² | 32 | 215.45 | 51.09 | 4.22× | 4 | 26.79 | 1.91 | 48% | 1.89 |
| 320² | 64 | 76.48 | 38.45 | 1.99× | 4 | 11.11 | 3.46 | 87% | 3.36 |
| 2048² | 32 | 1,361.08 | 314.41 | 4.33× | 4 | 119.79 | 2.62 | 66% | 2.74 |
| 2048² | 64 | 1,437.69 | 680.56 | 2.11× | 4 | 240.46 | 2.83 | 71% | 2.85 |

On the largest case, going from 4 to 22 workers raised time to 204.73
and 295.51 ms in float32 and float64. Efficiency fell to 7% and 10%.
The [roofline and time breakdown](roofline.md) separate memory pressure,
setup and waiting. The small float32 gain at two workers may disappear
under other loads. The machine has six SMT pairs and ten single-thread
cores, including two low-power cores. Guest placement does not guarantee
the same host core class across calls. Per-core clocks, host contention
and thermal throttling could not be isolated. The two sweep directions
and repeated policy tests expose variation without correcting it away.

## Persistent buffers

An [eight-pair control](workspace.csv) keeps the caller's result buffer,
model and optimised serial kernel fixed. Alternate which run comes first.
One run reuses the solver, the other constructs and destroys it around
the call. Every trace must match the initial warm-up. The 2048² float32
case took 320.15 ms with reuse and 390.11 ms with reconstruction of the
workspace. The median within-pair saving was 63.67 ms with an interquartile
range of 56.25–90.37 ms. This includes allocating and initialising the
planes, damping and sparse tables. On 64² and 320² the paired intervals
spanned zero. No additional performance credit is assigned for reuse
on those grids.

## Scheduling controls

All policy tests use eight workers and float32. The [first series](policies.csv)
uses seven repeats per policy on an odd grid, stressing vector tails and
cache-line splits, and the large grid. The runtime build uses
`schedule(runtime)` so all five settings below share a binary.

| Row assignment | 321² ms | 2048² ms |
|---|---:|---:|
| Static contiguous | 15.67 | 78.08 |
| Static cyclic, one row | 9.58 | 109.93 |
| Dynamic, one row | 8.59 | 122.69 |
| Dynamic, eight rows | 7.78 | 105.29 |
| Guided, minimum eight rows | 11.64 | 172.56 |

With the compiled static schedule, switching between spread, close and
unbound placement gave 11.58, 20.96 and 13.75 ms on 321², and 172.35,
176.29 and 182.52 ms on 2048². The difference between compiled and
runtime static on the latter was surprisingly large. A [follow-up](confirm.csv)
rotated five policies through all starting positions in separate processes,
each with one warm-up and one measurement. The medium control returned
to 320² to compare directly with the scaling sweep.

| Policy | 320² ms | 2048² ms |
|---|---:|---:|
| Compiled static, 10,000 spins | 164.73 | 190.48 |
| Runtime static, 10,000 spins | 166.93 | 193.28 |
| Runtime dynamic, eight rows, 10,000 spins | 41.25 | 102.76 |
| Compiled static, zero spins | 91.07 | 118.25 |
| Compiled static, runtime default spins | 152.37 | 200.96 |

The large gap between the two static implementations did not repeat.
Dynamic chunks can redistribute expensive rows around a moving front
and work assigned to slower or preempted workers. They also add queue
traffic and can disrupt cache reuse. The large case changed its ranking
between runs. Retain predictable contiguous rows by default and expose
runtime scheduling as a measured alternative. Timings across series
should not be used as paired speedups.

## Waiting and false sharing

The [coordination control](../../benchmarks/coordination.cpp) performs
128 tiny steps with one counter per worker and a primary-thread read.
It compares a persistent team with two joins per step against entering
a parallel loop on each step. Then it stresses false sharing with 4,096
volatile updates per worker per step, first to adjacent counters, then
to counters separated by 64 bytes. All variants check the result.
The [samples](coordination.csv) use the main sweep affinity and spin
settings. Eight measured rounds rotate variant order after warm-up.

| Workers | Persistent µs/step | Re-enter µs/step | Adjacent µs/step | Separated µs/step |
|---|---:|---:|---:|---:|
| 1 | 0.41 | 0.35 | 3.25 | 3.33 |
| 2 | 0.50 | 0.89 | 3.71 | 2.92 |
| 4 | 2.36 | 2.33 | 14.07 | 11.38 |
| 8 | 3.53 | 4.05 | 42.39 | 11.41 |
| 11 | 4.16 | 4.40 | 66.67 | 10.81 |
| 16 | 4.42 | 5.90 | 303.50 | 20.64 |
| 22 | 1,608.41 | 1,631.47 | 1,691.84 | 1,704.99 |

Persistent teams avoid repeated entry and floating-point environment
setup. The timing benefit is small or unresolved at several sizes.
The contention stress is a mechanism test. The solver uses private
pointers and an integer reduction without per-point shared counters.
With contiguous row chunks, at most $p-1$ destination cache lines straddle
worker partitions per sweep. Cyclic assignment can expose one at nearly
every row boundary. The solver measurements do not isolate the cost of
these lines. At 22 workers the delay persists even with separated counters.

## Reproduce

After the [Release build](README.md#build-and-run) run from the root
in Bash. The scripts expect the 22-CPU Linux environment described above.
They use a separate build directory for schedule experiments.

```bash
set -eo pipefail
out=runs/phase2-repeat
mkdir -p "$out"
cmake -S . -B build/phase2/runtime -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native -DNDEBUG" \
  -DWAVESLEUTH_ENABLE_OPENMP=ON -DWAVESLEUTH_BUILD_BENCHMARKS=ON \
  -DWAVESLEUTH_RUNTIME_SCHEDULE=ON
cmake --build build/phase2/runtime --target wavesleuth_cpu_bench --parallel 2
python benchmarks/scaling.py > "$out/scaling.csv"
python benchmarks/scaling.py --summarize "$out/scaling.csv" > "$out/speed.csv"
python benchmarks/plot_scaling.py "$out/speed.csv"
python benchmarks/scaling.py --policies > "$out/policies.csv"
python benchmarks/scaling.py --confirm > "$out/confirm.csv"
python benchmarks/scaling.py --summarize "$out/policies.csv"
python benchmarks/scaling.py --summarize "$out/confirm.csv"
for n in 64 320 2048; do
  steps=120
  if [ "$n" = 2048 ]; then steps=48; fi
  taskset -c 0 build/phase2/omp/native/wavesleuth_cpu_bench workspace 32 "$n" "$steps" 8
done | awk 'NR==1 || $0 !~ /^method,/' > "$out/workspace.csv"

g++ -std=c++20 -O3 -march=native -fopenmp benchmarks/coordination.cpp -o "$out/coordination"
export OMP_DYNAMIC=false OMP_PLACES=threads OMP_PROC_BIND=spread GOMP_SPINCOUNT=10000
unset OMP_WAIT_POLICY
for p in 1 2 4 6 8 11 16 22; do
  OMP_NUM_THREADS=$p "$out/coordination"
done | awk 'NR==1 || $0 !~ /^threads,/' > "$out/coordination.csv"
```
