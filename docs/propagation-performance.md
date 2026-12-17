# Cost of propagating a survey

These are the recorded serial, OpenMP and CUDA studies. The
[measurement host, revisions and calibration](performance.md) specify
the compiler, profiler availability and machine limits. Use the
[build guide](build.md) and run each block from the project root.

## Serial reference

The [serial driver](../benchmarks/cpu/serial.cpp) measures three sequential
shots in one complete call, with `-O3 -DNDEBUG` and no fast math or OpenMP.

The small case uses the `circle-easy` unit square, three 18 Hz Ricker
sources, 10 receivers, fourth-order space and a five-node sponge of
strength 12. Both precisions start from the same float32 velocities
(1.5 outside the circle and 2.2 inside) and acquisition coordinates.
The circle has centre (0.55, 0.52) and radius 0.12. All runs omit
snapshots. Medium changes only the grid and time sampling. Dense
replaces the receivers with a 32 × 32 lattice of cell centres to make
sampling costs easier to distinguish from timing variation.

| Case | Grid | Time levels | Step in seconds | Receivers | Grid updates per run |
|---|---|---:|---:|---:|---:|
| Small | 52 × 52 | 360 | 0.0015 | 10 | 2,904,096 |
| Medium | 192 × 192 | 720 | 0.00075 | 10 | 79,405,056 |
| Dense | 52 × 52 | 360 | 0.0015 | 1,024 | 2,904,096 |

* `setup_us` is the median of 16 constructor timings including the
  configuration copy, workspace creation, wavelet and interpolation
  tables. It excludes input generation and destruction. `first_ms`
  measures the first sampled run on the final solver, including trace
  allocation. This and an unsampled call warm both output buffers.
* Each of 16 pairs uses the same solver with separate reusable results.
  Sampling alternates between first and second place. The clock measures
  elapsed wall time. `sampled_ms` and `bare_ms` are medians. `delta_ms`
  is the median **within-pair** difference, including trace clearing,
  interpolation, checks and writes. Q1 and Q3 are medians of the lower
  and upper halves. A range spanning zero leaves the cost unresolved.
* Time per step and throughput use the sampled median and
  `3 × (nt − 2)` actual updates of the full grid. These rates include
  material validation and conversion, resets, injection and acquisition.
  The driver checks trace dimensions and a finite, nonzero L2 norm
  outside the timing interval.
* The executable counts ordinary scalar `operator new` calls and requested
  bytes on its thread. This covers the solver's standard vectors on this
  build. Direct C allocations and over-aligned allocations are outside
  the count. Columns cover the last construction, first sampled call
  and all 32 timed calls. Linux `VmHWM` measures peak resident memory
  for the entire process image including inputs, runtime and code.
  The driver reports −1 if the counter is unavailable.

Recorded [serial counters](../benchmarks/results/cpu/serial.csv) and [subnormal controls](../benchmarks/results/cpu/flush.csv).
Values are medians of complete runs. The step column divides the elapsed
time by the number of sequential shot steps. RSS is the process high-water
mark. It includes the input and the runtime.

| Case | Bits | Setup µs | First ms | Warm ms | µs/step | Million node updates/s | Peak RSS KiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 32 | 9.85 | 94.27 | 92.16 | 85.81 | 31.51 | 3,868 |
| Small | 64 | 14.64 | 20.89 | 19.09 | 17.77 | 152.16 | 3,976 |
| Medium | 32 | 236.77 | 2,240.62 | 2,266.89 | 1,052.41 | 35.03 | 4,608 |
| Medium | 64 | 566.13 | 500.20 | 495.63 | 230.10 | 160.21 | 5,560 |
| Dense receivers | 32 | 22.97 | 113.46 | 110.38 | 102.78 | 26.31 | 8,136 |
| Dense receivers | 64 | 43.60 | 26.89 | 22.42 | 20.87 | 129.54 | 12,520 |

In all six workloads the constructor made ten counted allocations, the
first sampled call made one for traces, and all 32 measured calls together
made zero. For example, medium float32 requested 740,992 bytes during
construction, of which 737,280 are the three time planes, squared
slowness and damping. The result added 86,400 bytes for traces. Saving
the final field and snapshots adds one plane plus one per requested frame.

| Case | Bits | Paired sampling overhead ms | Interquartile interval ms |
|---|---:|---:|---:|
| Small | 32 | 0.93 | [−1.88, 5.10] |
| Small | 64 | 0.58 | [−1.17, 2.43] |
| Medium | 32 | 17.15 | [−11.47, 72.96] |
| Medium | 64 | −6.21 | [−20.46, 9.54] |
| Dense receivers | 32 | 16.10 | [13.74, 20.98] |
| Dense receivers | 64 | 4.45 | [3.30, 5.89] |

Ten receivers cost too little to resolve reliably in this run. The
negative estimate is a timing fluctuation. At 1,024 receivers the paired
overhead is about 15% and 20% of the sampled median for float32 and
float64 respectively. These measurements include writing more than one
million trace values per run.

**Why did float32 run more slowly?** With gradual underflow, the small
float32 workload took 92.16 ms. Setting DAZ and FTZ reduced this to
17.84 ms and changed its trace norm from 0.000192019549 to 0.000192019544.
The double control took 19.09 and 17.69 ms respectively, with identical
printed norms. This isolates a large sensitivity to handling the tiny
amplitudes near the travelling front. The serial reference leaves
the caller's floating-point environment unchanged.

The [recorded times](../benchmarks/results/cpu/interop.csv) use the same small case as above.
For each call subtract the duration of the bound C++ solver, measured by
a steady clock, from the surrounding Python wall time. This pairs each
measurement with its own native work, avoiding subtraction of unrelated
runs. Input creation, result verification and releasing the returned
arrays are outside the timer. The extension creates a fresh output for
each invocation so old arrays remain valid. The native duration includes
that vector allocation. All 16 timed calls per path reproduced the warm-up
traces exactly. The first three columns after the path are separate medians.

| Path | Construction µs | Total ms | Native ms | Paired overhead µs | Interquartile interval µs |
|---|---:|---:|---:|---:|---:|
| Forward32 | 20.36 | 95.23 | 95.17 | 55.47 | [52.33, 57.27] |
| Forward64 | 17.97 | 18.67 | 18.64 | 32.58 | [28.50, 37.56] |
| ForwardTraceEngine with native | 203.34 | 93.97 | 93.63 | 344.12 | [329.17, 360.96] |

## Streaming throughput and CPU layout

Count each scalar add, subtract, multiply or divide as one FLOP. In
[the fused loop](../native/src/cpu.cpp), each second-order direction
needs two subtractions and one addition. Fourth order repeats these for
the far neighbours, then multiplies by 16, subtracts and divides by 12.
Scaling the two directions and summing takes three more operations.
The time numerator takes four, the denominator two, and dividing and
adding to the current pressure takes two.

| Order | Two directions | Scaling and sum | Time update | Total |
|---|---:|---:|---:|---:|
| 2 | 6 | 3 | 8 | 17 |
| 4 | 18 | 3 | 8 | 29 |

This is algorithmic work. Divides have higher cost than adds. Integer
addressing, strip logic, finite checks, acquisition, material conversion,
resets and barriers cost time but receive no FLOP credit. Rates use
the fourth-order zero-exterior sponge cases, which update every node.

With ideal row reuse a streaming sweep reads the current field once,
reads and overwrites the old field, and reads mass and damping once each.
At $b$ bytes per scalar this is $5b$ including the dirty writeback.
The old field is already read before writing. In the three-plane
reference a distinct cold destination can require a read for ownership,
raising the estimate to $6b$. These estimates assume the fields exceed
cache capacity. Repeated sweeps of a resident problem can have much
less main-memory traffic.

| Traffic assumption | Bytes/update FP32 / FP64 | Fourth-order FLOP/byte FP32 / FP64 |
|---|---:|---:|
| Two planes, ideal streaming reuse | 20 / 40 | 1.450 / 0.725 |
| Three planes with write allocation | 24 / 48 | 1.208 / 0.604 |
| Two planes, five separate current rows fetched per update | 36 / 72 | 0.806 / 0.403 |
| Two planes, all nine current loads served separately | 52 / 104 | 0.558 / 0.279 |

The last row describes load demand before reuse. Cache lines also
transfer unused neighbours in a strided loop. At 2,048 columns the
five current rows plus the old, mass and damping rows occupy 64 KiB in
float32 or 128 KiB in float64. This exceeds L1d but fits the reported
L2. Row reuse can therefore occur below L1. A separate Laplacian adds
at least a write and a read of another grid. Its measured penalty on a
large square was 1.71× in float32. The resulting slowdown
need not equal a simple byte ratio.

The unforced update uses the [serial](numerics.md) fourth-order
interior arithmetic in its original operation order. No fast math or
contraction. Set $h_x=0.04$, $h_z=1/32$, $k=0.003$ and fix two surrounding
nodes per side at unit pressure. A deterministic integer hash of each
logical index sets two different initial planes near one, squared slowness
in $[0.25,0.5)$ and loss in $[1,3)$. The full-domain variation exercises
every input without a travelling front of subnormal values. This isolates
interior work. The time excludes physical boundary handling, injection,
sampling, finite checks, allocation and field setup.

The same persistent allocations serve every variant. Restore the same
logical problem before each sample. Advance once to warm up and then time
the indicated number of updates of the entire interior, including pointer
swaps. Rotate the variant order through all 11 starting positions. Each
round contributes one time in nanoseconds per point and one ratio of
control time to variant time. The CSV reports medians and quartiles
(3rd, 6th and 9th of 11 sorted values), plus a rate derived from median
time. Ratios are paired within rounds. Quartiles describe variability
and do not establish confidence intervals.

| Updated interior | Sweeps | Active MiB, 32 / 64 bit | Fused ns/point, 32 / 64 bit | Fused million points/s, 32 / 64 bit |
|---|---:|---:|---:|---:|
| Cache, 128 × 192 | 64 | 0.49 / 0.99 | 0.793 / 2.490 | 1262 / 402 |
| Square, 1536 × 1536 | 2 | 45.23 / 90.47 | 1.353 / 2.752 | 739 / 363 |
| Wide, 36 × 65536 | 2 | 50.00 / 100.01 | 1.562 / 3.505 | 640 / 285 |

The active sizes count three time planes, squared slowness and damping,
including the two-node margins. The small case fits in the guest-reported
2 MiB L2. The other two have identical update counts and exceed the
24 MiB last-level cache. The wide case tests reuse across long rows.

### Paired median speedups

The `fused` control uses separate fields, restrict-qualified wave pointers,
three rotating time planes and z as the innermost index. A value above
one means faster. Only `aligned` changes control, using `padded` to isolate
the effect of the starting address at fixed pitch.

| Variant | Cache 32 | Cache 64 | Square 32 | Square 64 | Wide 32 | Wide 64 |
|---|---:|---:|---:|---:|---:|---:|
| `overwrite` | 1.001 | 0.999 | 1.059 | 0.929 | 1.110 | 1.095 |
| `may_alias` | 1.025 | 0.883 | 1.025 | 0.937 | 0.902 | 1.033 |
| `scalar` | 0.173 | 0.426 | 0.254 | 0.488 | 0.311 | 0.560 |
| `strided` | 0.184 | 0.574 | 0.025 | 0.048 | 0.320 | 0.552 |
| `packed` | 0.895 | 0.983 | 0.836 | 0.910 | 0.959 | 0.943 |
| `temporary` | 0.820 | 0.954 | 0.586 | 0.631 | 0.725 | 0.726 |
| `padded` | 1.008 | 1.001 | 1.038 | 1.078 | 1.001 | 0.997 |
| `aligned` | 1.003 | 0.919 | 0.956 | 0.985 | 0.985 | 0.939 |
| `tile256` | 1.023 | 0.994 | 0.853 | 0.898 | 1.122 | 1.201 |
| `tile2048` | 1.023 | 0.997 | 1.022 | 1.000 | 1.062 | 1.080 |

The [layout trials](../benchmarks/results/cpu/layout.csv) favour a fused
unit-stride loop over separate Laplacian storage. On the square FP32
case, striding by rows cost about 40×, even with vectorisation. The
256-column tile helped long rows and hurt square grids. Extra padding
and alignment gave inconsistent results. GCC 13.3 generated 32-byte
vectors for the production inner loop. Three packed divides per point
limit the value of an FMA-only peak rate.

## OpenMP scaling

The [C++ benchmark](../benchmarks/cpu/cpu.cpp) runs an actual forward
call. It includes model validation and conversion, reset, propagation,
boundary work, finite checks, source injection and ten receivers. It
excludes solver construction, snapshots, file I/O and trace checks.
Use unit spacing, $k=0.25$, fourth-order space, Ricker frequency 0.1875
and a six-node sponge of strength 8. Velocity increases from 1.5 to 2
three rows past the centre. CFL is 0.7071. The fractional source and
nearby receivers sample the pulse and interface at every size.
The large case deliberately stops before the front fills the grid.
Every step still visits every node. The layout control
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

### Measurements

[Raw samples](../benchmarks/results/cpu/scaling.csv) and [summary including every team size](../benchmarks/results/cpu/speed.csv)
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
$E_p=S_p/p$. The regenerated plot and the next table use the optimised single-thread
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
The roofline and time breakdown separate memory pressure,
setup and waiting. The small float32 gain at two workers may disappear
under other loads. The machine has six SMT pairs and ten single-thread
cores, including two low-power cores. Guest placement does not guarantee
the same host core class across calls. Per-core clocks, host contention
and thermal throttling could not be isolated. The two sweep directions
and repeated policy tests expose variation without correcting it away.

### Persistent buffers

An [eight-pair control](../benchmarks/results/cpu/workspace.csv) keeps the caller's result buffer,
model and optimised serial kernel fixed. Alternate which run comes first.
One run reuses the solver, the other constructs and destroys it around
the call. Every trace must match the initial warm-up. The 2048² float32
case took 320.15 ms with reuse and 390.11 ms with reconstruction of the
workspace. The median within-pair saving was 63.67 ms with an interquartile
range of 56.25–90.37 ms. This includes allocating and initialising the
planes, damping and sparse tables. On 64² and 320² the paired intervals
spanned zero. No additional performance credit is assigned for reuse
on those grids.

### Scheduling controls

All policy tests use eight workers and float32. The [first series](../benchmarks/results/cpu/policies.csv)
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
runtime static on the latter was surprisingly large. A [follow-up](../benchmarks/results/cpu/confirm.csv)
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

### Synchronisation costs

The [coordination trials](../benchmarks/results/cpu/coordination.csv)
keep computation fixed while varying team entry and sharing of cache lines.

The [coordination control](../benchmarks/cpu/coordination.cpp) performs
128 tiny steps with one counter per worker and a primary-thread read.
It compares a persistent team with two joins per step against entering
a parallel loop on each step. Then it stresses false sharing with 4,096
volatile updates per worker per step, first to adjacent counters, then
to counters separated by 64 bytes. All variants check the result.
The [samples](../benchmarks/results/cpu/coordination.csv) use the main sweep affinity and spin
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

### Accounting for the gap

For 2048² × 48 updates there are 201,326,592 cell updates, 5.838 GFLOP
and an estimated 4.027 / 8.053 GB of stencil traffic. Whole-run effective
bandwidth is $5bN/T$. An independent `WaveStepper::set_velocity` benchmark
estimates the serial cost of validating and converting the model and
initialising the planes. Subtracting its median gives a rough upper
estimate for the remaining update rate. It includes the sparse work
and synchronisation and is sensitive to cache state.

| Precision | Four-worker time | Material + reset | Whole-run effective GB/s | After subtracting setup, GB/s |
|---|---:|---:|---:|---:|
| FP32 | 119.79 ms | 36.77 ms | 33.61 | 48.5 |
| FP64 | 240.46 ms | 46.49 ms | 33.49 | 41.5 |

* **Large grids.** Doubling the field width nearly doubles elapsed
  time at four workers. The adjusted rates approach the useful triad
  rate. This is consistent with substantial memory pressure and a
  material preparation cost of 31% and 19% of elapsed time. The useful
  bandwidth plateau at 4–11 workers and the decline in solver performance
  beyond four imply additional imbalance and scheduling costs.

## Warm Python calls and receiver rounding

The [comparison](../benchmarks/cpu/compare_cpu.py) uses the same spacing,
velocity jump, receiver positions, pulse, damping, fourth-order stencil and
time convention as the C++ scaling experiment. Both solvers
use float32, one simultaneous shot, no saved fields and the same
`ForwardTraceEngine.run` API. Timing includes model validation, data
exchange, a fresh result and metadata. Construction, JIT, warm-up,
output verification, destruction of the returned arrays and I/O are
excluded. Each process alternates first and second place over seven pairs.

Use optimised serial against Devito's C target, then OpenMP against
Devito's OpenMP target with matching thread counts. Check the generated
parallel directive and the dense and sparse thread arguments. Each
process first records a native trace with gradual underflow. The first
Devito call leaves gradual underflow disabled on this host, as in
[the independent comparison](verification.md). Both paths then run with that
setting. The CPU team adopts the caller's environment at shot entry.
These timings answer a different question from the standalone sweep,
which retains gradual underflow throughout.

The [first run](../benchmarks/results/cpu/devito.csv) supplies the times and errors. Ratios are
medians of **paired Devito time divided by native time**. Above one
favours native. A [second run](../benchmarks/results/cpu/devito-confirm.csv) measures repeatability.
The error is relative $L^2$ over the complete trace array.

| Grid | Threads | Native ms | Devito ms | Ratio | Ratio on repeat | Relative trace error |
|---|---:|---:|---:|---:|---:|---:|
| 64² | 1 | 1.13 | 3.63 | 2.89 | 2.55 | 7.55e−7 |
| 320² | 1 | 16.77 | 12.96 | 0.74 | 0.68 | 7.61e−7 |
| 2048² | 1 | 323.51 | 294.32 | 0.92 | 0.90 | 6.71e−7 |
| 64² | 4 | 1.23 | 5.85 | 3.93 | 4.09 | 3.09e−6 |
| 320² | 4 | 5.48 | 12.26 | 2.12 | 1.19 | 1.17e−5 |
| 2048² | 4 | 143.65 | 127.75 | 0.94 | 0.95 | 9.42e−5 |
| 64² | 8 | 1.69 | 14.89 | 7.10 | 2.50 | 3.09e−6 |
| 320² | 8 | 13.48 | 16.14 | 1.13 | 1.05 | 1.17e−5 |
| 2048² | 8 | 202.99 | 118.12 | 0.57 | 0.60 | 9.42e−5 |

The native path was faster on 64². The generated Devito OpenMP operator
used three parallel regions per step here, covering the grid, sparse
source and sparse receivers. Native uses a single region per shot. For
2048², Devito had the lower median across all three team sizes. Its
generated kernel uses fast math and dynamic scheduling, while native
checks every updated value and uses strict arithmetic and static rows.
The trials do not isolate a single reason for the performance difference.
At four workers the second large-grid ratio's interquartile interval
[0.89, 1.03] includes parity. There is no universal speed advantage.

All nine configurations reproduced the same numerical discrepancies on
repeat. Native traces close to the source were identical before and
after Devito for these cases. The largest peak-scaled discrepancy against
Devito was 1.38e−4. Both norms satisfy the
pre-existing limits. The larger error with
Devito OpenMP increased with grid size, prompting the following check.

Use just one update and make the Ricker sample at index one exactly
one by setting $f=6$. Place four receivers on the source's four grid
corners. At speed 1.5 and $k=0.25$, the exact result is
$k^2(1.5)^2(3,3,1,1)/8$. All three implementations deposited these
four **field** values exactly. Optimised serial, native OpenMP and
Devito C sampled them exactly. With the default fast-math compiler
settings, Devito OpenMP returned maximum absolute **receiver** errors
of 2.01e−7, 1.61e−6 and 6.44e−6 as the side increased from 64 to
320 and 2048.

Devito 4.8.23 formed the receiver position by multiplying the offset
by a reciprocal spacing before taking the floor. An error in this
product grows with absolute grid index. Rebuilding with
`DEVITO_SAFE_MATH=1` restored exact sampling at all three sizes,
holding the physical field, team size and positions fixed.
The [recorded values](../benchmarks/results/cpu/receiver.csv) support a compiler-sensitive
interpolation effect. This test does not attribute every multi-step
difference to sampling. The application leaves Devito's settings intact.

### Reproducing the CPU measurements

Use `build/release` for the standalone serial benchmark and the OpenMP
extension for the comparisons. The scaling policy study also needs
`build/schedules`. For a second independent Devito sample repeat the
worker loop in a fresh shell with a separate output file.

```bash
set -eo pipefail
dir=runs/benchmarks/cpu
out=$dir
mkdir -p "$dir"
export PYTHONPATH="$PWD/build/openmp/native"
for c in small medium dense; do
    for p in float double; do
        taskset -c 2 "build/release/native/wavesleuth_bench" "$c" "$p"
    done
done | awk -F, 'NR == 1 || $1 != "case"' | tee "$dir/serial.csv"
for p in float double; do
    taskset -c 2 "build/release/native/wavesleuth_bench" small "$p" --flush-subnormals
done | awk -F, 'NR == 1 || $1 != "case"' | tee "$dir/flush.csv"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2 python -m benchmarks.cpu.interop > "$out/interop.csv"
g++ -std=c++20 -O3 -march=native -ffp-contract=off -Wall -Wextra -Wpedantic \
    -fopt-info-vec-all="$dir/vector.txt" benchmarks/cpu/layout.cpp -o "$dir/layout"
objdump -d -C -M intel "$dir/layout" > "$dir/disassembly.txt"
taskset -c 2 "$dir/layout" > "$dir/layout.csv"
python -m benchmarks.cpu.scaling > "$out/scaling.csv"
python -m benchmarks.cpu.scaling --summarize "$out/scaling.csv" > "$out/speed.csv"
python -m benchmarks.cpu.plot_scaling "$out/speed.csv"
python -m benchmarks.cpu.scaling --policies > "$out/policies.csv"
python -m benchmarks.cpu.scaling --confirm > "$out/confirm.csv"
python -m benchmarks.cpu.scaling --summarize "$out/policies.csv"
python -m benchmarks.cpu.scaling --summarize "$out/confirm.csv"
for n in 64 320 2048; do
  steps=120
  if [ "$n" = 2048 ]; then steps=48; fi
  taskset -c 0 build/openmp/native/wavesleuth_cpu_bench workspace 32 "$n" "$steps" 8
done | awk 'NR==1 || $0 !~ /^method,/' > "$out/workspace.csv"

g++ -std=c++20 -O3 -march=native -fopenmp benchmarks/cpu/coordination.cpp -o "$out/coordination"
export OMP_DYNAMIC=false OMP_PLACES=threads OMP_PROC_BIND=spread GOMP_SPINCOUNT=10000
unset OMP_WAIT_POLICY
for p in 1 2 4 6 8 11 16 22; do
  OMP_NUM_THREADS=$p "$out/coordination"
done | awk 'NR==1 || $0 !~ /^threads,/' > "$out/coordination.csv"
export OMP_DYNAMIC=false OMP_PLACES=threads OMP_PROC_BIND=spread
export OPENBLAS_NUM_THREADS=1 GOMP_SPINCOUNT=10000
unset OMP_WAIT_POLICY DEVITO_SAFE_MATH
for workers in 1 4 8; do
  export OMP_NUM_THREADS=$workers DEVITO_LANGUAGE=openmp
  if [ "$workers" = 1 ]; then export DEVITO_LANGUAGE=C; fi
  for side in 64 320 2048; do
    python -m benchmarks.cpu.compare_cpu "$side"
  done
done | awk 'NR==1 || $0 !~ /^n,/' > "$out/devito.csv"
export OMP_NUM_THREADS=4
for mode in C openmp; do
  for safe in 0 1; do
    DEVITO_LANGUAGE=$mode DEVITO_SAFE_MATH=$safe TMPDIR="$(mktemp -d "$PWD/$out/jit.XXXXXX")" \
      python -m benchmarks.cpu.compare_cpu --probe
  done
done | awk 'NR==1 || $0 !~ /^n,/' > "$out/receiver.csv"
unset DEVITO_LANGUAGE
```

## CUDA launch and memory experiments

Use the two-layer model, fourth-order space, quadratic sponge,
one fractional source, ten receivers and no field output. Each update
advances the entire grid. All variants use the same material, arithmetic
and recording conventions. Compare within a row of the following studies.

* The [kernel sweep](../benchmarks/results/cuda/sweep.csv) uses two passes in seeded random order,
  five warm observations per pass, 900 samples in total. A new process
  per configuration does two untimed shots first. The program checks
  exact replay and the driver compares trace norms across variants.
  All variants in this sweep prepare mass on the CPU.
* The [confirmation](../benchmarks/results/cuda/confirm.csv) repeats the baseline and selected
  implementation with seven observations per pass, including the new
  GPU material kernel. Both studies use [CUDA events](../native/src/cuda.cu)
  for stream intervals and a steady host clock for whole calls.
* A separate [Nsight Systems capture](../benchmarks/results/cuda/nsys.csv) gives individual kernel
  durations for 48 updates. Sum each kernel's device durations within
  each shot and take the median of three warm shots. The
  [extractor](../benchmarks/cuda/gpu_profile.py) checks launch counts
  and partitions the timeline at model uploads. Instrumentation,
  frequency changes and host scheduling affect these runs. Avoid
  combining their durations with the unprofiled samples.

### From one model to traces

Medians in ms from the confirmation, with timing enabled. H2D uploads
one plane. Prep includes reset and, in the selected path, GPU material
validation and its flag readback. Steps spans all launches and gaps
from the first update to the end of acquisition. D2H includes trace
and final error copies. Wait is the host time in the final explicit
stream wait. Wall times `ForwardSolver::run` including host work.
GUP/s counts billions of point updates per second in the steps interval.

| Bits | Grid | Steps | Path | H2D | Prep | Steps ms | D2H | Wait | Wall | GUP/s |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 64² | 120 | Baseline | .039 | .013 | 2.492 | .112 | .032 | 2.677 | .20 |
| 32 | 64² | 120 | Selected | .039 | .087 | 2.512 | .128 | .034 | 2.792 | .20 |
| 32 | 320² | 120 | Baseline | .052 | .057 | 3.165 | .119 | .022 | 3.796 | 3.88 |
| 32 | 320² | 120 | Selected | .065 | .144 | 2.089 | .109 | .024 | 2.497 | 5.89 |
| 32 | 1024² | 48 | Baseline | .417 | .066 | 1.975 | .138 | .032 | 6.824 | 25.48 |
| 32 | 1024² | 48 | Selected | .468 | .304 | 1.848 | .145 | .027 | 2.865 | 27.24 |
| 32 | 2048² | 48 | Baseline | 2.342 | .193 | 18.619 | .256 | .038 | 38.810 | 10.83 |
| 32 | 2048² | 48 | Selected | 2.093 | .929 | 17.208 | .208 | .030 | 20.358 | 11.70 |
| 64 | 2048² | 48 | Baseline | 4.725 | .343 | 114.511 | .447 | .096 | 143.323 | 1.76 |
| 64 | 2048² | 48 | Selected | 4.987 | 1.426 | 114.691 | .474 | .128 | 121.689 | 1.76 |

The stream intervals include submission gaps and pageable transfer
staging. A pageable download can already block before the final wait.
The two clocks, overlapping work and independent medians make these
columns non-additive. For example, the selected 2048² FP32 signal
from subtracting event times from wall time is only about −0.1 ms,
below the useful resolution of that subtraction. The baseline median
per-run residual of **17.54 ms** includes CPU material conversion
and validation before the first event. Moving it onto the GPU accounts
for most of the improvement. At 64², additional validation overhead
can erase any reduction in launch count.

Cold costs are substantial. On the 2048² FP32 selected path the median
of two fresh process observations was 77.47 ms for the initial CUDA
device query and a further 119.33 ms for construction including stream
and context setup, host damping, storage and one-time transfers. Calls
allocating device payloads took 1.61 ms within construction. The first
shot can incur lazy kernel loading. Two process starts give an indication
of scale only. [Actual memory use](architecture.md)
remained flat through reuse.

### Global loads, warps and tiles

The table reports median **steps intervals in ms** over ten warm samples.
Blocks are listed in contiguous z then x order, even when lane order
is transposed. The 64² case uses 120 steps, the others 48. The odd
case is 2049 × 2047. The final row changes only acquisition relative
to the 32 × 8 cached control.

| Mapping | FP32 64² | FP32 1024² | FP32 2048² | FP32 odd | FP64 2048² |
|---|---:|---:|---:|---:|---:|
| Cached 16 × 16 | 3.678 | 1.982 | 18.366 | 20.317 | 114.779 |
| Transposed 16 × 16 | 3.581 | 4.423 | 18.127 | 18.788 | 114.515 |
| Cached 32 × 4 | 2.915 | 1.984 | 18.396 | 18.525 | 115.066 |
| Cached 32 × 8 | 3.772 | 1.971 | 17.452 | 18.384 | 114.498 |
| Cached 64 × 4 | 2.720 | 1.970 | 18.397 | 17.378 | 115.095 |
| Tiled 16 × 16 | 3.183 | 2.462 | 18.294 | 19.078 | 116.139 |
| Tiled 32 × 8 | 3.010 | 2.828 | 17.374 | 17.699 | 115.929 |
| Tiled 64 × 4 | 3.868 | 2.519 | 17.339 | 19.806 | 116.613 |
| Cached 32 × 8, fused | 1.792 | 1.830 | 16.958 | 17.260 | 114.313 |

**Coalescing.** Apply [NVIDIA's sector and bank model](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)
to a full interior warp. With 32 contiguous FP32 columns, a centre load
uses four aligned 32-byte sectors. A z shift of one or two elements
can require five, giving 80% immediate utilisation. A 16 × 16 block
maps each warp across two rows. Transposing the lanes makes each
warp touch two columns in 16 rows. At aligned pitches this needs
16 sectors for 128 useful bytes, 25% utilisation. Transposition more
than doubled time at 1024². At 2048² its penalty was inconsistent.
Adjacent loads can reuse sectors and the results do not establish
the physical transaction count.

**Halos and divergence.** A fourth-order 32 × 8 tile reads a 36 × 12
rectangle, 432 values for 256 updates, including 16 unused corners.
The corresponding area ratios for 16 × 16 and 64 × 4 are 1.56 and
2.13. Additional loads use only a subset of lanes. Partial blocks must
still reach the [shared-memory barriers](architecture.md). For 32 × 8
on a full 2048² grid, two of the 64 warps along each z row contain
lanes needing different z ghost tests. The x tests are uniform within
each warp. On the odd grid the last block row has one live x row and
the last z warp has 31 live lanes. Branch predication can further
affect the executed instruction mix.

**Banks and resources.** For FP32, 32 adjacent shared words at any
fixed stencil offset visit distinct banks. With a 16 × 16 tile, pitch
20, a warp addresses two 16-word segments 20 words apart. Four bank
indices overlap. FP64 spans two words per value and needs more service
per warp even with contiguous access. These are address predictions.
The geometry changes halo work as well, so timing cannot isolate bank
conflicts. The occupancy API reports the following limits for order
four on this device.

| Kernel | Registers/thread | Dynamic shared bytes | Blocks/SM | Resident warps out of 48 |
|---|---:|---:|---:|---:|
| Global 32 × 8, either precision | 40 | 0 | 6 | 48 |
| Global 32 × 4, either precision | 40 | 0 | 12 | 48 |
| Tiled 32 × 8, FP32 | 37 | 1,728 | 6 | 48 |
| Tiled 32 × 8, FP64 | 44 | 3,456 | 5 | 40 |

PTXAS reported zero spill loads and stores for all 20 kernels.
The tiled FP32 version had fewer registers at the same theoretical
occupancy yet took longer at 1024². No block geometry won everywhere.
Cached 32 × 8 keeps an entire warp in a row, performs well in both
precisions and needs no tile barriers. Nsight Compute returned
`ERR_NVGPUCTRPERM` on the actual benchmark. Achieved occupancy,
cache hit rates, divergence and bank conflicts could not be counted.

### Kernel times and roofline

The fourth-order count is
29 useful FLOP per fourth-order node. With ideal spatial reuse, each
update reads four scalars and writes one. If all nine current-plane
loads went to memory, it would instead move 13 scalars. A 32 × 8
shared tile issues about $4+432/256=5.6875$ global scalar accesses
per point, ignoring edges. Actual DRAM traffic depends on cache reuse,
including reuse *between* steps.

Use the [triad and FMA calibration](performance.md) to build
a streaming model in GFLOP/s at intensity $I$ FLOP per byte

$$
P_{32}(I)=\min(18888.53,\ 204.06 I),\qquad
P_{64}(I)=\min(301.24,\ 204.06 I).
$$

At five scalars per node the operating intensities are 1.45 and 0.725.
The streaming estimates are 295.9 and 147.9 GFLOP/s, or 10.20 and
5.10 billion updates/s. At 13 scalars the corresponding rates would
fall to 3.92 and 1.96 billion updates/s. The calibration is an empirical
reference. It is possible to exceed the measured triad rate.

These are **Nsight Systems kernel times** summed across 48 steps on
the selected path. Rates and useful bandwidth use the stencil alone.
The last column is the span between the first and last time-step
kernels less their active durations, calculated before taking medians.

| Bits | Side | Stencil ms | GUP/s | Useful GB/s | Useful GFLOP/s | Material ms | Acquisition ms | Gaps ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 64 | .151 | 1.30 | 26.1 | 37.8 | .004 | .182 | .531 |
| 32 | 1024 | 2.452 | 20.53 | 410.5 | 595.3 | .245 | .181 | .259 |
| 32 | 2048 | 19.414 | 10.37 | 207.4 | 300.7 | .981 | .246 | .260 |
| 64 | 64 | .402 | .49 | 19.5 | 14.2 | .005 | .245 | .475 |
| 64 | 1024 | 45.025 | 1.12 | 44.7 | 32.4 | .363 | .290 | .270 |
| 64 | 2048 | 113.183 | 1.78 | 71.2 | 51.6 | .927 | .266 | .241 |

* **Small grids.** At 64² in FP32 the baseline launched 144 kernels
  in the time loop. The stencil occupied .150 ms, injection .161 ms
  and sampling .079 ms. Gaps totalled 1.476 ms. Fusion reduced the
  count to 96 and the gaps to .531 ms. Mean host API time per kernel
  was about 5 µs at the median across trials. A host launch can overlap GPU
  execution. The limiting factor here is supplying work, especially
  under WSL. Timings vary even when the numerical output is identical.
* **FP32.** At 1024² the four active planes total 16 MiB, within
  the 32 MiB L2. A useful 410.5 GB/s exceeds nominal DRAM bandwidth,
  evidence that the five-scalar DRAM assumption breaks down. At 2048²
  the working set doubles L2 capacity. The observed useful bandwidth
  is near the triad measurement. The profile supports a memory limit
  there. Separate baseline, selected and tiled stencil sums were
  17.12, 19.41 and 22.30 ms. The selected path's end-to-end win does
  not require a faster stencil.
* **FP64.** Even at 2048² the kernel reaches only about 35% of the
  five-scalar bandwidth estimate. Changing the memory mapping barely
  affects the large case. The streaming model overestimates performance
  because it prices three divides like three adds and uses the rate
  for independent FMAs. Disassembly of the order-four global kernel
  shows three `MUFU.RCP64H` instructions and dependent `DFMA` chains
  to refine the reciprocals and quotients, including divisions by 12.
  `--fmad=false` prevents expression contraction while allowing those
  internal division sequences. The GPU's low double throughput, dependent
  arithmetic and precise divides are plausible limiting costs. The
  available profile cannot separate their individual contributions.

### Asynchronous work and concurrency

The solver submits asynchronous copies and launches to a nonblocking
stream per instance. Time levels and samples depend on earlier writes.
Keeping them in the same stream avoids device-wide synchronisation.
Pageable NumPy and vector storage can require synchronous staging.
In the selected 2048² FP32 profile, actual H2D and D2H copy activity
totalled 1.754 and .006 ms respectively, shorter than the corresponding
event windows. The [pinned-memory probe](performance.md)
improved transfer rates for 128 MiB buffers. An additional host copy
into pinned memory would also cost time for the application's borrowed
inputs.

For a controlled [two-model test](../benchmarks/results/cuda/streams.csv), two Python workers
either share a locked solver or each use a separate solver and stream.
After three warm-up pairs, alternate order over 12 pairs, measure
host submit through completion, then check both results exactly.
Median pair times in ms for 48 FP32 updates were

| Grid | One workspace | Two workspaces |
|---|---:|---:|
| 64² | 2.151 | 1.870 |
| 320² | 3.507 | 2.986 |
| 1024² | 7.807 | 6.157 |
| 2048² | 41.065 | 40.181 |

Concurrent submission helped some smaller problems. At 2048² it
roughly doubled storage for only a 2% reduction in time. This measures
whole-call concurrency, including host scheduling and locks. It cannot
establish exactly how much device activity overlapped.

## Forward call crossover

The CPU had the lowest median through **128²** and CUDA from
**192²** for both shot lengths on this laptop. At 120 steps the
interquartile ranges still overlapped at 192². At 320² and
larger, CUDA beat every CPU configuration with separated quartiles
at both lengths. For the 52² crossfire demo with saved fields, the
fastest warm CPU configuration took 5.49 ms and CUDA took 16.19 ms.

Times are warm medians in milliseconds. Serial is optimised C++.
OpenMP and Devito show their best median with the corresponding
host thread count in parentheses. Devito with one thread uses C.
Speedup divides the best CPU time in the row by the optimised CUDA
time.

| Grid | Steps | Serial | OpenMP | Devito | CUDA baseline | CUDA | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16² | 48 | 0.067 | 0.099 (4) | 1.281 (1) | 1.824 | 1.529 | 0.04× |
| 32² | 48 | 0.258 | 0.108 (2) | 1.323 (1) | 1.833 | 1.546 | 0.07× |
| 52² | 48 | 0.329 | 0.270 (2) | 1.360 (1) | 1.824 | 1.334 | 0.20× |
| 64² | 48 | 0.984 | 0.759 (4) | 1.261 (1) | 1.817 | 1.155 | 0.66× |
| 96² | 48 | 2.705 | 0.962 (4) | 1.346 (1) | 1.782 | 1.392 | 0.69× |
| 128² | 48 | 3.038 | 1.105 (4) | 1.499 (1) | 1.922 | 1.183 | 0.93× † |
| 192² | 48 | 3.625 | 1.634 (4) | 1.777 (1) | 2.147 | 1.290 | 1.27× |
| 320² | 48 | 5.563 | 2.879 (4) | 2.942 (1) | 2.328 | 1.474 | 1.95× |
| 640² | 48 | 16.781 | 6.883 (4) | 6.950 (8) | 3.528 | 2.051 | 3.35× |
| 1024² | 48 | 40.819 | 14.954 (4) | 16.717 (8) | 9.098 | 3.410 | 4.39× |
| 2048² | 48 | 203.879 | 83.879 (4) | 82.656 (8) | 41.125 | 23.468 | 3.52× |
| 16² | 120 | 0.106 | 0.136 (4) | 1.302 (1) | 4.086 | 3.076 | 0.03× |
| 32² | 120 | 0.209 | 0.173 (4) | 1.221 (1) | 4.175 | 2.303 | 0.08× |
| 52² | 120 | 0.519 | 0.336 (4) | 1.404 (1) | 4.095 | 3.033 | 0.11× |
| 64² | 120 | 1.307 | 0.777 (4) | 1.462 (1) | 4.141 | 2.885 | 0.27× |
| 96² | 120 | 5.454 | 2.635 (4) | 1.678 (1) | 3.955 | 2.768 | 0.61× |
| 128² | 120 | 11.782 | 6.131 (4) | 1.970 (1) | 3.306 | 3.079 | 0.64× † |
| 192² | 120 | 19.676 | 7.979 (4) | 3.151 (1) | 4.797 | 2.306 | 1.37× † |
| 320² | 120 | 25.654 | 10.772 (4) | 5.489 (1) | 4.814 | 2.410 | 2.28× |
| 640² | 120 | 45.398 | 20.106 (4) | 12.253 (8) | 5.954 | 3.630 | 3.38× |
| 1024² | 120 | 110.957 | 47.975 (4) | 31.525 (8) | 12.077 | 6.218 | 5.07× |
| 2048² | 120 | 484.443 | 175.595 (4) | 173.212 (8) | 66.133 | 50.516 | 3.43× |
| 67 × 59 | 120 | 0.349 | 0.481 (4) | 1.504 (1) | 3.019 | 2.466 | 0.14× |
| 52² demo | 3 × 358 | 17.238 | 9.774 (4) | 5.492 (1) | 27.090 | 16.194 | 0.34× |

The best observed speedup was **5.07×** at 1024² and 120 steps.
Doubling the side raised the CUDA time from 6.22 to 50.52 ms for
four times as many updates. Whole-call throughput fell from 20.24
to 9.96 billion updates per second. The four float32 arrays for
the wave planes, mass and damping occupy 16 and 64 MiB respectively,
straddling the [32 MiB L2 capacity](performance.md). Cache reuse is
plausible, though the timing alone cannot measure cache hits.

Optimised CUDA had lower medians than baseline CUDA on all 24 cases.
At 120 steps the gain was 2.00× at 320² and 1.31× at 2048². The small
square cases show little dependence on grid size at fixed length.
Even a 16² grid incurs every launch and the call still transfers data
and waits for completion. Crossfire makes 1,074 updates per node
over three shots, so it pays the repeated launch cost on a tiny grid.

Creating a new engine changed the ranking. On crossfire the
single construction plus first-call observations were 305.7 ms for
Devito C, 9.3 ms for four-worker OpenMP and 20.2 ms for CUDA. They
exclude the initial process primer. Reusing the Devito operator is
central to its warm result.

The [benchmark](../benchmarks/cuda/compare_gpu.py) measures one
`ForwardTraceEngine.run(velocity)` call from a host model through
a complete host result. That includes model validation, material
preparation, reset, transfers, propagation with source injection and
receiver sampling, waiting for output, optional saved fields, result
validation and copying the velocity and metadata. The engine is reused
as in a search over candidate models. No inversion cache is involved.
Result checks against previous runs, disposal of the Python result and
file I/O are outside the timer.

Use one fresh process per backend and team on the [WSL 2 laptop](performance.md).
A 32² primer covers lazy imports and CUDA context creation. For each
case, record construction (`setup_ms`) and one call (`first_ms`) separately.
Those single observations can include allocation and Devito compilation
or cache reuse. Then measure seven more calls using `perf_counter`.
The [timings](../benchmarks/results/cuda/comparison.csv) give each observation, the median,
inclusive quartiles and the whole-call rate in millions of grid points
updated per second. Each gather advances $n_x n_z(n_t-2)$ grid points.

* Pin one-thread callers, including both CUDA paths, to guest CPU 0.
  Use fixed OpenMP teams with spread placement across individual
  hardware threads, `GOMP_SPINCOUNT=10000` and one OpenBLAS thread.
  Guest placement does not guarantee a fixed physical core.
* Preserve the normal runtime behaviour of each solver. Each process
  starts with gradual underflow on the host. Only Devito leaves it
  disabled after execution here, as recorded in `gradual_after`.
  Separate processes keep this effect out of the native timings.
  Devito uses its default fast math. The native solvers disable
  multiply-add contraction. This is a comparison of the application
  backends including their respective arithmetic settings.

Use float32 throughout. The 22 square cases extend the
two-layer CPU workload to eleven sizes at each
of 48 and 120 steps. Spacing is one and the step is 0.25. Speed
increases from 1.5 to 2 three rows beyond the centre. Use a fourth-order
stencil, a six-node sponge of strength 8, one fractional source
at frequency 0.1875 and ten nearby receivers. Return only traces and
the usual model and metadata. On the largest grids the wave reaches
only a small fraction of the domain. Every step still updates all nodes.

Two extra cases request the final field and saved frames. The 67 × 59
case uses 120 steps, second-order space and zero exterior values without
damping. The [crossfire demo](../src/wavesleuth_devito/world.py)
uses 52² nodes, three sequential sources, ten receivers, 358 steps per
gather and the demo's fourth-order sponge configuration. All gathers
contribute traces and the last gather supplies field images.

The [native limits](verification.md) are $B=4\max(16,n_t-2)\epsilon_{32}$
for relative error and $2B$ for peak-scaled error. Comparisons involving
Devito use the established limits of 0.0005
and 0.001 respectively. The [error table](../benchmarks/results/cuda/comparison-errors.csv)
reports the results for each case and field against both references.

A dagger flags close calls. A clear GPU win requires its third quartile
below every CPU first quartile. A clear CPU win requires at least one
CPU third quartile below the GPU first quartile. For compiler and scheduling controls use the strict CUDA build
with Python, OpenMP and benchmarks enabled. Nsight Systems is required
for `gpu_profile`. The comparison uses a fresh JIT directory. Repeat it
in a new directory to separate construction from cache reuse.

```bash
set -eo pipefail
out="$PWD/runs/benchmarks/cuda"
mkdir -p "$out/jit"
export PYTHONPATH="$PWD/build/cuda/native" OPENBLAS_NUM_THREADS=1
exe=build/cuda/native/wavesleuth_gpu_bench
python -m benchmarks.cuda.gpu_sweep "$exe" > "$out"/sweep.csv
python -m benchmarks.cuda.gpu_sweep "$exe" --confirm --repeats 7 > "$out"/confirm.csv
python -m benchmarks.cuda.gpu_profile "$exe" > "$out"/nsys.csv
OMP_PROC_BIND=false OMP_NUM_THREADS=1 python -m benchmarks.cuda.gpu_streams > "$out"/streams.csv
TMPDIR="$out/jit" python -m benchmarks.cuda.compare_gpu --directory "$out"
```
