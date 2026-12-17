# Serial performance baseline

The [C++ benchmark](../../benchmarks/serial.cpp) times one complete
`ForwardSolver::run` over three sequential shots. Each case runs in its
own process. The measurement host runs Ubuntu 24.04 under WSL 2 on a
Core Ultra 9 185H. GCC 13.3 uses `-O3 -DNDEBUG` without fast math or
OpenMP. Pin to logical CPU 2 and keep other heavy jobs idle. The affinity
choice limits migration within WSL. The host can still reschedule the
virtual CPU or change its clock.

```bash
set -eo pipefail
dir=build/phase1-bench
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DWAVESLEUTH_BUILD_BENCHMARKS=ON \
    -DWAVESLEUTH_BUILD_APPS=OFF -DBUILD_TESTING=OFF
cmake --build "$dir" --target wavesleuth_bench -j 2
for c in small medium dense; do
    for p in float double; do
        taskset -c 2 "$dir/native/wavesleuth_bench" "$c" "$p"
    done
done | awk -F, 'NR == 1 || $1 != "case"' | tee "$dir/serial.csv"
```

## Workloads and counters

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

## Subnormal arithmetic diagnostic

A small float32 run took longer than float64 here. Very small nonzero
values can cross into the subnormal range as the pulse spreads. On
x86-64, test the cost of handling those values by changing just two
MXCSR bits for the benchmark thread. DAZ treats subnormal inputs as
zero and FTZ flushes underflowing results to zero. Run both precisions
again with the same binary and a fresh process per case.

```bash
for p in float double; do
    taskset -c 2 "$dir/native/wavesleuth_bench" small "$p" --flush-subnormals
done | awk -F, 'NR == 1 || $1 != "case"' | tee "$dir/flush.csv"
```

Check `fp_mode` for `gradual` in the ordinary runs and `daz_ftz` in the
diagnostic. Compare the sampled times and `trace_l2` for each precision.
This changes floating-point semantics, so keep these measurements
separate from the baseline. The L2 norm is a coarse fingerprint. Equal
norms alone cannot establish equality of traces.

## Measurements on 17 December 2026

Recorded [serial counters](serial.csv) and [subnormal controls](flush.csv).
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
amplitudes around the travelling front. The serial reference leaves
the caller's floating-point environment unchanged. Future benchmarks
should report this setting and compare numerical results before
attributing a timing change to an algorithm or to parallelism.

## Python overhead

Run [interop.py](../../benchmarks/interop.py) in a fresh process with the
Release extension on the Python path, using the same logical CPU.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2 python benchmarks/interop.py
```

The [recorded times](interop.csv) use the same small case as above.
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

The direct measurements include call dispatch, validation, GIL release
and reacquisition, and wrapping the moved buffers. The application also
checks the model and returned arrays and copies the metadata and model
into the result. The timing includes clock reads. It measures one whole
model and its shot set, excluding the search, scoring and file I/O.
