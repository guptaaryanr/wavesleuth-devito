# CUDA profiling and performance model

On the [RTX 4070 Laptop GPU](hardware.md) the most useful changes were
to validate and convert the model on the GPU and to combine injection
and sampling. The chosen stencil reads global memory directly. **Explicit
shared-memory tiling gave no consistent advantage.** See the separate
[application comparison](comparison.md) for the CPU crossover.

## What was timed

Use the Phase 2 two-layer model, fourth-order space, quadratic sponge,
one fractional source, ten receivers and no field output. Each update
advances the entire grid. All variants use the same material, arithmetic
and recording conventions. Compare within a row of the following studies.

* The [kernel sweep](sweep.csv) uses two passes in seeded random order,
  five warm observations per pass, 900 samples in total. A new process
  per configuration does two untimed shots first. The program checks
  exact replay and the driver compares trace norms across variants.
  All variants in this sweep prepare mass on the CPU.
* The [confirmation](confirm.csv) repeats the baseline and selected
  implementation with seven observations per pass, including the new
  GPU material kernel. Both studies use [CUDA events](../../native/src/cuda.cu)
  for stream intervals and a steady host clock for whole calls.
* A separate [Nsight Systems capture](nsys.csv) gives individual kernel
  durations for 48 updates. Sum each kernel's device durations within
  each shot and take the median of three warm shots. The
  [extractor](../../benchmarks/gpu_profile.py) checks launch counts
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
of scale only. [Actual memory use](method.md#memory-measured-on-the-laptop)
remained flat through reuse.

## Global loads, warps and tiles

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
still reach the [shared-memory barriers](method.md). For 32 × 8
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

## Kernel times and roofline

The [Phase 2 count](../phase2/roofline.md#work-per-updated-node) is
29 useful FLOP per fourth-order node. With ideal spatial reuse, each
update reads four scalars and writes one. If all nine current-plane
loads went to memory, it would instead move 13 scalars. A 32 × 8
shared tile issues about \(4+432/256=5.6875\) global scalar accesses
per point, ignoring edges. Actual DRAM traffic depends on cache reuse,
including reuse *between* steps.

Use the [triad and FMA calibration](hardware.md#calibration) to build
a streaming model in GFLOP/s at intensity \(I\) FLOP per byte

\[
P_{32}(I)=\min(18888.53,\ 204.06 I),\qquad
P_{64}(I)=\min(301.24,\ 204.06 I).
\]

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

## Asynchronous work and concurrency

The solver submits asynchronous copies and launches to a nonblocking
stream per instance. Time levels and samples depend on earlier writes.
Keeping them in the same stream avoids device-wide synchronisation.
Pageable NumPy and vector storage can require synchronous staging.
In the selected 2048² FP32 profile, actual H2D and D2H copy activity
totalled 1.754 and .006 ms respectively, shorter than the corresponding
event windows. The [pinned-memory probe](hardware.md#calibration)
improved transfer rates for 128 MiB buffers. An additional host copy
into pinned memory would also cost time for the application's borrowed
inputs.

For a controlled [two-model test](streams.csv), two Python workers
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

## Reproduce

Start from the [CUDA build](README.md) with benchmarks and Python
enabled and [the profiler tools](hardware.md#reproduction-and-profiler-access)
on `PATH`. These commands write new measurements under `runs`. The
profiler script expects the SQLite layout exported by Nsight Systems
2026.1.3. It uses one temporary capture at a time.

```bash
set -e
mkdir -p runs/phase3
exe=build/phase3/cuda/native/wavesleuth_gpu_bench
python benchmarks/gpu_sweep.py "$exe" > runs/phase3/sweep.csv
python benchmarks/gpu_sweep.py "$exe" --confirm --repeats 7 > runs/phase3/confirm.csv
python benchmarks/gpu_profile.py "$exe" > runs/phase3/nsys.csv
OMP_PROC_BIND=false OMP_NUM_THREADS=1 python benchmarks/gpu_streams.py > runs/phase3/streams.csv
nvcc -std=c++20 -O3 -lineinfo -arch=sm_89 --fmad=false -Xptxas=-v \
    -I native/include -c native/src/cuda.cu -o build/phase3/ptxas.o
cuobjdump -sass "$exe" | c++filt > runs/phase3/sass.txt
```

To probe hardware counters where access is enabled, run
`ncu --clock-control none --set basic --launch-count 1 "$exe" 32 320 320 48 1 global 16 16`.
The [C++ driver](../../benchmarks/gpu.cpp) takes scalar width in bits,
nx, nz, time steps, measured repeats, variant, block z and block x.
