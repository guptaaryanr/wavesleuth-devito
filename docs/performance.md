# Performance and reproducibility

A stencil kernel advances the field. A forward call additionally prepares
a model and returns a survey. An inversion evaluates and ranks many such
surveys. The challenge also creates its observation and writes the results.
These boundaries produce very different speedups.

* [CPU and CUDA propagation](propagation-performance.md) covers memory layout,
  strong scaling, rooflines, launch overhead and Devito comparisons.
* [Population experiments](population-performance.md) covers scheduling,
  workspace size, GPU activity and reduction precision.
* [Reverse-mode storage](#reverse-mode-storage) compares four ways to
  recover the incident field information needed for a gradient.
* [Distributed scaling](#distributed-scaling) compares shot, ensemble
  and spatial decomposition on a single host.
* [Machine-readable measurements](../benchmarks/results/) contain the
  trials, controls and numerical checks. Run commands from the checkout
  root using the [build guide](build.md). Generate fresh data under
  `runs/benchmarks`. The plotting commands below read the committed data.

## Circle localisation

The [current measurements](../benchmarks/results/inversion/challenge.csv)
use one set of rendered public figures per challenge. Times are warm
medians in milliseconds. Each speedup divides the individual optimised
CPU median by the median for that method at the same timing boundary.

| Execution | Fixed-data search | Search speedup | Observation + inversion | Whole challenge | Whole speedup |
|---|---:|---:|---:|---:|---:|
| Individual CPU | 901.88 | 1.00× | 943.90 | 1,796.44 | 1.00× |
| Individual CUDA | 825.52 | 1.09× | 858.18 | 1,695.41 | 1.06× |
| CPU over candidates | 262.71 | 3.43× | 286.37 | 1,168.14 | 1.54× |
| Batched CUDA | 53.65 | 16.81× | 82.40 | 1,013.98 | 1.77× |

The [individual times](../benchmarks/results/inversion/challenge-times.csv)
include the shorter timer recorded by the application. For batched CUDA,
about 0.93 s still lies outside observation and inversion. Rendering and
output dominate this small problem. Timers exclude interpreter startup.

All four methods selected (0.546, 0.500), attaining intersection over
union (IoU) 0.800 and budgeted score 71.96. The winning objective
was 0.40706659245341315 and the runner-up scored 0.8294089032852848.
The [50 records](../benchmarks/results/inversion/challenge-ranks.csv) retained exactly the same ranks.
Maximum absolute objective differences against individual CPU were
zero for individual CUDA, 2.13 × 10⁻¹⁴ for OpenMP and 2.84 × 10⁻¹⁴
for batched CUDA. The maximum absolute trace difference was zero for
the observations, backgrounds and all 529,200 replayed prediction
samples per method. The two population methods each needed two batches.

### Variability across repetitions

The [published measurement](../benchmarks/results/inversion/challenge-7d52cbc.csv)
at `7d52cbc` rendered the report assets separately. Its whole-challenge
medians were 2,524, 2,163 and 1,946 ms for serial, four CPU workers and
batched CUDA. The corresponding speedups were 1.17× and 1.30×. Search
alone sped up by 3.37× and 11.84×. The [underlying trials](../benchmarks/results/inversion/challenge-times-7d52cbc.csv)
and [order control](../benchmarks/results/inversion/challenge-control-7d52cbc.csv)
show GPU search drift even with the same code.

A [second run at that revision](../benchmarks/results/inversion/challenge-repeat-7d52cbc.csv)
repeated the default trials only. Its much slower serial challenge
(4,075 ms) inflated relative CPU and GPU speedups to 2.01× and 2.31×
(2,023 and 1,762 ms). A [matched repeat](../benchmarks/results/inversion/challenge-repeat.csv)
with figure reuse took 1,978 ms serial, 1,195 ms on four workers and
962 ms on batched CUDA. Whole-challenge speedups were 1.66× and 2.06×,
with search speedups of 3.64× and 22.44×.

Both runs with figure reuse were faster in absolute time for all three
methods. Relative speedups increased against the published measurements
and decreased against the repeat at `7d52cbc`. Trials ran sequentially
on a shared laptop. Removing duplicate plots saves work outside the
search, but these measurements cannot assign the entire difference to
rendering.

### Accuracy versus budget

These are fixed-data searches. Each row reports joint search width per
axis, additional refinement count, model solves including background,
final centre spacing and the same physical results for CPU and GPU.

| Width | Refinements | Solves | Spacing | Centre error | IoU | Objective | Score | CPU ms | Batched GPU ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 1 | 50 | 0.046 | 0.020396 | 0.80000 | 0.407067 | 71.96 | 901.88 | 53.65 |
| 5 | 2 | 74 | 0.0115 | 0.008078 | 0.92623 | 0.145745 | 82.84 | 1,407.47 | 64.88 |
| 5 | 3 | 98 | 0.002875 | 0.001754 | 0.95833 | 0.078367 | 84.22 | 1,767.46 | 69.65 |
| 9 | 1 | 162 | 0.0115 | 0.009394 | 0.90244 | 0.147733 | 73.40 | 3,032.44 | 110.53 |
| 13 | 1 | 338 | 0.00511111 | 0.001197 | 0.95833 | 0.078367 | 65.03 | 6,294.08 | 142.99 |
| 17 | 1 | 578 | 0.002875 | 0.002971 | 0.98319 | 0.003597 | 48.29 | 10,686.12 | 234.72 |

The [order control](../benchmarks/results/inversion/challenge-control.csv)
warms each width-five case once and runs all six permutations of one,
two and three refinements. Each appears twice in each position. Medians
were 48.22, 62.08 and 70.69 ms. Treat small differences with caution.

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

### Measurement procedure

Run `circle-easy` with four choices of execution.
The individual paths use one optimised CPU core or CUDA for each model
and a Python candidate loop. The other paths submit one
population per level to four OpenMP workers over candidates or to CUDA
with capacity for 25 candidates. The survey and forward recurrence
stay fixed. The true centre is (0.55, 0.52) in a unit square, with
known radius 0.12 and known speed 2.2 in a background of 1.5.
The estimator receives three noise-free shots, 360 time samples per
shot and ten receivers. Only the centre is unknown.

Expanded searches vary either the width per axis or refinement count. Count raster masks separately from parameter keys.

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
  [budgeted score](../src/wavesleuth_devito/scoring.py) here is
  $100\,\mathrm{IoU}-20e/\sqrt 2-0.08N-3.75$ for Euclidean centre
  error $e$ and inversion model count $N$. Elapsed time carries no
  score penalty.
* Measure the whole `run_challenge` call with a monotonic host clock,
  including output cleanup, world, observation, inversion, plots,
  HTML and scoring. Retain its shorter internal observation plus
  inversion timer too. Separately time `grid_search_circle` on one
  fixed optimised observation NPZ including the file read and all
  search setup, without writing a reconstruction. This matches
  the [profiling boundary](population-performance.md).
* Each method runs in a fresh process. Discard one warm-up per
  default timer then take medians of three challenges and five
  searches. The extended cases follow the default searches in the
  same warmed process with three trials each. Trials are sequential
  and unrandomised. Small differences can reflect clock and load
  variation.

Use the strict CUDA extension with OpenMP. The driver pins single-threaded
hosts to CPU 0, spreads four OpenMP workers, sets one OpenBLAS thread and
`GOMP_SPINCOUNT=10000`, disables dynamic teams and unsets `OMP_WAIT_POLICY`.
Use `--default-only` for the matched budget or `--quick` for a smoke test.
The permutation control requires the full sweep. Use a separate
`--directory` for each sweep.

```bash
export PYTHONPATH="$PWD/build/cuda/native" MPLBACKEND=Agg
python -m benchmarks.inversion.challenge_batch
python -m benchmarks.inversion.challenge_batch --control
python -m benchmarks.cpu.plot_scaling
python -m benchmarks.cuda.plot_gpu
python -m benchmarks.inversion.plot_batch
```

## Reverse-mode storage

The [discrete adjoint](numerics.md#derivatives-with-respect-to-squared-slowness)
needs the coefficient $H_n$ at each variable cell in reverse time order.
The two propagating wavefields still span the whole grid. Let $N=n_x n_z$,
$A$ be the number of variable cells, $S=n_t-2$ and $b$ the bytes per
scalar. In addition to the history below, each [CPU shot](../native/src/adjoint.cpp)
uses seven planes for the incident triple, $H_n$, two adjoint levels and
a gradient. Total scratch for $P$ concurrent shots is $Pb(7N+\text{history})$.

| `storage` | What the reverse pass reads | History scalars per shot | Extra forward updates per shot |
|---|---|---:|---:|
| `full` | Every incident plane, including the two initial zeros | $(S+2)N$ | 0 |
| `selective` | $H_n$ at variable cells only | $SA$ | 0 |
| `checkpoint` | Two levels at each restart and one replayed block of coefficients | $2N\lfloor(S-1)/I\rfloor+IA$ | $S$ |
| `recompute` | Last incident triple, then successively shorter prefixes from rest | 0 | $S(S-1)/2$ |

For checkpoint interval $I$, block zero starts from rest. All other
blocks need a stored pair. With `interval=0` minimise the exact count
over $1\le I\le S$. While the floor term is constant, only the first
interval can improve the minimum. On a 65² grid with 192 updates and
33² variable cells this chose 39, using 0.81 MiB of FP64 scratch. The
same calculation at intervals 4, 16, 64 and 192 gave 3.29, 1.07, 0.89
and 1.82 MiB. The automatic choice minimises space, regardless of time.

`memory_bytes` caps the additional numerical buffers across shots.
The solver rejects a positive limit too small for one shot. Allow extra
space for the persistent solver, host inputs and results, allocator,
runtime and optimiser. [CUDA](../native/src/adjoint_cuda.cuh) retains
full history for one shot at a time. For $G$ gathers, $R$ receivers
and $Q=Gn_tR$ samples the extra device storage for a weighted gradient
is $b[(S+2+g)N+2Q]$, with $g=1$ for one gather and 2 otherwise.
Omitting the weights saves $bQ$ bytes. The two rolling levels already
belong to the solver.

### Measured trade-offs

The [39 cases](../benchmarks/results/inversion/adjoint-storage.csv)
use a smooth speed anomaly, fourth-order differences, a sponge, twelve
receivers and three sequential shots unless varied. Every repeated
prediction, residual, loss and projected gradient equalled the serial
full-history result exactly in its field precision. The main comparison
uses 129² nodes, 65² variable cells, 384 updates and FP64.

| Execution | Storage | Workers | Scratch MiB | Peak host RSS MiB | Median ms |
|---|---|---:|---:|---:|---:|
| Serial | Full | 1 | 49.90 | 83.71 | 130.34 |
| Serial | Selective | 1 | 13.27 | 47.12 | 102.36 |
| Serial | Checkpoint, 55 | 1 | 4.19 | 37.95 | 144.21 |
| OpenMP | Full | 3 | 149.69 | 183.50 | 94.34 |
| OpenMP | Checkpoint, 55 | 3 | 12.56 | 46.33 | 53.00 |
| OpenMP, 56 MiB cap | Full | 1 | 49.90 | 83.91 | 125.21 |
| OpenMP, 56 MiB cap | Selective | 3 | 39.80 | 73.77 | 51.73 |
| OpenMP, 56 MiB cap | Checkpoint, 55 | 3 | 12.56 | 46.29 | 54.86 |
| CUDA | Full | 1 shot at a time | 49.47 device | 139.26 | 99.59 |

Replaying once cost time on a single core. With a 56 MiB cap it let
all three shots advance concurrently and more than halved elapsed time
relative to full storage. Selective storage also fit all three and
avoided replay. Its advantage depends on the mask. Allowing all 65²
cells to vary in the smaller case left only 6.41 versus 6.48 MiB for
selective and full storage. For the central 33² region CUDA took
45.13 ms versus 12.81 ms for serial full history. At 129² CUDA was
faster than serial full history but slower than checkpointed OpenMP.

* At 33², doubling the record from 48 to 96 updates raised serial
  full-history time from 0.94 to 1.85 ms. Recomputing prefixes took
  10.05 and 41.01 ms, consistent with quadratic work.
* At 65², doubling updates from 96 to 192 raised FP64 full scratch
  from 3.38 to 6.48 MiB. At 192 updates FP32 halved space to 3.24 MiB
  but took 28.30 ms. A separate replay found 588 subnormals among
  54,925 sampled incident values from the final shot in FP32 and none
  in FP64.

The [FP32 control](../benchmarks/results/inversion/adjoint-underflow.csv)
repeated the 65² full-history case four times in one process. Gradual
underflow gave medians of 30.17 and 27.19 ms in the first and last runs.
Treating subnormal inputs and outputs as zero gave 16.53 and 15.25 ms
in the middle two runs. The loss and gradient norm were unchanged here.
This explains much of the slowdown on this host, consistent with
[earlier propagation controls](propagation-performance.md#serial-reference).
Flushing changes the arithmetic and can discard weak signals. The solver
leaves the caller's mode intact.

### Repeating the storage comparison

The [driver](../benchmarks/inversion/adjoint_storage.py) starts a fresh
Linux process per case. One warm-up precedes three timed `loss_gradient`
calls including allocations, forward propagation, replay, reverse
propagation, transfers and Python results. Survey construction and
observation synthesis precede timing. Read the process high-water mark
before the full-history control. RSS includes the host runtime and
excludes device memory. Scratch counts sum requested buffer sizes.
These short runs on the [test laptop](#measurement-host-and-calibration)
do not resolve small timing differences.

Use the [release build](build.md#native-python-openmp-and-cuda) with
OpenMP, default strict arithmetic and optional CUDA. Omit `--cuda` on
a CPU-only installation.

```bash
mkdir -p runs/benchmarks
export OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=false OMP_NUM_THREADS=3
export OMP_PROC_BIND=spread OMP_PLACES=threads GOMP_SPINCOUNT=1000
unset OMP_WAIT_POLICY OMP_THREAD_LIMIT
python benchmarks/inversion/adjoint_storage.py --cuda > runs/benchmarks/adjoint-storage.csv
# Optional x86-64 control, using cc to switch modes inside this process only
python benchmarks/inversion/adjoint_storage.py --underflow-control > runs/benchmarks/adjoint-underflow.csv
```

## Measurement sources

The unsuffixed challenge files measure the shared-figure reporting
path used in this tree. The derivative, storage and field experiments
also use the current implementation. Earlier measurements use the
following revisions. The commands in these guides run equivalent
experiments with the current
checkout. For the original experiments use the indicated source and driver
revisions with the same environment.

| Study | Revision |
|---|---|
| Devito baseline and [JIT profile](../benchmarks/results/reference/profile.json) | `d4d293e7f36872071a391159595b833ab7ead3d0`, checks recorded in `220b66f67c6177760b65392c52d24684c9485563` |
| Serial, interop and [comparison](../benchmarks/results/reference/comparison.json) | `608e66d9680ce4d240786ee268292381b553bb79` |
| SIMD, OpenMP and CPU calibration | `ef67b67e38e0470984dfc1e9713abe6041ac7c28` |
| GPU calibration, kernels, forward comparisons and individual inversion | `031a8a9363fdf19f1ca75dac04934819d3030608` |
| Native populations and application integration | `d026562e812aa1c214dabc4f0f58543372d23cbf` and `f8240f1d821075cbac9bf9883cedfe4365b21c29` |
| Population experiment drivers, results and suffixed challenge samples | `7d52cbc55afeeabd237abf8a8dc3ac1609fe2a9f` |

Use Python 3.12.3 with [pinned dependencies](../benchmarks/constraints.txt)
and pybind11 3.1.0 for the native comparisons. Record compiler flags,
CPU affinity, thread count, GPU architecture, runtime versions and
underflow mode with new measurements. CSV timing columns specify their
units. Whole calls use milliseconds, with separate microsecond or
nanosecond diagnostics. The CPU scaling reader also accepts the recorded
`seconds` field. Warm-up and sample counts depend on the unit of work.

## Measurement host and calibration

Measurements on 17 December 2026 used the following laptop and WSL guest.

### Windows host and Linux guest

Windows 11 Home reported a Core Ultra 9 185H with 16 cores and 22 logical
processors on the Balanced power plan. [Intel's specification](https://www.intel.com/content/www/us/en/products/sku/236849/intel-core-ultra-9-processor-185h-24m-cache-up-to-5-10-ghz/specifications.html)
gives the core types and frequency ranges. The cache sizes below come
from the [Windows topology records](../benchmarks/results/cpu/windows-topology.txt) returned by
[`GetLogicalProcessorInformationEx`](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getlogicalprocessorinformationex).

| Host core type | Cores × threads | Base / max turbo GHz | L1 data / instructions per core | Unified L2 |
|---|---:|---:|---:|---|
| Performance | 6 × 2 | 2.3 / 5.1 | 48 / 64 KiB | 2 MiB per core |
| Efficient | 8 × 1 | 1.8 / 3.8 | 32 / 64 KiB | 2 MiB per four cores |
| Low-power efficient | 2 × 1 | 1.0 / 2.5 | 32 / 64 KiB | 2 MiB for the pair |

The Windows masks show six SMT pairs and ten single-thread cores, nine
2 MiB L2 caches and a 24 MiB L3 shared by logical processors 0–19. The
last two processors share an L2 outside that L3 mask. Cache lines are
64 bytes. The host numbering has no established mapping to guest IDs.

Windows `Get-CimInstance Win32_PhysicalMemory` reported eight 2 GiB
devices, each 16 bits wide, split evenly across two controllers.
SMBIOS type 35 denotes [LPDDR5](https://www.dmtf.org/sites/default/files/standards/documents/DSP0134_3.8.0.pdf#page=104).
At the configured 7,467 MT/s, an ideal transfer over all eight paths
would give `7,467 × 10⁶ × 8 × 2 = 119.472 GB/s`. This assumes every
transfer carries useful data. The CPU shares memory with the host.

Ubuntu 24.04.5 on kernel `6.18.58.1-microsoft-standard-WSL2` reported
7.47 GiB RAM, one NUMA node, CPUs 0–21 allowed and no further cgroup
CPU or memory cap. `lscpu -e` grouped the virtual processors in 11
adjacent pairs. Linux sysfs described a 48 KiB L1d, 64 KiB L1i and
2 MiB L2 per pair, plus one 24 MiB L3 across all 22. In particular,
the guest's 22 MiB aggregate L2 overstates the host's 18 MiB.
Binding workers controls guest placement only.

The guest reported 3,071.999 MHz and Windows CIM sampled 2,300 MHz.
Neither establishes sustained per-core frequency. No CPU frequency
driver, thermal zones or CPU performance monitoring unit were visible
in the guest. A user-mode CPU-cycle request via `perf_event_open`
returned `ENOENT`. Wall time includes preemption, host contention and
any clock or thermal variation. There are no measured DRAM byte counts.

### CPU calibration

The [raw CSV](../benchmarks/results/cpu/hardware.csv) preserves nine timed trials per configuration
after one warm-up trial in a fresh process. Entries below give medians
and the middle 50% of trials in brackets, using the third and seventh
sorted observations. The first eight rows use spread binding with the
runtime's default spin count. The final three change only the spin
count to 1,000. Times use `omp_get_wtime`.

| Workers | Spin | Useful GB/s | FP32 GFLOP/s | μs per barrier |
|---:|---|---:|---:|---:|
| 1 | default | 16.69 [16.16, 18.78] | 69.79 [66.51, 70.62] | 0.16 [0.16, 0.16] |
| 2 | default | 24.99 [23.61, 26.08] | 107.01 [105.45, 113.06] | 0.26 [0.23, 0.28] |
| 4 | default | 47.44 [43.97, 48.73] | 247.91 [222.86, 280.20] | 0.49 [0.47, 0.51] |
| 6 | default | 38.14 [37.57, 38.88] | 215.22 [196.20, 227.15] | 0.86 [0.81, 1.00] |
| 8 | default | 43.11 [42.47, 45.23] | 221.30 [211.56, 237.67] | 0.90 [0.87, 0.94] |
| 11 | default | 49.81 [48.09, 52.05] | 313.73 [299.62, 317.14] | 0.93 [0.91, 1.05] |
| 16 | default | 41.37 [39.04, 43.38] | 393.83 [326.87, 417.09] | 3.09 [2.62, 7.25] |
| 22 | default | 9.40 [8.33, 10.50] | 180.21 [167.30, 195.13] | 9,937.75 [9,180.15, 11,185.48] |
| 8 | 1,000 | 45.12 [44.27, 46.10] | 285.57 [279.79, 320.24] | 20.44 [16.23, 38.06] |
| 16 | 1,000 | 45.78 [43.97, 48.85] | 433.93 [399.41, 449.88] | 289.21 [262.11, 295.48] |
| 22 | 1,000 | 44.29 [44.00, 44.56] | 458.37 [434.20, 475.80] | 441.54 [418.94, 597.19] |

**Bandwidth.** Parallel static first touch initialises three 64 MiB
arrays. Each timing includes a parallel region with three full passes
of `a = b + 3c` and a barrier per pass. Counting two reads and a write
gives 12 useful bytes per element. Disassembly shows packed multiply,
add and ordinary `vmovups` stores. Allowing another 4 bytes for fetching
each destination line before replacement gives an estimated 16 bytes.
The 11-worker median then corresponds to 66.41 GB/s of modelled traffic.
Use matching byte conventions on both sides of a roofline calculation.

**Arithmetic.** Each worker performs 2²² iterations of eight independent
FP32 vector FMAs. Disassembly confirms eight register-only
`vfmadd132ps` instructions in the loop. This timing includes team
entry, one CPU sample per worker, checksum reduction and exit. Equal
work per worker leaves the team waiting for its slowest member. Treat
the result as a workload-specific throughput measurement.

**Scheduling.** With eight workers, close placement gave 38.87 GB/s,
spread gave 43.11 and unbound gave 43.08. At two workers close beat
spread, 28.00 versus 24.99. Each worker's sampled guest CPU stayed
constant across all nine trials even in the two unbound runs. These
samples cannot detect migrations between observations. Placement,
asymmetric cores and changing load can all affect scaling.

Each barrier timing divides a parallel region containing 2,048 empty
barriers by that count, amortising team entry and exit. At 22 workers
even the preliminary run exceeded 40 seconds, so both full-team cases
use 64 barriers per trial. The large improvement at 22 workers with a
lower [libgomp spin count](https://gcc.gnu.org/onlinedocs/libgomp/GOMP_005fSPINCOUNT.html)
implicates waiting policy and scheduling when every vCPU is occupied.
Shorter spinning also raises the barrier cost at 8 and 16 workers.
The 22-worker result alone cannot justify a universal spin limit.

### RTX 4070 Laptop GPU

The WSL 2 host used Ubuntu 24.04.5, Windows
WDDM driver 610.88, CUDA driver API 13.3, CUDA runtime 13.3.29,
NVCC 13.3.73 and G++ 13.3. CUDA device 0 and `nvidia-smi -q` reported
the following configuration.

| Resource | Observed or architectural limit |
|---|---|
| Ada Lovelace, compute capability 8.9 | 36 streaming multiprocessors (SMs), 128 CUDA cores each |
| Execution | 32 threads per warp, 1,024 threads per block, up to 1,536 threads or 48 warps and 24 blocks per SM |
| Registers | 65,536 32-bit registers per SM and per block, 255 per thread |
| Unified L1, texture and shared storage | 128 KiB per SM, up to 100 KiB shared, 48 KiB per block by default or 99 KiB dynamic with opt-in |
| L2 | 32 MiB shared across SMs |
| GDDR6 | 8 GiB installed, 8,187.5 MiB CUDA-visible, 7,054 MiB free at probe start |
| Host link | PCIe 4.0 ×8, one asynchronous copy engine reported |

The [Ada architecture](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf)
also supports FP16, BF16 and reduced-precision Tensor Core modes including
TF32 and FP8. The scalar CUDA tests use FP32 and FP64, with a reported
throughput ratio of 64 and a measured ratio of 62.7. The runtime's
1,605 MHz clock attribute did not track boost. SM clocks sampled before
and after the probe were 210 and 2,505 MHz, with temperatures of 55 and
58 °C. At 2,505 MHz the ideal FP32 FMA rate would be 23.09 TFLOP/s.
Clock and power settings were left unchanged.

### CUDA calibration

The [raw timings](../benchmarks/results/cuda/hardware.csv) include both CUDA events and elapsed
host time. Values below are medians of nine trials after three warm-ups.
Brackets give the third and seventh sorted rates. For transfers, wall
time runs from before the start event through completion of the stop
event, including any host staging. For device kernels the rate uses
elapsed event time. A single stream serializes the operations.

| Operation | Median ms | Rate [middle 50%] |
|---|---:|---:|
| Pageable host → device | 15.181 | 8.84 [7.58, 9.17] GB/s |
| Pageable device → host | 14.376 | 9.34 [9.01, 10.02] GB/s |
| Pinned host → device | 11.223 | 11.96 [11.96, 12.00] GB/s |
| Pinned device → host | 10.882 | 12.33 [12.20, 12.52] GB/s |
| Device copy kernel | 1.363 | 196.88 [195.35, 211.60] GB/s |
| Device triad kernel | 1.973 | 204.06 [199.50, 219.80] GB/s |
| FP32 FMA | 4.093 | 18,888.53 [17,797.61, 18,893.26] GFLOP/s |
| FP64 FMA | 4.010 | 301.24 [283.91, 301.62] GFLOP/s |

Each array spans 128 MiB. The device copy counts 8 useful bytes per
element and the triad `c = a + 3b` counts 12. These rates estimate
streaming bandwidth from logical traffic. The arithmetic probe launches
576 blocks of 256 threads. Each thread runs eight independent FMA
chains for 32,768 FP32 or 512 FP64 iterations, counting two FLOP per
FMA. Disassembly confirmed 32 FFMA or DFMA instructions per four
unrolled iterations. PTXAS reported no spills. The final triad is
checked elementwise and the arithmetic outputs for finite positive values.

Using the triad and FMA medians as empirical roofline limits places the
balance points at 92.6 FP32 and 1.48 FP64 FLOP per byte. An array that
fits in L2 can exceed this streaming rate. Divisions, dependencies and
launch gaps can reduce achieved throughput. Even pinned transfers here
are about 17 times slower than the device triad per useful byte, a
reason to keep simulation state resident between steps.

Nsight Systems 2026.1.3 supplied CUDA activity traces. Nsight Compute
2026.2.1 returned `ERR_NVGPUCTRPERM` even for basic launch metrics.
Actual cache transactions, bank conflicts and occupancy were unavailable.
The disassembly tools were cuobjdump and nvdisasm 13.3.73. See the
[verification limits](verification.md) for Compute Sanitizer on WDDM.

### Repeat the machine probes

The CPU probe uses AVX2 and FMA on x86-64. Adjust process masks and CUDA
architecture for the target. Put `nvcc` and profiler tools on `PATH`.

```bash
set -eo pipefail
dir=runs/benchmarks/cpu
mkdir -p "$dir"
g++ -std=c++20 -O3 -DNDEBUG -march=native -mprefer-vector-width=256 \
    -ffp-contract=off -fopenmp -Wall -Wextra -Wpedantic benchmarks/cpu/machine.cpp -o "$dir/machine"
objdump -Cd -Mintel "$dir/machine" > "$dir/disasm.txt"
export OMP_DYNAMIC=false OMP_PLACES=threads
unset OMP_WAIT_POLICY GOMP_SPINCOUNT
probe_teams() {
    local binding=$1
    shift
    for p in "$@"
    do
        OMP_PROC_BIND=$binding OMP_NUM_THREADS=$p "$dir/machine" |
            awk -v b="$binding" -v s="${GOMP_SPINCOUNT:-default}" 'NR>1 {print b "," s "," $0}'
    done
}
{
    echo 'binding,spin,threads,trial,triad_ms,GB_s,fma_ms,GFLOP_s,barriers,barrier_us,guest_cpus'
    probe_teams spread 1 2 4 6 8 11 16 22
    probe_teams close 2 8
    probe_teams false 2 8
    GOMP_SPINCOUNT=1000 probe_teams spread 8 16 22
} > "$dir/hardware.csv"
dir=runs/benchmarks/cuda
mkdir -p "$dir"
nvcc -std=c++20 -O3 -arch=sm_89 -lineinfo -Xptxas=-v benchmarks/cuda/gpu_machine.cu -o "$dir/gpu_machine"
"$dir/gpu_machine" > "$dir/hardware.csv"
```

## Sparse rows and matrix-free smoothing

The [CPU experiment](../benchmarks/cpu/diffusion.py) compares three
ways of applying the same [implicit system](numerics.md#finite-volume-regularisation)
as the GPU study below. Independently build five diagonals from series
resistances with SciPy. Check every compressed sparse row (CSR) offset,
column and coefficient, then compare every product with SciPy's.
The [samples](../benchmarks/results/cpu/diffusion.csv) alternate method
order after one warm-up. Each entry below is a median time in milliseconds
over five Python calls, including output allocation.

| Grid | Precision | SciPy CSR | Native CSR, 1 worker | Native CSR, up to 4 | Stencil, 1 worker | Stencil, up to 4 |
|---|---|---:|---:|---:|---:|---:|
| 65² | FP64 | 0.0119 | 0.0134 | 0.0092 | 0.0109 | 0.0242 |
| 513² | FP64 | 1.35 | 1.59 | 0.625 | 0.696 | 0.355 |
| 1025² | FP32 | 3.25 | 5.04 | 1.91 | 2.45 | 1.34 |
| 1025² | FP64 | 4.35 | 6.37 | 2.89 | 2.84 | 1.53 |

At 1025² the two FP64 face arrays occupy 16.0 MiB. Native CSR needs
88.1 MiB with 64-bit indices and offsets. SciPy uses 64.1 MiB with
32-bit indices. Assembly took 84.8 ms for native CSR from existing
faces and 41.1 ms for SciPy from cell coefficients, one sample each.
Count the stored payload and two vectors per product to get logical
rates of 37.7 GB/s for native CSR and 21.9 GB/s for the stencil with
four workers. The faster stencil needs fewer bytes per result.

In the original cell loop, checking neighbours required integer
division and remainder for every cell. The serial FP64 stencil took
20.47 ms at 1025², slower than CSR despite lower storage. Splitting
off the end cells of each row leaves unit-stride interior accesses
and permits SIMD across $z$. With this layout and the
[scaled flux](verification.md#checking-model-smoothing-independently)
the whole 29-step serial solve went from 855.65 to 297.56 ms.
Commit `b9a2ede` contains the earlier cell loop and the original
measurements in the same two CSV files.

SciPy's single-thread CSR Jacobi CG, including the diagonal, a Python
iteration counter and no assembly, took 107.8 ms in FP32 and 367.8 ms
in FP64 at 1025². The corresponding serial native medians were 131.6
and 297.6 ms. All four used the same step counts within each precision
and passed the independent residual check. A faster product alone
does not guarantee a faster solve. Native PCG uses FP64 reductions,
checks for invalid updates and explicitly retests convergence.

## Device-resident implicit smoothing

The [device solver](../native/src/diffusion_cuda.cu) applies the
[PCG recurrence](numerics.md#conjugate-gradients) to a backward Euler
step on the model grid. Write $w_{ij}=w_{ji}$ for face conductance
including inverse spacing squared. With zero exterior flux,

$$
(Ap)_i=p_i+\tau\sum_{j\sim i} w_{ij}(p_i-p_j),
\qquad M_{ii}=1+\tau\sum_{j\sim i}w_{ij}.
$$

For nonnegative $\tau$ and conductances every diagonal entry is at
least one. Compute its reciprocal once per cell. This fixed Jacobi
map is SPD. Since $q=Ap$ and $p^Tq$ require the same centre and
result, a fused stencil can emit both $q_i$ and a block sum of $p_iq_i$.
The separate control reads $p$ and $q$ again in a dot kernel.
Keep $q$ for the residual update in both variants.

For $\rho=r^TM^{-1}r$ the device computes $\alpha=\rho/(p^Tq)$
before updating $x,r,z=M^{-1}r$ together. Reduce $r^Tr$ and $r^Tz$
in the same pass and record whether any entry of $x$ changed. A
single host read per iteration supplies the stopping check and the
next $\beta=\rho_{\rm new}/\rho$. Compute $p=z+\beta p$ only when
another step is needed. Verify apparent convergence with a fresh
$b-Ax$ and restart on failure if iterations remain. In the timed cases
only the final solution returns as a full vector.

The grid uses up to 2,048 blocks of 256 threads with a grid stride.
Each thread accumulates FP64 products, even for FP32 fields. Warp
shuffles reduce 32 lanes, shared memory holds eight warp sums and
one warp combines them. A final block reduces partial sums, without
floating-point atomics. A solve uses nine device planes for two sets
of faces, $b$, $x$, its tentative replacement, $r$, $p$, $q$ and
the reciprocal diagonal. Partial reductions add 32 bytes per block.
Keeping a tentative iterate lets a failed update preserve $x$.
If the squared norm is zero, subnormal or nonfinite the solver
retrieves the residual to use a scaled norm on the host.

### Complete solver costs

The [comparison](../benchmarks/results/cuda/diffusion.csv) uses
unit square cells, $\tau=0.75$, diffusivity 1 on the first
$\lfloor n/2\rfloor$ rows and 0.1 elsewhere, and a Gaussian random
right hand side with seed 42. All variants required 15 updates at
relative tolerance $10^{-5}$ in FP32 and 29 at $10^{-10}$ in FP64.
An independent FP64 flux balance met the corresponding tolerance in
every timed solve. Compare hardware within a row since the two
precisions target different errors.

| Grid | Precision | Serial ms | OpenMP ms (up to 4) | Separate CUDA ms | Fused CUDA ms |
|---|---|---:|---:|---:|---:|
| 65² | FP32 | 0.45 | 0.56 | 3.38 | 2.31 |
| 65² | FP64 | 0.75 | 0.76 | 3.01 | 3.26 |
| 513² | FP32 | 28.38 | 20.25 | 8.05 | 7.57 |
| 513² | FP64 | 59.10 | 39.28 | 13.64 | 13.06 |
| 1025² | FP32 | 131.56 | 56.18 | 16.77 | 16.71 |
| 1025² | FP64 | 297.56 | 131.90 | 33.06 | 33.56 |

Wall time surrounds `solve` in Python, including input checks, Jacobi
setup, allocations, transfers and returned results. Face construction
and independent verification are outside this interval. Reverse the
method order on alternate trials and report medians of four trials
after a warm-up per method.

The 65² case needs two blocks of up to 4,096 elements for the
[CPU reductions](../native/src/parallel.hpp). Initially, requesting four
workers alternated between teams of four for row kernels and two for
Krylov vectors. A [paired control](../benchmarks/results/cpu/diffusion-teams.csv)
measured 21.20 ms in FP64 versus 2.21 ms with two requested throughout.
Capping every stage of the solve by the vector team avoids repeated
size changes. A [repeat](../benchmarks/results/cuda/diffusion-control.csv)
using this cap, a parallel diagonal pass and the row stencil gave
0.83 and 0.82 ms respectively. Both now use at most two workers.

In an earlier mixed experiment, the large FP64 separate variant
sometimes took over 180 ms following a CPU solve, while the same
kernel sequence took about 30 ms in isolation. Repeat the large GPU
cases without intervening CPU solves to test order sensitivity. The
latest eight trials per variant gave 31.75 ms separate and 37.01 ms
fused in FP64 with overlapping ranges, and 16.74 and 16.66 ms in
FP32. There is little evidence of a consistent full-solve win.

### What fusion changed

A separate [Nsight Systems trace](../benchmarks/results/cuda/diffusion-activity.csv)
checks the actual kernel and transfer counts. For $k$ iterations with no
restarts, the fused path uses $5k+3$ launches, saving $k$ launches.
Both variants upload the two face arrays and right hand side. There
are $k+2$ scalar reads of 24 bytes each, including the initial and
final residual checks. Match host copies by CUDA correlation ID and
include the immediately following stream waits. These are medians of
three traced solves per variant following one warm-up.

* At 65² in FP64, fusing the stencil and partial dot took 0.135 ms
  across all 29 iterations versus 0.177 ms separately. All fused-path
  kernels took 0.494 ms in a 3.027 ms interval from the first kernel
  to the last scalar read. The 31 reads occupied only 0.052 ms of
  device copy time, while the corresponding host copy and synchronise
  calls occupied 2.117 ms. The host waits overlap GPU work. Adding
  those durations would count some time twice.
* At 1025² in FP32 the same kernel pair went from 1.643 to 1.197 ms.
  The fused iterate and residual update alone took 3.635 ms.
  For FP64 the product medians were 7.779 and 8.058 ms with overlapping
  ranges. Removing one launch and an extra vector pass per iteration
  did not reliably reduce complete solve time.

For logical bandwidth count each distinct stencil operand once. With
$b$ bytes per scalar, reading $p$ and all interior face weights and
writing $q$ gives $b(2n^2+2n(n-1))$ bytes per application. The separate
dot adds $2bn^2$. Divide by stencil and partial dot kernel time,
excluding final reduction and scratch. At 1025² the fused rates were
211 GB/s in FP32 and 121 GB/s in FP64. The separate rates were 230
and 188 GB/s. Cache reuse can raise these rates above the streaming
triad. They do not measure DRAM traffic.

### Accuracy floor

At 65² the [tolerance sweep](../benchmarks/results/cuda/diffusion-precision.csv)
found one FP32 restart at $10^{-7}$. At $10^{-8}$ the final recursive
relative residual was $5.85\times10^{-9}$ but direct recomputation
gave $4.70\times10^{-8}$ and independent FP64 fluxes gave
$4.17\times10^{-8}$. The solver reported the 100-step limit after
38 restarts. FP64 met the same target in 23 steps without restarting.
FP64 dot products cannot prevent drift from rounded vector updates.

Run the [experiment](../benchmarks/cuda/diffusion.py) with the
[OpenMP and CUDA release build](build.md#native-python-openmp-and-cuda).
The CPU comparison uses SciPy. Only the last command needs Nsight Systems.

```bash
mkdir -p runs/benchmarks/cpu runs/benchmarks/cuda
python -m pip install -c benchmarks/constraints.txt scipy
export OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=false OMP_NUM_THREADS=4
export OMP_PROC_BIND=spread OMP_PLACES=threads GOMP_SPINCOUNT=1000
unset OMP_WAIT_POLICY OMP_THREAD_LIMIT
python -m benchmarks.cpu.diffusion > runs/benchmarks/cpu/diffusion.csv
python benchmarks/cuda/diffusion.py > runs/benchmarks/cuda/diffusion.csv
python benchmarks/cuda/diffusion.py --control > runs/benchmarks/cuda/diffusion-control.csv
python benchmarks/cuda/diffusion.py --precision > runs/benchmarks/cuda/diffusion-precision.csv
python benchmarks/cuda/diffusion.py --profile > runs/benchmarks/cuda/diffusion-activity.csv
```

## Distributed scaling

**Scope.** All MPI timings below are single-node measurements on
a shared WSL2 guest on an Intel Core Ultra 9 185H. The guest exposed
22 logical CPUs in 11 sibling pairs, one NUMA domain and 7.5 GiB of
RAM. The build used GCC 13.3, Release `-O3 -march=native`, OpenMP,
MPICH 4.3.2 and CUDA 13.3 for an RTX 4070 Laptop GPU (8,188 MiB).
The scaling curves use CPU ranks only. The separate mixed test uses
one GPU and one CPU rank. No inter-node network or multiple GPUs
were available.

### Choosing a distribution axis

The [single-device profile](../benchmarks/results/mpi/profile.csv)
times [complete FP64 calls](../benchmarks/mpi/profile.py) on a
four-shot crosswell survey, with one warm-up and five measured
calls. Times include host results. The grid spans the same 48 × 40 m
window. Keep the 26 ms record and halve the time step on the
finest grid to meet the CFL condition.

| Grid and samples | Serial prediction | CUDA prediction | Serial loss + gradient | CUDA loss + gradient | Serial checkpoint gradient |
|---|---:|---:|---:|---:|---:|
| 49 × 41 × 261 | 5.33 ms | 25.60 ms | 13.43 ms | 71.21 ms | 18.75 ms |
| 97 × 81 × 261 | 17.66 ms | 20.82 ms | 45.74 ms | 74.61 ms | 61.45 ms |
| 193 × 161 × 521 | 135.03 ms | 53.37 ms | 423.64 ms | 190.42 ms | 481.06 ms |

With $N$ cells, $S$ sequential shots, $K$ updates and $R$ receivers,
a forward or adjoint action costs $O(SK(N+R))$. The tangent advances
two fields. One normal product combines a tangent, an adjoint and
$O(N)$ prior work. A single [resolution contrast](verification.md#what-does-one-reconstructed-value-measure)
needs a normal solve plus two wave actions. At 49 × 41 cells,
the joint change fit took 26 CG updates and 753 ms on one CPU worker
versus 3,403 ms on the GPU. One resolution contrast took 54 updates
and 1,501 versus 7,205 ms. These small fields leave little work
per device launch. CUDA won on both large-grid wave operations.
The profile compares final outputs with the corresponding serial
result, including the full-history gradient for checkpointing.
The sampled outputs agreed exactly on this build.

A repeat from the fine [synthetic instrument](inversion.md#what-enters-the-estimate)
took 19.1 ms on CPU. Constructing 42 tangent signatures once took
577 ms. The host scan then took 1.47 ms per repeat. These observations
motivate distributing whole trials in the [rare-event study](verification.md#rare-false-alarms).
Each rank can reuse its own signatures and send two scalars per pair.
For a **single** inverse fit, distribute shots and exchange model
vectors. For one large forward shot, distribute the wave planes.

### Storage and feasibility

A rolling propagator uses $O(N)$ state plus traces. For a reverse
action on one CPU worker, full history takes $8N(K+2)$ bytes in
FP64. At 193 × 161 cells the total measured reverse workspace
fell from 125.2 to 16.6 MiB with [checkpoint replay](#reverse-mode-storage),
at the cost of 2,076 additional forward updates across the four
shots. The CSV's history and reverse byte counts apply only to
the gradient rows. Zero in other rows means unmeasured.

For scale, a hypothetical 0.05 m grid with 0.01 ms sampling uses
961 × 801 cells and 2,601 samples. A single full history would
require 14.92 GiB, exceeding both available host RAM and device
memory individually. With every cell active, the CPU checkpoint
formula gives about 881 MiB of reverse workspace per worker at
an interval of 65 updates. These are capacity estimates. We did
not allocate that history. Distributing shots cannot make an
oversized **per-shot** history fit. For the measured inverse problems,
checkpointing already fits comfortably. Spatial decomposition is
therefore limited to forward propagation. A spatial reverse would
also need a verified transpose of halo and acquisition operations
and a local replay policy.

### Timing protocol and scaling problems

The [launcher](../benchmarks/mpi/scaling.py) shuffles 72 configurations
with seed 7021. Each starts a fresh job, warms up once and times five
repetitions. The [native benchmark](../benchmarks/mpi/scaling.cpp)
aligns ranks at a barrier and reports the largest local elapsed time
per repetition. Exclude startup, solver construction, synthetic data
preparation for the fit, the trailing barrier and reference checks.
Include in-call validation, allocations, communication and the entire
CG iteration sequence. After timing, compare the final result with
an independent serial execution of the same numerical problem. This
one error appears in each repetition row. The serial reference can
use a full grid even when the timed solve holds local slabs only.

* **Spatial** uses a heterogeneous fourth-order sponge problem with
  120 updates, one off-grid pulse and 17 receivers. Small, medium and
  large grids are 96 × 96, 384 × 320 and 960 × 768. This spans tiny
  cache-resident slabs through a 22.5 MiB working set for the largest
  one-rank solver. The wave travels about 45 m, so these are stencil
  throughput tests with many initially quiet cells. Weak scaling
  holds 128 × 384 cells per rank by extending the domain in $x$.
* **Gradient** uses 97 × 81 cells, 261 samples, 13 receivers and
  eight shot depths. **Inverse** uses the coarse 49 × 41 grid,
  the interwell mask, the same records in time and depth and a
  relative CG tolerance of $10^{-7}$. Invert a noise-free nonlinear
  difference on the nominal grid. Weak runs use two shots per rank,
  varying the depth spacing. Scale both penalty coefficients by
  $S/8$ to keep their weight relative to the average data misfit.
  Strong solves took 50 updates, weak solves 50–51.
* **Ensemble** uses 96 localised changes. The first three quarters
  use one shot each, the remainder five each. This deliberately
  sorted workload tests scheduling. Weak runs use 24 trials per rank.
  The output is one trace norm per experiment. The scientific study
  separately exercises the noisy, fine-grid detector.

![Single-node CPU scaling for four different workloads](../benchmarks/results/mpi/scaling.png)

The [raw repetitions](../benchmarks/results/mpi/scaling.csv) give
strong speedup $T_1/T_p$, efficiency $T_1/(pT_p)$ and weak efficiency
$T_1/T_p$ using medians. Each baseline uses one MPI rank with the
same algorithm and one thread. For the hybrid comparisons count all
workers. The dashed lines show ideal scaling. The plot uses cyclic
assignment, full-history gradients and solves, and overlapping exchange
on the medium strong grid.

| Operation | 1 rank | 2 ranks | 4 ranks | 8 ranks | Strong efficiency at 8 | Weak efficiency at 8 |
|---|---:|---:|---:|---:|---:|---:|
| Ensemble | 264 ms | 166 ms | 80.9 ms | 63.9 ms | 51.6% | 44.7% |
| Gradient | 104 ms | 54.0 ms | 33.9 ms | 25.7 ms | 50.5% | 50.5% |
| CG solve | 2,736 ms | 1,497 ms | 801 ms | 1,091 ms | 31.3% | 50.3% |
| Slabs | 27.1 ms | 13.3 ms | 7.24 ms | 8.77 ms | 38.7% | 28.7% |

Across the sweep the largest relative differences were below
$4\times10^{-17}$ for spatial traces, $1.4\times10^{-16}$ for
gradients and $3.2\times10^{-7}$ for the recovered increment.
Ensemble rows matched exactly. The inverse residual tests convergence
in the normal equations. It need not bound the solution error by
the same tolerance.

### Predicting time and accounting for lost speedup

The [analysis](../benchmarks/mpi/analyse.py) starts with a constant
per-shot cost. For rank loads $s_r$ in equivalent shots, predict
$T_p=T_1\max_r s_r/\sum_r s_r$. For a balanced eight-shot gradient
this gives 13.0 ms at eight ranks. The measured mean rank work was
19.8 ms with 5.59 ms inside collectives. The eight-shot CG solve
required about 1.67 MB of logical collective payload per rank across
the entire solve. The gradient needed 62,880 bytes. These counts
charge one operand per collective, independent of transport topology.
For a broadcast or reduction of $m$ bytes a simple tree model costs
$O((\alpha+\beta m)\log p)$ with startup $\alpha$ and seconds per
byte $\beta$. The simple shot prediction omits this cost and root
vector work.

Moving from four to eight ranks reduced the shots per rank from
two to one. Yet the median of mean rank wave time grew from 701 to
761 ms per solve, and collective time from 103 to 313 ms. A pure
communication explanation misses the slower computation itself.
Repeated collective waits also expose stragglers at **each** product,
even if their total wave times are similar. The [reverse-order control](../benchmarks/results/mpi/control.csv)
gave 1,145 ms at four and 1,195 ms at eight, with overlapping trial
ranges. Four ranks gave the lower median twice. A portable optimum
cannot be inferred from these two jobs.

For the uneven ensemble at eight ranks, contiguous blocks put 60
shot equivalents on the busiest rank versus 24 on average. The model
predicts 84 ms for blocks and 33 ms for cyclic assignment. Measurements
were 115 and 64 ms. Cyclic scheduling reduced work imbalance from
160% to 21% and the mean fraction spent in MPI from 62% to 18%.
The repeated timings were 115 and 75 ms. This change needs no
dynamic dispatch or extra result messages.

For an interior slab at stencil radius $r$, communication per step
is approximately $2(\alpha+8\beta r N_z)$ for two FP64 faces.
Work scales with $N_xN_z/p$. As a simple empirical prediction, use
the mean exposed halo time at two ranks in blocking mode as the cost
of one face over the run. Scale by the maximum number of neighbours.
For blocking, add that cost to $T_1/p$. For ideal overlap, take the
larger of the two costs. The calibration includes waiting, so it
cannot identify a pure network latency. At eight ranks the medium
overlap model predicted 3.39 ms against 8.77 ms measured. Each
interior rank sent 1,228,800 bytes. The slowest rank spent 7.19 ms
outside MPI alone. At four ranks on the large grid, overlapping
exchange gave 51.0 ms versus 53.2 ms blocking, then 40.6 versus
47.4 ms on relaunch. Small grids sometimes favoured blocking.
Even identical single-rank paths varied between jobs. For instance,
the apparent 5.13× four-rank small-grid blocking speedup fell to
2.72× in the control. Treat superlinear results cautiously.

### Placement and memory behaviour

For eight workers MPICH bound each rank to a separate group of
guest cores. OpenMP used close binding to core places, dynamic
teams disabled and `GOMP_SPINCOUNT=1000`. Additional eight-rank
controls left placement free, requested CPU IDs 0–7 (four sibling
pairs according to guest topology), or bound two ranks each to
logical CPUs 0, 2, 4 and 6. The benchmark samples distinct CPUs
once before timing on Linux. It cannot observe host thread migration
or distinguish the physical core types behind the hypervisor.
Only one NUMA domain was exposed. Rank-local allocations provide
local first touch but remote-socket costs remain untested.

| Rank × thread layout | Gradient | Medium overlapping slabs |
|---|---:|---:|
| 1 × 8 | 81.5 ms | 36.7 ms |
| 2 × 4 | 47.4 ms | 19.8 ms |
| 4 × 2 | 42.1 ms | 15.7 ms |
| 8 × 1, separate cores | 25.7 ms | 8.77 ms |
| 8 × 1, free placement | 33.2 ms | 13.0 ms |
| 8 × 1, sibling pairs | 32.7 ms | 14.8 ms |
| 8 × 1, four logical CPUs | 132 ms | 552 ms |

Per-step OpenMP teams incur overhead on short row ranges. With
oversubscription, 98% of the slab time was inside MPI and the
maximum trailing barrier wait rose from about 5 µs to 8 ms.
This agrees with poor scheduling of waiting peers. The timers
cannot separate progress, copies and waiting inside MPI.

At eight ranks the gradient's measured peak wave workspace per
rank fell from 16.1 to 3.06 MiB with checkpointing. Across ranks
that is 128.5 versus 24.5 MiB. Summed process peaks fell from
326 to 221 MiB. Gradient time rose from 25.7 to 34.8 ms as the
step count rose from 4,144 to 6,216. In contrast, local slab
workspace on the large grid fell from 22.5 to 2.92 MiB going
from one to eight ranks. Each process still carries MPI, output
and allocator overhead.

In the CSV, `steps` counts updated $x$ rows for slabs and complete
plane steps otherwise. Work counts local stencil work including
preparation for slabs, trial loops for ensembles and wave calls for
shots. Imbalance is maximum divided by mean rank work minus one.
The MPI fraction divides mean time in MPI including halo posting
and waits by the maximum rank time. The trailing barrier measures
residual skew separately. Linux RSS is the process high-water mark
before serial verification. Summing peaks can count shared pages
more than once and the peaks can occur at different times.

### Reproduction

Use the [MPI build](build.md#distributed-execution) with
`-DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native -DNDEBUG"`. Add
the CUDA options for the single-device comparison, or drop
`--cuda` for a CPU-only profile. Set `PYTHONPATH` to the matching
build's `native` directory. The default scaling launcher uses MPICH
binding syntax. Use `--unbound` instead of `--hybrid` on other
launchers and choose ranks to fit the allocation.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -m benchmarks.mpi.profile --cuda
binary=build/mpi/native/wavesleuth_mpi_bench
python -m benchmarks.mpi.scaling "$binary" --hybrid
python -m benchmarks.mpi.scaling "$binary" --hybrid --controls --out runs/benchmarks/mpi/control.csv
python -m benchmarks.mpi.analyse
python -m benchmarks.mpi.analyse --input runs/benchmarks/mpi/control.csv --out-dir runs/benchmarks/mpi/control
```

To regenerate the plot and summary from the saved observations
alone, run `python -m benchmarks.mpi.analyse --input benchmarks/results/mpi/scaling.csv`.
The control sweep produces only a summary table. It leaves speedup
and efficiency blank for cases without a fresh one-rank baseline.
