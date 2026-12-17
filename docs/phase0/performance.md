# CPU profile and machine constraints

**One host, 17 December 2026.** Ubuntu 24.04.5 under WSL 2 reported an
Intel Core Ultra 9 185H, 22 schedulable logical CPUs (0–21), one NUMA
node, AVX2 and FMA. The guest reported 11 cores × 2 threads and 24 MiB L3.
Use this as virtual topology. Physical core types and sustained scaling
were not measured. The guest had 7.5 GiB RAM and 2 GiB swap, with no
additional cgroup CPU or memory ceiling. The [shared GPU](cuda.md) has
about 8 GiB of separate memory. Host and display load can vary.

GCC/G++ 13.3 and CMake 3.28.3 are available. A C++20 `-fopenmp -march=native`
probe checked 1,048,576 float increments with four threads and GCC reported
32-byte vectors. The installed Devito default here is serial CPU C,
`intel64`, advanced optimization, basic profiling, MPI off.
`objdump -d` on the generated shared object showed packed `vfmadd…ps`
and `vrcpps` on YMM registers. The baseline already uses SIMD.
`perf` and MPI launchers were absent from PATH.

## Protocol

From the repository root in the [reference environment](README.md), run

```bash
mkdir -p runs/phase0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
TMPDIR="$(mktemp -d "$PWD/runs/phase0/jit.XXXXXXXX")" \
  python tools/phase0_profile.py --repeat 3 > runs/phase0/profile.json
```

[The probe](../../tools/phase0_profile.py) times real `run_challenge`
calls including output to temporary directories. It uses scoped Python
wrappers and Devito 4.8.23's internal timers. [Individual observations](profile.json)
include a first circle in an empty JIT cache, three interleaved passes over
the four challenges and two forward-only workloads. Each challenge creates
two engines. Every warm trial had two JIT hits and zero recompilations.
All retained IoUs match the uninstrumented runs. Medians below are computed
independently per column or per ratio. They need not add up. Times include
instrumentation, scheduling and filesystem effects. Three samples describe
relative costs on this host, with no CPU pinning or frequency control.

Importing Devito took 357 ms separately. The first circle took 3,582 ms
after import. Engine construction took 730 ms including 662 ms lowering
symbolic expressions. First use took 334 ms in `_jit_compile` across the
two engines, including 238 ms in the compiler/cache routine (one compile,
one hit). On the warm circle that routine took 0.47 ms, while generating
the C text and looking it up still took 92 ms together. A cached binary
does not eliminate symbolic setup.

## Where the time goes

Warm median wall times in ms. Observation includes NPZ writing. Inversion
includes loading, building its own engine, all forward work, objectives,
search, diagnostics and reconstruction JSON. These two intervals approximate
the summary's `runtime_seconds`. It excludes the figures, HTML and final
challenge scoring.

| Challenge | Observation | Inversion | Figures | HTML with assets | Total (range) |
|---|---:|---:|---:|---:|---:|
| Circle | 375 | 766 | 924 | 977 | 3,048 (2,979–3,281) |
| Ellipse | 410 | 802 | 1,018 | 1,034 | 3,399 (3,074–3,401) |
| Staged circle | 469 | 1,912 | 1,035 | 973 | 4,462 (4,244–4,544) |
| Mask | 475 | 1,808 | 1,021 | 923 | 4,176 (4,043–4,383) |

The challenge draws four figures and [the report](../../src/wavesleuth_devito/report.py)
renders its own assets again. Together they take 45–62% of wall time.
Reuse matching images or allow deferred rendering when benchmarking search.

The next table breaks down selected costs **inside** observation and
inversion, summed over all shots, in ms. Build includes lowering. JIT
includes code emission and cache work. Dispatch is `Operator.apply` less
JIT and the timed C call. Shot overhead is `ForwardTraceEngine.run` less
`apply`, including checks, resets, copies, stacking and Python overhead.
The dense, injection and receiver loops are separate sections inside C.
Their sum excludes loop control and timer overhead. Devito uses
microsecond `gettimeofday` timers per step and floors each section total at
1 µs per shot, so the small sparse costs are estimates.

| Challenge | Build | JIT | Dispatch | Shot overhead | Dense | Inject | Receive | Make trials | Mismatch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Circle | 705 | 92 | 178 | 74 | 69.5 | 2.1 | 5.0 | 10.5 | 3.1 |
| Ellipse | 778 | 91 | 197 | 87 | 73.1 | 2.4 | 5.5 | 12.8 | 3.5 |
| Staged circle | 754 | 88 | 754 | 318 | 297.3 | 8.7 | 20.6 | 48.4 | 15.9 |
| Mask | 780 | 94 | 677 | 282 | 323.5 | 7.4 | 17.3 | 42.9 | 11.9 |

On the circle, engine construction takes 61% of observation plus inversion.
On the staged case, dispatch takes 32%, including 680 ms preparing and
postprocessing arguments across 603 shots. The dense stencil takes 6% and
12% respectively. Spending all optimization effort on the stencil would
leave most of the small challenge latency intact.

## Scale and storage

A reused engine after one warm-up, with three sequential shots and ten
receivers, changes the balance. Both runs use $N_t\Delta t=0.54$ and
a five-node sponge. The final sample times, physical sponge thickness and
source support differ. This is a cost comparison only.

| Grid × samples | Dense updates | Engine ms | Dense ms | Dense share |
|---|---:|---:|---:|---:|
| 52² × 360 | 2,904,096 | 5.70 | 1.17 | 20.5% |
| 512² × 1,800 | 1,414,004,736 | 604.16 | 590.86 | 97.8% |

- The two challenge engines make 14 Devito field allocations in total,
  168,688 bytes for circles and ellipse or 176,432 for mask. The median
  `_create_data` cost ranges from 1.3 to 1.6 ms, nested within setup and
  execution. This excludes zeroing, NumPy temporaries, dictionaries and
  allocator bookkeeping. Reused forward trials created no new Devito fields.
- On one 52² model, the three per-shot velocity copies and one stacked
  result's velocity copy write 43,264 bytes. Trace copies write 43,200,
  followed by another 43,200 each for `stack` and `astype`. One differential
  target adds 43,200 bytes. These counts describe logical writes. Actual
  DRAM traffic depends on caching. The mismatch also converts two trace cubes to float64.
- The circle cache retains 49 × 43,200 = 2,116,800 bytes. In a separate
  `tracemalloc` snapshot filtered to `np.lib.tracemalloc_domain` at the
  220th staged mismatch, [the subtraction](../../src/wavesleuth_devito/inversion.py#L389)
  held 199 arrays totalling 8,596,800 bytes. Each inversion owns its cache.
- At 512² the rolling field alone needs $3\cdot520^2\cdot4$ bytes.
  Saving every sample would require 1,946,880,000 bytes per field.
  A future adjoint with concurrent shots will need an explicit memory
  budget and a checkpoint/recompute policy.
