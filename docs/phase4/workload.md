# Where the original inversion spends time

In the Phase 3 implementation, **49 candidate forwards consumed 94.63%
of serial inversion time** for `circle-easy`. The initial search exposes
75 independent candidate shots. There are 72 more after ranking the first
level and three background shots. Launching every GPU step separately
left long gaps between kernels. On this small grid, four CPU workers
sharing each shot gave the shortest median among the three paths tested.

## Which work can run together?

The [original search](../../src/wavesleuth_devito/inversion.py) reads
a measured run, fixes the geometry and constructs one engine. The
[differential objective](method.md#objective) requires the background,
which can be predicted alongside the first population as soon as the
survey is known. Subtract it once from the measurements and once per
uncached prediction in field precision. Keep the observation noise fixed.

1. The initial axes give 25 centres in z-major order with x varying
   fastest. Build a velocity grid once per distinct candidate. Its three
   shots share the material, damping and acquisition tables. They start
   from rest and need independent wave planes and trace destinations.
   The original engine executes them serially, reusing a single workspace.
   The binding locks that workspace during a call.
2. A shot has 360 samples and 358 dependent time updates. At a fixed
   time, spatial outputs read a common current plane and the old value
   at the same node. Finish the update and inject the source before
   sampling. Receivers can interpolate independently. The next step
   needs the injected field. Simultaneous acquisition is a separate
   case with one summed field and ordered additions at coincident nodes.
3. Each trace cube has shape 3 × 360 × 10. Windowing and optional
   channel normalisation precede the global reductions. Those reductions
   combine all shots before forming the ratio. Averaging per-shot
   objective values would change the weighting. Apply any parameter
   prior, then rank, preserving generation order for equal scores.
4. The best initial centre is (0.5, 0.5). The previous spacing 0.184
   sets the full span of the refined 5 × 5 grid. Its centre reuses
   a cached trace cube. Compute only 24 new models. Select the minimum
   over records from both grids. The last displayed mismatch map
   describes only the refinement. Uncertainty uses the full record list.

Together the 50 forward calls update $50·3·358·52^2=145{,}204{,}800$
grid points. Each shot has 358 source kicks and 3,580 receiver samples.
Acquiring the truth separately would add three more shots.

## Baseline inversion times

The [probe](../../benchmarks/profile_inversion.py) times
`grid_search_circle` from loading a fixed NPZ through the returned
reconstruction, including engine setup, background, both levels, scores,
uncertainty and workspace disposal. It excludes creating the observation,
writing reconstruction JSON and generating reports. This is narrower
than the [challenge timer](../phase0/performance.md). The fixed
observation was generated with `optimized`, no wavefield and zero noise.
Every run recovered (0.546, 0.500), radius 0.12, velocity 2.2, IoU 0.8
and relative squared mismatch 0.40706659245341315.

One fresh process per backend ran one warm-up, then five instrumented
and five uninstrumented inversions in alternating order. The
[raw trials](workload.csv) retain outliers. Rates below use 49 uncached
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

Two overlapping views clarify the small costs.

* From generating axes through the level summary, coarse and refinement
  took 507.81 and 491.56 ms in serial, 282.79 and 268.48 ms in OpenMP,
  and 477.57 and 478.85 ms on CUDA. These include the respective solves.
* Replaying 50 float32 differences on the saved warm-up outputs took
  0.344 ms in the serial process. Replaying 50 dictionary lookups and
  49 insertions with precomputed keys took 0.015 ms. These separate
  estimates include Python iteration and can have different cache
  locality from the intervening solves. Neither is added to the table.

## Launches, source execution and transfer costs

A separate [Nsight Systems capture](workload-cuda.csv) covers one
inversion per GPU path. The observation runs on the CPU. Device sums
are milliseconds. The baseline separates injection and sampling.
The optimised path combines both in one block with a barrier.

| Device interval | CUDA baseline | CUDA |
|---|---:|---:|
| 53,700 spatial kernels | 118.67 | 144.88 |
| Source injection | 123.76 | fused |
| Receiver interpolation | 65.99 | fused |
| Combined acquisition | — | 172.87 |
| Gaps within the 150 shots | 2,054.29 | 1,181.70 |
| Material validation and conversion | host | 0.165 |
| Host to device, including setup | 0.087 | 0.089 |
| Device to host, including flags | 0.325 | 0.407 |

Each shot spans the first spatial kernel through the last acquisition.
Subtracting kernel durations leaves 87% and 79% of those respective
spans between kernels. The host spent 1,984 and 1,208 ms in launch
APIs over 161,100 and 107,450 launches. Tracing itself adds overhead.
These host intervals overlap device activity, and the profiled gaps
cannot be applied as fractions of the clean timings.

Both paths upload 12,880 bytes of fixed damping, wavelet and sparse
tables plus 50 × 10,816 bytes of material. They return 50 × 43,200
bytes of traces and 50 or 100 four-byte status flags. CUDA validates
material on the device before stepping, hence its additional flags.
Even with only 0.407 ms of device copy activity back to the host, the
optimised path spent 156.94 ms in host `cudaMemcpyAsync` calls in both
directions. Pageable copies can include waiting for prior work and
staging. The host API duration cannot be used to estimate link speed.
The launch count and inter-kernel gaps make batching across shots a
stronger initial target than reducing the trace bytes alone.

## Amdahl prediction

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

## Dependencies and budgets across challenges

The [recorded counts](../phase0/baseline.json) also matched the
[native regression](../phase1/comparison.md). All seven challenges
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

Circle and ellipse cache complete targets per inversion. The keys round
centre, radius and velocity to eight decimal places, with two radii
and angle for ellipses. A hit still consumes a `max_candidates` slot
and is rescored. Truncate the request sequence before scheduling unique
misses. A fixed survey and objective window permit reuse across levels.
If caching scores, preserve the ability to choose a different stage
metric and add the request's own prior. Raw mode omits the background.

* Noise changes only the observation here. Limited angle uses two
  sources and seven receivers. The known ellipse has the same two
  centre levels as the easy circle. Searching ellipse shape would
  multiply the inner axes.
* Joint radius and velocity search makes one population of 25 × 3 × 3.
  Staged search first ranks 25 nominal centres. It refines five unique
  parents with 125 requests, merges these with the coarse records,
  selects five distinct centres for 45 parameter requests and polishes
  the best parameter choice with 25 more. Parent grids within a stage
  can run together after duplicate resolution. For a staged axis search
  the final winner comes from parameter or polish records when present.
  Its 199 distinct keys produced only 189 distinct rasterised grids.
  Preserve the established model-run accounting when reusing work.
* [Mask search](../../src/wavesleuth_devito/cellmask.py) tries each
  inactive cell in row order. Commit the lowest mismatch every round,
  even if quality falls. Successive rounds depend on the previous
  selection. The five rounds admit 36, 35, 34, 33 and 32 concurrent
  trials. No trace cache is needed to avoid revisiting a cell set,
  since every round adds one cell. The cap is on accepted cells.
  Differential comparison recomputes both subtractions per trial.

A single circle cache retains 49 × 43,200 = 2,116,800 trace bytes,
and staged search retains 8,596,800 bytes, before dictionary and array
overheads. The [challenge score](../../src/wavesleuth_devito/scoring.py)
charges 0.08 per model run, 0.75 per source and 0.15 per receiver.
Faster execution alone leaves that score unchanged.

## Reproduce

Use the [Phase 3 environment and compiler flags](../phase3/comparison.md#reproduce)
on the same [machine](../phase3/hardware.md). This measurement used the
Phase 3 Release module and Python sources at `031a8a9`. From the current
checkout, build the original module separately and run this probe against
that source tree with Python 3.12, NumPy 2.4.3 and pybind11 3.1.0 available.

```bash
set -eo pipefail
d="$PWD/build/phase4/profile"
mkdir -p "$d"
git archive 031a8a9 | tar -xf - -C "$d"
cmake -S "$d" -B "$d/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native -DNDEBUG" \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DWAVESLEUTH_ENABLE_CUDA=ON \
  -DWAVESLEUTH_ENABLE_OPENMP=ON -DWAVESLEUTH_BUILD_PYTHON=ON \
  -DPython_EXECUTABLE="$(command -v python)"
cmake --build "$d/build" --target wavesleuth_native --parallel 3
export PYTHONPATH="$d/build/native:$d/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_PROC_BIND=spread OMP_PLACES=threads GOMP_SPINCOUNT=10000 OMP_DYNAMIC=false
unset OMP_WAIT_POLICY
for backend in optimized cuda openmp; do
  if [ "$backend" = openmp ]; then
    OMP_NUM_THREADS=4 python benchmarks/profile_inversion.py "$backend"
  else
    taskset -c 0 python benchmarks/profile_inversion.py "$backend"
  fi
done | awk 'NR==1 || $0 !~ /^backend,/' > "$d/workload.csv"
```

For the independent CUDA traces, put the
[Nsight Systems executable](../phase3/hardware.md#reproduction-and-profiler-access)
on `PATH`. These runs use default process affinity.

```bash
for backend in cuda-baseline cuda; do
  nsys profile --sample=none --cpuctxsw=none --trace=cuda --force-overwrite=true \
    -o "$d/$backend" python benchmarks/profile_inversion.py "$backend" --once
  nsys export --type=sqlite --force-overwrite=true -o "$d/$backend.sqlite" "$d/$backend.nsys-rep"
  python benchmarks/profile_inversion.py "$backend" --sqlite "$d/$backend.sqlite" > "$d/$backend-profile.csv"
done
awk 'NR==1 || $0 !~ /^backend,/' "$d"/{cuda-baseline,cuda}-profile.csv > "$d/workload-cuda.csv"
```
