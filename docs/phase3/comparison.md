# When is a GPU worthwhile for a forward call?

The CPU had the lowest median through **128²** and CUDA from
**192²** for both shot lengths on this laptop. At 120 steps the
interquartile ranges still overlapped at 192². At 320² and
larger, CUDA beat every CPU configuration with separated quartiles
at both lengths. For the 52² crossfire demo with saved fields, the
fastest warm CPU configuration took 5.49 ms and CUDA took 16.19 ms.

## Complete call times

Times are warm medians in milliseconds. Serial is optimised C++.
OpenMP and Devito show their best median with the corresponding
host thread count in parentheses. Devito with one thread uses C.
Speedup divides the best CPU time in the row by the optimised CUDA
time. A dagger marks overlapping quartiles under the rule below.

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
straddling the [32 MiB L2 capacity](hardware.md). Cache reuse is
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

## Measurement and controls

The [benchmark](../../benchmarks/compare_gpu.py) measures one
`ForwardTraceEngine.run(velocity)` call from a host model through
a complete host result. That includes model validation, material
preparation, reset, transfers, propagation with source injection and
receiver sampling, waiting for output, optional saved fields, result
validation and copying the velocity and metadata. The engine is reused
as in a search over candidate models. No inversion cache is involved.
Result checks against previous runs, disposal of the Python result and
file I/O are outside the timer.

Use one fresh process per backend and team on the [WSL 2 laptop](hardware.md).
A 32² primer covers lazy imports and CUDA context creation. For each
case, record construction (`setup_ms`) and one call (`first_ms`) separately.
Those single observations can include allocation and Devito compilation
or cache reuse. Then measure seven more calls using `perf_counter`.
The [timings](comparison.csv) give each observation, the median,
inclusive quartiles and the whole-call rate in millions of grid points
updated per second. Count $n_x n_z (n_t-2)$ updates per gather.

* Use optimised serial and two and four OpenMP workers following the
  [Phase 2 team sweep](../phase2/scaling.md). Compare also to Devito C
  and Devito OpenMP with four and eight workers. Check the generated
  parallel directive and the dense and sparse thread arguments.
* The CUDA baseline converts velocity to squared slowness on the host,
  propagates on 16 × 16 blocks and launches separate injection and
  sampling kernels. The optimised path does the conversion and associated
  stability checks on the device, propagates on 32 × 8 blocks and
  combines acquisition into one launch per step. Both use global
  memory with hardware caching and run without timing events here.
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
[Phase 2 workload](../phase2/scaling.md) to eleven sizes at each
of 48 and 120 steps. Spacing is one and the step is 0.25. Speed
increases from 1.5 to 2 three rows beyond the centre. Use a fourth-order
stencil, a six-node sponge of strength 8, one fractional source
at frequency 0.1875 and ten nearby receivers. Return only traces and
the usual model and metadata. On the largest grids the wave reaches
only a small fraction of the domain. Every step still updates all nodes.

Two extra cases request the final field and saved frames. The 67 × 59
case uses 120 steps, second-order space and zero exterior values without
damping. The [crossfire demo](../../src/wavesleuth_devito/world.py)
uses 52² nodes, three sequential sources, ten receivers, 358 steps per
gather and the demo's fourth-order sponge configuration. All gathers
contribute traces and the last gather supplies field images.

For each case define the CPU time as the lowest of the six CPU medians,
including the three Devito configurations. Divide by the `cuda` median
to get GPU speedup. To flag near ties, compare the CUDA interquartile
range to the smallest CPU first and third quartiles across teams.
A clear GPU win requires its third quartile below every CPU first quartile.
A clear CPU win requires at least one CPU third quartile below the GPU
first quartile. These are descriptive comparisons of unpaired trials.
Independent runs can change with clocks, display load and host scheduling.

## Numerical checks

Use the handwritten three-plane serial solver for an independent
reference and Devito C as a second reference. Compare time and
coordinates exactly, check backend and shot metadata, require finite
float32 outputs and zero endpoint rows, and reproduce every recorded
array exactly on each repeat. For each trace array, final field and
snapshot stack, compute the relative Euclidean error, maximum absolute
error and maximum absolute error divided by the reference peak in
float64. All reference arrays used for these norms have a nonzero peak.

The [native limits](verification.md) are $B=4\max(16,n_t-2)\epsilon_{32}$
for relative error and $2B$ for peak-scaled error. Comparisons involving
Devito use the [established limits](../phase1/criteria.md) of 0.0005
and 0.001 respectively. The [error table](comparison-errors.csv)
reports the results for each case and field against both references.

Both CUDA paths, optimised serial and both OpenMP teams reproduced
the serial reference exactly on every case. All comparisons passed.
The following maxima for **either CUDA path against Devito C** are
taken separately for each column.

| Field | Relative error | Max absolute error | Peak-scaled error |
|---|---:|---:|---:|
| Traces | 1.66e−5 | 2.51e−7 | 9.12e−6 |
| Final field | 3.16e−5 | 8.48e−7 | 2.84e−5 |
| Saved frames | 1.53e−5 | 8.60e−7 | 5.05e−6 |

The largest relative and peak-scaled CUDA discrepancies from Devito C
occurred on the crossfire final field. Devito OpenMP differed most
from the serial C++ arrays on 2048² at 48 steps, with relative
trace error 9.42e−5 and peak-scaled error 1.38e−4. The
[Phase 2 receiver experiment](../phase2/devito.md#isolating-receiver-rounding)
showed sensitivity to fast-math interpolation at large grid indices.

## Reproduce

Use the [CUDA setup](../phase0/cuda.md) and a Python 3.12 environment
with the [pinned dependencies](../phase0/constraints.txt), including
Devito 4.8.23, plus pybind11 3.1.0. From the repository root on this Linux host
with CPU 0 available, run the following commands. Select the appropriate
CUDA architecture on other machines.

```bash
dir=build/phase3/compare
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native -DNDEBUG" \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DWAVESLEUTH_ENABLE_CUDA=ON \
  -DWAVESLEUTH_ENABLE_OPENMP=ON -DWAVESLEUTH_BUILD_PYTHON=ON \
  -DPython_EXECUTABLE="$(command -v python)"
cmake --build "$dir" --target wavesleuth_native --parallel 3
export PYTHONPATH="$PWD/$dir/native:$PWD/src" OPENBLAS_NUM_THREADS=1
out="$PWD/build/phase3/comparison"
mkdir -p "$out/jit"
TMPDIR="$out/jit" python benchmarks/compare_gpu.py --directory "$out"
```

The default runs all teams. To split a run, use `--group cpu` followed
by `--group gpu` in the same directory. The latter reads the CPU
reference arrays and timings. Use `--group summary` to repeat the
cross-backend checks and write both CSVs from a complete set of saved
arrays without retiming.
