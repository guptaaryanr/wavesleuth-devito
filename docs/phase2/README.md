# Phase 2 · CPU execution

WaveSleuth now has two more ways to run a forward shot. The best team
size depends on the problem. On the tested Core Ultra 9 185H under WSL 2,
start with **optimised serial for small worlds** and try **four workers
for large grids**. Measure on the target machine before choosing a team.

| Backend | C++ `Execution` | What runs |
|---|---|---|
| `devito` | — | Existing default, independently generated reference |
| `native` | `reference` | [Handwritten serial reference](../phase1/README.md) with three rotating wave planes |
| `optimized` | `optimized` | Contiguous SIMD interior with two active wave planes, one thread |
| `openmp` | `openmp` | Same row kernel, shared-memory team for each shot |

| Evidence | Main finding |
|---|---|
| [Hardware and scheduling](hardware.md) | 16 host cores, 22 guest CPUs, 49.81 GB/s peak median useful triad rate |
| [Controlled serial experiments](layout.md) | Contiguous, fused SIMD loops were the most consistent wins |
| [Verification and race checks](verification.md) | Both precisions reproduced the serial arrays across worker counts |
| [Strong scaling and scheduling](scaling.md) | Four workers sped up 2048² shots by 2.62× and 2.83× over optimised serial |
| [Performance model](roofline.md) | The large case approaches the memory limit. Tiny cases can spend most of their time waiting |
| [Devito comparison](devito.md) | Both performance and rounding depend on the problem and compiler settings |

## Build and run

Run these commands in Bash from the project root. The first build needs
CMake 3.20+ and a C++20 compiler with OpenMP. Building with
`-march=native` produces machine-specific instructions. Omit that flag
for a portable build. The default build leaves OpenMP disabled and
supports both serial paths.

```bash
dir=build/phase2/omp
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native -DNDEBUG" \
  -DWAVESLEUTH_ENABLE_OPENMP=ON -DWAVESLEUTH_BUILD_BENCHMARKS=ON
cmake --build "$dir" --parallel 3
ctest --test-dir "$dir" --output-on-failure --no-tests=error
OMP_NUM_THREADS=4 OMP_DYNAMIC=false "$dir/native/wavesleuth_cpu_bench" openmp 32 320 120 7
```

For a standalone application use the [Phase 1 example](../../native/apps/forward.cpp)
and select the implementation in the constructor. The existing
single-argument constructor continues to select the reference.

```cpp
wavesleuth::ForwardSolver<double> solver(config, wavesleuth::Execution::openmp);
wavesleuth::ForwardResult<double> result;
solver.run(velocity, result);
```

With an active Python environment and development headers, add the
binding to the same build. For the Devito checks install
`".[devito,bindings,test]"` with the [recorded constraints](../phase0/constraints.txt)
on Python 3.12. The lighter installation below works without Devito.

```bash
python -m pip install -e ".[bindings,test]"
cmake -S . -B "$dir" -DWAVESLEUTH_BUILD_PYTHON=ON -DPython_EXECUTABLE="$(command -v python)"
cmake --build "$dir" --parallel 3
export PYTHONPATH="$PWD/$dir/native"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_DYNAMIC=false
python -m pytest -q
wavesleuth-devito doctor
wavesleuth-devito demo --backend optimized --quiet --out-dir runs/serial-demo
wavesleuth-devito demo --backend openmp --quiet --out-dir runs/openmp-demo
```

`doctor` reports `forward_compiled` for the installed C++ extension.
An unavailable solver fails before challenge cleanup. The Python
application accepts `ForwardTraceEngine(world, backend="openmp")`.
Both `Forward32` and `Forward64` also accept `execution="openmp"` or
`execution="optimized"` in the [direct API](../phase1/README.md#python-and-the-playground).
The application keeps its existing float32 arrays, shot numbering,
snapshot convention and [backend provenance](../SCHEMA.md#execution-provenance).

## Implementation decisions

The [stepper](../../native/src/acoustic.cpp) still implements the
[derived update](../phase1/method.md) and dense forcing. The CPU paths
specialise the source-free step between sparse kicks.
Velocity and damping may vary at every node. Order selects a template
once per shot. Fixed-radius interior segments have no ghost tests.
The narrow strips use the actual zero-extension or odd wall closure.
The width cap, wavelet and acquisition tables are shared with the
reference. A single `record` routine performs injection, interpolation
and optional field copies in the original order.

The [CPU loop](../../native/src/cpu.cpp) reads neighbours only from the
current plane. It reads the previous plane at the centre alone, then
overwrites that same element. This removes a destination stream and
reduces the active set to four planes including material and damping.
The fifth allocated plane still stages material updates. A call to
`set_velocity` validates before result resize, including when a caller
passes a view into the prior result. Reuse one solver and caller-owned
result per C++ worker group. The Python binding retains its per-instance
lock and returns independent arrays.

The production OpenMP loop uses one team per shot, contiguous static x
ranges and unit-stride z loops. It requires two joins per update. First
finish every row and reduce the integer error flag. The primary thread
then injects even overlapping sources in input order, samples and saves.
A second barrier publishes the new plane before each worker exchanges
its private pointers. All workers agree on termination. Exceptions
leave from the caller after the team has joined. Pool threads temporarily
adopt the caller's floating-point environment and restore their own at
exit. This matters when mixing libraries that change underflow behaviour.

Material conversion, initialisation, resets and sparse work remain serial.
The guest exposes a single NUMA node. Vector initialisation first touches
the workspace on the caller. The [machine probe](hardware.md) also tests
parallel first touch for the streaming arrays. There is no cross-node
placement study on this host. Calls from an active OpenMP team use the
optimised serial path to avoid creating another team. Independent Python
threads or processes can still oversubscribe the CPU. Use one outer
caller per team, limit unrelated BLAS threads and set the environment
before importing the extension. The library leaves the OpenMP team
size and affinity policy under caller control.

### Compiler evidence

GCC 13.3 reported `not vectorized: control flow in loop` on the reference
step. Each point tests the edges and can throw immediately. The optimised
loop separates the boundary, omits the dense forcing branch, expresses
the destination's non-aliasing contract and accumulates a finite check
using integer OR. An invalid value still aborts before acquisition.
GCC generated 32-byte vectors for the inner update with and without
OpenMP. With OpenMP, `omp simd` also declares the reduction explicitly.

The Release disassembly includes these instructions in the fourth-order
float32 path, with intervening instructions omitted. Two packed divides
form the directional differences and the third divides by damped mass.
The float64 path uses `vdivpd`. Neither uses approximate reciprocals.
The build disables implicit contraction for these library operations.

```text
vmovups ymm7,YMMWORD PTR [rdi+rax*1]
vdivps  ymm1,ymm1,ymm9
vsubps  ymm7,ymm7,ymm3
vmulps  ymm2,ymm2,ymm10
vaddps  ymm4,ymm4,ymm7
vsubps  ymm2,ymm2,ymm4
vdivps  ymm2,ymm2,ymm9
vdivps  ymm1,ymm1,ymm2
```

Reproduce the inspection with GCC. Read the stencil in context because
setup and scalar tails can use different instruction forms.

```bash
mkdir -p build/phase2/inspect
for src in acoustic cpu; do
  base="build/phase2/inspect/$src"
  g++ -std=c++20 -O3 -march=native -DNDEBUG -ffp-contract=off -fopenmp \
    -I native/include -fopt-info-vec-all="$base.vec" -c "native/src/$src.cpp" -o "$base.o"
  objdump -Cd -M intel "$base.o" > "$base.asm"
done
```

The [scalar and SIMD controls](layout.md) quantify vectorisation separately
from the rest of the solver. Explicit ISA-specific stencil intrinsics
would duplicate working vector code. The machine probe uses them only
to measure a register arithmetic ceiling.
