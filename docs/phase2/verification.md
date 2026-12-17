# Verifying the CPU kernels

The [CPU test](../../native/tests/test_cpu.cpp) uses the verified
[serial update](../phase1/method.md) as its reference. The Phase 1
tests establish the physics. This comparison isolates changes in
arithmetic, indexing and execution order in the same precision.

## Acceptance criteria set before running

For each of the traces, final plane and snapshot stack, require the
reference shape and finite values. With reference array $u$, difference
$e$, $N=n_t-2$ updates per shot and machine epsilon $\epsilon$, require

$$
\|e\|_2 \le B\|u\|_2,\qquad
\|e\|_\infty \le 2B\|u\|_\infty,\qquad
B=4\max(16,N)\epsilon .
$$

An all-zero reference must stay exactly zero. The two norms detect
distributed phase drift and local outliers respectively. A change in
the rounding of a few arithmetic operations per stable step can give
coherent phase differences proportional to $N\epsilon$. Allow four
times that scale and a 64-epsilon floor for forming coefficients,
injection and interpolation. Allow twice as much at a single peak.
These are regression budgets for the specified small tests. They
are tighter than the [Devito comparison](../phase1/criteria.md)
because both CPU paths share the same material, pulse and stencils
for sparse points. They give no general forward error bound.

Within one executable the OpenMP runs must also match their one-worker
run **bit for bit**, including signed zeros. Each update depends only on
the preceding planes, with a fixed addition order for coincident source
loads. Partitioning rows therefore has no numerical reason to change
the result. Apply the same exact check to repeated calls after model
changes, disabled sampling and exceptions.

## Test design

Exercise both precisions, both spatial orders and all three boundaries.
Five-node dimensions expose stencils with only a narrow interior.
Odd lengths exercise vector tails, uneven partitions and workers with
no interior rows. Use unequal spacings, a clipped sponge, discontinuous
speeds, coincident sources and receivers, fractional coordinates,
endpoints, simultaneous and sequential shots, and both snapshot modes.
Compare the shortest legal shot and a 241-level run at 99% of each
order's conservative CFL limit. Each precision covers the following
seven cases for each combination of order and boundary.

| Grid | Levels | Shots | Saved fields |
|---|---:|---|---|
| 5 × 5 | 3 | Simultaneous | Yes |
| 5 × 23 | 27 | Sequential | Yes |
| 19 × 5 | 41 | Simultaneous | Yes |
| 32 × 32 | 60 | Sequential | No |
| 35 × 43 | 79 | Simultaneous | Yes |
| 67 × 65 | 31 | Simultaneous | No |
| 19 × 19 | 241 | Simultaneous | Yes |

Run with 1, 2 and 4 workers and include 6 on a narrow grid. Switch
between static and dynamic scheduling in the runtime control variable.
Only builds using `schedule(runtime)` follow that variable. Also call
two distinct solver instances from an enclosing OpenMP team with
only one active level allowed. No two callers share a mutable solver.
Repeated runs deliberately store the input velocity first in the
final plane and then in the trace buffer. This checks that the model
has been consumed before outputs are overwritten or resized.

To check numerical failures without violating CFL, take
$k=\sqrt{\mathrm{max}_{\rm finite}}/16$, spacing $6k$ on both axes,
speed 1.5, order two and a pulse peaking on the first step. With 128
coincident sources the injection alone reaches $128(1.5)^2/256=1.125$
times the largest finite field value. With 80 sources it reaches only
0.703125 of that value. The next homogeneous update at the centre
multiplies this by $2-4(1.5/6)^2=1.75$, exceeding the range before
the negligible second pulse. Both failures must escape as exceptions
on the caller thread. Reusing the same solver at speed 0.5 must recover.

## Results

Reproduce the three builds from the repository root with Bash and GCC.

```bash
set -e
for mode in serial static runtime; do
    dir=build/phase2/audit/$mode
    flags=()
    if [ "$mode" != serial ]; then flags+=(-DWAVESLEUTH_ENABLE_OPENMP=ON); fi
    if [ "$mode" = runtime ]; then flags+=(-DWAVESLEUTH_RUNTIME_SCHEDULE=ON); fi
    cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON "${flags[@]}"
    cmake --build "$dir" --target wavesleuth_cpu
    ctest --test-dir "$dir" -R '^wavesleuth_cpu$' -V
done
```

GCC 13.3 Release on WSL 2 produced the following results. Counts are
per precision. Each OpenMP build compares both optimized serial and
one-worker OpenMP against the serial reference. It then compares the
multi-worker results bytewise against the one-worker result.

| Build | Comparisons per precision | Worst relative $L^2$ | Worst relative peak | Bitwise team checks |
|---|---:|---:|---:|---|
| Serial only | 42 | 0 | 0 | Unavailable mode rejected |
| OpenMP static | 84 | 0 | 0 | Passed |
| OpenMP runtime | 84 | 0 | 0 | Passed |

The OpenMP runtime formed teams of 1, 2, 4 and 6 in the test's
team-size probe. In the runtime build the two-worker calls used
dynamic scheduling with a one-row chunk. Four and six workers used
cyclic static scheduling with the same chunk. Both builds passed the
nested and repeated calls. In a further 35 × 43 replay, the test set
downward rounding on non-primary workers immediately before the solve.
Both builds preserved the caller's rounding mode and reproduced the
one-worker arrays bit for bit. OpenMP can replace pool threads between
regions, so this check exercises the available runtime's behaviour.
All builds rejected the invalid models and both overflows and
reproduced the healthy controls on reuse.

## Synchronization review

In [the CPU kernel](../../native/src/cpu.cpp), a worker reads the
current plane and updates the previous plane at indices belonging
only to its assigned rows. No neighbour reads use that destination.
The loop barrier completes all stores and combines the integer error
flag before the primary thread injects, samples and saves. An explicit
barrier then publishes the updated field and shared stop decision.
Workers rotate private pointers in the same order. The next loop's
join prevents the primary thread from overwriting the stop flag
before every worker has read it. Errors propagate after the parallel
region. Invocations inside an active team use the optimized serial
path, avoiding another active team.

## Race detection limits

On this WSL 2 host, GCC 13.3 and libgomp did not yield a usable
ThreadSanitizer control. A four-worker static parallel loop wrote
$a_i=2i$ for $0\le i<256$ to distinct elements. After the parallel
region the main thread summed the array. Three ordinary runs returned
65,280. With `-O1 -g -fopenmp -fsanitize=thread` three runs failed
with an unexpected memory mapping. Adding `-fno-pie -no-pie` produced
one mapping error, one segmentation fault and one race report on the
read after the implicit join. These failures concern the control
program. They provide no evidence about races in the solver.
Bitwise repeatability can expose a race but cannot prove race freedom.

LLVM 18.1.3 with libomp and Archer supplied the missing OpenMP
synchronisation semantics. The disjoint control returned 65,280. A
deliberately conflicting write to the same element produced a TSan
data race report and exit status 66. With the detector active, both
static and runtime builds passed the full CPU test with no race report.
The instrumented application code is covered. The runtime itself and
other uninstrumented modules are excluded from this check.

With Clang 18, its ThreadSanitizer runtime, libomp and Archer installed,
use the following Bash commands. Set `OMP_TOOL_LIBRARIES` to the installed
`libarcher.so`. The local run used Ubuntu packages unpacked in the build
directory. No host-wide installation or system policy change was needed.

```bash
set -e
mkdir -p build/phase2
export OMP_TOOL_LIBRARIES="$(clang++-18 -print-resource-dir)/../../libarcher.so"
test -f "$OMP_TOOL_LIBRARIES"
export TSAN_OPTIONS=ignore_noninstrumented_modules=1:halt_on_error=1
export ARCHER_OPTIONS=verbose=1 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=false
for mode in static runtime; do
  flags=()
  if [ "$mode" = runtime ]; then flags+=(-DWAVESLEUTH_RUNTIME_SCHEDULE); fi
  clang++-18 -std=c++20 -O1 -g -ffp-contract=off -fsanitize=thread -fopenmp \
    -I native/include "${flags[@]}" native/src/{material,acoustic,cpu}.cpp \
    native/tests/test_cpu.cpp -o "build/phase2/tsan-$mode"
  "build/phase2/tsan-$mode"
done
```

Check that Archer reports supplying OpenMP synchronisation semantics at
startup. In a separate OpenMP Debug build with
`WAVESLEUTH_ENABLE_SANITIZERS=ON`, AddressSanitizer and
UndefinedBehaviorSanitizer passed all five C++ suites and 30 native Python
tests. Leak detection was enabled for the standalone suite and disabled
for the Python host, following the [Phase 1 procedure](../phase1/README.md#verification-record).

## Application and full teams

On the 320² [comparison problem](../../benchmarks/compare_cpu.py) with
120 updates, compare the complete byte sequences of the traces, final
field and snapshots between `native`, `optimized` and `openmp`. The
following passed in both precisions at every team size in the sweep.

```bash
set -e
export OMP_DYNAMIC=false OMP_PROC_BIND=spread OMP_PLACES=threads GOMP_SPINCOUNT=10000
for p in 1 2 4 6 8 11 16 22; do
  OMP_NUM_THREADS=$p python - <<'PY'
from dataclasses import asdict
import sys
import numpy as np
import wavesleuth_native as ws
from wavesleuth_devito.backends import ForwardConfig
sys.path.insert(0, "benchmarks")
from compare_cpu import problem
world, velocity = problem(320, 120)
kwargs = asdict(ForwardConfig.from_world(world, save_wavefield=True))
for cls, dtype in ((ws.Forward32, np.float32), (ws.Forward64, np.float64)):
    v = velocity.astype(dtype)
    reference = cls(**kwargs).propagate(v)
    for mode in ("optimized", "openmp"):
        actual = cls(**kwargs, execution=mode).propagate(v)
        for a, b in zip(reference, actual):
            assert a.shape == b.shape and a.tobytes() == b.tobytes()
PY
done
```

The combined environment passed 160 Python tests. With the extension
alone 158 passed and two Devito checks skipped. With OpenMP disabled the
30 native Python checks passed, including explicit failure on requesting
an unavailable team. Both v1 release gates passed without the extension.
An external CMake consumer linked against the installed OpenMP target
and produced the same demonstration output as the standalone reference
for both precisions.

The [seven-case replay](../phase1/comparison.md#reproduce) reproduced
the Phase 0 Devito baseline and Phase 1 native comparison report exactly
on this host. Repeat its challenge-suite and `phase0_baseline.py` commands
for `optimized` and `openmp` with two workers. Both reports matched
`native.json` exactly, including every trace hash, winning model, solve
count and score. Strict validation confirmed each backend label and
observation label. The two-round active run and blind ellipse run also
passed strict validation with OpenMP.
