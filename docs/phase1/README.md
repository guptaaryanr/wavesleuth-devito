# Phase 1 · Serial acoustic reference

WaveSleuth has a handwritten C++20 solver for two-dimensional, constant-density
acoustics. It runs on one CPU thread and supports spatial orders two and four.
Devito remains the default application backend and an independent comparator.
Both solve the same discrete shot problem for the supported v1 cases.

| Question | Evidence |
|---|---|
| What equation does the code solve? | [Derivation, assumptions, source units, CFL and energy](method.md) |
| How accurate is a step? | [Standing waves, manufactured solutions, precision and energy tests](modes.md) |
| Do the waves travel, transmit and reflect correctly? | [Arrival, amplitude, phase and boundary experiments](pulses.md) |
| How close should the implementations be? | [Acceptance criteria set before comparison](criteria.md) |
| What changes in an inversion? | [Devito comparison and seven challenge replays](comparison.md) |
| What does a serial solve cost? | [Timing, allocations, memory, acquisition and Python overhead](benchmark.md) |

## Standalone C++

From the repository root, use CMake 3.20+ and a C++20 compiler. The
following Linux build needs no Python, Devito, OpenMP or CUDA.

```bash
dir=build/serial-cpu
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$dir" --parallel 2
ctest --test-dir "$dir" --output-on-failure --no-tests=error
"$dir/native/wavesleuth_forward" float
"$dir/native/wavesleuth_forward" double
```

The [executable](../../native/apps/forward.cpp) sends two sequential shots
through a fast circular region on an 81 × 61 grid. Each gather has 260
time rows and three receivers. It saves 13 frames. The two trace norms
were about 3.26121e−5 and 3.15324e−5 in both precisions. Use `ctest -V`
in the build directory for all convergence and pulse measurements.
The [installation instructions](../phase0.5/build.md) cover the exported
`wavesleuth::wavesleuth` target.

### Choosing an interface

The [public C++ header](../../native/include/wavesleuth/acoustic.hpp) has
two levels. Both accept `float` or `double`. Each field has `nx * nz`
contiguous values with index `ix * nz + iz`. The lengths span the first
and last nodes, so each spacing uses the corresponding node count minus
one. Use at least five nodes per axis.

* `WaveStepper<Real>` takes a grid, time step, spatial order and boundary
  through `Scheme`. Call `set_velocity` to validate the material and start
  at rest. For an initial-value problem, `reset(u0, u1)` accepts the first
  two fields. Then `advance(s)` advances one interval with an optional
  dense source density. The read-only `previous()` and `current()` spans
  are valid until the next mutation or destruction.
* `ForwardSolver<Real>` adds shot geometry, Ricker samples, record length
  and the choice of saved fields. Use `run(velocity, result)` once per
  candidate model. Simultaneous sources share a field. Sequential shots
  restart from rest in input order. One time series is shared by all
  sources. Reuse the same `ForwardResult<Real>` to retain output capacity.

In the [implementation](../../native/src/acoustic.cpp), a solver owns its
workspace, supports moves and disallows copies. Use one caller per C++
instance. Three vectors rotate by swapping ownership. Material changes
use the spare plane to stage squared slowness, leaving the previous model
intact on validation failure. Damping occupies one more plane. Source and
receiver indices and weights are computed once. The step loop has no
heap allocations or virtual calls. Only requested frames and the final
plane of the last gather are copied out. The caller owns those copies
and all traces. See the [allocation counters](benchmark.md) for repeated runs.

### Stability and boundary choices

For speed maximum $c_{\max}$ and step $k$, the library requires
$C=c_{\max}k\sqrt{h_x^{-2}+h_z^{-2}}$ strictly below 1 for spatial order
two or $\sqrt{3}/2$ for order four. It checks both physical inputs and
stored coefficients. The application also retains its v1 screen $C\le0.85$.
The CFL check addresses stability. A pulse can still need finer grid
spacing or a smaller time step to resolve its wavelength and period.

The [near-limit test](../../native/tests/test_acoustic.cpp) uses the highest
Dirichlet mode on a square with 64 intervals per axis. At 99.9% of the
respective limits, maximum centre errors against the exact recurrence
through time index 400 were 1.46e−13 and 6.90e−13. At 101%, the predicted
growth factors are 1.321 and 1.319 per step. The solver rejects both
configurations. A separate 3–4–5 spacing test exercises exact equality.

One float32 stress test exposed a precision failure. On a square of side
8.16e−5 with 16 intervals per axis, speed 1e17 and $k=3\times10^{-23}$, the
nominal CFL is 0.832. Rounding $k^2$ from 9e−46 to 1.4013e−45 raises the
effective CFL to 1.038. The solver now rejects subnormal or out-of-range
squared steps, inverse squared spacings and minimum mass. This check on
coefficients is separate from the [timing effect of small wave amplitudes](benchmark.md#subnormal-arithmetic-diagnostic).

* `zero_exterior` updates all grid nodes and uses zero outside the grid.
  The application calls this `none`. Waves reflect at the edge.
* `sponge` adds a quadratic loss within the outer grid cells. The width
  is capped at `min(nx, nz) / 2 - 1` using integer division. Zero width
  or strength disables loss. The test sponge left 16.84% of the undamped
  return norm for one normally incident pulse. Use the
  [pulse study](pulses.md) to interpret this residual.
* `dirichlet` fixes the endpoint nodes at zero and uses odd reflection
  for order four. Those nodes receive no source load. This pressure-release
  condition is available in C++ and the direct binding. The v1 world
  format accepts `none` and `sponge`.

## Python and the playground

In a virtual environment with Python development headers, run the
following commands from the repository root. To include Devito for the
[comparison](comparison.md), use `".[devito,bindings,test]"` with the
[Phase 0 constraints](../phase0/constraints.txt) on Python 3.12.

```bash
python -m pip install -e ".[bindings,test]"
dir=build/serial
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release \
  -DWAVESLEUTH_BUILD_PYTHON=ON -DPython_EXECUTABLE="$(command -v python)"
cmake --build "$dir" --parallel 2
ctest --test-dir "$dir" --output-on-failure --no-tests=error
export PYTHONPATH="$PWD/$dir/native${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q
wavesleuth-devito demo --backend native --out-dir runs/native-demo --quiet
```

Select the backend explicitly for each operation. Missing solvers fail
without fallback. Application fields retain the v1 float32 convention.
The common interface validates the model and can convert input layout
and dtype before calling the [adapter](../../src/wavesleuth_devito/backends/native.py).
A direct call below shows the float64 alternative.

```python
from dataclasses import asdict
import numpy as np
import wavesleuth_native
from wavesleuth_devito.backends import ForwardConfig
from wavesleuth_devito.challenge import make_challenge_world
from wavesleuth_devito.simulation import ForwardTraceEngine
from wavesleuth_devito.world import velocity_model_from_world

world, _ = make_challenge_world("circle-easy")
v = velocity_model_from_world(world)
engine = ForwardTraceEngine(world, backend="native", save_wavefield=True)
result = engine.run(v)
print(result.backend, result.receiver_traces.shape)  # native (3, 360, 10)

config = ForwardConfig.from_world(world, save_wavefield=True)
solver = wavesleuth_native.Forward64(**asdict(config))
traces, final, frames = solver.propagate(v.astype(np.float64))
print(traces.dtype, final.shape, frames.shape)  # float64 (52, 52) (12, 52, 52)
```

The [binding](../../native/bindings/python.cpp) borrows an aligned,
C-contiguous, native-endian array of the exact solver precision and grid
shape. Read-only inputs work. Keep the buffer unchanged during the call.
The GIL is released during propagation. A mutex serialises calls on one
instance. Each output array owns its moved vector through a NumPy base
capsule, so it survives the next call and destruction of the solver.

Direct traces are `(gather, time, receiver)`. The application removes a
singleton gather dimension. Saved fields have shapes `(nx, nz)` and
`(frame, nx, nz)` with stride `max(1, nt // 12)` starting at field zero.
Both are `None` when disabled. Clean row $n$ samples field $n+1$ after
injection. See the [comparison](comparison.md) for timing and source
conventions before interpreting arrivals.

## Verification record

On 17 December 2026, GCC 13.3 on Ubuntu 24.04 under WSL 2 passed all four
C++ tests in Release and in a separate instrumented Debug build.

```bash
dir=build/serial-check
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Debug -DWAVESLEUTH_ENABLE_SANITIZERS=ON
cmake --build "$dir" --parallel 2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir "$dir" --output-on-failure --no-tests=error
```

The installed library linked into a separate CMake project and ran both
precisions. A build with CMake 3.20.5 and pybind11 2.13.0 passed the same
C++ suite and all 28 native Python tests using the installed extension.
The combined Python environment passed 157 tests. Without Devito, 155
passed with two skips. Both existing Python release gates passed with
the extension absent. This is a development result for the serial solver.

AddressSanitizer and UndefinedBehaviorSanitizer reported no defects in
the final standalone tests, demonstrations or 28 binding tests. Leak
checking was enabled for standalone C++ and disabled in the Python host.
For the latter, use a separate Debug build with both
`WAVESLEUTH_BUILD_PYTHON` and `WAVESLEUTH_ENABLE_SANITIZERS` enabled.
With GCC on Linux, run from the root after building in `build/serial-pycheck`.

```bash
LD_PRELOAD="$(g++ -print-file-name=libasan.so):$(g++ -print-file-name=libstdc++.so)" \
ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 \
PYTHONPATH="$PWD/build/serial-pycheck/native" python -m pytest -q -m native
```
