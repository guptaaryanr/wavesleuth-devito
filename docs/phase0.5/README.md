# Phase 0.5 · Architectural reconstruction and native engine foundations

This page records the Phase 0.5 interface. [Phase 1](../phase1/README.md)
adds the native forward operation and extends the precision choices.

WaveSleuth now separates the numerical operations from the playground
so that future solvers can be compared with the [v1 baseline](../phase0/README.md)
at a fixed computational cost. The [responsibility audit](responsibilities.md)
covers v1 modules, decisions and compatibility. The [build guide](build.md)
covers CMake, installation, optional dependencies and testing.

## Try the two paths

The default build needs a C++20 compiler and CMake. Run from the project root.

```bash
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu --parallel 2
ctest --test-dir build/cpu --output-on-failure
build/cpu/native/wavesleuth_demo
```

The [optional Python example](../../examples/material.py) runs the same
C++ function and checks every cell against NumPy. The [extension build
instructions](build.md#optional-python-extension) use a separate environment.
Installing the regular Python wheel leaves the extension optional.

With the original Devito environment active, run the reference independently.

```bash
wavesleuth-devito doctor --try-devito
wavesleuth-devito demo --backend devito --quiet --out-dir runs/phase05-demo
```

`doctor` lists supported operations and whether each module can be found.
`--try-devito` additionally checks the import. The demo executes the operator.
The Python keyword `backend=` and CLI `--backend` select the wave solver
for simulation, inversion, acquisition comparisons, demos and challenges.
At Phase 0.5 only `devito` supported propagation. Phase 1 adds `native`
as a solver choice. The independent material operation accepts `numpy`
(default) or `native` via `wavesleuth_devito.backends.squared_slowness`.

## 0.5.1–0.5.4 · Responsibilities and library design

In the constant-density scalar equation
$m u_{tt} + d u_t - \nabla^2 u = 0$, the undamped wave travels at
$v=1/\sqrt{m}$. Thus the material field is $m=1/(v v)$ at each point.
This is an existing part of every forward solve, independent of sources,
time stepping and damping. It exercises a real array boundary with a
simple independent check. Both multiplication and reciprocal round in
float32. At $v=3.2$ changing that order can change the result by one
unit in the last place.

| Part | Contract and rationale |
|---|---|
| [Public C++ header](../../native/include/wavesleuth/material.hpp) | Pass `Shape2D{nx, nz}` by value. The read-only velocity and writable output are disjoint, contiguous spans of exactly `nx*nz` floats. Neither pointer is retained. |
| [Implementation](../../native/src/material.cpp) | Check nonzero dimensions, product overflow, lengths, overlap and finite positive representability of $v$, $v^2$ and $m$ before the first store. Errors leave caller storage unchanged. No scratch field is allocated. |
| [Demo](../../native/apps/demo.cpp) and [unit tests](../../native/tests/test_material.cpp) | Owners use RAII containers. Small shape and span values are cheap to copy. No resource transfer, custom move operation or owning field class is needed. |
| [Binding](../../native/bindings/python.cpp) | pybind11 borrows a 2D native-endian, aligned, C-contiguous float32 NumPy array, including read-only inputs. It rejects implicit conversions, allocates the NumPy-owned result once and releases the GIL around the complete C++ call. |
| [Build](../../native/CMakeLists.txt) | `wavesleuth::wavesleuth` is an independently installable static library. The demo, CTest binary and optional extension link that target. The CUDA option builds the existing [device probe](../../tools/cuda_smoke.cu). OpenMP enables compilation and runtime discovery. The material loop is serial. |

Input owners must keep storage live and unchanged until return, including
while the GIL is released. Python retains both array owners during the
call. There is no input cast, intermediate output copy or callback per
cell. An ndarray subclass contributes its raw numeric buffer. The operation
does not interpret masks or overloaded arithmetic. Wrong dtype or non-array
input raises `TypeError`. Invalid shapes, layouts and values raise `ValueError`.
C++ uses `std::invalid_argument` and `std::overflow_error` for an overflowing
element count, translated to `OverflowError` in Python.

One precision and operation justify a concrete function using standard
span templates. Backend choice is a runtime decision in Python. There is
no need for a virtual C++ hierarchy or precision dispatch here. The first
native propagator can reuse the grid and material layout, own its working
fields separately and consume a complete acquisition in one call.
Candidate generation, search, objectives and scoring remain in Python.
When an inverse iteration moves into the library, pass the batch and
objective together so model evaluation and reduction stay inside the call.
Introduce linear algebra and optimisation interfaces when a concrete
algorithm needs them. The [Phase 0 profile](../phase0/performance.md)
provides the cost baseline for those decisions.

## 0.5.5 · Forward contract

[ForwardConfig](../../src/wavesleuth_devito/backends/contract.py) projects
a validated world onto immutable numerical settings and ordered coordinate
tuples. The backend receives no truth geometry, scores, noise settings or
file paths. [ForwardTraceEngine](../../src/wavesleuth_devito/simulation.py)
accepts a velocity model and calls `propagate` once for the full shot set.
The [Devito implementation](../../src/wavesleuth_devito/backends/devito.py)
constructs the symbolic operator and sparse objects once, then reuses them
across model evaluations. It calculates its own coefficients with NumPy.
It loops over sequential shots internally and runs the entire time loop in
the generated operator.

| Quantity | Meaning |
|---|---|
| Geometry | Pick one length unit $L$ throughout a world. Origin is $(0,0)$, x increases across the image and z increases with depth. Nodes include both ends of each positive extent. Spacings are $L_x/(n_x-1)$ and $L_z/(n_z-1)$. The playground requires both dimensions ≥ 5. |
| Fields | Float32, C order, shape `(nx, nz)`, offset `ix*nz + iz`. Velocity is finite and positive in $L/\mathrm{s}$. Squared slowness has units $\mathrm{s}^2/L^2$. Solver inputs can be converted to aligned C-order float32 once by the application. |
| Acquisition | Ordered, nonempty `(count, 2)` source and receiver arrays of physical `(x, z)` positions. Bilinear injection and sampling use four neighbours. All sources use a Ricker pulse at positive frequency in Hz, delayed by $1.5/f$ seconds. Amplitudes are relative. |
| Time | `nt` ≥ 3, positive `dt` in seconds, `time[n] = n*dt`. Start with $u^0=u^1=0$. For $n=1,\ldots,nt-2$, update, inject $\Delta t^2 q_n/m$, then sample $u^{n+1}$ into row $n$. Clean first and last rows are zero. |
| Space and boundary | Second-order time derivative and requested spatial order (canonical cases use 4). `none` updates edge nodes with zero exterior values. `sponge` adds forward-difference damping $d u_t$ inside the grid. Strength has units $\mathrm{s}/L^2$ and width is in cells. The [discrete derivation](../phase0/numerics.md) gives the exact taper, width cap, pulse and stencil. |
| Shots | `simultaneous` adds all sources in one gather. `sequential` produces one gather per source in input order. Backend traces are always float32 `(gather, time, receiver)`. The public API removes a singleton gather axis. Active archives keep that axis. |
| Saved fields | When requested, return the last gather's final `(nx, nz)` field and `(frame, nx, nz)` snapshots from index zero with stride `max(1, nt//12)`. Otherwise return `None` and write empty arrays to NPZ. |
| Provenance | The selected object's `name` identifies execution. [Artifact metadata](../SCHEMA.md#execution-provenance) distinguishes predictions from observations and keeps legacy files readable. |

One engine owns one mutable workspace. Use a separate engine for concurrent
calls. Each shot clears the wavefield, halo and receivers. The coefficient
field is prepared once per model. Completed gathers and requested fields
are copied out of reusable storage. Squeezing the gather axis is a view.
The public result owns independent model, time, geometry and world data.
The model and metadata copies still cost memory when an inversion only needs
traces. Noise is applied once to observations outside propagation.

Unsupported choices, invalid world/model data, the v1 CFL screen and invalid
output layouts raise `ValidationError`. Missing Devito raises
`DevitoUnavailableError`. Missing native bindings raise `WaveSleuthError`
through the selector. The reference preserves v1's numerical limitations.
Its CFL threshold of 0.85 can admit unstable high-order runs. Upper-edge
source interpolation can produce nonfinite traces, as can extreme
coefficients outside float32 range. Layout validation alone cannot establish
physical validity. The [limit probes](../phase0/numerics.md) keep these
cases separate from reference agreement.

## 0.5.6 · Architectural proof

[Native tests](../../tests/test_native.py) cover buffer lifetime, readonly
views, dtype, byte order, shape, alignment, representability and rounding.
[Backend tests](../../tests/test_backends.py) exercise a second test-only
implementation, call counts, actual identity, legacy files, validation,
reference state reuse and last-shot fields. The [CI workflow](../../.github/workflows/ci.yml)
checks both independent paths and compares the two demo outputs.

Use the [Phase 0 replay commands](../phase0/README.md#reproduce) with a
fresh output directory such as `out=runs/phase05`. Keep the original
[baseline](../phase0/baseline.json) and tag `v1.0.0` fixed. These are the
local checks on 17 December 2026 with Python 3.12.3 and GCC 13.3.

| Check | Result |
|---|---|
| CPU and extension | [Build matrix](build.md) passed. C++ and Python printed identical values on the asymmetric 2 × 3 fixture. A 31 × 17 seeded field matched NumPy exactly. |
| Python tests | 150 passed with Devito and the extension, 148 with the extension only, 129 with Devito only, 127 with neither. Only unavailable optional runtime tests were skipped. Both Python release gates built and installed wheels. |
| Independent discrete model | Four acquisitions in both storage modes passed. Largest relative trace error $2.23\times 10^{-5}$ against float64. The two known limit probes reproduced their v1 results. |
| Reconstruction | All seven challenge records matched exactly, including trace hashes, winners, mismatch, budgets and scores. The five acquisition comparisons and saved-wavefield demo matched every pre-existing NPZ field and candidate record. |
| Operator reuse | `python tools/phase0_profile.py --repeat 1` counted 153, 153, 603 and 516 shots in canonical suite order. Warm three-shot calls on 52² and 512² grids triggered no new Devito field allocation or JIT compilation. |
| Workflow audit | All 65 commands passed. Blind redaction and secret hashes passed. All 12 active rounds matched their v1 source histories, trace arrays and physical scores. The old and new first-round circle and ellipse files each reproduced their 50 candidates when re-inverted. |

The round-one compatibility fix removes a singleton gather axis when
reading observations for inversion. It leaves the original NPZ untouched.
Noisy simulation metadata now keeps the effective shot override, and the
legacy single-source API restores the original sparse coordinate after a
temporary shot. These changes preserve the canonical numerical results.
The evidence establishes an integration boundary and reference behaviour.
Native wave propagation, performance gains and physical validation against
measured data remain outside this phase.
