# Build and test

Run the Bash examples at the checkout root. Use a separate CMake directory
for each configuration. CMake 3.20+ and a C++20 compiler suffice for the
standalone engine. The commands below use GCC on Linux.

## Standalone C++

```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DWAVESLEUTH_BUILD_BENCHMARKS=ON
cmake --build build/release --parallel 4
ctest --test-dir build/release --output-on-failure --no-tests=error
build/release/native/wavesleuth_forward
build/release/native/wavesleuth_forward double

cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug -DWAVESLEUTH_ENABLE_SANITIZERS=ON
cmake --build build/debug --parallel 4
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build/debug --output-on-failure
```

The [example](../native/apps/forward.cpp) runs two shots on an 81 × 61
grid. The trace norms should be about 3.26121e−5 and 3.15324e−5.
Benchmarks are optional. Disable `BUILD_TESTING` and
`WAVESLEUTH_BUILD_APPS` for just the library.

Install into a local prefix and link the [consumer](../native/tests/consumer/CMakeLists.txt)
against the exported `wavesleuth::wavesleuth` target with

```bash
cmake --install build/release --prefix "$PWD/build/prefix"
cmake -S native/tests/consumer -B build/consumer -DCMAKE_PREFIX_PATH="$PWD/build/prefix"
cmake --build build/consumer
build/consumer/example
```

## Python and optional runtimes

The base Python package requires Python 3.10+, NumPy and Matplotlib.
Use Python 3.12 for the pinned [comparison environment](../benchmarks/constraints.txt).
Reuse an existing environment or create one with `python -m venv .venv`.

```bash
source .venv/bin/activate
python -m pip install -c benchmarks/constraints.txt -e '.[all]'
wavesleuth-devito doctor
```

The extras are `devito` for the default solver (requires a host C compiler
for JIT compilation), `bindings` for pybind11, and `test` for pytest.
Install `'.[bindings,test]'` for native development without Devito.
The wheel contains the application. CMake builds the extension separately.

## Native Python, OpenMP and CUDA

Run the shared settings and the desired configuration in one Bash session.
These Release options reproduce the local performance builds. Omit
`-march=native` for a portable binary. For a serial-only extension omit
the OpenMP option and use a fresh build directory.

```bash
flags=(-DCMAKE_BUILD_TYPE=Release -DWAVESLEUTH_BUILD_BENCHMARKS=ON
       -DWAVESLEUTH_BUILD_PYTHON=ON -DPython_EXECUTABLE="$(command -v python)"
       -DWAVESLEUTH_ENABLE_OPENMP=ON "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -march=native -DNDEBUG")
cmake -S . -B build/openmp "${flags[@]}"
dir=build/openmp
```

For CUDA, put the toolkit's `bin` directory on `PATH` or set `CUDACXX`
to the absolute path of `nvcc`. Choose the architecture for your GPU.
For a toolkit with only a versioned runtime library, also pass
`-DCUDA_CUDART="$CUDA_HOME/lib/libcudart.so.13"` with the corresponding
toolkit root. A CUDA-capable runtime and device are required to run this build.

```bash
cmake -S . -B build/cuda "${flags[@]}" -DWAVESLEUTH_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
dir=build/cuda
```

Build and test each selected directory. Use the same Python interpreter
that configured CMake. Select one extension at a time.

```bash
export OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
cmake --build "$dir" --parallel 4
ctest --test-dir "$dir" --output-on-failure --no-tests=error
export PYTHONPATH="$PWD/$dir/native"
python -c 'import wavesleuth_native as w; print(w.forward_backends)'
python -m pytest -q
```

To keep the extension in the active virtual environment after removing
the build directory, install the Python component. Repeat the install
after rebuilding to update the installed copy.

```bash
cmake --install "$dir" --component python --prefix "$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"
unset PYTHONPATH
```

For scheduling controls also configure
`cmake -S . -B build/schedules "${flags[@]}" -DWAVESLEUTH_RUNTIME_SCHEDULE=ON`
and repeat the build and CTest commands with `dir=build/schedules`.
Production OpenMP uses contiguous static blocks. The optional
`WAVESLEUTH_CUDA_FMA=ON` changes rounding. Use it in a separate build for
contraction experiments. Strict CUDA uses `--fmad=false` and CPU kernels
disable implicit contraction. See [verification](verification.md) for
race detection, guarded allocations and limitations.

## Distributed execution

MPI is optional. Use a matching C++ wrapper, headers, libraries and
launcher. For the Linux experiments, running `python -m pip install mpich==4.3.2`
in the active virtual environment supplied all four. Skip this step
if your system already provides MPI. The distributed
library uses MPI directly from C++ and has no Python dependency.

These commands build and test a hybrid MPI/OpenMP installation
including the optional Python bindings. Start with the
[Python environment](#python-and-optional-runtimes) and the
`bindings` extra. For a pure C++ build omit both Python options.

```bash
cmake -S . -B build/mpi -DCMAKE_BUILD_TYPE=Release -DWAVESLEUTH_ENABLE_MPI=ON \
  -DWAVESLEUTH_ENABLE_OPENMP=ON -DWAVESLEUTH_BUILD_BENCHMARKS=ON \
  -DWAVESLEUTH_BUILD_PYTHON=ON -DPython_EXECUTABLE="$(command -v python)"
cmake --build build/mpi --parallel 4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
ctest --test-dir build/mpi --output-on-failure --no-tests=error
cmake --install build/mpi --prefix "$PWD/build/mpi-prefix"
cmake -S native/tests/consumer -B build/mpi-example -DCMAKE_PREFIX_PATH="$PWD/build/mpi-prefix"
cmake --build build/mpi-example --parallel 2
mpiexec -n 3 build/mpi-example/distributed
```

The [standalone example](../native/tests/consumer/distributed.cpp)
links `wavesleuth::mpi`. Three ranks split four shots, generate
nonlinear records and solve for a speed change with checkpointing.
Only rank zero prints the result. The midpoint speed loss should
be smaller than the prescribed 50 m/s because the inverse smooths
the field. The [spatial forward solver](numerics.md#spatial-domain-decomposition)
uses a separate partition of one grid. Try both communication paths.

```bash
mpiexec -n 2 build/mpi/native/wavesleuth_mpi_bench medium blocking 1 3 strong
mpiexec -n 2 build/mpi/native/wavesleuth_mpi_bench medium overlap 1 3 strong
```

For the [survey ensemble](verification.md#rare-false-alarms) select
both modules from the same build. This partial run saves two batches
and then reuses them with a different team. Omit `--limit` to complete
the full study. The ordinary Python CLI and `wavesleuth_native` do
not initialise MPI.

```bash
export PYTHONPATH="$PWD/build/mpi/native"
mpiexec -n 2 python -m benchmarks.monitoring.rare_events --limit 1000
mpiexec -n 3 python -m benchmarks.monitoring.rare_events --limit 1000 --schedule block
```

Tests use up to seven ranks to exercise thin slabs and empty
partitions. Configure the launcher for the available slots. For
example a local Open MPI test on a small machine can use
`-DMPIEXEC_PREFLAGS=--oversubscribe`. For timing, allocate separate
cores per rank and worker. The [scaling experiments](performance.md#distributed-scaling)
include a deliberate oversubscription control. For CUDA shot
operations add the [CUDA options](#native-python-openmp-and-cuda)
in a fresh directory. Select devices externally per rank. The mixed
test uses one device on rank zero and the CPU on rank one.

## Installation and independent reference checks

`python tools/release_gate.py` runs the Python tests, dependency and CLI
checks, builds a wheel and installs it into a temporary clean environment.
It needs access to build and runtime dependencies. Add `--with-devito` to
exercise the JIT and independent finite-difference check. Without optional
runtimes the corresponding tests skip.

For the [Krylov and conditioning studies](verification.md#krylov-convergence-and-rounding)
and the [sparse CPU comparison](performance.md#sparse-rows-and-matrix-free-smoothing),
install the independent SciPy reference with
`python -m pip install -c benchmarks/constraints.txt scipy`.
Production solves and the test suite do not require SciPy.

With Devito and the native extension enabled, run all seven problems with
each solver. The second suite adds the three cases outside the defaults.

```bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=runs/reference
for backend in native devito; do
  wavesleuth-devito challenge-suite --backend "$backend" --out-dir "$out/$backend" --quiet
  wavesleuth-devito challenge-suite --backend "$backend" --out-dir "$out/$backend-extra" --quiet \
    --challenges circle-noisy,circle-limited-angle,circle-radius-velocity
  python tools/check_challenges.py "$out/$backend" --extra "$out/$backend-extra" > "$out/$backend.json"
done
python tools/check_forward_contract.py
python tools/compare_backends.py --native-results "$out/native.json" > "$out/comparison.json"
diff -u benchmarks/results/reference/baseline.json "$out/devito.json"
```

The final diff checks exact replay on the recorded platform. Hashes can
change with compiler and floating-point settings. Use the array errors,
rankings and solve counts in [verification](verification.md) to interpret
differences.
