# Build and test

Run commands from the checkout root. Use a fresh CMake directory when changing
the compiler, Python interpreter or enabled backends.

## Standalone C++

CMake 3.20+ and a C++20 compiler suffice. For ASan and UBSan on GCC or Clang,
repeat with `build/debug`, `-DCMAKE_BUILD_TYPE=Debug` and
`-DWAVESLEUTH_ENABLE_SANITIZERS=ON`.

```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel 4
ctest --test-dir build/release --output-on-failure --no-tests=error
build/release/native/wavesleuth_forward double
```

To link another project, install with
`cmake --install build/release --prefix "$PWD/build/prefix"` and pass that
directory as `CMAKE_PREFIX_PATH`. The [consumer](../native/tests/consumer/)
uses `find_package(wavesleuth CONFIG REQUIRED)` and `wavesleuth::wavesleuth`.

## Python

Start with the [CPU setup](../README.md#first-reconstruction). The wheel
contains the Python application. CMake builds the extension separately.
Activate the same environment in each shell and select a single extension
on `PYTHONPATH`. For the full test environment run

```bash
source .venv/bin/activate
python -m pip install -c benchmarks/constraints.txt -e '.[all]'
export OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
wavesleuth-devito doctor
```

`.[bindings,test]` omits Devito. `.[devito]` alone supports the default
forward backend and geometry searches with a C compiler for JIT compilation.
Pass `--backend native` to use C++ for these commands.

## Accelerators

Use Bash. Set `dir` and `extra` for the desired build, then run the shared
commands below. Flags can be combined. The examples assume GCC on Linux.

```bash
dir=build/openmp
extra=(-DWAVESLEUTH_ENABLE_OPENMP=ON)
```

For CUDA, put `nvcc` on `PATH` or set `CUDACXX`. Replace `89` with the
device architecture. With only a versioned runtime library also pass
`-DCUDA_CUDART=/absolute/path/to/libcudart.so.13` for CUDA 13. Downstream
projects need `nvcc` on `PATH` or `CUDAToolkit_ROOT` set to the toolkit.

```bash
dir=build/cuda
extra=(-DWAVESLEUTH_ENABLE_OPENMP=ON -DWAVESLEUTH_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89)
```

For MPI, select matching headers, compiler wrappers and launcher. CI uses
`python -m pip install mpich==4.3.2`. Tests use up to seven ranks.

```bash
dir=build/mpi
extra=(-DWAVESLEUTH_ENABLE_OPENMP=ON -DWAVESLEUTH_ENABLE_MPI=ON -DWAVESLEUTH_BUILD_BENCHMARKS=ON)
```

Build and test the selected configuration.

```bash
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DWAVESLEUTH_BUILD_PYTHON=ON \
  -DPython_EXECUTABLE="$(command -v python)" "${extra[@]}"
cmake --build "$dir" --parallel 4
ctest --test-dir "$dir" --output-on-failure --no-tests=error
export PYTHONPATH="$PWD/$dir/native"
python -c 'import wavesleuth_native as w; print(w.forward_backends)'
python -m pytest -q
```

To keep the extension in the active virtual environment after deleting
the build tree, reinstall after each rebuild with
`cmake --install "$dir" --component python --prefix "$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"`.

## Independent checks

`python tools/release_gate.py --with-devito` runs pytest, checks dependencies
and exercises a wheel in a temporary environment. Omit `--with-devito` if
unavailable. With the native extension and Devito, compare the discrete
forward model and all seven challenge winners against the
[reference](../benchmarks/results/reference/baseline.json) using

```bash
export OMP_NUM_THREADS=1
wavesleuth-devito challenge-suite --backend native --out-dir runs/suite --quiet
wavesleuth-devito challenge-suite --backend native --out-dir runs/extra --quiet \
  --challenges circle-noisy,circle-limited-angle,circle-radius-velocity
python tools/check_challenges.py runs/suite --extra runs/extra > runs/native.json
python tools/compare_backends.py --native-results runs/native.json
```

The [CI workflow](../.github/workflows/ci.yml) also exercises dynamic OpenMP
scheduling and installed consumers. [CUDA diagnostics](../tools/cuda_diagnostics.sh)
check allocation guards with deliberate faults. Pass the same toolkit and
architecture options as for the CUDA build.
