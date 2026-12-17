# Building the native library

Run these commands from the repository root in Bash. The default build
needs CMake 3.20 or newer and a C++20 compiler with `std::span`. It
produces a static library, demo and unit tests. Python, OpenMP, CUDA and
sanitizers are opt-in. Separate build directories keep their settings
independent.

## CPU build and installation

```bash
for cfg in Debug Release; do
    cmake -S . -B "build/infra-$cfg" -DCMAKE_BUILD_TYPE="$cfg"
    cmake --build "build/infra-$cfg" -j 2
    ctest --test-dir "build/infra-$cfg" --output-on-failure
    "build/infra-$cfg/native/wavesleuth_demo"
done
```

The demo prints the velocity and squared slowness at every point on a
2 × 3 grid. For example, at `(1, 2)` the velocity is 4 and the squared
slowness is 0.0625. The tests keep checking invalid input and overlap
in Release builds.

To install just the library, public headers and CMake package, run

```bash
cmake -S . -B build/infra-lib -DCMAKE_BUILD_TYPE=Release \
    -DWAVESLEUTH_BUILD_APPS=OFF -DBUILD_TESTING=OFF
cmake --build build/infra-lib -j 2
cmake --install build/infra-lib --prefix "$PWD/build/infra-prefix"
```

Pass that absolute prefix to another CMake project via
`-DCMAKE_PREFIX_PATH=...`. Include `<wavesleuth/material.hpp>` in its C++
source and link an existing target named `example` with

```cmake
find_package(wavesleuth CONFIG REQUIRED)
target_link_libraries(example PRIVATE wavesleuth::wavesleuth)
```

## Optional Python extension

Use a Python 3.10+ interpreter with development headers. The
`bindings` extra supplies pybind11. CMake compiles the extension
against the same library as the demo. This example uses an isolated
environment and requires no Devito installation.

```bash
python3 -m venv build/infra-venv
python="$PWD/build/infra-venv/bin/python"
"$python" -m pip install -e '.[bindings,test]'
cmake -S . -B build/infra-python -DCMAKE_BUILD_TYPE=Release \
    -DWAVESLEUTH_BUILD_PYTHON=ON -DPython_EXECUTABLE="$python"
cmake --build build/infra-python -j 2
PYTHONPATH="$PWD/build/infra-python/native" "$python" examples/material.py
PYTHONPATH="$PWD/build/infra-python/native" "$python" -m pytest -q -m native
```

To import the extension without `PYTHONPATH`, install the separate
`python` component into the same virtual environment. Repeat after
rebuilding the extension.

```bash
platlib=$("$python" -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
cmake --install build/infra-python --component python --prefix "$platlib"
"$python" -c 'import wavesleuth_native as w; print(w.__file__)'
```

## Optional checks

The standalone sanitizer build instruments the C++ library and tests
with AddressSanitizer and UndefinedBehaviorSanitizer on GCC or Clang.
Use a separate environment for Python extension tests because an
instrumented module requires the host interpreter to load ASan first.

```bash
cmake -S . -B build/infra-asan -DCMAKE_BUILD_TYPE=Debug -DWAVESLEUTH_ENABLE_SANITIZERS=ON
cmake --build build/infra-asan -j 2
ctest --test-dir build/infra-asan --output-on-failure

cmake -S . -B build/infra-omp -DCMAKE_BUILD_TYPE=Release -DWAVESLEUTH_ENABLE_OPENMP=ON
cmake --build build/infra-omp -j 2
ctest --test-dir build/infra-omp --output-on-failure
OMP_NUM_THREADS=2 build/infra-omp/native/wavesleuth_demo
```

OpenMP support propagates to consumers of the installed target. The
demo reports `openmp_max_threads=2` here. The material conversion stays
serial. CUDA enables an independent compiler and device check. Use
the [Phase 0 toolkit setup](../phase0/cuda.md) or put `nvcc` on
`PATH` and set the architecture for your GPU.

```bash
cmake -S . -B build/infra-cuda -DCMAKE_BUILD_TYPE=Release \
    -DWAVESLEUTH_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/infra-cuda --target wavesleuth_cuda_smoke -j 2
build/infra-cuda/native/wavesleuth_cuda_smoke
```

On Ubuntu 24.04 under WSL 2 with GCC 13.3 and CMake 3.28.3, Debug,
Release, ASan/UBSan and OpenMP 4.5 passed CTest. A separate CMake
project built and ran the demo against both installed CPU variants.
Python 3.12.3 loaded the build-tree and installed modules with pybind11
3.1.0. CMake 3.20.5 and pybind11 2.13.0 also built and ran the CPU
tests and a Python field conversion. NVCC 13.3.73 built the smoke
check and the RTX 4070 Laptop GPU returned all 65,537 expected values.
