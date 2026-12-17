# Phase 3 · Native CUDA wave propagation

WaveSleuth now runs complete acoustic shots on an NVIDIA GPU. Use
`--backend cuda` for the optimised implementation or `--backend cuda-baseline`
to reproduce the global-memory reference. Devito stays the default.
Both GPU modes are explicit. An unavailable device or build raises an
error before challenge cleanup.

For small worlds, start with the [CPU paths](../phase2/README.md).
On this RTX 4070 Laptop GPU the fastest warm median shifted to CUDA
between 128² and 192². At 320² and above the interquartile ranges
separated for both tested shot lengths. At **1024² and 120 steps** the
application took **6.22 ms** with CUDA and **31.53 ms** with the
fastest CPU configuration. The 52² crossfire demo ran faster on CPU.
These results depend on the hardware, reuse and output requirements.

![Warm median call times by grid size and shot length](crossover.png)

The horizontal and vertical scales are logarithmic. Each point uses
seven warm calls. Coloured bands show the middle 50% of those times.
The grey band marks the interval between the last CPU win and the
first GPU win. The CPU series takes the best measured configuration
at each point. [Full timings, quartiles and Devito errors](comparison.md)
are available with the [plot script](../../benchmarks/plot_gpu.py).

## Build and run

Use a C++20 host compiler, CMake and a compatible CUDA toolkit with
`nvcc`. The [local setup](../phase0/cuda.md) used a free Linux CUDA
13.3 toolkit wheel under WSL 2 and the existing Windows driver. Start
at the repository root in an active Python environment. Use the compute
capability of the target GPU in place of 89 on other machines.

```bash
export CUDA_HOME="$HOME/.local/opt/wavesleuth-cuda-13.3/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
nvidia-smi
nvcc --version
python -m pip install -e ".[bindings,test]"
dir=build/phase3/cuda
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native -DNDEBUG" \
    -DCMAKE_CUDA_ARCHITECTURES=89 -DWAVESLEUTH_ENABLE_CUDA=ON \
    -DWAVESLEUTH_ENABLE_OPENMP=ON -DWAVESLEUTH_BUILD_BENCHMARKS=ON \
    -DWAVESLEUTH_BUILD_PYTHON=ON -DPython_EXECUTABLE="$(command -v python)"
cmake --build "$dir" --parallel 3
export PYTHONPATH="$PWD/$dir/native" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
"$dir/native/wavesleuth_cuda_smoke"
ctest --test-dir "$dir" --output-on-failure --no-tests=error
python -m pytest -q
wavesleuth-devito doctor
wavesleuth-devito demo --backend cuda --quiet --out-dir runs/phase3/demo
wavesleuth-devito validate --strict runs/phase3/demo/worlds/circle_demo.json \
    runs/phase3/demo/runs/circle_obs.npz runs/phase3/demo/runs/circle_recon.json
```

The local build used CMake 3.28.3, GCC 13.3, NVCC 13.3.73 and
pybind11 3.1.0. Omit `-march=native` to avoid targeting one host CPU.
Building the library alone needs neither Python nor OpenMP. For a
[CPU-only build](../phase0.5/build.md) leave `WAVESLEUTH_ENABLE_CUDA`
off. The optional CUDA build links the runtime statically. An
installed C++ consumer needs the toolkit for the static runtime
dependency. With the wheel and older CMake discovery pass
`-DCUDAToolkit_ROOT="$CUDA_HOME" -DCUDA_CUDART="$CUDA_HOME/lib/libcudart.so.13"`
when configuring that consumer.

`doctor` reports `forward_compiled` separately from runtime `available`
and a device description. CTest labels the GPU checks skipped if no
device is accessible. A skipped test does not verify CUDA. To exercise
the failure path launch a fresh process with `CUDA_VISIBLE_DEVICES=""`.
Use the same variable to restrict visibility to a particular GPU.

The Python application supports `ForwardTraceEngine(world, backend="cuda")`.
The [direct API](../phase1/README.md#python-and-the-playground) accepts
`execution="cuda"` and `execution="cuda-baseline"` on `Forward32` and
`Forward64`. The [archive schema](../SCHEMA.md#execution-provenance)
records the selected backend. The playground retains its float32 contract.

```cpp
const auto device = wavesleuth::cuda_status();
if (!device.available) throw std::runtime_error(device.description);
wavesleuth::ForwardSolver<double> solver(config, wavesleuth::Execution::cuda);
wavesleuth::ForwardResult<double> result;
solver.run(velocity, result);
```

## Evidence and limitations

| Question | Evidence |
|---|---|
| What hardware and tools were available? | [GPU, memory hierarchy, PCIe, precision and calibration](hardware.md) |
| How are time levels, boundaries and sparse measurements represented? | [Derivation, ownership and measured memory use](method.md) |
| Does the discretisation still converge? | [Mode, pulse, stability, 4,000-interval and rounding results](verification.md) |
| What guards against implementation defects? | [GPU diagnostics, deliberate faults and limits](diagnostics.md) |
| Does tiling help? What limits speed? | [Kernel sweep, launch costs, Nsight Systems and roofline](performance.md) |
| When does the GPU repay setup and transfer costs? | [Application comparison with serial, OpenMP and Devito](comparison.md) |

Both GPU modes reproduced the serial C++ results for the seven
[challenge replays](../phase1/README.md) including trace fingerprints.
Strict validation confirmed both observation and search provenance.
Blind scoring and two rounds of active sensing also passed on `cuda`.
Both builds of the installed C++ library and the installed Python
extensions ran on this host. The existing release gates passed with
and without Devito.

The Release configuration above passed 10 CTest suites and 170 Python
tests with Devito installed. The same extension without Devito passed
168 tests with two Devito skips. A CUDA-only build without OpenMP
passed all 10 CTest suites. CPU-only Release and ASan/UBSan Debug
builds each passed their five suites. Both GPU selections failed
explicitly with a hidden GPU, a CPU-only module or a missing extension.

Nsight Systems provided kernel and copy timelines. Nsight Compute
lacked counter access. Compute Sanitizer could not start the WDDM
debugger interface. The independent numerical tests and guarded builds
cover the tested cases. Hardware counter measurements and a successful
Compute Sanitizer run remain outstanding on a suitably configured host.
