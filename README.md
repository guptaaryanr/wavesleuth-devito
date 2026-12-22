# WaveSleuth 2.0

WaveSleuth estimates the location, shape or speed of an anomaly from synthetic
acoustic traces. Given two aligned surveys it can also image what changed.
A C++20 engine solves the 2D constant-density wave equation, evaluates trial
models and computes discrete adjoints. Python defines surveys, runs inversions
and plots results. Devito provides an independent forward solution.

[Version 2.0.0 release](https://github.com/guptaaryanr/wavesleuth-devito/releases/tag/v2.0.0) · [Build and validation guide](docs/build.md)

On the documented synthetic circle challenge, batched CUDA achieved a
**21.7× fixed-observation search speedup** and a **1.98× complete challenge
speedup** relative to the optimised CPU baseline. These are warm median timings
from a single laptop (Core Ultra 9 185H, RTX 4070 Laptop GPU under WSL2);
all strategies reproduced the 50 candidate ranks. See [measurements and
reproduction commands](docs/performance.md) for the protocol, hardware and
limitations. These are synthetic experiments, not field-validated results.

## First reconstruction

From a Linux checkout with Python 3.12, CMake 3.20+ and a C++20 compiler, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c benchmarks/constraints.txt -e '.[bindings]'
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DWAVESLEUTH_BUILD_PYTHON=ON \
  -DPython_EXECUTABLE="$(command -v python)"
cmake --build build/cpu --target wavesleuth_native --parallel 4
export PYTHONPATH="$PWD/build/cpu/native" OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
wavesleuth-devito challenge circle-easy --backend native --out-dir runs/circle --quiet
wavesleuth-devito validate --strict runs/circle
```

Open `runs/circle/reports/report.html`. Three sources and ten receivers
locate the circle near (0.546, 0.500), with intersection over union 0.800.
Use a fresh output directory for each challenge. Reruns replace generated files.

* [Build and test](docs/build.md) standalone C++, Python, OpenMP, CUDA and MPI.
* [Run an experiment](docs/inversion.md) with blind data, continuous fields,
  repeat surveys or synthetic crosswell monitoring.
* [Check the equations and implementation](docs/numerics.md).
* [Reproduce measurements](docs/performance.md) and compare execution strategies.
