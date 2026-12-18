# WaveSleuth 2.0

Estimate what changed between two acoustic surveys. WaveSleuth lets you
place sources and receivers, simulate pressure waves and reconstruct a
hidden object or a changing speed field. The C++20 engine solves the 2D
constant-density wave equation. Python runs experiments and visualises the
results. Devito provides an independent implementation for comparison.

## First reconstruction on a CPU

From a checkout on Linux with Python 3.12, CMake and a C++20 compiler,
run the following commands. This path uses a single CPU process.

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

Open `runs/circle/reports/report.html`. Expect a centre near (0.546, 0.500)
and an intersection over union of 0.800. The [quickstart](examples/quickstart.md)
continues with blind challenges, continuous fields and active sensing.

## Monitor a changing reservoir

Repeat a [synthetic crosswell survey](docs/inversion.md#monitoring-a-storage-interval-between-two-wells)
seven times. Compare the raw image with a fit that accounts for clock
and gain errors. Replay a decision using only the recorded measurements.

```bash
wavesleuth-devito monitor-demo --calibration benchmarks/results/monitoring --out-dir runs/crosswell
wavesleuth-devito monitor runs/crosswell/day-05.npz \
  --calibration benchmarks/results/monitoring --out runs/crosswell/replay.json
wavesleuth-devito validate --strict runs/crosswell/day-05.npz runs/crosswell/replay.json
```

![Seven repeat surveys showing prescribed, raw and corrected speed changes](benchmarks/results/monitoring/history.png)

The figure uses `monitor-demo --acquisition devito` with the optional
[Devito install](docs/build.md#python-and-optional-runtimes). Day 2 shows
instrument drift in unchanged rock. The detector abstained on day 3
because the decision depended on positioning accuracy, and on day 12
because too many traces were missing.

In [51,999 simulated survey pairs](docs/verification.md#rare-false-alarms),
a nominal 0.1% test raised 20 false alarms in 20,000 unchanged repeats.
Increasing source placement uncertainty from 2.2 to 3.3 cm raised the
rate to 2.2%. The supplied calibration is specific to the experiment.
The acoustic images cannot establish fluid identity or leakage.

## Explore the methods

* [Build and test](docs/build.md) serial C++, OpenMP, CUDA or the optional
  [MPI solvers](docs/build.md#distributed-execution).
* [Reconstruct a field or a change](docs/inversion.md) with the
  [discrete adjoint](docs/numerics.md#derivatives-with-respect-to-squared-slowness)
  and matrix-free conjugate gradients.
* [Check accuracy](docs/verification.md), [resolution and bias](docs/verification.md#what-does-one-reconstructed-value-measure)
  and [detection reliability](docs/verification.md#calibrating-change-detection).
* Compare [single-device performance](docs/performance.md) and
  [single-node MPI scaling](docs/performance.md#distributed-scaling).
* Inspect the [architecture](docs/architecture.md), [file formats](docs/schema.md)
  and [measured results](benchmarks/results/).
