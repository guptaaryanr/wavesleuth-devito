# Trace reductions and ranking

**Use FP64 totals for both objectives, even with FP32 wavefields.**
All tested summation orders preserved the full initial `circle-easy`
ranking. When five candidates differed by just a few representable
velocity increments, FP32 accumulation changed the raw correlation
winner. Stable sorting resolves exact ties reproducibly, but a rounding
error can also create a tie.

## Isolating the sums

The [driver](../../benchmarks/reductions.py) generated the observation,
homogeneous background and 25 initial candidates with the serial native
FP32 solver. Each gather set contains 3 shots × 360 times × 10 receivers.
It passed the same samples to [Python scoring](../../src/wavesleuth_devito/scoring.py)
and an [independent CUDA probe](../../benchmarks/reductions.cu), once raw
and once after FP32 background subtraction. Both used the full time axis
without channel normalisation or parameter penalties.

The probe forms products and residuals in FP64. Each addition rounds the
running sum to the chosen precision. The [final formulas](method.md#objective)
always use FP64. This isolates accumulation and ordering with propagation
held fixed. One block handles each candidate. A single lane traverses
samples in storage order. The 32- and 256-lane variants stride through
flattened samples, then halve the number of partial sums at each tree
stage. The 128-lane variant follows the solver's channel order, summing
times within each shot and receiver before the tree. Here only 30 lanes
have channels. Relaunching the probe in a second process reproduced the
scores exactly.

## Results

The [CSV](reductions.csv) records maximum absolute differences from Python,
stable rank changes and exact tie counts. Candidate indices start at zero.
For the initial differential L2 objective the winner was index 12, with
a 0.4701 gap to second place.

| Order | Worst error with FP32 totals | Worst error with FP64 totals |
| --- | ---: | ---: |
| Flat, 1 lane | 9.19e-5 | 2.56e-13 |
| Flat, 32 lanes | 9.52e-6 | 4.26e-14 |
| Flat, 256 lanes | 8.95e-6 | 7.11e-15 |
| Channels, 128 lanes | 3.54e-5 | 2.84e-14 |

The stress case fixed the centre at (0.5, 0.5) and radius at 0.12.
Rows 0 through 4 use the five consecutive FP32 velocities centred on
2.2, spaced by about 2.38e-7. Python's raw correlation scores placed
row 1 ahead of row 0 by 3.52e-9. The table shows how many rows
shared the minimum score before stable tie-breaking.

| Order | FP32 winner | Rows tied for minimum in FP32 | FP64 winner |
| --- | ---: | ---: | ---: |
| Flat, 1 lane | 3 | 2 | 1 |
| Flat, 32 lanes | 1 | 1 | 1 |
| Flat, 256 lanes | 0 | 4 | 1 |
| Channels, 128 lanes | 0 | 2 | 1 |

FP64 preserved all ranks in this study. These are numerical differences
for fixed sampled traces. They do not establish that such small physical
velocity differences can be resolved from measurements.

## Production checks

With `--verify-solver` and the default CUDA contraction setting, the
production batch solver returned exactly the same raw traces as the
serial generator for all four populations. Both objectives agreed
exactly with the probe's FP64 channel sums, including all rank positions.
The solver used batches of eight, extracted all predictions on the first
call and ranked the same cached candidates by correlation on the second.

[Direct tests](../../tests/test_batch_objective.py) compare the selected raw
traces to serial propagation. They then score those returned traces in
Python to separate reduction errors from wavefield differences. The main
matrix checks a window, per-channel normalisation, both field precisions,
both metrics, prior penalties, cached metric changes and stable duplicate
ranking. It allows relative score error 2e-12 plus absolute error 2e-14
on 390 retained samples. Separate controls cover a one-ULP residual,
opposite signals, zero and sub-threshold norms, background subtraction
before promotion and a signal beyond the first 128 channels. Four
additional cases check masks next to a rounding boundary and circles
that miss every grid node. All 65 tests passed with OpenMP and CUDA
enabled.

## Reproduce

Use the [Phase 3 GPU and toolkit](../phase3/hardware.md) and a Python
environment with the project's bindings and test extras. The run used
Python 3.12, NumPy 2.4.3 and pybind11 3.1.0. The local CUDA 13 toolkit
requires the versioned runtime library path.

```bash
set -e
d=build/phase4/precision
export PATH="$CUDA_HOME/bin:$PATH"
cmake -S . -B "$d/cuda" -DCMAKE_BUILD_TYPE=Release \
    -DWAVESLEUTH_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DCUDA_CUDART="$CUDA_HOME/lib/libcudart.so.13" \
    -DWAVESLEUTH_ENABLE_OPENMP=ON -DWAVESLEUTH_BUILD_PYTHON=ON \
    -DPython_EXECUTABLE="$(command -v python)"
cmake --build "$d/cuda" --target wavesleuth_native --parallel 3
export PYTHONPATH="$d/cuda/native:src" OPENBLAS_NUM_THREADS=1
nvcc -std=c++20 -O3 -arch=sm_89 --fmad=false benchmarks/reductions.cu -o "$d/reductions"
python benchmarks/reductions.py "$d/reductions" --verify-solver > "$d/reductions.csv"
OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE python -m pytest tests/test_batch_objective.py -q
```
