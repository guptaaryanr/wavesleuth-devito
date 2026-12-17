# Phase 4 · Batched circle inversion

Submit a population of circles to C++ instead of calling the forward
solver for each trial. The 52² `circle-easy` search has **75 independent
shots** in the first level. After ranking, a second level adds 72 shots
and reuses one candidate. CUDA can now advance each level together
and return just the scores. OpenMP can distribute whole candidates.

On the [RTX 4070 Laptop GPU](../phase3/hardware.md), the median search
took **75 ms** against **889 ms** for the optimised serial CPU. Four
CPU workers took **264 ms**. All three returned the same 50 ranks and
identical predicted traces in the default build. Including observation
generation, plots and reports, the CPU-to-GPU speedup was **1.30×**.

![Search and whole challenge times, then reconstruction overlap by number of forward solves](challenge.png)

The left panel compares the same inversion. The right panel changes
its budget. Three local refinements with 98 solves gave the same
intersection over union as a wider grid with 338 solves. The
[challenge study](challenge.md) includes timing drift, parameter error
and the score after charging for extra solves. Regenerate the figure
with `python benchmarks/plot_batch.py` from the repository root.

## Build and run

Start with an active Python environment, CMake and a C++20 compiler.
The GPU build uses the [Phase 3 toolkit setup](../phase3/README.md#build-and-run)
with `nvcc` on `PATH`. Replace 89 with the target architecture when
using a different GPU. For a CPU build, omit both CUDA options and
use a separate build directory.

```bash
python -m pip install -e ".[bindings,test]"
dir=build/phase4/cuda
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native -DNDEBUG" \
  -DWAVESLEUTH_ENABLE_OPENMP=ON -DWAVESLEUTH_BUILD_PYTHON=ON \
  -DWAVESLEUTH_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DPython_EXECUTABLE="$(command -v python)"
cmake --build "$dir" --parallel 4
export PYTHONPATH="$PWD/$dir/native:$PWD/src"
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
ctest --test-dir "$dir" --output-on-failure --no-tests=error
python -m pytest -q
wavesleuth-devito doctor
wavesleuth-devito challenge circle-easy --backend openmp --workload candidates \
  --threads 4 --out-dir runs/phase4/cpu-example
wavesleuth-devito validate --strict runs/phase4/cpu-example
```

On a CUDA machine run the same challenge or reuse the CPU observation.
The second command below spends the extra budget on local refinement.

```bash
wavesleuth-devito challenge circle-easy --backend cuda --workload batched \
  --batch-size 25 --memory-mib 256 --out-dir runs/phase4/gpu-example
wavesleuth-devito invert runs/phase4/cpu-example/runs/circle-easy_obs.npz \
  --backend cuda --workload batched --candidate-grid-size 5 --refine-levels 3 \
  --out runs/phase4/refined.json
wavesleuth-devito validate --strict runs/phase4/gpu-example runs/phase4/refined.json
```

## Choosing a strategy

`challenge` and `invert` accept the following pairs for circle grids,
including joint and staged parameter searches. The same names work
with `run_challenge` and `grid_search_circle` in Python. Omitting
`workload` leaves the original search in place. Devito remains the
default. Ellipses, masks, active experiments and suite commands retain
their existing paths.

| Backend | Workload | Work distributed |
|---|---|---|
| `optimized` | `serial` | Native serial population, useful as a control |
| `openmp` | `candidates` | Complete models across workers |
| `openmp` | `shots` | Independent gathers across workers |
| `openmp` | `spatial` | Rows of one simulation at a time |
| `openmp` | `hybrid` | Rows of all active simulations across one team |
| `cuda` | `batched` | Models and gathers in the same kernel launches |

Start with `candidates` on CPU when there are enough models to keep
the team busy. With very few models and several shots, try `shots`.
The measured GPU crossover shifted with scheduling and device state.
See [throughput](throughput.md) before choosing a slot count.

* `--threads` limits the population team to four by default. Set
  `OMP_NUM_THREADS` as well for individual OpenMP observations and
  background runs. For a serial or GPU population the host uses
  one worker.
* `--batch-size` defaults to 25 model slots. `--memory-mib` defaults
  to 256 MiB for persistent numerical workspace. The solver clips the
  capacity to fit the limit and rejects a limit below one slot.
  Reserve extra memory for the parent solver, runtime, Python data,
  score cache and any trace exports. [Measured peaks](profile.md#peak-memory)
  illustrate the difference.
* The [reconstruction JSON](../SCHEMA.md#reconstruction-json) records
  the requested and effective sizes, work counts and numerical timings.
  CUDA reports separate one-time `setup_h2d` and submission `h2d` and
  `d2h` bytes. Event intervals include stream gaps and exclude host
  orchestration. CPU intervals use a monotonic wall clock.

## Direct interface

Use [`CircleBatch<float>` or `CircleBatch<double>`](../../native/include/wavesleuth/batch.hpp)
from C++ or call `circles` on an existing `Forward32` or `Forward64`
with `save_wavefield=False`. Supply C-contiguous, aligned arrays
of shape `(gather, time, receiver)` and matching field precision. Use
`None` for the background to score raw traces. Optional `begin` and
`end` are a half-open time index range.

```python
import numpy as np

session = solver.circles(observed, background, 1.5, strategy="batched", batch_size=8)
models = np.array([[0.55, 0.52, 0.12, 2.2], [0.50, 0.50, 0.12, 2.2]], dtype=np.float64)
scores = session.evaluate(models, metric="l2", extract=[0])
first_trace = scores["traces"][0]
other_metric = session.evaluate(models, metric="correlation")
assert other_metric["stats"]["unique"] == 0
level = session.grid([0.45, 0.55], [0.50, 0.52], [0.12], [2.2], "l2")
winner_index = level["ranking"][0]
```

The example assumes a CUDA solver with an appropriate survey and
background speed. Parameter columns are x, z, radius and velocity.
Order trace exports with `extract` on the first evaluation of a key.
The cache retains only data scores. [Method and ownership](method.md)
describe cache keys, ranking, metrics and time dependencies.

## Evidence and verification

* [Baseline profile](workload.md) covers candidate generation,
  orchestration, cache hits, transfers and search dependencies.
* [Reduction study](reductions.md) compares order and precision.
  An FP32 sum changed the winner in a close correlation contest.
  The production FP64 reductions preserved the tested rankings.
* [Population sweep](throughput.md) covers all eight experimental
  factors, equal spatial work across differently sized jobs, and
  825 timed submissions including controls.
* [GPU activity and memory](profile.md) connects launch traces,
  device utilisation and peak memory to Amdahl's law.
* [Application comparison](challenge.md) covers full timings,
  physical parameters, stable rankings and the expanded search.

The Release build passed 12 CTests and 248 Python tests with Devito,
OpenMP and CUDA available. The CPU-only and serial ASan/UBSan builds
each passed six CTests. Guarded CUDA allocations passed the batch test.
The optional fused build passed 12 CTests and the 78 focused Python
tests. The two [release gate](../../tools/release_gate.py) runs covered
installation without Devito and with it.

The seven original challenges on `optimized` reproduced the Phase 1
baseline. A strict validation replay also covered blind scoring and
active sensing. The five accelerated circle cases below matched the
individual CPU run in acquisition traces, recovered parameters, counts
and every stable rank. Absolute differences measure the largest
candidate objective change. Shots exclude the background.

| Challenge | New models | Hits | Shots | Max absolute difference |
|---|---:|---:|---:|---:|
| `circle-easy` | 49 | 1 | 147 | 2.84e−14 |
| `circle-noisy` | 49 | 1 | 147 | 8.53e−14 |
| `circle-limited-angle` | 49 | 1 | 98 | 8.88e−16 |
| `circle-radius-velocity` | 225 | 0 | 675 | 1.28e−13 |
| `circle-radius-velocity-staged` | 199 | 21 | 597 | 5.68e−14 |
