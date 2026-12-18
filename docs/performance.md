# Measurements

Run from the repository root using the [build guide](build.md).
Results below come from one Core Ultra 9 185H laptop with an RTX 4070
Laptop GPU under WSL2. The combined Release build used GCC 13.3,
`-O3 -march=native -DNDEBUG`, OpenMP, CUDA 13.3 (sm_89, FMA off)
and [Python 3.12 dependencies](../benchmarks/constraints.txt).
Expect variation with placement, load and power limits. Some forward and
solver studies ran alongside validation. The circle timing ran separately.

## Circle search

| Execution | Fixed observation search | Complete challenge |
|---|---:|---:|
| Optimised CPU | 966 ms | 1,946 ms |
| Individual CUDA | 851 ms | 2,111 ms |
| OpenMP, four candidate workers | 276 ms | 1,189 ms |
| Batched CUDA, capacity 25 | 44 ms | 982 ms |

[Warm medians](../benchmarks/results/inversion/challenge.csv) use
[five searches and three challenges](../benchmarks/results/inversion/challenge-times.csv)
after one warm-up each. Search includes loading the observation. A complete
challenge also simulates the observation, scores the result, writes files
and renders plots and HTML. Both timers exclude interpreter startup.
Batching sped up search by 21.7× and the complete run by 1.98×.

All methods reproduced the [50 ranks](../benchmarks/results/inversion/challenge-ranks.csv)
with objective differences below $3\times10^{-14}$. One cache hit left 49
distinct models, 147 candidate shots and 50 solves including background.
The best objective was 0.40706659245. Two extra refinements increased
intersection over union from 0.800 to 0.958 at 98 solves.

```bash
python -m benchmarks.inversion.challenge_batch
```

Use `--quick` for one repetition at the default budget. The full experiment
checks all expanded searches against individual CPU predictions.

## Reproduction

Experiments write under `runs/benchmarks` or to standard output. Plots
are generated alongside the data. The [forward comparison](../benchmarks/results/forward/comparison.csv)
times complete model-to-traces calls, including material preparation and
transfers. It reports seven warm samples separately from construction and
first use. [Array errors](../benchmarks/results/forward/comparison-errors.csv)
use serial C++ and Devito as independent references. Omit `--group all`
to run the CPU cases alone. Use a fresh output directory for each run.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE MPLBACKEND=Agg
mkdir -p runs/benchmarks
python -m benchmarks.forward --group all
python -m benchmarks.inversion.verify_derivatives > runs/benchmarks/derivatives.csv
python -m benchmarks.inversion.adjoint_storage --cuda > runs/benchmarks/storage.csv
python -m benchmarks.inversion.field_reconstruction
python -m benchmarks.inversion.change_reconstruction --accelerated openmp cuda
python -m benchmarks.diffusion > runs/benchmarks/diffusion.csv
python -m benchmarks.diffusion --precision > runs/benchmarks/precision.csv
```

* [Taylor tests](../benchmarks/results/inversion/derivatives.csv) check
  quadratic decay and the rounding floor. In the 65², 192-step FP64 case,
  [checkpointing](../benchmarks/results/inversion/adjoint-storage.csv)
  reduced history from 6.56 MB to 0.61 MB at the cost of a forward replay.
* [Field histories](../benchmarks/results/inversion/field-history.csv)
  and [paired fits](../benchmarks/results/inversion/change-study.csv)
  compare model errors with held-out trace errors. In the noisy two-feature
  example, reducing smoothness from $10^{-11}$ to $10^{-14}$ at 18 CG
  updates increased relative speed error from 0.20 to 0.57.
* [Smoothing timings](../benchmarks/results/inversion/diffusion.csv)
  include the entire solve. The [precision check](../benchmarks/results/inversion/diffusion-precision.csv)
  shows why the explicit residual matters. At FP32 tolerance $10^{-8}$,
  the recursive residual passed while the recomputed one failed.

## Monitoring and MPI

```bash
python -m benchmarks.monitoring.acquisition
python -m benchmarks.monitoring.resolution
python -m benchmarks.monitoring.detection
mpiexec -n 8 python -m benchmarks.monitoring.rare_events
python -m benchmarks.mpi.scaling build/mpi/native/wavesleuth_mpi_bench --hybrid
python -m benchmarks.mpi.analyse
```

[Source selection](../benchmarks/results/monitoring/acquisition-summary.csv)
compares equal shot budgets. [Resolution probes](../benchmarks/results/monitoring/resolution.csv)
measure spatial averaging. The detection run generates [nominal](../benchmarks/results/monitoring/unchanged.csv)
and [displaced](../benchmarks/results/monitoring/displaced.csv) calibration
scores and evaluates the [nominal](../benchmarks/results/monitoring/operating.csv)
and [dual](../benchmarks/results/monitoring/robustness.csv) detection rules.

The [rare-event study](../benchmarks/results/monitoring/rare-events.csv)
tests the nominal scan alone. With 19,999 calibration pairs at a 0.1%
threshold, 20 of 20,000 unchanged repeats triggered alarms. Increasing
source depth uncertainty from 2.2 to 3.3 cm raised this to 88 of 4,000.
The CLI uses both calibrations at 5%. Use `--limit 1000` for a pilot.
Rerunning with the same output path and batch size reuses compatible chunks.

[Single-node MPI trials](../benchmarks/results/mpi/scaling.csv) at `7b265d0`
used MPICH placement. At eight ranks, full-history shot gradients sped up
4.04× over one rank. Independent trials reached 4.13× with cyclic scheduling
and 2.33× with blocks. Use `--unbound` in place of `--hybrid` on launchers
without MPICH binding flags. Multi-node scaling remains unmeasured.
