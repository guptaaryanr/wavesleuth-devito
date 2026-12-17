# WaveSleuth-Devito

WaveSleuth estimates the shape of a velocity anomaly or reconstructs
a spatially varying speed field from synthetic acoustic receiver traces.
A C++20 engine solves the 2D
constant-density wave equation with second- or fourth-order spatial
differences, explicit time stepping, bilinear sources and receivers,
and optional sponge damping. It runs in serial, with SIMD and OpenMP,
or on CUDA. Devito supplies an independent symbolic implementation.

Python defines surveys and ranks trial models by waveform misfit.
Searches cover circles, rotated ellipses and greedy cell masks. Circle
searches can evaluate entire populations and reduce objectives in native
code. Blind challenges separate observations from answers. Active sensing
adds sources using the current reconstruction.

For [continuous fields](docs/inversion.md#continuous-field-reconstruction),
`invert-field` updates squared slowness at each allowed grid point.
The native solver computes derivatives without forming the Jacobian.
Its [discrete adjoint](docs/numerics.md#derivatives-with-respect-to-squared-slowness)
is checked against [independent small matrices](docs/verification.md#discrete-jacobian-and-gradient).

With [two surveys of the same region](docs/inversion.md#recover-a-change-between-surveys),
`invert-change` fits a signed change in squared slowness. It combines
the tangent and adjoint with a spatial penalty and solves the resulting
system by conjugate gradients. The [solver checks](docs/verification.md#conditioning-of-a-measured-change)
show how an accurate solve can still miss part of the change.

## What the experiments show

All seven named problems produced the same winning geometry or mask
with serial C++ and Devito. On the joint radius and velocity problem,
a coarse search recovered only 0.011 intersection over union (IoU).
Staged refinement reached 0.895 on the same observations. The
[verification results](docs/verification.md) also cover convergence,
energy, reflection and arrival time independently of solver agreement.

In a noise-free field experiment, four surrounding shots reduced speed
RMSE from 0.04119 to 0.00529 in 16 updates. Limited angles gave a
similar reduction in receiver loss but left 4.6 times the speed error.
The [recovered fields and held-out traces](docs/inversion.md#how-well-do-the-recovered-fields-predict-new-observations)
show what the original measurements missed.

In a [noisy two-feature experiment](docs/inversion.md#comparing-change-reconstructions),
18 linearised CG steps left a relative speed error of 0.204 with
surrounding sensors and 0.582 at limited angles. The comparison includes
circle search, nonlinear descent, preconditioning and the cost in wave solves.

| Timed work | Result on the test laptop |
|---|---|
| CUDA stencil kernels, 2048² grid, 48 FP32 updates | 19.41 ms of device time in the recorded forward study |
| Default circle search, 50 trials | 902 ms optimised serial, 263 ms with four CPU workers, 54 ms batched CUDA |
| Complete circle challenge including acquisition, files, figures and HTML | 1.80 s serial, 1.17 s with four workers, 1.01 s batched CUDA |

The search and challenge rows are fresh medians with identical rankings.
Batched CUDA sped up search by **16.8×** and the complete run by **1.77×**.
The [measurement protocols and data](docs/performance.md) identify the
hardware, source revisions, timing boundaries and variability.

## Monitor a changing reservoir

Can a clock error look like a change in the rock? In a
[synthetic crosswell survey](docs/inversion.md#monitoring-a-storage-interval-between-two-wells),
10 µs of delay produced a peak absolute speed error of 5.97 m/s.
Fitting timing and gain per shot reduced it to 0.17 m/s, but also removed much
of the signal from a broad change. The [calibration study](docs/verification.md#calibrating-change-detection)
measures how often the detector raises a false alarm, misses a
change or returns an inconclusive result.

From the repository root with the [native extension](docs/build.md#native-python-openmp-and-cuda)
and Devito installed, run seven repeat surveys and replay day 5
from its saved measurements.

```bash
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
wavesleuth-devito monitor-demo --acquisition devito --backend native \
  --calibration benchmarks/results/monitoring --out-dir runs/crosswell
wavesleuth-devito monitor runs/crosswell/day-05.npz \
  --calibration benchmarks/results/monitoring --out runs/crosswell/replay.json
wavesleuth-devito validate --strict runs/crosswell/day-05.npz runs/crosswell/replay.json
```

Open `runs/crosswell/history.png` to compare the
[prescribed changes and recovered images](benchmarks/results/monitoring/history.png).
Omit `--acquisition devito` for native simulation throughout.
The supplied calibration applies only to this synthetic experiment.

## Try a reconstruction

From a checkout with Python 3.12 and a C compiler for Devito, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c benchmarks/constraints.txt -e '.[devito]'
wavesleuth-devito challenge circle-easy --out-dir runs/circle --quiet
```

Open `runs/circle/reports/report.html`. Expect a centre near (0.546, 0.500)
and IoU 0.800. The default backend is Devito. The [build guide](docs/build.md)
also covers standalone C++ without Python, the optional Python extension
and accelerated execution.

* [Quickstart](examples/quickstart.md) and [saved files](docs/schema.md)
* [Architecture](docs/architecture.md) and [discrete equations](docs/numerics.md)
* [Inversion, scoring and uncertainty](docs/inversion.md)
