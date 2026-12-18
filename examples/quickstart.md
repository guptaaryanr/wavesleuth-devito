# From traces to a reconstruction

Use the [single-process CPU setup](../README.md#first-reconstruction-on-a-cpu)
for a C++ reconstruction. For the commands below install the optional
[Devito runtime](../docs/build.md#python-and-optional-runtimes).
They run from the project root and use Devito by default.
Choose fresh output directories because rerunning a
challenge replaces its generated files.

```bash
wavesleuth-devito challenge circle-easy --out-dir runs/circle --quiet
wavesleuth-devito validate --strict runs/circle
wavesleuth-devito report runs/circle/runs/circle-easy_recon.json --out runs/circle/standalone.html
```

Compare the traces, mismatch map and recovered model in
`runs/circle/reports/report.html`. The third command regenerates a
standalone report from the stored reconstruction. The first grid
explores the domain. A second grid samples near the best centre.
[Scoring](../docs/inversion.md) explains why lower trace mismatch need
not imply more accurate material parameters.

With the OpenMP or CUDA extension on `PYTHONPATH`, reproduce the same
search by evaluating whole levels at a time. Use the line for your device.

```bash
OMP_NUM_THREADS=4 wavesleuth-devito challenge circle-easy --backend openmp \
  --workload candidates --threads 4 --out-dir runs/cpu --quiet
wavesleuth-devito challenge circle-easy --backend cuda --workload batched \
  --batch-size 25 --out-dir runs/gpu --quiet
```

With the [native extension](../docs/build.md#native-python-openmp-and-cuda),
reuse the first observation to estimate a speed at each of the inner
32 × 32 grid points. This fit starts from a constant speed and uses
no information about the circle's centre or radius.

```bash
wavesleuth-devito invert-field runs/circle/runs/circle-easy_obs.npz \
  --out runs/field.npz --fixed-border 10 --storage checkpoint
wavesleuth-devito validate --strict runs/field.npz
python - <<'PY'
import matplotlib.pyplot as plt
import numpy as np

with np.load("runs/field.npz") as result:
    speed = result["velocity"]
    x, z = (np.linspace(0, 1, n) for n in speed.shape)
    plt.pcolormesh(x, z, speed.T, shading="nearest", cmap="RdBu_r", vmin=1.45, vmax=1.55)
    plt.axis("equal")
    plt.colorbar(label="Speed")
    plt.xlabel("x")
    plt.ylabel("z")
    plt.savefig("runs/field.png")
PY
```

Compare `runs/field.png` with the circle in the report. After eight
updates the receiver loss fell about 30% here, but the peak speed
was only 1.55 against a true speed of 2.2. The
[field experiments](../docs/inversion.md#continuous-field-reconstruction)
show why a good fit can still leave large speed errors.

To test a hidden ellipse, retain the secret locally for scoring. Only
share the files named by `shareable_public_files` in the manifest.
The [artifact reference](../docs/schema.md) explains the redactions.

```bash
wavesleuth-devito challenge ellipse-easy --blind --out-dir runs/blind --quiet
wavesleuth-devito score-challenge runs/blind
wavesleuth-devito validate --strict runs/blind
```

Try a two-round survey and inspect `runs/active/reports/active_report.html`.
The standard suite includes the circle, ellipse, staged radius and velocity
search, and mask reconstruction. Open `runs/suite/suite_report.html` to
compare their scores.

```bash
wavesleuth-devito active-demo --rounds 2 --out-dir runs/active --quiet
wavesleuth-devito challenge-suite --out-dir runs/suite --quiet
```

To compare acquisition layouts on a fixed target, use the world saved
by the first challenge. The default presets vary source and receiver
positions. The comparison records solve counts and physical scores in
`runs/surveys/runs/acquisition_comparison.json`.

```bash
wavesleuth-devito compare-acquisition runs/circle/worlds/circle-easy.json --out-dir runs/surveys --quiet
wavesleuth-devito leaderboard runs/suite
wavesleuth-devito suite-report --challenge-paths runs/circle --active-paths runs/active --out runs/comparison.html
```
