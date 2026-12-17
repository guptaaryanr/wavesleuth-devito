# From traces to a reconstruction

Use the [build guide](../docs/build.md) to install the Python package
and choose a solver. These commands run from the project root. They use
Devito by default. Choose fresh output directories because rerunning a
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
