# Working with surveys

Use the [first reconstruction](../README.md#first-reconstruction) for the
commands below. Run `wavesleuth-devito COMMAND --help` for options.
The package version and [artifact schema](../src/wavesleuth_devito/metadata.py)
are independent. Check saved files with `wavesleuth-devito validate --strict PATH`
from the directory that generated them.

## Geometry and acquisition

[World JSON](../src/wavesleuth_devito/world.py) defines the grid, medium,
sources, receivers and time sampling. `generate-world` and `simulate` create
custom observations. For an existing run, `invert` reads the embedded world
and traces. Select the prediction backend independently.

* Circle and rotated ellipse searches evaluate a grid of centres, then
  refine around the best point. Unknown circle radius or speed activates
  staged search by default. It screens centres first and fits the other
  parameters at the best few. A joint grid tests every combination.
* `mask-cell-easy` greedily adds blocks. Normalising each channel would
  suppress the amplitude contrasts used to choose cells.
* The default mismatch divides squared residual energy by observed
  energy plus a small floor. Differential mode subtracts the same
  background prediction from both signals first. Correlation measures
  direction instead of amplitude.

`runs/*_recon.json` holds search settings, candidates, the winner and scores.
The last mismatch map covers one level. The winner can come from another.
Centre weights use the best mismatch per unique centre and describe search
ambiguity, without a calibrated probability of being correct. Physical
scores compare against known truth. The challenge score also charges for
forward solves, sources and receivers.

```bash
wavesleuth-devito challenge ellipse-easy --backend native --blind --quiet --out-dir runs/blind
wavesleuth-devito score-challenge runs/blind
wavesleuth-devito validate --strict runs/blind
wavesleuth-devito active-demo --backend native --rounds 2 --quiet --out-dir runs/active
```

**For a blind challenge, share only `shareable_public_files` in
`challenge_manifest.json`.** The public model contains the background and
may include known shape hints. Keep the secret world, scoring output and
summaries private. Active runs include the answer. `active_summary.json`
records the source choices and per-round scores.

For independent circle trials, pair `--backend optimized` with
`--workload serial`, `openmp` with `candidates`, `shots`, `spatial` or `hybrid`,
and `cuda` with `batched`. `--threads` controls the CPU team.
`--batch-size` and `--memory-mib` limit population storage. The workload
counters distinguish evaluations, cache hits, unique models and shots.
`candidate_grid.forward_runs` includes the background solve.

## Continuous fields

Load NPZ files with `numpy.load(path, allow_pickle=False)`. Grids are
`(x, z)` with contiguous z. `receiver_traces` has axes `(shot, time, receiver)`.
A single gather usually omits the shot axis. Simultaneous sources share
one gather. Saved wavefields describe the last gather.

```bash
wavesleuth-devito invert-field runs/circle/runs/circle-easy_obs.npz \
  --out runs/field.npz --fixed-border 10 --storage checkpoint
wavesleuth-devito validate --strict runs/field.npz
```

[Field inversion](../src/wavesleuth_devito/field.py) starts at the background
speed and updates squared slowness (`mass`) by bounded gradient descent with
backtracking. Inspect `velocity`, `active`, `loss` and `stop`. A falling
receiver loss alone cannot establish that the recovered speed is accurate.
Limited angles and a poor starting speed can give ambiguous fits.

## Changes between surveys

Use identical geometry, sampling and source settings. This pair differs
only in the speed inside a circle.

```bash
mkdir -p runs/change
python - <<'PY'
from wavesleuth_devito.simulation import simulate_world
from wavesleuth_devito.world import make_default_world

world = make_default_world("circle", acquisition="ring")
world["grid"].update(nx=29, nz=29)
world["simulation"].update(dt=.005, nt=176, source_frequency=7.5,
                           boundary="sponge", sponge_width=4, sponge_strength=12.)
for name, speed in [("base", 1.5), ("monitor", 1.56)]:
    world["medium"]["anomaly_velocity"] = speed
    simulate_world(world, out_path=f"runs/change/{name}.npz", backend="native",
                   save_wavefield=False, quiet=True)
PY
wavesleuth-devito invert-change runs/change/base.npz runs/change/monitor.npz \
  --smoothness 1e-11 --magnitude 1e-10 --fixed-border 6 --iterations 18 \
  --out runs/change/fit.npz
wavesleuth-devito validate --strict runs/change/fit.npz
```

[Change inversion](../src/wavesleuth_devito/change.py) fits `delta_data`
(monitor minus baseline) with a linearised prediction. `delta_mass` is
signed. A faster region gives a negative increment. Check that
`background_speed**-2 + delta_mass` is positive before converting to
speed. Inspect `status` and `true_residual` even if validation passes.
The penalties depend on grid spacing and signal scale.

## Crosswell monitoring

```bash
cal=benchmarks/results/monitoring
wavesleuth-devito monitor-demo --calibration "$cal" --out-dir runs/crosswell
wavesleuth-devito monitor runs/crosswell/day-05.npz --calibration "$cal" --out runs/crosswell/replay.json
wavesleuth-devito validate --strict runs/crosswell/day-05.npz runs/crosswell/replay.json
```

`history.png` compares the prescribed and estimated changes over seven visits.
Only the evaluation uses truth. The [fixed survey](../src/wavesleuth_devito/monitoring/environment.py)
uses metres and milliseconds. Input NPZ members `baseline` and `monitor`
are floating arrays of shape `(4, 261, 13)` in shot, time and receiver order.
`observed` is a Boolean mask of usable pairs with the same shape.
Optional `pilot` has shape `(4, 2)` with delays in 0.1 ms samples and
fractional gain per source.

The [detector](../src/wavesleuth_devito/monitoring/detection.py) scans for a
local speed decrease after removing gain and clock effects. It ranks the
maximum against two sets of independent unchanged repeats. The upper-tail
rank is `(1 + count(null >= score)) / (1 + count(null))`. Both ranks must
be at most 0.05 for a detection. Limited coverage, silent shots, borderline
ranks or sensitivity to positioning can give `inconclusive`. Only detections
report a location. The diagnostic image uses positive values for speed loss
in m/s. It cannot identify fluids or establish leakage.

The supplied `unchanged.csv` and `displaced.csv` calibrate this synthetic
experiment only. Changing the survey, instrument errors or scan requires
fresh calibration and independent evaluation. The [measurements](performance.md)
show how strongly false alarms depend on source placement.
