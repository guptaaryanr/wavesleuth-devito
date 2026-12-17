"""Apply fixed crosswell calibration to recorded pairs or a synthetic sequence."""

from __future__ import annotations

import csv
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from ..exceptions import ValidationError, WaveSleuthError
from ..io import save_json
from ..metadata import base_metadata
from .detection import Detector
from .environment import history
from .imaging import Imager
from .observations import Instrument, NOMINAL_NOISE, Pair, Recorder, load_pair, repeat_settings, save_pair


def read_scores(path: Path) -> np.ndarray:
    """One empirical score per independently measured, known-unchanged pair."""
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["repeat", "score"]:
            raise ValidationError(f"Expected repeat,score in {path}.")
        rows = list(reader)
    if any(int(r["repeat"]) != i or None in r or not r["score"] for i, r in enumerate(rows)):
        raise ValidationError("Expected one score for each consecutive repeat starting at zero.")
    return np.array([float(r["score"]) for r in rows])


class Monitor:
    """The only observation input to an estimate is a recorded pair."""

    def __init__(self, calibration: Path, backend: str, threads: int):
        self.imager = Imager(backend, threads)
        self.backend = backend
        nominal = read_scores(calibration/"unchanged.csv")
        stress = read_scores(calibration/"displaced.csv")
        self.detector = Detector.crosswell(self.imager, nominal, stress_scores=stress)
        self.calibration = {name: dict(count=len(a), sha256=sha256(a.astype("<f8").tobytes()).hexdigest())
                            for name, a in (("unchanged", nominal), ("displaced", stress))}

    def assess(self, pair: Pair):
        decision = self.detector.decide(pair)
        report = dict(**base_metadata(), method="monitor", backend=self.backend,
                      decision=asdict(decision), calibration=self.calibration,
                      coverage=float(pair.observed.mean()), image=None)
        if decision.score is None:
            return report
        method = "joint" if pair.pilot is not None else "project"
        fit = self.imager.reconstruct(pair, method)
        if fit.status != "converged":
            raise WaveSleuthError(f"Monitoring solve returned {fit.status}.")
        # A diagnostic estimate alone never triggers a detection.
        loss = -1000*fit.delta_speed
        loss[~self.imager.active] = 0.
        report["image"] = dict(treatment=method, iterations=fit.iterations, relative_residual=fit.relative_residual,
                               offsets=fit.offsets.tolist(), speed_loss_m_s=loss.tolist())
        return report


def monitor_file(record: Path, out: Path, calibration: Path, backend: str, threads: int):
    if out.suffix != ".json" or (out.exists() and record.exists() and out.samefile(record)):
        raise ValidationError("Use a separate JSON output for the monitor estimate.")
    try:
        pair = load_pair(record)
        monitor = Monitor(calibration, backend, threads)
        report = monitor.assess(pair)
        save_json(report, out)
        return report["decision"]
    except (OSError, KeyError, ValueError, TypeError, EOFError, BadZipFile) as exc:
        raise ValidationError(f"Cannot process monitoring inputs. {exc}") from exc


def run_history(out: Path, calibration: Path, backend: str, threads: int, acquisition: str, seed: int):
    """Share one actual noisy baseline. Estimate from reloaded records before scoring."""
    from .plot import render_history

    if seed < 0:
        raise ValidationError("Supply a nonnegative monitoring seed.")
    try:
        pipeline = Monitor(calibration, backend, threads)
        recorder = Recorder(backend=acquisition)
        visits = history()[1:]
        root, *streams = np.random.SeedSequence(seed).spawn(1+len(visits))
        reference = recorder.reference(np.random.default_rng(root), NOMINAL_NOISE)
        out.mkdir(parents=True, exist_ok=True)
        rows, images = [], []
        for epoch, stream in zip(visits, streams, strict=True):
            rng = np.random.default_rng(stream)
            instrument = repeat_settings(rng)
            if epoch.day == 1:
                instrument = Instrument(noise=NOMINAL_NOISE)
            elif epoch.day == 2:
                instrument = Instrument(delay=.1, gain=.02, noise=NOMINAL_NOISE)
            elif epoch.day == 12:
                instrument = replace(instrument, loss=.65, pilot=False)
            pair = recorder.measure(epoch.change(recorder.config), instrument, rng, reference=reference)
            path = out/f"day-{epoch.day:02d}.npz"
            save_pair(path, pair)
            observed = load_pair(path)
            report = pipeline.assess(observed)
            save_json(report, path.with_suffix(".json"))
            # Compare the unconstrained diagnostic with the corrected image.
            raw = corrected = None
            if report["image"] is not None:
                fit = pipeline.imager.reconstruct(observed, "raw")
                if fit.status != "converged":
                    raise WaveSleuthError("Uncorrected diagnostic failed to converge.")
                raw = -1000*fit.delta_speed
                corrected = np.asarray(report["image"]["speed_loss_m_s"])

            # Truth is introduced here for the evaluation panel only.
            truth = -1000*epoch.change(pipeline.imager.config)
            active = pipeline.imager.active
            decision = report["decision"]
            p = decision["p_value"]
            row = dict(day=epoch.day, target=epoch.kind, nominal_peak_m_s=1000*epoch.amplitude,
                       delay_samples=instrument.delay, gain=instrument.gain, coverage=report["coverage"],
                       outcome=decision["outcome"], reason=decision["reason"],
                       nominal_p=decision["nominal_p"], p_value=p,
                       adjusted_p=None if p is None else min(1., p*len(visits)),
                       raw_rmse_m_s=None, corrected_rmse_m_s=None)
            if corrected is not None:
                for name, a in (("raw", raw), ("corrected", corrected)):
                    row[name+"_rmse_m_s"] = float(np.sqrt(np.mean((a[active]-truth[active])**2)))
            rows.append(row)
            images.append((truth, raw, corrected))
        with (out/"history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        render_history(out/"history.png", rows, images)
        return dict(out_dir=str(out), acquisition=acquisition, backend=backend, seed=seed, visits=rows)
    except (OSError, KeyError, ValueError, TypeError, EOFError, BadZipFile) as exc:
        raise ValidationError(f"Cannot run the crosswell study. {exc}") from exc
