"""Blind decisions, null ranks, calibrated scans and crosswell artefacts."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from wavesleuth_devito.cli import main
from wavesleuth_devito.exceptions import ValidationError
from wavesleuth_devito.monitoring.detection import Detector, Scan, Scanner, rank_probability
from wavesleuth_devito.monitoring.environment import history, survey
from wavesleuth_devito.monitoring.imaging import Imager, prepare
from wavesleuth_devito.monitoring.observations import Instrument, Pair, Recorder, load_pair, save_pair
from wavesleuth_devito.monitoring.workflow import read_scores


def simple_pair():
    b = np.ones(survey().trace_shape)
    return Pair(b, b, np.ones_like(b, dtype=bool), None)


def test_rank_is_exact_under_permutation_and_conservative_with_ties():
    sample = np.arange(100.)
    p = [rank_probability(np.delete(sample, i), x) for i, x in enumerate(sample)]
    assert np.count_nonzero(np.asarray(p) <= .05) == 5
    assert rank_probability(np.ones(42), 1.) == 1.
    for bad in ([], [[1., 2.]], [1., np.nan]):
        with pytest.raises(ValidationError):
            rank_probability(bad, 1.)


class FixedScanner:
    config = survey()

    def __init__(self, score):
        self.score = score

    def scan(self, pair, method):
        return Scan(self.score, (24., 18.))


def test_upper_rank_rule_with_two_null_populations():
    scanner = FixedScanner(99.)
    a = np.arange(99.)
    detector = Detector(scanner, "project", a)
    a[:] = 1000.  # calibration must be frozen
    pair = simple_pair()
    assert detector.decide(pair).outcome == "detected"
    scanner.score = 94.
    assert detector.decide(pair).p_value == .06
    assert detector.decide(pair).outcome == "inconclusive"
    scanner.score = 50.
    assert detector.decide(pair).outcome == "no detection"
    scanner.score = 120.
    detector = Detector(scanner, "project", np.arange(99.), stress_scores=np.arange(99.)+100)
    result = detector.decide(pair)
    assert result.nominal_p == .01 and result.p_value == .8
    assert result.outcome == "inconclusive" and result.location is None
    with pytest.raises(ValidationError):
        Detector(scanner, "project", np.arange(18.))


def test_insufficient_usable_windows_and_silent_reference_abstain():
    detector = Detector(FixedScanner(99.), "project", np.arange(99.))
    pair = simple_pair()
    valid = pair.observed.copy()
    valid[:, ::5] = False
    assert valid.mean() > .7
    for item in (replace(pair, observed=valid), replace(pair, baseline=np.zeros_like(pair.baseline))):
        result = detector.decide(item)
        assert result.outcome == "inconclusive" and result.p_value is None
    assert Detector(FixedScanner(99.), "joint", np.arange(99.)).decide(pair).score is None


@pytest.mark.native
def test_scan_agrees_with_explicit_projection_and_ignores_common_scale(native):
    recorder = Recorder()
    pair = recorder.measure(history()[5].change(recorder.config), Instrument(delay=.1, gain=.02, loss=.15),
                            np.random.default_rng(49))
    scanner = Scanner(Imager(), 2.)
    scan = scanner.scan(pair, "project")
    t = prepare(pair, "project")
    rows = t.modes[:, t.observed]

    def project(x):
        return x-rows.T @ np.linalg.lstsq(rows.T, x, rcond=None)[0]

    templates = project(scanner.signatures[:, t.observed.ravel()].T)
    scores = project(t.data[t.observed]) @ templates/np.linalg.norm(templates, axis=0)/t.scale
    assert scan.score == pytest.approx(max(scores), rel=1.e-10)
    assert scan.location == scanner.locations[int(np.argmax(scores))]
    scaled = replace(pair, baseline=5*pair.baseline, monitor=5*pair.monitor, pilot=None)
    assert scanner.scan(scaled, "project").score == pytest.approx(scan.score, rel=1.e-10)


@pytest.mark.native
def test_monitor_cli_replay_and_schema(native, tmp_path):
    recorder = Recorder()
    pair = recorder.measure(history()[4].change(recorder.config), Instrument(delay=.1), np.random.default_rng(55))
    record = tmp_path/"pair.npz"
    save_pair(record, pair)
    with np.load(record) as data:
        assert set(data.files) == {"baseline", "monitor", "observed", "pilot"}
        # Even a contaminated archive must not be able to steer the estimate through truth.
        contaminated = tmp_path/"hidden.npz"
        np.savez(contaminated, **data, truth=np.zeros((3, 3)), label="unchanged",
                 velocity_model=np.full(recorder.speed.shape, 1200.))
    np.testing.assert_array_equal(load_pair(contaminated).baseline, pair.baseline)
    out = tmp_path/"result.json"
    args = ["--out", str(out), "--calibration", str(tmp_path)]
    assert main(["monitor", str(record), *args]) == 2
    for name in ("unchanged", "displaced"):
        (tmp_path/f"{name}.csv").write_text("repeat,score\n"+"".join(f"{i},{i/1000.}\n" for i in range(39)))
    assert main(["monitor", str(record), *args]) == 0
    assert main(["validate", "--strict", str(out), str(record)]) == 0
    earlier = json.loads(out.read_text())
    assert earlier["decision"]["outcome"] == "detected"
    assert main(["monitor", str(contaminated), *args]) == 0
    repeat = json.loads(out.read_text())
    assert repeat["decision"] == earlier["decision"] and repeat["image"] == earlier["image"]
    repeat["decision"]["p_value"] = .7
    out.write_text(json.dumps(repeat))
    assert main(["validate", "--strict", str(out)]) == 2
    save_pair(record, replace(pair, observed=np.zeros_like(pair.observed)))
    assert main(["monitor", str(record), *args]) == 0
    assert main(["validate", "--strict", str(out)]) == 0
    assert json.loads(out.read_text())["image"] is None
    assert main(["monitor", str(record), "--out", str(record), "--calibration", str(tmp_path)]) == 2


def test_calibration_rejects_duplicate_rows(tmp_path):
    p = tmp_path/"repeats.csv"
    p.write_text("repeat,score\n0,1\n0,5\n")
    with pytest.raises(ValidationError):
        read_scores(p)


@pytest.mark.native
def test_monitoring_sequence_with_published_calibration(native, tmp_path):
    calibration = Path(__file__).resolve().parents[1]/"benchmarks"/"results"/"monitoring"
    assert main(["monitor-demo", "--out-dir", str(tmp_path), "--calibration", str(calibration)]) == 0
    reports = [json.loads(path.read_text()) for path in sorted(tmp_path.glob("day-*.json"))]
    assert [row["decision"]["outcome"] for row in reports] == [
        "no detection", "no detection", "inconclusive", "detected", "detected", "detected", "inconclusive",
    ]
    assert reports[2]["decision"]["nominal_p"] <= .05 < reports[2]["decision"]["p_value"]
    assert reports[-1]["decision"]["p_value"] is None and reports[-1]["image"] is None
    assert (tmp_path/"history.png").stat().st_size > 0
    # A missing pilot changes the diagnostic fit but cannot steer the scan.
    record = tmp_path/"no-pilot.npz"
    save_pair(record, replace(load_pair(tmp_path/"day-05.npz"), pilot=None))
    out = tmp_path/"no-pilot.json"
    assert main(["monitor", str(record), "--out", str(out), "--calibration", str(calibration)]) == 0
    replay = json.loads(out.read_text())
    assert replay["decision"] == reports[3]["decision"]
    assert replay["image"]["treatment"] == "project"
