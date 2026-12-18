"""Time complete single-device operations before choosing the distribution axis."""

import argparse
import csv
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
from wavesleuth_native import Forward64

from wavesleuth_devito.monitoring.detection import Scanner
from wavesleuth_devito.monitoring.environment import Epoch, background, survey
from wavesleuth_devito.monitoring.imaging import Imager
from wavesleuth_devito.monitoring.observations import Recorder, repeat_settings
from wavesleuth_devito.monitoring.resolution import resolution


def sample(backend, repeats, reference):
    def time_call(name, function, cfg, *, storage=""):
        times = []
        for i in range(repeats+1):
            start = perf_counter()
            value = function()
            if i:
                times.append(1000*(perf_counter()-start))
        workspace = history = extra = iterations = 0
        if name == "gradient":
            stats = value["stats"]
            workspace, history = stats["workspace_bytes"], stats["history_bytes"]
            extra = stats["recomputed_steps"]
            result = value["gradient"]
        elif name == "image":
            if value.status != "converged":
                raise RuntimeError(value.status)
            result, iterations = value.delta_mass, value.iterations
        elif name == "resolution":
            result, iterations = value.kernel, value.iterations
        elif name == "templates":
            result = value.signatures
        elif name == "record":
            result = value.monitor
        elif name == "scan":
            result = np.array([value.score])
        else:
            result = value
        base = reference.setdefault((name, cfg.shape), result)
        error = np.linalg.norm(result-base)/np.linalg.norm(base)
        if not np.isfinite(error) or error > 1.e-5:
            raise RuntimeError(f"{name} relative error {error}")
        return dict(backend=backend, operation=name, storage=storage, nx=cfg.shape[0], nz=cfg.shape[1],
                    nt=cfg.nt, shots=len(cfg.sources), repetitions=repeats, median_ms=np.median(times),
                    min_ms=min(times), max_ms=max(times), reverse_bytes=workspace, history_bytes=history,
                    recomputed=extra, iterations=iterations, relative_error=error)

    event = Epoch(1, "plume", .08)
    for cfg in (survey(), survey(True), replace(survey(True), shape=(193, 161), dt=.05, nt=521, sponge_width=28)):
        solver = Forward64(**asdict(cfg), execution=backend)
        mass = background(cfg)**-2
        data = solver.predict_mass((background(cfg)+event.change(cfg))**-2)
        yield time_call("forward", lambda: solver.predict_mass(mass), cfg)
        for mode in (("full", "checkpoint") if backend == "native" else ("full",)):
            yield time_call("gradient", lambda: solver.loss_gradient(mass, data, storage=mode), cfg, storage=mode)

    camera = Recorder(backend=backend)
    change = event.change(camera.config)

    def observe():
        rng = np.random.default_rng(2026)
        return camera.measure(change, repeat_settings(rng), rng)

    yield time_call("record", observe, camera.config)
    # Fix the external record when comparing the two imaging paths.
    rng = np.random.default_rng(2026)
    pair = Recorder().measure(change, repeat_settings(rng), rng)
    imager = Imager(backend)
    cfg = imager.config
    yield time_call("image", lambda: imager.reconstruct(pair), cfg)
    yield time_call("resolution", lambda: resolution(
        imager.wave, imager.mass, imager.active.astype(float), active=imager.active,
        smoothness=.2, magnitude=.02), cfg)
    yield time_call("templates", lambda: Scanner(imager, 2.), cfg)
    scanner = Scanner(imager, 2.)
    yield time_call("scan", lambda: scanner.scan(pair, "project"), cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/benchmarks/mpi/profile.csv"))
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one timed repetition.")
    baseline = {}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", newline="") as stream:
        writer = None
        for path in (["native", "cuda"] if args.cuda else ["native"]):
            for row in sample(path, args.repeats, baseline):
                if writer is None:
                    writer = csv.DictWriter(stream, row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
