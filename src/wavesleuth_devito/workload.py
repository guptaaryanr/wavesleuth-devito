"""Submit independent circle grids to a native search session."""

from __future__ import annotations

import numpy as np

from .backends.native import CIRCLE_STRATEGIES, require_native_forward
from .exceptions import ValidationError, WaveSleuthError
from .scoring import window_trace_data


def check_workload(backend, workload, batch_size, memory_mib, threads):
    if workload is None:
        if (batch_size, memory_mib, threads) != (25, 256, 4):
            raise ValidationError("Specify a workload with batch, memory or worker options.")
        return
    if workload not in CIRCLE_STRATEGIES:
        raise ValidationError(f"Unknown workload {workload!r}.")
    if backend != CIRCLE_STRATEGIES[workload]:
        raise ValidationError(f"Workload {workload} requires backend {CIRCLE_STRATEGIES[workload]}.")
    if any(not isinstance(v, int) or v < 1 for v in (batch_size, memory_mib, threads)):
        raise ValidationError("Batch size, workspace MiB and thread count must be positive integers.")
    if not hasattr(require_native_forward(backend).Forward32, "circles"):
        raise WaveSleuthError("Rebuild wavesleuth_native with circle workload support.")


class CircleWorkload:
    """Keep targets and the native cache fixed across all dependent levels."""

    def __init__(self, engine, observed, background, speed, time, time_min, time_max,
                 *, strategy, memory_mib, max_candidates, **options):
        cfg = engine.config
        shape = cfg.trace_shape
        public = shape[1:] if shape[0] == 1 else shape
        if observed.shape != public:
            raise ValidationError(f"Observed traces must have shape {public}.")
        samples = window_trace_data(np.arange(cfg.nt)[:, None], time, time_min=time_min,
                                    time_max=time_max).ravel()
        if np.any(np.diff(samples) != 1):
            raise ValidationError("Native scoring requires a contiguous time window.")
        if max_candidates is not None:
            options["max_candidates"] = int(max_candidates)
        try:
            self.session = engine.solver.circle_session(
                np.ascontiguousarray(observed).reshape(shape),
                None if background is None else np.ascontiguousarray(background).reshape(shape),
                speed, begin=int(samples[0]), end=int(samples[-1]) + 1, strategy=strategy,
                memory_bytes=memory_mib * 1024**2, **options,
            )
        except (ValueError, TypeError, OverflowError, RuntimeError) as exc:
            raise ValidationError(f"Cannot initialise circle workload. {exc}") from exc
        self.stats = dict(strategy=strategy, memory_mib=memory_mib, batch_size=options["batch_size"],
                          threads=options["threads"], submissions=0)
        self._scores = iter(())

    def submit(self, xs, zs, radii, velocities, metric):
        try:
            result = self.session.grid(xs, zs, radii, velocities, metric)
        except (ValueError, TypeError, OverflowError, RuntimeError) as exc:
            raise ValidationError(f"Cannot evaluate circle population. {exc}") from exc
        for key, value in result["stats"].items():
            if key in {"workers", "capacity", "workspace_bytes", "setup_h2d"}:
                self.stats[key] = max(self.stats.get(key, 0), value)
            else:
                self.stats[key] = self.stats.get(key, 0) + value
        self.stats["submissions"] += 1
        self._scores = zip(result[metric], result["penalties"], result["mismatch"])
        return result["ranking"]

    def next_score(self):
        return next(self._scores)
