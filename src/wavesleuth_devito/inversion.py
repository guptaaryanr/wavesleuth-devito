"""Joint and staged grid searches for circular and elliptical anomalies."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .backends import DEFAULT_BACKEND
from .blind import is_blind_public_world
from .exceptions import UnsupportedWorldError, ValidationError
from .geometry import candidate_axes, grid_extent
from .io import (
    backend_from_run,
    load_run_npz,
    observed_traces,
    save_json,
    world_from_run,
)
from .metadata import base_metadata
from .scoring import (
    center_error,
    probability_map_from_mismatch_map,
    score_reconstruction,
    trace_mismatch,
)
from .simulation import ForwardTraceEngine
from .uncertainty import candidate_probabilities
from .workload import CircleWorkload, check_workload
from .world import (
    anomaly_kind,
    background_velocity_model_from_world,
    circle_parameters,
    ellipse_parameters,
    velocity_model_from_world,
    world_with_circle_candidate,
    world_with_ellipse_candidate,
)

SUPPORTED_SEARCH_STRATEGIES = ("auto", "joint", "staged")
SUPPORTED_PARAMETER_PRIORS = ("none", "reference")


def select_best_candidate(candidate_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the candidate with the smallest objective mismatch."""
    if not candidate_records:
        raise ValidationError("No candidate records were provided.")
    return min(candidate_records, key=lambda record: float(record["mismatch"]))


def _candidate_grid_around(
    world: dict[str, Any],
    *,
    grid_size: int,
    margin: float,
    center_x: float,
    center_z: float,
    span_x: float,
    span_z: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    extent_x, extent_z = grid_extent(world)
    half_x = max(float(span_x) / 2.0, 1.0e-6)
    half_z = max(float(span_z) / 2.0, 1.0e-6)
    lo_x = max(float(margin), float(center_x) - half_x)
    hi_x = min(float(extent_x) - float(margin), float(center_x) + half_x)
    lo_z = max(float(margin), float(center_z) - half_z)
    hi_z = min(float(extent_z) - float(margin), float(center_z) + half_z)
    if hi_x <= lo_x:
        hi_x = lo_x + 1.0e-6
    if hi_z <= lo_z:
        hi_z = lo_z + 1.0e-6
    return (
        np.linspace(lo_x, hi_x, grid_size, dtype=np.float32),
        np.linspace(lo_z, hi_z, grid_size, dtype=np.float32),
        float(margin),
    )


def _as_positive_values(values: Sequence[float], *, label: str) -> list[float]:
    cleaned = sorted({round(float(v), 10) for v in values})
    if not cleaned:
        raise ValidationError(f"{label} cannot be empty.")
    if any(v <= 0.0 for v in cleaned):
        raise ValidationError(f"{label} values must be positive.")
    return [float(v) for v in cleaned]


def default_radius_values(base_radius: float) -> list[float]:
    """Return a tiny radius search axis around a reference radius."""
    base = float(base_radius)
    return [0.75 * base, base, 1.25 * base]


def default_velocity_values(background_velocity: float, base_velocity: float) -> list[float]:
    """Return a tiny anomaly-velocity search axis around a reference contrast."""
    bg = float(background_velocity)
    base = float(base_velocity)
    contrast = base - bg
    if abs(contrast) < 1.0e-8:
        return [max(0.1, base * 0.9), base, base * 1.1]
    values = [bg + 0.70 * contrast, base, bg + 1.30 * contrast]
    return [max(0.05, float(v)) for v in values]


def _velocities(values, search_velocity, background, reference):
    if values is None:
        values = default_velocity_values(background, reference) if search_velocity else [reference]
    return _as_positive_values(values, label="anomaly_velocity_values")


def _nearest_true_summary(candidates: list[dict[str, Any]], true_params: dict[str, float], true_velocity: float) -> dict[str, Any]:
    if not candidates:
        return {}
    ranked = sorted(candidates, key=lambda c: float(c["mismatch"]))

    def distance(c: dict[str, Any]) -> float:
        cdist = center_error(
            (true_params["center_x"], true_params["center_z"]),
            (float(c["center_x"]), float(c["center_z"])),
        )
        if "radius" in true_params:
            cdist += abs(c["radius"] - true_params["radius"])
        else:
            cdist += abs(c["radius_x"] - true_params["radius_x"])
            cdist += abs(c["radius_z"] - true_params["radius_z"])
            cdist += abs((c["angle_degrees"] - true_params["angle_degrees"] + 90.0) % 180.0 - 90.0) / 180.0
        return cdist + 0.05 * abs(c["anomaly_velocity"] - true_velocity)

    nearest = min(candidates, key=distance)
    rank = 1 + next(i for i, c in enumerate(ranked) if c is nearest)
    return {
        "candidate": nearest,
        "rank_by_mismatch": int(rank),
        "distance_to_true_candidate": float(distance(nearest)),
        "center_distance_to_true": center_error(
            (true_params["center_x"], true_params["center_z"]),
            (float(nearest["center_x"]), float(nearest["center_z"])),
        ),
    }


def _unique_top_centers(records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """Return the best unique center records by mismatch."""
    seen: set[tuple[float, float]] = set()
    selected: list[dict[str, Any]] = []
    for record in sorted(records, key=lambda c: float(c["mismatch"])):
        key = (round(float(record["center_x"]), 8), round(float(record["center_z"]), 8))
        if key in seen:
            continue
        seen.add(key)
        selected.append(record)
        if len(selected) >= int(top_k):
            break
    return selected


def _level_summary(
    *,
    level: int,
    stage: str,
    xs: Sequence[float] | np.ndarray,
    zs: Sequence[float] | np.ndarray,
    axes: dict[str, Sequence[float]],
    margin: float,
    records_by_cell: list[list[dict[str, Any] | None]],
    level_records: list[dict[str, Any]],
    notes: list[str] | None = None,
) -> dict[str, Any]:
    mismatch_map = [
        [None if record is None else float(record["mismatch"]) for record in row]
        for row in records_by_cell
    ]
    try:
        _prob, uncertainty_summary = probability_map_from_mismatch_map(mismatch_map)
    except ValidationError:
        uncertainty_summary = {}
    return {
        "level": int(level),
        "stage": stage,
        "grid_size_x": int(len(xs)),
        "grid_size_z": int(len(zs)),
        "xs": [float(v) for v in xs],
        "zs": [float(v) for v in zs],
        **{_AXIS_NAMES[name]: list(axis) for name, axis in axes.items()},
        "margin": float(margin),
        "mismatch_map": mismatch_map,
        "best_parameter_map": records_by_cell,
        "best_candidate": select_best_candidate(level_records) if level_records else None,
        "uncertainty_summary": uncertainty_summary,
        "evaluated_records_this_level": int(len(level_records)),
        "notes": notes or [],
    }


def _background(
    engine: ForwardTraceEngine, world: dict[str, Any], mode: str, observed: np.ndarray,
) -> np.ndarray | None:
    if mode == "raw":
        return None
    traces = engine.run(background_velocity_model_from_world(world)).receiver_traces
    if traces.shape != observed.shape:
        raise ValidationError(
            f"Background traces shape {traces.shape} does not match observed shape {observed.shape}. "
            "Check shot_mode and source geometry."
        )
    return traces


# Preserve the on-disk names of the parameter axes.
_AXIS_NAMES = {"radius": "radii", "radius_x": "radius_x_values", "radius_z": "radius_z_values",
               "angle_degrees": "angle_values", "anomaly_velocity": "anomaly_velocities"}


class _GridSearch:
    """One survey, trace cache and candidate budget shared by all search levels."""

    def __init__(self, world, run, *, backend, quiet, shot_mode, mismatch_mode, metric,
                 time_min, time_max, normalize_traces, max_candidates, candidate_grid_size, refine_levels):
        if candidate_grid_size < 2:
            raise ValidationError("candidate_grid_size must be at least 2.")
        if max_candidates is not None and max_candidates < 1:
            raise ValidationError("max_candidates must be positive when supplied.")
        if refine_levels < 0:
            raise ValidationError("refine_levels must be non-negative.")
        mode = mismatch_mode.lower()
        if mode not in {"raw", "differential"}:
            raise ValidationError("mismatch_mode must be 'raw' or 'differential'.")

        self.world = world
        self.circle = anomaly_kind(world) == "circle"
        self.grid_size = candidate_grid_size
        self.refine_levels = int(refine_levels)
        self.limit = None if max_candidates is None else int(max_candidates)
        self.quiet = quiet
        self.records: list[dict[str, Any]] = []
        self.levels: list[dict[str, Any]] = []
        self.cache: dict[tuple[float, ...], np.ndarray] = {}
        self.batch: CircleWorkload | None = None
        self.prior: dict[str, tuple[float, float]] = {}
        self.stopped = False

        self.observed, used_mode = observed_traces(run, shot_mode)
        self.time = np.asarray(run["time"], dtype=np.float32)
        self.objective = dict(mismatch_mode=mode, metric=metric.lower(), time_min=time_min, time_max=time_max,
                              normalize_traces=bool(normalize_traces), shot_mode=used_mode,
                              background_subtracted=mode == "differential")
        self.engine = ForwardTraceEngine(world, shot_mode=used_mode, save_wavefield=False, quiet=quiet, backend=backend)
        self.background = _background(self.engine, world, mode, self.observed)
        self.target = self.observed if self.background is None else self.observed - self.background

    def _score(self, params, metric):
        if self.batch is not None:
            return self.batch.next_score()

        # A repeated model can be scored with a different metric in a later stage.
        key = tuple(round(v, 8) for v in params.values())
        if key not in self.cache:
            build = world_with_circle_candidate if self.circle else world_with_ellipse_candidate
            speed = velocity_model_from_world(build(self.world, **params))
            traces = self.engine.run(speed).receiver_traces
            if traces.shape != self.observed.shape:
                raise ValidationError(f"Candidate traces shape {traces.shape} does not match observed shape {self.observed.shape}.")
            self.cache[key] = traces if self.background is None else traces - self.background

        data = trace_mismatch(self.target, self.cache[key], metric=metric, time=self.time,
                              time_min=self.objective["time_min"], time_max=self.objective["time_max"],
                              normalize_traces=self.objective["normalize_traces"])
        penalty = 0.0
        for name, (reference, weight) in self.prior.items():
            if weight:
                scale = max(abs(reference), 1.0e-12)
                penalty += weight * ((params[name] - reference) / scale) ** 2
        return data, penalty, float(data) + penalty

    def evaluate(self, grid, axes, *, level, stage, metric, note, center_rank=None):
        xs, zs, margin = grid
        cells = [[None for _ in xs] for _ in zs]
        start = len(self.records)
        ranking = None
        if self.batch is not None:
            ranking = self.batch.submit(xs, zs, axes["radius"], axes["anomaly_velocity"], metric)

        # Match the native grid traversal exactly, including stable ties and partial levels.
        for (iz, z), (ix, x), *values in product(enumerate(zs), enumerate(xs), *axes.values()):
            if self.limit is not None and len(self.records) >= self.limit:
                self.stopped = True
                break
            params = dict(center_x=float(x), center_z=float(z))
            params.update(zip(axes, values))
            data, penalty, mismatch = self._score(params, metric)
            record = dict(level=level, stage=stage, index_x=ix, index_z=iz, **params,
                          metric=metric, data_mismatch=float(data), mismatch=float(mismatch))
            if self.circle:
                record["prior_penalty"] = float(penalty)
            else:
                record["kind"] = "ellipse"
            if center_rank is not None:
                record["center_rank"] = center_rank
            self.records.append(record)
            if cells[iz][ix] is None or mismatch < cells[iz][ix]["mismatch"]:
                cells[iz][ix] = record
            if not self.quiet:
                model = " ".join(f"{name}={value:.4g}" for name, value in params.items())
                print(f"{stage} candidate {len(self.records)}/{self.limit or '?'}: {model} metric={metric} mismatch={mismatch:.6g}")

        records = self.records[start:]
        summary = _level_summary(
            level=level, stage=stage, xs=xs, zs=zs, margin=margin, records_by_cell=cells,
            axes=axes, level_records=records, notes=[note],
        )
        if ranking is not None and len(ranking):
            summary["best_candidate"] = records[int(ranking[0])]
        self.levels.append(summary)
        return records

    def joint(self, axes, margin):
        grid = candidate_axes(self.world, self.grid_size, margin=margin)
        for level in range(self.refine_levels + 1):
            stage = "joint" if self.circle else ("ellipse-refine" if level else "ellipse")
            self.evaluate(grid, axes, level=level, stage=stage, metric=self.objective["metric"],
                          note="Joint grid search over the selected axes.")
            if self.stopped or level == self.refine_levels:
                break
            best = self.levels[-1]["best_candidate"]
            xs, zs, _ = grid
            grid = _candidate_grid_around(
                self.world, grid_size=self.grid_size, margin=margin,
                center_x=best["center_x"], center_z=best["center_z"],
                span_x=abs(float(xs[1] - xs[0])), span_z=abs(float(zs[1] - zs[0])),
            )

    def result(self, run_path, run, out_path, axes, search, true_params, *, preferred=None):
        best = select_best_candidate(preferred or self.records)
        hidden = is_blind_public_world(self.world)
        nearest, truth = {}, None
        if not hidden:
            medium = self.world["medium"]
            velocity = float(medium.get("anomaly_velocity", medium["background_velocity"]))
            nearest = _nearest_true_summary(self.records, true_params, velocity)
            truth = dict(true_params, anomaly_velocity=velocity)

        final = self.levels[-1]
        unique = self.batch.stats["unique"] if self.batch is not None else len(self.cache)
        background = int(self.background is not None)
        parameters = {_AXIS_NAMES[k]: v for k, v in axes.items()}
        grid = dict(grid_size=self.grid_size, xs=final["xs"], zs=final["zs"], margin=final["margin"],
                    evaluated_candidates=len(self.records), unique_forward_candidates=unique,
                    forward_runs=unique + background, background_forward_runs=background,
                    refine_levels=self.refine_levels, **parameters)
        result = {
            **base_metadata(),
            "backend": getattr(self.engine, "backend", "unknown"),
            "observation_backend": backend_from_run(run),
            "method": "grid-search" if self.circle else "ellipse-grid-search",
            "run_path": str(run_path),
            "world_name": self.world.get("name", "unknown"),
            "world": self.world,
            "objective": self.objective,
            "search": {**search, **parameters},
            "true_center": truth,
            "answer_hidden": hidden,
            "candidate_grid": grid,
            "search_levels": self.levels,
            "mismatch_map": final["mismatch_map"],
            "candidates": self.records,
            "best_candidate": best,
            "best_mismatch": best["mismatch"],
            "nearest_true_candidate": nearest,
            "uncertainty": candidate_probabilities({"candidates": self.records}),
            "notes": ["The mismatch map shows the final search level."],
        }
        if self.circle:
            grid["possible_candidates_per_joint_level"] = self.grid_size**2 * len(axes["radius"]) * len(axes["anomaly_velocity"])
        else:
            result["target_kind"] = "ellipse"
        if self.batch is not None:
            result["workload"] = self.batch.stats
        result["score"] = score_reconstruction(self.world, result)
        if out_path is not None:
            save_json(result, out_path)
        return result


def _staged_search(search, axes, margin, radius, velocity, top_k, final_k):
    """Refine centres first, then parameters at fixed centres, then the best full models."""
    grid = candidate_axes(search.world, search.grid_size, margin=margin)
    xs, zs, _ = grid
    dx, dz = abs(float(xs[1] - xs[0])), abs(float(zs[1] - zs[0]))
    divisions = search.grid_size - 1
    fixed = dict(radius=[radius], anomaly_velocity=[velocity])
    pool = search.evaluate(grid, fixed, level=0, stage="coarse-center", metric=search.objective["center_metric"],
                           note="Center-only pass with nominal radius and velocity.")
    span_x, span_z = dx, dz
    for level in range(1, search.refine_levels + 1):
        if search.stopped:
            break
        parents = _unique_top_centers(pool, top_k)
        for rank, parent in enumerate(parents, 1):
            grid = _candidate_grid_around(search.world, grid_size=search.grid_size, margin=margin,
                                          center_x=parent["center_x"], center_z=parent["center_z"],
                                          span_x=span_x, span_z=span_z)
            pool.extend(search.evaluate(
                grid, fixed, level=level, stage="topk-center-refine", metric=search.objective["center_metric"],
                center_rank=rank, note=f"Local center refinement around parent rank {rank}.",
            ))
            if search.stopped:
                break
        span_x /= divisions
        span_z /= divisions

    preferred = []
    for rank, parent in enumerate(_unique_top_centers(pool, top_k), 1):
        if search.stopped:
            break
        grid = ([parent["center_x"]], [parent["center_z"]], margin)
        preferred.extend(search.evaluate(
            grid, axes, level=100, stage="topk-parameter", metric=search.objective["metric"],
            center_rank=rank, note=f"Radius/velocity search at refined center rank {rank}.",
        ))

    if search.refine_levels and final_k:
        for rank, parent in enumerate(sorted(preferred, key=lambda c: c["mismatch"])[:final_k], 1):
            if search.stopped:
                break
            grid = _candidate_grid_around(
                search.world, grid_size=search.grid_size, margin=margin,
                center_x=parent["center_x"], center_z=parent["center_z"],
                span_x=max(span_x, dx / divisions), span_z=max(span_z, dz / divisions),
            )
            fixed = dict(radius=[parent["radius"]], anomaly_velocity=[parent["anomaly_velocity"]])
            preferred.extend(search.evaluate(
                grid, fixed, level=200, stage="final-center-refine", metric=search.objective["final_metric"],
                center_rank=rank, note="Final local center refinement at fixed radius and velocity.",
            ))
    return preferred


def grid_search_circle(
    run_path: str | Path,
    *,
    out_path: str | Path | None = None,
    candidate_grid_size: int = 5,
    radius: float | None = None,
    anomaly_velocity: float | None = None,
    radius_values: Sequence[float] | None = None,
    anomaly_velocity_values: Sequence[float] | None = None,
    search_radius: bool = False,
    search_velocity: bool = False,
    max_candidates: int | None = None,
    quiet: bool = False,
    backend: str = DEFAULT_BACKEND,
    workload: str | None = None,
    batch_size: int = 25,
    memory_mib: int = 256,
    threads: int = 4,
    mismatch_mode: str = "differential",
    metric: str = "l2",
    time_min: float | None = None,
    time_max: float | None = None,
    normalize_traces: bool = False,
    refine_levels: int = 0,
    shot_mode: str | None = None,
    search_strategy: str = "auto",
    top_k_refine: int = 5,
    final_refine_top_k: int = 1,
    center_metric: str | None = None,
    final_metric: str | None = None,
    parameter_prior: str = "none",
    radius_prior_weight: float = 0.0,
    velocity_prior_weight: float = 0.0,
) -> dict[str, Any]:
    """Run a grid-search inversion for a circular anomaly.

    Joint search evaluates every combination. Staged search screens centers,
    evaluates radius and speed at the best centers, then optionally refines location.
    """
    check_workload(backend, workload, batch_size, memory_mib, threads)
    run = load_run_npz(run_path)
    world = world_from_run(run)
    if anomaly_kind(world) != "circle":
        raise UnsupportedWorldError("The grid-search inversion currently supports circle worlds only.")

    true_params = circle_parameters(world)
    if true_params is None:
        raise UnsupportedWorldError("The observed run does not contain circle metadata.")

    reference_radius = float(radius if radius is not None else true_params["radius"])
    reference_velocity = float(
        anomaly_velocity
        if anomaly_velocity is not None
        else world["medium"].get("anomaly_velocity", world["medium"]["background_velocity"])
    )
    background_velocity = float(world["medium"]["background_velocity"])

    if radius_values is None:
        radius_values_used = default_radius_values(reference_radius) if search_radius else [reference_radius]
    else:
        radius_values_used = radius_values
    radii = _as_positive_values(radius_values_used, label="radius_values")
    velocities = _velocities(anomaly_velocity_values, search_velocity, background_velocity, reference_velocity)

    if top_k_refine < 1:
        raise ValidationError("top_k_refine must be at least 1.")
    if final_refine_top_k < 0:
        raise ValidationError("final_refine_top_k must be non-negative.")
    metric = metric.lower()
    center_metric = (center_metric or metric).lower()
    final_metric = (final_metric or metric).lower()
    search_strategy = search_strategy.lower()
    if search_strategy not in SUPPORTED_SEARCH_STRATEGIES:
        raise ValidationError(f"search_strategy must be one of {SUPPORTED_SEARCH_STRATEGIES}.")
    parameter_prior = parameter_prior.lower()
    if parameter_prior not in SUPPORTED_PARAMETER_PRIORS:
        raise ValidationError("parameter_prior must be 'none' or 'reference'.")
    if radius_prior_weight < 0.0 or velocity_prior_weight < 0.0:
        raise ValidationError("parameter prior weights must be non-negative.")

    axis_searching = len(radii) > 1 or len(velocities) > 1
    if search_strategy == "auto":
        used_strategy = "staged" if axis_searching else "joint"
    else:
        used_strategy = search_strategy

    search = _GridSearch(
        world, run, backend=backend, quiet=quiet, shot_mode=shot_mode, mismatch_mode=mismatch_mode,
        metric=metric, time_min=time_min, time_max=time_max, normalize_traces=normalize_traces,
        max_candidates=max_candidates, candidate_grid_size=candidate_grid_size, refine_levels=refine_levels,
    )
    axes = dict(radius=radii, anomaly_velocity=velocities)
    margin = max(max(radii) * 1.10, 0.10 * min(grid_extent(world)))
    if parameter_prior == "reference":
        search.prior = {
            "radius": (reference_radius, float(radius_prior_weight)),
            "anomaly_velocity": (reference_velocity, float(velocity_prior_weight)),
        }
    search.objective.update(
        center_metric=center_metric, final_metric=final_metric, parameter_prior=parameter_prior,
        radius_prior_weight=float(radius_prior_weight), velocity_prior_weight=float(velocity_prior_weight),
        mismatch_includes_prior_penalty=any(weight > 0 for _, weight in search.prior.values()),
    )
    if workload is not None:
        search.batch = CircleWorkload(
            search.engine, search.observed, search.background, background_velocity, search.time, time_min, time_max,
            strategy=workload, batch_size=batch_size, memory_mib=memory_mib, threads=threads,
            normalize=normalize_traces, max_candidates=max_candidates,
            reference_radius=reference_radius, reference_velocity=reference_velocity,
            radius_weight=radius_prior_weight if search.prior else 0.,
            velocity_weight=velocity_prior_weight if search.prior else 0.,
        )
    preferred = None
    if used_strategy == "joint":
        search.joint(axes, margin)
    else:
        preferred = _staged_search(search, axes, margin, reference_radius, reference_velocity,
                                   int(top_k_refine), int(final_refine_top_k))
    settings = dict(
        search_strategy=used_strategy, requested_search_strategy=search_strategy,
        search_radius=bool(search_radius or radius_values is not None),
        search_velocity=bool(search_velocity or anomaly_velocity_values is not None),
        top_k_refine=int(top_k_refine), final_refine_top_k=int(final_refine_top_k),
        staged_axis_search=axis_searching and used_strategy == "staged",
    )
    return search.result(run_path, run, out_path, axes, settings, true_params, preferred=preferred)


def default_axis_values(base_axis: float) -> list[float]:
    """Return a tiny ellipse-axis search axis around a reference semi-axis."""
    base = float(base_axis)
    return [0.85 * base, base, 1.15 * base]


def default_angle_values(base_angle_degrees: float) -> list[float]:
    """Return a tiny angle search axis around a reference ellipse orientation."""
    base = float(base_angle_degrees)
    return [base - 20.0, base, base + 20.0]


def grid_search_ellipse(
    run_path: str | Path,
    *,
    out_path: str | Path | None = None,
    candidate_grid_size: int = 5,
    radius_x: float | None = None,
    radius_z: float | None = None,
    angle_degrees: float | None = None,
    anomaly_velocity: float | None = None,
    radius_x_values: Sequence[float] | None = None,
    radius_z_values: Sequence[float] | None = None,
    angle_values: Sequence[float] | None = None,
    anomaly_velocity_values: Sequence[float] | None = None,
    search_axes: bool = False,
    search_angle: bool = False,
    search_velocity: bool = False,
    max_candidates: int | None = None,
    quiet: bool = False,
    backend: str = DEFAULT_BACKEND,
    mismatch_mode: str = "differential",
    metric: str = "l2",
    time_min: float | None = None,
    time_max: float | None = None,
    normalize_traces: bool = False,
    refine_levels: int = 0,
    shot_mode: str | None = None,
) -> dict[str, Any]:
    """Grid-search inversion for an elliptical anomaly.

    By default only the center varies. The semi-axes, angle and velocity
    come from metadata unless their respective searches are enabled.
    """
    run = load_run_npz(run_path)
    world = world_from_run(run)
    if anomaly_kind(world) != "ellipse":
        raise UnsupportedWorldError("ellipse-grid-search currently supports ellipse worlds only.")

    true_params = ellipse_parameters(world)
    if true_params is None:
        raise UnsupportedWorldError("The observed run does not contain ellipse metadata.")

    reference_radius_x = float(radius_x if radius_x is not None else true_params["radius_x"])
    reference_radius_z = float(radius_z if radius_z is not None else true_params["radius_z"])
    reference_angle = float(angle_degrees if angle_degrees is not None else true_params["angle_degrees"])
    reference_velocity = float(
        anomaly_velocity
        if anomaly_velocity is not None
        else world["medium"].get("anomaly_velocity", world["medium"]["background_velocity"])
    )
    background_velocity = float(world["medium"]["background_velocity"])

    rx_values = radius_x_values
    rz_values = radius_z_values
    if rx_values is None:
        rx_values = default_axis_values(reference_radius_x) if search_axes else [reference_radius_x]
    if rz_values is None:
        rz_values = default_axis_values(reference_radius_z) if search_axes else [reference_radius_z]
    if angle_values is None:
        angles = default_angle_values(reference_angle) if search_angle else [reference_angle]
    else:
        angles = sorted({round(float(v), 10) for v in angle_values})
        if not angles:
            raise ValidationError("angle_values cannot be empty.")
    rx_values = _as_positive_values(rx_values, label="radius_x_values")
    rz_values = _as_positive_values(rz_values, label="radius_z_values")
    velocities = _velocities(anomaly_velocity_values, search_velocity, background_velocity, reference_velocity)
    axes = dict(radius_x=rx_values, radius_z=rz_values, angle_degrees=angles, anomaly_velocity=velocities)
    margin = max(max(rx_values + rz_values) * 1.15, 0.10 * min(grid_extent(world)))
    search = _GridSearch(
        world, run, backend=backend, quiet=quiet, shot_mode=shot_mode, mismatch_mode=mismatch_mode,
        metric=metric, time_min=time_min, time_max=time_max, normalize_traces=normalize_traces,
        max_candidates=max_candidates, candidate_grid_size=candidate_grid_size, refine_levels=refine_levels,
    )
    search.joint(axes, margin)
    settings = dict(
        search_strategy="ellipse-grid",
        search_axes=bool(search_axes or radius_x_values is not None or radius_z_values is not None),
        search_angle=bool(search_angle or angle_values is not None),
        search_velocity=bool(search_velocity or anomaly_velocity_values is not None),
    )
    return search.result(run_path, run, out_path, axes, settings, true_params)
