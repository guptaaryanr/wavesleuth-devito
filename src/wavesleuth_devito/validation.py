"""Environment diagnostics and validation of saved experiments."""

from __future__ import annotations

import importlib.util
import json
import math
import platform
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .backends import ForwardConfig, backend_capabilities
from .blind import sha256_file
from .change import baseline_mass, validate_change_controls
from .field import MAX_LINE_TRIALS, check_survey, mass_bounds, validate_field_execution, validate_field_limits
from .io import backend_from_run, load_json, load_run_npz, world_from_run
from .metadata import ARTIFACT_SCHEMA_VERSION, PROJECT_NAME, __version__, base_metadata
from .world import anomaly_kind, validate_world, velocity_model_from_world


def _status(ok: bool, *, kind: str, path: str | None = None, errors: list[str] | None = None, warnings: list[str] | None = None, **extra: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ok": bool(ok),
        "kind": kind,
        "path": path,
        "errors": list(errors or []),
        "warnings": list(warnings or []),
    }
    result.update(extra)
    return result


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def doctor_report(*, try_devito: bool = False) -> dict[str, Any]:
    """Return a compact environment report for diagnosing solver availability."""
    required = ["numpy", "matplotlib"]
    optional = ["pytest", "devito"]
    modules = {name: _module_available(name) for name in required + optional}
    devito_import: dict[str, Any] | None = None
    if try_devito:
        try:
            import devito  # type: ignore

            devito_import = {"ok": True, "version": getattr(devito, "__version__", "unknown")}
        except Exception as exc:  # pragma: no cover - environment-specific
            devito_import = {"ok": False, "error": str(exc)}
    return {
        **base_metadata(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "package": {"name": PROJECT_NAME, "version": __version__},
        "modules": modules,
        "backends": backend_capabilities(),
        "devito_import": devito_import,
        "notes": [
            "Devito is the default. Check forward_compiled for native builds and available for CUDA devices.",
            "The --try-devito option checks the import. Use self-test --try-devito for a tiny simulation.",
        ],
    }


def _resolve_reference(base: Path, raw: Any) -> Path | None:
    if raw is None:
        return None
    p = Path(str(raw))
    candidates = [p]
    if not p.is_absolute():
        candidates.append(base / p)
        candidates.append(base / p.name)
        candidates.append(base.parent / p)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def validate_world_file(path: str | Path) -> dict[str, Any]:
    """Validate a world JSON file."""
    p = Path(path)
    errors: list[str] = []
    warnings: list[str] = []
    extra: dict[str, Any] = {}
    try:
        world = load_json(p)
        validate_world(world)
        model = velocity_model_from_world(world)
        extra = {
            "name": world.get("name"),
            "world_kind": anomaly_kind(world),
            "grid_shape": list(model.shape),
            "velocity_min": float(np.min(model)),
            "velocity_max": float(np.max(model)),
        }
    except Exception as exc:
        errors.append(str(exc))
    return _status(not errors, kind="world", path=str(p), errors=errors, warnings=warnings, **extra)


def validate_run_file(path: str | Path) -> dict[str, Any]:
    """Validate a simulation `.npz` run file."""
    p = Path(path)
    errors: list[str] = []
    warnings: list[str] = []
    extra: dict[str, Any] = {}
    try:
        run = load_run_npz(p)
        traces = np.asarray(run["receiver_traces"])
        if traces.ndim not in (2, 3):
            errors.append(f"receiver_traces must be 2D or 3D, got shape {traces.shape}")
        time = np.asarray(run["time"])
        if time.ndim != 1:
            errors.append(f"time must be 1D, got shape {time.shape}")
        world = world_from_run(run)
        model = np.asarray(run["velocity_model"])
        expected = (int(world["grid"]["nx"]), int(world["grid"]["nz"]))
        if model.size and model.shape != expected:
            errors.append(f"velocity_model shape {model.shape} does not match world grid {expected}")
        layout = {2: "time_receiver", 3: "shot_time_receiver"}.get(traces.ndim, "unknown")
        n_shots = traces.shape[0] if traces.ndim == 3 else 1
        nt, n_receivers = traces.shape[-2:] if traces.ndim in (2, 3) else (None, None)
        if time.ndim == 1 and nt != time.size:
            errors.append("Trace length differs from time axis")
        extra = {
            "world_name": world.get("name"),
            "backend": backend_from_run(run),
            "world_kind": anomaly_kind(world),
            "trace_shape": list(traces.shape),
            "trace_layout": layout,
            "n_shots": n_shots,
            "nt": nt,
            "n_receivers": n_receivers,
            "time_samples": int(time.shape[0]) if time.ndim == 1 else None,
        }
    except Exception as exc:
        errors.append(str(exc))
    return _status(not errors, kind="run", path=str(p), errors=errors, warnings=warnings, **extra)


def _validate_field(path: Path, data: np.lib.npyio.NpzFile, *, strict: bool) -> dict[str, Any]:
    """Check an invert-field archive without needing the native extension."""
    errors = []
    if data["method"].item() != "invert-field":
        errors.append("unknown field inversion method")
    cfg = ForwardConfig(**json.loads(data["survey_json"].item()))
    initial, mass, active = data["initial_mass"], data["mass"], data["active"]
    velocity = data["velocity"]
    loss, steps = data["loss"], data["steps"]
    predicted, observed = data["predicted"], data["observed"]
    backend = data["backend"].item()
    iterations, max_step, trials = (data[key].item() for key in ("iterations", "max_step", "trials"))
    validate_field_limits(iterations, max_step)
    if strict:
        if data["project"].item() != PROJECT_NAME or data["schema_version"].item() != ARTIFACT_SCHEMA_VERSION:
            errors.append("incompatible field schema")
        if not data["version"].item() or not data["created_utc"].item():
            errors.append("missing field provenance")
        if cfg.save_wavefield is not False:
            errors.append("field reconstruction requires a trace-only survey")
        validate_field_execution(cfg, backend, data["threads"].item(), data["storage"].item(),
                                 data["interval"].item(), data["memory_bytes"].item())
        if any(field.dtype != np.float64 for field in (initial, mass, velocity, predicted, loss, steps)):
            errors.append("expected FP64 model, prediction and history")
    lower, upper = mass_bounds(cfg, float(data["min_speed"]), float(data["max_speed"]))
    if any(x.shape != tuple(cfg.shape) for x in (initial, mass, active, velocity)):
        errors.append("field shape differs from grid")
    elif active.dtype != bool or not active.any():
        errors.append("invalid active mask")
    else:
        for m in (initial, mass):
            if not np.all((lower <= m) & (m <= upper)):
                errors.append("squared slowness outside speed bounds")
        if not np.array_equal(initial[~active], mass[~active]):
            errors.append("a fixed cell changed")
        if not np.all(mass > 0) or not np.allclose(velocity * np.sqrt(mass), 1, rtol=1e-12, atol=0):
            errors.append("velocity disagrees with squared slowness")
    stop = data["stop"].item()
    if stop not in {"iteration_limit", "stationary", "line_search"} or (
            (stop == "iteration_limit") != (steps.size == iterations)):
        errors.append("invalid field termination status")
    max_trials = MAX_LINE_TRIALS * (steps.size + (stop == "line_search"))
    if (loss.ndim != 1 or not loss.size or steps.shape != (loss.size - 1,)
            or not np.isfinite(loss).all() or np.any(loss < 0) or np.any(np.diff(loss) >= 0)
            or not np.all((steps > 0) & (steps <= max_step)) or steps.size > iterations
            or type(trials) is not int or not steps.size <= trials <= max_trials):
        errors.append("invalid loss or step history")
    if predicted.shape != cfg.trace_shape or observed.shape != cfg.trace_shape:
        errors.append("trace shape differs from survey")
    elif observed.dtype.kind not in "iuf" or predicted.dtype.kind not in "iuf":
        errors.append("receiver traces must be real numeric samples")
    elif loss.size and not np.isclose(0.5 * np.sum((predicted - observed)**2), loss[-1], rtol=1e-11, atol=0):
        errors.append("final loss disagrees with receiver residuals")
    return _status(not errors, kind="field", path=str(path), errors=errors, backend=backend,
                   observation_backend=data["observation_backend"].item(), steps=int(steps.size))


def _validate_change(path: Path, data: np.lib.npyio.NpzFile, *, strict: bool) -> dict[str, Any]:
    """Check signed model changes and Krylov stopping evidence without rerunning the survey."""
    errors = []
    cfg = ForwardConfig(**json.loads(data["survey_json"].item()))
    check_survey(cfg)
    speed = data["background_speed"]
    if (speed.ndim or speed.dtype.kind not in "iuf" or not np.isfinite(speed) or speed <= 0
            or cfg.save_wavefield is not False):
        errors.append("invalid linearisation speed or survey")
    else:
        baseline_mass(cfg, speed)
    backend = data["backend"].item()
    validate_field_execution(cfg, backend, data["threads"].item(), data["storage"].item(),
                             data["interval"].item(), data["memory_bytes"].item())
    limit, rtol, atol = (data[k].item() for k in ("max_iterations", "rtol", "atol"))
    validate_change_controls(data["smoothness"].item(), data["magnitude"].item(),
                             data["preconditioner"].item(), limit, rtol, atol)
    active, delta, history = data["active"], data["delta_mass"], data["residuals"]
    if (active.shape != tuple(cfg.shape) or active.dtype != bool or not active.any()
            or delta.shape != active.shape or np.any(delta[~active] != 0)):
        errors.append("invalid change grid or fixed cell")
    observed, predicted = data["delta_data"], data["predicted"]
    if observed.shape != cfg.trace_shape or predicted.shape != cfg.trace_shape:
        errors.append("trace change shape differs from survey")
    for array in (delta, observed, predicted, history):
        if array.dtype != np.float64 or not np.isfinite(array).all():
            errors.append("expected finite FP64 change arrays")
            break
    true, status = data["true_residual"].item(), data["status"].item()
    steps = history.size-1
    if (history.ndim != 1 or not 0 <= steps <= limit or np.any(history < 0)
            or not np.isfinite(true) or true < 0):
        errors.append("invalid normal residual history")
    else:
        target = max(atol, rtol*history[0])
        if (status not in {"converged", "stagnation", "iteration_limit"}
                or (status == "converged") != (true <= target)
                or (status == "iteration_limit" and steps != limit)
                or (not np.any(observed) and history[0] != 0)
                or (steps > 0 and history[0] <= target)
                or (steps == 0 and (status == "stagnation" or np.any(delta)))
                or (not np.any(delta) and (np.any(predicted) or true != history[0]))):
            errors.append("inconsistent change solver termination")
    if strict:
        if data["project"].item() != PROJECT_NAME or data["schema_version"].item() != ARTIFACT_SCHEMA_VERSION:
            errors.append("incompatible change schema")
        if not all(data[k].item() for k in ("version", "created_utc", "baseline_backend", "monitor_backend")):
            errors.append("missing change provenance")
        stats = json.loads(data["stats_json"].item())
        restarts, calls = data["restarts"].item(), data["applications"].item()
        if (type(restarts) is not int or type(calls) is not int or not 0 <= restarts <= max(0, steps-1)
                or calls != (steps+1+restarts if steps else 0)
                or stats["jvp_calls"] != calls+1 or stats["vjp_calls"] != calls+1
                or not all(np.isfinite(stats[k]) and stats[k] >= 0 for k in (
                    "jvp_seconds", "vjp_seconds", "setup_seconds", "apply_seconds",
                    "preconditioner_bytes", "wave_workspace_bytes"))):
            errors.append("invalid change work counters")
    return _status(not errors, kind="change", path=str(path), errors=errors, backend=backend,
                   iterations=steps, status=status)


def validate_reconstruction_file(path: str | Path) -> dict[str, Any]:
    """Validate a reconstruction JSON file at the schema level."""
    p = Path(path)
    errors: list[str] = []
    warnings: list[str] = []
    extra: dict[str, Any] = {}
    try:
        recon = load_json(p)
        if not isinstance(recon.get("best_candidate"), dict):
            errors.append("missing best_candidate dictionary")
        method = recon.get("method")
        if not method:
            warnings.append("missing method field")
        physical = recon.get("physical_score") or recon.get("score")
        if isinstance(physical, dict):
            extra["iou"] = physical.get("iou")
            extra["center_error"] = physical.get("center_error")
        if not isinstance(physical, dict):
            warnings.append("missing physical_score/score dictionary")
        extra.update(
            {
                "method": method,
                "backend": recon.get("backend", "unknown"),
                "observation_backend": recon.get("observation_backend", "unknown"),
                "target_kind": recon.get("target_kind") or (recon.get("best_candidate", {}) or {}).get("kind"),
                "best_candidate_keys": sorted((recon.get("best_candidate", {}) or {}).keys()),
                "forward_runs": (recon.get("candidate_grid", {}) or {}).get("forward_runs"),
            }
        )
    except Exception as exc:
        errors.append(str(exc))
    return _status(not errors, kind="reconstruction", path=str(p), errors=errors, warnings=warnings, **extra)


def validate_challenge_directory(path: str | Path, *, strict: bool = False) -> dict[str, Any]:
    """Validate a challenge output directory or challenge_summary.json file."""
    raw = Path(path)
    base = raw if raw.is_dir() else raw.parent
    summary_path = raw / "challenge_summary.json" if raw.is_dir() else raw
    errors: list[str] = []
    warnings: list[str] = []
    extra: dict[str, Any] = {}
    if not summary_path.exists():
        return _status(False, kind="challenge", path=str(raw), errors=[f"missing challenge summary: {summary_path}"], warnings=[])
    try:
        summary = load_json(summary_path)
        # Older artifacts used "score" for either quality or the budgeted result.
        score = summary.get("score")
        if isinstance(score, dict):
            summary.setdefault("physical_score" if "iou" in score else "challenge_score", score)
        challenge = str(summary.get("challenge", "unknown"))
        blind = bool(summary.get("blind", False))
        extra.update(
            {
                "challenge": challenge,
                "backend": summary.get("backend", "unknown"),
                "observation_backend": summary.get("observation_backend", "unknown"),
                "blind": blind,
                "difficulty": summary.get("difficulty"),
                "physical_iou": summary.get("physical_score", {}).get("iou"),
                "challenge_score": summary.get("challenge_score", {}).get("score"),
            }
        )
        for key in ("run_path", "reconstruction_path", "world_path"):
            ref = _resolve_reference(base, summary.get(key))
            if ref is None or not ref.exists():
                errors.append(f"missing referenced {key}: {summary.get(key)!r}")
        manifest_ref = _resolve_reference(base, summary.get("manifest_path") or base / "challenge_manifest.json")
        if manifest_ref is None or not manifest_ref.exists():
            (errors if strict and blind else warnings).append("missing challenge manifest")
        else:
            manifest = load_json(manifest_ref)
            manifest_version = str(manifest.get("schema_version", ""))
            extra["manifest_schema_version"] = manifest_version
            if strict and manifest_version != ARTIFACT_SCHEMA_VERSION:
                warnings.append(f"Manifest schema {manifest_version!r} differs from {ARTIFACT_SCHEMA_VERSION}")
            if blind:
                secret_ref = _resolve_reference(base, summary.get("secret_world_path") or manifest.get("secret_world_path"))
                expected_hash = manifest.get("secret_world_file_sha256") or manifest.get("secret_world_sha256")
                if secret_ref is not None and secret_ref.exists() and expected_hash:
                    actual = sha256_file(secret_ref)
                    extra["secret_world_file_sha256_matches"] = actual == expected_hash
                    if actual != expected_hash:
                        errors.append("secret world file-byte hash does not match manifest")
                elif strict:
                    errors.append("blind challenge is missing secret hash verification inputs")
        score = summary.get("challenge_score", {})
        if not isinstance(score, dict) or "score" not in score:
            warnings.append("missing challenge_score.score")
        physical = summary.get("physical_score", {})
        if not isinstance(physical, dict) or "iou" not in physical:
            warnings.append("missing physical_score.iou")
    except Exception as exc:
        errors.append(str(exc))
    return _status(not errors, kind="challenge", path=str(raw), errors=errors, warnings=warnings, **extra)


def validate_active_directory(path: str | Path) -> dict[str, Any]:
    """Validate an active-demo output directory or active_summary.json file."""
    raw = Path(path)
    summary_path = raw / "active_summary.json" if raw.is_dir() else raw
    errors: list[str] = []
    warnings: list[str] = []
    extra: dict[str, Any] = {}
    if not summary_path.exists():
        return _status(False, kind="active", path=str(raw), errors=[f"missing active summary: {summary_path}"], warnings=[])
    try:
        summary = load_json(summary_path)
        rounds = summary.get("rounds", [])
        if not isinstance(rounds, list) or not rounds:
            errors.append("active_summary has no rounds")
        extra.update(
            {
                "strategy": summary.get("strategy"),
                "backend": summary.get("backend", "unknown"),
                "observation_backend": summary.get("observation_backend", "unknown"),
                "active_target_kind": summary.get("kind"),
                "round_count": len(rounds) if isinstance(rounds, list) else None,
                "initial_reconstruction_score": summary.get("initial_reconstruction_score"),
                "final_reconstruction_score": summary.get("final_reconstruction_score"),
                "score_delta": summary.get("score_delta"),
            }
        )
        for idx, round_data in enumerate(rounds if isinstance(rounds, list) else []):
            shape = round_data.get("trace_metadata", {}).get("shape", round_data.get("trace_shape"))
            if shape is not None and isinstance(shape, list) and len(shape) != 3:
                warnings.append(f"round {idx + 1} trace_shape is not standardized 3D: {shape}")
    except Exception as exc:
        errors.append(str(exc))
    return _status(not errors, kind="active", path=str(raw), errors=errors, warnings=warnings, **extra)


def _monitor_support(shape: tuple[int, int, int], coverage: float, insufficient: bool) -> bool:
    """Bound complete windows from the raw count without assuming a dropout pattern."""
    shots, nt, receivers = shape
    width = 5
    per_trace = nt - 2 - (width - 1)  # neither outer time sample is written
    per_shot = receivers * per_trace
    total = shots * per_shot
    required = math.ceil(.70 * total)
    samples = shots * receivers * nt
    if insufficient:
        # One hole spoils at most five windows. Either quality threshold can fail.
        lost = min(per_shot - math.ceil(.50 * per_shot), total - required) + 1
        return coverage <= (samples - math.ceil(lost / width)) / samples
    # Even packed contiguously, k windows need k + 4 samples per contributing trace.
    traces = math.ceil(required / per_trace)
    return coverage >= (required + (width - 1) * traces) / samples


def _monitor_ranks(nominal: float, p: float, calibration: dict) -> tuple[float, float]:
    """Recover attainable ranks before comparing the rounded probabilities to cutoffs."""
    def rank(value, label):
        denominator = calibration[label]["count"] + 1
        k = round(value * denominator)
        if not 1 <= k <= denominator or not math.isclose(value, k / denominator, rel_tol=1e-12):
            raise ValueError(f"unattainable {label} calibration rank")
        return k / denominator

    nominal = rank(nominal, "unchanged")
    # Only the maximum is saved. If nominal wins, the smallest displaced
    # rank must fit below it. Otherwise the displaced rank is known.
    minimum = 1 / (calibration["displaced"]["count"] + 1)
    if nominal >= minimum and math.isclose(p, nominal, rel_tol=1e-12):
        return nominal, nominal
    return nominal, rank(p, "displaced")


def _monitor_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _monitor_matrix(values: list, shape: tuple[int, int]) -> np.ndarray:
    # Preserve JSON types so a Boolean mixed into a row cannot become a float.
    array = np.asarray(values, dtype=object)
    if array.shape != shape or not all(_monitor_number(x) for x in array.flat):
        raise ValueError("invalid diagnostic image or offsets")
    return array


def _validate_monitor(path: Path, data: dict, strict: bool) -> dict:
    """Validate a crosswell decision independently of its hidden scenario."""
    from .monitoring.detection import LOCATIONS
    from .monitoring.environment import region, survey
    errors = []
    try:
        cfg = survey()
        coverage = data["coverage"]
        if (data["backend"] not in ("native", "openmp", "cuda")
                or not _monitor_number(coverage) or not 0 <= coverage <= 1):
            raise ValueError("invalid backend or coverage")
        if strict:
            if (data["project"] != PROJECT_NAME or data["schema_version"] != ARTIFACT_SCHEMA_VERSION
                    or not data["created_utc"] or not data["version"]):
                errors.append("invalid monitoring provenance")
            for label in ("unchanged", "displaced"):
                catalog = data["calibration"][label]
                digest = catalog["sha256"]
                if (type(catalog["count"]) is not int or catalog["count"] < 19
                        or len(digest) != 64 or len(bytes.fromhex(digest)) != 32):
                    raise ValueError("invalid calibration identity")
        result = data["decision"]
        if not isinstance(result, dict):
            raise ValueError("expected a monitoring decision object")
        p, nominal = result["p_value"], result["nominal_p"]
        image, point = data["image"], result["location"]
        reason = result["reason"] if strict else None
        if p is None:
            expected = "inconclusive"
            if any(x is not None for x in (image, nominal, result["score"])):
                errors.append("unexpected estimate for unavailable data")
            if strict and reason not in ("insufficient coverage", "silent reference shot"):
                errors.append("invalid reason for an unscored decision")
        else:
            if (not all(_monitor_number(x) for x in (nominal, p, result["score"]))
                    or not 0 < nominal <= 1 or not 0 < p <= 1):
                raise ValueError("invalid empirical rank or score")
            if strict:
                nominal, p = _monitor_ranks(nominal, p, data["calibration"])
            if p < nominal:
                errors.append("conservative probability below nominal rank")
            if p <= .05:
                expected, explanation = "detected", "upper 5% of unchanged repeats"
            elif nominal <= .05:
                expected, explanation = "inconclusive", "depends on instrument repeatability"
            elif p <= .20:
                expected, explanation = "inconclusive", "borderline rank"
            else:
                expected, explanation = "no detection", "consistent with unchanged repeats"
            if strict and reason != explanation:
                errors.append("inconsistent decision reason")
            if not isinstance(image, dict):
                raise ValueError("a scored decision requires a diagnostic image")
            field = _monitor_matrix(image["speed_loss_m_s"], cfg.shape)
            _monitor_matrix(image["offsets"], (len(cfg.sources), 2))
            residual = image["relative_residual"]
            if (image["treatment"] not in ("joint", "project") or np.any(field[~region(cfg)])
                    or not _monitor_number(residual) or not 0 <= residual <= 1e-5
                    or type(image["iterations"]) is not int or not 0 <= image["iterations"] <= 100):
                errors.append("invalid diagnostic image or solve")
        if strict and not _monitor_support(cfg.trace_shape, coverage, reason == "insufficient coverage"):
            errors.append("raw coverage incompatible with usable measurement windows")
        if (result["outcome"] != expected or (point is not None) != (expected == "detected")
                or point is not None and (not isinstance(point, list) or tuple(point) not in LOCATIONS)):
            errors.append("inconsistent decision or location")
    except KeyError as exc:
        errors.append(f"missing monitoring field {exc}")
    except (TypeError, ValueError, OverflowError) as exc:
        errors.append(str(exc))
    return _status(not errors, kind="monitor", path=str(path), errors=errors)


def validate_artifact_path(path: str | Path, *, strict: bool = False) -> dict[str, Any]:
    """Auto-detect and validate a WaveSleuth artifact path."""
    p = Path(path)
    if p.is_dir():
        if (p / "challenge_summary.json").exists():
            return validate_challenge_directory(p, strict=strict)
        if (p / "active_summary.json").exists():
            return validate_active_directory(p)
        return _status(False, kind="directory", path=str(p), errors=["directory is not a recognized challenge or active-demo output"])
    if p.suffix == ".npz":
        try:
            with np.load(p, allow_pickle=False) as data:
                if {"baseline", "monitor", "observed"} <= set(data.files):
                    from .monitoring.observations import load_pair
                    load_pair(p)
                    return _status(True, kind="crosswell-pair", path=str(p))
                if "survey_json" in data:
                    if data["method"].item() == "invert-change":
                        return _validate_change(p, data, strict=strict)
                    return _validate_field(p, data, strict=strict)
        except Exception as exc:
            return _status(False, kind="npz", path=str(p), errors=[str(exc)])
        return validate_run_file(p)
    if p.suffix.lower() == ".json":
        try:
            data = load_json(p)
        except Exception as exc:
            return _status(False, kind="json", path=str(p), errors=[str(exc)])
        if isinstance(data, dict) and data.get("method") == "monitor":
            return _validate_monitor(p, data, strict)
        if "grid" in data and "medium" in data and "acquisition" in data:
            return validate_world_file(p)
        if "challenge" in data and ("challenge_score" in data or "physical_score" in data or "score_summary" in data):
            return validate_challenge_directory(p, strict=strict)
        if "rounds" in data and "source_history" in data:
            return validate_active_directory(p)
        return validate_reconstruction_file(p)
    return _status(False, kind="unknown", path=str(p), errors=["unrecognized artifact type"])


def validate_artifact_paths(paths: Iterable[str | Path], *, strict: bool = False) -> dict[str, Any]:
    """Validate several artifact paths and return a combined report."""
    results = [validate_artifact_path(path, strict=strict) for path in paths]
    return {
        **base_metadata(),
        "ok": all(bool(item.get("ok")) for item in results),
        "checked": len(results),
        "results": results,
    }
