"""Command-line interface for WaveSleuth-Devito."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .active import collect_active_leaderboard, run_active_demo
from .backends import DEFAULT_BACKEND, FORWARD_BACKENDS
from .backends.native import CIRCLE_STRATEGIES
from .cellmask import (
    greedy_cell_search_mask_blocks,
    visualize_mask_blocks_reconstruction,
)
from .challenge import (
    DEFAULT_CHALLENGES,
    SUPPORTED_CHALLENGES,
    collect_leaderboard,
    run_challenge,
    run_challenge_suite,
    score_challenge_directory,
)
from .change import invert_change
from .exceptions import DevitoUnavailableError, WaveSleuthError
from .experiments import compare_acquisitions, run_demo
from .field import invert_field
from .inversion import grid_search_circle, grid_search_ellipse
from .io import load_json, load_world, save_world
from .metadata import PROJECT_NAME, __version__
from .report import generate_html_report, generate_suite_report
from .scoring import score_reconstruction
from .simulation import apply_trace_noise, simulate_world, sponge_damping_model
from .validation import doctor_report, validate_artifact_paths
from .visualization import (
    visualize_reconstruction,
    visualize_run,
    visualize_uncertainty,
    visualize_world,
)
from .world import (
    SUPPORTED_ACQUISITION_PRESETS,
    SUPPORTED_BOUNDARIES,
    SUPPORTED_WORLD_KINDS,
    make_default_world,
    make_demo_world,
    velocity_model_from_world,
)


def _json_print(data: Any) -> None:
    print(json.dumps(data, indent=2, sort_keys=True))


def _parse_csv(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def _parse_float_csv(text: str | None) -> list[float] | None:
    if text is None:
        return None
    values: list[float] = []
    for item in _parse_csv(text):
        try:
            values.append(float(item))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Could not parse float value {item!r}") from exc
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one comma-separated float.")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wavesleuth-devito",
        description="Simulate 2D acoustic waves and reconstruct hidden velocity anomalies.",
    )
    parser.add_argument("--version", action="version", version=f"{PROJECT_NAME} {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_generate = subparsers.add_parser("generate-world", help="Generate a deterministic hidden world JSON file.")
    p_generate.add_argument("--kind", choices=SUPPORTED_WORLD_KINDS, required=True)
    p_generate.add_argument("--out", required=True, help="Output world JSON path.")
    p_generate.add_argument("--seed", type=int, default=20260203, help="Seed used by random world types.")
    p_generate.add_argument("--name", default=None, help="Optional world name.")
    p_generate.add_argument("--acquisition-preset", choices=SUPPORTED_ACQUISITION_PRESETS, default="single")
    p_generate.add_argument("--boundary", choices=SUPPORTED_BOUNDARIES, default=None, help="Optional boundary mode metadata.")
    p_generate.add_argument("--sponge-width", type=int, default=None)
    p_generate.add_argument("--sponge-strength", type=float, default=None)
    p_generate.set_defaults(func=cmd_generate_world)

    p_simulate = subparsers.add_parser("simulate", help="Run an acoustic simulation for a world.")
    p_simulate.add_argument("world", help="Input world JSON path.")
    p_simulate.add_argument("--out", required=True, help="Output run .npz path.")
    p_simulate.add_argument("--quiet", action="store_true", help="Reduce Devito logging.")
    p_simulate.add_argument("--no-wavefield", action="store_true", help="Do not save final wavefield/snapshots.")
    p_simulate.add_argument("--shot-mode", choices=["simultaneous", "sequential"], default=None)
    p_simulate.add_argument("--boundary", choices=SUPPORTED_BOUNDARIES, default=None)
    p_simulate.add_argument("--sponge-width", type=int, default=None)
    p_simulate.add_argument("--sponge-strength", type=float, default=None)
    p_simulate.add_argument("--noise-level", type=float, default=None, help="Add Gaussian noise relative to trace RMS.")
    p_simulate.add_argument("--receiver-dropout", type=float, default=None, help="Randomly zero a fraction of receiver channels.")
    p_simulate.add_argument("--amplitude-jitter", type=float, default=None, help="Per-channel amplitude gain jitter.")
    p_simulate.add_argument("--time-jitter", type=float, default=None, help="Per-channel timing jitter in seconds.")
    p_simulate.add_argument("--noise-seed", type=int, default=None)
    p_simulate.set_defaults(func=cmd_simulate)

    p_invert = subparsers.add_parser("invert", help="Invert observed traces with a simple search method.")
    p_invert.add_argument("run", help="Input observed run .npz path.")
    p_invert.add_argument("--method", choices=["grid-search", "staged-grid-search", "ellipse-grid-search", "cell-search"], default="grid-search", help="Use grid-search for circles, staged-grid-search for staged circle parameters, ellipse-grid-search for known-shape ellipses, or cell-search for coarse masks.")
    p_invert.add_argument("--out", required=True, help="Output reconstruction JSON path.")
    p_invert.add_argument("--candidate-grid-size", type=int, default=5)
    p_invert.add_argument("--cell-grid-size", type=int, default=6, help="Coarse grid size for cell-search masks.")
    p_invert.add_argument("--max-active-cells", type=int, default=None, help="Maximum selected cells for cell-search.")
    p_invert.add_argument("--radius", type=float, default=None, help="Circle radius override for circle inversion.")
    p_invert.add_argument("--radius-x", type=float, default=None, help="Ellipse x semi-axis override for ellipse-grid-search.")
    p_invert.add_argument("--radius-z", type=float, default=None, help="Ellipse z semi-axis override for ellipse-grid-search.")
    p_invert.add_argument("--angle-degrees", type=float, default=None, help="Ellipse angle override for ellipse-grid-search.")
    p_invert.add_argument("--anomaly-velocity", type=float, default=None)
    p_invert.add_argument("--radius-values", type=_parse_float_csv, default=None, help="Comma-separated circle radius values, e.g. 0.09,0.12,0.15")
    p_invert.add_argument("--radius-x-values", type=_parse_float_csv, default=None, help="Comma-separated ellipse x semi-axis values.")
    p_invert.add_argument("--radius-z-values", type=_parse_float_csv, default=None, help="Comma-separated ellipse z semi-axis values.")
    p_invert.add_argument("--angle-values", type=_parse_float_csv, default=None, help="Comma-separated ellipse angle values in degrees.")
    p_invert.add_argument("--anomaly-velocity-values", type=_parse_float_csv, default=None, help="Comma-separated anomaly velocities.")
    p_invert.add_argument("--search-radius", action="store_true", help="Search a tiny default radius axis around the metadata radius.")
    p_invert.add_argument("--search-axes", action="store_true", help="Search tiny default ellipse semi-axis axes around metadata axes.")
    p_invert.add_argument("--search-angle", action="store_true", help="Search a tiny default ellipse orientation axis around metadata angle.")
    p_invert.add_argument("--search-velocity", action="store_true", help="Search a tiny default velocity axis around the metadata velocity.")
    p_invert.add_argument("--max-candidates", type=int, default=None)
    p_invert.add_argument("--quiet", action="store_true")
    p_invert.add_argument("--mismatch-mode", choices=["raw", "differential"], default="differential")
    p_invert.add_argument("--metric", choices=["l2", "correlation"], default="l2")
    p_invert.add_argument("--time-min", type=float, default=None)
    p_invert.add_argument("--time-max", type=float, default=None)
    p_invert.add_argument("--normalize-traces", action="store_true")
    p_invert.add_argument("--refine-levels", type=int, default=0)
    p_invert.add_argument("--shot-mode", choices=["simultaneous", "sequential"], default=None)
    p_invert.add_argument("--search-strategy", choices=["auto", "joint", "staged"], default="auto", help="Search strategy: auto uses staged search when radius or velocity axes are searched.")
    p_invert.add_argument("--top-k-refine", type=int, default=5, help="For staged search, keep this many center candidates for refinement.")
    p_invert.add_argument("--final-refine-top-k", type=int, default=1, help="For staged search, final center polish around this many parameter candidates.")
    p_invert.add_argument("--center-metric", choices=["l2", "correlation"], default=None, help="Metric for staged center screening. Defaults to --metric.")
    p_invert.add_argument("--final-metric", choices=["l2", "correlation"], default=None, help="Metric for final staged center polish. Defaults to --metric.")
    p_invert.add_argument("--parameter-prior", choices=["none", "reference"], default="none", help="Optional weak reference prior for radius/velocity search.")
    p_invert.add_argument("--radius-prior-weight", type=float, default=0.0)
    p_invert.add_argument("--velocity-prior-weight", type=float, default=0.0)
    p_invert.set_defaults(func=cmd_invert)

    field = subparsers.add_parser("invert-field", help="Fit continuous squared slowness to observed traces.")
    field.add_argument("run", help="Input observed run .npz path.")
    field.add_argument("--out", required=True, help="Field reconstruction .npz path.")
    field.add_argument("--initial-speed", type=float, help="Initial speed, defaulting to the public background.")
    field.add_argument("--min-speed", type=float, default=1.0)
    field.add_argument("--max-speed", type=float, default=2.5)
    field.add_argument("--iterations", type=int, default=8)
    field.add_argument("--max-step", type=float, default=0.05, help="Maximum step relative to initial mass.")
    change = subparsers.add_parser("invert-change", help="Reconstruct signed changes between two recorded surveys.")
    change.add_argument("baseline", help="Reference run .npz.")
    change.add_argument("monitor", help="Later run .npz with the same survey.")
    change.add_argument("--out", required=True, help="Change reconstruction .npz path.")
    change.add_argument("--background-speed", type=float, help="Linearisation speed, defaulting to the baseline background.")
    change.add_argument("--smoothness", type=float, required=True, help="Nonnegative spatial penalty strength.")
    change.add_argument("--magnitude", type=float, required=True, help="Positive squared-slowness penalty strength.")
    change.add_argument("--preconditioner", choices=("none", "jacobi", "ssor"), default="none")
    change.add_argument("--iterations", type=int, default=30, help="Maximum number of Krylov updates.")
    change.add_argument("--rtol", type=float, default=1.e-6, help="Relative normal residual tolerance.")
    change.add_argument("--atol", type=float, default=0., help="Absolute normal residual tolerance.")
    for command in (field, change):
        command.add_argument("--fixed-border", type=int, default=1, help="Width in grid cells held fixed on each side.")
        command.add_argument("--backend", choices=("native", "openmp", "cuda"), default="native")
        command.add_argument("--threads", type=int, default=1, help="Maximum concurrent CPU workers.")
        command.add_argument("--storage", choices=("full", "selective", "checkpoint", "recompute"), default="full")
        command.add_argument("--interval", type=int, default=0, help="Checkpoint interval, 0 for automatic.")
        command.add_argument("--memory-mib", type=int, default=0, help="Wave workspace limit in MiB, 0 for no cap.")
    change.set_defaults(func=cmd_invert_change)
    field.set_defaults(func=cmd_invert_field)

    monitor = subparsers.add_parser("monitor", help="Test one recorded crosswell pair for a speed decrease.")
    monitor.add_argument("record", type=Path, help="Crosswell waveform pair (.npz).")
    monitor.add_argument("--out", type=Path, required=True, help="Write a decision and diagnostic image (.json).")
    monitor.set_defaults(func=cmd_monitor)
    series = subparsers.add_parser("monitor-demo", help="Replay the synthetic crosswell monitoring sequence.")
    series.add_argument("--out-dir", required=True, type=Path)
    series.add_argument("--acquisition", choices=("native", "devito"), default="native")
    series.add_argument("--seed", type=int, default=2026)
    series.set_defaults(func=cmd_monitor_demo)
    for command in (monitor, series):
        command.add_argument("--calibration", type=Path, required=True,
                             help="Directory containing unchanged.csv and displaced.csv.")
        command.add_argument("--backend", choices=("native", "openmp", "cuda"), default="native")
        command.add_argument("--threads", type=int, default=1, help="Maximum shot workers for OpenMP.")

    p_vworld = subparsers.add_parser("visualize-world", help="Plot a world velocity model.")
    p_vworld.add_argument("world", help="Input world JSON path.")
    p_vworld.add_argument("--out", required=True, help="Output PNG path.")
    p_vworld.set_defaults(func=cmd_visualize_world)

    p_vrun = subparsers.add_parser("visualize-run", help="Plot receiver traces from a run.")
    p_vrun.add_argument("run", help="Input run .npz path.")
    p_vrun.add_argument("--out", required=True, help="Output PNG path.")
    p_vrun.set_defaults(func=cmd_visualize_run)

    p_vrecon = subparsers.add_parser("visualize-reconstruction", help="Plot reconstruction summary.")
    p_vrecon.add_argument("reconstruction", help="Input reconstruction JSON path.")
    p_vrecon.add_argument("--out", required=True, help="Output PNG path.")
    p_vrecon.set_defaults(func=cmd_visualize_reconstruction)

    p_vunc = subparsers.add_parser("visualize-uncertainty", help="Plot uncertainty/pseudo-probability from a reconstruction mismatch map.")
    p_vunc.add_argument("reconstruction", help="Input reconstruction JSON path.")
    p_vunc.add_argument("--out", required=True, help="Output PNG path.")
    p_vunc.add_argument("--temperature", type=float, default=None)
    p_vunc.set_defaults(func=cmd_visualize_uncertainty)

    p_score = subparsers.add_parser("score", help="Score a reconstruction against a true world.")
    p_score.add_argument("world", help="True world JSON path.")
    p_score.add_argument("reconstruction", help="Reconstruction JSON path.")
    p_score.set_defaults(func=cmd_score)

    p_score_challenge = subparsers.add_parser("score-challenge", help="Score a challenge folder using its secret answer when present.")
    p_score_challenge.add_argument("challenge_dir", help="Challenge output directory.")
    p_score_challenge.add_argument("--reconstruction", default=None, help="Optional reconstruction JSON override.")
    p_score_challenge.add_argument("--update-reconstruction", action="store_true", help="Write physical_score back into the reconstruction JSON.")
    p_score_challenge.add_argument("--out", default=None, help="Optional output JSON score report.")
    p_score_challenge.set_defaults(func=cmd_score_challenge)

    p_report = subparsers.add_parser("report", help="Generate a lightweight HTML experiment report.")
    p_report.add_argument("reconstruction", help="Input reconstruction JSON path.")
    p_report.add_argument("--out", required=True, help="Output HTML path.")
    p_report.set_defaults(func=cmd_report)

    p_compare = subparsers.add_parser("compare-acquisition", help="Compare acquisition presets on the same hidden world.")
    p_compare.add_argument("world", help="Input base world JSON path.")
    p_compare.add_argument("--out-dir", required=True)
    p_compare.add_argument("--presets", default="single,crossfire,ring,top-only,left-right")
    p_compare.add_argument("--candidate-grid-size", type=int, default=5)
    p_compare.add_argument("--refine-levels", type=int, default=0)
    p_compare.add_argument("--mismatch-mode", choices=["raw", "differential"], default="differential")
    p_compare.add_argument("--metric", choices=["l2", "correlation"], default="l2")
    p_compare.add_argument("--quiet", action="store_true")
    p_compare.set_defaults(func=cmd_compare_acquisition)

    p_challenge = subparsers.add_parser("challenge", help="Run a named budgeted challenge.")
    p_challenge.add_argument("name", choices=SUPPORTED_CHALLENGES)
    p_challenge.add_argument("--out-dir", required=True)
    p_challenge.add_argument("--candidate-grid-size", type=int, default=None)
    p_challenge.add_argument("--refine-levels", type=int, default=None)
    p_challenge.add_argument(
        "--clean",
        dest="clean",
        action="store_true",
        default=True,
        help="Clean challenge-owned outputs before running. This is the default.",
    )
    p_challenge.add_argument(
        "--no-clean",
        "--keep-existing",
        dest="clean",
        action="store_false",
        help="Preserve existing files in the challenge output directory.",
    )
    p_challenge.add_argument("--blind", action="store_true", help="Write public observations and secret answer metadata separately.")
    p_challenge.add_argument("--quiet", action="store_true")
    p_challenge.set_defaults(func=cmd_challenge)

    p_leader = subparsers.add_parser("leaderboard", help="Collect challenge_summary.json files into a sorted leaderboard.")
    p_leader.add_argument("paths", nargs="+", help="Files or directories to scan.")
    p_leader.set_defaults(func=cmd_leaderboard)

    p_demo = subparsers.add_parser("demo", help="Run a complete tiny pipeline.")
    p_demo.add_argument("--out-dir", required=True, help="Output directory for demo files.")
    p_demo.add_argument("--candidate-grid-size", type=int, default=5)
    p_demo.add_argument("--refine-levels", type=int, default=1)
    p_demo.add_argument("--mismatch-mode", choices=["raw", "differential"], default="differential")
    p_demo.add_argument("--metric", choices=["l2", "correlation"], default="l2")
    p_demo.add_argument("--search-strategy", choices=["auto", "joint", "staged"], default="auto")
    p_demo.add_argument("--top-k-refine", type=int, default=5)
    p_demo.add_argument("--final-refine-top-k", type=int, default=1)
    p_demo.add_argument("--search-radius", action="store_true")
    p_demo.add_argument("--search-velocity", action="store_true")
    p_demo.add_argument("--noise-level", type=float, default=0.0)
    p_demo.add_argument("--quiet", action="store_true")
    p_demo.set_defaults(func=cmd_demo)

    p_active = subparsers.add_parser("active-demo", help="Run a multi-round active-sensing demo.")
    p_active.add_argument("--out-dir", required=True, help="Output directory for active-sensing files.")
    p_active.add_argument("--kind", choices=["circle", "ellipse"], default="circle")
    p_active.add_argument("--rounds", type=int, default=3, help="Number of active sensing rounds.")
    p_active.add_argument("--candidate-grid-size", type=int, default=5)
    p_active.add_argument("--refine-levels", type=int, default=1)
    p_active.add_argument("--strategy", choices=["uncertainty", "spread", "opposite-best"], default="uncertainty")
    p_active.add_argument("--pool-preset", choices=["boundary-8", "boundary-12"], default="boundary-8")
    p_active.add_argument("--noise-level", type=float, default=0.0)
    p_active.add_argument("--quiet", action="store_true")
    p_active.set_defaults(func=cmd_active_demo)

    p_active_leaderboard = subparsers.add_parser("active-leaderboard", help="Compare active-demo output directories.")
    p_active_leaderboard.add_argument("paths", nargs="+", help="Active demo directories or active_summary.json files.")
    p_active_leaderboard.set_defaults(func=cmd_active_leaderboard)

    p_self = subparsers.add_parser("self-test", help="Run lightweight sanity checks.")
    p_self.add_argument("--try-devito", action="store_true", help="Run a tiny Devito simulation when Devito is installed.")
    p_self.set_defaults(func=cmd_self_test)

    p_doctor = subparsers.add_parser("doctor", help="Print environment and package sanity checks.")
    p_doctor.add_argument("--try-devito", action="store_true", help="Import Devito and report its version if available.")
    p_doctor.set_defaults(func=cmd_doctor)

    p_validate = subparsers.add_parser("validate", help="Validate WaveSleuth artifacts and output directories.")
    p_validate.add_argument("paths", nargs="+", help="Worlds, runs, reconstructions, challenge dirs, or active-demo dirs.")
    p_validate.add_argument("--strict", action="store_true", help="Treat missing optional integrity inputs as errors when applicable.")
    p_validate.set_defaults(func=cmd_validate)

    p_suite = subparsers.add_parser("challenge-suite", help="Run the standard challenge suite.")
    p_suite.add_argument("--out-dir", required=True, help="Output directory for the suite.")
    p_suite.add_argument(
        "--challenges",
        default=",".join(DEFAULT_CHALLENGES),
        help="Comma-separated challenge names. Defaults to %(default)s.",
    )
    p_suite.add_argument("--blind-ellipse", action="store_true", help="Run ellipse-easy as a blind challenge inside the suite.")
    p_suite.add_argument("--quiet", action="store_true")
    p_suite.set_defaults(func=cmd_challenge_suite)

    p_suite_report = subparsers.add_parser("suite-report", help="Generate a compact HTML report for challenge/active outputs.")
    p_suite_report.add_argument("--out", required=True, help="Output HTML report path.")
    p_suite_report.add_argument("--challenge-paths", nargs="*", default=[], help="Challenge output dirs or summaries.")
    p_suite_report.add_argument("--active-paths", nargs="*", default=[], help="Active-demo output dirs or summaries.")
    p_suite_report.set_defaults(func=cmd_suite_report)

    for command in (p_simulate, p_invert, p_compare, p_challenge, p_demo, p_active, p_suite):
        command.add_argument(
            "--backend", choices=tuple(FORWARD_BACKENDS), default=DEFAULT_BACKEND,
            help="Forward solver for this run (default: %(default)s).",
        )
    for command in (p_challenge, p_invert):
        command.add_argument("--workload", choices=tuple(CIRCLE_STRATEGIES),
                             help="Native circle grids. Use serial with optimized, batched with cuda, "
                                  "or candidates, shots, spatial or hybrid with openmp.")
        command.add_argument("--batch-size", type=int, default=25, help="Maximum candidates per batch.")
        command.add_argument("--memory-mib", type=int, default=256, help="Numerical workspace limit in MiB.")
        command.add_argument("--threads", type=int, default=4, help="OpenMP workload team limit.")
    return parser


def _apply_simulation_overrides(world: dict[str, Any], args: argparse.Namespace) -> None:
    if getattr(args, "boundary", None) is not None:
        world["simulation"]["boundary"] = args.boundary
    if getattr(args, "sponge_width", None) is not None:
        world["simulation"]["sponge_width"] = int(args.sponge_width)
    if getattr(args, "sponge_strength", None) is not None:
        world["simulation"]["sponge_strength"] = float(args.sponge_strength)


def cmd_generate_world(args: argparse.Namespace) -> int:
    world = make_default_world(args.kind, seed=args.seed, name=args.name, acquisition=args.acquisition_preset)
    _apply_simulation_overrides(world, args)
    save_world(world, args.out)
    print(f"wrote {args.out}")
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    world = load_world(args.world)
    _apply_simulation_overrides(world, args)
    simulate_world(
        world,
        out_path=args.out,
        save_wavefield=not args.no_wavefield,
        quiet=args.quiet,
        backend=args.backend,
        shot_mode=args.shot_mode,
        noise_level=args.noise_level,
        receiver_dropout=args.receiver_dropout,
        amplitude_jitter=args.amplitude_jitter,
        time_jitter=args.time_jitter,
        noise_seed=args.noise_seed,
    )
    print(f"wrote {args.out}")
    return 0


def cmd_monitor(args: argparse.Namespace) -> int:
    from .monitoring.workflow import monitor_file

    _json_print(monitor_file(args.record, args.out, args.calibration, args.backend, args.threads))
    return 0


def cmd_monitor_demo(args: argparse.Namespace) -> int:
    from .monitoring.workflow import run_history

    _json_print(run_history(args.out_dir, args.calibration, args.backend, args.threads, args.acquisition, args.seed))
    return 0


def cmd_invert_change(args: argparse.Namespace) -> int:
    fit = invert_change(
        args.baseline, args.monitor, args.out, background_speed=args.background_speed,
        fixed_border=args.fixed_border, smoothness=args.smoothness, magnitude=args.magnitude,
        preconditioner=args.preconditioner, max_iterations=args.iterations, rtol=args.rtol, atol=args.atol,
        backend=args.backend, threads=args.threads, storage=args.storage, interval=args.interval,
        memory_bytes=args.memory_mib * 1024**2,
    )
    _json_print(dict(out=args.out, backend=args.backend, iterations=len(fit.residuals)-1,
                     initial_residual=float(fit.residuals[0]), true_residual=fit.true_residual,
                     status=fit.status, stats=fit.stats))
    return 0


def cmd_invert_field(args: argparse.Namespace) -> int:
    result = invert_field(
        args.run, args.out, initial_speed=args.initial_speed, fixed_border=args.fixed_border,
        min_speed=args.min_speed, max_speed=args.max_speed, iterations=args.iterations,
        max_step=args.max_step, backend=args.backend, threads=args.threads, storage=args.storage,
        interval=args.interval, memory_bytes=args.memory_mib * 1024**2,
    )
    _json_print(dict(out=args.out, backend=args.backend, steps=len(result.steps), trials=result.trials,
                     initial_loss=float(result.loss[0]), final_loss=float(result.loss[-1]), stop=result.stop))
    return 0


def cmd_invert(args: argparse.Namespace) -> int:
    if args.method in {"cell-search", "ellipse-grid-search"} and (
            args.workload is not None or (args.batch_size, args.memory_mib, args.threads) != (25, 256, 4)):
        raise WaveSleuthError("Population workloads support circle grid searches only.")
    if args.method == "cell-search":
        reconstruction = greedy_cell_search_mask_blocks(
            args.run,
            out_path=args.out,
            cell_grid_size=args.cell_grid_size,
            max_active_cells=args.max_active_cells,
            anomaly_velocity=args.anomaly_velocity,
            quiet=args.quiet,
            backend=args.backend,
            mismatch_mode=args.mismatch_mode,
            metric=args.metric,
            time_min=args.time_min,
            time_max=args.time_max,
            normalize_traces=args.normalize_traces,
            shot_mode=args.shot_mode,
        )
    elif args.method == "ellipse-grid-search":
        reconstruction = grid_search_ellipse(
            args.run,
            out_path=args.out,
            candidate_grid_size=args.candidate_grid_size,
            radius_x=args.radius_x,
            radius_z=args.radius_z,
            angle_degrees=args.angle_degrees,
            anomaly_velocity=args.anomaly_velocity,
            radius_x_values=args.radius_x_values,
            radius_z_values=args.radius_z_values,
            angle_values=args.angle_values,
            anomaly_velocity_values=args.anomaly_velocity_values,
            search_axes=args.search_axes,
            search_angle=args.search_angle,
            search_velocity=args.search_velocity,
            max_candidates=args.max_candidates,
            quiet=args.quiet,
            backend=args.backend,
            mismatch_mode=args.mismatch_mode,
            metric=args.metric,
            time_min=args.time_min,
            time_max=args.time_max,
            normalize_traces=args.normalize_traces,
            refine_levels=args.refine_levels,
            shot_mode=args.shot_mode,
        )
    else:
        search_strategy = args.search_strategy
        if args.method == "staged-grid-search":
            search_strategy = "staged"
        elif args.method != "grid-search":
            raise WaveSleuthError(f"Unsupported inversion method {args.method!r}")
        reconstruction = grid_search_circle(
            args.run,
            out_path=args.out,
            candidate_grid_size=args.candidate_grid_size,
            radius=args.radius,
            anomaly_velocity=args.anomaly_velocity,
            radius_values=args.radius_values,
            anomaly_velocity_values=args.anomaly_velocity_values,
            search_radius=args.search_radius,
            search_velocity=args.search_velocity,
            max_candidates=args.max_candidates,
            quiet=args.quiet,
            backend=args.backend,
            mismatch_mode=args.mismatch_mode,
            metric=args.metric,
            time_min=args.time_min,
            time_max=args.time_max,
            normalize_traces=args.normalize_traces,
            refine_levels=args.refine_levels,
            shot_mode=args.shot_mode,
            search_strategy=search_strategy,
            top_k_refine=args.top_k_refine,
            final_refine_top_k=args.final_refine_top_k,
            center_metric=args.center_metric,
            final_metric=args.final_metric,
            parameter_prior=args.parameter_prior,
            radius_prior_weight=args.radius_prior_weight,
            velocity_prior_weight=args.velocity_prior_weight,
            workload=args.workload,
            batch_size=args.batch_size,
            memory_mib=args.memory_mib,
            threads=args.threads,
        )
    print(f"wrote {args.out}")
    _json_print(
        {
            "backend": reconstruction.get("backend"),
            "observation_backend": reconstruction.get("observation_backend"),
            "objective": reconstruction.get("objective"),
            "search": reconstruction.get("search"),
            "best_candidate": reconstruction["best_candidate"],
            "nearest_true_candidate": reconstruction.get("nearest_true_candidate"),
            "score": reconstruction.get("score"),
            "candidate_grid": reconstruction.get("candidate_grid"),
        }
    )
    return 0


def cmd_visualize_world(args: argparse.Namespace) -> int:
    out = visualize_world(args.world, args.out)
    print(f"wrote {out}")
    return 0


def cmd_visualize_run(args: argparse.Namespace) -> int:
    out = visualize_run(args.run, args.out)
    print(f"wrote {out}")
    return 0


def cmd_visualize_reconstruction(args: argparse.Namespace) -> int:
    reconstruction = load_json(args.reconstruction)
    if reconstruction.get("method") == "cell-search" or reconstruction.get("target_kind") == "mask-blocks":
        out = visualize_mask_blocks_reconstruction(reconstruction, args.out)
    else:
        out = visualize_reconstruction(reconstruction, args.out)
    print(f"wrote {out}")
    return 0


def cmd_visualize_uncertainty(args: argparse.Namespace) -> int:
    out = visualize_uncertainty(args.reconstruction, args.out, temperature=args.temperature)
    print(f"wrote {out}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    world = load_world(args.world)
    reconstruction = load_json(args.reconstruction)
    _json_print(score_reconstruction(world, reconstruction))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    out = generate_html_report(args.reconstruction, args.out)
    print(f"wrote {out}")
    return 0


def cmd_compare_acquisition(args: argparse.Namespace) -> int:
    presets = _parse_csv(args.presets)
    summary = compare_acquisitions(
        args.world,
        out_dir=args.out_dir,
        presets=presets,
        candidate_grid_size=args.candidate_grid_size,
        refine_levels=args.refine_levels,
        mismatch_mode=args.mismatch_mode,
        metric=args.metric,
        quiet=args.quiet,
        backend=args.backend,
    )
    _json_print(summary)
    return 0


def cmd_challenge(args: argparse.Namespace) -> int:
    summary = run_challenge(
        args.name,
        out_dir=args.out_dir,
        candidate_grid_size=args.candidate_grid_size,
        refine_levels=args.refine_levels,
        quiet=args.quiet,
        backend=args.backend,
        clean=args.clean,
        blind=args.blind,
        workload=args.workload,
        batch_size=args.batch_size,
        memory_mib=args.memory_mib,
        threads=args.threads,
    )
    _json_print(summary)
    return 0


def cmd_leaderboard(args: argparse.Namespace) -> int:
    _json_print({"leaderboard": collect_leaderboard(args.paths)})
    return 0


def cmd_score_challenge(args: argparse.Namespace) -> int:
    _json_print(score_challenge_directory(args.challenge_dir, reconstruction_path=args.reconstruction, update_reconstruction=args.update_reconstruction, out_path=args.out))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    summary = run_demo(
        args.out_dir,
        candidate_grid_size=args.candidate_grid_size,
        refine_levels=args.refine_levels,
        mismatch_mode=args.mismatch_mode,
        metric=args.metric,
        search_strategy=args.search_strategy,
        top_k_refine=args.top_k_refine,
        final_refine_top_k=args.final_refine_top_k,
        search_radius=args.search_radius,
        search_velocity=args.search_velocity,
        noise_level=args.noise_level,
        quiet=args.quiet,
        backend=args.backend,
    )
    _json_print(summary)
    return 0


def cmd_active_demo(args: argparse.Namespace) -> int:
    summary = run_active_demo(
        args.out_dir,
        kind=args.kind,
        rounds=args.rounds,
        candidate_grid_size=args.candidate_grid_size,
        refine_levels=args.refine_levels,
        strategy=args.strategy,
        pool_preset=args.pool_preset,
        noise_level=args.noise_level,
        quiet=args.quiet,
        backend=args.backend,
    )
    _json_print(summary)
    return 0


def cmd_active_leaderboard(args: argparse.Namespace) -> int:
    _json_print(collect_active_leaderboard(args.paths))
    return 0


def cmd_self_test(args: argparse.Namespace) -> int:
    circle = make_default_world("circle")
    model = velocity_model_from_world(circle)
    if model.shape != (circle["grid"]["nx"], circle["grid"]["nz"]):
        raise WaveSleuthError("velocity model shape check failed")

    ellipse = make_default_world("ellipse")
    ellipse_model = velocity_model_from_world(ellipse)
    if ellipse_model.shape != (ellipse["grid"]["nx"], ellipse["grid"]["nz"]):
        raise WaveSleuthError("ellipse velocity model shape check failed")

    ring = make_default_world("circle", acquisition="ring")
    if len(ring["acquisition"]["sources"]) < 4 or len(ring["acquisition"]["receivers"]) < 8:
        raise WaveSleuthError("ring acquisition check failed")

    noisy = apply_trace_noise(model[:10, :3], dt=0.001, noise_level=0.01, seed=123)
    if noisy.shape != model[:10, :3].shape:
        raise WaveSleuthError("noise helper shape check failed")

    demo = make_demo_world()
    damp = sponge_damping_model(demo)
    if damp.shape != (demo["grid"]["nx"], demo["grid"]["nz"]):
        raise WaveSleuthError("sponge damping shape check failed")

    messages = [
        "world generation: ok",
        "velocity model: ok",
        "ellipse world: ok",
        "ring acquisition: ok",
        "noise helper: ok",
        "sponge damping helper: ok",
    ]
    if args.try_devito:
        try:
            tiny = make_demo_world()
            tiny["grid"].update({"nx": 24, "nz": 24, "extent_x": 0.35, "extent_z": 0.35})
            tiny["medium"]["anomaly"].update({"center_x": 0.18, "center_z": 0.18, "radius": 0.045})
            tiny["acquisition"]["sources"] = [{"x": 0.10, "z": 0.10}, {"x": 0.25, "z": 0.10}]
            tiny["acquisition"]["receivers"] = [{"x": 0.15, "z": 0.23}, {"x": 0.22, "z": 0.23}]
            tiny["simulation"].update({"nt": 50, "dt": 0.001, "source_frequency": 25.0, "shot_mode": "sequential", "sponge_width": 3})
            result = simulate_world(tiny, save_wavefield=False, quiet=True, shot_mode="sequential", noise_level=0.001)
            messages.append(f"tiny Devito sequential simulation: ok, traces={result.receiver_traces.shape}")
        except DevitoUnavailableError:
            messages.append("tiny Devito simulation: skipped, Devito is not installed")
    else:
        messages.append("tiny Devito simulation: not requested; pass --try-devito to run it")

    for message in messages:
        print(message)
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    _json_print(doctor_report(try_devito=args.try_devito))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    report = validate_artifact_paths(args.paths, strict=args.strict)
    _json_print(report)
    return 0 if report.get("ok") else 2


def cmd_challenge_suite(args: argparse.Namespace) -> int:
    challenges = _parse_csv(args.challenges)
    summary = run_challenge_suite(
        args.out_dir,
        challenges=challenges,
        quiet=args.quiet,
        backend=args.backend,
        blind_ellipse=args.blind_ellipse,
    )
    _json_print({
        "suite": summary.get("suite"),
        "backend": summary.get("backend"),
        "observation_backend": summary.get("observation_backend"),
        "out_dir": args.out_dir,
        "challenge_names": summary.get("challenge_names"),
        "leaderboard": summary.get("leaderboard"),
        "validation_ok": summary.get("validation", {}).get("ok"),
    })
    return 0 if summary["validation"]["ok"] else 2


def cmd_suite_report(args: argparse.Namespace) -> int:
    out = generate_suite_report(
        args.out,
        challenge_rows=collect_leaderboard(args.challenge_paths),
        active_rows=collect_active_leaderboard(args.active_paths)["active_leaderboard"],
        validation=validate_artifact_paths([*args.challenge_paths, *args.active_paths]),
    )
    print(f"wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except WaveSleuthError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
