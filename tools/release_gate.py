#!/usr/bin/env python3
"""Run the WaveSleuth-Devito release gate."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import venv
import zipfile
from pathlib import Path


def run(command: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def _venv_exe(root: Path, name: str) -> Path:
    if os.name == "nt":
        return root / "Scripts" / f"{name}.exe"
    return root / "bin" / name


def inspect_wheel(wheel: Path, expected: str) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        metadata_names = [n for n in names if n.endswith(".dist-info/METADATA")]
        entry_names = [n for n in names if n.endswith(".dist-info/entry_points.txt")]
        if len(metadata_names) != 1 or len(entry_names) != 1:
            raise SystemExit("Wheel metadata or entry points are missing")
        metadata = archive.read(metadata_names[0]).decode("utf-8")
        entries = archive.read(entry_names[0]).decode("utf-8")
        if "Name: wavesleuth-devito" not in metadata or f"Version: {expected}" not in metadata:
            raise SystemExit("Wheel project metadata is incorrect")
        for dep in ("numpy", "matplotlib"):
            if not re.search(rf"^Requires-Dist: {dep}(?:[ ;<>=]|$)", metadata, re.MULTILINE | re.IGNORECASE):
                raise SystemExit(f"Wheel is missing dependency metadata for {dep}")
        if "Requires-Python: >=3.10" not in metadata:
            raise SystemExit("Wheel Python requirement is incorrect")
        if "wavesleuth-devito = wavesleuth_devito.cli:main" not in entries:
            raise SystemExit("Wheel console entry point is missing")
        if "wavesleuth_devito/metadata.py" not in names:
            raise SystemExit("Wheel package modules are missing")


def wheel_smoke(root: Path, env: dict[str, str], expected: str, schema: str) -> None:
    with tempfile.TemporaryDirectory(prefix="wavesleuth-wheel-") as tmp_raw:
        tmp = Path(tmp_raw)
        wheelhouse = tmp / "wheelhouse"
        # A previous build/lib can contaminate a wheel with deleted modules.
        source = tmp / "source"
        shutil.copytree(root / "src" / "wavesleuth_devito", source / "src" / "wavesleuth_devito",
                        ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            shutil.copy2(root / name, source / name)
        clean_env = dict(env)
        clean_env.pop("PYTHONPATH", None)
        run(
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", str(wheelhouse), "."],
            cwd=source,
            env=clean_env,
        )
        wheels = sorted(wheelhouse.glob("wavesleuth_devito-*.whl"))
        if len(wheels) != 1:
            raise SystemExit(f"Expected one wheel, found {wheels}")
        wheel = wheels[0]
        inspect_wheel(wheel, expected)

        venv_dir = tmp / "venv"
        venv.EnvBuilder(with_pip=True).create(venv_dir)
        py = _venv_exe(venv_dir, "python")
        cli = _venv_exe(venv_dir, "wavesleuth-devito")
        run([str(py), "-m", "pip", "install", str(wheel)], cwd=tmp, env=clean_env)
        run([str(py), "-m", "pip", "check"], cwd=tmp, env=clean_env)
        code = f"""
from importlib.metadata import version
from wavesleuth_devito import __version__
from wavesleuth_devito.metadata import ARTIFACT_SCHEMA_VERSION
assert version('wavesleuth-devito') == {expected!r}
assert __version__ == {expected!r}
assert ARTIFACT_SCHEMA_VERSION == {schema!r}
from wavesleuth_devito.monitoring.workflow import Monitor
"""
        run([str(py), "-c", code], cwd=tmp, env=clean_env)
        run([str(cli), "--version"], cwd=tmp, env=clean_env)
        run([str(cli), "doctor"], cwd=tmp, env=clean_env)
        run([str(cli), "self-test"], cwd=tmp, env=clean_env)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the WaveSleuth-Devito release gate")
    parser.add_argument("--with-devito", action="store_true")
    parser.add_argument("--skip-pytest", action="store_true")
    parser.add_argument("--skip-pip-check", action="store_true")
    parser.add_argument("--skip-wheel", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from wavesleuth_devito import ARTIFACT_SCHEMA_VERSION, __version__ as expected
    project = (root / "CMakeLists.txt").read_text()
    if not re.search(r"project\(\s*wavesleuth\s+VERSION\s+" + re.escape(expected) + r"\b", project):
        raise SystemExit("CMake and Python versions disagree")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("MPLBACKEND", "Agg")

    for folder in ("src", "tests", "tools", "benchmarks"):
        for path in (root / folder).rglob("*.py"):
            compile(path.read_bytes(), str(path), "exec")
    if not args.skip_pytest:
        run([sys.executable, "-m", "pytest"], cwd=root, env=env)
    if not args.skip_pip_check:
        run([sys.executable, "-m", "pip", "check"], cwd=root, env=env)
    cli = [sys.executable, "-m", "wavesleuth_devito.cli"]
    if args.with_devito:
        run([sys.executable, "tools/check_forward_contract.py"], cwd=root, env=env)
    for command in ("doctor", "self-test"):
        run([*cli, command] + (["--try-devito"] if args.with_devito else []), cwd=root, env=env)
    if not args.skip_wheel:
        wheel_smoke(root, env, expected, ARTIFACT_SCHEMA_VERSION)
    print(f"WaveSleuth-Devito v{expected} release gate passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
