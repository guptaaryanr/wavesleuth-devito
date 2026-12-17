"""Adapters for the optional native acoustic engines."""

from __future__ import annotations

from dataclasses import asdict
from types import ModuleType

import numpy as np

from ..exceptions import ValidationError, WaveSleuthError
from .contract import ForwardConfig, ForwardOutput

CIRCLE_STRATEGIES = {
    "serial": "optimized", "candidates": "openmp", "shots": "openmp",
    "spatial": "openmp", "hybrid": "openmp", "batched": "cuda",
}


def native_module() -> ModuleType:
    try:
        import wavesleuth_native
    except ImportError as exc:
        raise WaveSleuthError(
            f"Build wavesleuth_native with WAVESLEUTH_BUILD_PYTHON=ON and add it to PYTHONPATH. {exc}"
        ) from exc
    return wavesleuth_native


def require_native_forward(name: str = "native") -> ModuleType:
    module = native_module()
    if not hasattr(module, "Forward32"):
        raise WaveSleuthError("Rebuild wavesleuth_native to enable acoustic propagation.")
    if name not in getattr(module, "forward_backends", ("native",)):
        option = " with WAVESLEUTH_ENABLE_OPENMP=ON" if name == "openmp" else ""
        if name in {"cuda", "cuda-baseline"}:
            option = " with WAVESLEUTH_ENABLE_CUDA=ON"
        raise WaveSleuthError(f"Rebuild wavesleuth_native{option} to enable {name} propagation.")
    if name in {"cuda", "cuda-baseline"}:
        device = module.cuda_status()
        if not device["available"]:
            raise WaveSleuthError(f"Cannot run {name}. {device['description']}")
    return module


class NativeBackend:
    """Use one compiled, reusable workspace with the application's float32 contract."""

    name = "native"

    def __init__(self, config: ForwardConfig, *, quiet: bool = False) -> None:
        module = require_native_forward(self.name)
        options = asdict(config)
        if self.name != "native":
            options["execution"] = self.name
        try:
            self.solver = module.Forward32(**options)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValidationError(f"Invalid native configuration. {exc}") from exc
        except RuntimeError as exc:
            raise WaveSleuthError(f"Cannot initialise {self.name}. {exc}") from exc

    def circle_session(self, observed, background, speed, **options):
        """Create a persistent population on this backend's acquisition geometry."""
        return self.solver.circles(observed, background, speed, **options)

    def propagate(self, velocity: np.ndarray) -> ForwardOutput:
        try:
            return ForwardOutput(*self.solver.propagate(velocity))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValidationError(f"Native propagation failed. {exc}") from exc
        except RuntimeError as exc:
            raise WaveSleuthError(f"{self.name} propagation failed. {exc}") from exc


class OptimizedBackend(NativeBackend):
    name = "optimized"


class OpenMPBackend(NativeBackend):
    name = "openmp"


class CudaBaselineBackend(NativeBackend):
    name = "cuda-baseline"


class CudaBackend(NativeBackend):
    name = "cuda"
