"""Adapter for the optional standalone serial acoustic engine."""

from __future__ import annotations

from dataclasses import asdict
from types import ModuleType

import numpy as np

from ..exceptions import ValidationError, WaveSleuthError
from .contract import ForwardConfig, ForwardOutput


def native_module() -> ModuleType:
    try:
        import wavesleuth_native
    except ImportError as exc:
        raise WaveSleuthError(
            "Build wavesleuth_native with WAVESLEUTH_BUILD_PYTHON=ON and add it to PYTHONPATH."
        ) from exc
    return wavesleuth_native


def require_native_forward() -> ModuleType:
    module = native_module()
    if not hasattr(module, "Forward32"):
        raise WaveSleuthError("Rebuild wavesleuth_native to enable acoustic propagation.")
    return module


class NativeBackend:
    """Use one compiled, reusable workspace with the application's float32 contract."""

    def __init__(self, config: ForwardConfig, *, quiet: bool = False) -> None:
        module = require_native_forward()
        self.name = module.backend
        try:
            self.solver = module.Forward32(**asdict(config))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValidationError(f"Invalid native configuration. {exc}") from exc

    def propagate(self, velocity: np.ndarray) -> ForwardOutput:
        try:
            return ForwardOutput(*self.solver.propagate(velocity))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValidationError(f"Native propagation failed. {exc}") from exc
