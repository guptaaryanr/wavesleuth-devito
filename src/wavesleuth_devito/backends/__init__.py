"""Backend selection for complete operations. Optional runtimes load on demand."""

from __future__ import annotations

from collections.abc import Iterable
from importlib.util import find_spec

import numpy as np

from ..exceptions import ValidationError, WaveSleuthError
from .contract import ForwardBackend, ForwardConfig, ForwardOutput
from .devito import DevitoBackend
from .native import (
    CIRCLE_STRATEGIES, CudaBackend, CudaBaselineBackend, NativeBackend, OpenMPBackend, OptimizedBackend,
    native_module, require_native_forward,
)

DEFAULT_BACKEND = "devito"
FORWARD_BACKENDS = {
    "devito": DevitoBackend, "native": NativeBackend,
    "optimized": OptimizedBackend, "openmp": OpenMPBackend,
    "cuda-baseline": CudaBaselineBackend, "cuda": CudaBackend,
}


def require_forward_backend(name: str) -> None:
    """Reject an unsupported request before a workflow starts writing files."""
    if name not in FORWARD_BACKENDS:
        raise ValidationError(
            f"Unknown forward backend {name!r}. Choose from {', '.join(FORWARD_BACKENDS)}."
        )
    if issubclass(FORWARD_BACKENDS[name], NativeBackend):
        require_native_forward(name)


def create_forward_backend(name: str, config: ForwardConfig, *, quiet: bool) -> ForwardBackend:
    require_forward_backend(name)
    return FORWARD_BACKENDS[name](config, quiet=quiet)


def backend_capabilities() -> dict[str, dict]:
    """Describe supported operations and module discovery without loading a JIT."""
    capabilities = {
        name: {"operations": operations, "module_found": find_spec(module) is not None}
        for name, module, operations in (
            ("devito", "devito", ["forward"]),
            ("numpy", "numpy", ["squared_slowness"]),
            ("native", "wavesleuth_native", ["squared_slowness", "forward"]),
            ("optimized", "wavesleuth_native", ["forward"]),
            ("openmp", "wavesleuth_native", ["forward"]),
            ("cuda-baseline", "wavesleuth_native", ["forward"]),
            ("cuda", "wavesleuth_native", ["forward"]),
        )
    }
    compiled = ()
    circles = False
    device = {"available": False, "description": "CUDA extension missing or built without CUDA"}
    if capabilities["native"]["module_found"]:
        try:
            module = native_module()
            if hasattr(module, "Forward32"):
                compiled = getattr(module, "forward_backends", ("native",))
                circles = hasattr(module.Forward32, "circles")
                if "cuda" in compiled:
                    device = module.cuda_status()
        except WaveSleuthError as exc:
            device["description"] = str(exc)
    for name in ("native", "optimized", "openmp", "cuda-baseline", "cuda"):
        capabilities[name]["forward_compiled"] = name in compiled
        if circles and name in compiled and name in CIRCLE_STRATEGIES.values():
            capabilities[name]["operations"].append("circle_grid")
            capabilities[name]["workloads"] = [s for s, backend in CIRCLE_STRATEGIES.items() if backend == name]
    for name in ("cuda-baseline", "cuda"):
        capabilities[name].update(device)
    return capabilities


def summarize_backends(names: Iterable[str]) -> str:
    """Keep mixed or missing execution provenance visible in aggregate reports."""
    values = {name or "unknown" for name in names}
    if len(values) == 1:
        return values.pop()
    return "mixed" if values else "unknown"


def squared_slowness(velocity: np.ndarray, *, backend: str = "numpy") -> np.ndarray:
    """Compute 1/(v*v) on a borrowed native-endian C-order float32 field."""
    if backend == "native":
        return native_module().squared_slowness(velocity)
    if backend != "numpy":
        raise ValidationError(f"Unknown squared slowness backend {backend!r}. Choose numpy or native.")
    if not isinstance(velocity, np.ndarray):
        raise TypeError("velocity must be a native float32 array")
    # Match the binding's raw buffer semantics even for ndarray subclasses.
    velocity = np.asarray(velocity)
    if velocity.dtype != np.float32:
        raise TypeError("velocity must be a native float32 array")
    if velocity.ndim != 2 or velocity.size == 0:
        raise ValueError("velocity must be a nonempty 2D field")
    if not velocity.flags.c_contiguous or velocity.ctypes.data % velocity.dtype.alignment:
        raise ValueError("velocity must be aligned and C-contiguous")
    if not np.all(np.isfinite(velocity) & (velocity > 0)):
        raise ValueError("velocity must be finite and positive")
    with np.errstate(over="ignore", divide="ignore", under="ignore"):
        result = 1.0 / (velocity * velocity)
    if not np.all(np.isfinite(result) & (result > 0)):
        raise ValueError("squared velocity or slowness outside the positive float32 range")
    return result
