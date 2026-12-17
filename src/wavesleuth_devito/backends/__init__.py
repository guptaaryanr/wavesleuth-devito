"""Backend selection for complete operations. Optional runtimes load on demand."""

from __future__ import annotations

from collections.abc import Iterable
from functools import partial
from importlib.util import find_spec

import numpy as np

from ..exceptions import ValidationError, WaveSleuthError
from .contract import ForwardBackend, ForwardConfig
from .contract import ForwardOutput as ForwardOutput
from .devito import DevitoBackend
from .native import (
    CIRCLE_STRATEGIES,
    NativeBackend,
    native_module,
    require_native_forward,
)

DEFAULT_BACKEND = "devito"
NATIVE_BACKENDS = ("native", "optimized", "openmp", "cuda-baseline", "cuda")
FORWARD_BACKENDS = {
    DEFAULT_BACKEND: DevitoBackend,
    **{name: partial(NativeBackend, name=name) for name in NATIVE_BACKENDS},
}


def _check_name(name: str) -> None:
    if name not in FORWARD_BACKENDS:
        raise ValidationError(f"Unknown forward backend {name!r}. Choose from {', '.join(FORWARD_BACKENDS)}.")


def require_forward_backend(name: str) -> None:
    """Reject an unsupported request before a workflow starts writing files."""
    _check_name(name)
    if name in NATIVE_BACKENDS:
        require_native_forward(name)


def create_forward_backend(name: str, config: ForwardConfig, *, quiet: bool) -> ForwardBackend:
    _check_name(name)
    return FORWARD_BACKENDS[name](config, quiet=quiet)


def backend_capabilities() -> dict[str, dict]:
    """Describe supported operations and module discovery without loading a JIT."""
    found = find_spec("wavesleuth_native") is not None
    capabilities = {
        "devito": {"operations": ["forward"], "module_found": find_spec("devito") is not None},
        "numpy": {"operations": ["squared_slowness"], "module_found": True},
        **{name: {"operations": ["forward"], "module_found": found} for name in NATIVE_BACKENDS},
    }
    capabilities["native"]["operations"].insert(0, "squared_slowness")
    compiled = ()
    circles = False
    fields = False
    changes = False
    diffusion = False
    device = {"available": False, "description": "CUDA extension missing or built without CUDA"}
    if found:
        try:
            module = native_module()
            if hasattr(module, "Forward32"):
                compiled = getattr(module, "forward_backends", ("native",))
                circles = hasattr(module.Forward32, "circles")
                fields = hasattr(module.Forward32, "loss_gradient")
                changes = hasattr(module.Forward32, "solve_change")
                diffusion = hasattr(module, "Diffusion32")
                if "cuda" in compiled:
                    device = module.cuda_status()
        except WaveSleuthError as exc:
            device["description"] = str(exc)
    for name in NATIVE_BACKENDS:
        capabilities[name]["forward_compiled"] = name in compiled
        if fields and name in compiled and name in {"native", "openmp", "cuda"}:
            capabilities[name]["operations"].extend(["predict_mass", "jvp", "vjp", "loss_gradient"])
            if changes:
                capabilities[name]["operations"].extend(["normal", "solve_change"])
                if hasattr(module.Forward32, "solve_normal"):
                    capabilities[name]["operations"].append("solve_normal")
            if diffusion:
                capabilities[name]["operations"].append("diffusion")
            capabilities[name]["field_storage"] = ["full"] if name == "cuda" else [
                "full", "selective", "checkpoint", "recompute",
            ]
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
