"""Small, lazy convenience API for HARTMAX.

Everything else lives in its named module, for example ``hartmax.axial``,
``hartmax.units`` and ``hartmax.q2d``. Keeping the package root deliberately
small makes supported concepts discoverable and avoids importing JAX-heavy
solver modules until a symbol is used.
"""

from __future__ import annotations

import logging
import os
from importlib import import_module

__all__ = [
    "Problem",
    "Solver",
    "Output",
    "solve",
    "ensemble",
    "duct",
    "channel",
    "fringe_duct",
    "configure",
    "enable_x64",
    "enable_compilation_cache",
]


def enable_x64() -> None:
    """Enable float64 arrays process-wide; call before constructing meshes or tracing.

    This also sets JAX's ``jax_default_matmul_precision`` to ``'highest'`` when
    that option is unset. ``'highest'`` is the same level as ``'float32'``.
    Unset, JAX lets Ampere and newer GPUs run float32 matrix products and
    convolutions in TensorFloat-32, whose 10-bit mantissa costs about three
    digits; the pin keeps full float32 accuracy. CPUs and float64 arrays are unaffected.

    A value the user already chose is kept, whether set through
    ``jax.config.update`` or the ``JAX_DEFAULT_MATMUL_PRECISION`` environment
    variable. Constructing a ``ChannelProblem`` or a ``Q2DProblem`` applies the same rule.
    """
    from jax import config

    config.update("jax_enable_x64", True)
    _pin_matmul_precision()


def configure(dtype: str | None = None, gpu_gemm: bool = False) -> None:
    """Set the process-wide choices that importing the package leaves alone, each announced once on ``hartmax``.

    ``dtype="float64"`` enables float64 and pins the matmul precision (:func:`enable_x64`); ``"float32"``
    keeps JAX as it is. ``gpu_gemm=True`` adds ``--xla_gpu_enable_triton_gemm=false`` to ``XLA_FLAGS`` (cuBLAS
    instead of Triton GEMMs shortens the GPU compile of a steady solve at a small warm cost); XLA reads the flag when the GPU backend starts, so call it before the first array is
    made, and a flag the user already set is kept. :func:`hartmax.solve` calls ``configure(dtype=solver.dtype)``.
    """
    from jax import config

    if dtype not in (None, "float32", "float64"):
        raise ValueError("dtype is 'float32' or 'float64'")
    if dtype == "float64" and not config.jax_enable_x64:
        enable_x64()
        logging.getLogger("hartmax").info("float64 enabled")
    if gpu_gemm and "xla_gpu_enable_triton_gemm" not in os.environ.get("XLA_FLAGS", ""):
        os.environ["XLA_FLAGS"] = (
            os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_triton_gemm=false"
        ).strip()
        logging.getLogger("hartmax").info("XLA_FLAGS gained --xla_gpu_enable_triton_gemm=false")


def _pin_matmul_precision() -> str:
    """Set ``jax_default_matmul_precision`` to ``'highest'`` if unset; return the value in effect.

    The option is part of JAX's compilation key, so functions traced before the
    pin are traced again afterwards rather than silently keeping TensorFloat-32.
    """
    from jax import config

    if config.jax_default_matmul_precision is None:
        config.update("jax_default_matmul_precision", "highest")
    _enable_default_cache(config)
    return config.jax_default_matmul_precision


def _enable_default_cache(config) -> None:
    """Keep compiled solves on disk unless the user chose otherwise, so a new process starts warm.

    Programs are shared across field values, so a new Hartmann number on the same
    mesh reuses them instead of compiling again, at some warm cost.
    Only compiles over one second are kept, in at most 2 GiB. ``HARTMAX_COMPILATION_CACHE=0``
    disables it; a path in it sets the directory. It stays off on macOS with jaxlib
    older than 0.10, which can crash reading back a large cached CPU program.
    """
    choice = os.environ.get("HARTMAX_COMPILATION_CACHE", "")
    if choice == "0" or config.jax_compilation_cache_dir or _cache_read_unsafe():
        return
    from ._programs import enable_compilation_cache

    enable_compilation_cache(choice or None, min_compile_time_secs=1.0, share_across_values=True)
    config.update("jax_compilation_cache_max_size", 2**31)


def _cache_read_unsafe() -> bool:
    import platform

    import jaxlib

    major, minor = (int(part) for part in jaxlib.__version__.split(".")[:2])
    return platform.system() == "Darwin" and (major, minor) < (0, 10)


_EXPORTS = {
    "enable_compilation_cache": ("hartmax._programs", "enable_compilation_cache"),
    "solve": ("hartmax.solver", "solve"),
    "ensemble": ("hartmax.solver", "ensemble"),
    "Problem": ("hartmax.problem", "Problem"),
    "channel": ("hartmax.problem", "channel"),
    "duct": ("hartmax.problem", "duct"),
    "fringe_duct": ("hartmax.problem", "fringe_duct"),
    "Solver": ("hartmax.solver", "Solver"),
    "Output": ("hartmax.output", "Output"),
}


def __getattr__(name: str):
    """Load a root export, ``__version__`` or a submodule on first access."""

    if name == "__version__":
        from importlib.metadata import version

        value = version("hartmax")
    elif name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        value = getattr(import_module(module_name), attr_name)
    else:
        try:
            value = import_module(f"hartmax.{name}")
        except ModuleNotFoundError as exc:
            raise AttributeError(f"module 'hartmax' has no attribute {name!r}") from exc
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return module globals plus the lazy public surface for discovery."""

    return sorted(set(globals()) | set(__all__))
