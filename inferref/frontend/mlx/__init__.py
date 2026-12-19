"""Optional MLX frontend for InferRef (freeze §9.3).

The package is import-safe without MLX installed: tracing entry points are
resolved lazily and raise a clear ``ImportError`` with installation guidance
when the real ``mlx`` package is missing. The submodules
(``hierarchical``/``convert``/``mlx_lm``) remain importable for fake-MLX unit
tests that inject a duck-typed adapter.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "HierarchicalTraceError",
    "compile_mlx_step_trace",
    "materialize_array",
    "to_numpy",
    "trace_mlx_lm_step",
]

_MLX_GUIDANCE = (
    'The MLX frontend requires the optional "mlx" package. Install it with: '
    'pip install "inferref[mlx]" (requires Python >= 3.11; on Windows/Linux '
    "this installs the mlx-cpu backend)."
)


def _require_mlx() -> Any:
    try:
        import mlx.core as mx
    except Exception as exc:
        raise ImportError(_MLX_GUIDANCE) from exc
    return mx


def __getattr__(name: str) -> Any:
    if name in ("compile_mlx_step_trace", "HierarchicalTraceError"):
        _require_mlx()
        from inferref.frontend.mlx import hierarchical

        return getattr(hierarchical, name)
    if name == "trace_mlx_lm_step":
        _require_mlx()
        from inferref.frontend.mlx import mlx_lm

        return mlx_lm.trace_mlx_lm_step
    if name in ("to_numpy", "materialize_array"):
        from inferref.frontend.mlx import convert

        return getattr(convert, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
