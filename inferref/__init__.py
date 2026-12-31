"""InferRef — reference tracing, testcase extraction and numerical comparison.

The top-level package deliberately imports only the stdlib-based IR layer.
:func:`trace` is resolved lazily so that ``import inferref`` works in an
environment without PyTorch (Trace IR v0.1 acceptance criterion #10).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from inferref.errors import InferRefError
from inferref.ir.package import TracePackage
from inferref.ir.version import (
    FORMAT,
    FORMAT_VERSION,
    INFERREF_VERSION,
    TENSOR_FORMAT_VERSION,
)

if TYPE_CHECKING:
    from inferref.frontend.pytorch.session import TraceSession

__version__ = INFERREF_VERSION

__all__ = [
    "FORMAT",
    "FORMAT_VERSION",
    "INFERREF_VERSION",
    "TENSOR_FORMAT_VERSION",
    "InferRefError",
    "TracePackage",
    "TraceSession",
    "__version__",
    "load_trace",
    "trace",
]


def load_trace(path: str | Path) -> TracePackage:
    """Load a trace package from ``path``. Requires no framework."""
    return TracePackage.load(path)


def trace(
    output: str | Path = "trace/",
    *,
    scope: str | None = None,
    exclude: Iterable[str] = (),
    capture_tensors: str = "metadata",
    source_map: bool = True,
    module_map: bool = True,
    semantic_analysis: bool = False,
    embed_source_text: bool = False,
    path_mode: str = "relative",
    max_ops: int | None = None,
    max_capture_elements: int = 0,
    model_name: str = "unknown",
    seed: int | None = None,
    device: str | None = None,
) -> TraceSession:
    """Trace a PyTorch execution (SPEC §54).

    ::

        with inferref.trace(output="trace/", scope="model.layers.0"):
            output = model(**inputs)

    Requires the ``torch`` extra.
    """
    from inferref.frontend.pytorch.session import trace as _trace

    return _trace(
        output=output,
        scope=scope,
        exclude=exclude,
        capture_tensors=capture_tensors,
        source_map=source_map,
        module_map=module_map,
        semantic_analysis=semantic_analysis,
        embed_source_text=embed_source_text,
        path_mode=path_mode,
        max_ops=max_ops,
        max_capture_elements=max_capture_elements,
        model_name=model_name,
        seed=seed,
        device=device,
    )


def __getattr__(name: str) -> Any:
    # Lazy re-export so `inferref.TraceSession` works without eagerly importing torch.
    if name == "TraceSession":
        from inferref.frontend.pytorch.session import TraceSession

        return TraceSession
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
