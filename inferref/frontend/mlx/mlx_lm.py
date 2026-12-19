"""Convenience helper for tracing one ``mlx-lm`` generation step (freeze §9.4).

``mlx-lm`` is POSIX-oriented: on Windows importing it fails while resolving the
POSIX-only ``resource`` module. The helper guards that import and reports a
clear installation/platform error instead of leaking a raw ``ModuleNotFoundError``.
It never touches ``mx.metal.*`` or wired-memory APIs, so it is device-agnostic
(CPU-safe on Windows/Linux, Metal on macOS).
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from inferref.frontend.mlx.hierarchical import (
    DECODER_LAYER_PATTERN,
    HierarchicalTraceError,
    compile_mlx_step_trace,
)
from inferref.ir.package import TracePackage

_MLX_LM_GUIDANCE = (
    'The mlx-lm step helper requires the optional "mlx-lm" package. Install it '
    'with: pip install "inferref[mlx-lm]" (macOS/Linux with Python >= 3.11). '
    "mlx-lm is not supported on Windows because it imports the POSIX-only "
    '"resource" module; trace an MLX model directly on Windows instead.'
)


def _require_mlx_lm() -> Any:
    try:
        import mlx_lm
    except ModuleNotFoundError as exc:
        if exc.name == "resource":
            raise ImportError(
                "mlx-lm cannot be imported on this platform: it requires the "
                'POSIX-only "resource" module (Windows is unsupported). '
                + _MLX_LM_GUIDANCE
            ) from exc
        raise ImportError(_MLX_LM_GUIDANCE) from exc
    except Exception as exc:
        raise ImportError(
            f"mlx-lm is unavailable ({type(exc).__name__}: {exc}). "
            + _MLX_LM_GUIDANCE
        ) from exc
    return mlx_lm


def _is_array(value: Any) -> bool:
    return hasattr(value, "dtype") and hasattr(value, "shape")


def _extract_single_array(output: Any) -> Any:
    """Pick the step logits array from an mlx-lm model output container."""
    if _is_array(output):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if _is_array(item):
                return item
            if isinstance(item, (tuple, list)) or getattr(item, "logits", None) is not None:
                try:
                    return _extract_single_array(item)
                except HierarchicalTraceError:
                    continue
        raise HierarchicalTraceError(
            "mlx-lm step output container contains no tensor"
        )
    logits = getattr(output, "logits", None)
    if logits is not None:
        return _extract_single_array(logits)
    return output


def _accepts_cache(model: Any) -> bool:
    try:
        signature = inspect.signature(model)
    except (TypeError, ValueError):
        return True
    parameters = signature.parameters
    if "cache" in parameters:
        return True
    return any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


class _MlxLmStepAdapter:
    """Single-array-returning wrapper that forwards ``cache`` to mlx-lm."""

    def __init__(self, model: Any, cache: Any) -> None:
        self.model = model
        self.cache = cache
        self._accepts_cache = _accepts_cache(model)

    def named_modules(self) -> list[tuple[str, Any]]:
        entries: list[tuple[str, Any]] = [("", self)]
        named_fn = getattr(self.model, "named_modules", None)
        if callable(named_fn):
            for path, module in named_fn():
                if path == "":
                    continue
                entries.append((path, module))
        else:
            entries.append(("model", self.model))
        return entries

    def __call__(self, inputs: Any) -> Any:
        if self.cache is not None and self._accepts_cache:
            output = self.model(inputs, cache=self.cache)
        else:
            output = self.model(inputs)
        return _extract_single_array(output)


def _normalise_prompt_tokens(prompt_tokens: Any, adapter: Any | None) -> Any:
    if _is_array(prompt_tokens):
        return prompt_tokens
    array_fn = getattr(adapter, "array", None) if adapter is not None else None
    if callable(array_fn) and isinstance(prompt_tokens, (list, tuple)):
        int32 = getattr(adapter, "int32", None)
        if int32 is not None:
            return array_fn(list(prompt_tokens), dtype=int32)
        return array_fn(list(prompt_tokens))
    return prompt_tokens


def trace_mlx_lm_step(
    model: Any,
    prompt_tokens: Any,
    *,
    cache: Any = None,
    output_dir: str | Path,
    step_id: str = "step",
    output_name: str = "output",
    model_name: str = "unknown",
    **kwargs: Any,
) -> TracePackage:
    """Trace one ``mlx-lm`` prefill (multi-token) or decode (single-token) step.

    ``prompt_tokens`` may be a single-token or multi-token MLX array. ``cache``
    is passed through to the wrapped model when supplied. The model output is
    adapted to a single logits array before entering
    :func:`compile_mlx_step_trace`, so tuple/container returns work unchanged.
    """
    _require_mlx_lm()
    adapter = kwargs.get("mx")
    if adapter is None:
        try:
            import mlx.core as real_mx

            adapter = real_mx
        except Exception:
            adapter = None
    tokens = _normalise_prompt_tokens(prompt_tokens, adapter)
    wrapped = _MlxLmStepAdapter(model, cache)
    kwargs.setdefault("layer_pattern", DECODER_LAYER_PATTERN)
    return compile_mlx_step_trace(
        wrapped,
        tokens,
        output_dir=output_dir,
        step_id=step_id,
        output_name=output_name,
        model_name=model_name,
        **kwargs,
    )


__all__ = ["trace_mlx_lm_step"]
