"""Convenience helper for tracing one ``mlx-lm`` generation step (freeze §9.4).

``trace_mlx_lm_step`` wraps a caller-supplied compatible model so it does not
import ``mlx_lm`` itself; it works on Windows ``mlx-cpu`` and anywhere a model
with ``named_modules()`` is available. It never touches ``mx.metal.*`` or
wired-memory APIs, so it is device-agnostic (CPU-safe on Windows/Linux, Metal
on macOS).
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
        shape = getattr(prompt_tokens, "shape", None)
        if shape is not None and len(tuple(shape)) != 2:
            raise HierarchicalTraceError(
                "prompt_tokens must be a 2D [batch, seq_len] array, got shape "
                f"{tuple(shape)}"
            )
        return prompt_tokens
    if isinstance(prompt_tokens, (list, tuple)):
        if not prompt_tokens or all(type(item) is int for item in prompt_tokens):
            raise HierarchicalTraceError(
                "prompt_tokens must be 2D [batch, seq_len] tokens; 1D or empty "
                "Python token sequences are not accepted"
            )
        if not all(
            isinstance(row, (list, tuple))
            and all(type(value) is int for value in row)
            for row in prompt_tokens
        ):
            raise HierarchicalTraceError(
                "prompt_tokens must be a 2D [batch, seq_len] sequence of integers"
            )
        array_fn = getattr(adapter, "array", None) if adapter is not None else None
        if not callable(array_fn):
            raise HierarchicalTraceError(
                "prompt_tokens sequence requires an mx.array adapter"
            )
        rows = [list(row) for row in prompt_tokens]
        int32 = getattr(adapter, "int32", None)
        try:
            if int32 is not None:
                return array_fn(rows, dtype=int32)
            return array_fn(rows)
        except Exception as exc:
            raise HierarchicalTraceError(
                "prompt_tokens must be a rectangular 2D [batch, seq_len] "
                "integer sequence"
            ) from exc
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

    ``prompt_tokens`` must be a 2D ``[batch, seq_len]`` array or nested integer
    sequence (1D token sequences are rejected). ``cache`` is passed through to
    the wrapped model when supplied. The model output is adapted to a single
    logits array before entering :func:`compile_mlx_step_trace`, so
    tuple/container returns work unchanged. This helper does not import
    ``mlx_lm``; the caller supplies a compatible model.
    """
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
