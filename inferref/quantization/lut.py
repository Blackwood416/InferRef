"""Generalized LUT codebook/block semantics for ``lut-q2/v1`` and ``lut-q4/v1``."""

from __future__ import annotations

import numpy as np

from inferref.quantization.spec import LUT_SCHEMES, QuantizationError, QuantizationSpec


def lut_parameters(spec: QuantizationSpec, values):
    """Validate and return the float32 block scales and codebook."""
    from inferref.quantization.reference import _parameter

    if not isinstance(spec, QuantizationSpec) or spec.scheme not in LUT_SCHEMES:
        raise QuantizationError("LUT quantization requires lut-q2/v1 or lut-q4/v1")
    if spec.zero_point_value_id is not None or spec.codebook_value_id is None:
        raise QuantizationError("LUT quantization requires a codebook and no zero point")
    length = spec.codebook_length
    assert length is not None
    scale = _parameter(values, spec.scale_value_id, "float32", spec.parameter_shape, "block scale")
    if not np.all(np.isfinite(scale)):
        raise QuantizationError("LUT block scales must be finite")
    book = _parameter(values, spec.codebook_value_id, "float32", (length,), "codebook")
    if not np.all(np.isfinite(book)):
        raise QuantizationError("LUT codebook must contain only finite values")
    return scale, book


def dequantize_lut(codes, spec: QuantizationSpec, *, values) -> np.ndarray:
    """Decode LUT codes as ``float32(codebook[code]) * float32(scale[block])``.

    Blocks are flattened row-major with ``block = flat_index // group_size``.
    Overflow and out-of-range codes fail closed.
    """
    from inferref.quantization.reference import _tensor

    scale, book = lut_parameters(spec, values)
    raw = _tensor(codes, spec.storage_dtype, spec.logical_shape, "LUT codes")
    low, high = spec.code_range
    if np.any(raw < low) or np.any(raw > high):
        raise QuantizationError("LUT codes outside storage range")
    group_size = spec.group_size
    assert group_size is not None
    flat = np.asarray(book[raw.reshape(-1)], dtype=np.float32)
    full_blocks, rem = divmod(flat.size, group_size)
    split = full_blocks * group_size
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            if full_blocks:
                blocks = flat[:split].reshape(full_blocks, group_size)
                blocks *= scale[:full_blocks, None]
            if rem:
                flat[split:] *= scale[full_blocks]
    except FloatingPointError:
        raise QuantizationError("LUT dequantization overflow in float32") from None
    return flat.reshape(spec.logical_shape)
