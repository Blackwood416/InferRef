"""Numpy-only quantized KV-cache and GQA attention reference semantics.

Implements the Wave 1 freeze in ``docs/spec/InferRef_0.13_KV_Cache_Contract.md``:
rank-4 quantized caches with explicit ``QuantizationSpec`` descriptors,
quantize-then-store appends, dequantized float32 views, GQA head expansion and
float32 attention accumulation with a single output cast. No Torch import is
required or permitted on this path.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from inferref.quantization.reference import _parameter, _tensor, dequantize
from inferref.quantization.spec import FP8_SCHEMES, QuantizationError, QuantizationSpec
from inferref.tensor import codec
from inferref.tensor.codec import TensorView
from inferref.tensor.dtype_numpy import (
    bfloat16_bytes_to_float32,
    float8_bytes_to_float32,
    float32_to_bfloat16_bytes,
    numpy_dtype_for,
)

KV_CACHE_SCHEMES = frozenset({"affine-int8/v1", "scaled-fp8-e4m3fn/v1"})
KV_FLOAT_DTYPES = frozenset({"float16", "bfloat16", "float32"})
_E4M3FN_MAX = np.float32(448.0)
_E4M3FN_MAX_CODE = 0x7E


def encode_e4m3fn(values: np.ndarray) -> np.ndarray:
    """Encode finite float32 values to E4M3FN uint8 bit patterns.

    Rounding is nearest-even with saturation to the finite E4M3FN range
    ``[-448, 448]``. NaN/Inf inputs are rejected; signed zero is preserved.
    """
    if not isinstance(values, np.ndarray) or values.dtype != np.dtype("float32"):
        raise QuantizationError("encode_e4m3fn requires a float32 numpy array")
    if not np.all(np.isfinite(values)):
        raise QuantizationError("encode_e4m3fn rejects NaN and Inf values")
    clamped = np.clip(values, -_E4M3FN_MAX, _E4M3FN_MAX).astype(np.float32, copy=False)
    magnitude = np.abs(clamped)
    sign = np.signbit(clamped)
    codes = np.zeros(magnitude.shape, dtype=np.uint8)
    nonzero = magnitude > np.float32(0.0)
    if np.any(nonzero):
        magnitudes = magnitude[nonzero]
        fraction, exponent = np.frexp(magnitudes)
        fraction = fraction.astype(np.float32, copy=False)
        exponent_field = exponent.astype(np.int32) + 6
        subnormal = exponent_field <= 0
        sub_codes = np.rint(magnitudes * np.float32(512.0)).astype(np.int32)
        sub_codes = np.clip(sub_codes, 0, 8)
        normal = ~subnormal
        normal_codes = np.zeros(fraction.shape, dtype=np.int32)
        if np.any(normal):
            normal_exponent = exponent_field[normal].copy()
            mantissa = np.rint(
                fraction[normal] * np.float32(16.0) - np.float32(8.0)
            ).astype(np.int32)
            carry = mantissa >= 8
            mantissa[carry] = 0
            normal_exponent[carry] += 1
            too_large = (normal_exponent > 15) | (
                (normal_exponent == 15) & (mantissa > 6)
            )
            code = (normal_exponent << 3) | mantissa
            normal_codes[normal] = np.where(too_large, _E4M3FN_MAX_CODE, code)
        merged = np.where(subnormal, sub_codes, normal_codes)
        merged = np.clip(merged, 0, _E4M3FN_MAX_CODE)
        codes[nonzero] = merged.astype(np.uint8)
    negative = np.where(sign, np.uint8(0x80), np.uint8(0))
    return np.asarray(codes | negative, dtype=np.uint8)


def _validate_kv_spec(spec: Any, label: str) -> QuantizationSpec:
    if not isinstance(spec, QuantizationSpec):
        raise QuantizationError(f"{label} requires an explicit QuantizationSpec")
    if spec.scheme not in KV_CACHE_SCHEMES:
        raise QuantizationError(
            f"{label} must use affine-int8/v1 or scaled-fp8-e4m3fn/v1"
        )
    if len(spec.logical_shape) != 4:
        raise QuantizationError(
            f"{label} must be rank 4 [batch, kv_heads, capacity, head_dim]"
        )
    if spec.granularity == "per_tensor":
        return spec
    if spec.granularity == "per_axis":
        if spec.axis not in (1, 2):
            raise QuantizationError(f"{label} per_axis requires axis 1 or 2")
        return spec
    if spec.granularity == "per_group":
        if spec.axis != 3 or spec.group_size is None:
            raise QuantizationError(
                f"{label} per_group requires axis 3 and group_size >= 1"
            )
        return spec
    raise QuantizationError(
        f"{label} has unsupported KV granularity {spec.granularity!r}"
    )


def _raw_parameters(
    spec: QuantizationSpec, values: Mapping[int, TensorView], label: str
) -> tuple[np.ndarray, np.ndarray | None]:
    scale = _parameter(
        values, spec.scale_value_id, "float32", spec.parameter_shape, f"{label} scale"
    )
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise QuantizationError("scale values must be finite and strictly positive")
    zero: np.ndarray | None = None
    if spec.scheme == "affine-int8/v1" and spec.zero_point_value_id is not None:
        zero = _parameter(
            values,
            spec.zero_point_value_id,
            spec.zero_point_dtype,
            spec.parameter_shape,
            f"{label} zero point",
        )
        if np.any(zero < -128) or np.any(zero > 127):
            raise QuantizationError("zero point outside storage code range")
    elif spec.zero_point_value_id is not None:
        raise QuantizationError("scaled FP8 requires a null zero point")
    return scale, zero


def _tensor_from_array(array: np.ndarray, dtype: str, shape: tuple[int, ...]) -> TensorView:
    shape_tuple = tuple(int(d) for d in shape)
    contiguous = np.ascontiguousarray(array, dtype=numpy_dtype_for(dtype)).reshape(shape_tuple)
    return TensorView(
        dtype=dtype,
        shape=shape_tuple,
        stride=codec.contiguous_stride(shape_tuple),
        storage_offset=0,
        data=contiguous,
        flags=codec.FLAG_CANONICAL_CONTIGUOUS,
    )


def _reduce_max_per_parameter(values: np.ndarray, spec: QuantizationSpec) -> np.ndarray:
    if spec.granularity == "per_tensor":
        return np.max(values)
    if spec.granularity == "per_axis":
        if spec.axis == 1:
            return np.max(values, axis=(0, 2, 3))
        return np.max(values, axis=(0, 1, 3))
    assert spec.group_size is not None
    batch, heads, seq_len, head_dim = values.shape
    group_size = spec.group_size
    full_groups, remainder = divmod(head_dim, group_size)
    if remainder == 0:
        return np.max(
            values.reshape(batch, heads, seq_len, full_groups, group_size), axis=4
        )
    groups = full_groups + 1
    out = np.empty((batch, heads, seq_len, groups), dtype=values.dtype)
    if full_groups > 0:
        full_end = full_groups * group_size
        out[..., :full_groups] = np.max(
            values[..., :full_end].reshape(
                batch, heads, seq_len, full_groups, group_size
            ),
            axis=4,
        )
    out[..., full_groups] = np.max(values[..., full_groups * group_size :], axis=3)
    return out


def _validate_quantized_cache(
    raw: np.ndarray,
    spec: QuantizationSpec,
    values: Mapping[int, TensorView],
    label: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Validate input cache codes, parameters, and float32 dequantization bounds."""
    if spec.scheme in FP8_SCHEMES and spec.codebook_value_id is not None:
        raise QuantizationError("scaled FP8 supports only symmetric scale multiplication")
    scale, zero = _raw_parameters(spec, values, label)
    if spec.scheme in FP8_SCHEMES:
        if np.any((raw & np.uint8(0x7F)) == np.uint8(0x7F)):
            raise QuantizationError("FP8 codes must decode to finite values")
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            safe = bool(np.isfinite(_E4M3FN_MAX * np.float32(np.max(scale))))
        if not safe:
            max_mag = _reduce_max_per_parameter(raw & np.uint8(0x7F), spec)
            max_decoded = float8_bytes_to_float32(max_mag, "float8_e4m3fn")
            try:
                with np.errstate(over="raise", invalid="raise", under="ignore"):
                    bound = np.asarray(max_decoded * scale, dtype=np.float32)
            except FloatingPointError:
                raise QuantizationError("FP8 dequantization overflow in float32") from None
            if not np.all(np.isfinite(bound)):
                raise QuantizationError("FP8 dequantization overflow in float32")
    else:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            safe = bool(np.isfinite(np.float32(255.0) * np.float32(np.max(scale))))
        if not safe:
            raw_i16 = raw.astype(np.int16)
            if zero is None:
                abs_diff = np.abs(raw_i16)
            else:
                _batch, heads, capacity, head_dim = spec.logical_shape
                if spec.granularity == "per_tensor":
                    zero_b = zero.reshape(())
                elif spec.granularity == "per_axis":
                    if spec.axis == 1:
                        zero_b = zero.reshape((1, heads, 1, 1))
                    else:
                        zero_b = zero.reshape((1, 1, capacity, 1))
                else:
                    assert spec.group_size is not None
                    indices = np.arange(head_dim, dtype=np.int64) // spec.group_size
                    zero_b = np.take(zero, indices, axis=3)
                abs_diff = np.abs(raw_i16 - zero_b.astype(np.int16))
            max_diff = _reduce_max_per_parameter(abs_diff, spec)
            try:
                with np.errstate(over="raise", invalid="raise", under="ignore"):
                    bound = np.asarray(max_diff.astype(np.float32) * scale, dtype=np.float32)
            except FloatingPointError:
                raise QuantizationError("dequantization overflow in float32") from None
            if not np.all(np.isfinite(bound)):
                raise QuantizationError("dequantization overflow in float32")
    return scale, zero


def _validate_slice_overflow(
    codes: np.ndarray,
    spec: QuantizationSpec,
    scale_new: np.ndarray,
    zero_new: np.ndarray,
) -> None:
    """Ensure newly quantized slice cannot overflow float32 when dequantized."""
    max_factor = _E4M3FN_MAX if spec.scheme in FP8_SCHEMES else np.float32(255.0)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if bool(np.isfinite(max_factor * np.float32(np.max(scale_new)))):
            return
    if spec.scheme in FP8_SCHEMES:
        decoded = float8_bytes_to_float32(codes, "float8_e4m3fn")
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                result = np.asarray(decoded * scale_new, dtype=np.float32)
        except FloatingPointError:
            raise QuantizationError("FP8 dequantization overflow in float32") from None
        if not np.all(np.isfinite(result)):
            raise QuantizationError("FP8 dequantization overflow in float32")
    else:
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                result = np.asarray(
                    (codes.astype(np.float32) - zero_new.astype(np.float32, copy=False))
                    * scale_new,
                    dtype=np.float32,
                )
        except FloatingPointError:
            raise QuantizationError("dequantization overflow in float32") from None
        if not np.all(np.isfinite(result)):
            raise QuantizationError("dequantization overflow in float32")


def _float_input(value: Any, label: str) -> tuple[np.ndarray, str]:
    if isinstance(value, TensorView):
        dtype = value.dtype
        if dtype not in KV_FLOAT_DTYPES:
            raise QuantizationError(
                f"{label} must have dtype float16, bfloat16, or float32"
            )
        data = value.data
        if (
            not isinstance(data, np.ndarray)
            or data.dtype != numpy_dtype_for(dtype)
            or data.shape != value.shape
        ):
            raise QuantizationError(f"{label} carrier dtype/shape does not match its metadata")
        array = (
            bfloat16_bytes_to_float32(data)
            if dtype == "bfloat16"
            else data.astype(np.float32)
        )
    elif isinstance(value, np.ndarray):
        if value.dtype == np.dtype("float16"):
            dtype = "float16"
        elif value.dtype == np.dtype("float32"):
            dtype = "float32"
        else:
            raise QuantizationError(
                f"{label} must be float16/bfloat16/float32 (bfloat16 requires a TensorView)"
            )
        array = value.astype(np.float32)
    else:
        raise QuantizationError(f"{label} must be a TensorView or numpy array")
    if not np.all(np.isfinite(array)):
        raise QuantizationError(f"{label} must contain only finite values")
    return array, dtype


def _scalar_position(value: Any) -> int:
    if isinstance(value, TensorView):
        if value.dtype not in ("int32", "int64"):
            raise QuantizationError("position must have dtype int32 or int64")
        if value.numel != 1:
            raise QuantizationError("position must be a scalar tensor containing one value")
        data = value.data
        if (
            not isinstance(data, np.ndarray)
            or data.dtype != numpy_dtype_for(value.dtype)
            or data.shape != value.shape
            or data.size != 1
        ):
            raise QuantizationError("position carrier dtype/shape does not match its metadata")
        return int(data.reshape(-1)[0])
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise QuantizationError("position must be a scalar tensor containing one value")
        if value.dtype not in (np.dtype("int32"), np.dtype("int64")):
            raise QuantizationError("position must have dtype int32 or int64")
        return int(value.reshape(-1)[0])
    raise QuantizationError("position must be a scalar int32/int64 tensor, not a Python int")


def _scalar_scale(value: Any) -> np.float32:
    if isinstance(value, TensorView):
        if value.numel != 1:
            raise QuantizationError("scale must be a scalar tensor containing one value")
        if value.dtype not in (*KV_FLOAT_DTYPES, "float64"):
            raise QuantizationError("scale must be float16, bfloat16, float32, or float64")
        data = value.data
        if (
            not isinstance(data, np.ndarray)
            or data.dtype != numpy_dtype_for(value.dtype)
            or data.shape != value.shape
            or data.size != 1
        ):
            raise QuantizationError("scale carrier dtype/shape does not match its metadata")
        decoded = (
            bfloat16_bytes_to_float32(data)
            if value.dtype == "bfloat16"
            else data.astype(np.float32)
        )
        scalar = np.float32(decoded.reshape(-1)[0])
    elif isinstance(value, np.ndarray):
        if value.size != 1:
            raise QuantizationError("scale must be a scalar tensor containing one value")
        if value.dtype.kind != "f":
            raise QuantizationError("scale must be a floating scalar")
        scalar = np.float32(value.reshape(-1)[0])
    elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    ):
        scalar = np.float32(value)
    else:
        raise QuantizationError("scale must be a scalar tensor or real number")
    if not np.isfinite(scalar):
        raise QuantizationError("scale must be finite")
    return scalar


def _broadcastable_to(shape: tuple[int, ...], target: tuple[int, ...]) -> bool:
    if len(shape) > len(target):
        return False
    offset = len(target) - len(shape)
    for index, dim in enumerate(shape):
        target_dim = target[offset + index]
        if dim != 1 and dim != target_dim:
            return False
    return True


def _mask_array(value: Any, target_shape: tuple[int, ...]) -> np.ndarray:
    if isinstance(value, TensorView):
        if value.dtype != "bool":
            raise QuantizationError("attention_mask must have dtype bool")
        data = value.data
        if (
            not isinstance(data, np.ndarray)
            or data.dtype != numpy_dtype_for("bool")
            or data.shape != value.shape
        ):
            raise QuantizationError("attention_mask carrier dtype/shape does not match its metadata")
        array = data
    elif isinstance(value, np.ndarray):
        if value.dtype != np.dtype("bool"):
            raise QuantizationError("attention_mask must have dtype bool")
        array = value
    else:
        raise QuantizationError("attention_mask must be a bool TensorView or numpy array")
    if not _broadcastable_to(array.shape, target_shape):
        raise QuantizationError(
            f"attention_mask shape {array.shape} is not broadcastable to {target_shape}"
        )
    return np.broadcast_to(array, target_shape)


def _expand_new_parameters(
    raw: np.ndarray,
    spec: QuantizationSpec,
    position: int,
    new_tokens: int,
    cache_shape: tuple[int, int, int, int],
) -> np.ndarray:
    batch, heads, _, head_dim = cache_shape
    target = (batch, heads, new_tokens, head_dim)
    if spec.granularity == "per_tensor":
        return np.broadcast_to(raw.reshape(()), target)
    if spec.granularity == "per_axis":
        if spec.axis == 1:
            return np.broadcast_to(raw.reshape((1, heads, 1, 1)), target)
        sliced = raw[position : position + new_tokens]
        return np.broadcast_to(sliced.reshape((1, 1, new_tokens, 1)), target)
    assert spec.group_size is not None
    sliced = raw[:, :, position : position + new_tokens, :]
    indices = np.arange(head_dim, dtype=np.int64) // spec.group_size
    return np.broadcast_to(np.take(sliced, indices, axis=3), target)


def _quantize_values(
    source: np.ndarray,
    spec: QuantizationSpec,
    scale: np.ndarray,
    zero: np.ndarray,
) -> np.ndarray:
    with np.errstate(over="ignore", invalid="raise", divide="raise", under="ignore"):
        scaled = source / scale
    if spec.scheme in FP8_SCHEMES:
        clamped = np.clip(scaled, -_E4M3FN_MAX, _E4M3FN_MAX).astype(
            np.float32, copy=False
        )
        return encode_e4m3fn(clamped)
    with np.errstate(over="ignore", invalid="raise", under="ignore"):
        rounded = np.rint(scaled)
        codes = np.clip(rounded + zero, -128, 127)
    return np.asarray(codes, dtype=np.int8)


def _dynamic_slice(
    source: np.ndarray,
    spec: QuantizationSpec,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Recompute dynamic per-token or per-group parameters for new tokens."""
    if spec.granularity == "per_axis":
        reduce_axes = (0, 1, 3)
        if spec.scheme in FP8_SCHEMES:
            maximum = np.max(np.abs(source), axis=reduce_axes)
            scale = np.where(
                maximum > 0,
                maximum / np.float32(448.0),
                np.float32(1.0),
            ).astype(np.float32)
            zero = None
        elif spec.zero_point_value_id is None:
            maximum = np.max(np.abs(source), axis=reduce_axes)
            scale = np.where(
                maximum > 0,
                maximum / np.float32(127.0),
                np.float32(1.0),
            ).astype(np.float32)
            zero = None
        else:
            maximum = np.max(source, axis=reduce_axes)
            minimum = np.min(source, axis=reduce_axes)
            span = maximum - minimum
            scale = np.where(
                span > 0,
                span / np.float32(255.0),
                np.float32(1.0),
            ).astype(np.float32)
            with np.errstate(over="ignore", invalid="raise", divide="raise", under="ignore"):
                rounded = np.rint(np.float32(-128.0) - minimum / scale)
            zero = np.clip(rounded, -128, 127).astype(np.int8)
    else:
        assert spec.granularity == "per_group" and spec.group_size is not None
        batch, heads, new_tokens, head_dim = source.shape
        group_size = spec.group_size
        full_groups, remainder = divmod(head_dim, group_size)
        groups = spec.parameter_shape[3]
        if spec.scheme in FP8_SCHEMES or spec.zero_point_value_id is None:
            divisor = np.float32(448.0) if spec.scheme in FP8_SCHEMES else np.float32(127.0)
            if remainder == 0:
                maximum = np.max(
                    np.abs(source.reshape(batch, heads, new_tokens, full_groups, group_size)),
                    axis=4,
                )
            else:
                maximum = np.empty((batch, heads, new_tokens, groups), dtype=np.float32)
                if full_groups > 0:
                    full_end = full_groups * group_size
                    maximum[..., :full_groups] = np.max(
                        np.abs(
                            source[..., :full_end].reshape(
                                batch, heads, new_tokens, full_groups, group_size
                            )
                        ),
                        axis=4,
                    )
                maximum[..., full_groups] = np.max(
                    np.abs(source[..., full_groups * group_size :]), axis=3
                )
            scale = np.where(
                maximum > 0,
                maximum / divisor,
                np.float32(1.0),
            ).astype(np.float32)
            zero = None
        else:
            if remainder == 0:
                reshaped = source.reshape(batch, heads, new_tokens, full_groups, group_size)
                maximum = np.max(reshaped, axis=4)
                minimum = np.min(reshaped, axis=4)
            else:
                maximum = np.empty((batch, heads, new_tokens, groups), dtype=np.float32)
                minimum = np.empty((batch, heads, new_tokens, groups), dtype=np.float32)
                if full_groups > 0:
                    full_end = full_groups * group_size
                    reshaped = source[..., :full_end].reshape(
                        batch, heads, new_tokens, full_groups, group_size
                    )
                    maximum[..., :full_groups] = np.max(reshaped, axis=4)
                    minimum[..., :full_groups] = np.min(reshaped, axis=4)
                tail = source[..., full_groups * group_size :]
                maximum[..., full_groups] = np.max(tail, axis=3)
                minimum[..., full_groups] = np.min(tail, axis=3)
            span = maximum - minimum
            scale = np.where(
                span > 0,
                span / np.float32(255.0),
                np.float32(1.0),
            ).astype(np.float32)
            with np.errstate(
                over="ignore", invalid="raise", divide="raise", under="ignore"
            ):
                rounded = np.rint(np.float32(-128.0) - minimum / scale)
            zero = np.clip(rounded, -128, 127).astype(np.int8)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise QuantizationError("dynamic scale must be finite and strictly positive")
    return scale, zero


def _effective_parameters(
    spec: QuantizationSpec,
    scale_raw: np.ndarray,
    zero_raw: np.ndarray | None,
    source: np.ndarray,
    position: int,
    new_tokens: int,
    dynamic_parameters: bool,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    dynamic_granularity = spec.granularity == "per_group" or (
        spec.granularity == "per_axis" and spec.axis == 2
    )
    if not (dynamic_parameters and dynamic_granularity):
        return scale_raw, zero_raw, False
    scale_effective = scale_raw.copy()
    zero_effective = None if zero_raw is None else zero_raw.copy()
    new_scale, new_zero = _dynamic_slice(source, spec)
    if spec.granularity == "per_group":
        scale_effective[:, :, position : position + new_tokens, :] = new_scale
        if zero_effective is not None:
            assert new_zero is not None
            zero_effective[:, :, position : position + new_tokens, :] = new_zero
    else:
        scale_effective[position : position + new_tokens] = new_scale
        if zero_effective is not None:
            assert new_zero is not None
            zero_effective[position : position + new_tokens] = new_zero
    return scale_effective, zero_effective, True


def _provided_value_ids(
    output_value_ids: Mapping[str, int] | None,
    explicit: Mapping[str, int | None],
) -> dict[str, int]:
    allowed = {"scale_k", "scale_v", "zero_point_k", "zero_point_v"}
    provided: dict[str, int] = {}
    if output_value_ids is not None:
        if not isinstance(output_value_ids, Mapping):
            raise QuantizationError("output_value_ids must be a mapping")
        unknown = set(output_value_ids) - allowed
        if unknown:
            raise QuantizationError(
                f"unknown output_value_ids role(s): {sorted(unknown, key=str)}"
            )
        for role, value_id in output_value_ids.items():
            if type(value_id) is not int or value_id < 0:
                raise QuantizationError(
                    f"output_value_ids[{role!r}] must be a non-negative integer"
                )
            provided[role] = value_id
    for role, explicit_id in explicit.items():
        if explicit_id is None:
            continue
        if type(explicit_id) is not int or explicit_id < 0:
            raise QuantizationError(
                f"{role}_value_id must be a non-negative integer"
            )
        if role in provided and provided[role] != explicit_id:
            raise QuantizationError(
                f"conflicting value IDs supplied for {role}"
            )
        provided[role] = explicit_id
    if len(set(provided.values())) != len(provided):
        raise QuantizationError("output parameter value IDs must be distinct")
    return provided


@dataclass(frozen=True, init=False)
class QuantizedAppendResult:
    """Outputs of :func:`quantized_append_reference`."""

    cache_k_out: TensorView
    cache_v_out: TensorView
    spec_k_out: QuantizationSpec
    spec_v_out: QuantizationSpec
    scale_k_out: TensorView
    scale_v_out: TensorView
    zero_point_k_out: TensorView | None
    zero_point_v_out: TensorView | None
    scale_k_value_id: int
    scale_v_value_id: int
    zero_point_k_value_id: int | None
    zero_point_v_value_id: int | None
    values_out: Mapping[int, TensorView]
    _dequantized_k: np.ndarray | None = field(default=None, repr=False, compare=False)
    _dequantized_v: np.ndarray | None = field(default=None, repr=False, compare=False)

    def __init__(
        self,
        cache_k_out: TensorView,
        cache_v_out: TensorView,
        spec_k_out: QuantizationSpec,
        spec_v_out: QuantizationSpec,
        scale_k_out: TensorView,
        scale_v_out: TensorView,
        zero_point_k_out: TensorView | None,
        zero_point_v_out: TensorView | None,
        scale_k_value_id: int,
        scale_v_value_id: int,
        zero_point_k_value_id: int | None,
        zero_point_v_value_id: int | None,
        values_out: Mapping[int, TensorView],
        dequantized_k: np.ndarray | None = None,
        dequantized_v: np.ndarray | None = None,
    ) -> None:
        object.__setattr__(self, "cache_k_out", cache_k_out)
        object.__setattr__(self, "cache_v_out", cache_v_out)
        object.__setattr__(self, "spec_k_out", spec_k_out)
        object.__setattr__(self, "spec_v_out", spec_v_out)
        object.__setattr__(self, "scale_k_out", scale_k_out)
        object.__setattr__(self, "scale_v_out", scale_v_out)
        object.__setattr__(self, "zero_point_k_out", zero_point_k_out)
        object.__setattr__(self, "zero_point_v_out", zero_point_v_out)
        object.__setattr__(self, "scale_k_value_id", scale_k_value_id)
        object.__setattr__(self, "scale_v_value_id", scale_v_value_id)
        object.__setattr__(self, "zero_point_k_value_id", zero_point_k_value_id)
        object.__setattr__(self, "zero_point_v_value_id", zero_point_v_value_id)
        object.__setattr__(self, "values_out", values_out)
        object.__setattr__(self, "_dequantized_k", dequantized_k)
        object.__setattr__(self, "_dequantized_v", dequantized_v)

    @property
    def dequantized_k(self) -> np.ndarray:
        cached = self._dequantized_k
        if cached is None:
            cached = dequantize(
                self.cache_k_out, self.spec_k_out, values=self.values_out
            )
            object.__setattr__(self, "_dequantized_k", cached)
        return cached

    @property
    def dequantized_v(self) -> np.ndarray:
        cached = self._dequantized_v
        if cached is None:
            cached = dequantize(
                self.cache_v_out, self.spec_v_out, values=self.values_out
            )
            object.__setattr__(self, "_dequantized_v", cached)
        return cached

    @property
    def cache_k_dequantized(self) -> np.ndarray:
        return self.dequantized_k

    @property
    def cache_v_dequantized(self) -> np.ndarray:
        return self.dequantized_v


def quantized_append_reference(
    cache_k_in: TensorView,
    cache_v_in: TensorView,
    new_k: TensorView | np.ndarray,
    new_v: TensorView | np.ndarray,
    position: TensorView | np.ndarray,
    spec_k: QuantizationSpec | None = None,
    spec_v: QuantizationSpec | None = None,
    *,
    values: Mapping[int, TensorView],
    dynamic_parameters: bool = False,
    output_value_ids: Mapping[str, int] | None = None,
    scale_k_value_id: int | None = None,
    scale_v_value_id: int | None = None,
    zero_point_k_value_id: int | None = None,
    zero_point_v_value_id: int | None = None,
) -> QuantizedAppendResult:
    """Append new K/V tokens into quantized rank-4 caches at ``position``.

    Input caches are ``[batch, kv_heads, capacity, head_dim]`` and new tokens
    are ``[batch, kv_heads, new_tokens, head_dim]``. Untouched slots are copied
    byte-for-byte. Dynamic per-token/per-group parameters recompute only the
    new-token slice and preserve every other slice.
    """
    spec_k = _validate_kv_spec(spec_k, "cache_k_in")
    spec_v = _validate_kv_spec(spec_v, "cache_v_in")
    cache_shape = spec_k.logical_shape
    if spec_v.logical_shape != cache_shape:
        raise QuantizationError("cache_k_in and cache_v_in shapes must match")
    if any(dim <= 0 for dim in cache_shape):
        raise QuantizationError(
            "cache batch, kv_heads, capacity, and head_dim must be positive"
        )
    batch, heads, capacity, head_dim = cache_shape
    cache_k_raw = _tensor(cache_k_in, spec_k.storage_dtype, cache_shape, "cache_k_in")
    cache_v_raw = _tensor(cache_v_in, spec_v.storage_dtype, cache_shape, "cache_v_in")

    # Step 2 of the freeze: validate input codes, parameters, and float32
    # dequantization bounds before any slot is written without allocating
    # discarded full-cache float32 arrays.
    scale_k_raw, zero_k_raw = _validate_quantized_cache(
        cache_k_raw, spec_k, values, "cache_k_in"
    )
    scale_v_raw, zero_v_raw = _validate_quantized_cache(
        cache_v_raw, spec_v, values, "cache_v_in"
    )

    new_k_array, new_k_dtype = _float_input(new_k, "new_k")
    new_v_array, new_v_dtype = _float_input(new_v, "new_v")
    if new_k_dtype != new_v_dtype:
        raise QuantizationError("new_k and new_v must have the same dtype")
    if new_k_array.ndim != 4 or new_v_array.ndim != 4:
        raise QuantizationError("new_k and new_v must be rank 4")
    if new_k_array.shape != new_v_array.shape:
        raise QuantizationError("new_k and new_v shapes must match")
    if new_k_array.shape[0] != batch or new_k_array.shape[1] != heads or new_k_array.shape[3] != head_dim:
        raise QuantizationError(
            "new_k/new_v batch, kv_heads, and head_dim must match the cache"
        )
    new_tokens = new_k_array.shape[2]
    if new_tokens <= 0:
        raise QuantizationError("new_tokens must be positive")
    if new_tokens > capacity:
        raise QuantizationError("new_tokens must not exceed cache capacity")
    index = _scalar_position(position)
    if index < 0 or index > capacity - new_tokens:
        raise QuantizationError(
            f"position must satisfy 0 <= position <= capacity - new_tokens ({capacity - new_tokens})"
        )

    scale_k_eff, zero_k_eff, changed_k = _effective_parameters(
        spec_k,
        scale_k_raw,
        zero_k_raw,
        new_k_array,
        index,
        new_tokens,
        dynamic_parameters,
    )
    scale_v_eff, zero_v_eff, changed_v = _effective_parameters(
        spec_v,
        scale_v_raw,
        zero_v_raw,
        new_v_array,
        index,
        new_tokens,
        dynamic_parameters,
    )

    cache_dims = (batch, heads, capacity, head_dim)
    scale_k_new = _expand_new_parameters(
        scale_k_eff, spec_k, index, new_tokens, cache_dims
    )
    zero_k_new = (
        np.zeros((batch, heads, new_tokens, head_dim), dtype=np.float32)
        if zero_k_eff is None
        else _expand_new_parameters(zero_k_eff, spec_k, index, new_tokens, cache_dims)
    )
    scale_v_new = _expand_new_parameters(
        scale_v_eff, spec_v, index, new_tokens, cache_dims
    )
    zero_v_new = (
        np.zeros((batch, heads, new_tokens, head_dim), dtype=np.float32)
        if zero_v_eff is None
        else _expand_new_parameters(zero_v_eff, spec_v, index, new_tokens, cache_dims)
    )
    new_k_codes = _quantize_values(new_k_array, spec_k, scale_k_new, zero_k_new)
    new_v_codes = _quantize_values(new_v_array, spec_v, scale_v_new, zero_v_new)
    _validate_slice_overflow(new_k_codes, spec_k, scale_k_new, zero_k_new)
    _validate_slice_overflow(new_v_codes, spec_v, scale_v_new, zero_v_new)

    cache_k_out_data = np.array(cache_k_raw, copy=True)
    cache_v_out_data = np.array(cache_v_raw, copy=True)
    cache_k_out_data[:, :, index : index + new_tokens, :] = new_k_codes
    cache_v_out_data[:, :, index : index + new_tokens, :] = new_v_codes
    cache_k_out = _tensor_from_array(cache_k_out_data, spec_k.storage_dtype, cache_shape)
    cache_v_out = _tensor_from_array(cache_v_out_data, spec_v.storage_dtype, cache_shape)

    provided = _provided_value_ids(
        output_value_ids,
        {
            "scale_k": scale_k_value_id,
            "scale_v": scale_v_value_id,
            "zero_point_k": zero_point_k_value_id,
            "zero_point_v": zero_point_v_value_id,
        },
    )
    changed_roles: set[str] = set()
    if changed_k:
        changed_roles.add("scale_k")
        if spec_k.zero_point_value_id is not None:
            changed_roles.add("zero_point_k")
    if changed_v:
        changed_roles.add("scale_v")
        if spec_v.zero_point_value_id is not None:
            changed_roles.add("zero_point_v")
    active_provided = {
        role: value_id
        for role, value_id in provided.items()
        if role in changed_roles
    }
    input_ids = set(values)
    input_ids.update(spec_k.dependencies)
    input_ids.update(spec_v.dependencies)
    for role, value_id in active_provided.items():
        if value_id in input_ids:
            raise QuantizationError(
                f"output parameter value ID {value_id} for {role} collides with an input value ID"
            )
    if len(set(active_provided.values())) != len(active_provided):
        raise QuantizationError("output parameter value IDs must be distinct")
    used_ids = set(input_ids)
    used_ids.update(active_provided.values())

    def allocate() -> int:
        candidate = max(used_ids, default=-1) + 1
        while candidate in used_ids:
            candidate += 1
        used_ids.add(candidate)
        return candidate

    def new_id(role: str) -> int:
        if role in active_provided:
            return active_provided[role]
        return allocate()

    def build_output_side(
        spec: QuantizationSpec,
        label: str,
        changed: bool,
        scale_raw: np.ndarray,
        zero_raw: np.ndarray | None,
        scale_eff: np.ndarray,
        zero_eff: np.ndarray | None,
        scale_role: str,
        zero_role: str,
    ) -> tuple[QuantizationSpec, TensorView, TensorView | None, int, int | None]:
        if not changed:
            return (
                spec,
                values[spec.scale_value_id],
                None if spec.zero_point_value_id is None else values[spec.zero_point_value_id],
                spec.scale_value_id,
                spec.zero_point_value_id,
            )
        new_scale_id = new_id(scale_role)
        scale_tensor = _tensor_from_array(scale_eff, "float32", spec.parameter_shape)
        zero_tensor: TensorView | None = None
        new_zero_id: int | None = None
        if spec.zero_point_value_id is not None:
            new_zero_id = new_id(zero_role)
            assert zero_eff is not None
            zero_tensor = _tensor_from_array(zero_eff, spec.zero_point_dtype, spec.parameter_shape)
        new_spec = replace(
            spec,
            scale_value_id=new_scale_id,
            zero_point_value_id=new_zero_id,
        )
        return new_spec, scale_tensor, zero_tensor, new_scale_id, new_zero_id

    spec_k_out, scale_k_out, zero_point_k_out, scale_k_id, zero_point_k_id = build_output_side(
        spec_k,
        "cache_k_in",
        changed_k,
        scale_k_raw,
        zero_k_raw,
        scale_k_eff,
        zero_k_eff,
        "scale_k",
        "zero_point_k",
    )
    spec_v_out, scale_v_out, zero_point_v_out, scale_v_id, zero_point_v_id = build_output_side(
        spec_v,
        "cache_v_in",
        changed_v,
        scale_v_raw,
        zero_v_raw,
        scale_v_eff,
        zero_v_eff,
        "scale_v",
        "zero_point_v",
    )

    values_out: dict[int, TensorView] = {}

    def add_output(role_id: int, tensor: TensorView, label: str) -> None:
        if role_id in values_out:
            existing = values_out[role_id]
            if existing is not tensor and (
                existing.dtype != tensor.dtype
                or existing.shape != tensor.shape
                or not np.array_equal(existing.data, tensor.data)
            ):
                raise QuantizationError(f"conflicting output parameter tensors for ID {role_id} ({label})")
            return
        values_out[role_id] = tensor

    add_output(spec_k_out.scale_value_id, scale_k_out, "scale_k")
    if zero_point_k_out is not None and spec_k_out.zero_point_value_id is not None:
        add_output(spec_k_out.zero_point_value_id, zero_point_k_out, "zero_point_k")
    add_output(spec_v_out.scale_value_id, scale_v_out, "scale_v")
    if zero_point_v_out is not None and spec_v_out.zero_point_value_id is not None:
        add_output(spec_v_out.zero_point_value_id, zero_point_v_out, "zero_point_v")

    return QuantizedAppendResult(
        cache_k_out=cache_k_out,
        cache_v_out=cache_v_out,
        spec_k_out=spec_k_out,
        spec_v_out=spec_v_out,
        scale_k_out=scale_k_out,
        scale_v_out=scale_v_out,
        zero_point_k_out=zero_point_k_out,
        zero_point_v_out=zero_point_v_out,
        scale_k_value_id=scale_k_id,
        scale_v_value_id=scale_v_id,
        zero_point_k_value_id=zero_point_k_id,
        zero_point_v_value_id=zero_point_v_id,
        values_out=values_out,
    )


def sdpa_gqa_quant_kv_reference(
    query: TensorView | np.ndarray,
    cache_k: TensorView,
    cache_v: TensorView,
    spec_k: QuantizationSpec | None = None,
    spec_v: QuantizationSpec | None = None,
    *,
    values: Mapping[int, TensorView],
    attention_mask: TensorView | np.ndarray | None = None,
    scale: TensorView | np.ndarray | float | None = None,
) -> np.ndarray:
    """Float32 SDPA over quantized KV caches with GQA head expansion.

    The result is cast exactly once to the query dtype (float16, bfloat16
    carrier uint16, or float32).
    """
    spec_k = _validate_kv_spec(spec_k, "cache_k")
    spec_v = _validate_kv_spec(spec_v, "cache_v")
    if spec_k.logical_shape != spec_v.logical_shape:
        raise QuantizationError("cache_k and cache_v shapes must match")
    cache_shape = spec_k.logical_shape
    if any(dim <= 0 for dim in cache_shape):
        raise QuantizationError(
            "cache batch, kv_heads, capacity, and head_dim must be positive"
        )
    query_array, query_dtype = _float_input(query, "query")
    if query_array.ndim != 4:
        raise QuantizationError("query must be rank 4 [batch, query_heads, query_seq, head_dim]")
    if any(dim <= 0 for dim in query_array.shape):
        raise QuantizationError(
            "query batch, query_heads, query_seq, and head_dim must be positive"
        )
    batch, query_heads, query_seq, head_dim = query_array.shape
    cache_batch, kv_heads, capacity, cache_head_dim = cache_shape
    if cache_batch != batch:
        raise QuantizationError("query and cache batch dimensions must match")
    if cache_head_dim != head_dim:
        raise QuantizationError("query and cache head dimensions must match")
    if query_heads % kv_heads:
        raise QuantizationError(
            "query_heads must be a multiple of cache kv_heads (MHA, GQA, or MQA)"
        )
    decoded_k = dequantize(cache_k, spec_k, values=values)
    decoded_v = dequantize(cache_v, spec_v, values=values)
    ratio = query_heads // kv_heads
    expanded_k = np.repeat(decoded_k, ratio, axis=1)
    expanded_v = np.repeat(decoded_v, ratio, axis=1)

    with np.errstate(over="raise", invalid="raise", under="ignore"):
        try:
            scores = np.matmul(query_array, np.swapaxes(expanded_k, -1, -2))
        except FloatingPointError:
            raise QuantizationError("attention scores overflow in float32") from None
    if not np.all(np.isfinite(scores)):
        raise QuantizationError("attention scores overflow in float32")
    scale_value = (
        np.float32(1.0 / math.sqrt(head_dim))
        if scale is None
        else _scalar_scale(scale)
    )
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        try:
            scores = scores * scale_value
        except FloatingPointError:
            raise QuantizationError("scaled attention scores overflow in float32") from None
    if not np.all(np.isfinite(scores)):
        raise QuantizationError("scaled attention scores overflow in float32")

    target_mask_shape = (batch, query_heads, query_seq, capacity)
    if attention_mask is not None:
        mask = _mask_array(attention_mask, target_mask_shape)
        logits = np.where(mask, scores, np.float32(-np.inf)).astype(np.float32)
    else:
        logits = scores.astype(np.float32, copy=False)
    row_max = np.max(logits, axis=-1, keepdims=True)
    finite_rows = np.isfinite(row_max)
    safe_max = np.where(finite_rows, row_max, np.float32(0.0))
    shifted = np.where(
        np.isfinite(logits), logits - safe_max, np.float32(-np.inf)
    ).astype(np.float32)
    with np.errstate(over="ignore", invalid="raise", under="ignore"):
        weights_exp = np.exp(shifted)
    denominator = np.sum(weights_exp, axis=-1, keepdims=True)
    weights = np.zeros_like(weights_exp)
    np.divide(weights_exp, denominator, out=weights, where=denominator > 0)
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        try:
            output = np.matmul(weights, expanded_v)
        except FloatingPointError:
            raise QuantizationError("attention output overflow in float32") from None
    if not np.all(np.isfinite(output)):
        raise QuantizationError("attention output overflow in float32")

    if query_dtype == "float32":
        return np.asarray(output, dtype=np.float32)
    if query_dtype == "float16":
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            try:
                result = output.astype(np.float16)
            except FloatingPointError:
                raise QuantizationError("attention output overflow in float16") from None
        if not np.all(np.isfinite(result)):
            raise QuantizationError("attention output overflow in float16")
        return result
    encoded = float32_to_bfloat16_bytes(output)
    if not np.all(np.isfinite(bfloat16_bytes_to_float32(encoded))):
        raise QuantizationError("attention output overflow in bfloat16")
    return encoded


def _drift_pair(
    engine: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    left = np.asarray(engine)
    right = np.asarray(reference)
    if left.shape != right.shape:
        raise QuantizationError(
            f"drift inputs must have matching shapes, got {left.shape} and {right.shape}"
        )
    if left.size and (
        not np.all(np.isfinite(left)) or not np.all(np.isfinite(right))
    ):
        return None
    return (
        left.astype(np.float64).reshape(-1),
        right.astype(np.float64).reshape(-1),
    )


def cosine_similarity(engine: np.ndarray, reference: np.ndarray) -> float | None:
    """Flattened float64 cosine similarity; None when either side is non-finite."""
    pair = _drift_pair(engine, reference)
    if pair is None:
        return None
    left, right = pair
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 and right_norm == 0.0:
        return 1.0
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    value = float(np.dot(left, right)) / (left_norm * right_norm)
    return max(-1.0, min(1.0, value))


def max_abs_error(engine: np.ndarray, reference: np.ndarray) -> float | None:
    """Maximum absolute float64 difference; None when either side is non-finite."""
    pair = _drift_pair(engine, reference)
    if pair is None:
        return None
    left, right = pair
    if left.size == 0:
        return 0.0
    return float(np.max(np.abs(left - right)))


def l2_drift(engine: np.ndarray, reference: np.ndarray) -> float | None:
    """Float64 L2 distance; None when either side is non-finite."""
    pair = _drift_pair(engine, reference)
    if pair is None:
        return None
    left, right = pair
    if left.size == 0:
        return 0.0
    return float(np.sqrt(np.sum((left - right) ** 2)))


def drift_metrics(engine: np.ndarray, reference: np.ndarray) -> dict[str, float | None]:
    """Return the frozen per-state drift metric object."""
    return {
        "cosine_similarity": cosine_similarity(engine, reference),
        "max_abs_error": max_abs_error(engine, reference),
        "l2_drift": l2_drift(engine, reference),
    }


__all__ = [
    "KV_CACHE_SCHEMES",
    "QuantizedAppendResult",
    "cosine_similarity",
    "drift_metrics",
    "encode_e4m3fn",
    "l2_drift",
    "max_abs_error",
    "quantized_append_reference",
    "sdpa_gqa_quant_kv_reference",
]
