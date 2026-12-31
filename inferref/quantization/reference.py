"""Numpy-only affine/NF4 reference arithmetic and scheme dispatch.

No framework quantization state is inferred from byte carriers. Callers must
provide an explicit descriptor and immutable scale/zero-point tensor values.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from inferref.quantization.spec import (
    FP8_SCHEMES,
    LUT_SCHEMES,
    MLX_AFFINE_SCHEMES,
    MLX_MICROSCALING_GROUP_SIZE,
    MLX_MICROSCALING_SCALE_DTYPES,
    MLX_MICROSCALING_SCHEMES,
    QuantizationError,
    QuantizationSpec,
)
from inferref.tensor.codec import TensorView, contiguous_stride, encode
from inferref.tensor.dtype_numpy import (
    bfloat16_bytes_to_float32,
    float8_bytes_to_float32,
    float32_to_bfloat16_bytes,
    numpy_dtype_for,
)


def _tensor(value: TensorView, dtype: str, shape: tuple[int, ...], label: str) -> np.ndarray:
    if not isinstance(value, TensorView):
        raise QuantizationError(f"{label} must be an unquantized TensorView")
    if value.dtype != dtype or value.shape != shape:
        raise QuantizationError(f"{label} must have dtype {dtype} and shape {shape}")
    data = value.data
    if not isinstance(data, np.ndarray) or data.dtype != numpy_dtype_for(dtype) or data.shape != shape:
        raise QuantizationError(f"{label} carrier dtype/shape does not match its metadata")
    return data


#: Exact FP4 E2M1 code table; code 8 is signed zero (``-0.0``).
FP4_E2M1_TABLE: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_FP4_E2M1_ARRAY = np.asarray(FP4_E2M1_TABLE, dtype=np.float32)


def decode_e8m0_scale(raw: np.ndarray) -> np.ndarray:
    """Decode OCP E8M0 scale bytes to exact float32 values.

    ``0xFF`` is the E8M0 NaN encoding and fails closed. ``e == 0`` is the
    exact float32 subnormal ``2**-127`` (bits ``0x00400000``); ``1..254`` are
    ``uint32(e) << 23`` reinterpreted as float32.
    """
    array = np.asarray(raw)
    if array.dtype != np.dtype("uint8"):
        raise QuantizationError("E8M0 scale bytes must be a uint8 array")
    if np.any(array == 0xFF):
        raise QuantizationError("E8M0 scale byte 0xFF (NaN) is not allowed")
    bits = (array.astype(np.uint32) << np.uint32(23)).astype(np.uint32)
    bits = np.where(array == 0, np.uint32(0x00400000), bits).astype(np.uint32)
    return bits.view(np.float32).reshape(array.shape)


def _parameter(
    values: Mapping[int, TensorView], value_id: int, dtype: str,
    shape: tuple[int, ...], label: str,
) -> np.ndarray:
    try:
        value = values[value_id]
    except KeyError:
        raise QuantizationError(f"missing {label} value ID {value_id}") from None
    return _tensor(value, dtype, shape, label)


def _expand(data: np.ndarray, spec: QuantizationSpec) -> np.ndarray:
    if spec.granularity == "per_axis":
        assert spec.axis is not None
        shape = [1] * len(spec.logical_shape)
        shape[spec.axis] = spec.logical_shape[spec.axis]
        data = data.reshape(shape)
    elif spec.granularity == "per_group":
        assert spec.axis is not None and spec.group_size is not None
        # Index rather than repeat: a huge group size must not cause a huge
        # temporary allocation for a tensor whose last group is very short.
        indices = np.arange(spec.logical_shape[spec.axis], dtype=np.int64) // spec.group_size
        data = np.take(data, indices, axis=spec.axis)
    elif spec.scheme in FP8_SCHEMES and spec.granularity == "per_block":
        assert spec.block_shape is not None
        rows = np.arange(spec.logical_shape[0]) // spec.block_shape[0]
        cols = np.arange(spec.logical_shape[1]) // spec.block_shape[1]
        data = data[rows[:, None], cols[None, :]]
    return np.broadcast_to(data, spec.logical_shape)


def _apply_parameter_inplace(
    buf: np.ndarray,
    param: np.ndarray,
    spec: QuantizationSpec,
    ufunc: np.ufunc,
) -> None:
    """Apply ``ufunc(buf, param, out=buf)`` using reshaped local broadcasting."""
    if spec.granularity == "per_tensor":
        ufunc(buf, param, out=buf)
        return
    if spec.granularity == "per_axis":
        assert spec.axis is not None
        shape = [1] * len(spec.logical_shape)
        shape[spec.axis] = spec.logical_shape[spec.axis]
        ufunc(buf, param.reshape(shape), out=buf)
        return
    if spec.granularity == "per_group":
        assert spec.axis is not None and spec.group_size is not None
        axis = spec.axis
        group_size = spec.group_size
        head = spec.logical_shape[:axis]
        axis_len = spec.logical_shape[axis]
        tail = spec.logical_shape[axis + 1:]
        full_groups, rem = divmod(axis_len, group_size)
        split = full_groups * group_size
        prefix = (slice(None),) * axis
        if full_groups:
            buf_full = (
                buf if rem == 0 else buf[prefix + (slice(0, split),)]
            ).reshape(*head, full_groups, group_size, *tail)
            param_full = np.expand_dims(
                param if rem == 0 else param[prefix + (slice(0, full_groups),)],
                axis=axis + 1,
            )
            ufunc(buf_full, param_full, out=buf_full)
        if rem:
            buf_tail = buf[prefix + (slice(split, None),)]
            param_tail = param[prefix + (slice(full_groups, full_groups + 1),)]
            ufunc(buf_tail, param_tail, out=buf_tail)
        return
    if spec.scheme in FP8_SCHEMES and spec.granularity == "per_block":
        assert spec.block_shape is not None
        h, w = spec.logical_shape
        br, bc = spec.block_shape
        nr, rem_r = divmod(h, br)
        nc, rem_c = divmod(w, bc)
        r_split = nr * br
        c_split = nc * bc
        if nr and nc:
            full = buf[:r_split, :c_split].reshape(nr, br, nc, bc)
            ufunc(full, param[:nr, None, :nc, None], out=full)
        if nr and rem_c:
            right = buf[:r_split, c_split:].reshape(nr, br, rem_c)
            ufunc(right, param[:nr, None, nc : nc + 1], out=right)
        if rem_r and nc:
            bottom = buf[r_split:, :c_split].reshape(rem_r, nc, bc)
            ufunc(bottom, param[nr : nr + 1, :nc, None], out=bottom)
        if rem_r and rem_c:
            corner = buf[r_split:, c_split:]
            ufunc(corner, param[nr, nc], out=corner)
        return
    raise QuantizationError(f"unsupported granularity: {spec.granularity!r}")


def _raw_parameters(
    spec: QuantizationSpec, values: Mapping[int, TensorView],
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(spec, QuantizationSpec):
        raise QuantizationError("spec must be a validated QuantizationSpec")
    if spec.scheme == "nf4/v1":
        raise QuantizationError("NF4 is a codebook scheme, not affine quantization")
    if spec.scheme in LUT_SCHEMES:
        raise QuantizationError("LUT quantization is a codebook scheme, not affine quantization")
    if spec.scheme in FP8_SCHEMES:
        raise QuantizationError("scaled FP8 is not affine quantization")
    if spec.scheme in MLX_AFFINE_SCHEMES:
        raise QuantizationError("MLX affine quantization requires dequantize_mlx_affine")
    if spec.scheme in MLX_MICROSCALING_SCHEMES:
        raise QuantizationError(
            "MLX microscaling quantization requires dequantize_mlx_microscaling"
        )
    scale = _parameter(values, spec.scale_value_id, "float32", spec.parameter_shape, "scale")
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise QuantizationError("scale values must be finite and strictly positive")
    if spec.zero_point_value_id is None:
        zero = np.zeros(spec.parameter_shape, dtype=np.float32)
    else:
        zero = _parameter(values, spec.zero_point_value_id, spec.zero_point_dtype, spec.parameter_shape,
                          "zero point").astype(np.float32)
        low, high = spec.code_range
        if np.any(zero < low) or np.any(zero > high):
            raise QuantizationError("zero point outside storage code range")
    return scale, zero


def _parameters(
    spec: QuantizationSpec, values: Mapping[int, TensorView],
) -> tuple[np.ndarray, np.ndarray]:
    scale, zero = _raw_parameters(spec, values)
    return _expand(scale, spec), _expand(zero, spec)


def _float32(values: np.ndarray, shape: tuple[int, ...] | None, label: str) -> np.ndarray:
    if not isinstance(values, np.ndarray) or values.dtype != np.dtype("float32"):
        raise QuantizationError(f"{label} must be a float32 numpy array (no implicit cast)")
    if shape is not None and values.shape != shape:
        raise QuantizationError(f"{label} shape must be {shape}, got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise QuantizationError(f"{label} must contain only finite values")
    return values


def dequantize_affine(
    codes: TensorView, spec: QuantizationSpec, *, values: Mapping[int, TensorView],
) -> np.ndarray:
    """Compute ``(int8_codes - zero_point) * scale`` in float32.

    Both intermediate and output precision are float32. Unrepresentable finite
    results are rejected, not quietly returned as infinities.
    """
    scale, zero = _raw_parameters(spec, values)
    raw = _tensor(codes, spec.storage_dtype, spec.logical_shape, "codes")
    low, high = spec.code_range
    if np.any(raw < low) or np.any(raw > high):
        raise QuantizationError("codes outside storage range")
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            result = raw.astype(np.float32, order="C", copy=True)
            if spec.zero_point_value_id is not None:
                _apply_parameter_inplace(result, zero, spec, np.subtract)
            _apply_parameter_inplace(result, scale, spec, np.multiply)
            return result
    except FloatingPointError:
        raise QuantizationError("dequantization overflow in float32") from None


def _mlx_parameter(
    values: Mapping[int, TensorView], value_id: int,
    shape: tuple[int, ...], label: str,
) -> np.ndarray:
    try:
        value = values[value_id]
    except KeyError:
        raise QuantizationError(f"missing {label} value ID {value_id}") from None
    if not isinstance(value, TensorView):
        raise QuantizationError(f"{label} must be an unquantized TensorView")
    if value.dtype not in ("float32", "float16", "bfloat16"):
        raise QuantizationError(
            f"{label} must have dtype float32, float16 or bfloat16, got {value.dtype!r}"
        )
    if value.shape != shape:
        raise QuantizationError(f"{label} must have shape {shape}, got {value.shape}")
    data = value.data
    if (
        not isinstance(data, np.ndarray)
        or data.dtype != numpy_dtype_for(value.dtype)
        or data.shape != shape
    ):
        raise QuantizationError(f"{label} carrier dtype/shape does not match its metadata")
    if value.dtype == "bfloat16":
        decoded = bfloat16_bytes_to_float32(data)
    elif value.dtype == "float16":
        decoded = data.astype(np.float32)
    else:
        decoded = np.asarray(data, dtype=np.float32)
    if not np.all(np.isfinite(decoded)):
        raise QuantizationError(f"{label} values must be finite")
    return np.asarray(decoded, dtype=np.float32)


def _raw_mlx_parameters(
    spec: QuantizationSpec, values: Mapping[int, TensorView],
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(spec, QuantizationSpec):
        raise QuantizationError("spec must be a validated QuantizationSpec")
    if spec.scheme not in MLX_AFFINE_SCHEMES:
        raise QuantizationError("dequantize_mlx_affine requires an MLX affine scheme")
    if spec.bias_value_id is None:
        raise QuantizationError("MLX affine quantization requires a bias value ID")
    scale = _mlx_parameter(
        values, spec.scale_value_id, spec.parameter_shape, "scale"
    )
    bias = _mlx_parameter(
        values, spec.bias_value_id, spec.parameter_shape, "bias"
    )
    return scale, bias


def _mlx_parameters(
    spec: QuantizationSpec, values: Mapping[int, TensorView],
) -> tuple[np.ndarray, np.ndarray]:
    scale, bias = _raw_mlx_parameters(spec, values)
    return _expand(scale, spec), _expand(bias, spec)


def dequantize_mlx_affine(
    codes: TensorView, spec: QuantizationSpec, *, values: Mapping[int, TensorView],
) -> np.ndarray:
    """Compute ``float32(q) * scale + bias`` for MLX affine quantization.

    Scale and bias may be float32, float16, or bfloat16 (uint16 carrier) and
    may use different dtypes; positivity is not required. Both are widened to
    float32 before the per-element multiply-add, and unrepresentable results
    fail closed.
    """
    scale, bias = _raw_mlx_parameters(spec, values)
    raw = _tensor(codes, spec.storage_dtype, spec.logical_shape, "codes")
    low, high = spec.code_range
    if np.any(raw < low) or np.any(raw > high):
        raise QuantizationError("codes outside storage range")
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            result = raw.astype(np.float32, order="C", copy=True)
            _apply_parameter_inplace(result, scale, spec, np.multiply)
            _apply_parameter_inplace(result, bias, spec, np.add)
    except FloatingPointError:
        raise QuantizationError("dequantization overflow in float32") from None
    if not np.all(np.isfinite(result)):
        raise QuantizationError("dequantization produced nonfinite float32")
    return result


def _raw_mlx_microscaling_parameters(
    spec: QuantizationSpec, values: Mapping[int, TensorView],
) -> tuple[np.ndarray, np.float32 | None]:
    """Validate microscaling scales and return ``(raw_scale, inv_or_None)``."""
    if not isinstance(spec, QuantizationSpec):
        raise QuantizationError("spec must be a validated QuantizationSpec")
    if spec.scheme not in MLX_MICROSCALING_SCHEMES:
        raise QuantizationError("MLX microscaling requires a microscaling scheme")
    inv: np.float32 | None = None
    if spec.scheme == "mlx-nvfp4/v1":
        scale_bytes = _parameter(
            values,
            spec.scale_value_id,
            MLX_MICROSCALING_SCALE_DTYPES[spec.scheme],
            spec.parameter_shape,
            "scale",
        )
        if np.any((scale_bytes & 0x7F) == 0x7F):
            raise QuantizationError("FP8 E4M3 scale bytes must not encode NaN")
        scale = float8_bytes_to_float32(scale_bytes, "float8_e4m3fn")
        if not np.all(np.isfinite(scale)):
            raise QuantizationError("FP8 E4M3 scale values must be finite")
        if spec.global_scale_value_id is not None:
            global_scale = _parameter(
                values, spec.global_scale_value_id, "float32", (), "global scale"
            )
            if not np.isfinite(global_scale):
                raise QuantizationError(
                    "global scale must be a finite float32 scalar"
                )
            inv = np.float32(
                np.float32(global_scale) / np.float32(448.0 * 6.0)
            )
    else:
        if spec.global_scale_value_id is not None:
            raise QuantizationError(
                "global scale is only supported for mlx-nvfp4/v1"
            )
        scale_bytes = _parameter(
            values,
            spec.scale_value_id,
            MLX_MICROSCALING_SCALE_DTYPES[spec.scheme],
            spec.parameter_shape,
            "scale",
        )
        if np.any(scale_bytes == 0xFF):
            raise QuantizationError("E8M0 scale byte 0xFF (NaN) is not allowed")
        scale = decode_e8m0_scale(scale_bytes)
    return np.asarray(scale, dtype=np.float32), inv


def _mlx_microscaling_parameters(
    spec: QuantizationSpec, values: Mapping[int, TensorView],
) -> tuple[np.ndarray, np.float32 | None]:
    """Validate microscaling scales and return ``(expanded_scale, inv_or_None)``."""
    scale, inv = _raw_mlx_microscaling_parameters(spec, values)
    return np.asarray(_expand(scale, spec), dtype=np.float32), inv


def dequantize_mlx_microscaling(
    codes: TensorView, spec: QuantizationSpec, *, values: Mapping[int, TensorView],
) -> np.ndarray:
    """Dequantize MLX microscaling weights to float32 bit-exactly.

    ``mxfp4``/``mxfp8`` use OCP E8M0 scales; ``nvfp4`` uses FP8 E4M3 scales
    and an optional scalar float32 ``global_scale``. With ``global_scale`` the
    arithmetic order is ``fp4 * (scale * float32(global_scale / 2688))``,
    matching ``mx.dequantize(..., dtype=mx.float32)`` bit-for-bit.
    """
    if (
        not isinstance(spec, QuantizationSpec)
        or spec.scheme not in MLX_MICROSCALING_SCHEMES
    ):
        raise QuantizationError(
            "dequantize_mlx_microscaling requires an MLX microscaling scheme"
        )
    raw = _tensor(codes, spec.storage_dtype, spec.logical_shape, "codes")
    scale, inv = _raw_mlx_microscaling_parameters(spec, values)
    low, high = spec.code_range
    if np.any(raw < low) or np.any(raw > high):
        raise QuantizationError("codes outside storage range")
    if spec.scheme == "mlx-mxfp8/v1":
        decoded = np.ascontiguousarray(
            float8_bytes_to_float32(raw, "float8_e4m3fn"), dtype=np.float32
        )
        if not np.all(np.isfinite(decoded)):
            raise QuantizationError("FP8 E4M3 codes must decode to finite values")
    else:
        decoded = _FP4_E2M1_ARRAY[raw]
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            if inv is not None:
                eff_scale = np.asarray(scale * inv, dtype=np.float32)
                _apply_parameter_inplace(decoded, eff_scale, spec, np.multiply)
            else:
                _apply_parameter_inplace(decoded, scale, spec, np.multiply)
    except FloatingPointError:
        raise QuantizationError(
            "MLX microscaling dequantization overflow in float32"
        ) from None
    if not np.all(np.isfinite(decoded)):
        raise QuantizationError(
            "MLX microscaling dequantization produced nonfinite float32"
        )
    return decoded


def _raw_fp8_parameters(spec: QuantizationSpec, values: Mapping[int, TensorView]) -> np.ndarray:
    if not isinstance(spec, QuantizationSpec):
        raise QuantizationError("spec must be a validated QuantizationSpec")
    if spec.scheme not in FP8_SCHEMES:
        raise QuantizationError("scaled FP8 requires an explicit supported FP8 scheme")
    if spec.zero_point_value_id is not None or spec.codebook_value_id is not None:
        raise QuantizationError("scaled FP8 supports only symmetric scale multiplication")
    scale = _parameter(values, spec.scale_value_id, "float32", spec.parameter_shape, "scale")
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise QuantizationError("scale values must be finite and strictly positive")
    return scale


def _fp8_parameters(spec: QuantizationSpec, values: Mapping[int, TensorView]) -> np.ndarray:
    return _expand(_raw_fp8_parameters(spec, values), spec)


def dequantize_fp8(
    codes: TensorView, spec: QuantizationSpec, *, values: Mapping[int, TensorView],
) -> np.ndarray:
    """Decode E4M3FN/E5M2 codes and multiply by broadcast scale in float32.

    Non-finite decoded codes and non-positive scales fail closed.
    """
    scale = _raw_fp8_parameters(spec, values)
    raw = _tensor(codes, spec.storage_dtype, spec.logical_shape, "codes")
    decoded = np.ascontiguousarray(
        float8_bytes_to_float32(raw, spec.storage_dtype), dtype=np.float32
    )
    if not np.all(np.isfinite(decoded)):
        raise QuantizationError("FP8 codes must decode to finite values")
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            _apply_parameter_inplace(decoded, scale, spec, np.multiply)
    except FloatingPointError:
        raise QuantizationError("FP8 dequantization overflow in float32") from None
    if not np.all(np.isfinite(decoded)):
        raise QuantizationError("FP8 dequantization produced nonfinite float32")
    return decoded


def linear_scaled_fp8_reference(
    inputs: TensorView, input_spec: QuantizationSpec,
    weights: TensorView, weight_spec: QuantizationSpec, *,
    values: Mapping[int, TensorView], output_dtype: str = "float32",
) -> np.ndarray:
    """Scaled FP8 rank-2 operands, float32 matmul, one output conversion.

    Bfloat16 output uses uint16 bit patterns, matching the tensor codec.
    """
    if output_dtype not in ("float32", "float16", "bfloat16"):
        raise QuantizationError("scaled FP8 output must be float32, float16 or bfloat16")
    for spec in (input_spec, weight_spec):
        if not isinstance(spec, QuantizationSpec) or spec.scheme not in FP8_SCHEMES:
            raise QuantizationError("scaled FP8 Linear requires explicit FP8 descriptors")
        if len(spec.logical_shape) != 2:
            raise QuantizationError("scaled FP8 Linear operands must be rank 2")
    if input_spec.logical_shape[1] != weight_spec.logical_shape[1]:
        raise QuantizationError("scaled FP8 Linear reduction size mismatch")
    inputs32 = dequantize_fp8(inputs, input_spec, values=values)
    weights32 = dequantize_fp8(weights, weight_spec, values=values)
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            result = inputs32 @ weights32.T
    except FloatingPointError:
        raise QuantizationError("scaled FP8 Linear non-finite float32 output") from None
    if not np.all(np.isfinite(result)):
        raise QuantizationError("scaled FP8 Linear non-finite float32 output")
    if output_dtype == "float32":
        return result
    if output_dtype == "bfloat16":
        encoded = float32_to_bfloat16_bytes(result)
        if not np.all(np.isfinite(bfloat16_bytes_to_float32(encoded))):
            raise QuantizationError("scaled FP8 Linear output overflow in bfloat16")
        return encoded
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            return result.astype(np.float16)
    except FloatingPointError:
        raise QuantizationError("scaled FP8 Linear output overflow in float16") from None


def dequantize_lut(
    codes: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """Dispatch to the LUT-Q2/Q4 codebook dequantizer."""
    from inferref.quantization.lut import dequantize_lut as _dequantize_lut

    return _dequantize_lut(codes, spec, values=values)


def validate_parameters(
    spec: QuantizationSpec,
    values: Mapping[int, TensorView],
) -> Any:
    if spec.scheme == "nf4/v1":
        from inferref.quantization.nf4 import nf4_parameters

        return nf4_parameters(spec, values)
    if spec.scheme in LUT_SCHEMES:
        from inferref.quantization.lut import lut_parameters

        return lut_parameters(spec, values)
    if spec.scheme in FP8_SCHEMES:
        return _fp8_parameters(spec, values)
    if spec.scheme in MLX_AFFINE_SCHEMES:
        return _mlx_parameters(spec, values)
    if spec.scheme in MLX_MICROSCALING_SCHEMES:
        return _mlx_microscaling_parameters(spec, values)
    return _parameters(spec, values)


def dequantize(
    codes: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """Dispatch only explicit, validated quantization schemes."""
    if spec.scheme == "nf4/v1":
        from inferref.quantization.nf4 import dequantize_nf4

        return dequantize_nf4(codes, spec, values=values)
    if spec.scheme in LUT_SCHEMES:
        return dequantize_lut(codes, spec, values=values)
    if spec.scheme in FP8_SCHEMES:
        return dequantize_fp8(codes, spec, values=values)
    if spec.scheme in MLX_AFFINE_SCHEMES:
        return dequantize_mlx_affine(codes, spec, values=values)
    if spec.scheme in MLX_MICROSCALING_SCHEMES:
        return dequantize_mlx_microscaling(codes, spec, values=values)
    return dequantize_affine(codes, spec, values=values)


def quantize_affine(
    source: np.ndarray, spec: QuantizationSpec, *, values: Mapping[int, TensorView],
) -> np.ndarray:
    """Return INT8 codes: clamp(round_to_even(source / scale) + zero_point).

    Source and division precision are float32. Overflow of finite division is
    deliberately saturated to the INT8 endpoint; NaN/Inf source is rejected.
    """
    if not isinstance(spec, QuantizationSpec):
        raise QuantizationError("spec must be a validated QuantizationSpec")
    if spec.scheme in MLX_AFFINE_SCHEMES:
        raise QuantizationError("quantize_affine is not defined for MLX affine schemes")
    if spec.scheme in MLX_MICROSCALING_SCHEMES:
        raise QuantizationError(
            "quantize_affine is not defined for MLX microscaling schemes"
        )
    scale, zero = _raw_parameters(spec, values)
    source = _float32(source, spec.logical_shape, "source")
    with np.errstate(over="ignore", invalid="raise", divide="raise", under="ignore"):
        work = np.array(source, dtype=np.float32, order="C", copy=True)
        _apply_parameter_inplace(work, scale, spec, np.divide)
        np.rint(work, out=work)
        if spec.zero_point_value_id is not None:
            _apply_parameter_inplace(work, zero, spec, np.add)
        low, high = spec.code_range
        np.clip(work, np.float32(low), np.float32(high), out=work)
        return work.astype(numpy_dtype_for(spec.storage_dtype))


def linear_int8_reference(
    inputs: np.ndarray, weights: TensorView, spec: QuantizationSpec, *,
    values: Mapping[int, TensorView], bias: np.ndarray | None = None,
) -> np.ndarray:
    """Float32 ``inputs @ dequantize(weights).T + bias`` for INT8 weights.

    Weight layout is [out_features, in_features]. Inputs may have leading batch
    dimensions. This is a float32 reference, not an INT8-accumulating W8A8
    kernel; BLAS reduction order need not be bit-identical across platforms.
    Compare engines using the same codes/parameters to separate implementation
    error from the loss introduced when the original weights were quantized.
    """
    if spec.storage_dtype != "int8":
        raise QuantizationError("linear_int8_reference requires affine INT8 weights")
    return _linear_float32(inputs, weights, spec, values=values, bias=bias)


def _linear_float32(inputs, weights, spec, *, values, bias=None):
    decoded = dequantize(weights, spec, values=values)
    if decoded.ndim != 2:
        raise QuantizationError("Linear weights must have shape [out_features, in_features]")
    inputs = _float32(inputs, None, "inputs")
    if inputs.ndim < 1 or inputs.shape[-1] != decoded.shape[1]:
        raise QuantizationError("Linear input last dimension must equal in_features")
    if bias is not None:
        bias = _float32(bias, (decoded.shape[0],), "bias")
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            result = inputs @ decoded.T
            if bias is not None:
                result = result + bias
    except FloatingPointError:
        raise QuantizationError("Linear overflow in float32") from None
    if not np.all(np.isfinite(result)):
        raise QuantizationError("Linear produced nonfinite float32 output")
    return result


_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
# Centered int8 products are at most 255^2 = 65,025. Up to 256 terms stay
# <= 16,646,400 < 2^24 (exact in float32 and safely within int32); larger spans
# up to floor(2^53 / 255^2) stay exact in float64.
_W8A8_F32_MAX_SPAN = 256
_W8A8_F64_MAX_SPAN = (1 << 53) // (255 * 255)


def _w8a8_acc_dtype(span: int):
    """Exact accumulation dtype for a W8A8 reduction group of ``span`` elements."""
    if span <= _W8A8_F32_MAX_SPAN:
        return np.float32
    if span <= _W8A8_F64_MAX_SPAN:
        return np.float64
    return np.int64


def _validate_w8a8_descriptor(spec, label: str) -> None:
    """Require the affine INT8 descriptor and the W8A8 row/reduction axes.

    ``QuantizationSpec`` stores non-negative axes only, so the frozen ``-2``
    activation axis already arrives normalized to the row axis ``0``.
    """
    if not isinstance(spec, QuantizationSpec):
        raise QuantizationError(f"{label} requires an explicit QuantizationSpec")
    if spec.scheme != "affine-int8/v1" or spec.storage_dtype != "int8":
        raise QuantizationError(f"{label} must be affine-int8/v1 with int8 storage")
    if len(spec.logical_shape) != 2:
        raise QuantizationError(f"{label} must be rank 2 [rows, K]")
    if spec.granularity == "per_axis" and spec.axis != 0:
        raise QuantizationError(f"{label} per_axis requires the row axis 0")
    if spec.granularity == "per_group" and spec.axis != 1:
        raise QuantizationError(f"{label} per_group requires the reduction axis 1")


def _w8a8_group_size(input_spec, weight_spec, k_size: int) -> int:
    """Reduction group size, ``K`` (one group) when neither side is grouped."""
    x_group = input_spec.group_size if input_spec.granularity == "per_group" else None
    w_group = weight_spec.group_size if weight_spec.granularity == "per_group" else None
    if x_group is not None and w_group is not None and x_group != w_group:
        raise QuantizationError(
            f"W8A8 per-group requires equal group sizes, got {x_group} and {w_group}"
        )
    for declared in (x_group, w_group):
        if declared is not None:
            return declared
    return max(k_size, 1)


def _w8a8_parameters(
    spec: QuantizationSpec, values: Mapping[int, TensorView], label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Unquantized float32 scale and int64 zero point in the declared shape."""
    scale = _parameter(values, spec.scale_value_id, "float32", spec.parameter_shape,
                       f"{label} scale")
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise QuantizationError(f"{label} scale must be finite and strictly positive")
    if spec.zero_point_value_id is None:
        return scale, np.zeros(spec.parameter_shape, dtype=np.int64)
    zero = _parameter(values, spec.zero_point_value_id, spec.zero_point_dtype,
                      spec.parameter_shape, f"{label} zero point")
    low, high = spec.code_range
    if np.any(zero < low) or np.any(zero > high):
        raise QuantizationError(f"{label} zero point outside int8 code range")
    return scale, zero.astype(np.int64)


def _w8a8_group_parameters(spec, scale, zero, rows: int, group: int):
    """Per-row scale and zero point that apply to one reduction group."""
    if spec.granularity == "per_group":
        return scale[:, group], zero[:, group]
    if spec.granularity == "per_axis":
        return scale, zero
    return (np.broadcast_to(scale.reshape(()), (rows,)),
            np.broadcast_to(zero.reshape(()), (rows,)))


def linear_w8a8_int32_reference(
    inputs: TensorView, input_spec: QuantizationSpec,
    weights: TensorView, weight_spec: QuantizationSpec, *,
    values: Mapping[int, TensorView], bias: np.ndarray | None = None,
) -> np.ndarray:
    """int8 x int8 -> int32 group accumulation -> float32 scaled output.

    ``inputs`` is ``[M, K]`` and ``weights`` is ``[N, K]``; the result is
    ``[M, N]`` float32. Each reduction group is summed exactly in int64 and must
    fit int32. The epilogue applies ``float32(scale_x * scale_w)`` one group at
    a time in ascending group order. There is no bias in v1.
    """
    if bias is not None:
        raise QuantizationError("linear_w8a8_int32_reference has no bias in v1")
    _validate_w8a8_descriptor(input_spec, "W8A8 input")
    _validate_w8a8_descriptor(weight_spec, "W8A8 weight")
    x_codes = _tensor(inputs, "int8", input_spec.logical_shape, "W8A8 input codes")
    w_codes = _tensor(weights, "int8", weight_spec.logical_shape, "W8A8 weight codes")
    m_size, k_size = input_spec.logical_shape
    n_size, w_k_size = weight_spec.logical_shape
    if k_size != w_k_size:
        raise QuantizationError(
            f"W8A8 reduction size mismatch: input K={k_size}, weight K={w_k_size}"
        )
    group_size = _w8a8_group_size(input_spec, weight_spec, k_size)
    x_scale, x_zero = _w8a8_parameters(input_spec, values, "W8A8 input")
    w_scale, w_zero = _w8a8_parameters(weight_spec, values, "W8A8 weight")
    y = np.zeros((m_size, n_size), dtype=np.float32)
    for group in range(-(-k_size // group_size)):
        start = group * group_size
        stop = min(k_size, start + group_size)
        span = stop - start
        xs, xz = _w8a8_group_parameters(input_spec, x_scale, x_zero, m_size, group)
        ws, wz = _w8a8_group_parameters(weight_spec, w_scale, w_zero, n_size, group)
        acc_dtype = _w8a8_acc_dtype(span)
        x_slice = x_codes[:, start:stop].astype(acc_dtype) - xz.astype(acc_dtype)[:, None]
        w_slice = w_codes[:, start:stop].astype(acc_dtype) - wz.astype(acc_dtype)[:, None]
        acc = x_slice @ w_slice.T
        if span > _W8A8_F32_MAX_SPAN and (np.any(acc < _INT32_MIN) or np.any(acc > _INT32_MAX)):
            raise QuantizationError(f"int32 accumulation overflow in group {group}")
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                scale = xs[:, None] * ws[None, :]
                y += acc.astype(np.float32, copy=False) * scale
        except FloatingPointError:
            raise QuantizationError("non-finite W8A8 output") from None
    if not np.all(np.isfinite(y)):
        raise QuantizationError("non-finite W8A8 output")
    return y


def linear_w8a8_int32_bias_reference(
    inputs: TensorView, input_spec: QuantizationSpec,
    weights: TensorView, weight_spec: QuantizationSpec, bias: np.ndarray, *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """Frozen W8A8 accumulation/scale epilogue, then a float32 bias add."""
    _validate_w8a8_descriptor(weight_spec, "W8A8 weight")
    bias = _float32(bias, (weight_spec.logical_shape[0],), "bias")
    result = linear_w8a8_int32_reference(inputs, input_spec, weights, weight_spec, values=values)
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            result += bias
    except FloatingPointError:
        raise QuantizationError("non-finite W8A8 output after bias") from None
    if not np.all(np.isfinite(result)):
        raise QuantizationError("non-finite W8A8 output after bias")
    return result


def linear_int4_reference(
    inputs: np.ndarray, weights: TensorView, spec: QuantizationSpec, *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """W4A16: float16 inputs, float32 dequant/matmul, final float16 rounding."""
    if (
        spec.storage_dtype not in {"int4", "uint4"}
        or spec.scheme == "nf4/v1"
        or spec.scheme in LUT_SCHEMES
        or spec.scheme in MLX_AFFINE_SCHEMES
        or spec.scheme in MLX_MICROSCALING_SCHEMES
    ):
        raise QuantizationError("W4A16 requires explicit affine int4 or uint4 weights")
    return _linear_reduced_precision(inputs, weights, spec, values=values, dtype="float16")


def linear_nf4_reference(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """NF4 W4A16 with float32 dequantization/accumulation and float16 output."""
    if spec.scheme != "nf4/v1":
        raise QuantizationError("NF4 Linear requires nf4/v1")
    return _linear_reduced_precision(inputs, weights, spec, values=values, dtype="float16")


def linear_int4_bf16_reference(
    inputs: np.ndarray, weights: TensorView, spec: QuantizationSpec, *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """W4A16 bf16 I/O: float32 dequant/matmul, one nearest-even bf16 conversion."""
    if (
        spec.storage_dtype not in {"int4", "uint4"}
        or spec.scheme == "nf4/v1"
        or spec.scheme in LUT_SCHEMES
        or spec.scheme in MLX_AFFINE_SCHEMES
        or spec.scheme in MLX_MICROSCALING_SCHEMES
    ):
        raise QuantizationError("W4A16 bf16 requires explicit affine int4 or uint4 weights")
    return _linear_reduced_precision(inputs, weights, spec, values=values, dtype="bfloat16")


def linear_nf4_bf16_reference(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """NF4 W4A16 bf16 I/O with float32 dequant/accum and one nearest-even bf16 output."""
    if spec.scheme != "nf4/v1":
        raise QuantizationError("NF4 Linear requires nf4/v1")
    return _linear_reduced_precision(inputs, weights, spec, values=values, dtype="bfloat16")


def linear_lut_q2_reference(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """LUT-Q2 W2A16: float16 I/O, float32 dequant/matmul, single float16 cast."""
    if spec.scheme != "lut-q2/v1":
        raise QuantizationError("LUT-Q2 Linear requires lut-q2/v1")
    return _linear_reduced_precision(inputs, weights, spec, values=values, dtype="float16")


def linear_lut_q2_bf16_reference(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """LUT-Q2 W2A16 bf16 I/O: float32 dequant/accum, single nearest-even bf16 cast."""
    if spec.scheme != "lut-q2/v1":
        raise QuantizationError("LUT-Q2 Linear requires lut-q2/v1")
    return _linear_reduced_precision(inputs, weights, spec, values=values, dtype="bfloat16")


def _require_mlx_affine_scheme(spec, expected_scheme: str, label: str) -> None:
    if not isinstance(spec, QuantizationSpec):
        raise QuantizationError(f"{label} requires an explicit QuantizationSpec")
    if spec.scheme != expected_scheme:
        raise QuantizationError(
            f"{label} requires {expected_scheme}, got {spec.scheme!r}"
        )


def mlx_affine_linear_w2a16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX affine uint2 W2A16: float16 I/O, float32 dequant/matmul, one cast."""
    _require_mlx_affine_scheme(spec, "mlx-affine-uint2/v1", "MLX affine W2A16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="float16", label="MLX affine W2A16"
    )


def mlx_affine_linear_w2a16_bf16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX affine uint2 W2A16 bf16 I/O with one nearest-even output cast."""
    _require_mlx_affine_scheme(spec, "mlx-affine-uint2/v1", "MLX affine W2A16 bf16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="bfloat16",
        label="MLX affine W2A16 bf16",
    )


def mlx_affine_linear_w3a16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX affine uint3 W3A16: float16 I/O, float32 dequant/matmul, one cast."""
    _require_mlx_affine_scheme(spec, "mlx-affine-uint3/v1", "MLX affine W3A16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="float16", label="MLX affine W3A16"
    )


def mlx_affine_linear_w3a16_bf16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX affine uint3 W3A16 bf16 I/O with one nearest-even output cast."""
    _require_mlx_affine_scheme(spec, "mlx-affine-uint3/v1", "MLX affine W3A16 bf16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="bfloat16",
        label="MLX affine W3A16 bf16",
    )


def mlx_affine_linear_w4a16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX affine uint4 W4A16: float16 I/O, float32 dequant/matmul, one cast."""
    _require_mlx_affine_scheme(spec, "mlx-affine-uint4/v1", "MLX affine W4A16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="float16", label="MLX affine W4A16"
    )


def mlx_affine_linear_w4a16_bf16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX affine uint4 W4A16 bf16 I/O with one nearest-even output cast."""
    _require_mlx_affine_scheme(spec, "mlx-affine-uint4/v1", "MLX affine W4A16 bf16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="bfloat16",
        label="MLX affine W4A16 bf16",
    )


def mlx_affine_linear_w5a16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX affine uint5 W5A16: float16 I/O, float32 dequant/matmul, one cast."""
    _require_mlx_affine_scheme(spec, "mlx-affine-uint5/v1", "MLX affine W5A16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="float16", label="MLX affine W5A16"
    )


def mlx_affine_linear_w5a16_bf16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX affine uint5 W5A16 bf16 I/O with one nearest-even output cast."""
    _require_mlx_affine_scheme(spec, "mlx-affine-uint5/v1", "MLX affine W5A16 bf16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="bfloat16",
        label="MLX affine W5A16 bf16",
    )


def mlx_affine_linear_w6a16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX affine uint6 W6A16: float16 I/O, float32 dequant/matmul, one cast."""
    _require_mlx_affine_scheme(spec, "mlx-affine-uint6/v1", "MLX affine W6A16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="float16", label="MLX affine W6A16"
    )


def mlx_affine_linear_w6a16_bf16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX affine uint6 W6A16 bf16 I/O with one nearest-even output cast."""
    _require_mlx_affine_scheme(spec, "mlx-affine-uint6/v1", "MLX affine W6A16 bf16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="bfloat16",
        label="MLX affine W6A16 bf16",
    )


def mlx_affine_linear_w8a16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX affine uint8 W8A16: float16 I/O, float32 dequant/matmul, one cast."""
    _require_mlx_affine_scheme(spec, "mlx-affine-uint8/v1", "MLX affine W8A16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="float16", label="MLX affine W8A16"
    )


def mlx_affine_linear_w8a16_bf16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX affine uint8 W8A16 bf16 I/O with one nearest-even output cast."""
    _require_mlx_affine_scheme(spec, "mlx-affine-uint8/v1", "MLX affine W8A16 bf16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="bfloat16",
        label="MLX affine W8A16 bf16",
    )


def _require_mlx_microscaling_scheme(spec, expected_scheme: str, label: str) -> None:
    if not isinstance(spec, QuantizationSpec):
        raise QuantizationError(f"{label} requires an explicit QuantizationSpec")
    if spec.scheme != expected_scheme:
        raise QuantizationError(
            f"{label} requires {expected_scheme}, got {spec.scheme!r}"
        )


def mlx_mxfp4_linear_w4a16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX mxfp4 W4A16: float16 I/O, float32 dequant/matmul, one cast."""
    _require_mlx_microscaling_scheme(spec, "mlx-mxfp4/v1", "MLX mxfp4 W4A16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="float16",
        label="MLX mxfp4 W4A16",
    )


def mlx_mxfp4_linear_w4a16_bf16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX mxfp4 W4A16 bf16 I/O with one nearest-even output cast."""
    _require_mlx_microscaling_scheme(spec, "mlx-mxfp4/v1", "MLX mxfp4 W4A16 bf16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="bfloat16",
        label="MLX mxfp4 W4A16 bf16",
    )


def mlx_mxfp8_linear_w8a16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX mxfp8 W8A16: float16 I/O, float32 dequant/matmul, one cast."""
    _require_mlx_microscaling_scheme(spec, "mlx-mxfp8/v1", "MLX mxfp8 W8A16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="float16",
        label="MLX mxfp8 W8A16",
    )


def mlx_mxfp8_linear_w8a16_bf16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX mxfp8 W8A16 bf16 I/O with one nearest-even output cast."""
    _require_mlx_microscaling_scheme(spec, "mlx-mxfp8/v1", "MLX mxfp8 W8A16 bf16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="bfloat16",
        label="MLX mxfp8 W8A16 bf16",
    )


def mlx_nvfp4_linear_w4a16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX nvfp4 W4A16: float16 I/O, float32 dequant/matmul, one cast."""
    _require_mlx_microscaling_scheme(spec, "mlx-nvfp4/v1", "MLX nvfp4 W4A16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="float16",
        label="MLX nvfp4 W4A16",
    )


def mlx_nvfp4_linear_w4a16_bf16(
    inputs: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
) -> np.ndarray:
    """MLX nvfp4 W4A16 bf16 I/O with one nearest-even output cast."""
    _require_mlx_microscaling_scheme(spec, "mlx-nvfp4/v1", "MLX nvfp4 W4A16 bf16")
    return _linear_reduced_precision(
        inputs, weights, spec, values=values, dtype="bfloat16",
        label="MLX nvfp4 W4A16 bf16",
    )


#: Consistent ``linear_<scheme>_reference`` aliases for the MLX helpers.
linear_mlx_affine_w2a16_reference = mlx_affine_linear_w2a16
linear_mlx_affine_w2a16_bf16_reference = mlx_affine_linear_w2a16_bf16
linear_mlx_affine_w3a16_reference = mlx_affine_linear_w3a16
linear_mlx_affine_w3a16_bf16_reference = mlx_affine_linear_w3a16_bf16
linear_mlx_affine_w4a16_reference = mlx_affine_linear_w4a16
linear_mlx_affine_w4a16_bf16_reference = mlx_affine_linear_w4a16_bf16
linear_mlx_affine_w5a16_reference = mlx_affine_linear_w5a16
linear_mlx_affine_w5a16_bf16_reference = mlx_affine_linear_w5a16_bf16
linear_mlx_affine_w6a16_reference = mlx_affine_linear_w6a16
linear_mlx_affine_w6a16_bf16_reference = mlx_affine_linear_w6a16_bf16
linear_mlx_affine_w8a16_reference = mlx_affine_linear_w8a16
linear_mlx_affine_w8a16_bf16_reference = mlx_affine_linear_w8a16_bf16
linear_mlx_mxfp4_w4a16_reference = mlx_mxfp4_linear_w4a16
linear_mlx_mxfp4_w4a16_bf16_reference = mlx_mxfp4_linear_w4a16_bf16
linear_mlx_mxfp8_w8a16_reference = mlx_mxfp8_linear_w8a16
linear_mlx_mxfp8_w8a16_bf16_reference = mlx_mxfp8_linear_w8a16_bf16
linear_mlx_nvfp4_w4a16_reference = mlx_nvfp4_linear_w4a16
linear_mlx_nvfp4_w4a16_bf16_reference = mlx_nvfp4_linear_w4a16_bf16


def _linear_reduced_precision(inputs, weights, spec, *, values, dtype, label="W4A16"):
    """Accumulate in float32 and round to ``dtype`` exactly once.

    bfloat16 values are carried as uint16 bit patterns (see
    ``inferref.tensor.dtype_numpy``). They share float32's exponent range but
    not its finite range: a float32 value above the largest finite bfloat16
    rounds to bfloat16 infinity, so the encoded result is decoded and checked.
    """
    if not isinstance(inputs, np.ndarray) or inputs.dtype != numpy_dtype_for(dtype):
        raise QuantizationError(f"{label} inputs must be {dtype}")
    if dtype == "bfloat16":
        source = bfloat16_bytes_to_float32(inputs)
    else:
        source = inputs.astype(np.float32)
    result = _linear_float32(source, weights, spec, values=values)
    if dtype == "bfloat16":
        encoded = float32_to_bfloat16_bytes(result)
        if np.any(np.isinf(bfloat16_bytes_to_float32(encoded))):
            raise QuantizationError(f"{label} output overflow in bfloat16")
        return encoded
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        try:
            return result.astype(np.float16)
        except FloatingPointError:
            raise QuantizationError(f"{label} output overflow in float16") from None


def _switch_linear_parameter_views(
    spec: QuantizationSpec, values: Mapping[int, TensorView],
) -> dict[int, TensorView]:
    """Validate full 3D switch-linear parameter views without expanding them."""
    if not isinstance(values, Mapping):
        raise QuantizationError(
            "switch-linear values must be a mapping of parameter TensorViews"
        )
    if spec.scheme in MLX_AFFINE_SCHEMES:
        scale_id = spec.scale_value_id
        assert spec.bias_value_id is not None
        bias_id = spec.bias_value_id
        _mlx_parameter(values, scale_id, spec.parameter_shape, "scale")
        _mlx_parameter(values, bias_id, spec.parameter_shape, "bias")
        return {scale_id: values[scale_id], bias_id: values[bias_id]}
    scale_id = spec.scale_value_id
    scale_bytes = _parameter(
        values,
        scale_id,
        MLX_MICROSCALING_SCALE_DTYPES[spec.scheme],
        spec.parameter_shape,
        "scale",
    )
    if spec.scheme == "mlx-nvfp4/v1":
        if np.any((scale_bytes & 0x7F) == 0x7F):
            raise QuantizationError("FP8 E4M3 scale bytes must not encode NaN")
        scale = float8_bytes_to_float32(scale_bytes, "float8_e4m3fn")
        if not np.all(np.isfinite(scale)):
            raise QuantizationError("FP8 E4M3 scale values must be finite")
    else:
        if np.any(scale_bytes == 0xFF):
            raise QuantizationError("E8M0 scale byte 0xFF (NaN) is not allowed")
        decode_e8m0_scale(scale_bytes)
    views = {scale_id: values[scale_id]}
    if spec.global_scale_value_id is not None:
        global_id = spec.global_scale_value_id
        global_scale = _parameter(
            values, global_id, "float32", (), "global scale"
        )
        if not np.isfinite(global_scale):
            raise QuantizationError(
                "global scale must be a finite float32 scalar"
            )
        views[global_id] = values[global_id]
    return views


def _switch_linear_expert_view(
    view: TensorView, expert: int, shape: tuple[int, ...]
) -> TensorView:
    return TensorView(
        dtype=view.dtype,
        shape=shape,
        stride=contiguous_stride(shape),
        storage_offset=0,
        data=np.ascontiguousarray(view.data[expert]),
    )


def _switch_linear_round(result: np.ndarray, output_dtype: str) -> np.ndarray:
    if output_dtype == "bfloat16":
        encoded = float32_to_bfloat16_bytes(result)
        if not np.all(np.isfinite(bfloat16_bytes_to_float32(encoded))):
            raise QuantizationError("switch-linear output overflow in bfloat16")
        return encoded
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            return result.astype(np.float16)
    except FloatingPointError:
        raise QuantizationError("switch-linear output overflow in float16") from None


def switch_linear_mlx_reference(
    inputs: np.ndarray,
    indices: np.ndarray,
    weights: TensorView,
    spec: QuantizationSpec,
    *,
    values: Mapping[int, TensorView],
    bias: np.ndarray | None = None,
    output_dtype: str = "float16",
) -> np.ndarray:
    """MLX MoE switch-linear reference that dequantizes only active experts.

    ``inputs`` has shape ``(..., in_features)`` and ``indices`` broadcasts to
    ``inputs.shape[:-1]``. ``weights`` is a 3D quantized ``TensorView`` of
    logical shape ``(experts, out_features, in_features)`` using an MLX affine
    or MLX microscaling ``per_group`` descriptor with ``axis == 2``. Each
    unique expert index present in the broadcast indices is dequantized once
    in float32; inactive experts are never dequantized. Matmul and optional
    per-expert float32 bias accumulation happen in float32 and the result is
    rounded to ``output_dtype`` exactly once (bfloat16 uses a uint16 carrier).
    """
    if output_dtype not in ("float16", "bfloat16"):
        raise QuantizationError(
            "switch-linear output_dtype must be float16 or bfloat16"
        )
    if not isinstance(spec, QuantizationSpec):
        raise QuantizationError(
            "switch-linear requires a validated QuantizationSpec"
        )
    if (
        spec.scheme not in MLX_AFFINE_SCHEMES
        and spec.scheme not in MLX_MICROSCALING_SCHEMES
    ):
        raise QuantizationError(
            "switch-linear requires an MLX affine or MLX microscaling scheme"
        )
    if len(spec.logical_shape) != 3:
        raise QuantizationError(
            "switch-linear weights must have rank-3 logical_shape "
            "[experts, out_features, in_features]"
        )
    if spec.granularity != "per_group" or spec.axis != 2:
        raise QuantizationError(
            "switch-linear weights must use per_group granularity with axis 2"
        )
    if spec.scheme in MLX_AFFINE_SCHEMES:
        if spec.group_size not in (32, 64, 128):
            raise QuantizationError(
                "switch-linear MLX affine group_size must be 32, 64, or 128"
            )
    elif spec.group_size != MLX_MICROSCALING_GROUP_SIZE[spec.scheme]:
        raise QuantizationError(
            f"switch-linear {spec.scheme} requires group_size "
            f"{MLX_MICROSCALING_GROUP_SIZE[spec.scheme]}"
        )
    assert spec.group_size is not None
    if not isinstance(weights, TensorView):
        raise QuantizationError("switch-linear weights must be a TensorView")
    if weights.shape != spec.logical_shape or weights.dtype != spec.storage_dtype:
        raise QuantizationError(
            "switch-linear weights must match the descriptor logical_shape "
            "and storage_dtype"
        )
    _tensor(weights, spec.storage_dtype, spec.logical_shape, "weights")

    experts, out_features, in_features = spec.logical_shape
    if not isinstance(inputs, np.ndarray) or inputs.dtype != numpy_dtype_for(output_dtype):
        raise QuantizationError(
            f"switch-linear inputs must be a numpy {output_dtype} array"
        )
    if inputs.ndim < 2:
        raise QuantizationError("switch-linear inputs must have rank >= 2")
    if inputs.shape[-1] != in_features:
        raise QuantizationError(
            "switch-linear inputs last dimension must equal weight in_features"
        )
    if output_dtype == "bfloat16":
        inputs32 = bfloat16_bytes_to_float32(inputs)
    else:
        inputs32 = inputs.astype(np.float32)
    if not np.all(np.isfinite(inputs32)):
        raise QuantizationError("switch-linear inputs must be finite")

    if not isinstance(indices, np.ndarray) or indices.dtype not in (
        np.dtype("int32"),
        np.dtype("uint32"),
        np.dtype("int64"),
    ):
        raise QuantizationError(
            "switch-linear indices must be a numpy int32, uint32, or int64 array"
        )
    try:
        broadcast_leading = tuple(
            int(dim)
            for dim in np.broadcast_shapes(inputs.shape[:-1], indices.shape)
        )
    except ValueError:
        raise QuantizationError(
            "switch-linear indices shape must be broadcast-compatible with "
            "inputs leading dimensions"
        ) from None
    if indices.dtype != np.dtype("uint32") and indices.size and np.any(indices < 0):
        raise QuantizationError("switch-linear indices must be non-negative")
    index_values = indices.astype(np.int64)
    if indices.size and np.any(index_values >= experts):
        raise QuantizationError(
            f"switch-linear indices must be less than num_experts {experts}"
        )

    if bias is not None:
        bias = _float32(bias, (experts, out_features), "bias")

    parameter_views = _switch_linear_parameter_views(spec, values)
    output_shape = (*broadcast_leading, out_features)
    output_dtype_np = numpy_dtype_for(output_dtype)
    total = 1
    for dim in broadcast_leading:
        total *= dim
    if total == 0:
        return np.zeros(output_shape, dtype=output_dtype_np)

    x_broadcast = np.broadcast_to(
        inputs32, (*broadcast_leading, in_features)
    )
    x_flat = np.ascontiguousarray(x_broadcast).reshape(-1, in_features)
    index_flat = np.broadcast_to(index_values, broadcast_leading).reshape(-1)
    output_flat = np.zeros((total, out_features), dtype=output_dtype_np)
    slice_spec = replace(
        spec, logical_shape=(out_features, in_features), axis=1
    )
    parameter_shape = (out_features, in_features // spec.group_size)
    for expert in np.unique(index_flat):
        expert_index = int(expert)
        positions = np.nonzero(index_flat == expert)[0]
        expert_codes = _switch_linear_expert_view(
            weights, expert_index, (out_features, in_features)
        )
        expert_values: dict[int, TensorView] = {}
        for value_id, view in parameter_views.items():
            if value_id == spec.global_scale_value_id:
                expert_values[value_id] = view
            else:
                expert_values[value_id] = _switch_linear_expert_view(
                    view, expert_index, parameter_shape
                )
        decoded = dequantize(expert_codes, slice_spec, values=expert_values)
        x_e = x_flat[positions]
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                result = x_e @ decoded.T
                if bias is not None:
                    result = result + bias[expert_index]
        except FloatingPointError:
            raise QuantizationError(
                "switch-linear overflow in float32"
            ) from None
        if not np.all(np.isfinite(result)):
            raise QuantizationError(
                "switch-linear produced nonfinite float32 output"
            )
        output_flat[positions] = _switch_linear_round(result, output_dtype)
    return output_flat.reshape(output_shape)


def quantization_fingerprint(
    codes: TensorView, spec: QuantizationSpec, *, values: Mapping[int, TensorView],
) -> str:
    """Content digest of the descriptor, codes, and every parameter dependency.

    This weight-only digest is not a replacement for the full Alignment trace
    or testcase identity. Includes layout metadata conservatively, not paths.
    """
    validate_parameters(spec, values)
    _tensor(codes, spec.storage_dtype, spec.logical_shape, "codes")
    digest = hashlib.sha256(b"inferref-quantization-fingerprint/v1\0")
    descriptor = json.dumps(spec.to_dict(), sort_keys=True, separators=(",", ":"),
                            allow_nan=False).encode("utf-8")
    digest.update(len(descriptor).to_bytes(8, "little"))
    digest.update(descriptor)
    for tensor in (codes, *(values[value_id] for value_id in spec.dependencies)):
        blob = encode(dtype=tensor.dtype, shape=tensor.shape, stride=tensor.stride,
                      storage_offset=tensor.storage_offset, payload=tensor.payload_bytes())
        digest.update(len(blob).to_bytes(8, "little"))
        digest.update(blob)
    return digest.hexdigest()
