"""Quantized KV-cache and GQA attention reference tests (0.13 freeze §1-§5)."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pytest

from inferref.quantization import (
    QuantizationError,
    QuantizationSpec,
    QuantizedAppendResult,
    cosine_similarity,
    dequantize,
    dequantize_fp8,
    drift_metrics,
    encode_e4m3fn,
    l2_drift,
    max_abs_error,
    quantized_append_reference,
    sdpa_gqa_quant_kv_reference,
)
from inferref.quantization import kv_cache as kv_cache_module
from inferref.quantization.artifacts import validate_registry
from inferref.tensor import codec
from inferref.tensor.dtype_numpy import (
    bfloat16_bytes_to_float32,
    float8_bytes_to_float32,
    float32_to_bfloat16_bytes,
)

FP8_SCHEME = "scaled-fp8-e4m3fn/v1"


def tensor(data, dtype="float32"):
    if dtype == "float8_e4m3fn":
        array = np.asarray(data, dtype=np.uint8)
    elif dtype == "bfloat16":
        array = np.asarray(data, dtype=np.uint16)
    else:
        array = np.asarray(data, dtype=dtype)
    return codec.decode(
        codec.encode(
            dtype=dtype,
            shape=array.shape,
            stride=codec.contiguous_stride(array.shape),
            payload=array.tobytes(),
        )
    )


def bf16(values):
    return tensor(float32_to_bfloat16_bytes(np.asarray(values, dtype=np.float32)), "bfloat16")


def fp8_from_values(values, scale):
    """Encode float32 values through the frozen clamp/scale FP8 rule."""
    values = np.asarray(values, dtype=np.float32)
    scaled = values / np.float32(scale)
    return encode_e4m3fn(np.clip(scaled, np.float32(-448.0), np.float32(448.0)).astype(np.float32))


def fp8_decode(bits):
    return float8_bytes_to_float32(np.asarray(bits, dtype=np.uint8), "float8_e4m3fn")


def fp8_spec(
    shape,
    *,
    granularity="per_tensor",
    axis=None,
    group_size=None,
    scale_value_id=1,
):
    return QuantizationSpec(
        logical_shape=shape,
        scale_value_id=scale_value_id,
        scheme=FP8_SCHEME,
        storage_dtype="float8_e4m3fn",
        granularity=granularity,
        axis=axis,
        group_size=group_size,
    )


def int8_spec(
    shape,
    *,
    granularity="per_tensor",
    axis=None,
    group_size=None,
    scale_value_id=1,
    zero_point_value_id=None,
):
    return QuantizationSpec(
        logical_shape=shape,
        scale_value_id=scale_value_id,
        zero_point_value_id=zero_point_value_id,
        granularity=granularity,
        axis=axis,
        group_size=group_size,
    )


def pos(value, dtype="int32"):
    return tensor(np.array(value, dtype=dtype), dtype)


def int8_codes_oracle(values, scale, zero):
    with np.errstate(over="ignore", invalid="raise", divide="raise", under="ignore"):
        rounded = np.rint(np.asarray(values, dtype=np.float32) / np.float32(scale))
        return np.clip(rounded + np.float32(zero), -128, 127).astype(np.int8)


# -- scaled FP8 descriptor and dequantization ------------------------------


def test_scaled_fp8_descriptor_roundtrip_and_parameter_shapes():
    shape = (1, 2, 4, 8)
    per_tensor = fp8_spec(shape)
    assert per_tensor.storage_dtype == "float8_e4m3fn"
    assert per_tensor.compute_dtype == "float32"
    assert per_tensor.rounding == "nearest_even"
    assert per_tensor.saturation == "clamp"
    assert per_tensor.zero_point_value_id is None
    assert per_tensor.codebook_value_id is None and per_tensor.codebook is None
    assert per_tensor.parameter_shape == ()
    assert per_tensor.dependencies == (1,)
    document = json.loads(json.dumps(per_tensor.to_dict()))
    assert QuantizationSpec.from_dict(document) == per_tensor
    assert document["scheme"] == FP8_SCHEME
    assert document["storage_dtype"] == "float8_e4m3fn"
    assert document["zero_point_value_id"] is None

    per_head = fp8_spec(shape, granularity="per_axis", axis=1)
    assert per_head.parameter_shape == (2,)
    assert fp8_spec(shape, granularity="per_axis", axis=2).parameter_shape == (4,)
    per_group = fp8_spec(shape, granularity="per_group", axis=3, group_size=3)
    assert per_group.parameter_shape == (1, 2, 4, 3)
    assert QuantizationSpec.from_dict(json.loads(json.dumps(per_group.to_dict()))) == per_group


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scheme": "scaled-fp8-e4m3fn/v1", "storage_dtype": "int8"},
        {"scheme": "scaled-fp8-e4m3fn/v1", "storage_dtype": "float8_e4m3fn", "compute_dtype": "float16"},
        {"scheme": "scaled-fp8-e4m3fn/v1", "storage_dtype": "float8_e4m3fn", "rounding": "nearest_away"},
        {"scheme": "scaled-fp8-e4m3fn/v1", "storage_dtype": "float8_e4m3fn", "saturation": "wrap"},
        {"scheme": "scaled-fp8-e4m3fn/v1", "storage_dtype": "float8_e4m3fn", "granularity": "per_block", "group_size": 4},
        {"scheme": "scaled-fp8-e4m3fn/v1", "storage_dtype": "float8_e4m3fn", "granularity": "per_axis"},
        {"scheme": "scaled-fp8-e4m3fn/v1", "storage_dtype": "float8_e4m3fn", "granularity": "per_group", "axis": 3, "group_size": 0},
        {"scheme": "scaled-fp8-e4m3fn/v1", "storage_dtype": "float8_e4m3fn", "granularity": "per_group", "axis": 3, "group_size": True},
        {"scheme": "scaled-fp8-e4m3fn/v1", "storage_dtype": "float8_e4m3fn", "zero_point_value_id": 2},
        {"scheme": "scaled-fp8-e4m3fn/v1", "storage_dtype": "float8_e4m3fn", "codebook_value_id": 2},
        {"scheme": "scaled-fp8-e4m3fn/v1", "storage_dtype": "float8_e4m3fn", "codebook": "custom"},
    ],
)
def test_scaled_fp8_descriptor_rejects_unsupported_fields(kwargs):
    base = {"logical_shape": (1, 2, 4, 8), "scale_value_id": 1}
    base.update(kwargs)
    with pytest.raises(QuantizationError):
        QuantizationSpec(**base)


def test_scaled_fp8_from_dict_rejects_non_block_shape_and_accepts_e5m2():
    data = fp8_spec((1, 2, 4, 8)).to_dict()
    with pytest.raises(QuantizationError):
        QuantizationSpec.from_dict({**data, "block_shape": [1, 128]})
    assert QuantizationSpec.from_dict(
        {**data, "scheme": "scaled-fp8-e5m2/v1", "storage_dtype": "float8_e5m2"}
    ).storage_dtype == "float8_e5m2"


def test_encode_e4m3fn_roundtrip_rounding_and_saturation():
    positive = np.arange(0, 0x7F, dtype=np.uint8)
    values = float8_bytes_to_float32(positive, "float8_e4m3fn")
    np.testing.assert_array_equal(encode_e4m3fn(values), positive)
    negative = positive | 0x80
    np.testing.assert_array_equal(
        encode_e4m3fn(float8_bytes_to_float32(negative, "float8_e4m3fn")), negative
    )
    # Nearest-even at mantissa ties: 1.0625 is between 1.0 (0x38 even) and
    # 1.125 (0x39 odd); 1.1875 is between 1.125 (odd) and 1.25 (0x3a even).
    np.testing.assert_array_equal(
        encode_e4m3fn(np.array([1.0625, 1.1875, 432.0], dtype=np.float32)),
        np.array([0x38, 0x3A, 0x7E], dtype=np.uint8),
    )
    np.testing.assert_array_equal(
        encode_e4m3fn(np.array([449.0, -449.0, 1e30, -1e30], dtype=np.float32)),
        np.array([0x7E, 0xFE, 0x7E, 0xFE], dtype=np.uint8),
    )
    for bad in (
        np.array([np.nan], dtype=np.float32),
        np.array([np.inf], dtype=np.float32),
        np.array([1.0], dtype=np.float64),
    ):
        with pytest.raises(QuantizationError):
            encode_e4m3fn(bad)


def test_scaled_fp8_dequantization_and_finite_range_checks():
    shape = (1, 2, 2, 4)
    spec = fp8_spec(shape, granularity="per_axis", axis=1)
    codes = np.array([0x38, 0x30, 0x40, 0xB8], dtype=np.uint8)
    raw = np.tile(codes, (1, 2, 2, 1))
    scales = np.array([0.5, 2.0], dtype=np.float32)
    values = {1: tensor(scales)}
    actual = dequantize(tensor(raw, "float8_e4m3fn"), spec, values=values)
    expected = np.empty(shape, dtype=np.float32)
    decoded = fp8_decode(codes)
    for head in range(2):
        expected[:, head, :, :] = decoded * scales[head]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        dequantize_fp8(tensor(raw, "float8_e4m3fn"), spec, values=values), expected
    )

    nan_codes = np.zeros(shape, dtype=np.uint8)
    nan_codes[0, 0, 0, 0] = 0x7F
    with pytest.raises(QuantizationError, match="finite"):
        dequantize(tensor(nan_codes, "float8_e4m3fn"), spec, values=values)
    for scale in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(QuantizationError, match="strictly positive"):
            dequantize(tensor(raw, "float8_e4m3fn"), spec,
                       values={1: tensor(np.full(2, scale, dtype=np.float32))})
    with pytest.raises(QuantizationError, match="overflow"):
        dequantize(
            tensor(np.full(shape, 0x7E, dtype=np.uint8), "float8_e4m3fn"),
            fp8_spec(shape),
            values={1: tensor(np.finfo(np.float32).max)},
        )
    with pytest.raises(QuantizationError):
        dequantize(tensor(raw, "int8"), spec, values=values)
    with pytest.raises(QuantizationError, match="not affine"):
        from inferref.quantization import quantize_affine

        quantize_affine(np.zeros(shape, np.float32), spec, values=values)


def test_fp8_registry_validation_checks_scale_shape_and_dtype():
    shape = (1, 2, 4, 8)
    spec = fp8_spec(
        shape, granularity="per_group", axis=3, group_size=3, scale_value_id=2
    )
    records = [
        {"id": 1, "dtype": "float8_e4m3fn", "shape": list(shape),
         "quantization": spec.to_dict()},
        {"id": 2, "dtype": "float32", "shape": [1, 2, 4, 3]},
    ]
    closure = validate_registry(records)
    assert closure.quantized_ids == (1,)
    assert closure.parameter_ids == (2,)
    with pytest.raises(QuantizationError, match="expected"):
        validate_registry([records[0], {"id": 2, "dtype": "float32", "shape": [1, 2, 4, 2]}])


# -- quantized append reference -------------------------------------------


@pytest.mark.parametrize("asymmetric", [False, True])
def test_append_int8_per_tensor_symmetric_and_asymmetric(asymmetric):
    shape = (2, 2, 5, 4)
    batch, heads, capacity, head_dim = shape
    cache = tensor(
        np.arange(batch * heads * capacity * head_dim, dtype=np.int8).reshape(shape),
        "int8",
    )
    new_values = np.linspace(-2.0, 3.0, batch * heads * 2 * head_dim, dtype=np.float32).reshape(
        batch, heads, 2, head_dim
    )
    scale = np.float32(0.125)
    zero = -7 if asymmetric else 0
    spec = int8_spec(
        shape, zero_point_value_id=2 if asymmetric else None
    )
    values = {1: tensor(scale)}
    if asymmetric:
        values[2] = tensor(np.array(zero, dtype=np.int8), "int8")
    result = quantized_append_reference(
        cache, cache, new_values, new_values, pos(2), spec, spec, values=values
    )
    assert result.cache_k_out.shape == shape
    assert result.cache_k_out.dtype == "int8"
    assert result.spec_k_out == spec
    assert result.scale_k_out is values[1]
    if asymmetric:
        assert result.zero_point_k_out is values[2]
    else:
        assert result.zero_point_k_out is None
    expected_codes = int8_codes_oracle(new_values, scale, zero)
    np.testing.assert_array_equal(result.cache_k_out.data[:, :, 2:4, :], expected_codes)
    np.testing.assert_array_equal(result.cache_k_out.data[:, :, :2, :], cache.data[:, :, :2, :])
    np.testing.assert_array_equal(result.cache_k_out.data[:, :, 4:, :], cache.data[:, :, 4:, :])
    expected_dequant = (
        expected_codes.astype(np.float32) - np.float32(zero)
    ) * scale
    np.testing.assert_array_equal(
        result.dequantized_k[:, :, 2:4, :], expected_dequant
    )


@pytest.mark.parametrize(
    ("granularity", "axis", "group_size", "parameter_shape"),
    [
        ("per_axis", 1, None, (2,)),
        ("per_axis", 2, None, (5,)),
        ("per_group", 3, 3, (2, 2, 5, 2)),
    ],
)
def test_append_int8_per_head_per_token_and_per_group(
    granularity, axis, group_size, parameter_shape
):
    shape = (2, 2, 5, 4)
    batch, heads, _capacity, head_dim = shape
    cache = tensor(np.zeros(shape, dtype=np.int8), "int8")
    new_values = np.linspace(-1.5, 2.5, batch * heads * 2 * head_dim, dtype=np.float32).reshape(
        batch, heads, 2, head_dim
    )
    scale = np.arange(1, int(np.prod(parameter_shape)) + 1, dtype=np.float32).reshape(
        parameter_shape
    ) * np.float32(0.05)
    spec = int8_spec(
        shape,
        granularity=granularity,
        axis=axis,
        group_size=group_size,
    )
    values = {1: tensor(scale)}
    result = quantized_append_reference(
        cache, cache, new_values, new_values, pos(1), spec, spec, values=values
    )
    if granularity == "per_axis" and axis == 1:
        expanded = scale.reshape(1, heads, 1, 1)
    elif granularity == "per_axis" and axis == 2:
        expanded = scale[1:3].reshape(1, 1, 2, 1)
    else:
        assert group_size == 3
        indices = np.arange(head_dim) // group_size
        expanded = np.take(scale[:, :, 1:3, :], indices, axis=3)
    expected = int8_codes_oracle(new_values, expanded, 0)
    np.testing.assert_array_equal(result.cache_k_out.data[:, :, 1:3, :], expected)
    np.testing.assert_array_equal(result.cache_k_out.data[:, :, :1, :], cache.data[:, :, :1, :])
    np.testing.assert_array_equal(result.cache_k_out.data[:, :, 3:, :], cache.data[:, :, 3:, :])
    np.testing.assert_array_equal(
        result.dequantized_k[:, :, 1:3, :],
        expected.astype(np.float32) * expanded,
    )


@pytest.mark.parametrize(
    ("granularity", "axis", "group_size", "parameter_shape"),
    [
        ("per_tensor", None, None, ()),
        ("per_axis", 1, None, (2,)),
        ("per_axis", 2, None, (5,)),
        ("per_group", 3, 3, (2, 2, 5, 2)),
    ],
)
def test_append_fp8_per_tensor_per_head_per_token_and_per_group(
    granularity, axis, group_size, parameter_shape
):
    shape = (2, 2, 5, 4)
    batch, heads, _capacity, head_dim = shape
    cache = tensor(np.zeros(shape, dtype=np.uint8), "float8_e4m3fn")
    new_values = np.linspace(-3.0, 3.0, batch * heads * 2 * head_dim, dtype=np.float32).reshape(
        batch, heads, 2, head_dim
    )
    scale = (
        np.ones(parameter_shape, dtype=np.float32)
        if parameter_shape == ()
        else np.arange(1, int(np.prod(parameter_shape)) + 1, dtype=np.float32).reshape(
            parameter_shape
        )
        * np.float32(0.25)
    )
    spec = fp8_spec(
        shape,
        granularity=granularity,
        axis=axis,
        group_size=group_size,
    )
    values = {1: tensor(scale)}
    result = quantized_append_reference(
        cache, cache, new_values, new_values, pos(1), spec, spec, values=values
    )
    if granularity == "per_tensor":
        expanded = np.broadcast_to(scale.reshape(()), new_values.shape)
    elif granularity == "per_axis" and axis == 1:
        expanded = np.broadcast_to(scale.reshape(1, heads, 1, 1), new_values.shape)
    elif granularity == "per_axis" and axis == 2:
        expanded = np.broadcast_to(scale[1:3].reshape(1, 1, 2, 1), new_values.shape)
    else:
        indices = np.arange(head_dim) // group_size
        expanded = np.broadcast_to(
            np.take(scale[:, :, 1:3, :], indices, axis=3), new_values.shape
        )
    expected = encode_e4m3fn(
        np.clip(
            new_values / expanded.astype(np.float32),
            np.float32(-448.0),
            np.float32(448.0),
        ).astype(np.float32)
    )
    np.testing.assert_array_equal(result.cache_k_out.data[:, :, 1:3, :], expected)
    np.testing.assert_array_equal(result.cache_k_out.data[:, :, :1, :], cache.data[:, :, :1, :])
    np.testing.assert_array_equal(result.cache_k_out.data[:, :, 3:, :], cache.data[:, :, 3:, :])
    np.testing.assert_array_equal(
        result.dequantized_k[:, :, 1:3, :],
        fp8_decode(expected) * expanded,
    )


def test_append_dynamic_per_token_int8_symmetric_and_asymmetric():
    shape = (1, 2, 4, 3)
    capacity = shape[2]
    cache = tensor(np.zeros(shape, dtype=np.int8), "int8")
    new_values = np.array(
        [[[[2.0, 2.0, 2.0], [0.5, 4.0, -2.0]]],
         [[[2.0, 2.0, 2.0], [1.0, -1.0, 0.0]]]],
        dtype=np.float32,
    ).reshape(1, 2, 2, 3)
    # Symmetric dynamic.
    spec = int8_spec(shape, granularity="per_axis", axis=2)
    input_scale = np.array([9.0, 9.0, 9.0, 9.0], dtype=np.float32)
    values = {1: tensor(input_scale)}
    result = quantized_append_reference(
        cache,
        cache,
        new_values,
        new_values,
        pos(1),
        spec,
        spec,
        values=values,
        dynamic_parameters=True,
        scale_k_value_id=20,
        scale_v_value_id=21,
    )
    max_abs = np.max(np.abs(new_values), axis=(0, 1, 3))
    expected_scale = np.where(max_abs > 0, max_abs / np.float32(127.0), np.float32(1.0)).astype(
        np.float32
    )
    assert result.scale_k_value_id == 20
    assert result.spec_k_out.scale_value_id == 20
    np.testing.assert_array_equal(result.scale_k_out.data[0], input_scale[0])
    np.testing.assert_array_equal(result.scale_k_out.data[1:3], expected_scale)
    np.testing.assert_array_equal(result.scale_k_out.data[3], input_scale[3])
    expected_codes = int8_codes_oracle(
        new_values, expected_scale.reshape(1, 1, 2, 1), 0
    )
    np.testing.assert_array_equal(result.cache_k_out.data[:, :, 1:3, :], expected_codes)

    # Asymmetric dynamic with one all-equal token (scale=1 fallback).
    spec_a = int8_spec(
        shape,
        granularity="per_axis",
        axis=2,
        zero_point_value_id=2,
    )
    values_a = {
        1: tensor(input_scale),
        2: tensor(np.zeros(capacity, dtype=np.int8), "int8"),
    }
    result_a = quantized_append_reference(
        cache,
        cache,
        new_values,
        new_values,
        pos(1),
        spec_a,
        spec_a,
        values=values_a,
        dynamic_parameters=True,
        output_value_ids={
            "scale_k": 30,
            "scale_v": 31,
            "zero_point_k": 32,
            "zero_point_v": 33,
        },
    )
    vmax = np.max(new_values, axis=(0, 1, 3))
    vmin = np.min(new_values, axis=(0, 1, 3))
    span = vmax - vmin
    expected_scale_a = np.where(
        span > 0, span / np.float32(255.0), np.float32(1.0)
    ).astype(np.float32)
    expected_zero_a = np.clip(
        np.rint(np.float32(-128.0) - vmin / expected_scale_a), -128, 127
    ).astype(np.int8)
    assert result_a.spec_k_out.scale_value_id == 30
    assert result_a.spec_k_out.zero_point_value_id == 32
    np.testing.assert_array_equal(result_a.scale_k_out.data[1:3], expected_scale_a)
    np.testing.assert_array_equal(result_a.zero_point_k_out.data[1:3], expected_zero_a)
    np.testing.assert_array_equal(result_a.zero_point_k_out.data[0], 0)
    np.testing.assert_array_equal(result_a.zero_point_k_out.data[3], 0)
    expected_codes_a = int8_codes_oracle(
        new_values,
        expected_scale_a.reshape(1, 1, 2, 1),
        expected_zero_a.reshape(1, 1, 2, 1),
    )
    np.testing.assert_array_equal(result_a.cache_k_out.data[:, :, 1:3, :], expected_codes_a)
    assert result_a.scale_k_value_id in result_a.values_out
    assert result_a.zero_point_k_value_id in result_a.values_out


def test_append_dynamic_per_group_fp8_with_odd_tail():
    shape = (1, 2, 4, 7)
    cache = tensor(np.zeros(shape, dtype=np.uint8), "float8_e4m3fn")
    new_values = np.linspace(-2.0, 5.0, 1 * 2 * 2 * 7, dtype=np.float32).reshape(1, 2, 2, 7)
    spec = fp8_spec(
        shape,
        granularity="per_group",
        axis=3,
        group_size=3,
    )
    input_scale = np.ones((1, 2, 4, 3), dtype=np.float32)
    values = {1: tensor(input_scale)}
    result = quantized_append_reference(
        cache,
        cache,
        new_values,
        new_values,
        pos(1),
        spec,
        spec,
        values=values,
        dynamic_parameters=True,
        scale_k_value_id=40,
        scale_v_value_id=41,
    )
    expected_scale = np.ones((1, 2, 2, 3), dtype=np.float32)
    for group in range(3):
        start = group * 3
        stop = min(7, start + 3)
        maximum = np.max(np.abs(new_values[..., start:stop]), axis=3)
        expected_scale[..., group] = np.where(
            maximum > 0, maximum / np.float32(448.0), np.float32(1.0)
        )
    np.testing.assert_array_equal(result.scale_k_out.data[:, :, 0, :], 1.0)
    np.testing.assert_array_equal(result.scale_k_out.data[:, :, 1:3, :], expected_scale)
    np.testing.assert_array_equal(result.scale_k_out.data[:, :, 3, :], 1.0)
    indices = np.arange(7) // 3
    expanded = np.take(expected_scale, indices, axis=3)
    expected_codes = encode_e4m3fn(
        np.clip(
            new_values / expanded,
            np.float32(-448.0),
            np.float32(448.0),
        ).astype(np.float32)
    )
    np.testing.assert_array_equal(result.cache_k_out.data[:, :, 1:3, :], expected_codes)


def test_append_dynamic_per_group_int8_asymmetric_with_odd_tail():
    shape = (1, 2, 4, 5)
    cache = tensor(np.zeros(shape, dtype=np.int8), "int8")
    new_values = np.linspace(-3.0, 4.0, 1 * 2 * 2 * 5, dtype=np.float32).reshape(
        1, 2, 2, 5
    )
    spec = int8_spec(
        shape,
        granularity="per_group",
        axis=3,
        group_size=3,
        zero_point_value_id=2,
    )
    input_scale = np.ones((1, 2, 4, 2), dtype=np.float32)
    input_zero = np.zeros((1, 2, 4, 2), dtype=np.int8)
    result = quantized_append_reference(
        cache,
        cache,
        new_values,
        new_values,
        pos(1),
        spec,
        spec,
        values={1: tensor(input_scale), 2: tensor(input_zero, "int8")},
        dynamic_parameters=True,
        output_value_ids={
            "scale_k": 50,
            "scale_v": 51,
            "zero_point_k": 52,
            "zero_point_v": 53,
        },
    )
    expected_scale = np.ones((1, 2, 2, 2), dtype=np.float32)
    expected_zero = np.zeros((1, 2, 2, 2), dtype=np.int8)
    for group, (start, stop) in enumerate(((0, 3), (3, 5))):
        chunk = new_values[..., start:stop]
        maximum = np.max(chunk, axis=3)
        minimum = np.min(chunk, axis=3)
        span = maximum - minimum
        scale = np.where(span > 0, span / np.float32(255.0), np.float32(1.0))
        expected_scale[..., group] = scale
        expected_zero[..., group] = np.clip(
            np.rint(np.float32(-128.0) - minimum / scale), -128, 127
        ).astype(np.int8)
    np.testing.assert_array_equal(result.scale_k_out.data[:, :, 1:3, :], expected_scale)
    np.testing.assert_array_equal(result.scale_k_out.data[:, :, 0, :], 1.0)
    np.testing.assert_array_equal(result.scale_k_out.data[:, :, 3, :], 1.0)
    np.testing.assert_array_equal(result.zero_point_k_out.data[:, :, 1:3, :], expected_zero)
    indices = np.arange(5) // 3
    expanded_scale = np.take(expected_scale, indices, axis=3)
    expanded_zero = np.take(expected_zero, indices, axis=3)
    expected_codes = int8_codes_oracle(new_values, expanded_scale, expanded_zero)
    np.testing.assert_array_equal(result.cache_k_out.data[:, :, 1:3, :], expected_codes)


def test_append_dynamic_per_token_fp8():
    shape = (1, 2, 4, 3)
    cache = tensor(np.zeros(shape, dtype=np.uint8), "float8_e4m3fn")
    new_values = np.linspace(-2.0, 3.0, 1 * 2 * 2 * 3, dtype=np.float32).reshape(
        1, 2, 2, 3
    )
    spec = fp8_spec(shape, granularity="per_axis", axis=2)
    input_scale = np.ones(shape[2], dtype=np.float32)
    result = quantized_append_reference(
        cache,
        cache,
        new_values,
        new_values,
        pos(1),
        spec,
        spec,
        values={1: tensor(input_scale)},
        dynamic_parameters=True,
        output_value_ids={"scale_k": 60, "scale_v": 61},
    )
    maximum = np.max(np.abs(new_values), axis=(0, 1, 3))
    expected_scale = np.where(
        maximum > 0, maximum / np.float32(448.0), np.float32(1.0)
    ).astype(np.float32)
    np.testing.assert_array_equal(result.scale_k_out.data[0], input_scale[0])
    np.testing.assert_array_equal(result.scale_k_out.data[1:3], expected_scale)
    np.testing.assert_array_equal(result.scale_k_out.data[3], input_scale[3])
    expanded = expected_scale.reshape(1, 1, 2, 1)
    expected_codes = encode_e4m3fn(
        np.clip(new_values / expanded, np.float32(-448.0), np.float32(448.0)).astype(
            np.float32
        )
    )
    np.testing.assert_array_equal(result.cache_k_out.data[:, :, 1:3, :], expected_codes)


def test_append_static_parameters_reused_even_when_dynamic_requested():
    shape = (1, 2, 4, 4)
    cache = tensor(np.zeros(shape, dtype=np.int8), "int8")
    new_values = np.ones((1, 2, 1, 4), dtype=np.float32)
    spec = int8_spec(shape, granularity="per_axis", axis=1)
    scale = np.array([0.25, 0.5], dtype=np.float32)
    values = {1: tensor(scale)}
    result = quantized_append_reference(
        cache,
        cache,
        new_values,
        new_values,
        pos(0),
        spec,
        spec,
        values=values,
        dynamic_parameters=True,
    )
    assert result.spec_k_out == spec
    assert result.scale_k_out is values[1]
    assert result.scale_k_value_id == spec.scale_value_id


def test_append_position_boundaries_and_negative_inputs():
    shape = (1, 2, 4, 4)
    cache = tensor(np.zeros(shape, dtype=np.int8), "int8")
    new_values = np.ones((1, 2, 2, 4), dtype=np.float32)
    spec = int8_spec(shape)
    values = {1: tensor(0.5)}

    for index, dtype in ((0, "int32"), (2, "int64")):
        result = quantized_append_reference(
            cache, cache, new_values, new_values, pos(index, dtype), spec, spec, values=values
        )
        assert result.cache_k_out.shape == shape

    bad_calls = [
        (pos(-1), new_values),
        (pos(3), new_values),
        (1, new_values),
        (tensor(np.array([1, 2], dtype=np.int32), "int32"), new_values),
        (pos(1), np.ones((1, 2, 0, 4), dtype=np.float32)),
        (pos(1), np.ones((1, 2, 2, 3), dtype=np.float32)),
        (pos(1), np.ones((1, 2, 2, 4), dtype=np.float64)),
        (pos(1), np.full((1, 2, 2, 4), np.nan, dtype=np.float32)),
        (pos(1), np.full((1, 2, 2, 4), np.inf, dtype=np.float32)),
    ]
    for position, new_k in bad_calls:
        with pytest.raises(QuantizationError):
            quantized_append_reference(
                cache, cache, new_k, new_k, position, spec, spec, values=values
            )
    with pytest.raises(QuantizationError):
        quantized_append_reference(
            cache,
            cache,
            np.ones((1, 2, 5, 4), dtype=np.float32),
            np.ones((1, 2, 5, 4), dtype=np.float32),
            pos(0),
            spec,
            spec,
            values=values,
        )
    # Input cache FP8 NaN code fails closed even in an untouched slot.
    fp8_shape = (1, 1, 3, 2)
    fp8_cache = np.zeros(fp8_shape, dtype=np.uint8)
    fp8_cache[0, 0, 0, 0] = 0x7F
    fp8_spec_ = fp8_spec(fp8_shape)
    with pytest.raises(QuantizationError, match="finite"):
        quantized_append_reference(
            tensor(fp8_cache, "float8_e4m3fn"),
            tensor(fp8_cache, "float8_e4m3fn"),
            np.ones((1, 1, 1, 2), dtype=np.float32),
            np.ones((1, 1, 1, 2), dtype=np.float32),
            pos(1),
            fp8_spec_,
            fp8_spec_,
            values={1: tensor(0.5)},
        )
    # Bad output parameter ID collisions fail closed.
    per_token = int8_spec(shape, granularity="per_axis", axis=2)
    with pytest.raises(QuantizationError, match="collides"):
        quantized_append_reference(
            cache,
            cache,
            new_values,
            new_values,
            pos(0),
            per_token,
            per_token,
            values={1: tensor(np.ones(4, dtype=np.float32))},
            dynamic_parameters=True,
            scale_k_value_id=1,
        )


def test_append_accepts_bfloat16_and_float16_new_tokens():
    shape = (1, 1, 3, 2)
    cache = tensor(np.zeros(shape, dtype=np.int8), "int8")
    spec = int8_spec(shape)
    values = {1: tensor(0.25)}
    values_f32 = np.array([[[[1.0, -2.0]]]], dtype=np.float32)
    expected = int8_codes_oracle(values_f32, 0.25, 0)
    for new_tensor in (
        bf16(values_f32),
        tensor(values_f32.astype(np.float16), "float16"),
        values_f32.astype(np.float16),
    ):
        result = quantized_append_reference(
            cache, cache, new_tensor, new_tensor, pos(0), spec, spec, values=values
        )
        np.testing.assert_array_equal(result.cache_k_out.data[:, :, 0:1, :], expected)


# -- SDPA GQA quantized KV ------------------------------------------------


def _sdpa_oracle(query, decoded_k, decoded_v, scale, mask):
    _batch, query_heads, _query_seq, _head_dim = query.shape
    kv_heads = decoded_k.shape[1]
    ratio = query_heads // kv_heads
    k = np.repeat(decoded_k, ratio, axis=1).astype(np.float64)
    v = np.repeat(decoded_v, ratio, axis=1).astype(np.float64)
    scores = np.matmul(query.astype(np.float64), np.swapaxes(k, -1, -2))
    scores = scores * float(scale)
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    denom = np.sum(exp, axis=-1, keepdims=True)
    weights = np.where(denom > 0, exp / denom, 0.0)
    return np.matmul(weights, v)


@pytest.mark.parametrize("ratio", [1, 4, 8])
def test_sdpa_gqa_quant_kv_ratios_and_float32_accumulation(ratio):
    batch, kv_heads, capacity, head_dim = 2, 1 if ratio == 8 else 2, 5, 4
    query_heads = kv_heads * ratio
    shape = (batch, kv_heads, capacity, head_dim)
    rng = np.random.RandomState(42 + ratio)
    codes = rng.randint(-20, 21, size=shape, dtype=np.int8)
    scale = np.float32(0.125)
    spec = int8_spec(shape)
    values = {1: tensor(scale)}
    query = rng.randn(batch, query_heads, 3, head_dim).astype(np.float32)
    result = sdpa_gqa_quant_kv_reference(
        query,
        tensor(codes, "int8"),
        tensor(codes, "int8"),
        spec,
        spec,
        values=values,
    )
    assert result.dtype == np.float32
    assert result.shape == query.shape
    decoded = codes.astype(np.float32) * scale
    expected = _sdpa_oracle(query, decoded, decoded, 1.0 / math.sqrt(head_dim), None)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)


def test_sdpa_mask_scale_and_output_dtype_casts():
    shape = (1, 2, 3, 4)
    batch, _kv_heads, capacity, head_dim = shape
    codes = np.arange(-12, 12, dtype=np.int8).reshape(shape)
    spec = int8_spec(shape)
    values = {1: tensor(0.25)}
    query = np.linspace(-1.0, 1.5, batch * 4 * 2 * head_dim, dtype=np.float32).reshape(
        batch, 4, 2, head_dim
    )
    cache_k = tensor(codes, "int8")
    cache_v = tensor(codes, "int8")
    default = sdpa_gqa_quant_kv_reference(
        query, cache_k, cache_v, spec, spec, values=values
    )
    explicit = sdpa_gqa_quant_kv_reference(
        query,
        cache_k,
        cache_v,
        spec,
        spec,
        values=values,
        scale=np.array(1.0 / math.sqrt(head_dim), dtype=np.float32),
    )
    np.testing.assert_array_equal(default, explicit)
    changed = sdpa_gqa_quant_kv_reference(
        query,
        cache_k,
        cache_v,
        spec,
        spec,
        values=values,
        scale=np.array(2.0, dtype=np.float32),
    )
    assert not np.array_equal(default, changed)

    # A single unmasked position forces the output to that dequantized V row.
    mask_values = np.zeros((batch, 4, 2, capacity), dtype=bool)
    mask_values[..., 1] = True
    mask = tensor(mask_values, "bool")
    masked = sdpa_gqa_quant_kv_reference(
        query, cache_k, cache_v, spec, spec, values=values, attention_mask=mask
    )
    decoded_v = codes.astype(np.float32) * 0.25
    expected_v = np.repeat(decoded_v, 2, axis=1)[:, :, 1:2, :]
    np.testing.assert_allclose(
        masked, np.broadcast_to(expected_v, masked.shape), rtol=1e-6, atol=1e-6
    )
    # Broadcastable mask shape [query_seq, capacity] and all-masked rows.
    row_mask = np.zeros((2, capacity), dtype=bool)
    row_mask[0, :] = True
    row_mask[1, :] = False
    out = sdpa_gqa_quant_kv_reference(
        query,
        cache_k,
        cache_v,
        spec,
        spec,
        values=values,
        attention_mask=tensor(row_mask, "bool"),
    )
    assert np.all(out[:, :, 0, :] != 0)
    np.testing.assert_array_equal(out[:, :, 1, :], 0.0)

    # Output casts: float16 and bfloat16 are applied once to the float32 result.
    float16_query = tensor(query.astype(np.float16), "float16")
    float16_result = sdpa_gqa_quant_kv_reference(
        float16_query, cache_k, cache_v, spec, spec, values=values
    )
    assert float16_result.dtype == np.float16
    np.testing.assert_array_equal(
        float16_result,
        sdpa_gqa_quant_kv_reference(
            float16_query.as_float32(), cache_k, cache_v, spec, spec, values=values
        ).astype(np.float16),
    )
    bf16_query = bf16(query)
    bf16_result = sdpa_gqa_quant_kv_reference(
        bf16_query, cache_k, cache_v, spec, spec, values=values
    )
    assert bf16_result.dtype == np.uint16
    expected_bf16 = float32_to_bfloat16_bytes(
        sdpa_gqa_quant_kv_reference(
            bf16_query.as_float32(), cache_k, cache_v, spec, spec, values=values
        )
    )
    np.testing.assert_array_equal(bf16_result, expected_bf16)
    assert bfloat16_bytes_to_float32(bf16_result).shape == query.shape


def test_sdpa_quant_kv_negative_cases():
    shape = (1, 2, 3, 4)
    codes = np.zeros(shape, dtype=np.int8)
    spec = int8_spec(shape)
    values = {1: tensor(0.25)}
    query = np.ones((1, 4, 2, 4), dtype=np.float32)
    cache = tensor(codes, "int8")
    good = (query, cache, cache)
    bad_cases = [
        (query.reshape(4, 2, 4), cache, cache, values),
        (np.ones((1, 3, 2, 4), dtype=np.float32), cache, cache, values),
        (np.ones((1, 4, 2, 5), dtype=np.float32), cache, cache, values),
        (np.ones((2, 4, 2, 4), dtype=np.float32), cache, cache, values),
        (np.ones((1, 4, 2, 4), dtype=np.float64), cache, cache, values),
    ]
    for q_bad, k_bad, v_bad, vals in bad_cases:
        with pytest.raises(QuantizationError):
            sdpa_gqa_quant_kv_reference(q_bad, k_bad, v_bad, spec, spec, values=vals)
    with pytest.raises(QuantizationError):
        sdpa_gqa_quant_kv_reference(
            query,
            cache,
            tensor(np.zeros((1, 2, 4, 4), dtype=np.int8), "int8"),
            spec,
            spec,
            values=values,
        )
    with pytest.raises(QuantizationError):
        sdpa_gqa_quant_kv_reference(
            good[0], good[1], good[2], spec, spec, values=values,
            attention_mask=tensor(np.zeros((1, 4, 2, 5), dtype=bool), "bool"),
        )
    with pytest.raises(QuantizationError):
        sdpa_gqa_quant_kv_reference(
            good[0], good[1], good[2], spec, spec, values=values,
            attention_mask=np.zeros((1, 4, 2, 3), dtype=np.float32),
        )
    for bad_scale in (
        np.array(float("nan"), dtype=np.float32),
        np.array(float("inf"), dtype=np.float32),
        np.array([0.5, 1.0], dtype=np.float32),
    ):
        with pytest.raises(QuantizationError):
            sdpa_gqa_quant_kv_reference(
                good[0], good[1], good[2], spec, spec, values=values, scale=bad_scale
            )
    nan_cache = np.zeros(shape, dtype=np.uint8)
    nan_cache[0, 0, 0, 0] = 0x7F
    fp8_spec_ = fp8_spec(shape)
    with pytest.raises(QuantizationError, match="finite"):
        sdpa_gqa_quant_kv_reference(
            query,
            tensor(nan_cache, "float8_e4m3fn"),
            tensor(nan_cache, "float8_e4m3fn"),
            fp8_spec_,
            fp8_spec_,
            values={1: tensor(0.5)},
        )


# -- drift metrics --------------------------------------------------------


def test_drift_metrics_zero_norms_nonfinite_and_float64_oracle():
    engine = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    reference = np.array([[2.0, 0.0], [2.0, 6.0]], dtype=np.float32)
    assert cosine_similarity(engine, engine) == pytest.approx(1.0)
    assert cosine_similarity(engine, -engine) == pytest.approx(-1.0)
    assert cosine_similarity(np.zeros(4), np.zeros(4)) == 1.0
    assert cosine_similarity(np.zeros(4), engine.reshape(-1)) == 0.0
    assert cosine_similarity(engine.reshape(-1), np.zeros(4)) == 0.0
    assert cosine_similarity(np.array([], dtype=np.float32), np.array([], dtype=np.float32)) == 1.0
    assert max_abs_error(engine, reference) == pytest.approx(2.0)
    assert l2_drift(engine, reference) == pytest.approx(math.sqrt(1 + 4 + 1 + 4))
    oracle_left = engine.astype(np.float64).reshape(-1)
    oracle_right = reference.astype(np.float64).reshape(-1)
    oracle_cos = float(
        np.dot(oracle_left, oracle_right)
        / (np.linalg.norm(oracle_left) * np.linalg.norm(oracle_right))
    )
    assert cosine_similarity(engine, reference) == pytest.approx(oracle_cos)
    metrics = drift_metrics(engine, reference)
    assert set(metrics) == {"cosine_similarity", "max_abs_error", "l2_drift"}
    for left, right in (
        (np.array([1.0, np.nan], dtype=np.float32), engine.reshape(-1)[:2]),
        (np.array([1.0, np.inf], dtype=np.float32), engine.reshape(-1)[:2]),
    ):
        assert cosine_similarity(left, right) is None
        assert max_abs_error(left, right) is None
        assert l2_drift(left, right) is None
        assert all(value is None for value in drift_metrics(left, right).values())
    with pytest.raises(QuantizationError):
        cosine_similarity(np.ones(2), np.ones(3))


# -- lazy dequantization, direct tensor construction & validation ---------


@pytest.mark.parametrize("scheme", ["affine-int8/v1", FP8_SCHEME])
@pytest.mark.parametrize(
    ("granularity", "axis", "group_size", "dynamic"),
    [
        ("per_tensor", None, None, False),
        ("per_axis", 1, None, False),
        ("per_axis", 2, None, True),
        ("per_group", 3, 3, True),
    ],
)
def test_append_lazy_dequant_skips_full_dequantize_and_codec_roundtrip(
    monkeypatch, scheme, granularity, axis, group_size, dynamic
):
    shape = (1, 2, 6, 7)
    is_fp8 = scheme == FP8_SCHEME
    storage_dtype = "float8_e4m3fn" if is_fp8 else "int8"
    raw = (
        np.zeros(shape, dtype=np.uint8)
        if is_fp8
        else np.zeros(shape, dtype=np.int8)
    )
    cache_k = tensor(raw, storage_dtype)
    cache_v = tensor(raw, storage_dtype)
    spec = (
        fp8_spec(shape, granularity=granularity, axis=axis, group_size=group_size)
        if is_fp8
        else int8_spec(
            shape,
            granularity=granularity,
            axis=axis,
            group_size=group_size,
            zero_point_value_id=2,
        )
    )
    scale = np.full(spec.parameter_shape, 0.25, dtype=np.float32)
    values = {1: tensor(scale)}
    if not is_fp8:
        values[2] = tensor(np.zeros(spec.parameter_shape, dtype=np.int8), "int8")
    new_k = np.linspace(-2.0, 2.5, 1 * 2 * 2 * 7, dtype=np.float32).reshape(1, 2, 2, 7)
    new_v = np.linspace(-1.5, 3.0, 1 * 2 * 2 * 7, dtype=np.float32).reshape(1, 2, 2, 7)
    position = pos(2)

    dequant_calls = []
    real_dequantize = kv_cache_module.dequantize

    def spy_dequantize(*args, **kwargs):
        dequant_calls.append(args[0])
        return real_dequantize(*args, **kwargs)

    def fail_codec(*_args, **_kwargs):
        raise AssertionError("quantized_append_reference must not call codec.encode/decode")

    monkeypatch.setattr(kv_cache_module, "dequantize", spy_dequantize)
    monkeypatch.setattr(codec, "encode", fail_codec)
    monkeypatch.setattr(codec, "decode", fail_codec)

    result = quantized_append_reference(
        cache_k,
        cache_v,
        new_k,
        new_v,
        position,
        spec,
        spec,
        values=values,
        dynamic_parameters=dynamic,
    )
    assert len(dequant_calls) == 0
    assert result.cache_k_out.is_canonical_contiguous
    assert result.cache_k_out.storage_offset == 0
    assert result.cache_k_out.stride == codec.contiguous_stride(shape)
    assert result.cache_k_out.data.flags.c_contiguous

    # First access computes and caches dequantized_k; repeated reads reuse cache.
    dk1 = result.dequantized_k
    assert len(dequant_calls) == 1
    dk2 = result.dequantized_k
    dk3 = result.cache_k_dequantized
    assert dk2 is dk1
    assert dk3 is dk1
    assert len(dequant_calls) == 1

    # Accessing V computes once and caches independently.
    dv1 = result.dequantized_v
    assert len(dequant_calls) == 2
    dv2 = result.cache_v_dequantized
    assert dv2 is dv1
    assert len(dequant_calls) == 2

    # Bit-identical to calling dequantize directly on output tensors.
    expected_k = real_dequantize(result.cache_k_out, result.spec_k_out, values=result.values_out)
    expected_v = real_dequantize(result.cache_v_out, result.spec_v_out, values=result.values_out)
    np.testing.assert_array_equal(dk1, expected_k)
    np.testing.assert_array_equal(dv1, expected_v)


def test_quantized_append_result_precomputed_backward_compat_and_immutability(monkeypatch):
    shape = (1, 1, 2, 4)
    cache = tensor(np.zeros(shape, dtype=np.int8), "int8")
    spec = int8_spec(shape)
    scale_tv = tensor(np.float32(0.5))
    values = {1: scale_tv}
    precomputed_k = np.full(shape, 1.25, dtype=np.float32)
    precomputed_v = np.full(shape, -2.5, dtype=np.float32)

    def fail_dequantize(*_args, **_kwargs):
        raise AssertionError("precomputed dequantized arrays must not trigger dequantize")

    monkeypatch.setattr(kv_cache_module, "dequantize", fail_dequantize)

    res = QuantizedAppendResult(
        cache_k_out=cache,
        cache_v_out=cache,
        dequantized_k=precomputed_k,
        dequantized_v=precomputed_v,
        spec_k_out=spec,
        spec_v_out=spec,
        scale_k_out=scale_tv,
        scale_v_out=scale_tv,
        zero_point_k_out=None,
        zero_point_v_out=None,
        scale_k_value_id=1,
        scale_v_value_id=1,
        zero_point_k_value_id=None,
        zero_point_v_value_id=None,
        values_out=values,
    )
    assert res.dequantized_k is precomputed_k
    assert res.cache_k_dequantized is precomputed_k
    assert res.dequantized_v is precomputed_v
    assert res.cache_v_dequantized is precomputed_v

    with pytest.raises((AttributeError, TypeError)):
        res.cache_k_out = cache  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        res.dequantized_k = precomputed_k  # type: ignore[misc]


@pytest.mark.parametrize("nan_code", [0x7F, 0xFF])
@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize("side", ["k", "v"])
def test_append_fp8_nan_code_fails_closed_untouched_and_overwritten(nan_code, slot, side):
    shape = (1, 1, 3, 2)
    clean = np.zeros(shape, dtype=np.uint8)
    corrupt = np.zeros(shape, dtype=np.uint8)
    corrupt[0, 0, slot, 1] = nan_code
    spec = fp8_spec(shape)
    cache_k = tensor(corrupt if side == "k" else clean, "float8_e4m3fn")
    cache_v = tensor(corrupt if side == "v" else clean, "float8_e4m3fn")
    new_vals = np.ones((1, 1, 1, 2), dtype=np.float32)
    # position=1 overwrites slot 1 while leaving slot 0 untouched; both must fail closed.
    with pytest.raises(QuantizationError, match="finite"):
        quantized_append_reference(
            cache_k, cache_v, new_vals, new_vals, pos(1), spec, spec,
            values={1: tensor(0.5)},
        )


@pytest.mark.parametrize(
    ("granularity", "axis", "group_size"),
    [
        ("per_tensor", None, None),
        ("per_axis", 1, None),
        ("per_axis", 2, None),
        ("per_group", 3, 3),
    ],
)
def test_append_input_overflow_validation_fp8_and_int8(granularity, axis, group_size):
    shape = (1, 2, 3, 5)
    fmax = np.finfo(np.float32).max
    new_zeros = np.zeros((1, 2, 1, 5), dtype=np.float32)

    # FP8: non-zero code (0x40 = 2.0) with scale=FLT_MAX overflows; all-zero codes do not.
    fspec = fp8_spec(shape, granularity=granularity, axis=axis, group_size=group_size)
    fscale = np.full(fspec.parameter_shape, fmax, dtype=np.float32)
    fvalues = {1: tensor(fscale)}
    zero_fp8 = tensor(np.zeros(shape, dtype=np.uint8), "float8_e4m3fn")
    res_fp8 = quantized_append_reference(
        zero_fp8, zero_fp8, new_zeros, new_zeros, pos(0), fspec, fspec, values=fvalues
    )
    assert np.all(res_fp8.dequantized_k == 0.0)

    overflow_fp8 = np.zeros(shape, dtype=np.uint8)
    overflow_fp8[0, 1, 2, 4] = 0x40  # in tail group when group_size=3
    with pytest.raises(QuantizationError, match="overflow"):
        quantized_append_reference(
            tensor(overflow_fp8, "float8_e4m3fn"),
            zero_fp8,
            new_zeros,
            new_zeros,
            pos(0),
            fspec,
            fspec,
            values=fvalues,
        )

    # INT8 asymmetric: |q - zp| == 1 with scale=FLT_MAX is finite; |q - zp| == 2 overflows.
    ispec = int8_spec(
        shape,
        granularity=granularity,
        axis=axis,
        group_size=group_size,
        zero_point_value_id=2,
    )
    iscale = np.full(ispec.parameter_shape, fmax, dtype=np.float32)
    izero = np.full(ispec.parameter_shape, 10, dtype=np.int8)
    ivalues = {1: tensor(iscale), 2: tensor(izero, "int8")}

    ok_int8 = np.full(shape, 11, dtype=np.int8)  # |11 - 10| = 1 -> 1 * FLT_MAX is finite
    res_int8 = quantized_append_reference(
        tensor(ok_int8, "int8"),
        tensor(ok_int8, "int8"),
        new_zeros,
        new_zeros,
        pos(0),
        ispec,
        ispec,
        values=ivalues,
    )
    assert np.all(np.isfinite(res_int8.dequantized_k))

    bad_int8 = ok_int8.copy()
    bad_int8[0, 1, 2, 4] = 12  # |12 - 10| = 2 -> 2 * FLT_MAX overflows float32
    with pytest.raises(QuantizationError, match="overflow"):
        quantized_append_reference(
            tensor(bad_int8, "int8"),
            tensor(ok_int8, "int8"),
            new_zeros,
            new_zeros,
            pos(0),
            ispec,
            ispec,
            values=ivalues,
        )


def test_append_dynamic_per_group_group_size_larger_than_head_dim():
    shape = (1, 2, 3, 5)
    new_vals = np.linspace(-2.0, 3.0, 1 * 2 * 1 * 5, dtype=np.float32).reshape(1, 2, 1, 5)
    for is_fp8 in (False, True):
        storage_dtype = "float8_e4m3fn" if is_fp8 else "int8"
        raw = np.zeros(shape, dtype=np.uint8 if is_fp8 else np.int8)
        spec = (
            fp8_spec(shape, granularity="per_group", axis=3, group_size=8)
            if is_fp8
            else int8_spec(
                shape,
                granularity="per_group",
                axis=3,
                group_size=8,
                zero_point_value_id=2,
            )
        )
        assert spec.parameter_shape == (1, 2, 3, 1)
        values = {1: tensor(np.ones((1, 2, 3, 1), dtype=np.float32))}
        if not is_fp8:
            values[2] = tensor(np.zeros((1, 2, 3, 1), dtype=np.int8), "int8")
        res = quantized_append_reference(
            tensor(raw, storage_dtype),
            tensor(raw, storage_dtype),
            new_vals,
            new_vals,
            pos(1),
            spec,
            spec,
            values=values,
            dynamic_parameters=True,
        )
        expected = dequantize(res.cache_k_out, res.spec_k_out, values=res.values_out)
        np.testing.assert_array_equal(res.dequantized_k, expected)


@pytest.mark.parametrize("scheme", ["affine-int8/v1", FP8_SCHEME])
def test_append_multistep_decode_chaining_large_capacity(monkeypatch, scheme):
    shape = (1, 2, 2048, 32)
    is_fp8 = scheme == FP8_SCHEME
    storage_dtype = "float8_e4m3fn" if is_fp8 else "int8"
    spec_k = (
        fp8_spec(shape, granularity="per_group", axis=3, group_size=16)
        if is_fp8
        else int8_spec(shape, granularity="per_group", axis=3, group_size=16)
    )
    spec_v = spec_k
    cache_k = tensor(np.zeros(shape, dtype=np.uint8 if is_fp8 else np.int8), storage_dtype)
    cache_v = tensor(np.zeros(shape, dtype=np.uint8 if is_fp8 else np.int8), storage_dtype)
    values = {1: tensor(np.ones(spec_k.parameter_shape, dtype=np.float32))}
    rng = np.random.default_rng(7)

    dequant_calls = 0
    real_dequantize = kv_cache_module.dequantize

    def spy_dequantize(*args, **kwargs):
        nonlocal dequant_calls
        dequant_calls += 1
        return real_dequantize(*args, **kwargs)

    monkeypatch.setattr(kv_cache_module, "dequantize", spy_dequantize)

    last_result = None
    for step in range(32):
        new_k = rng.standard_normal((1, 2, 1, 32)).astype(np.float32)
        new_v = rng.standard_normal((1, 2, 1, 32)).astype(np.float32)
        last_result = quantized_append_reference(
            cache_k,
            cache_v,
            new_k,
            new_v,
            pos(step),
            spec_k,
            spec_v,
            values=values,
            dynamic_parameters=True,
        )
        cache_k, cache_v = last_result.cache_k_out, last_result.cache_v_out
        spec_k, spec_v = last_result.spec_k_out, last_result.spec_v_out
        values = last_result.values_out

    assert dequant_calls == 0
    assert last_result is not None
    dq_k = last_result.dequantized_k
    dq_v = last_result.dequantized_v
    assert dequant_calls == 2
    assert dq_k.shape == shape and dq_k.dtype == np.float32
    assert dq_v.shape == shape and dq_v.dtype == np.float32
    # Untouched tail slots remain exact zero.
    np.testing.assert_array_equal(dq_k[:, :, 32:, :], 0.0)
    np.testing.assert_array_equal(dq_v[:, :, 32:, :], 0.0)


# -- no-Torch core path ---------------------------------------------------


def test_kv_cache_core_path_does_not_import_torch():
    script = r"""
import json, sys
import numpy as np

class TorchBlocker:
    FORBIDDEN = ("torch", "torchvision", "functorch")
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.FORBIDDEN:
            raise ImportError(f"torch is blocked for this test (tried {name!r})")
        return None

sys.meta_path.insert(0, TorchBlocker())
from inferref.quantization import (
    QuantizationSpec,
    quantized_append_reference,
    sdpa_gqa_quant_kv_reference,
)
from inferref.tensor import codec

def tensor(data, dtype="float32"):
    array = np.asarray(data, dtype=dtype)
    return codec.decode(codec.encode(
        dtype=dtype, shape=array.shape,
        stride=codec.contiguous_stride(array.shape), payload=array.tobytes()))

shape = (1, 1, 2, 2)
spec = QuantizationSpec(logical_shape=shape, scale_value_id=1)
cache = tensor(np.zeros(shape, dtype=np.int8), "int8")
values = {1: tensor(np.array(0.5, dtype=np.float32))}
result = quantized_append_reference(
    cache, cache,
    np.ones((1, 1, 1, 2), dtype=np.float32),
    np.ones((1, 1, 1, 2), dtype=np.float32),
    tensor(np.array(0, dtype=np.int32), "int32"),
    spec, spec, values=values)
assert result.cache_k_out.shape == shape
out = sdpa_gqa_quant_kv_reference(
    np.ones((1, 2, 1, 2), dtype=np.float32), cache, cache,
    spec, spec, values=values)
assert out.shape == (1, 2, 1, 2)
assert "torch" not in sys.modules
print("kv-cache-without-torch: ok")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "kv-cache-without-torch: ok" in result.stdout
