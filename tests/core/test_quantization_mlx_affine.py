"""MLX affine quantization ABI, reference math, helpers, and contracts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from inferref.contracts import (
    contract_boundary_issues,
    contract_input_issues,
    contract_requirements,
    get_contract,
)
from inferref.contracts.schema import FEATURE_VOCABULARY
from inferref.quantization import (
    QuantizationError,
    QuantizationSpec,
    dequantize,
    dequantize_affine,
    dequantize_mlx_affine,
    mlx_affine_linear_w2a16,
    mlx_affine_linear_w2a16_bf16,
    mlx_affine_linear_w3a16,
    mlx_affine_linear_w3a16_bf16,
    mlx_affine_linear_w4a16,
    mlx_affine_linear_w4a16_bf16,
    mlx_affine_linear_w5a16,
    mlx_affine_linear_w5a16_bf16,
    mlx_affine_linear_w6a16,
    mlx_affine_linear_w6a16_bf16,
    mlx_affine_linear_w8a16,
    mlx_affine_linear_w8a16_bf16,
    quantize_affine,
)
from inferref.quantization.artifacts import (
    QUANTIZATION_FEATURES,
    feature,
    validate_registry,
)
from inferref.quantization.reference import validate_parameters
from inferref.quantization.spec import MLX_AFFINE_BITS, MLX_AFFINE_SCHEMES
from inferref.tensor import codec
from inferref.tensor.dtype_numpy import (
    bfloat16_bytes_to_float32,
    float32_to_bfloat16_bytes,
)

SCHEMES = tuple(MLX_AFFINE_SCHEMES.items())
PARAMETER_DTYPES = ("float32", "float16", "bfloat16")


def _codes_tensor(codes: np.ndarray, dtype: str):
    array = np.asarray(codes, dtype=np.uint8)
    if dtype in ("uint2", "uint4"):
        payload = codec.pack_subbyte(array, dtype)
    else:
        payload = array.tobytes()
    return codec.decode(
        codec.encode(
            dtype=dtype,
            shape=array.shape,
            stride=codec.contiguous_stride(array.shape),
            payload=payload,
        )
    )


def _parameter_tensor(values: np.ndarray, dtype: str, shape: tuple[int, ...]):
    array = np.asarray(values, dtype=np.float32).reshape(shape)
    if dtype == "bfloat16":
        carrier = float32_to_bfloat16_bytes(array)
    elif dtype == "float16":
        carrier = array.astype(np.float16)
    else:
        carrier = array.astype(np.float32)
    return codec.decode(
        codec.encode(
            dtype=dtype,
            shape=shape,
            stride=codec.contiguous_stride(shape),
            payload=carrier.tobytes(),
        )
    )


def _decode_parameter(view, dtype: str) -> np.ndarray:
    if dtype == "bfloat16":
        return bfloat16_bytes_to_float32(view.data)
    return view.data.astype(np.float32)


def _spec(
    scheme: str = "mlx-affine-uint4/v1",
    shape: tuple[int, ...] = (2, 64),
    *,
    group_size: int = 32,
    axis: int = 1,
    scale_id: int = 10,
    bias_id: int = 13,
) -> QuantizationSpec:
    return QuantizationSpec(
        logical_shape=shape,
        scale_value_id=scale_id,
        bias_value_id=bias_id,
        scheme=scheme,
        storage_dtype=MLX_AFFINE_SCHEMES[scheme],
        granularity="per_group",
        axis=axis,
        group_size=group_size,
    )


def _mlx_values(spec: QuantizationSpec, scale_dtype: str, bias_dtype: str):
    shape = spec.parameter_shape
    scale = _parameter_tensor(
        np.asarray([0.5, -0.25, 1.5, 0.125], dtype=np.float32)[: int(np.prod(shape))],
        scale_dtype,
        shape,
    )
    bias = _parameter_tensor(
        np.asarray([-1.0, 0.75, 0.25, -0.5], dtype=np.float32)[: int(np.prod(shape))],
        bias_dtype,
        shape,
    )
    return scale, bias


def _codes(scheme: str, shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape))
    if scheme == "mlx-affine-uint4/v1":
        return ((np.arange(count) * 5 + 2) % 16).astype(np.uint8).reshape(shape)
    if scheme == "mlx-affine-uint8/v1":
        return ((np.arange(count) * 29 + 7) % 256).astype(np.uint8).reshape(shape)
    max_code = (1 << MLX_AFFINE_BITS[scheme]) - 1
    return (
        ((np.arange(count) * 3 + 1) % (max_code + 1))
        .astype(np.uint8)
        .reshape(shape)
    )


def test_mlx_descriptor_roundtrip_dependencies_and_parameter_shape() -> None:
    for scheme, storage in SCHEMES:
        for group_size in (32, 64, 128):
            spec = _spec(scheme, (3, group_size * 2), group_size=group_size)
            assert spec.storage_dtype == storage
            assert spec.parameter_shape == (3, 2)
            assert spec.dependencies == (10, 13)
            assert spec.code_range == (0, (1 << MLX_AFFINE_BITS[scheme]) - 1)
            document = spec.to_dict()
            assert document["bias_value_id"] == 13
            assert document["zero_point_value_id"] is None
            assert QuantizationSpec.from_dict(
                json.loads(json.dumps(document))
            ) == spec
        axis_zero = _spec(scheme, (64, 3), group_size=32, axis=0)
        assert axis_zero.parameter_shape == (2, 3)
        assert axis_zero.dependencies == (10, 13)


def test_non_mlx_descriptor_bytes_unchanged_and_rejects_bias_value_id() -> None:
    spec = QuantizationSpec(
        logical_shape=(2, 5),
        scale_value_id=10,
        zero_point_value_id=11,
        granularity="per_group",
        axis=1,
        group_size=2,
    )
    document = spec.to_dict()
    assert "bias_value_id" not in document
    assert list(document) == [
        "format",
        "format_version",
        "scheme",
        "storage_dtype",
        "logical_shape",
        "scale_value_id",
        "zero_point_value_id",
        "granularity",
        "axis",
        "group_size",
        "compute_dtype",
        "rounding",
        "saturation",
    ]
    assert json.dumps(document) == (
        '{"format": "inferref-quantization", "format_version": "1.0", '
        '"scheme": "affine-int8/v1", "storage_dtype": "int8", '
        '"logical_shape": [2, 5], "scale_value_id": 10, '
        '"zero_point_value_id": 11, "granularity": "per_group", "axis": 1, '
        '"group_size": 2, "compute_dtype": "float32", '
        '"rounding": "nearest_even", "saturation": "clamp"}'
    )
    for bias in (None, 0, 13):
        with pytest.raises(QuantizationError):
            QuantizationSpec.from_dict({**document, "bias_value_id": bias})
    for scheme, storage, extra in (
        ("affine-int8/v1", "int8", {}),
        ("affine-uint4/v1", "uint4", {}),
        ("nf4/v1", "uint4", {"codebook_value_id": 12, "codebook": "bitsandbytes-nf4/v1",
                             "granularity": "per_block", "group_size": 4,
                             "rounding": "none", "saturation": "none", "axis": None}),
        ("lut-q2/v1", "uint2", {"codebook_value_id": 12, "codebook": "custom/v1",
                                "granularity": "per_group", "group_size": 4,
                                "rounding": "none", "saturation": "none", "axis": None}),
        ("scaled-fp8-e4m3fn/v1", "float8_e4m3fn", {}),
    ):
        kwargs = {
            "logical_shape": (2, 4),
            "scale_value_id": 10,
            "scheme": scheme,
            "storage_dtype": storage,
            **extra,
        }
        with pytest.raises(QuantizationError):
            QuantizationSpec(**kwargs, bias_value_id=13)


@pytest.mark.parametrize(
    "overrides",
    [
        {"storage_dtype": "uint8"},
        {"scheme": "mlx-affine-uint7/v1", "storage_dtype": "uint8"},
        {"scheme": "mlx-affine-uint3/v1", "storage_dtype": "uint4"},
        {"scheme": "mlx-affine-uint2/v1", "storage_dtype": "uint8"},
        {"compute_dtype": "float16"},
        {"rounding": "none"},
        {"saturation": "none"},
        {"granularity": "per_tensor", "axis": None, "group_size": None},
        {"granularity": "per_axis", "group_size": None},
        {"axis": None},
        {"axis": -1},
        {"axis": 2},
        {"axis": True},
        {"axis": 1.0},
        {"group_size": None},
        {"group_size": 16},
        {"group_size": 31},
        {"group_size": 33},
        {"group_size": 256},
        {"group_size": True},
        {"group_size": 64.0},
        {"logical_shape": [2, 64]},
        {"logical_shape": (-1, 64)},
        {"logical_shape": (2, 0)},
        {"logical_shape": (2, 33)},
        {"logical_shape": (2, 96), "group_size": 64},
        {"logical_shape": (0, 32), "axis": 0},
        {"scale_value_id": -1},
        {"scale_value_id": True},
        {"scale_value_id": 1.0},
        {"bias_value_id": None},
        {"bias_value_id": -1},
        {"bias_value_id": True},
        {"bias_value_id": 1.0},
        {"bias_value_id": 10},
        {"zero_point_value_id": 11},
        {"codebook_value_id": 12},
        {"codebook": "custom/v1"},
        {"block_shape": (1, 2)},
    ],
)
def test_mlx_descriptor_rejects_invalid_fields(overrides: dict) -> None:
    kwargs = {
        "logical_shape": (2, 64),
        "scale_value_id": 10,
        "bias_value_id": 13,
        "scheme": "mlx-affine-uint4/v1",
        "storage_dtype": "uint4",
        "granularity": "per_group",
        "axis": 1,
        "group_size": 32,
        **overrides,
    }
    with pytest.raises(QuantizationError):
        QuantizationSpec(**kwargs)


def test_mlx_descriptor_from_dict_requires_bias_and_rejects_unknown_fields() -> None:
    spec = _spec()
    document = spec.to_dict()
    missing = dict(document)
    missing.pop("bias_value_id")
    with pytest.raises(QuantizationError, match=r"missing=\['bias_value_id'\]"):
        QuantizationSpec.from_dict(missing)
    with pytest.raises(QuantizationError):
        QuantizationSpec.from_dict({**document, "bias_value_id": None})
    with pytest.raises(QuantizationError, match="unknown=\\['extra'\\]"):
        QuantizationSpec.from_dict({**document, "extra": 1})
    with pytest.raises(QuantizationError, match="block_shape"):
        QuantizationSpec.from_dict({**document, "block_shape": [1, 2]})


@pytest.mark.parametrize("scheme,storage", SCHEMES)
def test_dequantize_mlx_affine_matches_float32_math_for_parameter_dtypes(
    scheme: str, storage: str
) -> None:
    spec = _spec(scheme)
    codes = _codes(scheme, spec.logical_shape)
    codes_view = _codes_tensor(codes, storage)
    for scale_dtype in PARAMETER_DTYPES:
        for bias_dtype in PARAMETER_DTYPES:
            scale, bias = _mlx_values(spec, scale_dtype, bias_dtype)
            values = {10: scale, 13: bias}
            result = dequantize_mlx_affine(codes_view, spec, values=values)
            routed = dequantize(codes_view, spec, values=values)
            assert result.dtype == np.float32
            np.testing.assert_array_equal(result, routed)
            scale32 = _decode_parameter(scale, scale_dtype)
            bias32 = _decode_parameter(bias, bias_dtype)
            expected = (
                codes.astype(np.float32).reshape(2, 2, 32)
                * scale32[:, :, None]
                + bias32[:, :, None]
            ).reshape(spec.logical_shape)
            np.testing.assert_array_equal(result, expected)
            expanded_scale, expanded_bias = validate_parameters(spec, values)
            assert expanded_scale.shape == spec.logical_shape
            assert expanded_bias.shape == spec.logical_shape


@pytest.mark.parametrize("scheme,storage", SCHEMES)
def test_dequantize_mlx_affine_rejects_bad_parameters_and_codes(
    scheme: str, storage: str
) -> None:
    spec = _spec(scheme)
    codes_view = _codes_tensor(_codes(scheme, spec.logical_shape), storage)
    scale = _parameter_tensor(np.asarray([0.5, 0.25, 1.5, 0.125], np.float32), "float32", (2, 2))
    bias = _parameter_tensor(np.asarray([-1.0, 0.5, 0.25, -0.5], np.float32), "float32", (2, 2))
    values = {10: scale, 13: bias}

    with pytest.raises(QuantizationError, match="missing scale value ID 10"):
        dequantize(codes_view, spec, values={13: bias})
    with pytest.raises(QuantizationError, match="missing bias value ID 13"):
        dequantize(codes_view, spec, values={10: scale})
    with pytest.raises(QuantizationError, match="missing bias value ID 13"):
        validate_parameters(spec, {10: scale})
    wrong_dtype = _codes_tensor(np.ones((2, 2), dtype=np.uint8), "uint8")
    with pytest.raises(QuantizationError, match="float32, float16 or bfloat16"):
        dequantize(codes_view, spec, values={10: wrong_dtype, 13: bias})
    wrong_shape = _parameter_tensor(np.ones((4,), np.float32), "float32", (4,))
    with pytest.raises(QuantizationError, match="shape"):
        dequantize(codes_view, spec, values={10: wrong_shape, 13: bias})
    nan_scale = _parameter_tensor(np.full((2, 2), np.nan, np.float32), "float32", (2, 2))
    with pytest.raises(QuantizationError, match="finite"):
        dequantize(codes_view, spec, values={10: nan_scale, 13: bias})
    inf_bias = _parameter_tensor(np.full((2, 2), np.inf, np.float32), "float32", (2, 2))
    with pytest.raises(QuantizationError, match="finite"):
        dequantize(codes_view, spec, values={10: scale, 13: inf_bias})
    bf16_nan = codec.decode(
        codec.encode(
            dtype="bfloat16",
            shape=(2, 2),
            stride=codec.contiguous_stride((2, 2)),
            payload=np.full((2, 2), 0x7FC0, dtype="<u2").tobytes(),
        )
    )
    with pytest.raises(QuantizationError, match="finite"):
        dequantize(codes_view, spec, values={10: bf16_nan, 13: bias})

    overflow_scale = _parameter_tensor(
        np.asarray([np.finfo(np.float32).max, 0.0, 0.0, 0.0], np.float32),
        "float32",
        (2, 2),
    )
    overflow_bias = _parameter_tensor(np.zeros((2, 2), np.float32), "float32", (2, 2))
    overflow_codes = np.zeros(spec.logical_shape, dtype=np.uint8)
    overflow_codes[0, 0] = 2
    with pytest.raises(QuantizationError, match="overflow in float32"):
        dequantize(
            _codes_tensor(overflow_codes, storage),
            spec,
            values={10: overflow_scale, 13: overflow_bias},
        )

    with pytest.raises(QuantizationError, match="MLX affine"):
        dequantize_mlx_affine(
            _codes_tensor(_codes(scheme, spec.logical_shape), storage),
            QuantizationSpec(logical_shape=(2, 64), scale_value_id=10),
            values=values,
        )
    with pytest.raises(QuantizationError, match="not defined for MLX affine"):
        quantize_affine(np.zeros(spec.logical_shape, np.float32), spec, values=values)
    with pytest.raises(QuantizationError, match="dequantize_mlx_affine"):
        dequantize_affine(codes_view, spec, values=values)


@pytest.mark.parametrize(
    ("scheme", "storage", "bad_code"),
    [
        ("mlx-affine-uint3/v1", "uint8", 8),
        ("mlx-affine-uint5/v1", "uint8", 32),
        ("mlx-affine-uint6/v1", "uint8", 64),
    ],
)
def test_dequantize_mlx_affine_rejects_codes_above_scheme_max(
    scheme: str, storage: str, bad_code: int
) -> None:
    spec = _spec(scheme)
    codes = np.zeros(spec.logical_shape, dtype=np.uint8)
    codes[0, 0] = bad_code
    codes_view = _codes_tensor(codes, storage)
    scale, bias = _mlx_values(spec, "float32", "float32")
    values = {10: scale, 13: bias}
    with pytest.raises(QuantizationError, match="outside storage range"):
        dequantize_mlx_affine(codes_view, spec, values=values)
    with pytest.raises(QuantizationError, match="outside storage range"):
        dequantize(codes_view, spec, values=values)
    accepted = np.full(spec.logical_shape, bad_code - 1, dtype=np.uint8)
    result = dequantize_mlx_affine(
        _codes_tensor(accepted, storage), spec, values=values
    )
    assert result.dtype == np.float32


@pytest.mark.parametrize(
    ("scheme", "storage", "helper", "bf16_helper", "dtype"),
    [
        ("mlx-affine-uint2/v1", "uint2", mlx_affine_linear_w2a16,
         mlx_affine_linear_w2a16_bf16, "float16"),
        ("mlx-affine-uint3/v1", "uint8", mlx_affine_linear_w3a16,
         mlx_affine_linear_w3a16_bf16, "float16"),
        ("mlx-affine-uint4/v1", "uint4", mlx_affine_linear_w4a16,
         mlx_affine_linear_w4a16_bf16, "float16"),
        ("mlx-affine-uint5/v1", "uint8", mlx_affine_linear_w5a16,
         mlx_affine_linear_w5a16_bf16, "float16"),
        ("mlx-affine-uint6/v1", "uint8", mlx_affine_linear_w6a16,
         mlx_affine_linear_w6a16_bf16, "float16"),
        ("mlx-affine-uint8/v1", "uint8", mlx_affine_linear_w8a16,
         mlx_affine_linear_w8a16_bf16, "float16"),
    ],
)
def test_mlx_linear_helpers_match_float32_dequant_and_single_rounding(
    scheme: str, storage: str, helper, bf16_helper, dtype: str
) -> None:
    spec = _spec(scheme)
    codes = _codes(scheme, spec.logical_shape)
    weight = _codes_tensor(codes, storage)
    scale, bias = _mlx_values(spec, "float16", "bfloat16")
    values = {10: scale, 13: bias}
    weights32 = dequantize_mlx_affine(weight, spec, values=values)

    x16 = np.asarray([[0.5, -0.25, 1.0, 0.125] * 16,
                      [0.25, 0.75, -0.5, 0.5] * 16,
                      [1.0, -1.0, 0.0, 0.25] * 16], dtype=np.float16)
    expected16 = (x16.astype(np.float32) @ weights32.T).astype(np.float16)
    out16 = helper(x16, weight, spec, values=values)
    assert out16.dtype == np.float16
    np.testing.assert_array_equal(out16, expected16)

    x_bf16 = float32_to_bfloat16_bytes(
        np.asarray([[0.5, -0.25, 1.0, 0.125] * 16,
                    [0.25, 0.75, -0.5, 0.5] * 16,
                    [1.0, -1.0, 0.0, 0.25] * 16], dtype=np.float32)
    )
    expected_bf16 = float32_to_bfloat16_bytes(
        bfloat16_bytes_to_float32(x_bf16) @ weights32.T
    )
    out_bf16 = bf16_helper(x_bf16, weight, spec, values=values)
    assert out_bf16.dtype == np.uint16
    np.testing.assert_array_equal(out_bf16, expected_bf16)

    wrong_scheme = _spec(
        "mlx-affine-uint8/v1" if scheme == "mlx-affine-uint4/v1" else "mlx-affine-uint4/v1"
    )
    with pytest.raises(QuantizationError, match="requires"):
        helper(x16, weight, wrong_scheme, values=values)
    with pytest.raises(QuantizationError, match="requires"):
        bf16_helper(x_bf16, weight, wrong_scheme, values=values)
    with pytest.raises(QuantizationError, match="float16"):
        helper(x_bf16, weight, spec, values=values)
    with pytest.raises(QuantizationError, match="bfloat16"):
        bf16_helper(x16, weight, spec, values=values)

    rank_one_spec = _spec(scheme, (64,), group_size=32, axis=0)
    rank_one_codes = _codes_tensor(_codes(scheme, (64,)), storage)
    rank_one_values = {
        10: _parameter_tensor(np.asarray([0.5, 0.25], np.float32), "float32", (2,)),
        13: _parameter_tensor(np.asarray([-1.0, 0.5], np.float32), "float32", (2,)),
    }
    with pytest.raises(QuantizationError, match="rank|shape"):
        helper(x16, rank_one_codes, rank_one_spec, values=rank_one_values)


def test_mlx_bf16_linear_rejects_output_overflow() -> None:
    spec = _spec("mlx-affine-uint4/v1", (1, 64), group_size=32)
    codes = np.zeros((1, 64), dtype=np.uint8)
    codes[0, 0] = 1
    weight = _codes_tensor(codes, "uint4")
    values = {
        10: _parameter_tensor(
            np.asarray([np.finfo(np.float32).max, 0.0], np.float32), "float32", (1, 2)
        ),
        13: _parameter_tensor(np.zeros((1, 2), np.float32), "float32", (1, 2)),
    }
    x = float32_to_bfloat16_bytes(np.ones((1, 64), dtype=np.float32))
    with pytest.raises(QuantizationError, match="output overflow in bfloat16"):
        mlx_affine_linear_w4a16_bf16(x, weight, spec, values=values)

    values16 = {
        10: _parameter_tensor(np.asarray([1e5, 0.0], np.float32), "float32", (1, 2)),
        13: _parameter_tensor(np.zeros((1, 2), np.float32), "float32", (1, 2)),
    }
    x16 = np.ones((1, 64), dtype=np.float16)
    with pytest.raises(QuantizationError, match="output overflow in float16"):
        mlx_affine_linear_w4a16(x16, weight, spec, values=values16)


def _weight_record(spec: QuantizationSpec) -> dict:
    return {
        "shape": list(spec.logical_shape),
        "dtype": spec.storage_dtype,
        "stride": list(codec.contiguous_stride(spec.logical_shape)),
        "quantization": spec.to_dict(),
    }


def _tensor_record(shape: list[int], dtype: str) -> dict:
    return {
        "shape": shape,
        "dtype": dtype,
        "stride": list(codec.contiguous_stride(tuple(shape))),
    }


@pytest.mark.parametrize(
    ("contract_id", "dtype", "scheme", "storage"),
    [
        ("linear/mlx-affine-w2a16/v1", "float16", "mlx-affine-uint2/v1", "uint2"),
        ("linear/mlx-affine-w2a16-bf16/v1", "bfloat16", "mlx-affine-uint2/v1", "uint2"),
        ("linear/mlx-affine-w3a16/v1", "float16", "mlx-affine-uint3/v1", "uint8"),
        ("linear/mlx-affine-w3a16-bf16/v1", "bfloat16", "mlx-affine-uint3/v1", "uint8"),
        ("linear/mlx-affine-w4a16/v1", "float16", "mlx-affine-uint4/v1", "uint4"),
        ("linear/mlx-affine-w4a16-bf16/v1", "bfloat16", "mlx-affine-uint4/v1", "uint4"),
        ("linear/mlx-affine-w5a16/v1", "float16", "mlx-affine-uint5/v1", "uint8"),
        ("linear/mlx-affine-w5a16-bf16/v1", "bfloat16", "mlx-affine-uint5/v1", "uint8"),
        ("linear/mlx-affine-w6a16/v1", "float16", "mlx-affine-uint6/v1", "uint8"),
        ("linear/mlx-affine-w6a16-bf16/v1", "bfloat16", "mlx-affine-uint6/v1", "uint8"),
        ("linear/mlx-affine-w8a16/v1", "float16", "mlx-affine-uint8/v1", "uint8"),
        ("linear/mlx-affine-w8a16-bf16/v1", "bfloat16", "mlx-affine-uint8/v1", "uint8"),
    ],
)
def test_mlx_contracts_validate_inputs_outputs_and_requirements(
    contract_id: str, dtype: str, scheme: str, storage: str
) -> None:
    contract = get_contract(contract_id)
    assert contract is not None
    assert contract.inputs == ("x", "weight")
    assert contract.outputs == ("y",)
    assert contract.features == ("quantization/mlx-affine/v1",)

    spec = _spec(scheme)
    inputs = {"x": _tensor_record([3, 64], dtype), "weight": _weight_record(spec)}
    outputs = {"y": _tensor_record([3, 2], dtype)}
    assert contract_input_issues(contract_id, inputs) == []
    assert contract_boundary_issues(contract_id, inputs, outputs) == []
    rank_one = {
        "x": _tensor_record([64], dtype),
        "weight": _weight_record(spec),
    }
    assert contract_input_issues(contract_id, rank_one) == []
    assert contract_boundary_issues(
        contract_id, rank_one, {"y": _tensor_record([2], dtype)}
    ) == []

    wrong_scheme = _spec(
        "mlx-affine-uint8/v1" if scheme == "mlx-affine-uint4/v1" else "mlx-affine-uint4/v1"
    )
    activation_spec = QuantizationSpec(logical_shape=(3, 64), scale_value_id=9)
    cases = [
        ({"x": _tensor_record([3, 64], "float32")}, "x must be ordinary"),
        ({"x": {**_tensor_record([3, 64], dtype), "quantization": activation_spec.to_dict()}},
         "x must be ordinary"),
        ({"x": _tensor_record([], dtype)}, "x must be ordinary"),
        ({"x": _tensor_record([3, 63], dtype)},
         "x last dimension must equal weight in_features"),
        ({"weight": _weight_record(wrong_scheme)}, f"weight must use {scheme}"),
        ({"weight": _weight_record(QuantizationSpec(
            logical_shape=(2, 64), scale_value_id=10, scheme="affine-uint4/v1",
            storage_dtype="uint4"))}, f"weight must use {scheme}"),
        ({"weight": {**_weight_record(spec), "dtype": "uint4" if storage != "uint4" else "uint8"}},
         f"weight must use {scheme}"),
        ({"weight": {**_weight_record(spec), "shape": [4, 32]}},
         "weight shape must equal its quantization logical_shape"),
        ({"weight": {**_weight_record(spec), "quantization": {
            **spec.to_dict(), "group_size": 16}}}, "group_size"),
    ]
    for overrides, message in cases:
        issues = contract_input_issues(contract_id, {**inputs, **overrides})
        assert any(message in issue for issue in issues), (overrides, issues)

    for y, message in (
        (_tensor_record([3, 2], "float32"), "y must be ordinary"),
        ({**_tensor_record([3, 2], dtype), "quantization": activation_spec.to_dict()},
         "y must be ordinary"),
        (_tensor_record([3, 3], dtype), "y shape must equal"),
        (_tensor_record([3], dtype), "y shape must equal"),
    ):
        issues = contract_boundary_issues(contract_id, inputs, {"y": y})
        assert any(message in issue for issue in issues), (y, issues)

    manifest = {
        "inputs": [
            {"name": "x", **inputs["x"]},
            {"name": "weight", **inputs["weight"]},
        ],
        "outputs": [{"name": "y", **outputs["y"]}],
        "quantization_parameters": [
            {"value_id": 10, "dtype": "float16", "shape": list(spec.parameter_shape), "stride": []},
            {"value_id": 13, "dtype": "bfloat16", "shape": list(spec.parameter_shape), "stride": []},
        ],
        "nodes": [],
    }
    requirements = contract_requirements(manifest, contract_id)
    assert requirements["features"] == [
        f"quantization/{scheme}/per_group",
        "quantization/mlx-affine/v1",
    ]
    assert dtype in requirements["dtypes"]
    assert storage in requirements["dtypes"]
    assert "float16" in requirements["dtypes"]
    assert "bfloat16" in requirements["dtypes"]


def test_mlx_weight_is_rejected_by_legacy_affine_w4a16_contract() -> None:
    spec = _spec("mlx-affine-uint4/v1")
    issues = contract_input_issues(
        "linear/affine-w4a16/v1",
        {
            "x": _tensor_record([2, 64], "float16"),
            "weight": _weight_record(spec),
        },
    )
    assert any("weight must be affine INT4/UINT4" in issue for issue in issues)


def test_mlx_feature_tokens_and_registry_validation() -> None:
    tokens = (
        "quantization/mlx-affine/v1",
        "quantization/mlx-affine-uint2/v1/per_group",
        "quantization/mlx-affine-uint3/v1/per_group",
        "quantization/mlx-affine-uint4/v1/per_group",
        "quantization/mlx-affine-uint5/v1/per_group",
        "quantization/mlx-affine-uint6/v1/per_group",
        "quantization/mlx-affine-uint8/v1/per_group",
    )
    for token in tokens:
        assert token in QUANTIZATION_FEATURES
        assert token in FEATURE_VOCABULARY
    for scheme, storage in SCHEMES:
        spec = _spec(scheme)
        assert feature(spec) == f"quantization/{scheme}/per_group"
        records = [
            {"id": 1, "dtype": storage, "shape": [2, 64], "quantization": spec.to_dict()},
            {"id": 10, "dtype": "float16", "shape": [2, 2]},
            {"id": 13, "dtype": "bfloat16", "shape": [2, 2]},
        ]
        closure = validate_registry(records)
        assert closure.quantized_ids == (1,)
        assert closure.parameter_ids == (10, 13)
        for bad_parameter in (
            {"id": 10, "dtype": "int8", "shape": [2, 2]},
            {"id": 10, "dtype": "float16", "shape": [2, 4]},
            {"id": 13, "dtype": "uint8", "shape": [2, 2]},
        ):
            parameter_id = bad_parameter["id"]
            mutated = [
                bad_parameter if record["id"] == parameter_id else record
                for record in records
            ]
            with pytest.raises(QuantizationError):
                validate_registry(mutated)


def test_mlx_reference_aliases_match_original_helpers() -> None:
    from inferref import quantization
    from inferref.quantization import reference

    pairs = (
        ("linear_mlx_affine_w2a16_reference", "mlx_affine_linear_w2a16"),
        (
            "linear_mlx_affine_w2a16_bf16_reference",
            "mlx_affine_linear_w2a16_bf16",
        ),
        ("linear_mlx_affine_w3a16_reference", "mlx_affine_linear_w3a16"),
        (
            "linear_mlx_affine_w3a16_bf16_reference",
            "mlx_affine_linear_w3a16_bf16",
        ),
        ("linear_mlx_affine_w4a16_reference", "mlx_affine_linear_w4a16"),
        (
            "linear_mlx_affine_w4a16_bf16_reference",
            "mlx_affine_linear_w4a16_bf16",
        ),
        ("linear_mlx_affine_w5a16_reference", "mlx_affine_linear_w5a16"),
        (
            "linear_mlx_affine_w5a16_bf16_reference",
            "mlx_affine_linear_w5a16_bf16",
        ),
        ("linear_mlx_affine_w6a16_reference", "mlx_affine_linear_w6a16"),
        (
            "linear_mlx_affine_w6a16_bf16_reference",
            "mlx_affine_linear_w6a16_bf16",
        ),
        ("linear_mlx_affine_w8a16_reference", "mlx_affine_linear_w8a16"),
        (
            "linear_mlx_affine_w8a16_bf16_reference",
            "mlx_affine_linear_w8a16_bf16",
        ),
    )
    for alias, original in pairs:
        assert alias in quantization.__all__
        assert getattr(reference, alias) is getattr(reference, original)
        assert getattr(quantization, alias) is getattr(reference, original)
        assert getattr(quantization, alias) is getattr(quantization, original)


def test_mlx_helpers_lazy_exports_keep_quantization_import_stdlib_only() -> None:
    code = '''
import sys
import inferref.quantization as quantization
assert 'numpy' not in sys.modules
assert 'torch' not in sys.modules
names = (
    'dequantize_mlx_affine',
    'mlx_affine_linear_w2a16',
    'mlx_affine_linear_w2a16_bf16',
    'mlx_affine_linear_w3a16',
    'mlx_affine_linear_w3a16_bf16',
    'mlx_affine_linear_w4a16',
    'mlx_affine_linear_w4a16_bf16',
    'mlx_affine_linear_w5a16',
    'mlx_affine_linear_w5a16_bf16',
    'mlx_affine_linear_w6a16',
    'mlx_affine_linear_w6a16_bf16',
    'mlx_affine_linear_w8a16',
    'mlx_affine_linear_w8a16_bf16',
)
for name in names:
    assert name in quantization.__all__
    assert getattr(quantization, name).__name__ == name
assert 'numpy' in sys.modules
assert 'torch' not in sys.modules
'''
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(root)}
    subprocess.run([sys.executable, "-c", code], check=True, cwd=root, env=env)
