"""MoE ``QuantizedSwitchLinear`` reference, contracts, and affine frontend capture."""

from __future__ import annotations

import numpy as np
import pytest

import inferref.quantization.reference as reference_module
from inferref.contracts import (
    contract_boundary_issues,
    contract_input_issues,
    contract_requirements,
    get_contract,
)
from inferref.contracts.schema import FEATURE_VOCABULARY
from inferref.frontend.mlx.hierarchical import (
    HierarchicalTraceError,
    compile_mlx_step_trace,
)
from inferref.ir.validate import validate_package
from inferref.quantization.reference import (
    dequantize,
    switch_linear_mlx_reference,
)
from inferref.quantization.spec import (
    MLX_AFFINE_SCHEMES,
    MLX_MICROSCALING_GROUP_SIZE,
    MLX_MICROSCALING_SCHEMES,
    QuantizationError,
    QuantizationSpec,
)
from inferref.tensor import codec
from inferref.tensor.dtype_numpy import (
    bfloat16_bytes_to_float32,
    float32_to_bfloat16_bytes,
)

MICROSCALING_FEATURE = "quantization/mlx-microscaling/v1"
MOE_FEATURE = "moe/mlx-switch-linear/v1"
AFFINE_FEATURE = "quantization/mlx-affine/v1"
FP8_FINITE_CODES = np.asarray(
    [0x00, 0x38, 0xB8, 0x30, 0x40, 0x7E, 0xFE, 0x80, 0x01, 0x08, 0xC0, 0x34, 0x7D, 0xFD],
    dtype=np.uint8,
)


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


def _raw_tensor(values, dtype: str, shape: tuple[int, ...]):
    if dtype in ("uint8", "float8_e4m3fn"):
        array = np.asarray(values, dtype=np.uint8).reshape(shape)
    elif dtype == "float16":
        array = np.asarray(values, dtype=np.float16).reshape(shape)
    else:
        array = np.asarray(values, dtype=np.float32).reshape(shape)
    return codec.decode(
        codec.encode(
            dtype=dtype,
            shape=shape,
            stride=codec.contiguous_stride(shape),
            payload=array.tobytes(),
        )
    )


def _affine_spec(
    shape: tuple[int, ...] = (3, 4, 64),
    *,
    bits: int = 4,
    group_size: int = 32,
    scale_id: int = 10,
    bias_id: int = 11,
    axis: int = 2,
) -> QuantizationSpec:
    scheme = f"mlx-affine-uint{bits}/v1"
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


def _micro_spec(
    scheme: str = "mlx-mxfp4/v1",
    shape: tuple[int, ...] = (3, 4, 64),
    *,
    scale_id: int = 10,
    global_id: int | None = None,
    axis: int = 2,
) -> QuantizationSpec:
    return QuantizationSpec(
        logical_shape=shape,
        scale_value_id=scale_id,
        global_scale_value_id=global_id,
        scheme=scheme,
        storage_dtype=MLX_MICROSCALING_SCHEMES[scheme],
        granularity="per_group",
        axis=axis,
        group_size=MLX_MICROSCALING_GROUP_SIZE[scheme],
    )


def _affine_codes(spec: QuantizationSpec, bits: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 1 << bits, size=spec.logical_shape).astype(np.uint8)


def _affine_values(spec: QuantizationSpec, seed: int = 1) -> dict[int, object]:
    rng = np.random.default_rng(seed)
    shape = spec.parameter_shape
    scale = rng.uniform(0.25, 1.5, size=shape).astype(np.float32)
    bias = rng.uniform(-0.5, 0.5, size=shape).astype(np.float32)
    return {
        spec.scale_value_id: _raw_tensor(scale, "float32", shape),
        spec.bias_value_id: _raw_tensor(bias, "float32", shape),
    }


def _micro_codes(spec: QuantizationSpec) -> np.ndarray:
    count = int(np.prod(spec.logical_shape))
    if spec.scheme == "mlx-mxfp8/v1":
        return np.resize(FP8_FINITE_CODES, count).reshape(spec.logical_shape)
    return (np.arange(count, dtype=np.uint8) % 16).reshape(spec.logical_shape)


def _micro_values(
    spec: QuantizationSpec, *, global_value: float = 3.0
) -> dict[int, object]:
    shape = spec.parameter_shape
    if spec.scheme in ("mlx-mxfp4/v1", "mlx-mxfp8/v1"):
        scale_bytes = np.resize(np.asarray([127, 126], dtype=np.uint8), shape)
        return {
            spec.scale_value_id: _raw_tensor(scale_bytes, "uint8", shape)
        }
    scale_bytes = np.resize(
        np.asarray([0x38, 0x40, 0x3C, 0xB8], dtype=np.uint8), shape
    )
    values: dict[int, object] = {
        spec.scale_value_id: _raw_tensor(scale_bytes, "float8_e4m3fn", shape)
    }
    if spec.global_scale_value_id is not None:
        values[spec.global_scale_value_id] = _raw_tensor(
            global_value, "float32", ()
        )
    return values


def _make_switch(
    spec: QuantizationSpec,
    *,
    bits: int | None = None,
    seed: int = 0,
):
    if spec.scheme in MLX_AFFINE_SCHEMES:
        assert bits is not None
        codes = _affine_codes(spec, bits, seed=seed)
        values = _affine_values(spec)
    else:
        codes = _micro_codes(spec)
        values = _micro_values(spec)
    weights = _codes_tensor(codes, spec.storage_dtype)
    return weights, values


def _naive_switch(
    inputs: np.ndarray,
    indices: np.ndarray,
    weights,
    spec: QuantizationSpec,
    values,
    *,
    bias: np.ndarray | None = None,
    output_dtype: str = "float16",
) -> np.ndarray:
    decoded = dequantize(weights, spec, values=values)
    if output_dtype == "bfloat16":
        x32 = bfloat16_bytes_to_float32(inputs)
    else:
        x32 = inputs.astype(np.float32)
    leading = tuple(
        int(dim) for dim in np.broadcast_shapes(inputs.shape[:-1], indices.shape)
    )
    out_features = decoded.shape[1]
    out = np.zeros((int(np.prod(leading)), out_features), dtype=np.float32)
    if out.size:
        x_b = np.ascontiguousarray(
            np.broadcast_to(x32, (*leading, inputs.shape[-1]))
        ).reshape(-1, inputs.shape[-1])
        idx_b = np.broadcast_to(indices.astype(np.int64), leading).reshape(-1)
        for expert in np.unique(idx_b):
            positions = np.nonzero(idx_b == expert)[0]
            result = x_b[positions] @ decoded[int(expert)].T
            if bias is not None:
                result = result + bias[int(expert)]
            out[positions] = result
    if output_dtype == "bfloat16":
        return float32_to_bfloat16_bytes(out).reshape(*leading, out_features)
    return out.astype(np.float16).reshape(*leading, out_features)


def _x_values(
    shape: tuple[int, ...], output_dtype: str, *, seed: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x32 = (rng.normal(size=shape) * 0.1).astype(np.float32)
    if output_dtype == "bfloat16":
        return float32_to_bfloat16_bytes(x32), x32
    return x32.astype(np.float16), x32


# -- reference math --------------------------------------------------------


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("output_dtype", ["float16", "bfloat16"])
def test_switch_linear_affine_matches_naive_all_widths(bits, output_dtype) -> None:
    spec = _affine_spec((3, 4, 64), bits=bits, group_size=32)
    weights, values = _make_switch(spec, bits=bits)
    inputs, _ = _x_values((2, 3, 64), output_dtype)
    indices = np.asarray([[0, 2, 1], [1, 0, 2]], dtype=np.int32)
    bias = np.random.default_rng(4).normal(size=(3, 4)).astype(np.float32)
    out = switch_linear_mlx_reference(
        inputs,
        indices,
        weights,
        spec,
        values=values,
        bias=bias,
        output_dtype=output_dtype,
    )
    expected = _naive_switch(
        inputs,
        indices,
        weights,
        spec,
        values,
        bias=bias,
        output_dtype=output_dtype,
    )
    assert out.shape == (2, 3, 4)
    assert out.dtype == np.dtype("uint16" if output_dtype == "bfloat16" else "float16")
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize(
    ("scheme", "global_id"),
    [
        ("mlx-mxfp4/v1", None),
        ("mlx-mxfp8/v1", None),
        ("mlx-nvfp4/v1", None),
        ("mlx-nvfp4/v1", 13),
    ],
)
@pytest.mark.parametrize("output_dtype", ["float16", "bfloat16"])
def test_switch_linear_microscaling_matches_naive(
    scheme, global_id, output_dtype
) -> None:
    spec = _micro_spec(scheme, (3, 4, 64), global_id=global_id)
    weights, values = _make_switch(spec)
    inputs, _ = _x_values((2, 3, 64), output_dtype, seed=5)
    indices = np.asarray([[2, 0, 1], [1, 2, 0]], dtype=np.int64)
    bias = np.random.default_rng(6).normal(size=(3, 4)).astype(np.float32)
    out = switch_linear_mlx_reference(
        inputs,
        indices,
        weights,
        spec,
        values=values,
        bias=bias,
        output_dtype=output_dtype,
    )
    expected = _naive_switch(
        inputs,
        indices,
        weights,
        spec,
        values,
        bias=bias,
        output_dtype=output_dtype,
    )
    assert out.shape == (2, 3, 4)
    assert out.dtype == np.dtype("uint16" if output_dtype == "bfloat16" else "float16")
    np.testing.assert_array_equal(out, expected)


def test_switch_linear_bias_is_optional_and_broadcast_shapes_match_naive() -> None:
    spec = _affine_spec((3, 4, 64), bits=4, group_size=32)
    weights, values = _make_switch(spec, bits=4)
    bias = np.random.default_rng(7).normal(size=(3, 4)).astype(np.float32)
    cases = [
        ((2, 3, 64), (2, 3), "int32"),
        ((2, 1, 64), (1, 3), "int64"),
        ((2, 3, 64), (3,), "uint32"),
        ((3, 64), (), "int32"),
        ((2, 1, 64), (2, 1), "uint32"),
    ]
    for x_shape, index_shape, dtype in cases:
        inputs, _ = _x_values(x_shape, "float16", seed=8)
        indices = np.zeros(index_shape, dtype=dtype)
        if indices.size:
            indices[...] = 1
        for bias_value in (None, bias):
            out = switch_linear_mlx_reference(
                inputs,
                indices,
                weights,
                spec,
                values=values,
                bias=bias_value,
            )
            expected = _naive_switch(
                inputs,
                indices,
                weights,
                spec,
                values,
                bias=bias_value,
            )
            assert out.shape == expected.shape
            np.testing.assert_array_equal(out, expected)


def test_switch_linear_dequantizes_only_active_affine_experts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _affine_spec((5, 4, 64), bits=4, group_size=32)
    weights = _codes_tensor(_affine_codes(spec, 4, seed=9), spec.storage_dtype)
    shape = spec.parameter_shape
    scale = np.empty(shape, dtype=np.float32)
    for expert in range(shape[0]):
        scale[expert] = np.float32(expert + 1)
    bias = np.zeros(shape, dtype=np.float32)
    values = {
        spec.scale_value_id: _raw_tensor(scale, "float32", shape),
        spec.bias_value_id: _raw_tensor(bias, "float32", shape),
    }
    inputs, _ = _x_values((2, 3, 64), "float16", seed=10)
    indices = np.asarray([[1, 3, 1], [3, 1, 3]], dtype=np.int32)
    expected = _naive_switch(inputs, indices, weights, spec, values)

    calls: list[tuple[object, QuantizationSpec, dict[int, object]]] = []
    original = reference_module.dequantize

    def spy(codes, call_spec, *, values):
        calls.append((codes, call_spec, dict(values)))
        return original(codes, call_spec, values=values)

    monkeypatch.setattr(reference_module, "dequantize", spy)
    out = switch_linear_mlx_reference(inputs, indices, weights, spec, values=values)
    assert len(calls) == 2
    seen_experts = {
        float(call_values[spec.scale_value_id].data.flat[0])
        for _, _, call_values in calls
    }
    assert seen_experts == {2.0, 4.0}
    for codes, call_spec, call_values in calls:
        assert codes.shape == (4, 64)
        assert call_spec.logical_shape == (4, 64)
        assert call_spec.axis == 1
        assert call_spec.scheme == spec.scheme
        assert call_spec.storage_dtype == spec.storage_dtype
        assert call_spec.group_size == spec.group_size
        assert call_spec.scale_value_id == spec.scale_value_id
        assert call_spec.bias_value_id == spec.bias_value_id
        assert call_values[spec.scale_value_id].shape == (4, 2)
    np.testing.assert_array_equal(out, expected)


def test_switch_linear_dequantizes_only_active_microscaling_experts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _micro_spec("mlx-nvfp4/v1", (5, 4, 64), global_id=13)
    weights = _codes_tensor(_micro_codes(spec), spec.storage_dtype)
    shape = spec.parameter_shape
    scale_bytes = np.empty(shape, dtype=np.uint8)
    for expert in range(shape[0]):
        scale_bytes[expert] = 0x38 + expert
    values = {
        spec.scale_value_id: _raw_tensor(scale_bytes, "float8_e4m3fn", shape),
        spec.global_scale_value_id: _raw_tensor(2.0, "float32", ()),
    }
    inputs, _ = _x_values((2, 3, 64), "bfloat16", seed=11)
    indices = np.asarray([[0, 4, 0], [4, 0, 4]], dtype=np.uint32)
    expected = _naive_switch(
        inputs, indices, weights, spec, values, output_dtype="bfloat16"
    )

    calls: list[tuple[object, QuantizationSpec, dict[int, object]]] = []
    original = reference_module.dequantize

    def spy(codes, call_spec, *, values):
        calls.append((codes, call_spec, dict(values)))
        return original(codes, call_spec, values=values)

    monkeypatch.setattr(reference_module, "dequantize", spy)
    out = switch_linear_mlx_reference(
        inputs, indices, weights, spec, values=values, output_dtype="bfloat16"
    )
    assert len(calls) == 2
    for _, call_spec, call_values in calls:
        assert call_spec.logical_shape == (4, 64)
        assert call_spec.axis == 1
        assert call_spec.scheme == "mlx-nvfp4/v1"
        assert call_spec.global_scale_value_id == 13
        assert call_values[spec.scale_value_id].shape == (4, 4)
        assert call_values[spec.global_scale_value_id].shape == ()
    np.testing.assert_array_equal(out, expected)


def test_switch_linear_empty_and_zero_positions_do_not_dequantize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _affine_spec((3, 4, 64), bits=4, group_size=32)
    weights, values = _make_switch(spec, bits=4)
    calls: list[object] = []
    original = reference_module.dequantize

    def spy(codes, call_spec, *, values):
        calls.append(codes)
        return original(codes, call_spec, values=values)

    monkeypatch.setattr(reference_module, "dequantize", spy)
    for output_dtype in ("float16", "bfloat16"):
        expected_dtype = np.dtype("uint16" if output_dtype == "bfloat16" else "float16")
        for x_shape, index_shape, expected_shape in (
            ((0, 64), (0,), (0, 4)),
            ((2, 0, 64), (2, 0), (2, 0, 4)),
            ((0, 64), (), (0, 4)),
        ):
            inputs = np.zeros(x_shape, dtype=expected_dtype)
            indices = np.zeros(index_shape, dtype=np.int32)
            out = switch_linear_mlx_reference(
                inputs,
                indices,
                weights,
                spec,
                values=values,
                output_dtype=output_dtype,
            )
            assert out.shape == expected_shape
            assert out.dtype == expected_dtype
            assert out.size == 0
    assert calls == []


def test_switch_linear_rejects_invalid_indices() -> None:
    spec = _affine_spec((3, 4, 64), bits=4, group_size=32)
    weights, values = _make_switch(spec, bits=4)
    inputs = np.zeros((2, 3, 64), dtype=np.float16)
    bad_indices = [
        np.asarray([[-1, 0, 1], [0, 1, 2]], dtype=np.int32),
        np.asarray([[-1, 0, 1], [0, 1, 2]], dtype=np.int64),
        np.asarray([[0, 1, 3], [0, 1, 2]], dtype=np.int32),
        np.asarray([[0, 1, 3], [0, 1, 2]], dtype=np.uint32),
        np.zeros((2, 3), dtype=np.float32),
        np.zeros((2, 3), dtype=np.bool_),
        np.zeros((2, 3), dtype=np.int8),
        np.zeros((2, 3), dtype=np.int16),
        np.zeros((2, 3), dtype=np.uint8),
        np.zeros((2, 3), dtype=np.uint16),
        np.zeros((2, 3), dtype=np.uint64),
        [[0, 1, 2], [0, 1, 2]],
        np.zeros((2, 4), dtype=np.int32),
        np.zeros((2, 3, 4), dtype=np.int32),
    ]
    for indices in bad_indices:
        with pytest.raises(QuantizationError):
            switch_linear_mlx_reference(
                inputs, indices, weights, spec, values=values
            )


def test_switch_linear_rejects_invalid_bias_inputs_and_output_dtype() -> None:
    spec = _affine_spec((3, 4, 64), bits=4, group_size=32)
    weights, values = _make_switch(spec, bits=4)
    inputs = np.zeros((2, 3, 64), dtype=np.float16)
    indices = np.zeros((2, 3), dtype=np.int32)
    bad_biases = [
        np.zeros((3, 4), dtype=np.float16),
        np.zeros((3, 4), dtype=np.float64),
        np.zeros((4,), dtype=np.float32),
        np.zeros((4, 4), dtype=np.float32),
        np.zeros((3, 4, 1), dtype=np.float32),
        np.full((3, 4), np.nan, dtype=np.float32),
        np.full((3, 4), np.inf, dtype=np.float32),
        [[0.0] * 4] * 3,
    ]
    for bias in bad_biases:
        with pytest.raises(QuantizationError):
            switch_linear_mlx_reference(
                inputs, indices, weights, spec, values=values, bias=bias
            )
    bad_inputs = [
        np.zeros((2, 3, 64), dtype=np.float32),
        np.zeros((2, 3, 64), dtype=np.uint16),
        np.zeros((64,), dtype=np.float16),
        np.zeros((2, 3, 63), dtype=np.float16),
        [[0.0] * 64] * 2,
    ]
    for bad_input in bad_inputs:
        with pytest.raises(QuantizationError):
            switch_linear_mlx_reference(
                bad_input, indices, weights, spec, values=values
            )
    nonfinite_inputs = np.zeros((2, 3, 64), dtype=np.float16)
    nonfinite_inputs[0, 0, 0] = np.nan
    with pytest.raises(QuantizationError):
        switch_linear_mlx_reference(
            nonfinite_inputs, indices, weights, spec, values=values
        )
    bf16_inputs = np.zeros((2, 3, 64), dtype=np.uint16)
    for output_dtype in ("float32", "int8", "", None):
        with pytest.raises(QuantizationError):
            switch_linear_mlx_reference(
                inputs,
                indices,
                weights,
                spec,
                values=values,
                output_dtype=output_dtype,
            )
    with pytest.raises(QuantizationError):
        switch_linear_mlx_reference(
            inputs,
            indices,
            weights,
            spec,
            values=values,
            output_dtype="bfloat16",
        )
    with pytest.raises(QuantizationError):
        switch_linear_mlx_reference(
            bf16_inputs,
            indices,
            weights,
            spec,
            values=values,
            output_dtype="float16",
        )


def test_switch_linear_rejects_invalid_spec_weights_and_values() -> None:
    spec = _affine_spec((3, 4, 64), bits=4, group_size=32)
    weights, values = _make_switch(spec, bits=4)
    inputs = np.zeros((2, 3, 64), dtype=np.float16)
    indices = np.zeros((2, 3), dtype=np.int32)

    with pytest.raises(QuantizationError):
        switch_linear_mlx_reference(
            inputs, indices, weights, spec.to_dict(), values=values
        )
    non_mlx_spec = QuantizationSpec(
        logical_shape=(3, 4, 64),
        scale_value_id=10,
        scheme="affine-int8/v1",
        storage_dtype="int8",
        granularity="per_group",
        axis=2,
        group_size=32,
    )
    with pytest.raises(QuantizationError):
        switch_linear_mlx_reference(
            inputs, indices, weights, non_mlx_spec, values=values
        )
    rank2_spec = _affine_spec((4, 64), bits=4, group_size=32, axis=1)
    rank2_weights = _codes_tensor(
        _affine_codes(rank2_spec, 4), rank2_spec.storage_dtype
    )
    with pytest.raises(QuantizationError):
        switch_linear_mlx_reference(
            inputs, indices, rank2_weights, rank2_spec, values=values
        )
    rank4_spec = _affine_spec((1, 3, 4, 64), bits=4, group_size=32, axis=3)
    rank4_weights = _codes_tensor(
        _affine_codes(rank4_spec, 4), rank4_spec.storage_dtype
    )
    with pytest.raises(QuantizationError):
        switch_linear_mlx_reference(
            inputs, indices, rank4_weights, rank4_spec, values=values
        )
    wrong_axis_spec = _affine_spec((3, 64, 64), bits=4, group_size=32, axis=1)
    wrong_axis_weights = _codes_tensor(
        _affine_codes(wrong_axis_spec, 4), wrong_axis_spec.storage_dtype
    )
    wrong_axis_values = {
        wrong_axis_spec.scale_value_id: _raw_tensor(
            np.ones(wrong_axis_spec.parameter_shape, dtype=np.float32),
            "float32",
            wrong_axis_spec.parameter_shape,
        ),
        wrong_axis_spec.bias_value_id: _raw_tensor(
            np.zeros(wrong_axis_spec.parameter_shape, dtype=np.float32),
            "float32",
            wrong_axis_spec.parameter_shape,
        ),
    }
    with pytest.raises(QuantizationError):
        switch_linear_mlx_reference(
            np.zeros((2, 3, 64), dtype=np.float16),
            indices,
            wrong_axis_weights,
            wrong_axis_spec,
            values=wrong_axis_values,
        )

    with pytest.raises(QuantizationError):
        switch_linear_mlx_reference(
            inputs, indices, weights.data, spec, values=values
        )
    with pytest.raises(QuantizationError):
        switch_linear_mlx_reference(
            inputs,
            indices,
            _codes_tensor(np.zeros((3, 4, 32), dtype=np.uint8), spec.storage_dtype),
            spec,
            values=values,
        )
    wrong_dtype_weights = _codes_tensor(
        _affine_codes(spec, 4), "uint8"
    )
    with pytest.raises(QuantizationError):
        switch_linear_mlx_reference(
            inputs, indices, wrong_dtype_weights, spec, values=values
        )

    bad_values = [
        [values],
        {spec.scale_value_id: values[spec.scale_value_id]},
        {
            spec.scale_value_id: values[spec.scale_value_id],
            spec.bias_value_id: _raw_tensor(
                np.zeros((3, 4, 1), dtype=np.float32), "float32", (3, 4, 1)
            ),
        },
        {
            spec.scale_value_id: _raw_tensor(
                np.zeros((3, 4, 2), dtype=np.uint8), "uint8", (3, 4, 2)
            ),
            spec.bias_value_id: values[spec.bias_value_id],
        },
        {
            spec.scale_value_id: _raw_tensor(
                np.full((3, 4, 2), np.nan, dtype=np.float32),
                "float32",
                (3, 4, 2),
            ),
            spec.bias_value_id: values[spec.bias_value_id],
        },
        {
            spec.scale_value_id: _raw_tensor(
                np.ones((3, 4, 2), dtype=np.float32), "float32", (3, 4, 2)
            ),
            spec.bias_value_id: _raw_tensor(
                np.full((3, 4, 2), np.inf, dtype=np.float32),
                "float32",
                (3, 4, 2),
            ),
        },
    ]
    for bad_value in bad_values:
        with pytest.raises(QuantizationError):
            switch_linear_mlx_reference(
                inputs, indices, weights, spec, values=bad_value
            )

    mxfp4 = _micro_spec("mlx-mxfp4/v1", (3, 4, 64))
    mxfp4_weights = _codes_tensor(_micro_codes(mxfp4), mxfp4.storage_dtype)
    bad_scale = np.full(mxfp4.parameter_shape, 127, dtype=np.uint8)
    bad_scale[2] = 0xFF  # inactive expert still fails closed
    with pytest.raises(QuantizationError, match="E8M0"):
        switch_linear_mlx_reference(
            inputs,
            indices,
            mxfp4_weights,
            mxfp4,
            values={mxfp4.scale_value_id: _raw_tensor(
                bad_scale, "uint8", mxfp4.parameter_shape
            )},
        )
    nvfp4 = _micro_spec("mlx-nvfp4/v1", (3, 4, 64), global_id=13)
    nvfp4_weights = _codes_tensor(_micro_codes(nvfp4), nvfp4.storage_dtype)
    bad_nv_scale = np.full(nvfp4.parameter_shape, 0x38, dtype=np.uint8)
    bad_nv_scale[0, 0, 0] = 0x7F
    with pytest.raises(QuantizationError, match="NaN"):
        switch_linear_mlx_reference(
            inputs,
            indices,
            nvfp4_weights,
            nvfp4,
            values={
                nvfp4.scale_value_id: _raw_tensor(
                    bad_nv_scale, "float8_e4m3fn", nvfp4.parameter_shape
                ),
                nvfp4.global_scale_value_id: _raw_tensor(2.0, "float32", ()),
            },
        )
    good_nv_scale = np.full(nvfp4.parameter_shape, 0x38, dtype=np.uint8)
    for bad_global in (
        _raw_tensor(np.nan, "float32", ()),
        _raw_tensor(np.inf, "float32", ()),
        _raw_tensor(np.ones((1,), dtype=np.float32), "float32", (1,)),
        _raw_tensor(np.float16(1.0), "float16", ()),
    ):
        with pytest.raises(QuantizationError):
            switch_linear_mlx_reference(
                inputs,
                indices,
                nvfp4_weights,
                nvfp4,
                values={
                    nvfp4.scale_value_id: _raw_tensor(
                        good_nv_scale, "float8_e4m3fn", nvfp4.parameter_shape
                    ),
                    nvfp4.global_scale_value_id: bad_global,
                },
            )


def test_switch_linear_output_overflow_fails_closed() -> None:
    spec = _affine_spec((2, 4, 64), bits=4, group_size=32)
    weights = _codes_tensor(_affine_codes(spec, 4), spec.storage_dtype)
    shape = spec.parameter_shape
    values = {
        spec.scale_value_id: _raw_tensor(
            np.ones(shape, dtype=np.float32), "float32", shape
        ),
        spec.bias_value_id: _raw_tensor(
            np.zeros(shape, dtype=np.float32), "float32", shape
        ),
    }
    indices = np.asarray([0, 1], dtype=np.int32)
    float16_bias = np.full((2, 4), 70000.0, dtype=np.float32)
    with pytest.raises(QuantizationError, match="overflow in float16"):
        switch_linear_mlx_reference(
            np.zeros((2, 64), dtype=np.float16),
            indices,
            weights,
            spec,
            values=values,
            bias=float16_bias,
        )
    bf16_bias = np.full((2, 4), np.finfo(np.float32).max, dtype=np.float32)
    with pytest.raises(QuantizationError, match="overflow in bfloat16"):
        switch_linear_mlx_reference(
            np.zeros((2, 64), dtype=np.uint16),
            indices,
            weights,
            spec,
            values=values,
            bias=bf16_bias,
            output_dtype="bfloat16",
        )


# -- built-in contracts ----------------------------------------------------


def _moe_contract_cases():
    cases = []
    for bits in (2, 3, 4, 5, 6, 8):
        scheme = f"mlx-affine-uint{bits}/v1"
        storage = MLX_AFFINE_SCHEMES[scheme]
        for suffix, dtype in (("", "float16"), ("-bf16", "bfloat16")):
            cases.append(
                (
                    f"moe/mlx-switch-linear-affine-w{bits}a16{suffix}/v1",
                    dtype,
                    scheme,
                    storage,
                    (MOE_FEATURE, AFFINE_FEATURE),
                )
            )
    for mode, weight_tag in (
        ("mxfp4", "w4a16"),
        ("mxfp8", "w8a16"),
        ("nvfp4", "w4a16"),
    ):
        scheme = f"mlx-{mode}/v1"
        storage = MLX_MICROSCALING_SCHEMES[scheme]
        for suffix, dtype in (("", "float16"), ("-bf16", "bfloat16")):
            cases.append(
                (
                    f"moe/mlx-switch-linear-{mode}-{weight_tag}{suffix}/v1",
                    dtype,
                    scheme,
                    storage,
                    (MOE_FEATURE, MICROSCALING_FEATURE),
                )
            )
    return cases


MOE_CONTRACT_CASES = _moe_contract_cases()


def _tensor_record(shape: list[int], dtype: str) -> dict:
    return {
        "shape": shape,
        "dtype": dtype,
        "stride": list(codec.contiguous_stride(tuple(shape))),
    }


def _weight_record(spec: QuantizationSpec) -> dict:
    record = _tensor_record(list(spec.logical_shape), spec.storage_dtype)
    record["quantization"] = spec.to_dict()
    return record


def _contract_spec(
    scheme: str,
    shape: tuple[int, ...] = (3, 4, 64),
    *,
    axis: int = 2,
) -> QuantizationSpec:
    if scheme in MLX_AFFINE_SCHEMES:
        bits = int(scheme.split("uint", 1)[1].split("/", 1)[0])
        return _affine_spec(shape, bits=bits, group_size=32, axis=axis)
    global_id = 13 if scheme == "mlx-nvfp4/v1" else None
    return _micro_spec(scheme, shape, global_id=global_id, axis=axis)


@pytest.mark.parametrize(
    ("contract_id", "dtype", "scheme", "storage", "features"),
    MOE_CONTRACT_CASES,
)
def test_moe_contracts_validate_valid_inputs_and_requirements(
    contract_id, dtype, scheme, storage, features
) -> None:
    contract = get_contract(contract_id)
    assert contract is not None
    assert contract.inputs == ("x", "indices", "weight")
    assert contract.outputs == ("y",)
    assert contract.features == features
    assert MOE_FEATURE in FEATURE_VOCABULARY

    experts, out_features, in_features = 3, 4, 64
    spec = _contract_spec(scheme, (experts, out_features, in_features))
    weight = _weight_record(spec)
    inputs = {
        "x": _tensor_record([2, 3, in_features], dtype),
        "indices": _tensor_record([2, 3], "int32"),
        "weight": weight,
    }
    outputs = {"y": _tensor_record([2, 3, out_features], dtype)}
    assert contract_input_issues(contract_id, inputs) == []
    assert contract_boundary_issues(contract_id, inputs, outputs) == []

    broadcast_inputs = {
        "x": _tensor_record([2, 1, in_features], dtype),
        "indices": _tensor_record([1, 3], "int64"),
        "weight": weight,
    }
    broadcast_outputs = {"y": _tensor_record([2, 3, out_features], dtype)}
    assert contract_input_issues(contract_id, broadcast_inputs) == []
    assert contract_boundary_issues(
        contract_id, broadcast_inputs, broadcast_outputs
    ) == []

    parameters = [
        {
            "value_id": spec.scale_value_id,
            "dtype": "float32",
            "shape": list(spec.parameter_shape),
            "stride": [],
        }
    ]
    if spec.bias_value_id is not None:
        parameters.append(
            {
                "value_id": spec.bias_value_id,
                "dtype": "float32",
                "shape": list(spec.parameter_shape),
                "stride": [],
            }
        )
    if spec.global_scale_value_id is not None:
        parameters.append(
            {
                "value_id": spec.global_scale_value_id,
                "dtype": "float32",
                "shape": [],
                "stride": [],
            }
        )
    manifest = {
        "inputs": [
            {"name": "x", **inputs["x"]},
            {"name": "indices", **inputs["indices"]},
            {"name": "weight", **weight},
        ],
        "outputs": [{"name": "y", **outputs["y"]}],
        "quantization_parameters": parameters,
        "nodes": [],
    }
    requirements = contract_requirements(manifest, contract_id)
    for feature in features:
        assert feature in requirements["features"]
    assert dtype in requirements["dtypes"]
    assert "int32" in requirements["dtypes"]
    assert storage in requirements["dtypes"]


@pytest.mark.parametrize(
    ("contract_id", "dtype", "scheme", "storage", "features"),
    MOE_CONTRACT_CASES,
)
def test_moe_contracts_reject_invalid_inputs_and_outputs(
    contract_id, dtype, scheme, storage, features
) -> None:
    experts, out_features, in_features = 3, 4, 64
    spec = _contract_spec(scheme, (experts, out_features, in_features))
    weight = _weight_record(spec)
    inputs = {
        "x": _tensor_record([2, 3, in_features], dtype),
        "indices": _tensor_record([2, 3], "int32"),
        "weight": weight,
    }

    # Missing roles.
    for missing in ("x", "indices", "weight"):
        partial = {key: value for key, value in inputs.items() if key != missing}
        assert contract_input_issues(contract_id, partial), missing

    # x dtype, quantization, rank, and reduction size.
    other_dtype = "bfloat16" if dtype == "float16" else "float16"
    x_cases = [
        {**inputs, "x": _tensor_record([2, 3, in_features], "float32")},
        {**inputs, "x": _tensor_record([2, 3, in_features], other_dtype)},
        {
            **inputs,
            "x": {
                **_tensor_record([2, 3, in_features], dtype),
                "quantization": spec.to_dict(),
            },
        },
        {**inputs, "x": _tensor_record([in_features], dtype)},
        {**inputs, "x": _tensor_record([2, 3, in_features * 2], dtype)},
    ]
    for bad_inputs in x_cases:
        assert contract_input_issues(contract_id, bad_inputs)

    # indices dtype, quantization, and broadcasting.
    for index_dtype in (
        "int8",
        "uint8",
        "int16",
        "uint16",
        "uint64",
        "float32",
        "bool",
    ):
        bad_inputs = {
            **inputs,
            "indices": _tensor_record([2, 3], index_dtype),
        }
        assert contract_input_issues(contract_id, bad_inputs), index_dtype
    for index_record in (
        {
            **_tensor_record([2, 3], "int32"),
            "quantization": spec.to_dict(),
        },
        _tensor_record([2, 4], "int32"),
        _tensor_record([2, 3, 4], "int32"),
        _tensor_record([4], "int32"),
    ):
        bad_inputs = {**inputs, "indices": index_record}
        assert contract_input_issues(contract_id, bad_inputs), index_record

    # weight scheme, storage dtype, rank, axis, and shape.
    wrong_scheme = (
        "mlx-affine-uint4/v1"
        if scheme != "mlx-affine-uint4/v1"
        else "mlx-affine-uint8/v1"
    )
    if scheme not in MLX_AFFINE_SCHEMES:
        wrong_scheme = (
            "mlx-mxfp4/v1" if scheme != "mlx-mxfp4/v1" else "mlx-mxfp8/v1"
        )
    wrong_scheme_spec = _contract_spec(
        wrong_scheme, (experts, out_features, in_features)
    )
    wrong_storage = "uint8" if storage != "uint8" else "uint4"
    wrong_axis_spec = _contract_spec(scheme, (experts, 64, 64), axis=1)
    rank2_spec = _contract_spec(scheme, (out_features, in_features), axis=1)
    weight_cases = [
        {**weight, "quantization": wrong_scheme_spec.to_dict()},
        {**weight, "dtype": wrong_storage},
        {**weight, "shape": [experts, out_features + 1, in_features]},
        _weight_record(wrong_axis_spec),
        _weight_record(rank2_spec),
        {**weight, "quantization": None},
    ]
    for bad_weight in weight_cases:
        bad_inputs = {**inputs, "weight": bad_weight}
        assert contract_input_issues(contract_id, bad_inputs), bad_weight

    # y dtype, quantization, and broadcast shape.
    y_cases = [
        {"y": _tensor_record([2, 3, out_features], "float32")},
        {"y": _tensor_record([2, 3, out_features], other_dtype)},
        {
            "y": {
                **_tensor_record([2, 3, out_features], dtype),
                "quantization": spec.to_dict(),
            }
        },
        {"y": _tensor_record([2, 3, out_features + 1], dtype)},
        {"y": _tensor_record([3, 2, out_features], dtype)},
        {"y": _tensor_record([2, 3], dtype)},
        {"y": {**_tensor_record([2, 3, out_features], dtype), "shape": None}},
        {},
    ]
    for bad_outputs in y_cases:
        assert contract_boundary_issues(contract_id, inputs, bad_outputs), bad_outputs


# -- fake-MLX affine QuantizedSwitchLinear capture -------------------------


def _pack_mlx_codes(codes: np.ndarray, bits: int) -> np.ndarray:
    """Reference MLX affine packing for fake quantized modules."""
    codes = np.asarray(codes, dtype=np.uint8)
    if bits in (2, 4, 8):
        pack_factor = 32 // bits
        grouped = codes.reshape(
            *codes.shape[:-1], codes.shape[-1] // pack_factor, pack_factor
        )
        words = np.zeros(grouped.shape[:-1], dtype=np.uint32)
        for slot in range(pack_factor):
            words |= grouped[..., slot].astype(np.uint32) << np.uint32(bits * slot)
        return np.ascontiguousarray(words)
    leading = codes.shape[:-1]
    rows = codes.reshape(-1, codes.shape[-1])
    encoded_rows = []
    for row in rows:
        raw = bytearray()
        if bits == 3:
            for start in range(0, row.size, 8):
                value = sum(int(row[start + i]) << (3 * i) for i in range(8))
                raw += bytes(
                    (value & 0xFF, (value >> 8) & 0xFF, (value >> 16) & 0xFF)
                )
        elif bits == 5:
            for start in range(0, row.size, 8):
                value = sum(int(row[start + i]) << (5 * i) for i in range(8))
                raw += bytes((value >> (8 * i)) & 0xFF for i in range(5))
        else:
            for start in range(0, row.size, 4):
                value = sum(int(row[start + i]) << (6 * i) for i in range(4))
                raw += bytes(
                    (value & 0xFF, (value >> 8) & 0xFF, (value >> 16) & 0xFF)
                )
        encoded_rows.append(np.frombuffer(bytes(raw), dtype="<u4"))
    return np.ascontiguousarray(
        np.array(encoded_rows, dtype=np.uint32).reshape(*leading, -1)
    )


class FakeArray:
    """Minimal duck-typed MLX array with an explicit dtype name."""

    def __init__(self, data, dtype_name: str | None = None) -> None:
        self._data = np.asarray(data)
        self._dtype_name = dtype_name or str(self._data.dtype)

    @property
    def dtype(self) -> str:
        return self._dtype_name

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self._data, dtype=dtype)

    def view(self, dtype):
        name = dtype if isinstance(dtype, str) else getattr(dtype, "name", str(dtype))
        return FakeArray(self._data.view(np.uint16), dtype_name=name)


class FakeMx:
    """Fake mlx.core adapter."""

    __version__ = "0.0-fake"
    uint16 = "uint16"

    def __init__(self, device: str = "cpu:0") -> None:
        self.device = device
        self.eval_calls: list[tuple[object, ...]] = []

    def eval(self, *arrays) -> None:
        self.eval_calls.append(arrays)

    def default_device(self):
        return self.device

    def array(self, data, dtype=None):
        values = np.asarray(data, dtype=dtype)
        return FakeArray(values, str(values.dtype))


class FakeModule:
    def __init__(self) -> None:
        self._children: dict[str, object] = {}

    def register(self, name: str, module):
        self._children[name] = module
        setattr(self, name, module)
        return module

    def named_modules(self):
        out = [("", self)]
        for name, child in self._children.items():
            for path, module in child.named_modules():
                out.append((f"{name}.{path}" if path else name, module))
        return out


class QuantizedSwitchLinear(FakeModule):
    """Fake mlx.nn QuantizedSwitchLinear with 3D packed affine weight."""

    def __init__(
        self,
        experts: int = 3,
        out_features: int = 4,
        in_features: int = 64,
        *,
        bits: int = 4,
        group_size: int = 32,
        mode: str = "affine",
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        self.mode = mode
        self.out_features = out_features
        rng = np.random.default_rng(17)
        logical = rng.integers(
            0, 1 << bits, size=(experts, out_features, in_features)
        ).astype(np.uint8)
        self.codes = logical
        self.weight = FakeArray(_pack_mlx_codes(logical, bits), "uint32")
        parameter_shape = (experts, out_features, in_features // group_size)
        self.scales = FakeArray(
            rng.normal(size=parameter_shape).astype(np.float32), "float32"
        )
        self.biases = FakeArray(
            rng.normal(size=parameter_shape).astype(np.float32), "float32"
        )
        if bias:
            self.bias = FakeArray(
                rng.normal(size=(experts, out_features)).astype(np.float32),
                "float32",
            )
        self.forward_calls = 0

    def __call__(self, x, indices):
        self.forward_calls += 1
        shape = (*np.asarray(x).shape[:-1], self.out_features)
        return FakeArray(np.zeros(shape, dtype=np.float32), "float32")


class Block(FakeModule):
    def __init__(self, switch) -> None:
        super().__init__()
        self.switch = self.register("switch", switch)

    def __call__(self, x, indices):
        return self.switch(x, indices)


class Model(FakeModule):
    def __init__(self, switch) -> None:
        super().__init__()
        self.switch = switch
        self.block = Block(switch)

    def named_modules(self):
        return [
            ("", self),
            ("layers.0", self.block),
            ("layers.0.switch", self.switch),
        ]

    def __call__(self, x, indices):
        return self.block(x, indices)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fake_mlx_quantized_switch_linear_trace_preserves_inputs_and_3d_spec(
    tmp_path, bits, with_bias
) -> None:
    experts, out_features, in_features = 3, 4, 64
    switch = QuantizedSwitchLinear(
        experts,
        out_features,
        in_features,
        bits=bits,
        group_size=32,
        bias=with_bias,
    )
    model = Model(switch)
    x = FakeArray(np.ones((2, in_features), dtype=np.float32), "float32")
    indices = FakeArray(np.asarray([0, 2], dtype=np.int32), "int32")
    package = compile_mlx_step_trace(
        model,
        [x, indices],
        output_dir=tmp_path / "trace",
        step_id="step",
        mx=FakeMx(),
    )
    assert validate_package(package, check_payloads=True) == []
    operators = list(package.graph.ops_in_execution_order())
    assert [op.op for op in operators] == ["QuantizedSwitchLinear"]
    op = operators[0]
    input_refs = [item.value.value_id for item in package.graph.inputs]
    assert len(input_refs) == 2
    assert len(op.positional_args) == 3
    assert op.positional_args[0].value_id == input_refs[0]
    assert op.positional_args[1].value_id == input_refs[1]
    weight_value = package.graph.value(op.positional_args[2].value_id)
    assert weight_value.role == "parameter"
    assert weight_value.qualified_name == "layers.0.switch.weight"
    spec = weight_value.quantization
    assert spec is not None
    scheme = f"mlx-affine-uint{bits}/v1"
    assert spec.scheme == scheme
    assert spec.storage_dtype == MLX_AFFINE_SCHEMES[scheme]
    assert spec.logical_shape == (experts, out_features, in_features)
    assert spec.granularity == "per_group"
    assert spec.axis == 2
    assert spec.group_size == 32
    assert weight_value.dtype == spec.storage_dtype
    assert weight_value.shape == (experts, out_features, in_features)
    scales_value = package.graph.value(spec.scale_value_id)
    biases_value = package.graph.value(spec.bias_value_id)
    assert scales_value.qualified_name == "layers.0.switch.scales"
    assert biases_value.qualified_name == "layers.0.switch.biases"
    assert scales_value.shape == (experts, out_features, in_features // 32)
    assert biases_value.shape == (experts, out_features, in_features // 32)
    if with_bias:
        assert "bias" in op.keyword_args
        bias_value = package.graph.value(op.keyword_args["bias"].value_id)
        assert bias_value.qualified_name == "layers.0.switch.bias"
        assert bias_value.shape == (experts, out_features)
        assert bias_value.dtype == "float32"
    else:
        assert "bias" not in op.keyword_args
    region_names = [region.name for region in package.regions]
    assert "WholeModel@step" in region_names
    assert "TransformerBlock@layers.0" in region_names
    assert "QuantizedSwitchLinear@layers.0.switch" in region_names
    module_paths = [record.path for record in package.modules]
    assert "layers.0.switch" in module_paths
    assert switch.forward_calls == 1


@pytest.mark.parametrize("with_biases", [True, False])
def test_fake_mlx_unknown_multi_input_quantized_module_fails_closed(
    tmp_path, with_biases
) -> None:
    class UnknownMoEQuant(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.bits = 4
            self.group_size = 32
            self.mode = "affine"
            rng = np.random.default_rng(19)
            self.weight = FakeArray(
                rng.integers(0, 2**31, size=(4, 8), dtype=np.uint32), "uint32"
            )
            self.scales = FakeArray(
                rng.normal(size=(4, 2)).astype(np.float32), "float32"
            )
            if with_biases:
                self.biases = FakeArray(
                    rng.normal(size=(4, 2)).astype(np.float32), "float32"
                )
            self.forward_calls = 0

        def __call__(self, x, indices):
            self.forward_calls += 1
            return FakeArray(np.asarray(x, dtype=np.float32), "float32")

    switch = UnknownMoEQuant()

    class Model(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.switch = self.register("switch", switch)

        def __call__(self, x, indices):
            return self.switch(x, indices)

    x = FakeArray(np.ones((2, 64), dtype=np.float32), "float32")
    indices = FakeArray(np.asarray([0, 1], dtype=np.int32), "int32")
    with pytest.raises(HierarchicalTraceError) as excinfo:
        compile_mlx_step_trace(
            Model(),
            [x, indices],
            output_dir=tmp_path / "trace",
            mx=FakeMx(),
        )
    message = str(excinfo.value)
    if with_biases:
        assert "multi-input" in message
        assert "2 tensor inputs" in message
        assert switch.forward_calls == 1
    else:
        assert "biases" in message
        assert switch.forward_calls == 0


def test_fake_mlx_quantized_switch_linear_missing_biases_fails_closed(tmp_path) -> None:
    switch = QuantizedSwitchLinear(3, 4, 64, bits=4, group_size=32, bias=False)
    switch.biases = None
    model = Model(switch)
    x = FakeArray(np.ones((2, 64), dtype=np.float32), "float32")
    indices = FakeArray(np.asarray([0, 2], dtype=np.int32), "int32")
    with pytest.raises(HierarchicalTraceError, match="missing or non-tensor biases"):
        compile_mlx_step_trace(
            model, [x, indices], output_dir=tmp_path / "trace", mx=FakeMx()
        )


def test_fake_mlx_quantized_switch_linear_requires_rank3_weight(tmp_path) -> None:
    switch = QuantizedSwitchLinear(3, 4, 64, bits=4, group_size=32, bias=True)
    switch.weight = FakeArray(np.zeros((4, 8), dtype=np.uint32), "uint32")
    switch.scales = FakeArray(np.zeros((4, 2), dtype=np.float32), "float32")
    switch.biases = FakeArray(np.zeros((4, 2), dtype=np.float32), "float32")
    model = Model(switch)
    x = FakeArray(np.ones((2, 64), dtype=np.float32), "float32")
    indices = FakeArray(np.asarray([0, 2], dtype=np.int32), "int32")
    with pytest.raises(HierarchicalTraceError, match=r"rank 3 \(3D\)"):
        compile_mlx_step_trace(
            model, [x, indices], output_dir=tmp_path / "trace", mx=FakeMx()
        )


def test_fake_mlx_quantized_switch_linear_requires_indices_input(tmp_path) -> None:
    class OneInputSwitchLinear(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.bits = 4
            self.group_size = 32
            self.mode = "affine"
            rng = np.random.default_rng(21)
            logical = rng.integers(
                0, 16, size=(3, 4, 64)
            ).astype(np.uint8)
            self.weight = FakeArray(_pack_mlx_codes(logical, 4), "uint32")
            self.scales = FakeArray(
                rng.normal(size=(3, 4, 2)).astype(np.float32), "float32"
            )
            self.biases = FakeArray(
                rng.normal(size=(3, 4, 2)).astype(np.float32), "float32"
            )

        def __call__(self, x):
            shape = (*np.asarray(x).shape[:-1], 4)
            return FakeArray(np.zeros(shape, dtype=np.float32), "float32")

    OneInputSwitchLinear.__name__ = "QuantizedSwitchLinear"

    class Model(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.switch = self.register("switch", OneInputSwitchLinear())

        def __call__(self, x):
            return self.switch(x)

    x = FakeArray(np.ones((2, 64), dtype=np.float32), "float32")
    with pytest.raises(HierarchicalTraceError, match="expected at least 2"):
        compile_mlx_step_trace(
            Model(), x, output_dir=tmp_path / "trace", mx=FakeMx()
        )
