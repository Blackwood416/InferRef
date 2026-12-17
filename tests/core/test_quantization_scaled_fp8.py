"""M3 scaled FP8 descriptors, independent decode/oracles, contracts and preflight."""

from dataclasses import replace

import numpy as np
import pytest

from inferref.agent.protocol import AdapterCapabilities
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
    dequantize_fp8,
    linear_scaled_fp8_reference,
    quantized_append_reference,
)
from inferref.quantization.artifacts import (
    QUANTIZATION_FEATURES,
    feature,
    validate_registry,
)
from inferref.tensor import codec
from inferref.tensor.dtype_numpy import bfloat16_bytes_to_float32

SCHEMES = ["scaled-fp8-e4m3fn/v1", "scaled-fp8-e5m2/v1"]
GRANULARITIES = ["per_tensor", "per_axis", "per_group", "per_block"]
CONTRACT = "linear/scaled-fp8/v1"
FEATURE = "quantization/scaled-fp8/v1"


def tensor(data, dtype="float32"):
    array = np.asarray(data, dtype="uint8" if dtype.startswith("float8") else dtype)
    return codec.decode(codec.encode(
        dtype=dtype, shape=array.shape, stride=codec.contiguous_stride(array.shape),
        payload=array.tobytes(),
    ))


def spec(shape=(3, 5), scheme=SCHEMES[0], granularity="per_tensor", **kwargs):
    return QuantizationSpec(
        logical_shape=shape, scheme=scheme, storage_dtype="float8_" + scheme.split("-")[-1].split("/")[0],
        scale_value_id=kwargs.pop("scale_value_id", 10), granularity=granularity,
        rounding="none", saturation="none", **kwargs,
    )


def decode64(raw, scheme):
    """Independent scalar FP8 decode, including subnormals and signed zero."""
    mantissa_bits, bias = (3, 7) if scheme == SCHEMES[0] else (2, 15)
    result = np.empty(raw.shape, np.float64)
    for index in np.ndindex(raw.shape):
        code = int(raw[index])
        exponent = (code & 127) >> mantissa_bits
        mantissa = code & ((1 << mantissa_bits) - 1)
        if exponent == 0:
            magnitude = (mantissa / (1 << mantissa_bits)) * 2.0 ** (1 - bias)
        else:
            magnitude = (1 + mantissa / (1 << mantissa_bits)) * 2.0 ** (exponent - bias)
        result[index] = -magnitude if code & 128 else magnitude
    return result


def expand64(scale, descriptor):
    """Elementwise scale lookup independent of the production broadcasting code."""
    expanded = np.empty(descriptor.logical_shape, np.float64)
    for index in np.ndindex(expanded.shape):
        if descriptor.granularity == "per_tensor":
            value = scale[()]
        elif descriptor.granularity == "per_axis":
            value = scale[index[descriptor.axis]]
        elif descriptor.granularity == "per_group":
            parameter_index = list(index)
            parameter_index[descriptor.axis] //= descriptor.group_size
            value = scale[tuple(parameter_index)]
        else:
            bm, bn = descriptor.block_shape
            value = scale[index[0] // bm, index[1] // bn]
        expanded[index] = value
    return expanded


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize(("granularity", "kwargs", "shape"), [
    ("per_tensor", {}, ()),
    ("per_axis", {"axis": 0}, (3,)),
    ("per_axis", {"axis": 1}, (5,)),
    ("per_group", {"axis": 0, "group_size": 2}, (2, 5)),
    ("per_group", {"axis": 1, "group_size": 2}, (3, 3)),
    ("per_block", {}, (3, 1)),
    ("per_block", {"block_shape": (2, 3)}, (2, 2)),
])
def test_scale_shapes_and_broadcast_match_independent_oracle(scheme, granularity, kwargs, shape):
    descriptor = spec(scheme=scheme, granularity=granularity, **kwargs)
    assert descriptor.parameter_shape == shape
    assert descriptor.dependencies == (10,)
    assert descriptor.code_range == (0, 255)
    raw = np.arange(15, dtype=np.uint8).reshape(3, 5) + 32
    scale = (np.arange(np.prod(shape), dtype=np.float32) + 1).reshape(shape) / 4
    values = {10: tensor(scale)}
    actual = dequantize(tensor(raw, descriptor.storage_dtype), descriptor, values=values)
    expected = decode64(raw, scheme) * expand64(scale, descriptor)
    np.testing.assert_array_equal(actual, expected.astype(np.float32))
    assert actual.dtype == np.float32


@pytest.mark.parametrize("scheme", SCHEMES)
def test_all_finite_codes_decode_including_subnormals_and_signed_zero(scheme):
    if scheme == SCHEMES[0]:
        raw = np.array([code for code in range(256) if (code & 127) != 127], np.uint8)
    else:
        raw = np.array([code for code in range(256) if (code & 127) < 124], np.uint8)
    descriptor = spec(raw.shape, scheme)
    actual = dequantize_fp8(tensor(raw, descriptor.storage_dtype), descriptor, values={10: tensor(1)})
    expected = decode64(raw, scheme).astype(np.float32)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("x_block", [(1, 128), (128, 128)])
@pytest.mark.parametrize("w_block", [(1, 128), (128, 128)])
@pytest.mark.parametrize("schemes", [(SCHEMES[0], SCHEMES[1]), (SCHEMES[1], SCHEMES[0])])
def test_block_linear_matches_float64_oracle_with_partial_blocks(x_block, w_block, schemes):
    x_spec = spec((3, 259), schemes[0], "per_block", block_shape=x_block)
    w_spec = spec((129, 259), schemes[1], "per_block", block_shape=w_block, scale_value_id=11)
    x_raw = ((np.arange(3 * 259).reshape(3, 259) * 13) % 110).astype(np.uint8)
    w_raw = ((np.arange(129 * 259).reshape(129, 259) * 7) % 110).astype(np.uint8)
    x_scale = (1 + np.arange(np.prod(x_spec.parameter_shape)).reshape(x_spec.parameter_shape) % 4).astype(np.float32) / 8
    w_scale = (1 + np.arange(np.prod(w_spec.parameter_shape)).reshape(w_spec.parameter_shape) % 4).astype(np.float32) / 16
    expected = ((decode64(x_raw, schemes[0]) * expand64(x_scale, x_spec))
                @ (decode64(w_raw, schemes[1]) * expand64(w_scale, w_spec)).T)
    actual = linear_scaled_fp8_reference(
        tensor(x_raw, x_spec.storage_dtype), x_spec, tensor(w_raw, w_spec.storage_dtype), w_spec,
        values={10: tensor(x_scale), 11: tensor(w_scale)},
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-5)
    assert actual.dtype == np.float32 and actual.flags.c_contiguous


@pytest.mark.parametrize("granularity", GRANULARITIES)
def test_block_shape_wire_compatibility(granularity):
    kwargs = {"axis": 0} if granularity == "per_axis" else {"axis": 1, "group_size": 2} if granularity == "per_group" else {}
    descriptor = spec(granularity=granularity, **kwargs)
    document = descriptor.to_dict()
    assert QuantizationSpec.from_dict(document) == descriptor
    if granularity == "per_block":
        assert descriptor.block_shape == (1, 5)
        assert document["block_shape"] == [1, 5]
        document.pop("block_shape")
        assert QuantizationSpec.from_dict(document) == descriptor
        assert QuantizationSpec.from_dict({**document, "block_shape": None}) == descriptor
    else:
        assert "block_shape" not in document
        assert QuantizationSpec.from_dict({**document, "block_shape": None}) == descriptor


@pytest.mark.parametrize("block", [[], [1], [1, 2, 3], [0, 2], [-1, 2], [True, 2], [1.5, 2], [1, None], "1,2", (1, 2), {}])
def test_malformed_wire_block_shape_is_rejected(block):
    document = spec(granularity="per_block").to_dict()
    with pytest.raises(QuantizationError):
        QuantizationSpec.from_dict({**document, "block_shape": block})


@pytest.mark.parametrize("kwargs", [
    {"shape": (2, 3, 4), "granularity": "per_block"},
    {"shape": (0, 5)},
    {"block_shape": (1, 2)},
    {"granularity": "per_axis", "axis": -1},
    {"granularity": "per_axis", "axis": 2},
    {"granularity": "per_group", "axis": True, "group_size": 2},
    {"granularity": "per_block", "axis": 1},
    {"granularity": "per_block", "group_size": 2},
    {"granularity": "per_block", "block_shape": [1, 2]},
    {"granularity": "per_block", "block_shape": (1, False)},
    {"granularity": "per_block", "block_shape": (1, 2, 3)},
])
def test_invalid_descriptors_fail_closed(kwargs):
    with pytest.raises(QuantizationError):
        spec(**kwargs)


def test_unknown_scheme_fails_closed():
    document = spec().to_dict()
    for scheme in ("scaled-fp8-e4m3/v1", "scaled-fp8-e5m2/v2", "unknown/v1", None):
        with pytest.raises(QuantizationError, match="unsupported scheme"):
            QuantizationSpec.from_dict({**document, "scheme": scheme})


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize(
    ("rounding", "saturation"), [("none", "none"), ("nearest_even", "clamp")]
)
def test_wave1_production_metadata_remains_readable(scheme, rounding, saturation):
    descriptor = replace(spec(scheme=scheme), rounding=rounding, saturation=saturation)
    assert QuantizationSpec.from_dict(descriptor.to_dict()) == descriptor


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize(
    ("rounding", "saturation"), [("none", "clamp"), ("nearest_even", "none")]
)
def test_mixed_fp8_rounding_saturation_rejected(scheme, rounding, saturation):
    with pytest.raises(QuantizationError, match="rounding/saturation combination"):
        replace(spec(scheme=scheme), rounding=rounding, saturation=saturation)


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize(("field", "value"), [("rounding", "nearest_away"), ("saturation", "wrap")])
def test_unknown_fp8_production_metadata_is_rejected(scheme, field, value):
    with pytest.raises(QuantizationError, match=f"unsupported {field}"):
        replace(spec(scheme=scheme), **{field: value})


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("granularity", GRANULARITIES)
def test_malformed_scale_shape_rejected_by_reference_and_artifact_registry(scheme, granularity):
    kwargs = {"axis": 0} if granularity == "per_axis" else {"axis": 1, "group_size": 2} if granularity == "per_group" else {}
    descriptor = spec(scheme=scheme, granularity=granularity, **kwargs)
    raw = tensor(np.zeros((3, 5)), descriptor.storage_dtype)
    with pytest.raises(QuantizationError, match="scale.*shape"):
        dequantize_fp8(raw, descriptor, values={10: tensor(np.ones((7,)))})
    with pytest.raises(QuantizationError, match="parameter 10"):
        validate_registry([
            {"id": 1, "dtype": descriptor.storage_dtype, "shape": [3, 5], "quantization": descriptor.to_dict()},
            {"id": 10, "dtype": "float32", "shape": [7]},
        ])


@pytest.mark.parametrize(("scheme", "code"), [(SCHEMES[0], 127), (SCHEMES[0], 255), (SCHEMES[1], 124), (SCHEMES[1], 125), (SCHEMES[1], 252), (SCHEMES[1], 255)])
def test_nonfinite_decoded_codes_fail_closed(scheme, code):
    descriptor = spec((1, 1), scheme)
    with pytest.raises(QuantizationError, match="finite"):
        dequantize_fp8(tensor([[code]], descriptor.storage_dtype), descriptor, values={10: tensor(1)})


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("scale", [0, -1, np.nan, np.inf])
def test_nonpositive_nonfinite_scales_fail_closed(scheme, scale):
    descriptor = spec((1, 1), scheme)
    with pytest.raises(QuantizationError, match="finite and strictly positive"):
        dequantize_fp8(tensor([[64]], descriptor.storage_dtype), descriptor, values={10: tensor(scale)})


@pytest.mark.parametrize("scheme", SCHEMES)
def test_dequantization_overflow_rejected(scheme):
    descriptor = spec((1, 1), scheme)
    with pytest.raises(QuantizationError, match="overflow"):
        dequantize_fp8(tensor([[120]], descriptor.storage_dtype), descriptor,
                       values={10: tensor(np.finfo(np.float32).max)})


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_linear_single_output_rounding(dtype):
    x_spec, w_spec = spec((1, 1)), spec((1, 1), scale_value_id=11)
    raw = tensor([[56]], x_spec.storage_dtype)  # exactly 1
    # Above the bf16 midpoint (1 + 2**-8), and below the next fp16 midpoint.
    value = np.float32(1 + 2**-8 + 2**-20)
    actual = linear_scaled_fp8_reference(raw, x_spec, raw, w_spec,
        values={10: tensor(value), 11: tensor(1)}, output_dtype=dtype)
    if dtype == "bfloat16":
        assert actual.dtype == np.uint16
        np.testing.assert_array_equal(bfloat16_bytes_to_float32(actual), [[1 + 2**-7]])
    else:
        assert actual.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(actual, np.array([[value]], dtype=dtype))


@pytest.mark.parametrize(("dtype", "half_ulp", "even_result"), [
    ("float16", 2.0**-11, 1.0), ("float16", 3 * 2.0**-11, 1 + 2.0**-9),
    ("bfloat16", 2.0**-8, 1.0), ("bfloat16", 3 * 2.0**-8, 1 + 2.0**-6),
])
def test_linear_output_ties_round_to_nearest_even(dtype, half_ulp, even_result):
    x_spec, w_spec = spec((1, 1)), spec((1, 1), scale_value_id=11)
    raw = tensor([[56]], x_spec.storage_dtype)
    actual = linear_scaled_fp8_reference(raw, x_spec, raw, w_spec,
        values={10: tensor(1 + half_ulp), 11: tensor(1)}, output_dtype=dtype)
    decoded = bfloat16_bytes_to_float32(actual) if dtype == "bfloat16" else actual
    np.testing.assert_array_equal(decoded, [[even_result]])


def test_linear_rejects_wrong_schemes_ranks_reduction_and_output_dtype():
    descriptor = spec((1, 1))
    raw = tensor([[56]], descriptor.storage_dtype)
    for other in (None, QuantizationSpec(logical_shape=(1, 1), scale_value_id=10), spec((1, 1, 1)), spec((1, 2))):
        with pytest.raises(QuantizationError):
            linear_scaled_fp8_reference(raw, other, raw, descriptor, values={10: tensor(1)})
    with pytest.raises(QuantizationError, match="output"):
        linear_scaled_fp8_reference(raw, descriptor, raw, descriptor, values={10: tensor(1)}, output_dtype="int8")


@pytest.mark.parametrize(("dtype", "x_scale", "w_scale"), [
    ("float32", 1e20, 1e20),
    ("float16", 1e5, 1),
    ("bfloat16", np.finfo(np.float32).max, 1),
])
def test_linear_matmul_and_output_cast_overflow_rejected(dtype, x_scale, w_scale):
    x_spec, w_spec = spec((1, 1)), spec((1, 1), scale_value_id=11)
    raw = tensor([[56]], x_spec.storage_dtype)
    with pytest.raises(QuantizationError, match="non-finite|overflow"):
        linear_scaled_fp8_reference(raw, x_spec, raw, w_spec,
            values={10: tensor(x_scale), 11: tensor(w_scale)}, output_dtype=dtype)


def record(descriptor):
    return {"dtype": descriptor.storage_dtype, "shape": list(descriptor.logical_shape),
            "stride": [], "quantization": descriptor.to_dict()}


def operands(granularity="per_tensor"):
    kwargs = {"axis": 0} if granularity == "per_axis" else {"axis": 1, "group_size": 2} if granularity == "per_group" else {}
    return {"x": record(spec((2, 5), granularity=granularity, **kwargs)),
            "weight": record(spec((3, 5), SCHEMES[1], granularity, scale_value_id=11, **kwargs))}


@pytest.mark.parametrize("granularity", GRANULARITIES)
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_scaled_fp8_contract_accepts_frozen_schemes_granularities_and_outputs(granularity, dtype):
    inputs = operands(granularity)
    contract = get_contract(CONTRACT)
    assert contract.inputs == ("x", "weight") and contract.outputs == ("y",)
    assert contract.features == (FEATURE,)
    assert contract_boundary_issues(CONTRACT, inputs, {"y": {"dtype": dtype, "shape": [2, 3]}}) == []


def test_scaled_fp8_contract_rejects_invalid_operands():
    inputs = operands()
    assert contract_input_issues(CONTRACT, {**inputs, "bias": {"dtype": "float32", "shape": [3]}})
    for name in ("x", "weight"):
        invalid = [
            None,
            {"dtype": "float32", "shape": [2, 5]},
            {**inputs[name], "dtype": "int8"},
            {**inputs[name], "shape": [2, 6]},
            record(spec((1, 2, 5))),
            record(spec((2, 6))),
            record(QuantizationSpec(logical_shape=(2, 5), scale_value_id=10)),
        ]
        for bad in invalid:
            assert contract_input_issues(CONTRACT, {**inputs, name: bad})
        assert contract_input_issues(CONTRACT, {key: value for key, value in inputs.items() if key != name})


@pytest.mark.parametrize("output", [
    {"dtype": "int8", "shape": [2, 3]},
    {"dtype": "float32", "shape": [2, 4]},
    {"dtype": "float32", "shape": [2, 3], "quantization": {}},
])
def test_scaled_fp8_contract_rejects_invalid_outputs(output):
    assert contract_boundary_issues(CONTRACT, operands(), {"y": output})


def test_contract_requirements_and_preflight_require_contract_and_both_operand_tokens():
    inputs = operands()
    inputs["weight"] = operands("per_block")["weight"]
    manifest = {"inputs": [{"name": name, **item} for name, item in inputs.items()],
                "outputs": [{"name": "y", "dtype": "float32", "shape": [2, 3], "stride": []}], "nodes": []}
    requirements = contract_requirements(manifest, CONTRACT)
    tokens = sorted([FEATURE, feature(spec()), feature(spec(scheme=SCHEMES[1], granularity="per_block"))])
    assert requirements["features"] == tokens
    assert requirements["dtypes"] == ["float32", "float8_e4m3fn", "float8_e5m2"]
    for scheme in SCHEMES:
        for granularity in GRANULARITIES:
            assert f"quantization/{scheme}/{granularity}" in QUANTIZATION_FEATURES & FEATURE_VOCABULARY
    assert FEATURE in QUANTIZATION_FEATURES & FEATURE_VOCABULARY
    for missing in [None, *tokens]:
        capabilities = AdapterCapabilities.from_dict({
            "device_types": ["cpu"], "dtypes": requirements["dtypes"], "max_rank": 2,
            "contracts": [CONTRACT], "features": [token for token in tokens if token != missing],
        })
        issues = capabilities.contract_incompatibilities(CONTRACT, requirements)
        if missing is None:
            assert issues == []
        else:
            assert any(issue.get("required") == missing for issue in issues), issues


@pytest.mark.parametrize("descriptor", [
    spec((1, 2, 4, 8), SCHEMES[1]),
    spec((1, 2, 4, 8), granularity="per_axis", axis=0),
    spec((1, 2, 4, 8), granularity="per_axis", axis=3),
    spec((1, 2, 4, 8), granularity="per_group", axis=2, group_size=2),
    spec((2, 8), granularity="per_block"),
])
def test_new_descriptor_support_does_not_relax_kv_restrictions(descriptor):
    cache = tensor(np.zeros(descriptor.logical_shape), descriptor.storage_dtype)
    with pytest.raises(QuantizationError, match="affine-int8|axis|rank 4"):
        new = tensor(np.zeros((1, 2, 1, 8)))
        quantized_append_reference(cache, cache, new, new, np.array(0, np.int32),
                                   descriptor, descriptor,
                                   values={10: tensor(np.ones(descriptor.parameter_shape))})
