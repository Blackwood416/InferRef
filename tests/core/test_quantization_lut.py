"""LUT-Q2/Q4 descriptors, codebook dequantization and W2A16 reference tests."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from inferref.quantization import (
    QuantizationError,
    QuantizationSpec,
    dequantize,
    dequantize_lut,
    linear_lut_q2_bf16_reference,
    linear_lut_q2_reference,
    quantization_fingerprint,
)
from inferref.tensor import codec, pack_subbyte
from inferref.tensor.dtype_numpy import (
    bfloat16_bytes_to_float32,
    float32_to_bfloat16_bytes,
)


def tensor(data, dtype="float32"):
    array = np.asarray(data, dtype=dtype)
    return codec.decode(
        codec.encode(
            dtype=dtype,
            shape=array.shape,
            stride=codec.contiguous_stride(array.shape),
            payload=array.tobytes(),
        )
    )


def packed_tensor(data, dtype):
    carrier = "int8" if dtype == "int2" else "uint8"
    array = np.asarray(data, dtype=carrier)
    return codec.decode(
        codec.encode(
            dtype=dtype,
            shape=array.shape,
            stride=codec.contiguous_stride(array.shape),
            payload=pack_subbyte(array, dtype),
        )
    )


def lut_spec(
    shape=(2, 3),
    *,
    scheme="lut-q2/v1",
    granularity="per_block",
    group_size=3,
    codebook="custom-q2/v1",
    scale_value_id=10,
    codebook_value_id=11,
):
    storage = "uint2" if scheme == "lut-q2/v1" else "uint4"
    return QuantizationSpec(
        logical_shape=shape,
        scale_value_id=scale_value_id,
        codebook_value_id=codebook_value_id,
        scheme=scheme,
        storage_dtype=storage,
        codebook=codebook,
        granularity=granularity,
        group_size=group_size,
        rounding="none",
        saturation="none",
    )


@pytest.mark.parametrize(
    ("scheme", "storage", "length"),
    [("lut-q2/v1", "uint2", 4), ("lut-q4/v1", "uint4", 16)],
)
@pytest.mark.parametrize(
    ("granularity", "shape", "group_size", "parameter_shape"),
    [
        ("per_block", (2, 3), 3, (2,)),
        ("per_group", (2, 5), 4, (3,)),
        ("per_group", (2, 3), 1, (6,)),
    ],
)
def test_lut_descriptor_roundtrip_parameter_shape_and_identity(
    scheme, storage, length, granularity, shape, group_size, parameter_shape
):
    spec = lut_spec(
        shape,
        scheme=scheme,
        granularity=granularity,
        group_size=group_size,
        codebook="dflash2-q2/v1" if scheme == "lut-q2/v1" else "custom-q4/v1",
    )
    assert spec.storage_dtype == storage
    assert spec.codebook_length == length
    assert spec.parameter_shape == parameter_shape
    assert spec.dependencies == (10, 11)
    document = json.loads(json.dumps(spec.to_dict()))
    assert set(document) >= {"codebook_value_id", "codebook"}
    assert QuantizationSpec.from_dict(document) == spec


def _lut_kwargs(**overrides):
    kwargs = {
        "logical_shape": (2, 3),
        "scale_value_id": 10,
        "codebook_value_id": 11,
        "scheme": "lut-q2/v1",
        "storage_dtype": "uint2",
        "codebook": "custom-q2/v1",
        "granularity": "per_block",
        "group_size": 3,
        "rounding": "none",
        "saturation": "none",
    }
    kwargs.update(overrides)
    return kwargs


@pytest.mark.parametrize(
    "overrides",
    [
        {"scheme": "lut-q3/v1"},
        {"scheme": "unknown/v1"},
        {"scheme": 1},
        {"storage_dtype": "uint4"},
        {"storage_dtype": "int2"},
        {"storage_dtype": "uint8"},
        {"compute_dtype": "float16"},
        {"rounding": "nearest_even"},
        {"saturation": "clamp"},
        {"codebook_value_id": None},
        {"codebook_value_id": True},
        {"codebook_value_id": -1},
        {"codebook_value_id": 10},
        {"codebook": ""},
        {"codebook": "   "},
        {"codebook": None},
        {"codebook": 123},
        {"codebook": ["custom-q2/v1"]},
        {"zero_point_value_id": 12},
        {"granularity": "per_tensor"},
        {"granularity": "per_axis"},
        {"granularity": "blockwise"},
        {"axis": 0},
        {"axis": -1},
        {"group_size": 0},
        {"group_size": -1},
        {"group_size": None},
        {"group_size": True},
        {"group_size": 2**63},
        {"logical_shape": [2, 3]},
        {"logical_shape": (True,)},
        {"logical_shape": (-1,)},
        {"scale_value_id": -1},
        {"scale_value_id": True},
    ],
)
def test_lut_descriptor_rejects_invalid_fields(overrides):
    with pytest.raises(QuantizationError):
        QuantizationSpec(**_lut_kwargs(**overrides))


def test_lut_q4_descriptor_requires_uint4_and_nonempty_codebook():
    spec = lut_spec(
        (2, 3), scheme="lut-q4/v1", codebook="custom-q4/v1", group_size=3
    )
    assert spec.storage_dtype == "uint4"
    assert spec.codebook_length == 16
    with pytest.raises(QuantizationError):
        QuantizationSpec(**_lut_kwargs(scheme="lut-q4/v1", storage_dtype="uint2", codebook="custom-q4/v1"))
    with pytest.raises(QuantizationError):
        QuantizationSpec(**_lut_kwargs(scheme="lut-q4/v1", storage_dtype="uint4", codebook=""))


def test_lut_from_dict_is_strict_about_codebook_fields():
    spec = lut_spec()
    document = spec.to_dict()
    for field in ("codebook_value_id", "codebook"):
        with pytest.raises(QuantizationError, match="missing"):
            QuantizationSpec.from_dict({k: v for k, v in document.items() if k != field})
    extra = dict(document)
    extra["extra"] = {}
    with pytest.raises(QuantizationError, match="unknown"):
        QuantizationSpec.from_dict(extra)
    affine = QuantizationSpec(logical_shape=(2,), scale_value_id=1).to_dict()
    with pytest.raises(QuantizationError, match="unknown"):
        QuantizationSpec.from_dict({**affine, "codebook_value_id": 2, "codebook": "custom-q2/v1"})
    for field, value in (
        ("format", "inferref-trace"),
        ("format_version", "1.1"),
        ("logical_shape", "2"),
    ):
        broken = dict(document)
        broken[field] = value
        with pytest.raises(QuantizationError):
            QuantizationSpec.from_dict(broken)


def test_lut_q2_dequantizes_per_block_with_cross_row_scales():
    spec = lut_spec((2, 3), granularity="per_block", group_size=3)
    codes = packed_tensor([[0, 1, 2], [3, 2, 1]], "uint2")
    codebook = np.array([0.5, -1.25, 2.0, 3.5], dtype=np.float32)
    scales = np.array([0.25, 2.0], dtype=np.float32)
    params = {10: tensor(scales), 11: tensor(codebook)}
    actual = dequantize(codes, spec, values=params)
    expected = np.array(
        [[0.125, -0.3125, 0.5], [7.0, 4.0, -2.5]], dtype=np.float32
    )
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)


def test_lut_q2_per_block_scale_crosses_row_boundary():
    spec = lut_spec((2, 3), granularity="per_block", group_size=4)
    assert spec.parameter_shape == (2,)
    codes = packed_tensor([[0, 1, 2], [3, 0, 1]], "uint2")
    codebook = np.array([1.0, 2.0, -0.5, 4.0], dtype=np.float32)
    scales = np.array([0.5, 2.0], dtype=np.float32)
    params = {10: tensor(scales), 11: tensor(codebook)}
    actual = dequantize(codes, spec, values=params)
    expected = np.array(
        [[0.5, 1.0, -0.25], [2.0, 2.0, 4.0]], dtype=np.float32
    )
    np.testing.assert_array_equal(actual, expected)


def test_lut_q2_dequantizes_per_group_flattened_odd_tail():
    spec = lut_spec((2, 5), granularity="per_group", group_size=4)
    assert spec.parameter_shape == (3,)
    codes = packed_tensor([[0, 1, 2, 3, 0], [1, 2, 3, 0, 1]], "uint2")
    codebook = np.array([1.0, 2.0, -0.5, 4.0], dtype=np.float32)
    scales = np.array([0.5, 2.0, 4.0], dtype=np.float32)
    params = {10: tensor(scales), 11: tensor(codebook)}
    actual = dequantize(codes, spec, values=params)
    expected = np.array(
        [[0.5, 1.0, -0.25, 2.0, 2.0], [4.0, -1.0, 8.0, 4.0, 8.0]],
        dtype=np.float32,
    )
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)


def test_lut_q2_dequantizes_every_code_value():
    spec = lut_spec((4,), granularity="per_block", group_size=4)
    codes = packed_tensor([0, 1, 2, 3], "uint2")
    codebook = np.array([0.5, -1.25, 2.0, 3.5], dtype=np.float32)
    params = {10: tensor(np.array([2.0], dtype=np.float32)), 11: tensor(codebook)}
    actual = dequantize_lut(codes, spec, values=params)
    np.testing.assert_array_equal(actual, np.array([1.0, -2.5, 4.0, 7.0], dtype=np.float32))


def test_lut_q4_dequantizes_all_sixteen_codes_and_flattened_blocks():
    spec = lut_spec((4, 4), scheme="lut-q4/v1", granularity="per_group", group_size=8, codebook="custom-q4/v1")
    assert spec.parameter_shape == (2,)
    codes = packed_tensor(np.arange(16, dtype=np.uint8).reshape(4, 4), "uint4")
    codebook = (np.arange(16, dtype=np.float32) - 8) * 0.25
    scales = np.array([0.5, 2.0], dtype=np.float32)
    params = {10: tensor(scales), 11: tensor(codebook)}
    actual = dequantize(codes, spec, values=params)
    flat = codes.data.reshape(-1)
    groups = np.arange(flat.size, dtype=np.int64) // 8
    expected = (codebook[flat] * scales[groups]).reshape(4, 4).astype(np.float32)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("scheme,storage,bad_code", [("lut-q2/v1", "uint2", 4), ("lut-q4/v1", "uint4", 16)])
def test_lut_dequantization_rejects_out_of_range_codes(scheme, storage, bad_code):
    spec = lut_spec((1,), scheme=scheme, group_size=1, codebook="custom/v1")
    codes = packed_tensor([0], storage)
    codes.data = np.array([bad_code], dtype=np.uint8)
    params = {
        10: tensor(np.array([1.0], dtype=np.float32)),
        11: tensor(np.arange(spec.codebook_length, dtype=np.float32)),
    }
    with pytest.raises(QuantizationError, match="outside storage range"):
        dequantize(codes, spec, values=params)


def test_lut_dequantization_rejects_nonfinite_and_wrong_parameters():
    spec = lut_spec((4,), group_size=4)
    codes = packed_tensor([0, 1, 2, 3], "uint2")
    codebook = np.array([0.5, -1.25, 2.0, 3.5], dtype=np.float32)
    good = {10: tensor(np.array([1.0], dtype=np.float32)), 11: tensor(codebook)}
    for scale in (np.nan, np.inf, -np.inf):
        with pytest.raises(QuantizationError, match="finite"):
            dequantize(codes, spec, values={10: tensor(np.array([scale], dtype=np.float32)), 11: good[11]})
    for bad_entry in (np.nan, np.inf, -np.inf):
        bad_book = codebook.copy()
        bad_book[1] = np.float32(bad_entry)
        with pytest.raises(QuantizationError, match="finite"):
            dequantize(codes, spec, values={10: good[10], 11: tensor(bad_book)})
    for params, message in (
        ({10: good[10]}, "missing codebook"),
        ({11: good[11]}, "missing block scale"),
        ({10: tensor(np.ones(2, dtype=np.float32)), 11: good[11]}, "block scale must have"),
        ({10: tensor(np.ones(1), "float16"), 11: good[11]}, "block scale must have"),
        ({10: good[10], 11: tensor(np.ones(3, dtype=np.float32))}, "codebook must have"),
        ({10: good[10], 11: tensor(np.ones(4), "float16")}, "codebook must have"),
    ):
        with pytest.raises(QuantizationError, match=message):
            dequantize(codes, spec, values=params)
    with pytest.raises(QuantizationError, match="LUT codes must have"):
        dequantize(packed_tensor([0, 1, 2, 3], "uint4"), spec, values=good)


def test_lut_dequantization_rejects_float32_overflow():
    spec = lut_spec((1,), group_size=1)
    codes = packed_tensor([0], "uint2")
    params = {
        10: tensor(np.array([np.finfo(np.float32).max], dtype=np.float32)),
        11: tensor(np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)),
    }
    with pytest.raises(QuantizationError, match="overflow"):
        dequantize(codes, spec, values=params)


def test_lut_dequantize_dispatch_requires_lut_scheme():
    affine = QuantizationSpec(logical_shape=(4,), scale_value_id=1)
    codes = tensor([0, 1, 2, 3], "int8")
    with pytest.raises(QuantizationError, match="lut-q2/v1 or lut-q4/v1"):
        dequantize_lut(codes, affine, values={1: tensor(1.0)})


def test_lut_codebook_identity_is_explicit_and_fingerprinted():
    spec_a = lut_spec((2, 2), group_size=4, codebook="custom-q2/v1")
    spec_b = lut_spec((2, 2), group_size=4, codebook="dflash2-q2/v1")
    codes = packed_tensor([[0, 1], [2, 3]], "uint2")
    params = {
        10: tensor(np.array([1.0], dtype=np.float32)),
        11: tensor(np.array([0.5, -1.25, 2.0, 3.5], dtype=np.float32)),
    }
    first = quantization_fingerprint(codes, spec_a, values=params)
    assert first != quantization_fingerprint(codes, spec_b, values=params)
    np.testing.assert_array_equal(
        dequantize(codes, spec_a, values=params),
        dequantize(codes, spec_b, values=params),
    )


def test_linear_lut_q2_reference_float16_and_bf16_parity():
    spec = lut_spec((2, 4), granularity="per_block", group_size=4)
    codes = packed_tensor([[0, 1, 2, 3], [3, 2, 1, 0]], "uint2")
    codebook = np.array([0.5, -1.0, 2.0, 4.0], dtype=np.float32)
    scales = np.array([1.0, 0.5], dtype=np.float32)
    params = {10: tensor(scales), 11: tensor(codebook)}
    source = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float16)
    expected = np.array([[20.5, 3.5]], dtype=np.float32)
    output = linear_lut_q2_reference(source, codes, spec, values=params)
    assert output.dtype == np.float16
    np.testing.assert_array_equal(output, expected.astype(np.float16))
    bf16_source = float32_to_bfloat16_bytes(np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32))
    bf16_output = linear_lut_q2_bf16_reference(bf16_source, codes, spec, values=params)
    assert bf16_output.dtype == np.uint16
    np.testing.assert_array_equal(
        bfloat16_bytes_to_float32(bf16_output),
        expected,
    )
    with pytest.raises(QuantizationError, match="lut-q2/v1"):
        linear_lut_q2_reference(
            source,
            codes,
            lut_spec((2, 4), scheme="lut-q4/v1", group_size=4, codebook="custom-q4/v1"),
            values=params,
        )


def test_lut_core_import_path_is_torch_free():
    code = '''
import sys
import numpy as np
from inferref.ir.dtypes import dtype_bits, dtype_code
assert dtype_code("int2") == 20
assert dtype_code("uint2") == 21
assert dtype_bits("int2") == 2
from inferref.tensor import pack_subbyte, unpack_subbyte
payload = pack_subbyte(np.array([0, 1, 2, 3], dtype=np.uint8), "uint2")
assert payload == b"\\xe4"
assert unpack_subbyte(payload, "uint2", 4).tolist() == [0, 1, 2, 3]
from inferref.quantization import (
    QuantizationSpec,
    dequantize_lut,
    linear_lut_q2_bf16_reference,
    linear_lut_q2_reference,
)
spec = QuantizationSpec(
    logical_shape=(4,), scale_value_id=1, codebook_value_id=2,
    scheme="lut-q2/v1", storage_dtype="uint2", codebook="custom-q2/v1",
    granularity="per_block", group_size=4, rounding="none", saturation="none",
)
assert spec.codebook_length == 4
assert "torch" not in sys.modules
'''
    subprocess.run([sys.executable, "-c", code], check=True)
