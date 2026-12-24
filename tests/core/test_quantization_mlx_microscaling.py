"""MLX microscaling ABI, reference math, helpers, and contracts."""

from __future__ import annotations

import json

import numpy as np
import pytest

import inferref.quantization as quantization_package
from inferref.contracts import (
    contract_boundary_issues,
    contract_input_issues,
    contract_requirements,
    get_contract,
)
from inferref.contracts.schema import FEATURE_VOCABULARY
from inferref.quantization import (
    FP4_E2M1_TABLE,
    QuantizationError,
    QuantizationSpec,
    decode_e8m0_scale,
    dequantize,
    dequantize_affine,
    dequantize_mlx_microscaling,
    linear_int4_bf16_reference,
    linear_int4_reference,
    mlx_mxfp4_linear_w4a16,
    mlx_mxfp4_linear_w4a16_bf16,
    mlx_mxfp8_linear_w8a16,
    mlx_mxfp8_linear_w8a16_bf16,
    mlx_nvfp4_linear_w4a16,
    mlx_nvfp4_linear_w4a16_bf16,
    quantize_affine,
)
from inferref.quantization.artifacts import (
    QUANTIZATION_FEATURES,
    feature,
    validate_registry,
)
from inferref.quantization.reference import validate_parameters
from inferref.quantization.spec import (
    MLX_MICROSCALING_GROUP_SIZE,
    MLX_MICROSCALING_SCALE_DTYPES,
    MLX_MICROSCALING_SCHEMES,
)
from inferref.tensor import codec
from inferref.tensor.dtype_numpy import (
    bfloat16_bytes_to_float32,
    float8_bytes_to_float32,
    float32_to_bfloat16_bytes,
)

MICROSCALING_FEATURE = "quantization/mlx-microscaling/v1"
SCHEMES = tuple(MLX_MICROSCALING_SCHEMES.items())
EXPECTED_FP4_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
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


def _spec(
    scheme: str = "mlx-mxfp4/v1",
    shape: tuple[int, ...] | None = None,
    *,
    axis: int = 1,
    group_size: int | None = None,
    scale_id: int = 10,
    global_id: int | None = None,
) -> QuantizationSpec:
    fixed = MLX_MICROSCALING_GROUP_SIZE[scheme]
    if shape is None:
        shape = (2, fixed * 2)
    return QuantizationSpec(
        logical_shape=shape,
        scale_value_id=scale_id,
        global_scale_value_id=global_id,
        scheme=scheme,
        storage_dtype=MLX_MICROSCALING_SCHEMES[scheme],
        granularity="per_group",
        axis=axis,
        group_size=fixed if group_size is None else group_size,
    )


def _scale_tensor(spec: QuantizationSpec, values):
    return _raw_tensor(
        values,
        MLX_MICROSCALING_SCALE_DTYPES[spec.scheme],
        spec.parameter_shape,
    )


def _global_tensor(value: float):
    return _raw_tensor(value, "float32", ())


def _bits(array: np.ndarray) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    if not arr.flags.c_contiguous:
        arr = arr.copy()
    return arr.view(np.uint32)


def test_fp4_table_and_e8m0_scale_decoding_are_exact() -> None:
    assert FP4_E2M1_TABLE == EXPECTED_FP4_TABLE
    assert len(FP4_E2M1_TABLE) == 16
    assert np.signbit(np.float32(FP4_E2M1_TABLE[8]))
    assert not np.signbit(np.float32(FP4_E2M1_TABLE[0]))

    raw = np.asarray([0, 1, 126, 127, 128, 254], dtype=np.uint8)
    decoded = decode_e8m0_scale(raw)
    assert decoded.dtype == np.float32
    assert decoded.shape == raw.shape
    assert list(_bits(decoded)) == [
        0x00400000,
        0x00800000,
        0x3F000000,
        0x3F800000,
        0x40000000,
        0x7F000000,
    ]
    scalar = decode_e8m0_scale(np.asarray(0, dtype=np.uint8))
    assert scalar.shape == ()
    assert int(_bits(scalar)) == 0x00400000

    with pytest.raises(QuantizationError, match="0xFF"):
        decode_e8m0_scale(np.asarray([0x00, 0xFF], dtype=np.uint8))
    with pytest.raises(QuantizationError, match="uint8"):
        decode_e8m0_scale(np.asarray([1, 2], dtype=np.int16))


def test_microscaling_scheme_constants_match_freeze() -> None:
    assert MLX_MICROSCALING_SCHEMES == {
        "mlx-mxfp4/v1": "uint4",
        "mlx-mxfp8/v1": "float8_e4m3fn",
        "mlx-nvfp4/v1": "uint4",
    }
    assert MLX_MICROSCALING_GROUP_SIZE == {
        "mlx-mxfp4/v1": 32,
        "mlx-mxfp8/v1": 32,
        "mlx-nvfp4/v1": 16,
    }
    assert MLX_MICROSCALING_SCALE_DTYPES == {
        "mlx-mxfp4/v1": "uint8",
        "mlx-mxfp8/v1": "uint8",
        "mlx-nvfp4/v1": "float8_e4m3fn",
    }


@pytest.mark.parametrize(("scheme", "storage"), SCHEMES)
def test_microscaling_descriptor_roundtrip_shape_dependencies_and_range(
    scheme: str, storage: str
) -> None:
    spec = _spec(scheme)
    assert spec.storage_dtype == storage
    assert spec.granularity == "per_group"
    assert spec.group_size == MLX_MICROSCALING_GROUP_SIZE[scheme]
    assert spec.parameter_shape == (2, 2)
    assert spec.zero_point_value_id is None
    assert spec.bias_value_id is None
    assert spec.codebook_value_id is None
    assert spec.codebook is None
    assert spec.block_shape is None
    assert spec.code_range == ((0, 15) if storage == "uint4" else (0, 255))

    document = spec.to_dict()
    assert "bias_value_id" not in document
    assert document["zero_point_value_id"] is None
    if scheme == "mlx-nvfp4/v1":
        assert spec.dependencies == (10,)
        assert "global_scale_value_id" not in document
    else:
        assert spec.dependencies == (10,)
        assert "global_scale_value_id" not in document
    assert QuantizationSpec.from_dict(json.loads(json.dumps(document))) == spec

    axis_zero = _spec(scheme, (MLX_MICROSCALING_GROUP_SIZE[scheme] * 2, 3), axis=0)
    assert axis_zero.parameter_shape == (2, 3)

    nvfp4_global = _spec("mlx-nvfp4/v1", global_id=13)
    assert nvfp4_global.dependencies == (10, 13)
    global_document = nvfp4_global.to_dict()
    assert global_document["global_scale_value_id"] == 13
    assert QuantizationSpec.from_dict(global_document) == nvfp4_global


def test_global_scale_only_on_nvfp4_and_emitted_only_when_set() -> None:
    for scheme in ("mlx-mxfp4/v1", "mlx-mxfp8/v1"):
        with pytest.raises(QuantizationError, match="mlx-nvfp4/v1"):
            _spec(scheme, global_id=13)
        document = _spec(scheme).to_dict()
        with pytest.raises(QuantizationError, match="unknown"):
            QuantizationSpec.from_dict({**document, "global_scale_value_id": 13})

    nvfp4 = _spec("mlx-nvfp4/v1")
    assert "global_scale_value_id" not in nvfp4.to_dict()
    document = nvfp4.to_dict()
    assert QuantizationSpec.from_dict({**document, "global_scale_value_id": 13}).global_scale_value_id == 13
    with pytest.raises(QuantizationError, match="non-negative integer"):
        QuantizationSpec.from_dict({**document, "global_scale_value_id": None})
    for bad in (-1, True, 1.0, "13"):
        with pytest.raises(QuantizationError):
            QuantizationSpec.from_dict({**document, "global_scale_value_id": bad})
    with pytest.raises(QuantizationError, match="distinct"):
        _spec("mlx-nvfp4/v1", global_id=10)
    with pytest.raises(QuantizationError, match="distinct"):
        QuantizationSpec.from_dict(
            {**document, "global_scale_value_id": document["scale_value_id"]}
        )

    # Non-microscaling descriptors stay byte-identical and reject the new field.
    int8 = QuantizationSpec(logical_shape=(2, 5), scale_value_id=10)
    assert "global_scale_value_id" not in int8.to_dict()
    with pytest.raises(QuantizationError, match="unknown"):
        QuantizationSpec.from_dict({**int8.to_dict(), "global_scale_value_id": 13})
    mlx_affine = QuantizationSpec(
        logical_shape=(2, 64),
        scale_value_id=10,
        bias_value_id=13,
        scheme="mlx-affine-uint4/v1",
        storage_dtype="uint4",
        granularity="per_group",
        axis=1,
        group_size=32,
    )
    assert "global_scale_value_id" not in mlx_affine.to_dict()
    with pytest.raises(QuantizationError, match="unknown"):
        QuantizationSpec.from_dict({**mlx_affine.to_dict(), "global_scale_value_id": 14})


@pytest.mark.parametrize(("scheme", "storage"), SCHEMES)
def test_microscaling_descriptor_rejects_invalid_fields(
    scheme: str, storage: str
) -> None:
    fixed = MLX_MICROSCALING_GROUP_SIZE[scheme]
    shape = (2, fixed * 2)
    base = {
        "logical_shape": shape,
        "scale_value_id": 10,
        "scheme": scheme,
        "storage_dtype": storage,
        "granularity": "per_group",
        "axis": 1,
        "group_size": fixed,
    }
    invalid = [
        {"storage_dtype": "uint8" if storage != "uint8" else "uint4"},
        {"compute_dtype": "float16"},
        {"rounding": "none"},
        {"saturation": "none"},
        {"granularity": "per_tensor"},
        {"granularity": "per_axis"},
        {"axis": None},
        {"axis": -1},
        {"axis": True},
        {"axis": 2},
        {"group_size": None},
        {"group_size": fixed * 2},
        {"group_size": True},
        {"group_size": float(fixed)},
        {"logical_shape": (2, fixed * 2 + 1)},
        {"logical_shape": (2, 0)},
        {"logical_shape": [2, fixed * 2]},
        {"bias_value_id": 13},
        {"zero_point_value_id": 11},
        {"codebook_value_id": 12},
        {"codebook": "custom/v1"},
        {"block_shape": (1, fixed)},
        {"scale_value_id": -1},
        {"scale_value_id": True},
    ]
    if scheme != "mlx-nvfp4/v1":
        invalid.append({"global_scale_value_id": 13})
    for overrides in invalid:
        with pytest.raises(QuantizationError):
            QuantizationSpec(**{**base, **overrides})

    document = _spec(scheme).to_dict()
    for field in document:
        with pytest.raises(QuantizationError, match="missing"):
            QuantizationSpec.from_dict(
                {key: value for key, value in document.items() if key != field}
            )
    with pytest.raises(QuantizationError, match="unknown"):
        QuantizationSpec.from_dict({**document, "bias_value_id": 13})
    with pytest.raises(QuantizationError, match="unknown"):
        QuantizationSpec.from_dict({**document, "extra": 1})


def test_dequantize_mlx_microscaling_mxfp4_is_bit_exact() -> None:
    spec = _spec("mlx-mxfp4/v1", (1, 32))
    codes = (np.arange(32, dtype=np.uint8) % 16).reshape(1, 32)
    codes_view = _codes_tensor(codes, "uint4")

    scale = _scale_tensor(spec, np.full(spec.parameter_shape, 127, dtype=np.uint8))
    result = dequantize(codes_view, spec, values={10: scale})
    expected = np.asarray(EXPECTED_FP4_TABLE * 2, dtype=np.float32).reshape(1, 32)
    np.testing.assert_array_equal(_bits(result), _bits(expected))
    assert np.signbit(result[0, 8])

    scale_zero = _scale_tensor(spec, np.zeros(spec.parameter_shape, dtype=np.uint8))
    result_zero = dequantize_mlx_microscaling(
        codes_view, spec, values={10: scale_zero}
    )
    assert int(_bits(result_zero)[0, 2]) == 0x00400000
    assert int(_bits(result_zero)[0, 8]) == 0x80000000

    small_codes = (np.arange(32, dtype=np.uint8) % 2).reshape(1, 32)
    scale_254 = _scale_tensor(spec, np.full(spec.parameter_shape, 254, dtype=np.uint8))
    result_large = dequantize(
        _codes_tensor(small_codes, "uint4"), spec, values={10: scale_254}
    )
    assert int(_bits(result_large)[0, 1]) == 0x7E800000

    overflow_codes = np.zeros((1, 32), dtype=np.uint8)
    overflow_codes[0, 0] = 4
    with pytest.raises(QuantizationError, match="overflow in float32"):
        dequantize(
            _codes_tensor(overflow_codes, "uint4"),
            spec,
            values={10: scale_254},
        )

    bad_scale = _scale_tensor(spec, np.full(spec.parameter_shape, 0xFF, dtype=np.uint8))
    with pytest.raises(QuantizationError, match="0xFF"):
        dequantize(codes_view, spec, values={10: bad_scale})


def test_dequantize_mlx_microscaling_mxfp4_axis_zero_groups() -> None:
    spec = _spec("mlx-mxfp4/v1", (64, 3), axis=0)
    codes = (np.arange(64 * 3, dtype=np.uint8) % 16).reshape(64, 3)
    scale_values = np.asarray(
        [[127, 128, 126], [126, 127, 128]], dtype=np.uint8
    )
    scale = _scale_tensor(spec, scale_values)
    result = dequantize_mlx_microscaling(
        _codes_tensor(codes, "uint4"), spec, values={10: scale}
    )
    scale_f32 = decode_e8m0_scale(scale_values)
    expanded = np.repeat(scale_f32, 32, axis=0)
    expected = np.asarray(EXPECTED_FP4_TABLE, dtype=np.float32)[codes] * expanded
    np.testing.assert_array_equal(_bits(result), _bits(expected))


def test_dequantize_mlx_microscaling_mxfp8_is_bit_exact() -> None:
    spec = _spec("mlx-mxfp8/v1", (1, 32))
    codes = np.resize(FP8_FINITE_CODES, 32).reshape(1, 32)
    codes_view = _codes_tensor(codes, "float8_e4m3fn")
    scale = _scale_tensor(spec, np.full(spec.parameter_shape, 127, dtype=np.uint8))
    result = dequantize(codes_view, spec, values={10: scale})
    expected = float8_bytes_to_float32(codes, "float8_e4m3fn")
    np.testing.assert_array_equal(_bits(result), _bits(expected))
    assert result[0, 0] == 0.0
    assert result[0, 1] == 1.0
    assert result[0, 5] == 448.0
    assert result[0, 8] == 2.0**-9
    assert np.signbit(result[0, 7])

    scale_zero = _scale_tensor(spec, np.zeros(spec.parameter_shape, dtype=np.uint8))
    result_zero = dequantize(codes_view, spec, values={10: scale_zero})
    assert int(_bits(result_zero)[0, 1]) == 0x00400000

    for bad in (0x7F, 0xFF):
        bad_codes = np.zeros((1, 32), dtype=np.uint8)
        bad_codes[0, 0] = bad
        with pytest.raises(QuantizationError, match="FP8 E4M3 codes"):
            dequantize(
                _codes_tensor(bad_codes, "float8_e4m3fn"),
                spec,
                values={10: scale},
            )
    bad_scale = _scale_tensor(spec, np.full(spec.parameter_shape, 0xFF, dtype=np.uint8))
    with pytest.raises(QuantizationError, match="0xFF"):
        dequantize(codes_view, spec, values={10: bad_scale})

    large_codes = np.full((1, 32), 0x7E, dtype=np.uint8)
    large_scale = _scale_tensor(spec, np.full(spec.parameter_shape, 254, dtype=np.uint8))
    with pytest.raises(QuantizationError, match="overflow in float32"):
        dequantize(
            _codes_tensor(large_codes, "float8_e4m3fn"),
            spec,
            values={10: large_scale},
        )


def test_dequantize_mlx_microscaling_nvfp4_without_and_with_global_scale() -> None:
    spec = _spec("mlx-nvfp4/v1", (1, 16))
    codes = np.arange(16, dtype=np.uint8).reshape(1, 16)
    codes_view = _codes_tensor(codes, "uint4")
    scale = _scale_tensor(spec, np.full(spec.parameter_shape, 0x38, dtype=np.uint8))
    result = dequantize(codes_view, spec, values={10: scale})
    expected = np.asarray(EXPECTED_FP4_TABLE, dtype=np.float32).reshape(1, 16)
    np.testing.assert_array_equal(_bits(result), _bits(expected))
    assert np.signbit(result[0, 8])

    for bad in (0x7F, 0xFF):
        bad_scale = _scale_tensor(
            spec, np.full(spec.parameter_shape, bad, dtype=np.uint8)
        )
        with pytest.raises(QuantizationError, match="FP8 E4M3 scale"):
            dequantize(codes_view, spec, values={10: bad_scale})

    global_spec = _spec("mlx-nvfp4/v1", (1, 16), global_id=13)
    fp4 = np.asarray(EXPECTED_FP4_TABLE, dtype=np.float32)
    scale32 = float8_bytes_to_float32(
        np.asarray([[0x38]], dtype=np.uint8), "float8_e4m3fn"
    ).reshape(1, 1)
    subnormal = np.nextafter(np.float32(0.0), np.float32(1.0))
    for global_value in (
        np.float32(3.0),
        np.float32(-2.5),
        np.float32(0.0),
        np.float32(subnormal),
    ):
        values = {
            10: _scale_tensor(global_spec, np.asarray([[0x38]], dtype=np.uint8)),
            13: _global_tensor(float(global_value)),
        }
        result = dequantize(codes_view, global_spec, values=values)
        inv = np.float32(np.float32(global_value) / np.float32(448.0 * 6.0))
        scaled = np.asarray(scale32 * inv, dtype=np.float32)
        expected = np.asarray(fp4.reshape(1, 16) * scaled, dtype=np.float32)
        np.testing.assert_array_equal(_bits(result), _bits(expected))

    for bad_global in (
        _global_tensor(float("nan")),
        _global_tensor(float("inf")),
        _global_tensor(float("-inf")),
    ):
        with pytest.raises(QuantizationError, match="finite"):
            dequantize(
                codes_view,
                global_spec,
                values={
                    10: _scale_tensor(global_spec, np.asarray([[0x38]], dtype=np.uint8)),
                    13: bad_global,
                },
            )

    with pytest.raises(QuantizationError, match="missing global scale value ID 13"):
        dequantize(
            codes_view,
            global_spec,
            values={10: _scale_tensor(global_spec, np.asarray([[0x38]], dtype=np.uint8))},
        )
    with pytest.raises(QuantizationError, match="global scale"):
        dequantize(
            codes_view,
            global_spec,
            values={
                10: _scale_tensor(global_spec, np.asarray([[0x38]], dtype=np.uint8)),
                13: _raw_tensor(np.asarray(3.0, dtype=np.float16), "float16", ()),
            },
        )
    with pytest.raises(QuantizationError, match="global scale"):
        dequantize(
            codes_view,
            global_spec,
            values={
                10: _scale_tensor(global_spec, np.asarray([[0x38]], dtype=np.uint8)),
                13: _raw_tensor(np.asarray([3.0], dtype=np.float32), "float32", (1,)),
            },
        )


def test_validate_parameters_microscaling_dispatch_and_rejections() -> None:
    spec = _spec("mlx-mxfp4/v1", (2, 64))
    scale = _scale_tensor(spec, np.asarray([[127, 0], [1, 254]], dtype=np.uint8))
    expanded, inv = validate_parameters(spec, {10: scale})
    assert inv is None
    assert expanded.shape == spec.logical_shape
    assert expanded.dtype == np.float32
    expected_scale = decode_e8m0_scale(
        np.asarray([[127, 0], [1, 254]], dtype=np.uint8)
    )
    np.testing.assert_array_equal(
        expanded,
        np.broadcast_to(expected_scale[:, :, None], (2, 2, 32)).reshape(2, 64),
    )

    nvfp4 = _spec("mlx-nvfp4/v1", (2, 32), global_id=13)
    nvfp4_scale = _scale_tensor(nvfp4, np.asarray([[0x38, 0x40], [0xB8, 0x3C]], dtype=np.uint8))
    expanded_nvfp4, inv_nvfp4 = validate_parameters(
        nvfp4, {10: nvfp4_scale, 13: _global_tensor(3.0)}
    )
    assert expanded_nvfp4.shape == nvfp4.logical_shape
    assert inv_nvfp4 is not None
    assert int(_bits(np.asarray(inv_nvfp4, dtype=np.float32).reshape(()))) == int(
        _bits(np.asarray(np.float32(3.0) / np.float32(448.0 * 6.0), dtype=np.float32))
    )

    bad_scale = _scale_tensor(spec, np.full(spec.parameter_shape, 0xFF, dtype=np.uint8))
    with pytest.raises(QuantizationError, match="0xFF"):
        validate_parameters(spec, {10: bad_scale})
    wrong_scale_shape = _raw_tensor(
        np.ones((4,), dtype=np.uint8), "uint8", (4,)
    )
    with pytest.raises(QuantizationError, match="scale"):
        validate_parameters(spec, {10: wrong_scale_shape})
    wrong_scale_dtype = _raw_tensor(
        np.ones(spec.parameter_shape, dtype=np.float32), "float32", spec.parameter_shape
    )
    with pytest.raises(QuantizationError, match="scale"):
        validate_parameters(spec, {10: wrong_scale_dtype})

    with pytest.raises(QuantizationError, match="MLX microscaling"):
        dequantize_mlx_microscaling(
            _codes_tensor(np.zeros((1, 32), dtype=np.uint8), "uint4"),
            QuantizationSpec(logical_shape=(1, 32), scale_value_id=10),
            values={},
        )
    with pytest.raises(QuantizationError, match="not defined for MLX microscaling"):
        quantize_affine(
            np.zeros((1, 32), dtype=np.float32), spec, values={10: scale}
        )
    for helper in (linear_int4_reference, linear_int4_bf16_reference):
        with pytest.raises(QuantizationError, match="explicit affine int4 or uint4"):
            helper(
                np.zeros((1, 64), dtype=np.float16 if helper is linear_int4_reference else np.uint16),
                _codes_tensor(np.zeros((2, 64), dtype=np.uint8), "uint4"),
                spec,
                values={10: scale},
            )
    with pytest.raises(QuantizationError, match="dequantize_mlx_microscaling"):
        dequantize_affine(
            _codes_tensor(np.zeros((2, 64), dtype=np.uint8), "uint4"),
            spec,
            values={10: scale},
        )
    # Wrong codes dtype/shape for a valid descriptor.
    with pytest.raises(QuantizationError, match="codes"):
        dequantize(
            _codes_tensor(np.zeros((2, 64), dtype=np.uint8), "uint8"),
            spec,
            values={10: scale},
        )


def _linear_values(spec: QuantizationSpec) -> dict[int, object]:
    if spec.scheme in ("mlx-mxfp4/v1", "mlx-mxfp8/v1"):
        scale_bytes = np.asarray([[127, 126], [127, 126]], dtype=np.uint8)
        return {10: _scale_tensor(spec, scale_bytes)}
    scale_bytes = np.asarray([[0x38, 0x40], [0xB8, 0x3C]], dtype=np.uint8)
    values: dict[int, object] = {10: _scale_tensor(spec, scale_bytes)}
    if spec.global_scale_value_id is not None:
        values[spec.global_scale_value_id] = _global_tensor(3.0)
    return values


def _linear_codes(spec: QuantizationSpec) -> np.ndarray:
    count = int(np.prod(spec.logical_shape))
    if spec.scheme == "mlx-mxfp8/v1":
        return np.resize(FP8_FINITE_CODES, count).reshape(spec.logical_shape)
    return (np.arange(count, dtype=np.uint8) % 16).reshape(spec.logical_shape)


@pytest.mark.parametrize(
    ("scheme", "helper", "bf16_helper"),
    [
        ("mlx-mxfp4/v1", mlx_mxfp4_linear_w4a16, mlx_mxfp4_linear_w4a16_bf16),
        ("mlx-mxfp8/v1", mlx_mxfp8_linear_w8a16, mlx_mxfp8_linear_w8a16_bf16),
        ("mlx-nvfp4/v1", mlx_nvfp4_linear_w4a16, mlx_nvfp4_linear_w4a16_bf16),
    ],
)
def test_microscaling_linear_helpers_match_float32_and_single_rounding(
    scheme: str, helper, bf16_helper
) -> None:
    spec = _spec(scheme, global_id=13 if scheme == "mlx-nvfp4/v1" else None)
    weight = _codes_tensor(_linear_codes(spec), MLX_MICROSCALING_SCHEMES[scheme])
    values = _linear_values(spec)
    weights32 = dequantize(weight, spec, values=values)

    in_features = spec.logical_shape[1]
    x32 = np.stack(
        [
            np.resize(
                np.asarray([0.5, -0.25, 1.0, 0.125], dtype=np.float32),
                in_features,
            ),
            np.resize(
                np.asarray([0.25, 0.75, -0.5, 0.5], dtype=np.float32),
                in_features,
            ),
        ]
    )
    x16 = x32.astype(np.float16)
    expected16 = (x16.astype(np.float32) @ weights32.T).astype(np.float16)
    out16 = helper(x16, weight, spec, values=values)
    assert out16.dtype == np.float16
    np.testing.assert_array_equal(out16, expected16)

    x_bf16 = float32_to_bfloat16_bytes(x32)
    expected_bf16 = float32_to_bfloat16_bytes(
        bfloat16_bytes_to_float32(x_bf16) @ weights32.T
    )
    out_bf16 = bf16_helper(x_bf16, weight, spec, values=values)
    assert out_bf16.dtype == np.uint16
    np.testing.assert_array_equal(out_bf16, expected_bf16)

    other_scheme = "mlx-mxfp8/v1" if scheme != "mlx-mxfp8/v1" else "mlx-mxfp4/v1"
    wrong_spec = _spec(other_scheme)
    with pytest.raises(QuantizationError, match="requires"):
        helper(x16, weight, wrong_spec, values=values)
    with pytest.raises(QuantizationError, match="requires"):
        bf16_helper(x_bf16, weight, wrong_spec, values=values)
    with pytest.raises(QuantizationError, match="float16"):
        helper(x_bf16, weight, spec, values=values)
    with pytest.raises(QuantizationError, match="bfloat16"):
        bf16_helper(x16, weight, spec, values=values)

    rank_one_spec = _spec(
        scheme,
        (MLX_MICROSCALING_GROUP_SIZE[scheme] * 2,),
        axis=0,
        global_id=13 if scheme == "mlx-nvfp4/v1" else None,
    )
    rank_one_codes = _linear_codes(rank_one_spec)
    rank_one_values = {
        key: (
            _global_tensor(3.0)
            if key == 13
            else _scale_tensor(
                rank_one_spec,
                np.asarray([[127, 126]], dtype=np.uint8)
                if scheme != "mlx-nvfp4/v1"
                else np.asarray([[0x38, 0x40]], dtype=np.uint8),
            )
        )
        for key in rank_one_spec.dependencies
    }
    with pytest.raises(QuantizationError, match="shape"):
        helper(
            x16,
            _codes_tensor(rank_one_codes, MLX_MICROSCALING_SCHEMES[scheme]),
            rank_one_spec,
            values=rank_one_values,
        )


def test_microscaling_linear_helpers_reject_output_overflow() -> None:
    mxfp4 = _spec("mlx-mxfp4/v1", (1, 32))
    codes = np.zeros((1, 32), dtype=np.uint8)
    codes[0, 0] = 7
    weight = _codes_tensor(codes, "uint4")
    values = {
        10: _scale_tensor(mxfp4, np.asarray([[127]], dtype=np.uint8)),
    }
    x16 = np.ones((1, 32), dtype=np.float16) * np.float16(65504.0)
    with pytest.raises(QuantizationError, match="output overflow in float16"):
        mlx_mxfp4_linear_w4a16(x16, weight, mxfp4, values=values)

    mxfp8 = _spec("mlx-mxfp8/v1", (1, 32))
    overflow_codes = np.zeros((1, 32), dtype=np.uint8)
    overflow_codes[0, 0] = 0x7E
    overflow_weight = _codes_tensor(overflow_codes, "float8_e4m3fn")
    overflow_values = {
        10: _scale_tensor(mxfp8, np.asarray([[246]], dtype=np.uint8)),
    }
    x_bf16 = float32_to_bfloat16_bytes(
        np.asarray([[1.1416015625] + [0.0] * 31], dtype=np.float32)
    )
    with pytest.raises(QuantizationError, match="output overflow in bfloat16"):
        mlx_mxfp8_linear_w8a16_bf16(
            x_bf16, overflow_weight, mxfp8, values=overflow_values
        )


def test_microscaling_lazy_exports_and_aliases() -> None:
    assert quantization_package.FP4_E2M1_TABLE == FP4_E2M1_TABLE
    assert quantization_package.decode_e8m0_scale is decode_e8m0_scale
    assert quantization_package.dequantize_mlx_microscaling is dequantize_mlx_microscaling
    assert (
        quantization_package.linear_mlx_mxfp4_w4a16_reference
        is quantization_package.mlx_mxfp4_linear_w4a16
    )
    assert (
        quantization_package.linear_mlx_mxfp4_w4a16_bf16_reference
        is quantization_package.mlx_mxfp4_linear_w4a16_bf16
    )
    assert (
        quantization_package.linear_mlx_mxfp8_w8a16_reference
        is quantization_package.mlx_mxfp8_linear_w8a16
    )
    assert (
        quantization_package.linear_mlx_mxfp8_w8a16_bf16_reference
        is quantization_package.mlx_mxfp8_linear_w8a16_bf16
    )
    assert (
        quantization_package.linear_mlx_nvfp4_w4a16_reference
        is quantization_package.mlx_nvfp4_linear_w4a16
    )
    assert (
        quantization_package.linear_mlx_nvfp4_w4a16_bf16_reference
        is quantization_package.mlx_nvfp4_linear_w4a16_bf16
    )
    expected_exports = {
        "FP4_E2M1_TABLE",
        "decode_e8m0_scale",
        "dequantize_mlx_microscaling",
        "linear_mlx_mxfp4_w4a16_reference",
        "linear_mlx_mxfp4_w4a16_bf16_reference",
        "linear_mlx_mxfp8_w8a16_reference",
        "linear_mlx_mxfp8_w8a16_bf16_reference",
        "linear_mlx_nvfp4_w4a16_reference",
        "linear_mlx_nvfp4_w4a16_bf16_reference",
        "mlx_mxfp4_linear_w4a16",
        "mlx_mxfp4_linear_w4a16_bf16",
        "mlx_mxfp8_linear_w8a16",
        "mlx_mxfp8_linear_w8a16_bf16",
        "mlx_nvfp4_linear_w4a16",
        "mlx_nvfp4_linear_w4a16_bf16",
    }
    assert expected_exports <= set(quantization_package.__all__)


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
        ("linear/mlx-mxfp4-w4a16/v1", "float16", "mlx-mxfp4/v1", "uint4"),
        ("linear/mlx-mxfp4-w4a16-bf16/v1", "bfloat16", "mlx-mxfp4/v1", "uint4"),
        ("linear/mlx-mxfp8-w8a16/v1", "float16", "mlx-mxfp8/v1", "float8_e4m3fn"),
        ("linear/mlx-mxfp8-w8a16-bf16/v1", "bfloat16", "mlx-mxfp8/v1", "float8_e4m3fn"),
        ("linear/mlx-nvfp4-w4a16/v1", "float16", "mlx-nvfp4/v1", "uint4"),
        ("linear/mlx-nvfp4-w4a16-bf16/v1", "bfloat16", "mlx-nvfp4/v1", "uint4"),
    ],
)
def test_microscaling_contracts_validate_inputs_outputs_and_requirements(
    contract_id: str, dtype: str, scheme: str, storage: str
) -> None:
    contract = get_contract(contract_id)
    assert contract is not None
    assert contract.inputs == ("x", "weight")
    assert contract.outputs == ("y",)
    assert contract.features == (MICROSCALING_FEATURE,)

    fixed = MLX_MICROSCALING_GROUP_SIZE[scheme]
    global_id = 13 if scheme == "mlx-nvfp4/v1" else None
    spec = _spec(scheme, (2, fixed * 2), global_id=global_id)
    inputs = {
        "x": _tensor_record([3, fixed * 2], dtype),
        "weight": _weight_record(spec),
    }
    outputs = {"y": _tensor_record([3, 2], dtype)}
    assert contract_input_issues(contract_id, inputs) == []
    assert contract_boundary_issues(contract_id, inputs, outputs) == []
    rank_one = {
        "x": _tensor_record([fixed * 2], dtype),
        "weight": _weight_record(spec),
    }
    assert contract_input_issues(contract_id, rank_one) == []
    assert contract_boundary_issues(
        contract_id, rank_one, {"y": _tensor_record([2], dtype)}
    ) == []

    other_scheme = "mlx-mxfp8/v1" if scheme != "mlx-mxfp8/v1" else "mlx-mxfp4/v1"
    wrong_scheme = _spec(
        other_scheme,
        (2, MLX_MICROSCALING_GROUP_SIZE[other_scheme] * 2),
    )
    activation_spec = QuantizationSpec(logical_shape=(3, fixed * 2), scale_value_id=9)
    cases = [
        ({"x": _tensor_record([3, fixed * 2], "float32")}, "x must be ordinary"),
        (
            {
                "x": {
                    **_tensor_record([3, fixed * 2], dtype),
                    "quantization": activation_spec.to_dict(),
                }
            },
            "x must be ordinary",
        ),
        ({"x": _tensor_record([], dtype)}, "x must be ordinary"),
        (
            {"x": _tensor_record([3, fixed * 2 + 1], dtype)},
            "x last dimension must equal weight in_features",
        ),
        (
            {"weight": _weight_record(wrong_scheme)},
            f"weight must use {scheme}",
        ),
        (
            {
                "weight": {
                    **_weight_record(spec),
                    "dtype": "uint4" if storage != "uint4" else "float8_e4m3fn",
                }
            },
            f"weight must use {scheme}",
        ),
        (
            {"weight": {**_weight_record(spec), "shape": [4, fixed]}},
            "weight shape must equal its quantization logical_shape",
        ),
        (
            {
                "weight": {
                    **_weight_record(spec),
                    "quantization": {**spec.to_dict(), "group_size": fixed * 2},
                }
            },
            "group_size",
        ),
        (
            {
                "weight": {
                    **_weight_record(spec),
                    "quantization": {**spec.to_dict(), "bias_value_id": 15},
                }
            },
            "unknown",
        ),
    ]
    for overrides, message in cases:
        issues = contract_input_issues(contract_id, {**inputs, **overrides})
        assert any(message in issue for issue in issues), (overrides, issues)

    for y, message in (
        (_tensor_record([3, 2], "float32"), "y must be ordinary"),
        (
            {
                **_tensor_record([3, 2], dtype),
                "quantization": activation_spec.to_dict(),
            },
            "y must be ordinary",
        ),
        (_tensor_record([3, 3], dtype), "y shape must equal"),
        (_tensor_record([3], dtype), "y shape must equal"),
    ):
        issues = contract_boundary_issues(contract_id, inputs, {"y": y})
        assert any(message in issue for issue in issues), (y, issues)

    parameters = [
        {
            "value_id": 10,
            "dtype": MLX_MICROSCALING_SCALE_DTYPES[scheme],
            "shape": list(spec.parameter_shape),
            "stride": [],
        }
    ]
    if global_id is not None:
        parameters.append(
            {"value_id": global_id, "dtype": "float32", "shape": [], "stride": []}
        )
    manifest = {
        "inputs": [
            {"name": "x", **inputs["x"]},
            {"name": "weight", **inputs["weight"]},
        ],
        "outputs": [{"name": "y", **outputs["y"]}],
        "quantization_parameters": parameters,
        "nodes": [],
    }
    requirements = contract_requirements(manifest, contract_id)
    assert set(requirements["features"]) == {
        f"quantization/{scheme}/per_group",
        MICROSCALING_FEATURE,
    }
    assert dtype in requirements["dtypes"]
    assert storage in requirements["dtypes"]
    assert MLX_MICROSCALING_SCALE_DTYPES[scheme] in requirements["dtypes"]


def test_microscaling_capabilities_and_registry_validation() -> None:
    tokens = (
        MICROSCALING_FEATURE,
        "quantization/mlx-mxfp4/v1/per_group",
        "quantization/mlx-mxfp8/v1/per_group",
        "quantization/mlx-nvfp4/v1/per_group",
        "moe/mlx-switch-linear/v1",
    )
    for token in tokens:
        assert token in FEATURE_VOCABULARY
    for token in tokens[:-1]:
        assert token in QUANTIZATION_FEATURES

    for scheme, storage in SCHEMES:
        fixed = MLX_MICROSCALING_GROUP_SIZE[scheme]
        global_id = 13 if scheme == "mlx-nvfp4/v1" else None
        spec = _spec(scheme, (2, fixed * 2), global_id=global_id)
        assert feature(spec) == f"quantization/{scheme}/per_group"
        scale_dtype = MLX_MICROSCALING_SCALE_DTYPES[scheme]
        records = [
            {
                "id": 1,
                "dtype": storage,
                "shape": list(spec.logical_shape),
                "quantization": spec.to_dict(),
            },
            {"id": 10, "dtype": scale_dtype, "shape": list(spec.parameter_shape)},
        ]
        expected_parameters = (10,)
        if global_id is not None:
            records.append({"id": global_id, "dtype": "float32", "shape": []})
            expected_parameters = (10, global_id)
        closure = validate_registry(records)
        assert closure.quantized_ids == (1,)
        assert closure.parameter_ids == expected_parameters

        with pytest.raises(QuantizationError, match=f"expected {scale_dtype}"):
            validate_registry(
                [
                    records[0],
                    {
                        "id": 10,
                        "dtype": "float32",
                        "shape": list(spec.parameter_shape),
                    },
                    *records[2:],
                ]
            )
        with pytest.raises(QuantizationError, match="expected"):
            validate_registry(
                [
                    records[0],
                    {"id": 10, "dtype": scale_dtype, "shape": [2, 4]},
                    *records[2:],
                ]
            )
        if global_id is not None:
            with pytest.raises(QuantizationError, match="expected float32"):
                validate_registry(
                    [
                        *records[:2],
                        {"id": global_id, "dtype": "float16", "shape": []},
                    ]
                )
            with pytest.raises(QuantizationError, match="expected float32"):
                validate_registry(
                    [
                        *records[:2],
                        {"id": global_id, "dtype": "float32", "shape": [1]},
                    ]
                )


def test_microscaling_weights_rejected_by_legacy_affine_w4a16_contract() -> None:
    spec = _spec("mlx-mxfp4/v1", (2, 64))
    issues = contract_input_issues(
        "linear/affine-w4a16/v1",
        {
            "x": _tensor_record([2, 64], "float16"),
            "weight": _weight_record(spec),
        },
    )
    assert any("weight must be affine INT4/UINT4" in issue for issue in issues)
