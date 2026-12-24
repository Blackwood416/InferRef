"""Offline MLX affine/microscaling importer tests (contract D7/D5)."""

from __future__ import annotations

import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from inferref.quantization import (
    QuantizationError,
    QuantizationSpec,
    dequantize,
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
    mlx_mxfp4_linear_w4a16,
    mlx_mxfp4_linear_w4a16_bf16,
    mlx_mxfp8_linear_w8a16,
    mlx_mxfp8_linear_w8a16_bf16,
    mlx_nvfp4_linear_w4a16,
    mlx_nvfp4_linear_w4a16_bf16,
)
from inferref.quantization.importers import (
    ImportedQuantization,
    _finalize,
    import_mlx_affine_linear_testcase,
    import_mlx_affine_weight,
    import_mlx_microscaling_linear_testcase,
    import_mlx_microscaling_weight,
    unpack_mlx_uint32_weight,
)
from inferref.quantization.importers.mlx import read_safetensors
from inferref.quantization.spec import (
    MLX_AFFINE_BITS,
    MLX_MICROSCALING_GROUP_SIZE,
    MLX_MICROSCALING_SCALE_DTYPES,
    MLX_MICROSCALING_SCHEMES,
)
from inferref.tensor import codec
from inferref.tensor.dtype_numpy import bfloat16_bytes_to_float32
from inferref.testcase.extract import ExtractedTestcase, ExtractionError
from inferref.testcase.validate import validate_testcase

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "quantization_importers"


def _load_builders():
    spec = importlib.util.spec_from_file_location(
        "quantization_importer_fixtures", FIXTURE_ROOT / "builders.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builders = _load_builders()

LINEAR_HELPERS = {
    (2, "float16"): ("linear/mlx-affine-w2a16/v1", mlx_affine_linear_w2a16),
    (2, "bfloat16"): ("linear/mlx-affine-w2a16-bf16/v1", mlx_affine_linear_w2a16_bf16),
    (3, "float16"): ("linear/mlx-affine-w3a16/v1", mlx_affine_linear_w3a16),
    (3, "bfloat16"): ("linear/mlx-affine-w3a16-bf16/v1", mlx_affine_linear_w3a16_bf16),
    (4, "float16"): ("linear/mlx-affine-w4a16/v1", mlx_affine_linear_w4a16),
    (4, "bfloat16"): ("linear/mlx-affine-w4a16-bf16/v1", mlx_affine_linear_w4a16_bf16),
    (5, "float16"): ("linear/mlx-affine-w5a16/v1", mlx_affine_linear_w5a16),
    (5, "bfloat16"): ("linear/mlx-affine-w5a16-bf16/v1", mlx_affine_linear_w5a16_bf16),
    (6, "float16"): ("linear/mlx-affine-w6a16/v1", mlx_affine_linear_w6a16),
    (6, "bfloat16"): ("linear/mlx-affine-w6a16-bf16/v1", mlx_affine_linear_w6a16_bf16),
    (8, "float16"): ("linear/mlx-affine-w8a16/v1", mlx_affine_linear_w8a16),
    (8, "bfloat16"): ("linear/mlx-affine-w8a16-bf16/v1", mlx_affine_linear_w8a16_bf16),
}

MLX_STORAGE_DTYPES = {
    2: "uint2",
    3: "uint8",
    4: "uint4",
    5: "uint8",
    6: "uint8",
    8: "uint8",
}

MICROSCALING_LINEAR_HELPERS = {
    ("mxfp4", "float16"): (
        "linear/mlx-mxfp4-w4a16/v1",
        mlx_mxfp4_linear_w4a16,
    ),
    ("mxfp4", "bfloat16"): (
        "linear/mlx-mxfp4-w4a16-bf16/v1",
        mlx_mxfp4_linear_w4a16_bf16,
    ),
    ("mxfp8", "float16"): (
        "linear/mlx-mxfp8-w8a16/v1",
        mlx_mxfp8_linear_w8a16,
    ),
    ("mxfp8", "bfloat16"): (
        "linear/mlx-mxfp8-w8a16-bf16/v1",
        mlx_mxfp8_linear_w8a16_bf16,
    ),
    ("nvfp4", "float16"): (
        "linear/mlx-nvfp4-w4a16/v1",
        mlx_nvfp4_linear_w4a16,
    ),
    ("nvfp4", "bfloat16"): (
        "linear/mlx-nvfp4-w4a16-bf16/v1",
        mlx_nvfp4_linear_w4a16_bf16,
    ),
}

MICROSCALING_MODES = ("mxfp4", "mxfp8", "nvfp4")


def _codes_view(codes: np.ndarray, storage_dtype: str):
    array = np.asarray(codes, dtype=np.uint8)
    if storage_dtype in ("uint2", "uint4"):
        payload = codec.pack_subbyte(array, storage_dtype)
    else:
        payload = array.tobytes()
    return codec.decode(
        codec.encode(
            dtype=storage_dtype,
            shape=array.shape,
            stride=codec.contiguous_stride(array.shape),
            payload=payload,
        )
    )


def _parameter_view(array: np.ndarray):
    if array.dtype == np.dtype("uint16"):
        dtype_name = "bfloat16"
    elif array.dtype == np.dtype("float16"):
        dtype_name = "float16"
    else:
        dtype_name = "float32"
    contiguous = np.ascontiguousarray(array)
    return codec.decode(
        codec.encode(
            dtype=dtype_name,
            shape=contiguous.shape,
            stride=codec.contiguous_stride(contiguous.shape),
            payload=contiguous.tobytes(),
        )
    )


def _dequantize_item(item: ImportedQuantization) -> np.ndarray:
    values = {
        value_id: _parameter_view(item.parameters[value_id])
        for value_id in item.spec.dependencies
    }
    return dequantize(
        _codes_view(item.codes, item.spec.storage_dtype),
        item.spec,
        values=values,
    )


def _linear_output(item: ImportedQuantization, x: np.ndarray, x_dtype: str) -> np.ndarray:
    bits = MLX_AFFINE_BITS[item.spec.scheme]
    _, helper = LINEAR_HELPERS[(bits, x_dtype)]
    values = {
        value_id: _parameter_view(item.parameters[value_id])
        for value_id in item.spec.dependencies
    }
    return helper(
        x,
        _codes_view(item.codes, item.spec.storage_dtype),
        item.spec,
        values=values,
    )


def _input_x(x_dtype: str, shape: tuple[int, ...] = (2, 64)) -> np.ndarray:
    values = (
        np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape) % 11 - 5
    ) / np.float32(8.0)
    if x_dtype == "float16":
        return values.astype(np.float16)
    return builders.float32_to_bfloat16_carrier(values)


def _raw_tensor_view(array: np.ndarray, dtype_name: str):
    contiguous = np.ascontiguousarray(array).reshape(array.shape)
    return codec.decode(
        codec.encode(
            dtype=dtype_name,
            shape=contiguous.shape,
            stride=codec.contiguous_stride(contiguous.shape),
            payload=contiguous.tobytes(),
        )
    )


def _microscaling_values(item: ImportedQuantization) -> dict[int, object]:
    values: dict[int, object] = {}
    for value_id in item.spec.dependencies:
        if value_id == item.spec.scale_value_id:
            values[value_id] = _raw_tensor_view(
                item.parameters[value_id],
                MLX_MICROSCALING_SCALE_DTYPES[item.spec.scheme],
            )
        elif value_id == item.spec.global_scale_value_id:
            values[value_id] = _raw_tensor_view(
                item.parameters[value_id], "float32"
            )
        else:  # pragma: no cover
            raise AssertionError("unexpected microscaling dependency")
    return values


def _dequantize_microscaling_item(item: ImportedQuantization) -> np.ndarray:
    return dequantize(
        _codes_view(item.codes, item.spec.storage_dtype),
        item.spec,
        values=_microscaling_values(item),
    )


def _microscaling_linear_output(
    item: ImportedQuantization, x: np.ndarray, x_dtype: str
) -> np.ndarray:
    mode = item.spec.scheme.removeprefix("mlx-").removesuffix("/v1")
    _, helper = MICROSCALING_LINEAR_HELPERS[(mode, x_dtype)]
    return helper(
        x,
        _codes_view(item.codes, item.spec.storage_dtype),
        item.spec,
        values=_microscaling_values(item),
    )


# -- unpacking --------------------------------------------------------------


def test_unpack_mlx_uint32_weight_lsb_first_vectors() -> None:
    words4 = np.array([[0x01234567, 0xFEDCBA98]], dtype=np.uint32)
    unpacked4 = unpack_mlx_uint32_weight(words4, bits=4)
    assert unpacked4.dtype == np.dtype("uint8")
    assert unpacked4.shape == (1, 16)
    assert unpacked4.flags.c_contiguous
    np.testing.assert_array_equal(
        unpacked4[0],
        np.array(
            [7, 6, 5, 4, 3, 2, 1, 0, 8, 9, 10, 11, 12, 13, 14, 15],
            dtype=np.uint8,
        ),
    )

    words8 = np.array([[0x44332211, 0x88776655]], dtype=np.uint32)
    unpacked8 = unpack_mlx_uint32_weight(words8, bits=8)
    assert unpacked8.dtype == np.dtype("uint8")
    assert unpacked8.shape == (1, 8)
    assert unpacked8.flags.c_contiguous
    np.testing.assert_array_equal(
        unpacked8[0],
        np.array([0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88], dtype=np.uint8),
    )

    one_dimensional = unpack_mlx_uint32_weight(
        np.array([0xFFFFFFFF], dtype=np.uint32), bits=4
    )
    assert one_dimensional.shape == (8,)
    np.testing.assert_array_equal(one_dimensional, np.full(8, 15, dtype=np.uint8))

    three_dimensional = unpack_mlx_uint32_weight(
        np.zeros((2, 1, 2), dtype=np.uint32), bits=8
    )
    assert three_dimensional.shape == (2, 1, 8)
    assert three_dimensional.dtype == np.dtype("uint8")


def test_unpack_mlx_uint32_weight_two_bit_lsb_first_vectors() -> None:
    words2 = np.array([[0xE4E4E4E4, 0x1B1B1B1B]], dtype=np.uint32)
    unpacked2 = unpack_mlx_uint32_weight(words2, bits=2)
    assert unpacked2.dtype == np.dtype("uint8")
    assert unpacked2.shape == (1, 32)
    assert unpacked2.flags.c_contiguous
    np.testing.assert_array_equal(
        unpacked2[0],
        np.array([0, 1, 2, 3] * 4 + [3, 2, 1, 0] * 4, dtype=np.uint8),
    )


def _pack_stream_words(codes: np.ndarray, bits: int) -> np.ndarray:
    """Reference little-endian bit-stream packing for non-power-of-two widths."""
    raw = bytearray()
    if bits == 3:
        for start in range(0, len(codes), 8):
            value = sum(int(codes[start + i]) << (3 * i) for i in range(8))
            raw += bytes((value & 0xFF, (value >> 8) & 0xFF, (value >> 16) & 0xFF))
    elif bits == 5:
        for start in range(0, len(codes), 8):
            value = sum(int(codes[start + i]) << (5 * i) for i in range(8))
            raw += bytes((value >> (8 * i)) & 0xFF for i in range(5))
    else:
        for start in range(0, len(codes), 4):
            value = sum(int(codes[start + i]) << (6 * i) for i in range(4))
            raw += bytes((value & 0xFF, (value >> 8) & 0xFF, (value >> 16) & 0xFF))
    return np.frombuffer(bytes(raw), dtype="<u4").astype(np.uint32).reshape(1, -1)


@pytest.mark.parametrize(
    ("bits", "codes"),
    [
        (3, np.array([(i * 5 + 1) % 8 for i in range(32)], dtype=np.uint8)),
        (5, np.array([(i * 7 + 3) % 32 for i in range(32)], dtype=np.uint8)),
        (6, np.array([(i * 11 + 5) % 64 for i in range(32)], dtype=np.uint8)),
    ],
)
def test_unpack_mlx_uint32_weight_bitstream_vectors(bits, codes) -> None:
    words = _pack_stream_words(codes, bits)
    assert words.dtype == np.dtype("uint32")
    unpacked = unpack_mlx_uint32_weight(words, bits=bits)
    assert unpacked.dtype == np.dtype("uint8")
    assert unpacked.shape == (1, 32)
    assert unpacked.flags.c_contiguous
    np.testing.assert_array_equal(unpacked[0], codes)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_unpack_mlx_uint32_weight_never_mutates_input(bits) -> None:
    rng = np.random.default_rng(1000 + bits)
    words = rng.integers(0, 2**32, size=(4, 15), dtype=np.uint32)
    snapshot = words.copy()
    unpacked = unpack_mlx_uint32_weight(words, bits=bits)
    np.testing.assert_array_equal(words, snapshot)
    assert not np.shares_memory(unpacked, words)
    assert unpacked.dtype == np.dtype("uint8")
    assert unpacked.flags.c_contiguous
    assert unpacked.min() >= 0 and unpacked.max() <= (1 << bits) - 1


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_unpack_mlx_uint32_weight_handles_non_contiguous_input(bits) -> None:
    rng = np.random.default_rng(2000 + bits)
    base = rng.integers(0, 2**32, size=(8, 45), dtype=np.uint32)
    snapshot = base.copy()
    non_contiguous = base[::2, ::3]
    assert not non_contiguous.flags.c_contiguous
    unpacked = unpack_mlx_uint32_weight(non_contiguous, bits=bits)
    expected = _naive_unpack(np.ascontiguousarray(non_contiguous), bits=bits)
    assert unpacked.shape == expected.shape
    assert unpacked.flags.c_contiguous
    np.testing.assert_array_equal(unpacked, expected)
    np.testing.assert_array_equal(base, snapshot)


def _naive_unpack(packed: np.ndarray, bits: int) -> np.ndarray:
    """Independent row-by-row reference decoder for all MLX affine widths."""
    if bits in (2, 4, 8):
        pack_factor = 32 // bits
        shifts = np.arange(pack_factor, dtype=np.uint32) * np.uint32(bits)
        mask = np.uint32((1 << bits) - 1)
        codes = ((packed[..., None] >> shifts) & mask).astype(np.uint8)
        return codes.reshape(*packed.shape[:-1], packed.shape[-1] * pack_factor)
    leading = packed.shape[:-1]
    last = (packed.shape[-1] * 32) // bits
    if packed.size == 0:
        return np.zeros((*leading, last), dtype=np.uint8)
    rows = packed.reshape(-1, packed.shape[-1])
    decoded_rows: list[list[int]] = []
    for row in rows:
        raw = row.astype("<u4").tobytes()
        values: list[int] = []
        if bits == 3:
            for offset in range(0, len(raw), 3):
                val = raw[offset] | (raw[offset + 1] << 8) | (raw[offset + 2] << 16)
                values.extend((val >> (3 * i)) & 0x7 for i in range(8))
        elif bits == 5:
            for offset in range(0, len(raw), 5):
                val = sum(raw[offset + j] << (8 * j) for j in range(5))
                values.extend((val >> (5 * i)) & 0x1F for i in range(8))
        else:
            for offset in range(0, len(raw), 3):
                val = raw[offset] | (raw[offset + 1] << 8) | (raw[offset + 2] << 16)
                values.extend((val >> (6 * i)) & 0x3F for i in range(4))
        decoded_rows.append(values)
    result = np.array(decoded_rows, dtype=np.uint8)
    if not leading:
        return result[0]
    return result.reshape(*leading, len(decoded_rows[0]))


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_unpack_mlx_uint32_weight_chunked_matches_naive(
    monkeypatch, bits, group_size
) -> None:
    import inferref.quantization.importers.mlx as mlx_importer

    columns = (2 * group_size * bits) // 32
    row_bytes = columns * 4
    out_row_bytes = 2 * group_size
    chunk_bytes = 2 * max(row_bytes, out_row_bytes)
    monkeypatch.setattr(mlx_importer, "_UNPACK_CHUNK_BYTES", chunk_bytes)
    assert chunk_bytes // max(row_bytes, out_row_bytes) == 2
    chunk_sizes: list[int] = []
    if bits not in (2, 4, 8):
        original = mlx_importer._unpack_lsb_bitstream

        def recording(chunk, chunk_bits, codes_per_row):
            chunk_sizes.append(chunk.shape[0])
            return original(chunk, chunk_bits, codes_per_row)

        monkeypatch.setattr(mlx_importer, "_unpack_lsb_bitstream", recording)
    rng = np.random.default_rng(bits * 1000 + group_size)
    words = rng.integers(0, 2**32 - 1, size=(37, columns), dtype=np.uint32)
    shapes = (
        (columns,),
        (37, columns),
        (5, 7, columns),
    )
    for shape in shapes:
        if len(shape) == 1:
            packed = words[0]
        elif len(shape) == 2:
            packed = words
        else:
            packed = words[: 5 * 7].reshape(shape)
        snapshot = packed.copy()
        chunk_sizes.clear()
        unpacked = unpack_mlx_uint32_weight(packed, bits=bits)
        if bits not in (2, 4, 8):
            # chunk_rows is 2, so multi-row shapes use full 2-row chunks and
            # end with a one-row partial chunk.
            if len(shape) == 1:
                assert chunk_sizes == [1]
            else:
                assert chunk_sizes[0] == 2
                assert chunk_sizes[-1] == 1
                assert len(chunk_sizes) == ((37 + 1) // 2 if len(shape) == 2 else (35 + 1) // 2)
        expected = _naive_unpack(packed, bits=bits)
        assert unpacked.shape == expected.shape
        assert unpacked.dtype == np.dtype("uint8")
        assert unpacked.flags.c_contiguous
        np.testing.assert_array_equal(unpacked, expected)
        np.testing.assert_array_equal(packed, snapshot)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("shape", [(3, 0), (0, 15)])
def test_unpack_mlx_uint32_weight_zero_length_shapes(bits, shape) -> None:
    packed = np.zeros(shape, dtype=np.uint32)
    unpacked = unpack_mlx_uint32_weight(packed, bits=bits)
    expected = _naive_unpack(packed, bits=bits)
    assert unpacked.shape == expected.shape
    assert unpacked.dtype == np.dtype("uint8")
    assert unpacked.flags.c_contiguous
    np.testing.assert_array_equal(unpacked, expected)


@pytest.mark.parametrize(
    ("bits", "packed_last"),
    [(3, 1), (3, 2), (5, 1), (5, 2), (5, 3), (6, 1), (6, 2)],
)
def test_unpack_mlx_uint32_weight_rejects_misaligned_packed_last(
    bits, packed_last
) -> None:
    packed = np.zeros((2, packed_last), dtype=np.uint32)
    with pytest.raises(QuantizationError, match="aligned|divisible"):
        unpack_mlx_uint32_weight(packed, bits=bits)


@pytest.mark.parametrize("bits", [1, 7, 16, True, False, 4.0, "4", None])
def test_unpack_mlx_uint32_weight_rejects_invalid_bits(bits) -> None:
    with pytest.raises(QuantizationError):
        unpack_mlx_uint32_weight(np.zeros((1, 2), dtype=np.uint32), bits=bits)


@pytest.mark.parametrize(
    "packed",
    [
        np.zeros((1, 2), dtype=np.int32),
        np.zeros((1, 2), dtype=np.int64),
        np.zeros((1, 2), dtype=np.uint8),
        np.zeros((1, 2), dtype=np.float32),
        np.uint32(1),
        [1, 2, 3],
        None,
    ],
)
def test_unpack_mlx_uint32_weight_rejects_bad_inputs(packed) -> None:
    with pytest.raises(QuantizationError):
        unpack_mlx_uint32_weight(packed, bits=4)


# -- weight import ----------------------------------------------------------


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("scale_dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("bias_dtype", ["float32", "float16", "bfloat16"])
def test_import_mlx_affine_weight_projects_all_layouts_and_parameter_dtypes(
    bits, group_size, scale_dtype, bias_dtype
) -> None:
    fixture = builders.mlx_affine_fixture(
        bits=bits,
        group_size=group_size,
        out_features=2,
        in_features=256,
        scale_dtype=scale_dtype,
        bias_dtype=bias_dtype,
    )
    snapshots = {
        key: fixture[key].copy()
        for key in ("weight", "scales", "biases")
    }
    item = import_mlx_affine_weight(
        fixture["weight"],
        fixture["scales"],
        fixture["biases"],
        bits=bits,
        group_size=group_size,
        scale_value_id=10,
        bias_value_id=13,
    )
    assert isinstance(item, ImportedQuantization)
    spec = item.spec
    assert spec.scheme == f"mlx-affine-uint{bits}/v1"
    assert spec.storage_dtype == MLX_STORAGE_DTYPES[bits]
    assert spec.granularity == "per_group"
    assert spec.axis == 1
    assert spec.group_size == group_size
    assert spec.logical_shape == (2, 256)
    assert spec.parameter_shape == (2, 256 // group_size)
    assert spec.compute_dtype == "float32"
    assert spec.rounding == "nearest_even"
    assert spec.saturation == "clamp"
    assert spec.zero_point_value_id is None
    assert spec.codebook_value_id is None
    assert spec.codebook is None
    assert spec.block_shape is None
    assert spec.scale_value_id == 10
    assert spec.bias_value_id == 13
    assert spec.dependencies == (10, 13)
    assert QuantizationSpec.from_dict(
        json.loads(json.dumps(spec.to_dict()))
    ) == spec
    assert item.codes.dtype == np.dtype("uint8")
    np.testing.assert_array_equal(item.codes, fixture["codes"])
    scale = item.parameters[10]
    bias = item.parameters[13]
    expected_dtype = {
        "float32": np.dtype("float32"),
        "float16": np.dtype("float16"),
        "bfloat16": np.dtype("uint16"),
    }
    assert scale.dtype == expected_dtype[scale_dtype]
    assert bias.dtype == expected_dtype[bias_dtype]
    np.testing.assert_array_equal(scale, fixture["scales"])
    np.testing.assert_array_equal(bias, fixture["biases"])
    np.testing.assert_array_equal(_dequantize_item(item), fixture["dequant"])
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(fixture[key], snapshot)
    # Results are owned copies, not views into the source arrays.
    item.codes[0, 0] = 0
    item.parameters[10][0, 0] = 0
    item.parameters[13][0, 0] = 0
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(fixture[key], snapshot)


def test_import_mlx_affine_weight_accepts_nonpositive_scales() -> None:
    fixture = builders.mlx_affine_fixture(bits=4, group_size=32)
    scales = fixture["scales_f32"].copy()
    scales[0, 0] = 0.0
    scales[1, 1] = -0.5
    item = import_mlx_affine_weight(
        fixture["weight"],
        scales,
        fixture["biases"],
        bits=4,
        group_size=32,
        scale_value_id=10,
        bias_value_id=13,
    )
    np.testing.assert_array_equal(item.parameters[10], scales)
    indices = np.arange(64) // 32
    expected = (
        fixture["codes"].astype(np.float32) * scales[:, indices]
        + fixture["biases_f32"][:, indices]
    )
    np.testing.assert_array_equal(_dequantize_item(item), expected)


@pytest.mark.parametrize(
    ("bits", "group_size"),
    [(2, 32), (3, 32), (5, 32), (5, 64), (5, 128), (6, 128), (8, 128)],
)
def test_import_mlx_affine_weight_infers_bits_and_group_size_when_unambiguous(
    bits, group_size
) -> None:
    fixture = builders.mlx_affine_fixture(
        bits=bits, group_size=group_size, out_features=1, in_features=256
    )
    for kwargs in (
        {"bits": bits},
        {"group_size": group_size},
        {},
    ):
        item = import_mlx_affine_weight(
            fixture["weight"],
            fixture["scales"],
            fixture["biases"],
            scale_value_id=10,
            bias_value_id=13,
            **kwargs,
        )
        assert item.spec.scheme == f"mlx-affine-uint{bits}/v1"
        assert item.spec.group_size == group_size
        np.testing.assert_array_equal(item.codes, fixture["codes"])


@pytest.mark.parametrize(
    ("bits", "group_size"),
    [
        (2, 64),
        (4, 32),
        (2, 128),
        (4, 64),
        (8, 32),
        (3, 64),
        (6, 32),
        (3, 128),
        (6, 64),
        (4, 128),
        (8, 64),
    ],
)
def test_import_mlx_affine_weight_rejects_ambiguous_inference(bits, group_size) -> None:
    fixture = builders.mlx_affine_fixture(
        bits=bits, group_size=group_size, out_features=1, in_features=256
    )
    with pytest.raises(QuantizationError, match="ambiguous"):
        import_mlx_affine_weight(
            fixture["weight"],
            fixture["scales"],
            fixture["biases"],
            scale_value_id=10,
            bias_value_id=13,
        )


@pytest.mark.parametrize(
    ("bits", "group_size"),
    [
        (2, 64),
        (4, 32),
        (2, 128),
        (4, 64),
        (8, 32),
        (3, 64),
        (6, 32),
        (3, 128),
        (6, 64),
        (4, 128),
        (8, 64),
    ],
)
def test_import_mlx_affine_weight_explicit_resolves_ambiguous_inference(
    bits, group_size
) -> None:
    fixture = builders.mlx_affine_fixture(
        bits=bits, group_size=group_size, out_features=1, in_features=256
    )
    for kwargs in (
        {"bits": bits},
        {"group_size": group_size},
        {"bits": bits, "group_size": group_size},
    ):
        item = import_mlx_affine_weight(
            fixture["weight"],
            fixture["scales"],
            fixture["biases"],
            scale_value_id=10,
            bias_value_id=13,
            **kwargs,
        )
        assert item.spec.scheme == f"mlx-affine-uint{bits}/v1"
        assert item.spec.group_size == group_size
        np.testing.assert_array_equal(item.codes, fixture["codes"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bits": 4, "group_size": 64},
        {"bits": 8, "group_size": 32},
        {"bits": 8, "group_size": 64},
        {"bits": 4, "group_size": 128},
        {"bits": 2, "group_size": 32},
        {"bits": 3, "group_size": 32},
        {"bits": 5, "group_size": 32},
        {"bits": 6, "group_size": 64},
    ],
)
def test_import_mlx_affine_weight_rejects_explicit_layout_disagreement(kwargs) -> None:
    fixture = builders.mlx_affine_fixture(
        bits=4, group_size=32, out_features=1, in_features=64
    )
    with pytest.raises(QuantizationError, match="explicit"):
        import_mlx_affine_weight(
            fixture["weight"],
            fixture["scales"],
            fixture["biases"],
            scale_value_id=10,
            bias_value_id=13,
            **kwargs,
        )


@pytest.mark.parametrize("bits", [1, 7, 16, True, "4", 4.0])
def test_import_mlx_affine_weight_rejects_unsupported_bits(bits) -> None:
    fixture = builders.mlx_affine_fixture(bits=4, group_size=32)
    with pytest.raises(QuantizationError):
        import_mlx_affine_weight(
            fixture["weight"],
            fixture["scales"],
            fixture["biases"],
            bits=bits,
            group_size=32,
            scale_value_id=10,
            bias_value_id=13,
        )


@pytest.mark.parametrize("packed_last", [1, 2, 5, 7])
def test_import_mlx_affine_weight_rejects_unmatched_packed_shapes(packed_last) -> None:
    weight = np.zeros((4, packed_last), dtype=np.uint32)
    scales = np.ones((4, 2), dtype=np.float32)
    biases = np.zeros((4, 2), dtype=np.float32)
    with pytest.raises(QuantizationError):
        import_mlx_affine_weight(
            weight,
            scales,
            biases,
            scale_value_id=10,
            bias_value_id=13,
        )
    with pytest.raises(QuantizationError, match="explicit"):
        import_mlx_affine_weight(
            weight,
            scales,
            biases,
            bits=4,
            group_size=32,
            scale_value_id=10,
            bias_value_id=13,
        )


@pytest.mark.parametrize("bits", [3, 5, 6])
def test_import_mlx_affine_weight_rejects_misaligned_explicit_bits(bits) -> None:
    weight = np.zeros((4, 1), dtype=np.uint32)
    scales = np.ones((4, 1), dtype=np.float32)
    biases = np.zeros((4, 1), dtype=np.float32)
    with pytest.raises(QuantizationError, match="explicit"):
        import_mlx_affine_weight(
            weight,
            scales,
            biases,
            bits=bits,
            group_size=32,
            scale_value_id=10,
            bias_value_id=13,
        )


def test_import_mlx_affine_weight_packed_last_12_ambiguity_is_resolvable() -> None:
    weight = np.zeros((4, 12), dtype=np.uint32)
    scales = np.ones((4, 2), dtype=np.float32)
    biases = np.zeros((4, 2), dtype=np.float32)
    with pytest.raises(QuantizationError, match="ambiguous"):
        import_mlx_affine_weight(
            weight,
            scales,
            biases,
            scale_value_id=10,
            bias_value_id=13,
        )
    for kwargs, expected in (
        ({"bits": 3}, (3, 64)),
        ({"group_size": 32}, (6, 32)),
        ({"bits": 6, "group_size": 32}, (6, 32)),
    ):
        item = import_mlx_affine_weight(
            weight,
            scales,
            biases,
            scale_value_id=10,
            bias_value_id=13,
            **kwargs,
        )
        expected_bits, expected_group = expected
        assert item.spec.scheme == f"mlx-affine-uint{expected_bits}/v1"
        assert item.spec.storage_dtype == MLX_STORAGE_DTYPES[expected_bits]
        assert item.spec.group_size == expected_group
        assert item.spec.logical_shape == (
            4,
            weight.shape[-1] * 32 // expected_bits,
        )
        assert item.codes.shape == item.spec.logical_shape


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_import_mlx_affine_weight_supports_batched_leading_dimensions(bits) -> None:
    fixture = builders.mlx_affine_fixture(
        bits=bits, group_size=32, out_features=2, in_features=64
    )
    weight = np.stack([fixture["weight"], fixture["weight"][::-1]], axis=0)
    scales = np.stack([fixture["scales"], fixture["scales"][::-1]], axis=0)
    biases = np.stack([fixture["biases"], fixture["biases"][::-1]], axis=0)
    item = import_mlx_affine_weight(
        weight,
        scales,
        biases,
        bits=bits,
        group_size=32,
        scale_value_id=10,
        bias_value_id=13,
    )
    assert item.spec.logical_shape == (2, 2, 64)
    assert item.spec.axis == 2
    assert item.spec.parameter_shape == (2, 2, 2)
    assert item.codes.shape == (2, 2, 64)
    np.testing.assert_array_equal(item.codes[0], fixture["codes"])
    np.testing.assert_array_equal(item.codes[1], fixture["codes"][::-1])


@pytest.mark.parametrize("group_size", [16, 256, 0, -32, True, "32", 32.0])
def test_import_mlx_affine_weight_rejects_unsupported_group_sizes(group_size) -> None:
    fixture = builders.mlx_affine_fixture(bits=4, group_size=32)
    with pytest.raises(QuantizationError):
        import_mlx_affine_weight(
            fixture["weight"],
            fixture["scales"],
            fixture["biases"],
            bits=4,
            group_size=group_size,
            scale_value_id=10,
            bias_value_id=13,
        )


@pytest.mark.parametrize(
    "mode", ["mxfp4", "nvfp4", "mxfp8", "affine-int4", "AFFINE", "", None, 4]
)
def test_import_mlx_affine_weight_rejects_non_affine_modes(mode) -> None:
    fixture = builders.mlx_affine_fixture(bits=4, group_size=32)
    with pytest.raises(QuantizationError, match="mode|affine"):
        import_mlx_affine_weight(
            fixture["weight"],
            fixture["scales"],
            fixture["biases"],
            bits=4,
            group_size=32,
            mode=mode,
            scale_value_id=10,
            bias_value_id=13,
        )


def test_import_mlx_affine_weight_rejects_bad_weight_scales_biases() -> None:
    fixture = builders.mlx_affine_fixture(bits=4, group_size=32)
    weight, scales, biases = (
        fixture["weight"],
        fixture["scales"],
        fixture["biases"],
    )
    kwargs = {
        "bits": 4,
        "group_size": 32,
        "scale_value_id": 10,
        "bias_value_id": 13,
    }
    for bad_weight in (
        weight.astype(np.int32),
        weight.astype(np.uint8),
        weight.astype(np.float32),
        weight[0],
        np.array(1, dtype=np.uint32),
        weight.tolist(),
        None,
    ):
        with pytest.raises(QuantizationError):
            import_mlx_affine_weight(bad_weight, scales, biases, **kwargs)
    for bad_scales, bad_biases in (
        (None, biases),
        (scales, None),
        (scales.tolist(), biases),
        (scales, biases.tolist()),
        (scales.astype(np.float64), biases.astype(np.float64)),
        (scales.astype(np.int32), biases.astype(np.int32)),
        (scales.astype(np.uint8), biases.astype(np.uint8)),
        (scales, biases[:, :1]),
        (scales[0], biases[0]),
        (scales.reshape(1, 2, 4), biases.reshape(1, 2, 4)),
        (
            np.ones((4, 3), dtype=np.float32),
            np.ones((4, 3), dtype=np.float32),
        ),
    ):
        with pytest.raises(QuantizationError):
            import_mlx_affine_weight(weight, bad_scales, bad_biases, **kwargs)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_import_mlx_affine_weight_rejects_nonfinite_float_parameters(bad_value) -> None:
    fixture = builders.mlx_affine_fixture(bits=4, group_size=32)
    weight, scales, biases = (
        fixture["weight"],
        fixture["scales"],
        fixture["biases"],
    )
    kwargs = {
        "bits": 4,
        "group_size": 32,
        "scale_value_id": 10,
        "bias_value_id": 13,
    }
    bad_scales = scales.copy()
    bad_scales[0, 0] = bad_value
    with pytest.raises(QuantizationError, match="finite"):
        import_mlx_affine_weight(weight, bad_scales, biases, **kwargs)
    bad_biases = biases.copy()
    bad_biases[0, 0] = bad_value
    with pytest.raises(QuantizationError, match="finite"):
        import_mlx_affine_weight(weight, scales, bad_biases, **kwargs)


@pytest.mark.parametrize("carrier", [0x7FC0, 0x7F80, 0xFF80])
def test_import_mlx_affine_weight_rejects_nonfinite_bfloat16_parameters(carrier) -> None:
    fixture = builders.mlx_affine_fixture(bits=4, group_size=32)
    shape = fixture["scales"].shape
    bad = np.full(shape, carrier, dtype=np.uint16)
    kwargs = {
        "bits": 4,
        "group_size": 32,
        "scale_value_id": 10,
        "bias_value_id": 13,
    }
    with pytest.raises(QuantizationError, match="finite"):
        import_mlx_affine_weight(fixture["weight"], bad, fixture["biases"], **kwargs)
    with pytest.raises(QuantizationError, match="finite"):
        import_mlx_affine_weight(fixture["weight"], fixture["scales"], bad, **kwargs)


def test_import_mlx_affine_weight_rejects_invalid_parameter_ids() -> None:
    fixture = builders.mlx_affine_fixture(bits=4, group_size=32)
    weight, scales, biases = (
        fixture["weight"],
        fixture["scales"],
        fixture["biases"],
    )
    with pytest.raises(QuantizationError):
        import_mlx_affine_weight(
            weight,
            scales,
            biases,
            bits=4,
            group_size=32,
            scale_value_id=10,
            bias_value_id=10,
        )
    for scale_id, bias_id in ((-1, 13), (10, -1), (True, 13), (10, "13")):
        with pytest.raises(QuantizationError):
            import_mlx_affine_weight(
                weight,
                scales,
                biases,
                bits=4,
                group_size=32,
                scale_value_id=scale_id,
                bias_value_id=bias_id,
            )
    with pytest.raises(TypeError):
        import_mlx_affine_weight(weight, scales, biases, bits=4, group_size=32)


def test_finalize_validates_mlx_bias_parameter_role() -> None:
    spec = QuantizationSpec(
        logical_shape=(2, 64),
        scale_value_id=10,
        bias_value_id=13,
        scheme="mlx-affine-uint4/v1",
        storage_dtype="uint4",
        granularity="per_group",
        axis=1,
        group_size=32,
    )
    codes = np.zeros((2, 64), dtype=np.uint8)
    scale = np.ones((2, 2), dtype=np.float32)
    bias = np.zeros((2, 2), dtype=np.float32)
    item = _finalize(spec, codes, {10: scale, 13: bias})
    np.testing.assert_array_equal(item.parameters[13], bias)
    float16_bias = _finalize(spec, codes, {10: scale.astype(np.float16), 13: bias.astype(np.float16)})
    assert float16_bias.parameters[10].dtype == np.dtype("float16")
    assert float16_bias.parameters[13].dtype == np.dtype("float16")
    bfloat16_scale = builders.float32_to_bfloat16_carrier(scale)
    bfloat16_bias = builders.float32_to_bfloat16_carrier(bias)
    bfloat16_item = _finalize(
        spec, codes, {10: bfloat16_scale, 13: bfloat16_bias}
    )
    assert bfloat16_item.parameters[10].dtype == np.dtype("uint16")
    assert bfloat16_item.parameters[13].dtype == np.dtype("uint16")
    np.testing.assert_array_equal(bfloat16_item.parameters[10], bfloat16_scale)
    np.testing.assert_array_equal(bfloat16_item.parameters[13], bfloat16_bias)
    with pytest.raises(QuantizationError):
        _finalize(spec, codes, {10: scale, 13: bias.astype(np.float64)})
    with pytest.raises(QuantizationError):
        _finalize(spec, codes, {10: scale.astype(np.int32), 13: bias})
    with pytest.raises(QuantizationError):
        _finalize(spec, codes, {10: scale, 13: np.zeros((4,), dtype=np.float32)})
    with pytest.raises(QuantizationError, match="finite"):
        _finalize(spec, codes, {10: scale, 13: np.full((2, 2), np.nan, dtype=np.float32)})
    bad_bfloat16 = bfloat16_bias.copy()
    bad_bfloat16[0, 0] = 0x7FC0
    with pytest.raises(QuantizationError, match="finite"):
        _finalize(spec, codes, {10: bfloat16_scale, 13: bad_bfloat16})
    with pytest.raises(QuantizationError):
        _finalize(spec, codes, {10: scale})
    with pytest.raises(QuantizationError):
        _finalize(spec, codes, {10: scale, 13: bias, 14: bias})


# -- minimal safetensors reader --------------------------------------------


def test_read_safetensors_allows_unselected_standard_dtypes(tmp_path) -> None:
    fixture = builders.mlx_affine_fixture(
        bits=4,
        group_size=32,
        out_features=4,
        in_features=64,
        scale_dtype="bfloat16",
        bias_dtype="float16",
    )
    prefix = "layer.0"
    keys = (
        f"{prefix}.weight",
        f"{prefix}.scales",
        f"{prefix}.biases",
    )
    path = tmp_path / "model.safetensors"
    path.write_bytes(
        builders.build_safetensors(
            {
                "extra.i64": ("I64", np.array([1, -2], dtype=np.int64)),
                "extra.bool": ("BOOL", np.array([True, False], dtype=np.bool_)),
                keys[0]: ("U32", fixture["weight"]),
                keys[1]: ("BF16", fixture["scales"]),
                keys[2]: ("F16", fixture["biases"]),
            }
        )
    )
    loaded = read_safetensors(path, names=keys)
    assert list(loaded) == list(keys)
    for name in keys:
        assert loaded[name].flags.writeable
        loaded[name][0, 0] = 0
    reread = read_safetensors(path, names=keys)
    np.testing.assert_array_equal(reread[keys[0]], fixture["weight"])
    np.testing.assert_array_equal(reread[keys[1]], fixture["scales"])
    np.testing.assert_array_equal(reread[keys[2]], fixture["biases"])
    with pytest.raises(QuantizationError, match="unsupported safetensors dtype"):
        read_safetensors(path, names=("extra.i64",))
    with pytest.raises(QuantizationError, match="unsupported safetensors dtype"):
        read_safetensors(path)

    x = _input_x("float16", shape=(2, 64))
    result = import_mlx_affine_linear_testcase(
        x,
        safetensors_path=path,
        layer_prefix=prefix,
        output_dir=tmp_path / "unselected-dtypes",
        bits=4,
        group_size=32,
        x_dtype="float16",
    )
    assert validate_testcase(result.path).valid


def test_read_safetensors_accepts_every_standard_unselected_dtype(tmp_path) -> None:
    fixture = builders.mlx_affine_fixture(bits=4, group_size=32)
    prefix = "layer.0"
    keys = (
        f"{prefix}.weight",
        f"{prefix}.scales",
        f"{prefix}.biases",
    )
    extras = {
        "BOOL": np.array([True, False]),
        "U8": np.array([1, 2], dtype=np.uint8),
        "I8": np.array([-1, 2], dtype=np.int8),
        "F8_E5M2": np.array([0x3C, 0x40], dtype=np.uint8),
        "F8_E4M3": np.array([0x38, 0x40], dtype=np.uint8),
        "I16": np.array([-1, 2], dtype=np.int16),
        "U16": np.array([1, 2], dtype=np.uint16),
        "F16": np.array([1.0, -2.0], dtype=np.float16),
        "BF16": np.array([0x3F80, 0x4000], dtype=np.uint16),
        "I32": np.array([-1, 2], dtype=np.int32),
        "U32": np.array([1, 2], dtype=np.uint32),
        "F32": np.array([1.0, -2.0], dtype=np.float32),
        "I64": np.array([-1, 2], dtype=np.int64),
        "U64": np.array([1, 2], dtype=np.uint64),
        "F64": np.array([1.0, -2.0], dtype=np.float64),
    }
    tensors: dict[str, tuple[str, np.ndarray]] = {
        f"extra.{name}": (name, array) for name, array in extras.items()
    }
    tensors[keys[0]] = ("U32", fixture["weight"])
    tensors[keys[1]] = ("F32", fixture["scales"])
    tensors[keys[2]] = ("F32", fixture["biases"])
    path = tmp_path / "all-standard.safetensors"
    path.write_bytes(builders.build_safetensors(tensors))
    loaded = read_safetensors(path, names=keys)
    assert list(loaded) == list(keys)
    np.testing.assert_array_equal(loaded[keys[0]], fixture["weight"])
    for name in (
        "I64",
        "U64",
        "F64",
        "F8_E4M3",
        "F8_E5M2",
        "BOOL",
        "I8",
        "I16",
        "U16",
    ):
        with pytest.raises(QuantizationError, match="unsupported safetensors dtype"):
            read_safetensors(path, names=(f"extra.{name}",))


def test_read_safetensors_rejects_invalid_unselected_offsets(tmp_path) -> None:
    fixture = builders.mlx_affine_fixture(bits=4, group_size=32)
    prefix = "layer.0"
    keys = (
        f"{prefix}.weight",
        f"{prefix}.scales",
        f"{prefix}.biases",
    )
    blob = builders.build_safetensors(
        {
            "extra.i64": ("I64", np.array([1, 2], dtype=np.int64)),
            keys[0]: ("U32", fixture["weight"]),
            keys[1]: ("F32", fixture["scales"]),
            keys[2]: ("F32", fixture["biases"]),
        }
    )
    (header_len,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8 : 8 + header_len].decode("utf-8"))
    data = blob[8 + header_len :]

    def rewrite(mutator) -> bytes:
        mutated = json.loads(json.dumps(header))
        mutator(mutated)
        encoded = json.dumps(mutated, separators=(",", ":")).encode("utf-8")
        return struct.pack("<Q", len(encoded)) + encoded + data

    overlap = tmp_path / "overlap.safetensors"
    overlap.write_bytes(
        rewrite(lambda h: h["extra.i64"].update({"data_offsets": [4, 20]}))
    )
    with pytest.raises(QuantizationError, match="overlaps"):
        read_safetensors(overlap, names=keys)

    out_of_bounds = tmp_path / "oob.safetensors"
    out_of_bounds.write_bytes(
        rewrite(
            lambda h: h["extra.i64"].update(
                {"data_offsets": [len(data) - 4, len(data) + 4]}
            )
        )
    )
    with pytest.raises(QuantizationError, match="out of bounds"):
        read_safetensors(out_of_bounds, names=keys)


def test_read_safetensors_all_supported_dtypes_and_metadata(tmp_path) -> None:
    tensors = {
        "f32": ("F32", np.array([1.5, -2.25], dtype=np.float32)),
        "f16": ("F16", np.array([[0.5, -0.25]], dtype=np.float16)),
        "bf16": ("BF16", np.array([0x3F80, 0xBF80], dtype=np.uint16)),
        "u32": ("U32", np.array([[0x01234567]], dtype=np.uint32)),
        "u8": ("U8", np.array([0, 1, 255], dtype=np.uint8)),
        "i32": ("I32", np.array([-1, 0, 7], dtype=np.int32)),
    }
    path = tmp_path / "model.safetensors"
    path.write_bytes(builders.build_safetensors(tensors, metadata={"format": "pt"}))
    loaded = read_safetensors(path)
    assert list(loaded) == list(tensors)
    for name, (_, expected) in tensors.items():
        assert loaded[name].dtype == expected.dtype
        assert loaded[name].shape == expected.shape
        np.testing.assert_array_equal(loaded[name], expected)
    subset = read_safetensors(path, names=("u32", "bf16"))
    assert set(subset) == {"u32", "bf16"}
    np.testing.assert_array_equal(subset["u32"], tensors["u32"][1])
    single = read_safetensors(path, names="u8")
    np.testing.assert_array_equal(single["u8"], tensors["u8"][1])
    with pytest.raises(QuantizationError, match="not found"):
        read_safetensors(path, names=("missing",))


def test_read_safetensors_rejects_malformed_headers_and_offsets(tmp_path) -> None:
    with pytest.raises(QuantizationError):
        read_safetensors(tmp_path / "missing.safetensors")
    short = tmp_path / "short.safetensors"
    short.write_bytes(b"1234")
    with pytest.raises(QuantizationError):
        read_safetensors(short)

    zero_header = tmp_path / "zero.safetensors"
    zero_header.write_bytes(struct.pack("<Q", 0))
    with pytest.raises(QuantizationError):
        read_safetensors(zero_header)

    oversized = tmp_path / "oversized.safetensors"
    oversized.write_bytes(struct.pack("<Q", 100) + b"{}")
    with pytest.raises(QuantizationError):
        read_safetensors(oversized)

    cases = [
        builders.build_safetensors_raw(b"\xff", b""),
        builders.build_safetensors_raw(b"{", b""),
        builders.build_safetensors_raw(b"[]", b""),
        builders.build_safetensors_raw(
            b'{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},'
            b'"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}',
            b"\x00",
        ),
        builders.build_safetensors_raw(
            {"a": {"dtype": "U8", "shape": [1]}}, b"\x00"
        ),
        builders.build_safetensors_raw(
            {"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1], "x": 1}},
            b"\x00",
        ),
        builders.build_safetensors_raw(
            {"a": {"dtype": "F64", "shape": [1], "data_offsets": [0, 8]}},
            b"\x00" * 8,
        ),
        builders.build_safetensors_raw(
            {"a": {"dtype": "U8", "shape": "1", "data_offsets": [0, 1]}},
            b"\x00",
        ),
        builders.build_safetensors_raw(
            {"a": {"dtype": "U8", "shape": [-1], "data_offsets": [0, 0]}},
            b"",
        ),
        builders.build_safetensors_raw(
            {"a": {"dtype": "U8", "shape": [True], "data_offsets": [0, 1]}},
            b"\x00",
        ),
        builders.build_safetensors_raw(
            {"a": {"dtype": "U8", "shape": [1], "data_offsets": [0]}},
            b"\x00",
        ),
        builders.build_safetensors_raw(
            {"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 2]}},
            b"\x00\x00",
        ),
        builders.build_safetensors_raw(
            {"a": {"dtype": "U8", "shape": [1], "data_offsets": [-1, 1]}},
            b"\x00\x00",
        ),
        builders.build_safetensors_raw(
            {"a": {"dtype": "U8", "shape": [1], "data_offsets": [1, 0]}},
            b"\x00",
        ),
        builders.build_safetensors_raw(
            {"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 4]}},
            b"\x00\x00",
        ),
        builders.build_safetensors_raw(
            {
                "a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
                "b": {"dtype": "U8", "shape": [2], "data_offsets": [1, 3]},
            },
            b"\x00\x00\x00",
        ),
        builders.build_safetensors_raw(
            {"__metadata__": {"k": 1}}, b""
        ),
    ]
    for index, blob in enumerate(cases):
        path = tmp_path / f"bad-{index}.safetensors"
        path.write_bytes(blob)
        with pytest.raises(QuantizationError):
            read_safetensors(path)


# -- testcase generation ----------------------------------------------------


@pytest.mark.parametrize(
    ("bits", "x_dtype", "scale_dtype", "bias_dtype"),
    [
        (2, "float16", "float32", "bfloat16"),
        (2, "bfloat16", "float16", "float32"),
        (3, "float16", "bfloat16", "float16"),
        (3, "bfloat16", "float32", "bfloat16"),
        (4, "float16", "float32", "bfloat16"),
        (4, "bfloat16", "bfloat16", "float32"),
        (5, "float16", "float16", "bfloat16"),
        (5, "bfloat16", "bfloat16", "float16"),
        (6, "float16", "float32", "float16"),
        (6, "bfloat16", "float16", "bfloat16"),
        (8, "float16", "float16", "float16"),
        (8, "bfloat16", "float32", "float32"),
    ],
)
def test_import_mlx_affine_linear_testcase_raw_arrays(
    tmp_path, bits, x_dtype, scale_dtype, bias_dtype
) -> None:
    fixture = builders.mlx_affine_fixture(
        bits=bits,
        group_size=32,
        out_features=4,
        in_features=64,
        scale_dtype=scale_dtype,
        bias_dtype=bias_dtype,
    )
    x = _input_x(x_dtype)
    snapshots = {
        "x": x.copy(),
        "weight": fixture["weight"].copy(),
        "scales": fixture["scales"].copy(),
        "biases": fixture["biases"].copy(),
    }
    output = tmp_path / f"case-{bits}-{x_dtype}"
    result = import_mlx_affine_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        fixture["biases"],
        output_dir=output,
        bits=bits,
        group_size=32,
        x_dtype=x_dtype,
        name="mlx-case",
    )
    assert isinstance(result, ExtractedTestcase)
    assert result.path == output
    assert result.name == "mlx-case"
    assert result.reproducible
    assert result.inputs == ["x", "weight"]
    assert result.outputs == ["y"]
    validation = validate_testcase(result.path)
    assert validation.valid, validation.to_dict()
    manifest = validation.manifest
    assert manifest["format_version"] == "0.4"
    assert manifest["origin"] == {
        "trace": "mlx-affine-importer",
        "operator_id": 0,
    }
    assert "inferref-mlx-testcase-" not in (result.path / "testcase.json").read_text(
        encoding="utf-8"
    )
    assert manifest["contracts"] == [LINEAR_HELPERS[(bits, x_dtype)][0]]
    assert manifest["nodes"][0]["canonical_name"] == (
        f"inferref.linear_mlx_affine_w{bits}a16.default"
    )
    assert [item["name"] for item in manifest["inputs"]] == ["x", "weight"]
    assert [item["name"] for item in manifest["outputs"]] == ["y"]
    assert [item["value_id"] for item in manifest["quantization_parameters"]] == [1, 2]
    assert (
        f"quantization/mlx-affine-uint{bits}/v1/per_group"
        in manifest["requirements"]["features"]
    )
    assert manifest["requirements"]["contracts"] == [
        LINEAR_HELPERS[(bits, x_dtype)][0]
    ]
    inputs_by_name = {item["name"]: item for item in manifest["inputs"]}
    x_view = codec.read(result.path / inputs_by_name["x"]["payload"])
    weight_view = codec.read(result.path / inputs_by_name["weight"]["payload"])
    y_view = codec.read(result.path / manifest["outputs"][0]["payload"])
    assert x_view.dtype == x_dtype
    assert x_view.shape == x.shape
    np.testing.assert_array_equal(x_view.data, x)
    assert weight_view.dtype == MLX_STORAGE_DTYPES[bits]
    assert weight_view.shape == fixture["codes"].shape
    np.testing.assert_array_equal(weight_view.data, fixture["codes"])
    parameters = {
        item["value_id"]: codec.read(result.path / item["payload"])
        for item in manifest["quantization_parameters"]
    }
    assert parameters[1].dtype == scale_dtype
    assert parameters[2].dtype == bias_dtype
    for value_id in (1, 2):
        assert parameters[value_id].shape == (4, 2)
    np.testing.assert_array_equal(parameters[1].data, fixture["scales"])
    np.testing.assert_array_equal(parameters[2].data, fixture["biases"])

    item = import_mlx_affine_weight(
        fixture["weight"],
        fixture["scales"],
        fixture["biases"],
        bits=bits,
        group_size=32,
        scale_value_id=1,
        bias_value_id=2,
    )
    expected_y = _linear_output(item, x, x_dtype)
    assert y_view.dtype == x_dtype
    assert y_view.shape == (2, 4)
    np.testing.assert_array_equal(y_view.data, expected_y)

    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(
            x if key == "x" else fixture[key], snapshot
        )


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("x_dtype", ["float16", "bfloat16"])
def test_import_mlx_affine_linear_testcase_default_name_and_operator(
    tmp_path, bits, x_dtype
) -> None:
    fixture = builders.mlx_affine_fixture(
        bits=bits, group_size=32, out_features=2, in_features=64
    )
    x = _input_x(x_dtype)
    result = import_mlx_affine_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        fixture["biases"],
        output_dir=tmp_path / f"{bits}-{x_dtype}",
        bits=bits,
        group_size=32,
        x_dtype=x_dtype,
    )
    expected_name = f"mlx-affine-w{bits}a16" + (
        "-bf16" if x_dtype == "bfloat16" else ""
    )
    assert result.name == expected_name
    validation = validate_testcase(result.path)
    assert validation.valid, validation.to_dict()
    manifest = validation.manifest
    assert manifest["contracts"] == [LINEAR_HELPERS[(bits, x_dtype)][0]]
    assert manifest["nodes"][0]["canonical_name"] == (
        f"inferref.linear_mlx_affine_w{bits}a16.default"
    )
    assert manifest["requirements"]["contracts"] == [
        LINEAR_HELPERS[(bits, x_dtype)][0]
    ]
    assert (
        f"quantization/mlx-affine-uint{bits}/v1/per_group"
        in manifest["requirements"]["features"]
    )


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize(
    ("scale_dtype", "bias_dtype"),
    [("float16", "float16"), ("bfloat16", "bfloat16"), ("float16", "bfloat16")],
)
def test_import_mlx_affine_linear_testcase_preserves_native_parameter_dtypes(
    tmp_path, bits, scale_dtype, bias_dtype
) -> None:
    fixture = builders.mlx_affine_fixture(
        bits=bits,
        group_size=32,
        out_features=4,
        in_features=64,
        scale_dtype=scale_dtype,
        bias_dtype=bias_dtype,
    )
    x = _input_x("float16")
    result = import_mlx_affine_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        fixture["biases"],
        output_dir=tmp_path / f"native-{bits}-{scale_dtype}-{bias_dtype}",
        bits=bits,
        group_size=32,
        x_dtype="float16",
    )
    validation = validate_testcase(result.path)
    assert validation.valid, validation.to_dict()
    manifest = validation.manifest
    by_id = {
        item["value_id"]: item for item in manifest["quantization_parameters"]
    }
    assert by_id[1]["dtype"] == scale_dtype
    assert by_id[2]["dtype"] == bias_dtype
    views = {
        value_id: codec.read(result.path / item["payload"])
        for value_id, item in by_id.items()
    }
    assert views[1].dtype == scale_dtype
    assert views[2].dtype == bias_dtype
    np.testing.assert_array_equal(views[1].data, fixture["scales"])
    np.testing.assert_array_equal(views[2].data, fixture["biases"])

    item = import_mlx_affine_weight(
        fixture["weight"],
        fixture["scales"],
        fixture["biases"],
        bits=bits,
        group_size=32,
        scale_value_id=1,
        bias_value_id=2,
    )
    y_native = _linear_output(item, x, "float16")
    f32_values = {
        1: _parameter_view(views[1].as_float32()),
        2: _parameter_view(views[2].as_float32()),
    }
    _, helper = LINEAR_HELPERS[(bits, "float16")]
    y_float32 = helper(
        x,
        _codes_view(item.codes, item.spec.storage_dtype),
        item.spec,
        values=f32_values,
    )
    np.testing.assert_array_equal(y_native, y_float32)
    saved_y = codec.read(result.path / manifest["outputs"][0]["payload"]).data
    np.testing.assert_array_equal(saved_y, y_native)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("x_dtype", ["float16", "bfloat16"])
def test_mlx_native_parameter_linear_matches_float32_cast_bit_for_bit(
    bits, x_dtype
) -> None:
    fixture = builders.mlx_affine_fixture(
        bits=bits,
        group_size=32,
        out_features=4,
        in_features=64,
        scale_dtype="bfloat16",
        bias_dtype="float16",
    )
    # Non-exact float32 values force distinct fp16/bf16 rounding.
    scales_f32 = np.array(
        [[0.1, -0.3], [1.7, -0.013], [0.07, 0.9], [-0.33, 2.1]],
        dtype=np.float32,
    )
    biases_f32 = np.array(
        [[-0.07, 0.9], [0.33, -2.1], [0.11, 0.017], [1.3, -0.7]],
        dtype=np.float32,
    )
    scales = builders.float32_to_bfloat16_carrier(scales_f32)
    biases = biases_f32.astype(np.float16)
    item = import_mlx_affine_weight(
        fixture["weight"],
        scales,
        biases,
        bits=bits,
        group_size=32,
        scale_value_id=1,
        bias_value_id=2,
    )
    x = _input_x(x_dtype)
    y_native = _linear_output(item, x, x_dtype)
    f32_values = {
        1: _parameter_view(bfloat16_bytes_to_float32(scales)),
        2: _parameter_view(biases.astype(np.float32)),
    }
    _, helper = LINEAR_HELPERS[(bits, x_dtype)]
    y_float32 = helper(
        x,
        _codes_view(item.codes, item.spec.storage_dtype),
        item.spec,
        values=f32_values,
    )
    np.testing.assert_array_equal(y_native, y_float32)
    assert not np.array_equal(bfloat16_bytes_to_float32(scales), scales_f32)
    assert not np.array_equal(biases.astype(np.float32), biases_f32)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_import_mlx_affine_linear_testcase_safetensors_path(tmp_path, bits) -> None:
    prefix = "model.layers.0.self_attn.q_proj"
    fixture = builders.mlx_affine_fixture(
        bits=bits,
        group_size=32,
        out_features=4,
        in_features=64,
        scale_dtype="bfloat16",
        bias_dtype="float16",
    )
    path = tmp_path / f"model-{bits}.safetensors"
    path.write_bytes(
        builders.build_safetensors(
            {
                "unrelated": ("U8", np.array([1, 2, 3], dtype=np.uint8)),
                f"{prefix}.weight": ("U32", fixture["weight"]),
                f"{prefix}.scales": ("BF16", fixture["scales"]),
                f"{prefix}.biases": ("F16", fixture["biases"]),
            }
        )
    )
    x = _input_x("float16")
    via_weight = import_mlx_affine_linear_testcase(
        x,
        path,
        output_dir=tmp_path / f"via-weight-{bits}",
        layer_prefix=prefix,
        bits=bits,
        group_size=32,
        name="path-case",
    )
    via_keyword = import_mlx_affine_linear_testcase(
        x,
        safetensors_path=path,
        output_dir=tmp_path / f"via-keyword-{bits}",
        layer_prefix=prefix,
        bits=bits,
        name="path-case",
    )
    raw = import_mlx_affine_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        fixture["biases"],
        output_dir=tmp_path / f"raw-{bits}",
        bits=bits,
        group_size=32,
        name="path-case",
    )
    for result in (via_weight, via_keyword, raw):
        validation = validate_testcase(result.path)
        assert validation.valid, validation.to_dict()
    for relative in (
        "inputs/x.irtensor",
        "inputs/weight.irtensor",
        "reference/y.irtensor",
        "quantization_parameters/v1.irtensor",
        "quantization_parameters/v2.irtensor",
    ):
        raw_view = codec.read(raw.path / relative)
        for other in (via_weight, via_keyword):
            other_view = codec.read(other.path / relative)
            assert other_view.dtype == raw_view.dtype
            assert other_view.shape == raw_view.shape
            np.testing.assert_array_equal(other_view.data, raw_view.data)


def test_import_mlx_affine_linear_testcase_custom_ids_force_and_failures(tmp_path) -> None:
    fixture = builders.mlx_affine_fixture(bits=4, group_size=32)
    x = _input_x("float16")
    output = tmp_path / "case"
    result = import_mlx_affine_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        fixture["biases"],
        output_dir=output,
        bits=4,
        group_size=32,
        scale_value_id=10,
        bias_value_id=11,
        name="custom-ids",
    )
    validation = validate_testcase(result.path)
    assert validation.valid, validation.to_dict()
    manifest = validation.manifest
    assert [item["value_id"] for item in manifest["quantization_parameters"]] == [10, 11]
    assert {item["id"] for item in manifest["values"]} >= {10, 11}
    with pytest.raises(ExtractionError):
        import_mlx_affine_linear_testcase(
            x,
            fixture["weight"],
            fixture["scales"],
            fixture["biases"],
            output_dir=output,
            bits=4,
            group_size=32,
            scale_value_id=10,
            bias_value_id=11,
        )
    marker = output / "stale.txt"
    marker.write_text("old", encoding="utf-8")
    import_mlx_affine_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        fixture["biases"],
        output_dir=output,
        bits=4,
        group_size=32,
        scale_value_id=10,
        bias_value_id=11,
        force=True,
    )
    assert not marker.exists()
    assert validate_testcase(output).valid

    for bad_kwargs in (
        {"scale_value_id": 10, "bias_value_id": 10},
        {"scale_value_id": -1, "bias_value_id": 11},
        {"x_dtype": "float32"},
        {"x_dtype": "uint16"},
        {"x_dtype": ""},
        {"mode": "mxfp4"},
        {"name": ""},
        {"name": 4},
    ):
        kwargs = {
            "output_dir": tmp_path / "bad",
            "bits": 4,
            "group_size": 32,
        }
        kwargs.update(bad_kwargs)
        with pytest.raises(QuantizationError):
            import_mlx_affine_linear_testcase(
                x,
                fixture["weight"],
                fixture["scales"],
                fixture["biases"],
                **kwargs,
            )

    for bad_x in (
        np.zeros((2, 64), dtype=np.float32),
        np.zeros((2, 64), dtype=np.float16).astype(np.uint16),
        np.zeros((0,), dtype=np.float16),
        np.zeros((2, 63), dtype=np.float16),
        np.zeros((2, 64), dtype=np.uint16),
        [0.0] * 64,
        None,
    ):
        with pytest.raises(QuantizationError):
            import_mlx_affine_linear_testcase(
                bad_x,
                fixture["weight"],
                fixture["scales"],
                fixture["biases"],
                output_dir=tmp_path / "bad-x",
                bits=4,
                group_size=32,
            )

    with pytest.raises(QuantizationError):
        import_mlx_affine_linear_testcase(
            builders.float32_to_bfloat16_carrier(np.full((2, 64), np.nan)),
            fixture["weight"],
            fixture["scales"],
            fixture["biases"],
            output_dir=tmp_path / "bad-x-bf16",
            bits=4,
            group_size=32,
            x_dtype="bfloat16",
        )

    # Rank-3 weights are valid for import_mlx_affine_weight but not Linear.
    fixture3 = builders.mlx_affine_fixture(
        bits=4, group_size=32, out_features=1, in_features=64
    )
    weight3 = fixture3["weight"].reshape(1, 1, 8)
    scales3 = fixture3["scales"].reshape(1, 1, 2)
    biases3 = fixture3["biases"].reshape(1, 1, 2)
    with pytest.raises(QuantizationError):
        import_mlx_affine_linear_testcase(
            x,
            weight3,
            scales3,
            biases3,
            output_dir=tmp_path / "rank3",
            bits=4,
            group_size=32,
        )
    with pytest.raises(QuantizationError):
        import_mlx_affine_linear_testcase(
            x,
            fixture["weight"][0],
            fixture["scales"],
            fixture["biases"],
            output_dir=tmp_path / "rank1",
            bits=4,
            group_size=32,
        )

    # Raw/path argument combinations fail closed.
    prefix = "layer"
    path = tmp_path / "model.safetensors"
    path.write_bytes(
        builders.build_safetensors(
            {
                f"{prefix}.weight": ("U32", fixture["weight"]),
                f"{prefix}.scales": ("F32", fixture["scales"]),
                f"{prefix}.biases": ("F32", fixture["biases"]),
            }
        )
    )
    with pytest.raises(QuantizationError):
        import_mlx_affine_linear_testcase(
            x,
            path,
            output_dir=tmp_path / "missing-prefix",
            bits=4,
            group_size=32,
        )
    with pytest.raises(QuantizationError):
        import_mlx_affine_linear_testcase(
            x,
            path,
            output_dir=tmp_path / "bad-prefix",
            layer_prefix="",
            bits=4,
            group_size=32,
        )
    with pytest.raises(QuantizationError):
        import_mlx_affine_linear_testcase(
            x,
            path,
            fixture["scales"],
            output_dir=tmp_path / "mixed",
            layer_prefix=prefix,
            bits=4,
            group_size=32,
        )
    with pytest.raises(QuantizationError):
        import_mlx_affine_linear_testcase(
            x,
            fixture["weight"],
            output_dir=tmp_path / "mixed2",
            safetensors_path=path,
            layer_prefix=prefix,
            bits=4,
            group_size=32,
        )
    with pytest.raises(QuantizationError):
        import_mlx_affine_linear_testcase(
            x,
            fixture["weight"],
            fixture["scales"],
            fixture["biases"],
            output_dir=tmp_path / "raw-prefix",
            layer_prefix=prefix,
            bits=4,
            group_size=32,
        )
    with pytest.raises(QuantizationError):
        import_mlx_affine_linear_testcase(
            x,
            path,
            output_dir=tmp_path / "missing-tensor",
            layer_prefix="other",
            bits=4,
            group_size=32,
        )
    with pytest.raises(QuantizationError):
        import_mlx_affine_linear_testcase(
            x,
            fixture["weight"],
            fixture["scales"],
            None,
            output_dir=tmp_path / "missing-bias",
            bits=4,
            group_size=32,
        )


def test_import_mlx_affine_linear_testcase_zero_ids_and_batched_x(tmp_path) -> None:
    fixture = builders.mlx_affine_fixture(bits=4, group_size=32)
    x = _input_x("float16", shape=(2, 3, 64))
    output = tmp_path / "zero-ids"
    result = import_mlx_affine_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        fixture["biases"],
        output_dir=output,
        bits=4,
        group_size=32,
        scale_value_id=0,
        bias_value_id=1,
    )
    validation = validate_testcase(result.path)
    assert validation.valid, validation.to_dict()
    manifest = validation.manifest
    assert [item["value_id"] for item in manifest["quantization_parameters"]] == [0, 1]
    assert {item["id"] for item in manifest["values"]} >= {0, 1, 2}
    y_entry = manifest["outputs"][0]
    y_view = codec.read(result.path / y_entry["payload"])
    assert y_view.shape == (2, 3, fixture["weight"].shape[0])


def test_import_mlx_affine_weight_rejects_nonfinite_float16() -> None:
    fixture = builders.mlx_affine_fixture(bits=4, group_size=32)
    scales = fixture["scales"].astype(np.float16)
    scales.flat[0] = np.float16(np.inf)
    with pytest.raises(QuantizationError, match="finite"):
        import_mlx_affine_weight(
            fixture["weight"],
            scales,
            fixture["biases"],
            bits=4,
            group_size=32,
            scale_value_id=1,
            bias_value_id=2,
        )


# -- MLX microscaling importer (0.15 D5) ------------------------------------


@pytest.mark.parametrize("mode", MICROSCALING_MODES)
def test_import_mlx_microscaling_weight_all_modes(mode: str) -> None:
    fixture = builders.mlx_microscaling_fixture(mode=mode)
    snapshots = {
        "weight": fixture["weight"].copy(),
        "scales": fixture["scales"].copy(),
    }
    if mode in ("mxfp4", "mxfp8"):
        assert 0 in fixture["scales"]
        assert 254 in fixture["scales"]
    else:
        assert 0x7E in fixture["scales"]
        assert 0x00 in fixture["scales"]
    item = import_mlx_microscaling_weight(
        fixture["weight"],
        fixture["scales"],
        mode=mode,
        scale_value_id=10,
    )
    scheme = fixture["scheme"]
    assert item.spec.scheme == scheme
    assert item.spec.storage_dtype == MLX_MICROSCALING_SCHEMES[scheme]
    assert item.spec.logical_shape == fixture["codes"].shape
    assert item.spec.granularity == "per_group"
    assert item.spec.axis == 1
    assert item.spec.group_size == MLX_MICROSCALING_GROUP_SIZE[scheme]
    assert item.spec.scale_value_id == 10
    assert item.spec.global_scale_value_id is None
    assert item.spec.dependencies == (10,)
    assert item.spec.parameter_shape == fixture["scales"].shape
    assert item.spec.code_range == ((0, 15) if mode != "mxfp8" else (0, 255))
    assert item.codes.dtype == np.dtype("uint8")
    assert item.codes.shape == fixture["codes"].shape
    np.testing.assert_array_equal(item.codes, fixture["codes"])
    assert set(item.parameters) == {10}
    scale = item.parameters[10]
    assert scale.dtype == np.dtype("uint8")
    assert scale.shape == fixture["scales"].shape
    np.testing.assert_array_equal(scale, fixture["scales"])
    assert scale is not fixture["scales"]
    assert not np.shares_memory(scale, fixture["scales"])
    assert item.codes is not fixture["codes"]
    dequant = _dequantize_microscaling_item(item)
    assert dequant.dtype == np.dtype("float32")
    assert dequant.shape == fixture["codes"].shape
    np.testing.assert_array_equal(
        dequant.view(np.uint32), fixture["dequant"].view(np.uint32)
    )
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(fixture[key], snapshot)


@pytest.mark.parametrize("global_value", [0.0, -0.0, 1.5, -0.75])
def test_import_mlx_microscaling_weight_nvfp4_global_scale(global_value: float) -> None:
    fixture = builders.mlx_microscaling_fixture(mode="nvfp4", global_scale=global_value)
    item = import_mlx_microscaling_weight(
        fixture["weight"],
        fixture["scales"],
        mode="nvfp4",
        scale_value_id=10,
        global_scale=fixture["global_scale"],
        global_scale_value_id=11,
    )
    assert item.spec.scheme == "mlx-nvfp4/v1"
    assert item.spec.global_scale_value_id == 11
    assert item.spec.dependencies == (10, 11)
    global_scale = item.parameters[11]
    assert global_scale.dtype == np.dtype("float32")
    assert global_scale.shape == ()
    np.testing.assert_array_equal(global_scale, fixture["global_scale"])
    assert np.signbit(global_scale) == np.signbit(fixture["global_scale"])
    assert global_scale is not fixture["global_scale"]
    dequant = _dequantize_microscaling_item(item)
    np.testing.assert_array_equal(
        dequant.view(np.uint32), fixture["dequant"].view(np.uint32)
    )


@pytest.mark.parametrize("mode", MICROSCALING_MODES)
def test_import_mlx_microscaling_weight_supports_batched_leading_dimensions(
    mode: str,
) -> None:
    fixture = builders.mlx_microscaling_fixture(mode=mode)
    weight = np.stack([fixture["weight"], fixture["weight"][::-1]], axis=0)
    scales = np.stack([fixture["scales"], fixture["scales"][::-1]], axis=0)
    codes = np.stack([fixture["codes"], fixture["codes"][::-1]], axis=0)
    dequant = np.stack([fixture["dequant"], fixture["dequant"][::-1]], axis=0)
    item = import_mlx_microscaling_weight(
        weight, scales, mode=mode, scale_value_id=10
    )
    assert item.spec.logical_shape == codes.shape
    assert item.spec.axis == 2
    assert item.spec.parameter_shape == scales.shape
    np.testing.assert_array_equal(item.codes, codes)
    result = _dequantize_microscaling_item(item)
    np.testing.assert_array_equal(result.view(np.uint32), dequant.view(np.uint32))


@pytest.mark.parametrize("mode", [None, "", "affine", "mxfp6", "MXFP4", 4, True, 1.0])
def test_import_mlx_microscaling_weight_rejects_invalid_mode(mode) -> None:
    fixture = builders.mlx_microscaling_fixture(mode="mxfp4")
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_weight(
            fixture["weight"], fixture["scales"], mode=mode, scale_value_id=10
        )


@pytest.mark.parametrize("mode", MICROSCALING_MODES)
def test_import_mlx_microscaling_weight_group_size_rules(mode: str) -> None:
    fixture = builders.mlx_microscaling_fixture(mode=mode)
    fixed = fixture["group_size"]
    item = import_mlx_microscaling_weight(
        fixture["weight"],
        fixture["scales"],
        mode=mode,
        scale_value_id=10,
        group_size=fixed,
    )
    assert item.spec.group_size == fixed
    for bad in (fixed * 2, fixed // 2, 0, -1, True, float(fixed), str(fixed), 1.5):
        with pytest.raises(QuantizationError):
            import_mlx_microscaling_weight(
                fixture["weight"],
                fixture["scales"],
                mode=mode,
                scale_value_id=10,
                group_size=bad,
            )


def test_import_mlx_microscaling_weight_rejects_bad_weight_and_scales() -> None:
    fixture = builders.mlx_microscaling_fixture(mode="mxfp4")
    weight, scales = fixture["weight"], fixture["scales"]
    for bad_weight in (
        weight.astype(np.int32),
        weight.astype(np.uint8),
        weight.astype(np.float32),
        weight.reshape(-1),
        weight[0],
        weight.tolist(),
        None,
        "weight",
    ):
        with pytest.raises(QuantizationError):
            import_mlx_microscaling_weight(
                bad_weight, scales, mode="mxfp4", scale_value_id=10
            )
    for bad_scales in (
        scales.astype(np.int8),
        scales.astype(np.uint32),
        scales.astype(np.float32),
        scales.tolist(),
        None,
    ):
        with pytest.raises(QuantizationError):
            import_mlx_microscaling_weight(
                weight, bad_scales, mode="mxfp4", scale_value_id=10
            )
    for bad_shape in (
        scales[:, :1],
        scales[:, :1].repeat(3, axis=1),
        scales[0],
        scales.reshape(1, 4, 2),
    ):
        with pytest.raises(QuantizationError):
            import_mlx_microscaling_weight(
                weight, bad_shape, mode="mxfp4", scale_value_id=10
            )
    # in_features = 5 words * 8 = 40 is not divisible by group_size 32.
    bad_weight = np.zeros((4, 5), dtype=np.uint32)
    bad_scales = np.full((4, 1), 127, dtype=np.uint8)
    with pytest.raises(QuantizationError, match="divisible"):
        import_mlx_microscaling_weight(
            bad_weight, bad_scales, mode="mxfp4", scale_value_id=10
        )
    for fixture_mode, wrong_mode in (("mxfp4", "mxfp8"), ("mxfp8", "mxfp4")):
        other = builders.mlx_microscaling_fixture(mode=fixture_mode)
        with pytest.raises(QuantizationError):
            import_mlx_microscaling_weight(
                other["weight"],
                other["scales"],
                mode=wrong_mode,
                scale_value_id=10,
            )


def test_import_mlx_microscaling_weight_rejects_invalid_scale_and_code_bytes() -> None:
    for mode in ("mxfp4", "mxfp8"):
        fixture = builders.mlx_microscaling_fixture(mode=mode)
        bad_scales = fixture["scales"].copy()
        bad_scales[0, 0] = 0xFF
        with pytest.raises(QuantizationError, match="0xFF"):
            import_mlx_microscaling_weight(
                fixture["weight"], bad_scales, mode=mode, scale_value_id=10
            )
    nvfp4 = builders.mlx_microscaling_fixture(mode="nvfp4")
    for bad_byte in (0x7F, 0xFF):
        bad_scales = nvfp4["scales"].copy()
        bad_scales[0, 0] = bad_byte
        with pytest.raises(QuantizationError, match="NaN"):
            import_mlx_microscaling_weight(
                nvfp4["weight"], bad_scales, mode="nvfp4", scale_value_id=10
            )
    fixture = builders.mlx_microscaling_fixture(mode="mxfp8")
    for bad_byte in (0x7F, 0xFF):
        codes = fixture["codes"].copy()
        codes[0, 0] = bad_byte
        bad_weight = builders.pack_mlx_uint32_codes(codes, 8)
        with pytest.raises(QuantizationError, match="NaN"):
            import_mlx_microscaling_weight(
                bad_weight, fixture["scales"], mode="mxfp8", scale_value_id=10
            )


def test_import_mlx_microscaling_weight_rejects_global_scale_rules() -> None:
    valid_global = np.asarray(1.5, dtype=np.float32)
    for mode in ("mxfp4", "mxfp8"):
        fixture = builders.mlx_microscaling_fixture(mode=mode)
        for kwargs in (
            {"global_scale": valid_global},
            {"global_scale": valid_global, "global_scale_value_id": 11},
            {"global_scale_value_id": 11},
        ):
            with pytest.raises(QuantizationError):
                import_mlx_microscaling_weight(
                    fixture["weight"],
                    fixture["scales"],
                    mode=mode,
                    scale_value_id=10,
                    **kwargs,
                )
    fixture = builders.mlx_microscaling_fixture(mode="nvfp4")
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_weight(
            fixture["weight"],
            fixture["scales"],
            mode="nvfp4",
            scale_value_id=10,
            global_scale=valid_global,
        )
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_weight(
            fixture["weight"],
            fixture["scales"],
            mode="nvfp4",
            scale_value_id=10,
            global_scale_value_id=11,
        )
    for bad_global in (
        np.asarray(1.5, dtype=np.float16),
        np.asarray(1.5, dtype=np.float64),
        np.asarray([1.5], dtype=np.float32),
        np.asarray([[1.5]], dtype=np.float32),
        np.asarray(np.nan, dtype=np.float32),
        np.asarray(np.inf, dtype=np.float32),
        np.asarray(-np.inf, dtype=np.float32),
        np.float32(1.5),
        1.5,
    ):
        with pytest.raises(QuantizationError):
            import_mlx_microscaling_weight(
                fixture["weight"],
                fixture["scales"],
                mode="nvfp4",
                scale_value_id=10,
                global_scale=bad_global,
                global_scale_value_id=11,
            )
    for bad_id in (-1, True, 1.0, "11"):
        with pytest.raises(QuantizationError):
            import_mlx_microscaling_weight(
                fixture["weight"],
                fixture["scales"],
                mode="nvfp4",
                scale_value_id=10,
                global_scale=valid_global,
                global_scale_value_id=bad_id,
            )
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_weight(
            fixture["weight"],
            fixture["scales"],
            mode="nvfp4",
            scale_value_id=10,
            global_scale=valid_global,
            global_scale_value_id=10,
        )
    for bad_scale_id in (-1, True, 1.0, "10"):
        with pytest.raises(QuantizationError):
            import_mlx_microscaling_weight(
                fixture["weight"],
                fixture["scales"],
                mode="mxfp4",
                scale_value_id=bad_scale_id,
            )


@pytest.mark.parametrize("mode", MICROSCALING_MODES)
def test_finalize_validates_microscaling_codes_and_parameters(mode: str) -> None:
    fixture = builders.mlx_microscaling_fixture(mode=mode)
    scheme = fixture["scheme"]
    codes = fixture["codes"].copy()
    scales = fixture["scales"].copy()
    spec = QuantizationSpec(
        logical_shape=codes.shape,
        scale_value_id=10,
        global_scale_value_id=11 if mode == "nvfp4" else None,
        granularity="per_group",
        axis=1,
        group_size=fixture["group_size"],
        scheme=scheme,
        storage_dtype=MLX_MICROSCALING_SCHEMES[scheme],
    )
    parameters: dict[int, np.ndarray] = {10: scales}
    if mode == "nvfp4":
        parameters[11] = np.asarray(0.5, dtype=np.float32)
    item = _finalize(spec, codes, parameters)
    assert item.spec is spec
    assert item.codes is not codes
    assert not np.shares_memory(item.codes, codes)
    assert item.parameters[10] is not scales
    assert not np.shares_memory(item.parameters[10], scales)
    for bad_codes in (
        codes.astype(np.int8),
        codes.astype(np.float32),
        codes.reshape(-1),
        codes[:1],
    ):
        with pytest.raises(QuantizationError):
            _finalize(spec, bad_codes, parameters)
    if mode in ("mxfp4", "nvfp4"):
        bad_codes = codes.copy()
        bad_codes[0, 0] = 16
        with pytest.raises(QuantizationError, match="code range"):
            _finalize(spec, bad_codes, parameters)
    else:
        for bad_byte in (0x7F, 0xFF):
            bad_codes = codes.copy()
            bad_codes[0, 0] = bad_byte
            with pytest.raises(QuantizationError, match="NaN"):
                _finalize(spec, bad_codes, parameters)
    with pytest.raises(QuantizationError):
        _finalize(spec, codes, {10: scales, 99: scales})
    missing = {key: value for key, value in parameters.items() if key != 10}
    with pytest.raises(QuantizationError):
        _finalize(spec, codes, missing)
    for bad_scale in (
        scales.astype(np.float32),
        scales.astype(np.int8),
        scales.reshape(-1),
        scales[:1],
    ):
        bad_parameters = dict(parameters)
        bad_parameters[10] = bad_scale
        with pytest.raises(QuantizationError):
            _finalize(spec, codes, bad_parameters)
    if mode == "nvfp4":
        for bad_byte in (0x7F, 0xFF):
            bad_scales = scales.copy()
            bad_scales[0, 0] = bad_byte
            bad_parameters = dict(parameters)
            bad_parameters[10] = bad_scales
            with pytest.raises(QuantizationError, match="NaN"):
                _finalize(spec, codes, bad_parameters)
        for bad_global in (
            np.asarray(0.5, dtype=np.float16),
            np.asarray([0.5], dtype=np.float32),
            np.asarray(np.nan, dtype=np.float32),
            np.asarray(np.inf, dtype=np.float32),
        ):
            bad_parameters = dict(parameters)
            bad_parameters[11] = bad_global
            with pytest.raises(QuantizationError):
                _finalize(spec, codes, bad_parameters)
        for good_global in (
            np.asarray(0.0, dtype=np.float32),
            np.asarray(-0.5, dtype=np.float32),
        ):
            bad_parameters = dict(parameters)
            bad_parameters[11] = good_global
            result = _finalize(spec, codes, bad_parameters)
            assert result.parameters[11] is not good_global
            assert result.parameters[11].shape == ()
    else:
        bad_scales = scales.copy()
        bad_scales[0, 0] = 0xFF
        bad_parameters = dict(parameters)
        bad_parameters[10] = bad_scales
        with pytest.raises(QuantizationError, match="0xFF"):
            _finalize(spec, codes, bad_parameters)


@pytest.mark.parametrize("mode", MICROSCALING_MODES)
@pytest.mark.parametrize("x_dtype", ["float16", "bfloat16"])
def test_import_mlx_microscaling_linear_testcase_raw_arrays(
    tmp_path, mode: str, x_dtype: str
) -> None:
    fixture = builders.mlx_microscaling_fixture(mode=mode)
    bits = fixture["bits"]
    x = _input_x(x_dtype)
    snapshots = {
        "x": x.copy(),
        "weight": fixture["weight"].copy(),
        "scales": fixture["scales"].copy(),
    }
    output = tmp_path / f"micro-{mode}-{x_dtype}"
    result = import_mlx_microscaling_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        output_dir=output,
        mode=mode,
        x_dtype=x_dtype,
    )
    assert isinstance(result, ExtractedTestcase)
    assert result.path == output
    expected_name = f"mlx-{mode}-w{bits}a16" + (
        "-bf16" if x_dtype == "bfloat16" else ""
    )
    assert result.name == expected_name
    assert result.reproducible
    assert result.inputs == ["x", "weight"]
    assert result.outputs == ["y"]
    validation = validate_testcase(result.path)
    assert validation.valid, validation.to_dict()
    manifest = validation.manifest
    assert manifest["format_version"] == "0.4"
    assert manifest["origin"] == {
        "trace": "mlx-microscaling-importer",
        "operator_id": 0,
    }
    assert "inferref-mlx-testcase-" not in (
        result.path / "testcase.json"
    ).read_text(encoding="utf-8")
    contract_id, _ = MICROSCALING_LINEAR_HELPERS[(mode, x_dtype)]
    assert manifest["contracts"] == [contract_id]
    assert manifest["nodes"][0]["canonical_name"] == (
        f"inferref.linear_mlx_{mode}_w{bits}a16.default"
    )
    assert manifest["requirements"]["contracts"] == [contract_id]
    assert (
        f"quantization/{fixture['scheme']}/per_group"
        in manifest["requirements"]["features"]
    )
    assert [item["name"] for item in manifest["inputs"]] == ["x", "weight"]
    assert [item["name"] for item in manifest["outputs"]] == ["y"]
    parameters = manifest["quantization_parameters"]
    assert [item["value_id"] for item in parameters] == [1]
    assert parameters[0]["dtype"] == MLX_MICROSCALING_SCALE_DTYPES[fixture["scheme"]]
    assert parameters[0]["shape"] == list(fixture["scales"].shape)
    inputs_by_name = {item["name"]: item for item in manifest["inputs"]}
    x_view = codec.read(result.path / inputs_by_name["x"]["payload"])
    weight_view = codec.read(result.path / inputs_by_name["weight"]["payload"])
    scale_view = codec.read(result.path / parameters[0]["payload"])
    y_view = codec.read(result.path / manifest["outputs"][0]["payload"])
    assert x_view.dtype == x_dtype
    assert x_view.shape == x.shape
    np.testing.assert_array_equal(x_view.data, x)
    assert weight_view.dtype == MLX_MICROSCALING_SCHEMES[fixture["scheme"]]
    assert weight_view.shape == fixture["codes"].shape
    np.testing.assert_array_equal(weight_view.data, fixture["codes"])
    assert scale_view.dtype == MLX_MICROSCALING_SCALE_DTYPES[fixture["scheme"]]
    assert scale_view.shape == fixture["scales"].shape
    np.testing.assert_array_equal(scale_view.data, fixture["scales"])
    item = import_mlx_microscaling_weight(
        fixture["weight"],
        fixture["scales"],
        mode=mode,
        scale_value_id=1,
    )
    expected_y = _microscaling_linear_output(item, x, x_dtype)
    assert y_view.dtype == x_dtype
    assert y_view.shape == (2, 4)
    np.testing.assert_array_equal(y_view.data, expected_y)
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(x if key == "x" else fixture[key], snapshot)


def test_import_mlx_microscaling_linear_testcase_nvfp4_global_scale(tmp_path) -> None:
    fixture = builders.mlx_microscaling_fixture(mode="nvfp4", global_scale=-0.75)
    x = _input_x("float16")
    result = import_mlx_microscaling_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        output_dir=tmp_path / "auto-global",
        mode="nvfp4",
        global_scale=fixture["global_scale"],
        name="nvfp4-global",
    )
    assert result.name == "nvfp4-global"
    validation = validate_testcase(result.path)
    assert validation.valid, validation.to_dict()
    manifest = validation.manifest
    parameters = {
        item["value_id"]: item for item in manifest["quantization_parameters"]
    }
    assert 1 in parameters
    global_ids = [value_id for value_id in parameters if value_id != 1]
    assert len(global_ids) == 1
    global_id = global_ids[0]
    assert global_id >= 0 and global_id != 1
    boundary_ids = {
        item["value_id"]
        for item in manifest["inputs"] + manifest["outputs"]
    }
    assert len(boundary_ids) == 3
    assert boundary_ids.isdisjoint({1, global_id})
    assert parameters[1]["dtype"] == "float8_e4m3fn"
    assert parameters[global_id]["dtype"] == "float32"
    assert parameters[global_id]["shape"] == []
    global_view = codec.read(result.path / parameters[global_id]["payload"])
    assert global_view.dtype == "float32"
    assert global_view.shape == ()
    np.testing.assert_array_equal(global_view.data, fixture["global_scale"])
    weight_record = next(
        item for item in manifest["values"] if "quantization" in item
    )
    spec = QuantizationSpec.from_dict(weight_record["quantization"])
    assert spec.global_scale_value_id == global_id
    assert spec.dependencies == (1, global_id)
    item = import_mlx_microscaling_weight(
        fixture["weight"],
        fixture["scales"],
        mode="nvfp4",
        scale_value_id=1,
        global_scale=fixture["global_scale"],
        global_scale_value_id=global_id,
    )
    expected_y = _microscaling_linear_output(item, x, "float16")
    y_view = codec.read(result.path / manifest["outputs"][0]["payload"])
    np.testing.assert_array_equal(y_view.data, expected_y)

    explicit = import_mlx_microscaling_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        output_dir=tmp_path / "explicit-global",
        mode="nvfp4",
        global_scale=fixture["global_scale"],
        global_scale_value_id=0,
        scale_value_id=1,
        name="explicit-global",
    )
    explicit_validation = validate_testcase(explicit.path)
    assert explicit_validation.valid, explicit_validation.to_dict()
    explicit_manifest = explicit_validation.manifest
    assert [
        item["value_id"]
        for item in explicit_manifest["quantization_parameters"]
    ] == [0, 1]
    explicit_boundaries = {
        item["value_id"]
        for item in explicit_manifest["inputs"] + explicit_manifest["outputs"]
    }
    assert len(explicit_boundaries) == 3
    assert explicit_boundaries.isdisjoint({0, 1})


@pytest.mark.parametrize("mode", MICROSCALING_MODES)
@pytest.mark.parametrize("x_dtype", ["float16", "bfloat16"])
def test_import_mlx_microscaling_linear_testcase_safetensors_path(
    tmp_path, mode: str, x_dtype: str
) -> None:
    prefix = "model.layers.0.mlp.gate_proj"
    fixture = builders.mlx_microscaling_fixture(
        mode=mode, global_scale=1.5 if mode == "nvfp4" else None
    )
    tensors: dict[str, tuple[str, np.ndarray]] = {
        "extra.i64": ("I64", np.array([1, -2], dtype=np.int64)),
        "extra.f64": ("F64", np.array([1.0, -2.0], dtype=np.float64)),
        "extra.bool": ("BOOL", np.array([True, False], dtype=np.bool_)),
        "extra.f8": ("F8_E4M3", np.array([0x38, 0x40], dtype=np.uint8)),
        f"{prefix}.weight": ("U32", fixture["weight"]),
        f"{prefix}.scales": ("U8", fixture["scales"]),
    }
    if mode == "nvfp4":
        # The importer must not automatically select this decoy tensor.
        tensors[f"{prefix}.global_scale"] = (
            "F32",
            np.asarray(-99.0, dtype=np.float32),
        )
    path = tmp_path / f"model-{mode}-{x_dtype}.safetensors"
    path.write_bytes(builders.build_safetensors(tensors))
    x = _input_x(x_dtype)
    extra_kwargs = {}
    if mode == "nvfp4":
        extra_kwargs["global_scale"] = fixture["global_scale"]
    via_weight = import_mlx_microscaling_linear_testcase(
        x,
        path,
        output_dir=tmp_path / f"via-weight-{mode}-{x_dtype}",
        layer_prefix=prefix,
        mode=mode,
        x_dtype=x_dtype,
        **extra_kwargs,
    )
    via_keyword = import_mlx_microscaling_linear_testcase(
        x,
        safetensors_path=path,
        output_dir=tmp_path / f"via-keyword-{mode}-{x_dtype}",
        layer_prefix=prefix,
        mode=mode,
        x_dtype=x_dtype,
        **extra_kwargs,
    )
    raw = import_mlx_microscaling_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        output_dir=tmp_path / f"raw-{mode}-{x_dtype}",
        mode=mode,
        x_dtype=x_dtype,
        **extra_kwargs,
    )
    for result in (via_weight, via_keyword, raw):
        validation = validate_testcase(result.path)
        assert validation.valid, validation.to_dict()
    for result in (via_weight, via_keyword):
        assert validate_testcase(result.path).manifest["origin"] == {
            "trace": f"mlx-microscaling-importer:{prefix}",
            "operator_id": 0,
        }
    assert validate_testcase(raw.path).manifest["origin"] == {
        "trace": "mlx-microscaling-importer",
        "operator_id": 0,
    }
    relative_paths = [
        "inputs/x.irtensor",
        "inputs/weight.irtensor",
        "reference/y.irtensor",
        "quantization_parameters/v1.irtensor",
    ]
    if mode == "nvfp4":
        global_id = next(
            item["value_id"]
            for item in validate_testcase(raw.path).manifest[
                "quantization_parameters"
            ]
            if item["value_id"] != 1
        )
        relative_paths.append(f"quantization_parameters/v{global_id}.irtensor")
    for relative in relative_paths:
        raw_view = codec.read(raw.path / relative)
        for other in (via_weight, via_keyword):
            other_view = codec.read(other.path / relative)
            assert other_view.dtype == raw_view.dtype
            assert other_view.shape == raw_view.shape
            np.testing.assert_array_equal(other_view.data, raw_view.data)


def test_import_mlx_microscaling_linear_testcase_safetensors_ignores_decoy_global_scale(
    tmp_path,
) -> None:
    fixture = builders.mlx_microscaling_fixture(mode="nvfp4")
    prefix = "layer"
    path = tmp_path / "decoy.safetensors"
    path.write_bytes(
        builders.build_safetensors(
            {
                f"{prefix}.weight": ("U32", fixture["weight"]),
                f"{prefix}.scales": ("U8", fixture["scales"]),
                f"{prefix}.global_scale": (
                    "F32",
                    np.asarray(-99.0, dtype=np.float32),
                ),
            }
        )
    )
    x = _input_x("float16")
    result = import_mlx_microscaling_linear_testcase(
        x,
        safetensors_path=path,
        layer_prefix=prefix,
        output_dir=tmp_path / "decoy-out",
        mode="nvfp4",
    )
    validation = validate_testcase(result.path)
    assert validation.valid, validation.to_dict()
    assert [
        item["value_id"]
        for item in validation.manifest["quantization_parameters"]
    ] == [1]
    weight_record = next(
        item for item in validation.manifest["values"] if "quantization" in item
    )
    spec = QuantizationSpec.from_dict(weight_record["quantization"])
    assert spec.global_scale_value_id is None


def test_import_mlx_microscaling_linear_testcase_rejects_malformed_unselected_safetensors(
    tmp_path,
) -> None:
    fixture = builders.mlx_microscaling_fixture(mode="mxfp4")
    prefix = "layer"
    blob = builders.build_safetensors(
        {
            "extra.i64": ("I64", np.array([1, 2], dtype=np.int64)),
            f"{prefix}.weight": ("U32", fixture["weight"]),
            f"{prefix}.scales": ("U8", fixture["scales"]),
        }
    )
    (header_len,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8 : 8 + header_len].decode("utf-8"))
    data = blob[8 + header_len :]
    header["extra.i64"]["data_offsets"] = [len(data) - 4, len(data) + 4]
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    bad_path = tmp_path / "bad-unselected.safetensors"
    bad_path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    with pytest.raises(QuantizationError, match="out of bounds"):
        import_mlx_microscaling_linear_testcase(
            _input_x("float16"),
            safetensors_path=bad_path,
            layer_prefix=prefix,
            output_dir=tmp_path / "bad-unselected",
            mode="mxfp4",
        )


def test_import_mlx_microscaling_linear_testcase_failures(tmp_path) -> None:
    fixture = builders.mlx_microscaling_fixture(mode="mxfp4")
    x = _input_x("float16")
    output = tmp_path / "case"
    first = import_mlx_microscaling_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        output_dir=output,
        mode="mxfp4",
        scale_value_id=10,
        name="custom",
    )
    assert validate_testcase(first.path).valid
    with pytest.raises(ExtractionError):
        import_mlx_microscaling_linear_testcase(
            x,
            fixture["weight"],
            fixture["scales"],
            output_dir=output,
            mode="mxfp4",
            scale_value_id=10,
            name="custom",
        )
    marker = output / "stale.txt"
    marker.write_text("old", encoding="utf-8")
    import_mlx_microscaling_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        output_dir=output,
        mode="mxfp4",
        scale_value_id=10,
        name="custom",
        force=True,
    )
    assert not marker.exists()
    assert validate_testcase(output).valid

    for bad_kwargs in (
        {"mode": "affine"},
        {"mode": "mxfp6"},
        {"mode": None},
        {"mode": 4},
        {"mode": "mxfp4", "x_dtype": "float32"},
        {"mode": "mxfp4", "x_dtype": "uint16"},
        {"mode": "mxfp4", "x_dtype": ""},
        {"mode": "mxfp4", "name": ""},
        {"mode": "mxfp4", "name": 4},
        {"mode": "mxfp4", "scale_value_id": -1},
        {"mode": "mxfp4", "scale_value_id": True},
        {"mode": "mxfp4", "scale_value_id": 1.0},
        {"mode": "mxfp4", "global_scale_value_id": 2},
        {
            "mode": "mxfp4",
            "global_scale": np.asarray(1.0, dtype=np.float32),
            "global_scale_value_id": 2,
        },
        {"mode": "mxfp8", "global_scale": np.asarray(1.0, dtype=np.float32)},
        {
            "mode": "nvfp4",
            "global_scale": np.asarray(1.0, dtype=np.float32),
            "global_scale_value_id": 1,
        },
        {"mode": "nvfp4", "global_scale": np.asarray(np.nan, dtype=np.float32)},
        {"mode": "nvfp4", "global_scale": np.asarray([1.0], dtype=np.float32)},
        {"mode": "nvfp4", "global_scale": np.asarray(1.0, dtype=np.float16)},
        {"mode": "nvfp4", "global_scale": 1.0},
    ):
        with pytest.raises(QuantizationError):
            import_mlx_microscaling_linear_testcase(
                x,
                fixture["weight"],
                fixture["scales"],
                output_dir=tmp_path / "bad",
                **bad_kwargs,
            )

    for bad_x in (
        np.zeros((2, 64), dtype=np.float32),
        np.zeros((2, 64), dtype=np.float16).astype(np.uint16),
        np.zeros((), dtype=np.float16),
        np.zeros((0,), dtype=np.float16),
        np.zeros((2, 63), dtype=np.float16),
        np.zeros((2, 64), dtype=np.uint16),
        [0.0] * 64,
        None,
    ):
        with pytest.raises(QuantizationError):
            import_mlx_microscaling_linear_testcase(
                bad_x,
                fixture["weight"],
                fixture["scales"],
                output_dir=tmp_path / "bad-x",
                mode="mxfp4",
            )
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_linear_testcase(
            np.full((2, 64), np.nan, dtype=np.float16),
            fixture["weight"],
            fixture["scales"],
            output_dir=tmp_path / "bad-x-nan",
            mode="mxfp4",
        )
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_linear_testcase(
            builders.float32_to_bfloat16_carrier(np.full((2, 64), np.nan)),
            fixture["weight"],
            fixture["scales"],
            output_dir=tmp_path / "bad-x-bf16-nan",
            mode="mxfp4",
            x_dtype="bfloat16",
        )

    fixture3 = builders.mlx_microscaling_fixture(
        mode="mxfp4", out_features=1, in_features=64
    )
    weight3 = fixture3["weight"].reshape(1, 1, 8)
    scales3 = fixture3["scales"].reshape(1, 1, 2)
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_linear_testcase(
            x,
            weight3,
            scales3,
            output_dir=tmp_path / "rank3",
            mode="mxfp4",
        )
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_linear_testcase(
            x,
            fixture["weight"][0],
            fixture["scales"],
            output_dir=tmp_path / "rank1",
            mode="mxfp4",
        )

    prefix = "layer"
    path = tmp_path / "model.safetensors"
    path.write_bytes(
        builders.build_safetensors(
            {
                f"{prefix}.weight": ("U32", fixture["weight"]),
                f"{prefix}.scales": ("U8", fixture["scales"]),
            }
        )
    )
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_linear_testcase(
            x,
            path,
            output_dir=tmp_path / "missing-prefix",
            mode="mxfp4",
        )
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_linear_testcase(
            x,
            path,
            output_dir=tmp_path / "bad-prefix",
            layer_prefix="",
            mode="mxfp4",
        )
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_linear_testcase(
            x,
            path,
            fixture["scales"],
            output_dir=tmp_path / "mixed",
            layer_prefix=prefix,
            mode="mxfp4",
        )
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_linear_testcase(
            x,
            fixture["weight"],
            fixture["scales"],
            output_dir=tmp_path / "mixed2",
            safetensors_path=path,
            layer_prefix=prefix,
            mode="mxfp4",
        )
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_linear_testcase(
            x,
            fixture["weight"],
            output_dir=tmp_path / "mixed3",
            safetensors_path=path,
            layer_prefix=prefix,
            mode="mxfp4",
        )
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_linear_testcase(
            x,
            fixture["weight"],
            fixture["scales"],
            output_dir=tmp_path / "raw-prefix",
            layer_prefix=prefix,
            mode="mxfp4",
        )
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_linear_testcase(
            x,
            path,
            output_dir=tmp_path / "missing-tensor",
            layer_prefix="other",
            mode="mxfp4",
        )
    with pytest.raises(QuantizationError):
        import_mlx_microscaling_linear_testcase(
            x,
            fixture["weight"],
            None,
            output_dir=tmp_path / "missing-scales",
            mode="mxfp4",
        )
    for name, entries in (
        ("only-weight", {f"{prefix}.weight": ("U32", fixture["weight"])}),
        ("only-scales", {f"{prefix}.scales": ("U8", fixture["scales"])}),
    ):
        missing_path = tmp_path / f"{name}.safetensors"
        missing_path.write_bytes(builders.build_safetensors(entries))
        with pytest.raises(QuantizationError, match="not found"):
            import_mlx_microscaling_linear_testcase(
                x,
                safetensors_path=missing_path,
                layer_prefix=prefix,
                output_dir=tmp_path / name,
                mode="mxfp4",
            )
    bad_scales_path = tmp_path / "bad-scales-dtype.safetensors"
    bad_scales_path.write_bytes(
        builders.build_safetensors(
            {
                f"{prefix}.weight": ("U32", fixture["weight"]),
                f"{prefix}.scales": ("F8_E4M3", fixture["scales"]),
            }
        )
    )
    with pytest.raises(QuantizationError, match="unsupported safetensors dtype"):
        import_mlx_microscaling_linear_testcase(
            x,
            safetensors_path=bad_scales_path,
            layer_prefix=prefix,
            output_dir=tmp_path / "bad-scales-dtype",
            mode="mxfp4",
        )


def test_validate_testcase_rejects_invalid_microscaling_payloads(tmp_path) -> None:
    x = _input_x("float16")
    fixture = builders.mlx_microscaling_fixture(mode="mxfp4")
    result = import_mlx_microscaling_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        output_dir=tmp_path / "bad-e8m0",
        mode="mxfp4",
    )
    manifest = validate_testcase(result.path).manifest
    scale_entry = manifest["quantization_parameters"][0]
    bad_scales = fixture["scales"].copy()
    bad_scales[0, 0] = 0xFF
    codec.write_array(
        result.path / scale_entry["payload"], bad_scales, dtype="uint8"
    )
    validation = validate_testcase(result.path)
    assert not validation.valid
    assert any(issue.code == "quantization_invalid" for issue in validation.errors)

    fixture = builders.mlx_microscaling_fixture(mode="nvfp4")
    result = import_mlx_microscaling_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        output_dir=tmp_path / "bad-fp8-scale",
        mode="nvfp4",
    )
    manifest = validate_testcase(result.path).manifest
    scale_entry = manifest["quantization_parameters"][0]
    bad_scales = fixture["scales"].copy()
    bad_scales[0, 0] = 0x7F
    codec.write_array(
        result.path / scale_entry["payload"],
        bad_scales,
        dtype="float8_e4m3fn",
    )
    validation = validate_testcase(result.path)
    assert not validation.valid
    assert any(issue.code == "quantization_invalid" for issue in validation.errors)

    fixture = builders.mlx_microscaling_fixture(mode="nvfp4", global_scale=1.5)
    result = import_mlx_microscaling_linear_testcase(
        x,
        fixture["weight"],
        fixture["scales"],
        output_dir=tmp_path / "bad-global-scale",
        mode="nvfp4",
        global_scale=fixture["global_scale"],
    )
    manifest = validate_testcase(result.path).manifest
    global_entry = next(
        item
        for item in manifest["quantization_parameters"]
        if item["dtype"] == "float32"
    )
    codec.write_array(
        result.path / global_entry["payload"],
        np.asarray(np.nan, dtype=np.float32),
        dtype="float32",
    )
    validation = validate_testcase(result.path)
    assert not validation.valid
    assert any(issue.code == "quantization_invalid" for issue in validation.errors)


def test_microscaling_importer_lazy_exports() -> None:
    from inferref import quantization
    from inferref.quantization import importers

    names = (
        "import_mlx_microscaling_linear_testcase",
        "import_mlx_microscaling_weight",
    )
    for name in names:
        assert name in quantization.__all__
        assert name in importers.__all__
        assert getattr(quantization, name) is getattr(importers, name)


def test_quantization_import_does_not_load_numpy_until_microscaling_access() -> None:
    script = (
        "import sys\n"
        "import inferref.quantization as quantization\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'import_mlx_microscaling_weight' in quantization.__all__\n"
        "assert 'import_mlx_microscaling_linear_testcase' in quantization.__all__\n"
        "assert 'numpy' not in sys.modules\n"
        "assert quantization.import_mlx_microscaling_weight is not None\n"
        "assert 'numpy' in sys.modules\n"
        "print('micro-lazy-ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "micro-lazy-ok" in result.stdout
