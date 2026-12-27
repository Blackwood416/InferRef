"""Offline quantization importer projection, fail-closed and no-Torch tests."""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from inferref.quantization import (
    QuantizationError,
    QuantizationSpec,
    dequantize,
    quantization_fingerprint,
)
from inferref.quantization.importers import (
    GGUFModel,
    GGUFTensorInfo,
    ImportedQuantization,
    import_awq,
    import_gguf,
    import_gptq,
    import_torchao,
    parse_gguf,
)
from inferref.tensor import codec, pack_subbyte

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "quantization_importers"
GGUF_ROOT = FIXTURE_ROOT / "gguf"


def _load_builders():
    spec = importlib.util.spec_from_file_location(
        "quantization_importer_fixtures", FIXTURE_ROOT / "builders.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builders = _load_builders()


# -- helpers ---------------------------------------------------------------


def tensor_view(array, dtype):
    array = np.asarray(array)
    if dtype in {"int4", "uint4", "int2", "uint2"}:
        payload = pack_subbyte(array, dtype)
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


def parameter_tensor(item, value_id):
    if value_id == item.spec.scale_value_id:
        dtype = "float32"
    elif value_id == item.spec.zero_point_value_id:
        dtype = item.spec.zero_point_dtype
    else:
        dtype = "float32"
    return tensor_view(item.parameters[value_id], dtype)


def dequantize_import(item):
    codes = tensor_view(item.codes, item.spec.storage_dtype)
    values = {
        value_id: parameter_tensor(item, value_id)
        for value_id in item.spec.dependencies
    }
    return dequantize(codes, item.spec, values=values)


def assert_roundtrip(item, expected):
    assert isinstance(item, ImportedQuantization)
    assert QuantizationSpec.from_dict(
        json.loads(json.dumps(item.spec.to_dict()))
    ) == item.spec
    assert item.codes.shape == expected["shape"]
    np.testing.assert_array_equal(item.codes, expected["codes"])
    assert item.parameters[item.spec.scale_value_id].dtype == np.dtype("float32")
    np.testing.assert_array_equal(
        item.parameters[item.spec.scale_value_id], expected["scales"]
    )
    if expected.get("zero_points") is not None:
        np.testing.assert_array_equal(
            item.parameters[item.spec.zero_point_value_id],
            expected["zero_points"],
        )
    if expected.get("codebook") is not None:
        np.testing.assert_array_equal(
            item.parameters[item.spec.codebook_value_id], expected["codebook"]
        )
    actual = dequantize_import(item)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected["dequant"])
    codes = tensor_view(item.codes, item.spec.storage_dtype)
    values = {
        value_id: parameter_tensor(item, value_id)
        for value_id in item.spec.dependencies
    }
    first = quantization_fingerprint(codes, item.spec, values=values)
    second = quantization_fingerprint(codes, item.spec, values=values)
    assert first == second and len(first) == 64


def _single_tensor_gguf(
    ggml_type, dims, payload, *, version=3, metadata=None, offset=0, name="w"
):
    return builders.build_gguf(
        version,
        list(metadata or []),
        [builders.pack_tensor_info(name, dims, ggml_type, offset)],
        payload,
    )


def _q8_0_gguf(d):
    return _single_tensor_gguf(
        8, (32,), builders.pack_q8_0_block(d, np.zeros(32, dtype=np.int8))
    )


def _q4_0_gguf(d):
    return _single_tensor_gguf(
        2, (32,), builders.pack_q4_0_block(d, np.zeros(32, dtype=np.uint8))
    )


def _q4_1_gguf(d, m):
    return _single_tensor_gguf(
        3, (32,), builders.pack_q4_1_block(d, m, np.zeros(32, dtype=np.uint8))
    )


def _q4_k_gguf(d, dmin, scs, mins):
    payload = builders.pack_q4_k_block(
        d, dmin, scs, mins, np.zeros(256, dtype=np.uint8)
    )
    return _single_tensor_gguf(12, (256,), payload)


def _q2_k_gguf(d, dmin, scs, mins):
    payload = builders.pack_q2_k_block(
        d, dmin, scs, mins, np.zeros(256, dtype=np.uint8)
    )
    return _single_tensor_gguf(10, (256,), payload)


# -- GGUF fixtures and parsing ---------------------------------------------


@pytest.mark.parametrize(
    ("filename", "builder"),
    [
        ("q8_0.gguf", builders.q8_0_fixture),
        ("q4_0.gguf", builders.q4_0_fixture),
        ("q4_1.gguf", builders.q4_1_fixture),
        ("q4_k.gguf", builders.q4_k_fixture),
        ("q2_k.gguf", builders.q2_k_fixture),
        ("metadata.gguf", builders.metadata_fixture),
        ("two_tensors.gguf", builders.two_tensors_fixture),
    ],
)
def test_committed_gguf_fixtures_match_deterministic_builders(filename, builder):
    first = builder()["data"]
    second = builder()["data"]
    assert first == second
    assert (GGUF_ROOT / filename).read_bytes() == first


def test_parse_gguf_metadata_types_alignment_and_tensor_info():
    fixture = builders.metadata_fixture()
    model = parse_gguf(fixture["data"])
    assert isinstance(model, GGUFModel)
    assert model.version == 3
    assert model.metadata == fixture["metadata"]
    assert model.alignment == 64
    assert model.data_offset % 64 == 0
    assert model.data_offset > len(fixture["data"]) - 36
    assert len(model.tensors) == 1
    info = model.tensor("weight")
    assert isinstance(info, GGUFTensorInfo)
    assert info.dims == (32, 1)
    assert info.logical_shape == (1, 32)
    assert info.ggml_type == 8
    assert info.ggml_type_name == "Q8_0"
    assert info.offset == 0
    assert info.nbytes == 34
    raw = model.raw_tensor("weight")
    assert len(raw) == 34
    with pytest.raises(QuantizationError):
        model.tensor("missing")
    with pytest.raises(QuantizationError):
        model.raw_tensor("missing")
    # bytearray input is accepted and not mutated
    buffer = bytearray(fixture["data"])
    snapshot = bytes(buffer)
    parsed = parse_gguf(buffer)
    assert parsed.tensors == model.tensors
    assert bytes(buffer) == snapshot
    assert parse_gguf(memoryview(fixture["data"])).tensors == model.tensors


def test_parse_gguf_defaults_to_version_two_and_alignment_32():
    model = parse_gguf(builders.q8_0_fixture()["data"])
    assert model.version == 2
    assert model.metadata == {}
    assert model.alignment == 32
    assert model.data_offset % 32 == 0
    info = model.tensor("weight")
    assert info.dims == (32, 2)
    assert info.logical_shape == (2, 32)


GGUF_PROFILES = [
    pytest.param(
        builders.q8_0_fixture,
        None,
        None,
        "affine-int8/v1",
        "int8",
        None,
        id="Q8_0",
    ),
    pytest.param(
        builders.q4_0_fixture,
        11,
        None,
        "affine-uint4/v1",
        "uint4",
        None,
        id="Q4_0",
    ),
    pytest.param(
        builders.q4_1_fixture,
        11,
        None,
        "affine-uint4/v1",
        "uint4",
        None,
        id="Q4_1",
    ),
    pytest.param(
        builders.q4_k_fixture,
        11,
        None,
        "affine-uint4/v1",
        "uint4",
        None,
        id="Q4_K",
    ),
    pytest.param(
        builders.q2_k_fixture,
        None,
        11,
        "lut-q2/v1",
        "uint2",
        "gguf-q2k/v1",
        id="Q2_K",
    ),
]


def test_gguf_nibble_and_subblock_layout_is_pinned() -> None:
    codes32 = (
        (np.arange(32) * 3 + np.arange(32) // 16) % 16
    ).astype(np.uint8)
    q4_0 = _single_tensor_gguf(
        2, (32,), builders.pack_q4_0_block(0.5, codes32)
    )
    item = import_gguf(
        q4_0, tensor_name="w", scale_value_id=10, zero_point_value_id=11
    )
    np.testing.assert_array_equal(item.codes, codes32)

    q4_1 = _single_tensor_gguf(
        3, (32,), builders.pack_q4_1_block(0.5, -4.0, codes32)
    )
    item = import_gguf(
        q4_1, tensor_name="w", scale_value_id=10, zero_point_value_id=11
    )
    np.testing.assert_array_equal(item.codes, codes32)

    codes_q4k = (
        (np.arange(256) % 16) + (np.arange(256) // 32)
    ).astype(np.uint8) % 16
    q4_k = _single_tensor_gguf(
        12,
        (256,),
        builders.pack_q4_k_block(1.0, 0.0, [1] * 8, [0] * 8, codes_q4k),
    )
    item = import_gguf(
        q4_k, tensor_name="w", scale_value_id=10, zero_point_value_id=11
    )
    np.testing.assert_array_equal(item.codes, codes_q4k)

    codes_q2k = (
        (np.arange(256) % 4)
        + (np.arange(256) // 16)
        + (np.arange(256) % 16 // 4) * (np.arange(256) // 64)
    ).astype(np.uint8) % 4
    q2_k = _single_tensor_gguf(
        10,
        (256,),
        builders.pack_q2_k_block(1.0, 0.0, [1] * 16, [0] * 16, codes_q2k),
    )
    item = import_gguf(
        q2_k,
        tensor_name="w",
        scale_value_id=10,
        codebook_value_id=11,
    )
    np.testing.assert_array_equal(item.codes, codes_q2k)


@pytest.mark.parametrize(
    ("builder", "zero_id", "codebook_id", "scheme", "storage", "identity"),
    GGUF_PROFILES,
)
def test_gguf_profiles_project_and_roundtrip(
    builder, zero_id, codebook_id, scheme, storage, identity
):
    fixture = builder()
    item = import_gguf(
        fixture["data"],
        tensor_name=fixture["tensor"],
        scale_value_id=10,
        zero_point_value_id=zero_id,
        codebook_value_id=codebook_id,
    )
    expected = fixture["expected"]
    spec = item.spec
    assert spec.scheme == scheme
    assert spec.storage_dtype == storage
    assert spec.granularity == "per_group"
    assert spec.group_size == 32
    assert spec.logical_shape == expected["shape"]
    assert spec.parameter_shape == expected["scales"].shape
    assert spec.zero_point_value_id == zero_id
    assert spec.codebook_value_id == codebook_id
    assert spec.codebook == identity
    if scheme == "lut-q2/v1":
        assert spec.axis is None
        assert spec.rounding == "none"
        assert spec.saturation == "none"
        assert spec.dependencies == (10, 11)
    else:
        assert spec.axis == len(expected["shape"]) - 1
        assert spec.rounding == "nearest_even"
        assert spec.saturation == "clamp"
        assert spec.dependencies == ((10,) if zero_id is None else (10, 11))
    assert_roundtrip(item, expected)


def test_gguf_import_accepts_bytearray_without_mutation():
    fixture = builders.q4_0_fixture()
    buffer = bytearray(fixture["data"])
    snapshot = bytes(buffer)
    item = import_gguf(
        buffer,
        tensor_name="weight",
        scale_value_id=10,
        zero_point_value_id=11,
    )
    assert bytes(buffer) == snapshot
    assert_roundtrip(item, fixture["expected"])


def test_gguf_two_tensors_selection_and_offsets():
    fixture = builders.two_tensors_fixture()
    model = parse_gguf(fixture["data"])
    assert [info.name for info in model.tensors] == ["a", "b"]
    assert [info.offset for info in model.tensors] == [0, 32]
    assert [info.nbytes for info in model.tensors] == [18, 34]
    first = import_gguf(
        fixture["data"],
        tensor_name="a",
        scale_value_id=10,
        zero_point_value_id=11,
    )
    np.testing.assert_array_equal(first.codes, fixture["a"]["codes"])
    np.testing.assert_array_equal(first.parameters[10], fixture["a"]["scales"])
    np.testing.assert_array_equal(first.parameters[11], fixture["a"]["zero_points"])
    second = import_gguf(
        fixture["data"], tensor_name="b", scale_value_id=10
    )
    np.testing.assert_array_equal(second.codes, fixture["b"]["codes"])
    np.testing.assert_array_equal(second.parameters[10], fixture["b"]["scales"])
    with pytest.raises(QuantizationError):
        import_gguf(fixture["data"], tensor_name="missing", scale_value_id=10)


@pytest.mark.parametrize("zero", [0, 1, 2, 3])
def test_gguf_q2k_codebook_for_each_shared_zero_point(zero):
    fixture = builders.q2_k_fixture(zero=zero)
    item = import_gguf(
        fixture["data"],
        tensor_name="weight",
        scale_value_id=10,
        codebook_value_id=11,
    )
    assert item.spec.codebook == "gguf-q2k/v1"
    np.testing.assert_array_equal(
        item.parameters[11],
        np.array([-zero, 1 - zero, 2 - zero, 3 - zero], dtype=np.float32),
    )
    assert_roundtrip(item, fixture["expected"])


# -- GGUF fail-closed negatives --------------------------------------------


@pytest.mark.parametrize(
    "data",
    [
        b"GGUF",
        b"BAD!" + struct.pack("<IQQ", 3, 0, 0),
        builders.build_gguf(1, [], [], b""),
        builders.build_gguf(4, [], [], b""),
        builders.build_gguf(3, [], [], b"")[:10],
        builders.build_gguf(3, [builders.pack_kv("k", 0, 1)], [], b"")[:16],
        builders.q8_0_fixture()["data"][:-1],
    ],
)
def test_gguf_rejects_bad_magic_version_and_truncation(data):
    with pytest.raises(QuantizationError):
        parse_gguf(data)


@pytest.mark.parametrize("data", ["not bytes", None, 123, [1, 2, 3]])
def test_gguf_rejects_non_bytes_input(data):
    with pytest.raises(QuantizationError):
        parse_gguf(data)


def test_gguf_rejects_alignment_padding_exceeding_file():
    fixture = builders.metadata_fixture()
    model = parse_gguf(fixture["data"])
    truncated = fixture["data"][: model.data_offset - 8]
    with pytest.raises(QuantizationError, match="alignment"):
        parse_gguf(truncated)


def test_gguf_rejects_unknown_metadata_types_and_malformed_values():
    unknown_type = builders.pack_string("k") + struct.pack("<I", 13)
    with pytest.raises(QuantizationError, match="metadata value type"):
        parse_gguf(builders.build_gguf(3, [unknown_type], [], b""))
    unknown_array_type = builders.pack_kv("k", 9, (13, []))
    with pytest.raises(QuantizationError, match="metadata value type"):
        parse_gguf(builders.build_gguf(3, [unknown_array_type], [], b""))
    huge_array = (
        builders.pack_string("k")
        + struct.pack("<I", 9)
        + struct.pack("<I", 0)
        + struct.pack("<Q", 1000)
    )
    with pytest.raises(QuantizationError, match="truncated"):
        parse_gguf(builders.build_gguf(3, [huge_array], [], b""))
    bad_bool = builders.pack_string("k") + struct.pack("<I", 7) + struct.pack("<B", 2)
    with pytest.raises(QuantizationError, match="bool"):
        parse_gguf(builders.build_gguf(3, [bad_bool], [], b""))
    bad_utf8 = (
        builders.pack_string("k")
        + struct.pack("<I", 8)
        + struct.pack("<Q", 1)
        + b"\xff"
    )
    with pytest.raises(QuantizationError, match="UTF-8"):
        parse_gguf(builders.build_gguf(3, [bad_utf8], [], b""))
    duplicate = [builders.pack_kv("k", 0, 1), builders.pack_kv("k", 0, 2)]
    with pytest.raises(QuantizationError, match="duplicate"):
        parse_gguf(builders.build_gguf(3, duplicate, [], b""))


def test_parse_gguf_metadata_arrays_all_13_element_types_and_nesting():
    array_cases = [
        ("arr_u8", 0, [0, 1, 255], int),
        ("arr_i8", 1, [-128, 0, 127], int),
        ("arr_u16", 2, [0, 1024, 65535], int),
        ("arr_i16", 3, [-32768, -1, 32767], int),
        ("arr_u32", 4, [0, 100_000, 2**32 - 1], int),
        ("arr_i32", 5, [-(2**31), -7, 2**31 - 1], int),
        ("arr_f32", 6, [-1.5, 0.0, 2.25], float),
        ("arr_bool", 7, [False, True, False, True], bool),
        ("arr_str", 8, ["", "hello", "caf\u00e9", "\U0001f680"], str),
        ("arr_u64", 10, [0, 2**63, 2**64 - 1], int),
        ("arr_i64", 11, [-(2**63), 0, 2**63 - 1], int),
        ("arr_f64", 12, [-3.25, 0.0, 6.5], float),
    ]
    metadata_entries = [
        builders.pack_kv(key, 9, (tag, values))
        for key, tag, values, _ in array_cases
    ]
    metadata_entries.append(
        builders.pack_kv("arr_nested", 9, (9, [(4, [1, 2]), (4, []), (4, [3])]))
    )
    for tag in range(13):
        metadata_entries.append(builders.pack_kv(f"empty_{tag}", 9, (tag, [])))

    raw = builders.build_gguf(3, metadata_entries, [], b"")
    for source in (raw, memoryview(raw)):
        model = parse_gguf(source)
        for key, _, expected_values, expected_type in array_cases:
            actual = model.metadata[key]
            assert actual == tuple(expected_values)
            assert all(type(elem) is expected_type for elem in actual)
        nested = model.metadata["arr_nested"]
        assert nested == ((1, 2), (), (3,))
        assert all(type(elem) is int for sub in nested for elem in sub)
        for tag in range(13):
            assert model.metadata[f"empty_{tag}"] == ()


def test_gguf_rejects_malformed_metadata_arrays():
    # Truncated scalar arrays where count <= remaining but count * item_size > remaining.
    for tag, count, payload_bytes in ((4, 3, b"\x00" * 8), (10, 2, b"\x00" * 10)):
        entry = (
            builders.pack_string("k")
            + struct.pack("<IIQ", 9, tag, count)
            + payload_bytes
        )
        raw = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + entry
        with pytest.raises(QuantizationError, match="truncated"):
            parse_gguf(raw)

    # Truncated string array: truncated length field and truncated string payload.
    trunc_len = (
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + builders.pack_string("k")
        + struct.pack("<IIQ", 9, 8, 2)
        + struct.pack("<Q", 0)
        + b"\x00" * 4
    )
    trunc_payload = (
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + builders.pack_string("k")
        + struct.pack("<IIQ", 9, 8, 1)
        + struct.pack("<Q", 10)
        + b"abcde"
    )
    for raw in (trunc_len, trunc_payload):
        for source in (raw, memoryview(raw)):
            with pytest.raises(QuantizationError, match="truncated"):
                parse_gguf(source)

    # Invalid UTF-8 inside string array (both invalid byte and incomplete multibyte).
    for bad_bytes in (b"\xff", b"\xc3"):
        bad_str_array = builders.build_gguf(
            3,
            [
                builders.pack_string("k")
                + struct.pack("<IIQ", 9, 8, 2)
                + builders.pack_string("ok")
                + struct.pack("<Q", len(bad_bytes))
                + bad_bytes
            ],
            [],
            b"",
        )
        for source in (bad_str_array, memoryview(bad_str_array)):
            with pytest.raises(QuantizationError, match="UTF-8"):
                parse_gguf(source)

    # Non-binary bytes inside boolean array.
    for bad_val in (2, 255):
        bad_bool_array = builders.build_gguf(
            3,
            [
                builders.pack_string("k")
                + struct.pack("<IIQ", 9, 7, 3)
                + bytes([0, bad_val, 1])
            ],
            [],
            b"",
        )
        with pytest.raises(QuantizationError, match="bool"):
            parse_gguf(bad_bool_array)

    # Nested arrays at max depth (8) succeed, while depth 9 fails closed.
    def _nested_array(depth: int):
        val = (0, [1])
        for _ in range(depth - 1):
            val = (9, [val])
        return val

    ok_nested = builders.build_gguf(
        3, [builders.pack_kv("k", 9, _nested_array(8))], [], b""
    )
    assert parse_gguf(ok_nested).metadata["k"] == ((((((((1,),),),),),),),)

    too_deep = builders.build_gguf(
        3, [builders.pack_kv("k", 9, _nested_array(9))], [], b""
    )
    with pytest.raises(QuantizationError, match="nested too deeply"):
        parse_gguf(too_deep)

    # Empty array with unknown element type still fails closed.
    bad_empty = builders.build_gguf(
        3, [builders.pack_kv("k", 9, (99, []))], [], b""
    )
    with pytest.raises(QuantizationError, match="metadata value type"):
        parse_gguf(bad_empty)


def test_parse_and_import_gguf_memoryview_variants_and_zero_copy():
    fixture = builders.q4_0_fixture()
    raw = fixture["data"]

    # bytes input keeps bytes on GGUFModel.data and returns bytes from raw_tensor.
    bytes_model = parse_gguf(raw)
    assert isinstance(bytes_model.data, bytes)
    assert isinstance(bytes_model.raw_tensor("weight"), bytes)

    # bytearray input is not mutated, stores a read-only memoryview, and avoids copying.
    ba = bytearray(raw)
    snapshot = bytes(ba)
    ba_model = parse_gguf(ba)
    assert bytes(ba) == snapshot
    assert isinstance(ba_model.data, memoryview)
    assert ba_model.data.readonly is True
    assert isinstance(ba_model.raw_tensor("weight"), bytes)
    assert np.shares_memory(
        np.frombuffer(ba_model.data, dtype=np.uint8),
        np.frombuffer(ba, dtype=np.uint8),
    )

    # Contiguous 1-D memoryview avoids full-buffer copy.
    mv = memoryview(raw)
    mv_model = parse_gguf(mv)
    assert isinstance(mv_model.data, memoryview)
    assert mv_model.data.readonly is True
    assert isinstance(mv_model.raw_tensor("weight"), bytes)
    assert mv_model.raw_tensor("weight") == bytes_model.raw_tensor("weight")
    assert np.shares_memory(
        np.frombuffer(mv_model.data, dtype=np.uint8),
        np.frombuffer(mv, dtype=np.uint8),
    )
    assert_roundtrip(
        import_gguf(mv, tensor_name="weight", scale_value_id=10, zero_point_value_id=11),
        fixture["expected"],
    )

    # Sliced C-contiguous memoryview avoids copying.
    padded = b"\xaa\xbb\xcc" + raw + b"\xdd\xee"
    sliced_mv = memoryview(padded)[3 : 3 + len(raw)]
    sliced_model = parse_gguf(sliced_mv)
    assert isinstance(sliced_model.data, memoryview)
    assert sliced_model.data.readonly is True
    assert sliced_model.tensors == bytes_model.tensors
    assert np.shares_memory(
        np.frombuffer(sliced_model.data, dtype=np.uint8),
        np.frombuffer(sliced_mv, dtype=np.uint8),
    )
    assert_roundtrip(
        import_gguf(
            sliced_mv, tensor_name="weight", scale_value_id=10, zero_point_value_id=11
        ),
        fixture["expected"],
    )

    # Multi-dimensional C-contiguous memoryview with non-byte format casts in place.
    pad_len = (-len(raw)) % 8
    arr_2d = np.frombuffer(raw + b"\x00" * pad_len, dtype=np.uint32).reshape(-1, 2)
    mv_2d = memoryview(arr_2d)
    model_2d = parse_gguf(mv_2d)
    assert isinstance(model_2d.data, memoryview)
    assert model_2d.data.readonly is True
    assert model_2d.tensors == bytes_model.tensors
    assert np.shares_memory(
        np.frombuffer(model_2d.data, dtype=np.uint8),
        arr_2d.view(np.uint8),
    )
    assert_roundtrip(
        import_gguf(
            mv_2d, tensor_name="weight", scale_value_id=10, zero_point_value_id=11
        ),
        fixture["expected"],
    )

    # Non-contiguous strided memoryview falls back safely without raising.
    interleaved = np.zeros((len(raw), 2), dtype=np.uint8)
    interleaved[:, 0] = np.frombuffer(raw, dtype=np.uint8)
    non_contig_mv = memoryview(interleaved[:, 0])
    assert non_contig_mv.c_contiguous is False
    non_contig_model = parse_gguf(non_contig_mv)
    assert isinstance(non_contig_model.data, memoryview)
    assert non_contig_model.data.readonly is True
    assert non_contig_model.tensors == bytes_model.tensors
    assert non_contig_model.raw_tensor("weight") == bytes_model.raw_tensor("weight")
    assert_roundtrip(
        import_gguf(
            non_contig_mv,
            tensor_name="weight",
            scale_value_id=10,
            zero_point_value_id=11,
        ),
        fixture["expected"],
    )


@pytest.mark.parametrize(
    "alignment_entry",
    [
        builders.pack_kv("general.alignment", 4, 0),
        builders.pack_kv("general.alignment", 4, 3),
        builders.pack_kv("general.alignment", 4, 48),
        builders.pack_kv("general.alignment", 8, "32"),
        builders.pack_kv("general.alignment", 7, True),
    ],
)
def test_gguf_rejects_invalid_general_alignment(alignment_entry):
    data = builders.build_gguf(3, [alignment_entry], [], b"")
    with pytest.raises(QuantizationError, match="alignment"):
        parse_gguf(data)


@pytest.mark.parametrize("ggml_type", [0, 1, 11, 13, 99])
def test_gguf_rejects_unknown_or_unsupported_ggml_types(ggml_type):
    data = builders.build_gguf(
        3, [], [builders.pack_tensor_info("w", (32,), ggml_type, 0)], b""
    )
    with pytest.raises(QuantizationError, match="ggml type"):
        parse_gguf(data)


def test_gguf_rejects_duplicate_tensor_names():
    payload = builders.pack_q8_0_block(0.5, np.zeros(32, dtype=np.int8))
    tensors = [
        builders.pack_tensor_info("w", (32,), 8, 0),
        builders.pack_tensor_info("w", (32,), 8, 34),
    ]
    data = builders.build_gguf(3, [], tensors, payload + payload)
    with pytest.raises(QuantizationError, match="duplicate"):
        parse_gguf(data)


@pytest.mark.parametrize(
    ("dims", "ggml_type"),
    [
        ((16, 2), 8),
        ((48, 2), 2),
        ((32, 3), 12),
        ((32, 3), 10),
        ((), 8),
        ((32, 1, 1, 1, 1), 8),
        ((0, 2), 8),
        ((2**63, 1), 8),
    ],
)
def test_gguf_rejects_shape_mismatches_and_bad_ranks(dims, ggml_type):
    data = builders.build_gguf(
        3, [], [builders.pack_tensor_info("w", dims, ggml_type, 0)], b"\x00" * 4096
    )
    with pytest.raises(QuantizationError):
        parse_gguf(data)


@pytest.mark.parametrize("offset", [1, 34, 100, 2**63])
def test_gguf_rejects_out_of_bounds_tensor_offsets(offset):
    payload = builders.pack_q8_0_block(0.5, np.zeros(32, dtype=np.int8))
    data = builders.build_gguf(
        3, [], [builders.pack_tensor_info("w", (32,), 8, offset)], payload
    )
    with pytest.raises(QuantizationError, match="out of bounds"):
        parse_gguf(data)


@pytest.mark.parametrize(
    ("d", "m"),
    [
        (0.0, 0.0),
        (-0.5, -1.0),
        (0.5, 1.0),
        (0.5, -0.3),
        (0.5, -8.0),
        (float("nan"), 0.0),
        (float("inf"), 0.0),
    ],
)
def test_gguf_rejects_nonrepresentable_q4_1(d, m):
    with pytest.raises(QuantizationError):
        import_gguf(
            _q4_1_gguf(d, m),
            tensor_name="w",
            scale_value_id=10,
            zero_point_value_id=11,
        )


def test_gguf_accepts_representable_q4_1():
    item = import_gguf(
        _q4_1_gguf(0.5, -4.0),
        tensor_name="w",
        scale_value_id=10,
        zero_point_value_id=11,
    )
    np.testing.assert_array_equal(item.parameters[10], [0.5])
    np.testing.assert_array_equal(item.parameters[11], [8])


@pytest.mark.parametrize(
    ("d", "dmin", "scs", "mins"),
    [
        (0.5, 0.25, [0] * 8, [0] * 8),
        (0.0, 0.25, [1] * 8, [2] * 8),
        (-0.5, -0.25, [1] * 8, [2] * 8),
        (0.5, 0.25, [2] * 8, [3] * 8),
        (0.5, 0.25, [1] * 8, [40] * 8),
        (0.5, -0.25, [1] * 8, [2] * 8),
        (float("nan"), 0.25, [1] * 8, [2] * 8),
        (0.5, float("inf"), [1] * 8, [2] * 8),
    ],
)
def test_gguf_rejects_nonrepresentable_q4_k(d, dmin, scs, mins):
    with pytest.raises(QuantizationError):
        import_gguf(
            _q4_k_gguf(d, dmin, scs, mins),
            tensor_name="w",
            scale_value_id=10,
            zero_point_value_id=11,
        )


def test_gguf_accepts_q4_k_with_maximum_six_bit_scales_and_mins():
    item = import_gguf(
        _q4_k_gguf(0.5, 0.5, [63] * 8, [63] * 8),
        tensor_name="w",
        scale_value_id=10,
        zero_point_value_id=11,
    )
    np.testing.assert_array_equal(item.parameters[10], [31.5] * 8)
    np.testing.assert_array_equal(item.parameters[11], [1] * 8)


@pytest.mark.parametrize(
    ("d", "dmin", "scs", "mins"),
    [
        (0.5, 0.5, [1] * 16, [1] * 15 + [2]),
        (0.5, 0.5, [1, 2] * 8, [1, 2] * 8),
        (0.5, 0.5, [1] * 16, [4] * 16),
        (0.5, 0.25, [1] * 16, [1] * 16),
        (0.5, 0.5, [0] * 16, [0] * 16),
        (0.0, 0.5, [1] * 16, [1] * 16),
        (float("nan"), 0.5, [1] * 16, [1] * 16),
    ],
)
def test_gguf_rejects_nonrepresentable_q2_k(d, dmin, scs, mins):
    with pytest.raises(QuantizationError):
        import_gguf(
            _q2_k_gguf(d, dmin, scs, mins),
            tensor_name="w",
            scale_value_id=10,
            codebook_value_id=11,
        )


@pytest.mark.parametrize("d", [0.0, -0.5, float("nan"), float("inf")])
def test_gguf_q8_0_rejects_nonpositive_or_nonfinite_scale(d):
    with pytest.raises(QuantizationError):
        import_gguf(_q8_0_gguf(d), tensor_name="w", scale_value_id=10)


@pytest.mark.parametrize("d", [0.0, -0.5, float("nan"), float("inf")])
def test_gguf_q4_0_rejects_nonpositive_or_nonfinite_scale(d):
    with pytest.raises(QuantizationError):
        import_gguf(
            _q4_0_gguf(d),
            tensor_name="w",
            scale_value_id=10,
            zero_point_value_id=11,
        )


def test_gguf_parameter_id_requirements_fail_closed():
    q8 = builders.q8_0_fixture()["data"]
    with pytest.raises(QuantizationError):
        import_gguf(
            q8, tensor_name="weight", scale_value_id=10, zero_point_value_id=11
        )
    with pytest.raises(QuantizationError):
        import_gguf(
            q8, tensor_name="weight", scale_value_id=10, codebook_value_id=11
        )
    q4_0 = builders.q4_0_fixture()["data"]
    with pytest.raises(QuantizationError):
        import_gguf(q4_0, tensor_name="weight", scale_value_id=10)
    with pytest.raises(QuantizationError):
        import_gguf(
            q4_0,
            tensor_name="weight",
            scale_value_id=10,
            zero_point_value_id=11,
            codebook_value_id=12,
        )
    q4_k = builders.q4_k_fixture()["data"]
    with pytest.raises(QuantizationError):
        import_gguf(q4_k, tensor_name="weight", scale_value_id=10)
    q2 = builders.q2_k_fixture()["data"]
    with pytest.raises(QuantizationError):
        import_gguf(q2, tensor_name="weight", scale_value_id=10)
    with pytest.raises(QuantizationError):
        import_gguf(
            q2,
            tensor_name="weight",
            scale_value_id=10,
            zero_point_value_id=11,
            codebook_value_id=12,
        )
    with pytest.raises(QuantizationError):
        import_gguf(
            q4_0,
            tensor_name="weight",
            scale_value_id=10,
            zero_point_value_id=10,
        )
    with pytest.raises(QuantizationError):
        import_gguf(q4_0, tensor_name="weight", scale_value_id=-1, zero_point_value_id=11)


# -- AWQ / GPTQ -------------------------------------------------------------


def _import_packed(
    layout: str,
    state,
    *,
    awq_pack_order: str = "linear",
    gptq_version: int = 2,
):
    if layout == "awq":
        return import_awq(
            state,
            scale_value_id=10,
            zero_point_value_id=11,
            pack_order=awq_pack_order,
        )
    return import_gptq(
        state,
        scale_value_id=10,
        zero_point_value_id=11,
        gptq_version=gptq_version,
    )


@pytest.mark.parametrize(
    ("layout", "pack_order", "gptq_version"),
    [
        ("awq", "awq_gemm", 2),
        ("awq", "linear", 2),
        ("gptq", "linear", 1),
        ("gptq", "linear", 2),
    ],
)
@pytest.mark.parametrize("scale_dtype", ["float32", "float16", "bfloat16"])
def test_packed_affine_projection_and_roundtrip(
    layout, scale_dtype, pack_order, gptq_version
):
    fixture = builders.packed_affine_fixture(
        layout,
        scale_dtype=scale_dtype,
        awq_pack_order=pack_order,
        gptq_version=gptq_version,
    )
    state = fixture["state"]
    expected = fixture["expected"]
    snapshots = {
        key: value.copy()
        for key, value in state.items()
        if isinstance(value, np.ndarray)
    }
    assert np.any(state["qweight"] < 0)
    item = _import_packed(
        layout,
        state,
        awq_pack_order=pack_order,
        gptq_version=gptq_version,
    )
    spec = item.spec
    assert spec.scheme == "affine-uint4/v1"
    assert spec.storage_dtype == "uint4"
    assert spec.granularity == "per_group"
    assert spec.axis == 1
    assert spec.group_size == 4
    assert spec.logical_shape == (16, 8)
    assert spec.parameter_shape == (16, 2)
    assert spec.zero_point_value_id == 11
    assert spec.zero_point_dtype == "uint8"
    assert spec.rounding == "nearest_even"
    assert spec.saturation == "clamp"
    assert spec.dependencies == (10, 11)
    assert_roundtrip(item, expected)
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(state[key], snapshot)
    # Results are owned copies, not views into the input arrays.
    item.codes[0, 0] = 0
    item.parameters[10][0, 0] = -1.0
    item.parameters[11][0, 0] = 0
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(state[key], snapshot)


def test_packed_affine_explicit_layout_mapping():
    # GPTQ packs input features low-to-high inside each int32 word.
    word = np.array([0x76543210], dtype=np.uint32).view(np.int32)
    gptq_state = {
        "qweight": np.tile(word, (1, 8)),
        "qzeros": np.zeros((2, 1), dtype=np.int32),
        "scales": np.ones((2, 8), dtype=np.float32),
        "bits": 4,
        "group_size": 4,
        "desc_act": False,
    }
    item = import_gptq(
        gptq_state, scale_value_id=10, zero_point_value_id=11, gptq_version=2
    )
    assert item.codes.shape == (8, 8)
    np.testing.assert_array_equal(
        item.codes[0], np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint8)
    )
    # AWQ packs output features low-to-high inside each int32 word.
    awq_state = {
        "qweight": np.tile(word, (2, 1)),
        "qzeros": np.zeros((1, 1), dtype=np.int32),
        "scales": np.ones((1, 8), dtype=np.float32),
        "bits": 4,
        "group_size": 2,
        "desc_act": False,
    }
    item = import_awq(
        awq_state, scale_value_id=10, zero_point_value_id=11, pack_order="linear"
    )
    assert item.codes.shape == (8, 2)
    np.testing.assert_array_equal(
        item.codes[:, 0], np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint8)
    )
    np.testing.assert_array_equal(item.codes[:, 1], item.codes[:, 0])


def test_awq_gemm_interleaved_order_matches_autoawq():
    # AutoAWQ GEMM stores logical output channels in nibble positions
    # [0, 2, 4, 6, 1, 3, 5, 7], so unpacking applies the inverse permutation
    # [0, 4, 1, 5, 2, 6, 3, 7] to both qweight and qzeros.
    word = np.array([0x76543210], dtype=np.uint32).view(np.int32)
    state = {
        "qweight": np.tile(word, (2, 1)),
        "qzeros": np.tile(word, (1, 1)),
        "scales": np.ones((1, 8), dtype=np.float32),
        "bits": 4,
        "group_size": 2,
        "desc_act": False,
    }
    item = import_awq(
        state, scale_value_id=10, zero_point_value_id=11, pack_order="awq_gemm"
    )
    expected = np.array([0, 4, 1, 5, 2, 6, 3, 7], dtype=np.uint8)
    np.testing.assert_array_equal(item.codes[:, 0], expected)
    np.testing.assert_array_equal(item.codes[:, 1], expected)
    np.testing.assert_array_equal(item.parameters[11][:, 0], expected)


def test_awq_requires_explicit_pack_order():
    state = deepcopy(builders.packed_affine_fixture("awq")["state"])
    with pytest.raises(TypeError):
        import_awq(state, scale_value_id=10, zero_point_value_id=11)
    for value in ("bogus", "", None, 0):
        with pytest.raises(QuantizationError):
            import_awq(
                state,
                scale_value_id=10,
                zero_point_value_id=11,
                pack_order=value,
            )


def test_gptq_requires_explicit_version_and_rejects_v1_overflow():
    fixture = builders.packed_affine_fixture("gptq", gptq_version=2)
    state = deepcopy(fixture["state"])
    with pytest.raises(TypeError):
        import_gptq(state, scale_value_id=10, zero_point_value_id=11)
    for value in (0, 3, True, "2", None):
        with pytest.raises(QuantizationError):
            import_gptq(
                state,
                scale_value_id=10,
                zero_point_value_id=11,
                gptq_version=value,
            )
    # GPTQ v1 stores zero_point - 1; raw 15 would become 16, outside uint4.
    overflow = deepcopy(state)
    overflow["qzeros"] = np.full((2, 2), 0xFFFFFFFF, dtype=np.uint32).view(np.int32)
    with pytest.raises(QuantizationError):
        import_gptq(
            overflow,
            scale_value_id=10,
            zero_point_value_id=11,
            gptq_version=1,
        )


@pytest.mark.parametrize("layout", ["awq", "gptq"])
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("bits", 8),
        ("bits", 2),
        ("bits", True),
        ("bits", 4.0),
        ("bits", "4"),
        ("desc_act", True),
        ("desc_act", 0),
        ("desc_act", None),
        ("group_size", 0),
        ("group_size", -4),
        ("group_size", 3),
        ("group_size", True),
        ("group_size", 4.0),
    ],
)
def test_packed_affine_rejects_invalid_scalar_fields(layout, key, value):
    state = deepcopy(builders.packed_affine_fixture(layout)["state"])
    state[key] = value
    with pytest.raises(QuantizationError):
        _import_packed(layout, state)


@pytest.mark.parametrize("layout", ["awq", "gptq"])
@pytest.mark.parametrize(
    ("key", "kind"),
    [
        ("qweight", "int64"),
        ("qweight", "uint32"),
        ("qweight", "float32"),
        ("qweight", "list"),
        ("qweight", "flat"),
        ("qzeros", "int64"),
        ("qzeros", "float32"),
        ("qzeros", "list"),
        ("qzeros", "wrong_rows"),
        ("qzeros", "wrong_cols"),
        ("scales", "float64"),
        ("scales", "int32"),
        ("scales", "uint8"),
        ("scales", "list"),
        ("scales", "wrong_shape"),
        ("scales", "nan"),
        ("scales", "inf"),
        ("scales", "zero"),
        ("scales", "negative"),
    ],
)
def test_packed_affine_rejects_invalid_arrays(layout, key, kind):
    state = deepcopy(builders.packed_affine_fixture(layout)["state"])
    value = state[key]
    if kind == "int64":
        state[key] = value.astype(np.int64)
    elif kind == "uint32":
        state[key] = value.astype(np.uint32)
    elif kind == "float32":
        state[key] = value.astype(np.float32)
    elif kind == "float64":
        state[key] = value.astype(np.float64)
    elif kind == "int32":
        state[key] = value.astype(np.int32)
    elif kind == "uint8":
        state[key] = value.astype(np.uint8)
    elif kind == "list":
        state[key] = value.tolist()
    elif kind == "flat":
        state[key] = value.reshape(-1)
    elif kind == "wrong_rows":
        state[key] = np.zeros((1, value.shape[1]), dtype=value.dtype)
    elif kind == "wrong_cols":
        state[key] = np.zeros((value.shape[0], value.shape[1] - 1), dtype=value.dtype)
    elif kind == "wrong_shape":
        state[key] = np.ones((2, 15), dtype=np.float32)
    elif kind == "nan":
        state[key] = np.full(value.shape, np.nan, dtype=np.float32)
    elif kind == "inf":
        state[key] = np.full(value.shape, np.inf, dtype=np.float32)
    elif kind == "zero":
        state[key] = np.zeros(value.shape, dtype=np.float32)
    elif kind == "negative":
        state[key] = -np.ones(value.shape, dtype=np.float32)
    with pytest.raises(QuantizationError):
        _import_packed(layout, state)


@pytest.mark.parametrize("layout", ["awq", "gptq"])
def test_packed_affine_rejects_unknown_and_missing_keys(layout):
    base = builders.packed_affine_fixture(layout)["state"]
    for key in ("qweight", "qzeros", "scales", "bits", "group_size", "desc_act"):
        state = deepcopy(base)
        del state[key]
        with pytest.raises(QuantizationError):
            _import_packed(layout, state)
    state = deepcopy(base)
    state["extra"] = 0
    with pytest.raises(QuantizationError):
        _import_packed(layout, state)
    with pytest.raises(QuantizationError):
        _import_packed(layout, [])


def test_gptq_rejects_out_features_not_divisible_by_eight():
    state = {
        "qweight": np.zeros((1, 6), dtype=np.int32),
        "qzeros": np.zeros((2, 1), dtype=np.int32),
        "scales": np.ones((2, 6), dtype=np.float32),
        "bits": 4,
        "group_size": 4,
        "desc_act": False,
    }
    with pytest.raises(QuantizationError):
        import_gptq(
            state, scale_value_id=10, zero_point_value_id=11, gptq_version=2
        )


def test_awq_rejects_group_count_mismatch():
    state = deepcopy(builders.packed_affine_fixture("awq")["state"])
    state["qzeros"] = np.zeros((1, 2), dtype=np.int32)
    with pytest.raises(QuantizationError):
        import_awq(
            state,
            scale_value_id=10,
            zero_point_value_id=11,
            pack_order="linear",
        )


@pytest.mark.parametrize("layout", ["awq", "gptq"])
def test_packed_affine_rejects_nonfinite_bfloat16_scales(layout):
    base = builders.packed_affine_fixture(layout)["state"]
    for bits in (0x7FC0, 0x0000, 0x8000):  # NaN, +0, -0 in bfloat16
        state = deepcopy(base)
        state["scales"] = np.full(
            state["scales"].shape, bits, dtype=np.uint16
        )
        with pytest.raises(QuantizationError):
            _import_packed(layout, state)


# -- TorchAO ----------------------------------------------------------------


TORCHAO_FIXTURES = [
    pytest.param(
        builders.torchao_int8_fixture,
        11,
        "per_group",
        1,
        4,
        (2, 2),
        id="int8-asymmetric",
    ),
    pytest.param(
        builders.torchao_int8_symmetric_fixture,
        None,
        "per_tensor",
        None,
        None,
        (),
        id="int8-symmetric",
    ),
    pytest.param(
        builders.torchao_int4_fixture,
        11,
        "per_group",
        1,
        4,
        (2, 2),
        id="int4-uint8",
    ),
    pytest.param(
        builders.torchao_int4_signed_fixture,
        11,
        "per_group",
        1,
        4,
        (2, 2),
        id="int4-signed-int8",
    ),
]


@pytest.mark.parametrize(
    ("builder", "zero_id", "granularity", "axis", "group_size", "parameter_shape"),
    TORCHAO_FIXTURES,
)
def test_torchao_projection_and_roundtrip(
    builder, zero_id, granularity, axis, group_size, parameter_shape
):
    fixture = builder()
    state = fixture["state"]
    expected = fixture["expected"]
    snapshots = {
        key: value.copy()
        for key, value in state.items()
        if isinstance(value, np.ndarray)
    }
    item = import_torchao(
        state, scale_value_id=10, zero_point_value_id=zero_id
    )
    spec = item.spec
    assert spec.scheme == expected["scheme"]
    assert spec.storage_dtype == expected["storage"]
    assert spec.granularity == granularity
    assert spec.axis == axis
    assert spec.group_size == group_size
    assert spec.logical_shape == expected["codes"].shape
    assert spec.parameter_shape == parameter_shape
    assert spec.zero_point_value_id == zero_id
    assert spec.dependencies == ((10,) if zero_id is None else (10, 11))
    assert_roundtrip(item, expected)
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(state[key], snapshot)
    item.codes[0, 0] = 0
    item.parameters[10][...] = -1.0
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(state[key], snapshot)


def test_torchao_accepts_explicit_uint8_code_dtype():
    fixture = builders.torchao_int4_fixture()
    state = deepcopy(fixture["state"])
    state["code_dtype"] = "uint8"
    item = import_torchao(state, scale_value_id=10, zero_point_value_id=11)
    assert item.spec.scheme == "affine-uint4/v1"
    assert_roundtrip(item, fixture["expected"])


def test_torchao_axis_and_granularity_variants():
    fixture = builders.torchao_int8_fixture()
    codes = fixture["state"]["weight"]
    scale = np.array([0.5] * 8, dtype=np.float32)
    state = {
        "weight": codes,
        "scale": scale,
        "bits": 8,
        "group_size": None,
        "granularity": "per_axis",
        "axis": 1,
        "layout": "affine",
    }
    item = import_torchao(state, scale_value_id=10)
    assert item.spec.parameter_shape == (8,)
    expected = codes.astype(np.float32) * scale
    np.testing.assert_array_equal(dequantize_import(item), expected)
    state = {
        "weight": codes,
        "scale": np.full((1, 8), 0.25, dtype=np.float32),
        "bits": 8,
        "group_size": 2,
        "granularity": "per_group",
        "axis": 0,
        "layout": "affine",
    }
    item = import_torchao(state, scale_value_id=10)
    assert item.spec.parameter_shape == (1, 8)
    np.testing.assert_array_equal(
        dequantize_import(item), codes.astype(np.float32) * 0.25
    )


class _FakeTensor:
    def __init__(self, array):
        self.dtype = array.dtype
        self.shape = array.shape


def _torchao_base(kind="int8"):
    if kind == "int8":
        return deepcopy(builders.torchao_int8_fixture()["state"])
    return deepcopy(builders.torchao_int4_fixture()["state"])


def test_torchao_rejects_unknown_missing_keys_and_layout():
    base = _torchao_base()
    for extra in ("extra", "desc_act", "scheme"):
        state = deepcopy(base)
        state[extra] = False
        with pytest.raises(QuantizationError):
            import_torchao(state, scale_value_id=10, zero_point_value_id=11)
    for key in (
        "weight",
        "scale",
        "bits",
        "group_size",
        "granularity",
        "axis",
        "layout",
    ):
        state = deepcopy(base)
        del state[key]
        with pytest.raises(QuantizationError):
            import_torchao(state, scale_value_id=10, zero_point_value_id=11)
    for layout in ("int4_weight_only", "affine-int4/v1", None, 1, "AFFINE"):
        state = deepcopy(base)
        state["layout"] = layout
        with pytest.raises(QuantizationError):
            import_torchao(state, scale_value_id=10, zero_point_value_id=11)
    with pytest.raises(QuantizationError):
        import_torchao([], scale_value_id=10, zero_point_value_id=11)


@pytest.mark.parametrize("bits", [2, 3, 16, True, "4", 8.0])
def test_torchao_rejects_invalid_bits(bits):
    state = _torchao_base()
    state["bits"] = bits
    with pytest.raises(QuantizationError):
        import_torchao(state, scale_value_id=10, zero_point_value_id=11)


def test_torchao_rejects_bits_and_weight_dtype_mismatches():
    int4 = _torchao_base("int4")
    # int8 bits=4 requires explicit code_dtype="int8"
    signed_state = deepcopy(int4)
    signed_state["weight"] = signed_state["weight"].astype(np.int8)
    with pytest.raises(QuantizationError):
        import_torchao(signed_state, scale_value_id=10, zero_point_value_id=11)
    # uint8 codes cannot declare code_dtype="int8"
    unsigned_with_int8 = deepcopy(int4)
    unsigned_with_int8["code_dtype"] = "int8"
    with pytest.raises(QuantizationError):
        import_torchao(unsigned_with_int8, scale_value_id=10, zero_point_value_id=11)
    # bits=8 requires int8 codes
    bits8_uint8 = deepcopy(int4)
    bits8_uint8["bits"] = 8
    bits8_uint8["zero_point"] = bits8_uint8["zero_point"].astype(np.int8)
    with pytest.raises(QuantizationError):
        import_torchao(bits8_uint8, scale_value_id=10, zero_point_value_id=11)
    bits8_with_uint8_decl = deepcopy(_torchao_base())
    bits8_with_uint8_decl["code_dtype"] = "uint8"
    with pytest.raises(QuantizationError):
        import_torchao(bits8_with_uint8_decl, scale_value_id=10, zero_point_value_id=11)
    for dtype in (np.int16, np.int32, np.float32):
        state = deepcopy(int4)
        state["weight"] = state["weight"].astype(dtype)
        with pytest.raises(QuantizationError):
            import_torchao(state, scale_value_id=10, zero_point_value_id=11)
    for code_dtype in ("uint4", "int32", None, 8):
        state = deepcopy(int4)
        state["code_dtype"] = code_dtype
        with pytest.raises(QuantizationError):
            import_torchao(state, scale_value_id=10, zero_point_value_id=11)


@pytest.mark.parametrize(
    "shape", [(16,), (2, 2, 4), (0, 8), (2, 0)]
)
def test_torchao_rejects_weight_shape(shape):
    state = _torchao_base()
    state["weight"] = np.zeros(shape, dtype=np.int8)
    with pytest.raises(QuantizationError):
        import_torchao(state, scale_value_id=10, zero_point_value_id=11)


def test_torchao_rejects_out_of_range_codes():
    unsigned = _torchao_base("int4")
    unsigned["weight"] = unsigned["weight"].copy()
    unsigned["weight"][0, 0] = 16
    with pytest.raises(QuantizationError):
        import_torchao(unsigned, scale_value_id=10, zero_point_value_id=11)
    signed = deepcopy(builders.torchao_int4_signed_fixture()["state"])
    signed["weight"] = signed["weight"].copy()
    signed["weight"][0, 0] = 8
    with pytest.raises(QuantizationError):
        import_torchao(signed, scale_value_id=10, zero_point_value_id=11)
    signed = deepcopy(builders.torchao_int4_signed_fixture()["state"])
    signed["weight"] = signed["weight"].copy()
    signed["weight"][0, 0] = -9
    with pytest.raises(QuantizationError):
        import_torchao(signed, scale_value_id=10, zero_point_value_id=11)


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("scale", "list"),
        ("scale", "fake"),
        ("scale", "float16"),
        ("scale", "float64"),
        ("scale", "int32"),
        ("scale", "wrong_shape"),
        ("scale", "nan"),
        ("scale", "inf"),
        ("scale", "zero"),
        ("scale", "negative"),
        ("zero_point", "list"),
        ("zero_point", "fake"),
        ("zero_point", "wrong_dtype"),
        ("zero_point", "int32"),
        ("zero_point", "wrong_shape"),
    ],
)
def test_torchao_rejects_invalid_scale_and_zero_point(kind, value):
    state = _torchao_base()
    array = state[kind]
    if value == "list":
        state[kind] = array.tolist()
    elif value == "fake":
        state[kind] = _FakeTensor(array)
    elif value == "float16":
        state[kind] = array.astype(np.float16)
    elif value == "float64":
        state[kind] = array.astype(np.float64)
    elif value == "int32":
        state[kind] = array.astype(np.int32)
    elif value == "wrong_dtype":
        state[kind] = array.astype(np.uint8)
    elif value == "wrong_shape":
        state[kind] = np.ones((2, 1), dtype=array.dtype)
    elif value == "nan":
        state[kind] = np.full(array.shape, np.nan, dtype=np.float32)
    elif value == "inf":
        state[kind] = np.full(array.shape, np.inf, dtype=np.float32)
    elif value == "zero":
        state[kind] = np.zeros(array.shape, dtype=np.float32)
    elif value == "negative":
        state[kind] = -np.ones(array.shape, dtype=np.float32)
    with pytest.raises(QuantizationError):
        import_torchao(state, scale_value_id=10, zero_point_value_id=11)


def test_torchao_rejects_out_of_range_zero_points():
    unsigned = _torchao_base("int4")
    unsigned["zero_point"] = unsigned["zero_point"].copy()
    unsigned["zero_point"][0, 0] = 16
    with pytest.raises(QuantizationError):
        import_torchao(unsigned, scale_value_id=10, zero_point_value_id=11)
    signed = deepcopy(builders.torchao_int4_signed_fixture()["state"])
    signed["zero_point"] = signed["zero_point"].copy()
    signed["zero_point"][0, 0] = 8
    with pytest.raises(QuantizationError):
        import_torchao(signed, scale_value_id=10, zero_point_value_id=11)
    signed = deepcopy(builders.torchao_int4_signed_fixture()["state"])
    signed["zero_point"] = signed["zero_point"].copy()
    signed["zero_point"][0, 0] = -9
    with pytest.raises(QuantizationError):
        import_torchao(signed, scale_value_id=10, zero_point_value_id=11)


def test_torchao_zero_point_id_pairing_fails_closed():
    state = _torchao_base()
    with pytest.raises(QuantizationError):
        import_torchao(state, scale_value_id=10, zero_point_value_id=None)
    symmetric = deepcopy(builders.torchao_int8_symmetric_fixture()["state"])
    with pytest.raises(QuantizationError):
        import_torchao(symmetric, scale_value_id=10, zero_point_value_id=11)
    symmetric["zero_point"] = None
    with pytest.raises(QuantizationError):
        import_torchao(symmetric, scale_value_id=10, zero_point_value_id=11)
    with pytest.raises(QuantizationError):
        import_torchao(state, scale_value_id=10, zero_point_value_id=10)


@pytest.mark.parametrize(
    "overrides",
    [
        {"granularity": "per_block"},
        {"granularity": "blockwise"},
        {"granularity": "per_tensor", "axis": 0, "group_size": None},
        {"granularity": "per_tensor", "axis": None, "group_size": 4},
        {"granularity": "per_axis", "axis": 1, "group_size": 4},
        {"granularity": "per_axis", "axis": None, "group_size": None},
        {"granularity": "per_group", "axis": 1, "group_size": None},
        {"granularity": "per_group", "axis": None, "group_size": 4},
        {"granularity": "per_group", "axis": 2, "group_size": 4},
        {"granularity": "per_group", "axis": 1, "group_size": 0},
        {"granularity": "per_group", "axis": 1, "group_size": -1},
        {"granularity": "per_group", "axis": 1, "group_size": True},
        {"granularity": "per_group", "axis": True, "group_size": 4},
    ],
)
def test_torchao_rejects_invalid_granularity_axis_and_group_size(overrides):
    state = _torchao_base()
    state.update(overrides)
    with pytest.raises(QuantizationError):
        import_torchao(state, scale_value_id=10, zero_point_value_id=11)


# -- No-Torch / no third-party runtime subprocess ---------------------------


def test_importers_run_without_torch_or_third_party_dependencies():
    script = r"""
import os, sys
from pathlib import Path
import numpy as np

class Blocker:
    FORBIDDEN = (
        "torch", "torchvision", "functorch", "torchao", "safetensors",
        "transformers", "autoawq", "auto_gptq",
    )
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.FORBIDDEN:
            raise ImportError(f"blocked third-party import: {name}")
        return None

sys.meta_path.insert(0, Blocker())
fixture_root = Path(os.environ["IMPORTER_FIXTURE_ROOT"])
sys.path.insert(0, str(fixture_root))
import builders

from inferref.quantization import dequantize
from inferref.quantization.importers import (
    import_awq, import_gguf, import_gptq, import_mlx_affine_linear_testcase,
    import_mlx_affine_weight, import_torchao, parse_gguf,
    unpack_mlx_uint32_weight,
)
from inferref.tensor import codec, pack_subbyte

def view(array, dtype):
    array = np.asarray(array)
    payload = pack_subbyte(array, dtype) if dtype in {"int4", "uint4", "int2", "uint2"} else array.tobytes()
    return codec.decode(codec.encode(dtype=dtype, shape=array.shape,
                                     stride=codec.contiguous_stride(array.shape), payload=payload))

def roundtrip(item):
    codes = view(item.codes, item.spec.storage_dtype)
    values = {}
    for value_id in item.spec.dependencies:
        dtype = "float32" if value_id != item.spec.zero_point_value_id else item.spec.zero_point_dtype
        values[value_id] = view(item.parameters[value_id], dtype)
    return dequantize(codes, item.spec, values=values)

gguf_dir = fixture_root / "gguf"
for name in ("q8_0.gguf", "q4_0.gguf", "q4_1.gguf", "q4_k.gguf", "q2_k.gguf", "metadata.gguf"):
    data = (gguf_dir / name).read_bytes()
    model = parse_gguf(data)
    assert len(model.tensors) == 1

for builder, zero_id, codebook_id in (
    (builders.q8_0_fixture, None, None),
    (builders.q4_0_fixture, 11, None),
    (builders.q4_1_fixture, 11, None),
    (builders.q4_k_fixture, 11, None),
    (builders.q2_k_fixture, None, 11),
):
    fixture = builder()
    item = import_gguf(fixture["data"], tensor_name="weight", scale_value_id=10,
                       zero_point_value_id=zero_id, codebook_value_id=codebook_id)
    np.testing.assert_array_equal(roundtrip(item), fixture["expected"]["dequant"])

for layout in ("awq", "gptq"):
    if layout == "awq":
        fixture = builders.packed_affine_fixture("awq", awq_pack_order="awq_gemm")
        item = import_awq(
            fixture["state"], scale_value_id=10, zero_point_value_id=11,
            pack_order="awq_gemm",
        )
    else:
        fixture = builders.packed_affine_fixture("gptq", gptq_version=1)
        item = import_gptq(
            fixture["state"], scale_value_id=10, zero_point_value_id=11,
            gptq_version=1,
        )
    np.testing.assert_array_equal(roundtrip(item), fixture["expected"]["dequant"])

for builder, zero_id in (
    (builders.torchao_int8_fixture, 11),
    (builders.torchao_int8_symmetric_fixture, None),
    (builders.torchao_int4_fixture, 11),
    (builders.torchao_int4_signed_fixture, 11),
):
    fixture = builder()
    item = import_torchao(fixture["state"], scale_value_id=10, zero_point_value_id=zero_id)
    np.testing.assert_array_equal(roundtrip(item), fixture["expected"]["dequant"])

mlx_fixture = builders.mlx_affine_fixture(bits=4, group_size=32)
assert unpack_mlx_uint32_weight(
    np.array([0x01234567], dtype=np.uint32), bits=4
).tolist() == [7, 6, 5, 4, 3, 2, 1, 0]
mlx_item = import_mlx_affine_weight(
    mlx_fixture["weight"], mlx_fixture["scales"], mlx_fixture["biases"],
    bits=4, group_size=32, scale_value_id=10, bias_value_id=11,
)
np.testing.assert_array_equal(roundtrip(mlx_item), mlx_fixture["dequant"])
assert callable(import_mlx_affine_linear_testcase)

for name in Blocker.FORBIDDEN:
    assert name not in sys.modules, name

import inferref.quantization as quantization
from inferref.quantization import importers as importer_module
for name in (
    "ImportedQuantization", "GGUFModel", "GGUFTensorInfo",
    "parse_gguf", "import_gguf", "import_awq", "import_gptq", "import_torchao",
    "unpack_mlx_uint32_weight", "import_mlx_affine_weight",
    "import_mlx_affine_linear_testcase",
):
    assert name in quantization.__all__
    assert getattr(quantization, name) is getattr(importer_module, name)
print("importers-without-torch: ok")
"""
    env = dict(os.environ)
    env["IMPORTER_FIXTURE_ROOT"] = str(FIXTURE_ROOT)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "importers-without-torch: ok" in result.stdout


def test_quantization_lazy_importer_exports() -> None:
    from inferref import quantization
    from inferref.quantization import importers

    names = (
        "ImportedQuantization",
        "GGUFModel",
        "GGUFTensorInfo",
        "parse_gguf",
        "import_gguf",
        "import_awq",
        "import_gptq",
        "import_torchao",
        "unpack_mlx_uint32_weight",
        "import_mlx_affine_weight",
        "import_mlx_affine_linear_testcase",
    )
    for name in names:
        assert name in quantization.__all__
        assert getattr(quantization, name) is getattr(importers, name)


def test_quantization_import_is_stdlib_only_until_importer_access() -> None:
    script = (
        "import sys\n"
        "import inferref.quantization as quantization\n"
        "assert 'numpy' not in sys.modules\n"
        "assert quantization.import_awq is not None\n"
        "assert 'numpy' in sys.modules\n"
        "print('lazy-ok')\n"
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
    assert "lazy-ok" in result.stdout
