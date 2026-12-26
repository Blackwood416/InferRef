from __future__ import annotations

import struct

import numpy as np
import pytest

from inferref.ir.dtypes import (
    PACKED_DTYPES,
    dtype_bits,
    dtype_code,
    dtype_itemsize,
    dtype_payload_nbytes,
    packed_tail_mask,
)
from inferref.ir.tensor_value import TensorValueRecord
from inferref.tensor import (
    codec,
    pack_nibbles,
    pack_subbyte,
    unpack_nibbles,
    unpack_subbyte,
)


@pytest.mark.parametrize("dtype,carrier", [("int4", "int8"), ("uint4", "uint8")])
def test_all_byte_pairs(dtype, carrier, tmp_path):
    expected = [value for byte in range(256) for value in (byte % 16, byte // 16)]
    if dtype == "int4":
        expected = [value if value < 8 else value - 16 for value in expected]
    codes = np.array(expected, dtype=carrier).reshape(16, 32)
    payload = bytes(range(256))
    assert pack_nibbles(codes, dtype) == payload
    assert unpack_nibbles(payload, dtype, 512).tolist() == expected
    path = codec.write_array(tmp_path / "packed.irtensor", codes, dtype=dtype)
    tensor = codec.read(path)
    assert tensor.tensor_format_version == 2
    assert tensor.nbytes == 256
    assert tensor.data.tolist() == codes.tolist()
    assert tensor.as_float32().tolist() == codes.tolist()
    assert tensor.payload_bytes() == payload
    assert codec.read_header(path).payload_nbytes == 256
    assert tensor.dtype == dtype
    assert dtype_code(dtype) == (18 if dtype == "int4" else 19)
    assert dtype_bits(dtype) == 4
    with pytest.raises(ValueError, match="sub-byte"):
        dtype_itemsize(dtype)


@pytest.mark.parametrize("dtype,carrier", [("int2", "int8"), ("uint2", "uint8")])
def test_all_two_bit_bytes(dtype, carrier, tmp_path):
    expected = [
        (byte >> (2 * slot)) & 0x3
        for byte in range(256)
        for slot in range(4)
    ]
    if dtype == "int2":
        expected = [value if value < 2 else value - 4 for value in expected]
    codes = np.array(expected, dtype=carrier).reshape(16, 64)
    payload = bytes(range(256))
    assert pack_subbyte(codes, dtype) == payload
    unpacked = unpack_subbyte(payload, dtype, 1024)
    assert unpacked.dtype == np.dtype(carrier)
    assert unpacked.flags.c_contiguous
    assert unpacked.flags.writeable
    assert unpacked.nbytes == 1024
    assert unpacked.tolist() == expected
    path = codec.write_array(tmp_path / f"packed-{dtype}.irtensor", codes, dtype=dtype)
    tensor = codec.read(path)
    assert tensor.tensor_format_version == 2
    assert tensor.nbytes == 256
    assert tensor.data.dtype == np.dtype(carrier)
    assert tensor.data.tolist() == codes.tolist()
    assert tensor.as_float32().tolist() == codes.tolist()
    assert tensor.payload_bytes() == payload
    assert codec.read_header(path).payload_nbytes == 256
    assert tensor.dtype == dtype


@pytest.mark.parametrize(
    ("dtype", "carrier", "numels"),
    [
        ("int4", "int8", [0, 1, 2, 3, 8, 9]),
        ("uint4", "uint8", [0, 1, 2, 3, 8, 9]),
        ("int2", "int8", [0, 1, 2, 3, 4, 5, 6, 7, 8]),
        ("uint2", "uint8", [0, 1, 2, 3, 4, 5, 6, 7, 8]),
    ],
)
def test_unpack_subbyte_carrier_layout_and_memory_bounds(dtype, carrier, numels):
    low, high = {"int4": (-8, 8), "uint4": (0, 16), "int2": (-2, 2), "uint2": (0, 4)}[dtype]
    rng = np.random.default_rng(123)
    for numel in numels:
        values = rng.integers(low, high, size=numel, dtype=carrier)
        payload = pack_subbyte(values, dtype)
        unpacked = unpack_subbyte(payload, dtype, numel)
        assert unpacked.shape == (numel,)
        assert unpacked.dtype == np.dtype(carrier)
        assert unpacked.flags.c_contiguous
        assert unpacked.flags.writeable
        assert unpacked.nbytes == numel
        if unpacked.base is not None:
            assert unpacked.base.nbytes == numel
        assert np.array_equal(unpacked, values)
        # Verify mutating the returned array succeeds and does not raise.
        if numel:
            unpacked[0] = unpacked[0]


@pytest.mark.parametrize("shape", [(), (0,), (2, 0, 3), (1,), (3,), (3, 3)])
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
def test_scalar_empty_odd_shapes(dtype, shape, tmp_path):
    codes = np.ones(shape, dtype="int8" if dtype == "int4" else "uint8")
    path = codec.write_array(tmp_path / "p.irtensor", codes, dtype=dtype)
    tensor = codec.read(path)
    assert tensor.data.shape == shape
    assert tensor.nbytes == (codes.size + 1) // 2
    assert TensorValueRecord(dtype=dtype, shape=shape).logical_nbytes == tensor.nbytes
    assert dtype_payload_nbytes(dtype, codes.size) == tensor.nbytes
    assert np.array_equal(tensor.data, codes)
    if codes.size % 2:
        assert path.read_bytes()[-1] & 0xf0 == 0


@pytest.mark.parametrize("dtype,values", [
    ("int4", np.array([-9], dtype=np.int8)), ("int4", np.array([8], dtype=np.int8)),
    ("uint4", np.array([16], dtype=np.uint8)), ("int4", np.array([1.5], dtype=np.float32)),
    ("uint4", np.array([-1], dtype=np.int8)),
])
def test_no_truncation_or_implicit_cast(dtype, values, tmp_path):
    with pytest.raises(ValueError):
        codec.write_array(tmp_path / "bad.irtensor", values, dtype=dtype)
    assert not (tmp_path / "bad.irtensor").exists()


@pytest.mark.parametrize("fault", ["padding", "short", "length", "legacy_version", "future_version"])
def test_malformed_wire_rejected_by_both_readers(fault, tmp_path):
    blob = bytearray(codec.encode(dtype="int4", shape=(3,), stride=(1,), payload=b"\x87\x0f"))
    if fault == "padding":
        blob[-1] |= 0x10
    elif fault == "short":
        blob.pop()
    elif fault == "length":
        struct.pack_into("<Q", blob, 26, 3)
        blob.append(0)
    else:
        struct.pack_into("<H", blob, 4, 1 if fault == "legacy_version" else 3)
    path = tmp_path / "bad.irtensor"
    path.write_bytes(blob)
    with pytest.raises(ValueError):
        codec.decode(blob)
    with pytest.raises(ValueError):
        codec.read_header(path)


def test_legacy_writers_keep_version_one(tmp_path):
    path = codec.write_array(tmp_path / "i8.irtensor", np.array([1], dtype=np.int8))
    assert codec.read(path).tensor_format_version == 1
    blob = bytearray(path.read_bytes())
    struct.pack_into("<H", blob, 4, 2)
    with pytest.raises(ValueError, match="requires tensor_format_version 1"):
        codec.decode(blob)


def test_noncontiguous_codes_and_layout(tmp_path):
    data = np.arange(-8, 8, dtype=np.int8).reshape(4, 4).T
    path = codec.write_array(tmp_path / "view.irtensor", data, dtype="int4", stride=(1, 4), storage_offset=3)
    view = codec.read(path)
    assert np.array_equal(view.data, data)
    assert view.stride == (1, 4)
    assert view.storage_offset == 3


def test_two_bit_wire_codes_bits_and_payload_lengths():
    assert PACKED_DTYPES == frozenset({"int2", "uint2", "int4", "uint4"})
    assert dtype_code("int2") == 20
    assert dtype_code("uint2") == 21
    assert dtype_bits("int2") == 2
    assert dtype_bits("uint2") == 2
    assert dtype_bits("int4") == 4
    assert dtype_bits("uint4") == 4
    for numel in range(10):
        assert dtype_payload_nbytes("int2", numel) == (numel + 3) // 4
        assert dtype_payload_nbytes("uint2", numel) == (numel + 3) // 4
    for dtype in ("int2", "uint2"):
        with pytest.raises(ValueError, match="sub-byte"):
            dtype_itemsize(dtype)


@pytest.mark.parametrize(
    ("dtype", "carrier", "codes"),
    [
        ("int2", "int8", [-2, -1, 0, 1]),
        ("uint2", "uint8", [0, 1, 2, 3]),
    ],
)
@pytest.mark.parametrize("tail", [0, 1, 2, 3])
def test_two_bit_all_codes_and_tails(dtype, carrier, codes, tail, tmp_path):
    values = np.array((codes * 3)[: 8 + tail], dtype=carrier)
    payload = pack_subbyte(values, dtype)
    assert len(payload) == (values.size + 3) // 4
    assert unpack_subbyte(payload, dtype, values.size).tolist() == values.tolist()
    remainder = values.size % 4
    if remainder:
        assert payload[-1] & packed_tail_mask(dtype, values.size) == 0
    path = codec.write_array(tmp_path / f"{dtype}-{tail}.irtensor", values, dtype=dtype)
    tensor = codec.read(path)
    assert tensor.tensor_format_version == 2
    assert tensor.nbytes == len(payload)
    assert tensor.dtype == dtype
    assert tensor.data.tolist() == values.tolist()
    assert tensor.as_float32().tolist() == values.astype(np.float32).tolist()
    assert tensor.payload_bytes() == payload
    assert codec.read_header(path).payload_nbytes == len(payload)


@pytest.mark.parametrize(
    ("dtype", "values", "expected"),
    [
        ("uint2", [0, 1, 2, 3], b"\xe4"),
        ("int2", [-2, -1, 0, 1], b"\x4e"),
    ],
)
def test_two_bit_lsb_first_layout(dtype, values, expected):
    carrier = "int8" if dtype == "int2" else "uint8"
    assert pack_subbyte(np.array(values, dtype=carrier), dtype) == expected
    assert unpack_subbyte(expected, dtype, 4).tolist() == values
    assert pack_subbyte(np.array(values[:3], dtype=carrier), dtype)[0] == (expected[0] & 0x3F)


def test_two_bit_nonzero_tail_bits_rejected_by_validate_package(tmp_path):
    from inferref.ir.graph import Graph, GraphIO
    from inferref.ir.manifest import Manifest
    from inferref.ir.operator import OperatorRecord
    from inferref.ir.package import TracePackage
    from inferref.ir.tensor_value import CaptureInfo, TensorValueRecord
    from inferref.ir.validate import validate_package
    from inferref.ir.values import TensorRef

    root = tmp_path / "trace"
    value = TensorValueRecord(
        id=1,
        dtype="uint2",
        shape=(3,),
        stride=(1,),
        storage_id=1,
        storage_version=0,
        capture=CaptureInfo(mode="full", payload="tensors/v1.irtensor"),
    )
    graph = Graph(
        operators=[
            OperatorRecord(
                id=1,
                execution_index=0,
                namespace="aten",
                op="empty",
                overload="default",
                result=TensorRef(1),
            )
        ],
        values=[value],
        inputs=[],
        outputs=[GraphIO("out", TensorRef(1))],
    )
    graph.recompute_links()
    package = TracePackage(manifest=Manifest(), graph=graph)
    package.save(root)
    payload_path = root / "tensors" / "v1.irtensor"
    codec.write_array(payload_path, np.array([0, 1, 2], dtype=np.uint8), dtype="uint2")
    payload = bytearray(payload_path.read_bytes())
    payload[-1] |= 0x40
    payload_path.write_bytes(payload)
    errors = [
        str(issue)
        for issue in validate_package(TracePackage.load(root))
        if issue.severity == "error"
    ]
    assert any("unused high tail bits must be zero" in error for error in errors)


@pytest.mark.parametrize("dtype", ["int2", "uint2"])
@pytest.mark.parametrize("tail", [1, 2, 3])
def test_two_bit_nonzero_tail_bits_rejected_everywhere(dtype, tail, tmp_path):
    carrier = "int8" if dtype == "int2" else "uint8"
    values = np.zeros(4 + tail, dtype=carrier)
    payload = pack_subbyte(values, dtype)
    mask = packed_tail_mask(dtype, values.size)
    assert mask != 0
    for bit in range(8):
        if not mask & (1 << bit):
            continue
        bad = bytearray(payload)
        bad[-1] |= 1 << bit
        with pytest.raises(ValueError, match="tail bits"):
            unpack_subbyte(bytes(bad), dtype, values.size)
        with pytest.raises(ValueError, match="tail bits"):
            codec.encode(dtype=dtype, shape=(values.size,), stride=(1,), payload=bytes(bad))
        blob = bytearray(codec.encode(dtype=dtype, shape=(values.size,), stride=(1,), payload=payload))
        blob[-1] |= 1 << bit
        with pytest.raises(ValueError, match="tail bits"):
            codec.decode(bytes(blob))
        path = tmp_path / f"bad-{dtype}-{tail}-{bit}.irtensor"
        path.write_bytes(blob)
        with pytest.raises(ValueError, match="tail bits"):
            codec.read_header(path)


@pytest.mark.parametrize("dtype", ["int2", "uint2"])
@pytest.mark.parametrize("shape", [(), (0,), (2, 0, 3), (1,), (3,)])
def test_two_bit_scalar_and_empty_shapes(dtype, shape, tmp_path):
    carrier = "int8" if dtype == "int2" else "uint8"
    codes = np.zeros(shape, dtype=carrier)
    path = codec.write_array(tmp_path / "p.irtensor", codes, dtype=dtype)
    tensor = codec.read(path)
    assert tensor.data.shape == shape
    assert tensor.nbytes == (codes.size + 3) // 4
    assert TensorValueRecord(dtype=dtype, shape=shape).logical_nbytes == tensor.nbytes
    assert np.array_equal(tensor.data, codes)


@pytest.mark.parametrize(
    ("dtype", "values", "message"),
    [
        ("int2", np.array([2], dtype=np.int8), "codes must be in"),
        ("int2", np.array([-3], dtype=np.int8), "codes must be in"),
        ("uint2", np.array([4], dtype=np.uint8), "codes must be in"),
        ("int2", np.array([0], dtype=np.uint8), "requires logical int8"),
        ("uint2", np.array([0], dtype=np.int8), "requires logical uint8"),
        ("int2", np.array([0.0], dtype=np.float32), "requires logical int8"),
    ],
)
def test_two_bit_pack_rejects_range_and_wrong_carrier(dtype, values, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        pack_subbyte(values, dtype)
    with pytest.raises(ValueError):
        codec.write_array(tmp_path / "bad.irtensor", values, dtype=dtype)
    assert not (tmp_path / "bad.irtensor").exists()


@pytest.mark.parametrize("dtype", ["int2", "uint2"])
def test_nibble_helpers_reject_two_bit_dtypes(dtype):
    values = np.zeros(4, dtype="int8" if dtype == "int2" else "uint8")
    payload = pack_subbyte(values, dtype)
    with pytest.raises(ValueError, match="int4/uint4"):
        pack_nibbles(values, dtype)
    with pytest.raises(ValueError, match="int4/uint4"):
        unpack_nibbles(payload, dtype, 4)


def test_two_bit_unpack_rejects_wrong_length():
    with pytest.raises(ValueError, match="length"):
        unpack_subbyte(b"\x00", "uint2", 5)
    with pytest.raises(ValueError, match="length"):
        unpack_subbyte(b"\x00\x00", "int2", 3)
