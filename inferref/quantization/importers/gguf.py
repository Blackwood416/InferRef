"""Strict read-only GGUF v2/v3 parser and Q8_0/Q4_0/Q4_1/Q4_K/Q2_K projector.

Only the frozen layouts from the InferRef 0.13 importer freeze are accepted.
GGML ``dims`` are stored innermost first; the logical shape is their reverse,
matching row-major tensors and the descriptor's last-dimension grouping axis.
Blocks are indexed in flattened row-major order. No Torch or GGUF runtime is
imported, and inputs are never mutated.
"""

from __future__ import annotations

import codecs
import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from inferref.quantization.importers import ImportedQuantization, _finalize
from inferref.quantization.spec import QuantizationError, QuantizationSpec

GGUF_MAGIC = b"GGUF"
SUPPORTED_GGUF_VERSIONS = (2, 3)
DEFAULT_GGUF_ALIGNMENT = 32
_GROUP_SIZE = 32
_MAX_TENSOR_RANK = 4
_MAX_I64 = (1 << 63) - 1
_MAX_ARRAY_DEPTH = 8

_SCALAR_METADATA_FORMATS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_U8 = struct.Struct("<B")
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_SCALAR_METADATA_SPECS: dict[int, tuple[struct.Struct, str, int]] = {
    tag: (compiled := struct.Struct(fmt), fmt[1], compiled.size)
    for tag, fmt in _SCALAR_METADATA_FORMATS.items()
}
_BOOL_METADATA_TYPE = 7
_STRING_METADATA_TYPE = 8
_ARRAY_METADATA_TYPE = 9


@dataclass(frozen=True)
class _GGMLBlockLayout:
    name: str
    block_size: int
    block_nbytes: int
    zero_point: bool
    codebook: bool


_GGML_LAYOUTS: dict[int, _GGMLBlockLayout] = {
    2: _GGMLBlockLayout("Q4_0", 32, 18, True, False),
    3: _GGMLBlockLayout("Q4_1", 32, 20, True, False),
    8: _GGMLBlockLayout("Q8_0", 32, 34, False, False),
    10: _GGMLBlockLayout("Q2_K", 256, 84, False, True),
    12: _GGMLBlockLayout("Q4_K", 256, 144, True, False),
}


@dataclass(frozen=True)
class GGUFTensorInfo:
    """Validated tensor metadata; ``dims`` keeps GGML innermost-first order."""

    name: str
    dims: tuple[int, ...]
    logical_shape: tuple[int, ...]
    ggml_type: int
    ggml_type_name: str
    offset: int
    nbytes: int


@dataclass(frozen=True)
class GGUFModel:
    """Parsed GGUF header, metadata, tensor infos and immutable file bytes."""

    version: int
    metadata: Mapping[str, Any]
    alignment: int
    data_offset: int
    tensors: tuple[GGUFTensorInfo, ...]
    data: bytes | memoryview

    def tensor(self, name: str) -> GGUFTensorInfo:
        for info in self.tensors:
            if info.name == name:
                return info
        raise QuantizationError(f"GGUF tensor {name!r} was not found")

    def _raw_tensor_view(self, name: str) -> memoryview:
        info = self.tensor(name)
        start = self.data_offset + info.offset
        view = (
            self.data
            if isinstance(self.data, memoryview)
            else memoryview(self.data)
        )
        return view[start:start + info.nbytes]

    def raw_tensor(self, name: str) -> bytes:
        info = self.tensor(name)
        start = self.data_offset + info.offset
        if isinstance(self.data, bytes):
            return self.data[start:start + info.nbytes]
        return self.data[start:start + info.nbytes].tobytes()


def _as_byte_view(
    data: bytes | bytearray | memoryview,
) -> tuple[bytes | memoryview, memoryview]:
    if isinstance(data, bytes):
        return data, memoryview(data)
    if isinstance(data, bytearray):
        view = memoryview(data).toreadonly()
        return view, view
    if isinstance(data, memoryview):
        if data.c_contiguous:
            if data.ndim == 1 and data.format == "B":
                view = data.toreadonly()
            else:
                try:
                    view = data.cast("B").toreadonly()
                except (TypeError, ValueError):
                    view = memoryview(data.tobytes())
        else:
            view = memoryview(data.tobytes())
        return view, view
    raise QuantizationError("GGUF input must be bytes-like")


class _GGUFReader:
    __slots__ = ("_view", "_bytes", "_size", "_offset")

    def __init__(
        self, view: memoryview, raw_bytes: bytes | None = None
    ) -> None:
        self._view = view
        self._bytes = raw_bytes
        self._size = len(view)
        self._offset = 0

    @property
    def position(self) -> int:
        return self._offset

    @property
    def remaining(self) -> int:
        return self._size - self._offset

    def take_view(self, size: int, label: str) -> memoryview:
        offset = self._offset
        if size < 0 or size > self._size - offset:
            raise QuantizationError(f"truncated GGUF {label}")
        self._offset = offset + size
        return self._view[offset:offset + size]

    def take(self, size: int, label: str) -> bytes:
        return self.take_view(size, label).tobytes()

    def unpack_struct(self, compiled: struct.Struct, label: str) -> Any:
        offset = self._offset
        size = compiled.size
        if size > self._size - offset:
            raise QuantizationError(f"truncated GGUF {label}")
        self._offset = offset + size
        return compiled.unpack_from(self._view, offset)[0]


def _read_string(reader: _GGUFReader, label: str) -> str:
    length = reader.unpack_struct(_U64, f"{label} length")
    raw = reader.take_view(length, label)
    try:
        return codecs.utf_8_decode(raw, "strict", True)[0]
    except UnicodeDecodeError:
        raise QuantizationError(f"invalid UTF-8 in GGUF {label}") from None


def _read_metadata_value(reader: _GGUFReader, value_type: int, depth: int = 0) -> Any:
    spec = _SCALAR_METADATA_SPECS.get(value_type)
    if spec is not None:
        return reader.unpack_struct(spec[0], "metadata value")
    if value_type == _BOOL_METADATA_TYPE:
        raw = reader.unpack_struct(_U8, "bool metadata value")
        if raw not in (0, 1):
            raise QuantizationError("GGUF bool metadata value must be 0 or 1")
        return bool(raw)
    if value_type == _STRING_METADATA_TYPE:
        return _read_string(reader, "metadata string")
    if value_type == _ARRAY_METADATA_TYPE:
        if depth >= _MAX_ARRAY_DEPTH:
            raise QuantizationError("GGUF metadata arrays are nested too deeply")
        element_type = reader.unpack_struct(_U32, "array element type")
        count = reader.unpack_struct(_U64, "array count")
        if element_type not in range(13):
            raise QuantizationError(
                f"unknown GGUF metadata value type {element_type}"
            )
        if count > reader.remaining:
            raise QuantizationError("truncated GGUF metadata array")
        if count == 0:
            return ()
        element_spec = _SCALAR_METADATA_SPECS.get(element_type)
        if element_spec is not None:
            _, fmt_char, item_size = element_spec
            total_bytes = count * item_size
            if total_bytes > reader.remaining:
                raise QuantizationError("truncated GGUF metadata value")
            offset = reader._offset
            reader._offset = offset + total_bytes
            return struct.unpack_from(f"<{count}{fmt_char}", reader._view, offset)
        if element_type == _BOOL_METADATA_TYPE:
            slice_view = reader.take_view(count, "bool metadata value")
            if np.any(np.frombuffer(slice_view, dtype=np.uint8) > 1):
                raise QuantizationError("GGUF bool metadata value must be 0 or 1")
            return tuple(map(bool, slice_view))
        if element_type == _STRING_METADATA_TYPE:
            if count * 8 > reader.remaining:
                raise QuantizationError("truncated GGUF metadata string length")
            size = reader._size
            offset = reader._offset
            unpack_u64 = _U64.unpack_from
            items: list[str] = []
            append = items.append
            raw_bytes = reader._bytes
            try:
                if raw_bytes is not None:
                    for _ in range(count):
                        if offset + 8 > size:
                            raise QuantizationError(
                                "truncated GGUF metadata string length"
                            )
                        length = unpack_u64(raw_bytes, offset)[0]
                        offset += 8
                        end = offset + length
                        if end > size:
                            raise QuantizationError(
                                "truncated GGUF metadata string"
                            )
                        append(raw_bytes[offset:end].decode())
                        offset = end
                else:
                    view = reader._view
                    decode_utf8 = codecs.utf_8_decode
                    for _ in range(count):
                        if offset + 8 > size:
                            raise QuantizationError(
                                "truncated GGUF metadata string length"
                            )
                        length = unpack_u64(view, offset)[0]
                        offset += 8
                        end = offset + length
                        if end > size:
                            raise QuantizationError(
                                "truncated GGUF metadata string"
                            )
                        append(decode_utf8(view[offset:end], "strict", True)[0])
                        offset = end
            except UnicodeDecodeError:
                raise QuantizationError(
                    "invalid UTF-8 in GGUF metadata string"
                ) from None
            reader._offset = offset
            return tuple(items)
        return tuple(
            _read_metadata_value(reader, element_type, depth + 1)
            for _ in range(count)
        )
    raise QuantizationError(f"unknown GGUF metadata value type {value_type}")


def _read_metadata(reader: _GGUFReader, count: int) -> dict[str, Any]:
    if count > reader.remaining // 12:
        raise QuantizationError("truncated GGUF metadata")
    metadata: dict[str, Any] = {}
    for _ in range(count):
        key = _read_string(reader, "metadata key")
        if key in metadata:
            raise QuantizationError(f"duplicate GGUF metadata key {key!r}")
        value_type = reader.unpack_struct(_U32, "metadata value type")
        metadata[key] = _read_metadata_value(reader, value_type)
    return metadata


def _read_tensors(reader: _GGUFReader, count: int) -> tuple[GGUFTensorInfo, ...]:
    if count > reader.remaining // 24:
        raise QuantizationError("truncated GGUF tensor infos")
    tensors: list[GGUFTensorInfo] = []
    names: set[str] = set()
    for _ in range(count):
        name = _read_string(reader, "tensor name")
        if name in names:
            raise QuantizationError(f"duplicate GGUF tensor name {name!r}")
        names.add(name)
        rank = reader.unpack_struct(_U32, "tensor rank")
        if rank == 0 or rank > _MAX_TENSOR_RANK:
            raise QuantizationError(f"unsupported GGUF tensor rank {rank}")
        if rank * 8 > reader.remaining:
            raise QuantizationError("truncated GGUF tensor dimensions")
        dims = tuple(
            reader.unpack_struct(_U64, "tensor dimension") for _ in range(rank)
        )
        ggml_type = reader.unpack_struct(_U32, "tensor ggml type")
        offset = reader.unpack_struct(_U64, "tensor offset")
        layout = _GGML_LAYOUTS.get(ggml_type)
        if layout is None:
            raise QuantizationError(f"unsupported GGUF ggml type {ggml_type}")
        if any(dim == 0 or dim > _MAX_I64 for dim in dims):
            raise QuantizationError(
                "GGUF tensor dimensions must be positive int64 values"
            )
        logical_shape = tuple(reversed(dims))
        numel = math.prod(logical_shape)
        if logical_shape[-1] % _GROUP_SIZE != 0:
            raise QuantizationError(
                "GGUF tensor last dimension must be divisible by 32"
            )
        if numel % layout.block_size != 0:
            raise QuantizationError(
                f"GGUF tensor shape is not a whole number of {layout.name} blocks"
            )
        nbytes = (numel // layout.block_size) * layout.block_nbytes
        tensors.append(
            GGUFTensorInfo(
                name=name,
                dims=dims,
                logical_shape=logical_shape,
                ggml_type=ggml_type,
                ggml_type_name=layout.name,
                offset=offset,
                nbytes=nbytes,
            )
        )
    return tuple(tensors)


def parse_gguf(data: bytes | bytearray | memoryview) -> GGUFModel:
    """Parse and validate a little-endian GGUF v2/v3 file without mutation."""
    stored_data, view = _as_byte_view(data)
    reader = _GGUFReader(
        view, stored_data if isinstance(stored_data, bytes) else None
    )
    if reader.take_view(4, "magic") != GGUF_MAGIC:
        raise QuantizationError("bad GGUF magic")
    version = reader.unpack_struct(_U32, "version")
    if version not in SUPPORTED_GGUF_VERSIONS:
        raise QuantizationError(f"unsupported GGUF version {version}")
    tensor_count = reader.unpack_struct(_U64, "tensor count")
    metadata_count = reader.unpack_struct(_U64, "metadata count")
    metadata = _read_metadata(reader, metadata_count)
    tensors = _read_tensors(reader, tensor_count)
    alignment = metadata.get("general.alignment", DEFAULT_GGUF_ALIGNMENT)
    if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
        raise QuantizationError(
            "GGUF general.alignment must be a positive power of two"
        )
    data_offset = (reader.position + alignment - 1) // alignment * alignment
    total_size = len(view)
    if data_offset > total_size:
        raise QuantizationError("GGUF alignment padding exceeds file size")
    data_size = total_size - data_offset
    for info in tensors:
        if info.offset > data_size or info.nbytes > data_size - info.offset:
            raise QuantizationError(
                f"GGUF tensor {info.name!r} data offset is out of bounds"
            )
    return GGUFModel(
        version=version,
        metadata=metadata,
        alignment=alignment,
        data_offset=data_offset,
        tensors=tensors,
        data=stored_data,
    )


def _check_parameter_ids(
    layout: _GGMLBlockLayout,
    zero_point_value_id: int | None,
    codebook_value_id: int | None,
) -> None:
    if layout.zero_point:
        if zero_point_value_id is None:
            raise QuantizationError(f"{layout.name} requires a zero_point_value_id")
    elif zero_point_value_id is not None:
        raise QuantizationError(f"{layout.name} has no zero point parameter")
    if layout.codebook:
        if codebook_value_id is None:
            raise QuantizationError(f"{layout.name} requires a codebook_value_id")
    elif codebook_value_id is not None:
        raise QuantizationError(f"{layout.name} has no codebook parameter")


def import_gguf(
    data: bytes | bytearray | memoryview,
    *,
    tensor_name: str,
    scale_value_id: int,
    zero_point_value_id: int | None = None,
    codebook_value_id: int | None = None,
) -> ImportedQuantization:
    """Project one allowlisted GGUF tensor into a canonical descriptor."""
    model = parse_gguf(data)
    info = model.tensor(tensor_name)
    layout = _GGML_LAYOUTS[info.ggml_type]
    _check_parameter_ids(layout, zero_point_value_id, codebook_value_id)
    raw = model._raw_tensor_view(tensor_name)
    if info.ggml_type == 8:
        return _project_q8_0(info, raw, scale_value_id)
    if info.ggml_type == 2:
        assert zero_point_value_id is not None
        return _project_q4_0(info, raw, scale_value_id, zero_point_value_id)
    if info.ggml_type == 3:
        assert zero_point_value_id is not None
        return _project_q4_1(info, raw, scale_value_id, zero_point_value_id)
    if info.ggml_type == 12:
        assert zero_point_value_id is not None
        return _project_q4_k(info, raw, scale_value_id, zero_point_value_id)
    if info.ggml_type == 10:
        assert codebook_value_id is not None
        return _project_q2_k(info, raw, scale_value_id, codebook_value_id)
    raise QuantizationError(f"unsupported GGUF ggml type {info.ggml_type}")


def _group_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    return (*shape[:-1], shape[-1] // _GROUP_SIZE)


def _last_axis(shape: tuple[int, ...]) -> int:
    return len(shape) - 1


def _finite(values: np.ndarray, label: str) -> np.ndarray:
    if not np.all(np.isfinite(values)):
        raise QuantizationError(f"{label} must be finite")
    return values


def _fp16_column(blocks: np.ndarray, start: int) -> np.ndarray:
    column = np.ascontiguousarray(blocks[:, start:start + 2])
    return column.view("<f2").reshape(-1).astype(np.float32)


def _exact_integer_zero_point(
    ratio: np.ndarray, low: int, high: int, label: str
) -> np.ndarray:
    if not np.all(np.isfinite(ratio)):
        raise QuantizationError(f"{label} zero point ratio must be finite")
    if not np.all(ratio == np.trunc(ratio)):
        raise QuantizationError(f"{label} zero point ratio must be an integer")
    if not np.all((ratio >= low) & (ratio <= high)):
        raise QuantizationError(f"{label} zero point must be in [{low}, {high}]")
    return ratio.astype(np.uint8)


def _unpack_split_nibbles(packed: np.ndarray) -> np.ndarray:
    """Unpack GGML nibble bytes: low nibble = first half, high = second half."""
    low = packed & np.uint8(0x0F)
    high = packed >> np.uint8(4)
    return np.concatenate((low, high), axis=1)


def _affine_uint4_spec(
    info: GGUFTensorInfo, scale_value_id: int, zero_point_value_id: int
) -> QuantizationSpec:
    return QuantizationSpec(
        logical_shape=info.logical_shape,
        scale_value_id=scale_value_id,
        zero_point_value_id=zero_point_value_id,
        granularity="per_group",
        axis=_last_axis(info.logical_shape),
        group_size=_GROUP_SIZE,
        scheme="affine-uint4/v1",
        storage_dtype="uint4",
    )


def _project_q8_0(
    info: GGUFTensorInfo, raw: bytes | memoryview, scale_value_id: int
) -> ImportedQuantization:
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    scales = _finite(_fp16_column(blocks, 0), "Q8_0 scale")
    if np.any(scales <= 0):
        raise QuantizationError("Q8_0 scale must be strictly positive")
    codes = (
        np.ascontiguousarray(blocks[:, 2:34])
        .view(np.int8)
        .reshape(info.logical_shape)
    )
    spec = QuantizationSpec(
        logical_shape=info.logical_shape,
        scale_value_id=scale_value_id,
        zero_point_value_id=None,
        granularity="per_group",
        axis=_last_axis(info.logical_shape),
        group_size=_GROUP_SIZE,
        scheme="affine-int8/v1",
        storage_dtype="int8",
    )
    scale_param = scales.reshape(_group_shape(info.logical_shape))
    return _finalize(spec, codes, {scale_value_id: scale_param})


def _project_q4_0(
    info: GGUFTensorInfo,
    raw: bytes | memoryview,
    scale_value_id: int,
    zero_point_value_id: int,
) -> ImportedQuantization:
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    scales = _finite(_fp16_column(blocks, 0), "Q4_0 scale")
    if np.any(scales <= 0):
        raise QuantizationError("Q4_0 scale must be strictly positive")
    codes = _unpack_split_nibbles(blocks[:, 2:18]).reshape(info.logical_shape)
    shape = _group_shape(info.logical_shape)
    spec = _affine_uint4_spec(info, scale_value_id, zero_point_value_id)
    zero_points = np.full(shape, 8, dtype=np.uint8)
    return _finalize(
        spec,
        codes,
        {
            scale_value_id: scales.reshape(shape),
            zero_point_value_id: zero_points,
        },
    )


def _project_q4_1(
    info: GGUFTensorInfo,
    raw: bytes | memoryview,
    scale_value_id: int,
    zero_point_value_id: int,
) -> ImportedQuantization:
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 20)
    scales = _finite(_fp16_column(blocks, 0), "Q4_1 scale")
    offsets = _finite(_fp16_column(blocks, 2), "Q4_1 offset")
    if np.any(scales <= 0):
        raise QuantizationError("Q4_1 scale must be strictly positive")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            ratio = (-offsets) / scales
        except FloatingPointError:
            raise QuantizationError(
                "Q4_1 zero point ratio is not representable"
            ) from None
    zero_points = _exact_integer_zero_point(ratio, 0, 15, "Q4_1")
    # GGML Q4_1 dequantizes as d*q + m while affine-uint4/v1 computes
    # (q - z)*d = q*d - z*d, so exactness requires -z*d == m in float32.
    expected_offsets = (-(zero_points.astype(np.float32) * scales)).astype(
        np.float32
    )
    if not np.all(expected_offsets == offsets):
        raise QuantizationError(
            "Q4_1 offset is not exactly representable as -zero_point * scale"
        )
    codes = _unpack_split_nibbles(blocks[:, 4:20]).reshape(info.logical_shape)
    shape = _group_shape(info.logical_shape)
    spec = _affine_uint4_spec(info, scale_value_id, zero_point_value_id)
    return _finalize(
        spec,
        codes,
        {
            scale_value_id: scales.reshape(shape),
            zero_point_value_id: zero_points.reshape(shape),
        },
    )


def _decode_q4_k_scales(
    scales_bytes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    count = scales_bytes.shape[0]
    sc = np.empty((count, 8), dtype=np.uint8)
    mn = np.empty((count, 8), dtype=np.uint8)
    for j in range(4):
        sc[:, j] = scales_bytes[:, j] & np.uint8(0x3F)
        mn[:, j] = scales_bytes[:, j + 4] & np.uint8(0x3F)
    for j in range(4, 8):
        sc[:, j] = (scales_bytes[:, j + 4] & np.uint8(0x0F)) | (
            (scales_bytes[:, j - 4] >> np.uint8(6)) << np.uint8(4)
        )
        mn[:, j] = (scales_bytes[:, j + 4] >> np.uint8(4)) | (
            (scales_bytes[:, j] >> np.uint8(6)) << np.uint8(4)
        )
    return sc, mn


def _project_q4_k(
    info: GGUFTensorInfo,
    raw: bytes | memoryview,
    scale_value_id: int,
    zero_point_value_id: int,
) -> ImportedQuantization:
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 144)
    d = _finite(_fp16_column(blocks, 0), "Q4_K super-block scale")
    dmin = _finite(_fp16_column(blocks, 2), "Q4_K super-block min scale")
    sc, mn = _decode_q4_k_scales(blocks[:, 4:16])
    scales = (d[:, None] * sc.astype(np.float32)).astype(np.float32)
    offsets = (dmin[:, None] * mn.astype(np.float32)).astype(np.float32)
    if not np.all(np.isfinite(scales)) or not np.all(np.isfinite(offsets)):
        raise QuantizationError("Q4_K scales and offsets must be finite")
    if np.any(scales <= 0):
        raise QuantizationError("Q4_K sub-block scale must be strictly positive")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            ratio = offsets / scales
        except FloatingPointError:
            raise QuantizationError(
                "Q4_K zero point ratio is not representable"
            ) from None
    zero_points = _exact_integer_zero_point(ratio, 0, 15, "Q4_K")
    expected_offsets = (zero_points.astype(np.float32) * scales).astype(np.float32)
    if not np.all(expected_offsets == offsets):
        raise QuantizationError(
            "Q4_K offset is not exactly representable as zero_point * scale"
        )
    qs = blocks[:, 16:144]
    super_count = blocks.shape[0]
    codes = np.empty((super_count, 256), dtype=np.uint8)
    for chunk in range(4):
        qchunk = qs[:, 32 * chunk:32 * chunk + 32]
        codes[:, 64 * chunk:64 * chunk + 32] = qchunk & np.uint8(0x0F)
        codes[:, 64 * chunk + 32:64 * chunk + 64] = qchunk >> np.uint8(4)
    shape = _group_shape(info.logical_shape)
    spec = _affine_uint4_spec(info, scale_value_id, zero_point_value_id)
    return _finalize(
        spec,
        codes.reshape(info.logical_shape),
        {
            scale_value_id: scales.reshape(shape),
            zero_point_value_id: zero_points.reshape(shape),
        },
    )


def _project_q2_k(
    info: GGUFTensorInfo,
    raw: bytes | memoryview,
    scale_value_id: int,
    codebook_value_id: int,
) -> ImportedQuantization:
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 84)
    d = _finite(_fp16_column(blocks, 80), "Q2_K super-block scale")
    dmin = _finite(_fp16_column(blocks, 82), "Q2_K super-block min scale")
    scale_bytes = blocks[:, 0:16]
    sc = scale_bytes & np.uint8(0x0F)
    mn = scale_bytes >> np.uint8(4)
    scales16 = (d[:, None] * sc.astype(np.float32)).astype(np.float32)
    offsets16 = (dmin[:, None] * mn.astype(np.float32)).astype(np.float32)
    if not np.all(np.isfinite(scales16)) or not np.all(np.isfinite(offsets16)):
        raise QuantizationError("Q2_K scales and offsets must be finite")
    if np.any(scales16 == 0):
        raise QuantizationError("Q2_K sub-block scale must be nonzero")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            ratio = offsets16 / scales16
        except FloatingPointError:
            raise QuantizationError(
                "Q2_K zero point ratio is not representable"
            ) from None
    zero_points = _exact_integer_zero_point(ratio, 0, 3, "Q2_K")
    expected_offsets = (
        zero_points.astype(np.float32) * scales16
    ).astype(np.float32)
    if not np.all(expected_offsets == offsets16):
        raise QuantizationError(
            "Q2_K offset is not exactly representable as zero_point * scale"
        )
    if np.any(zero_points != zero_points.flat[0]):
        raise QuantizationError(
            "Q2_K requires one integer zero point shared by every sub-block"
        )
    # Standard GGML Q2_K has 16 scale/min sub-blocks of 16 elements. A 32-element
    # per_group block pairs adjacent sub-blocks, so each pair must share a scale.
    if not np.all(scales16[:, 0::2] == scales16[:, 1::2]):
        raise QuantizationError(
            "Q2_K paired 16-element sub-blocks must share one group scale"
        )
    group_scales = scales16[:, 0::2]
    qs = blocks[:, 16:80]
    super_count = blocks.shape[0]
    codes = np.empty((super_count, 256), dtype=np.uint8)
    for half in range(2):
        qbytes = qs[:, 32 * half:32 * half + 32]
        for plane in range(4):
            shift = 2 * plane
            base = half * 128 + plane * 32
            codes[:, base:base + 16] = (
                qbytes[:, 0:16] >> shift
            ) & np.uint8(0x03)
            codes[:, base + 16:base + 32] = (
                qbytes[:, 16:32] >> shift
            ) & np.uint8(0x03)
    zero = int(zero_points.flat[0])
    codebook = np.array(
        [-zero, 1 - zero, 2 - zero, 3 - zero], dtype=np.float32
    )
    spec = QuantizationSpec(
        logical_shape=info.logical_shape,
        scale_value_id=scale_value_id,
        zero_point_value_id=None,
        granularity="per_group",
        axis=None,
        group_size=_GROUP_SIZE,
        scheme="lut-q2/v1",
        storage_dtype="uint2",
        rounding="none",
        saturation="none",
        codebook_value_id=codebook_value_id,
        codebook="gguf-q2k/v1",
    )
    return _finalize(
        spec,
        codes.reshape(info.logical_shape),
        {
            scale_value_id: group_scales.reshape(-1).astype(np.float32),
            codebook_value_id: codebook,
        },
    )
