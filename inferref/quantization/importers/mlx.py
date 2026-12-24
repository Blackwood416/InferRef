"""Offline MLX affine 2/3/4/5/6/8-bit importer and minimal safetensors reader.

Only ``mode="affine"`` MLX checkpoints with ``bits in (2, 3, 4, 5, 6, 8)`` and
``group_size in (32, 64, 128)`` are accepted. Packed weights are ``uint32``
LSB-first codes: power-of-two widths pack independent slots per word, while
3/5/6-bit widths are a contiguous little-endian LSB-first bit stream. Scales
and biases preserve their native float32, float16 or bfloat16 (uint16 carrier)
wire dtype. No MLX, Torch or safetensors package is required, and inputs are
never mutated.
"""

from __future__ import annotations

import json
import math
import os
import struct
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from inferref.quantization.importers import ImportedQuantization, _finalize
from inferref.quantization.spec import (
    MLX_AFFINE_BITS,
    MLX_AFFINE_SCHEMES,
    QuantizationError,
    QuantizationSpec,
)

if TYPE_CHECKING:
    from inferref.testcase.extract import ExtractedTestcase

_MLX_BITS = (2, 3, 4, 5, 6, 8)
_MLX_GROUP_SIZES = (32, 64, 128)
_MLX_PARAMETER_DTYPES = (
    np.dtype("float32"),
    np.dtype("float16"),
    np.dtype("uint16"),
)

_SAFETENSORS_ITEMSIZE: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

_SAFETENSORS_DTYPES: dict[str, np.dtype] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "U32": np.dtype("<u4"),
    "U8": np.dtype("<u1"),
    "I32": np.dtype("<i4"),
}

#: Chunk size for bounded-memory unpacking of large packed weight tensors.
_UNPACK_CHUNK_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class _SafetensorsEntry:
    dtype_name: str
    numpy_dtype: np.dtype | None
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]


def unpack_mlx_uint32_weight(packed_u32: np.ndarray, *, bits: int) -> np.ndarray:
    """Unpack MLX uint32 words into LSB-first uint8 logical codes.

    ``bits in (2, 4, 8)`` packs ``32 // bits`` independent slots per word.
    ``bits in (3, 5, 6)`` is a contiguous little-endian LSB-first bit stream
    across the row's words (3 bytes -> eight 3-bit codes, 5 bytes -> eight
    5-bit codes, 3 bytes -> four 6-bit codes). The input array is never
    mutated. Bounded-memory chunking assumes a C-contiguous input; a
    non-contiguous view is materialised once as a contiguous copy before
    chunking.
    """
    if type(bits) is not int or bits not in _MLX_BITS:
        raise QuantizationError(
            "MLX affine bits must be one of 2, 3, 4, 5, 6, or 8"
        )
    if not isinstance(packed_u32, np.ndarray) or packed_u32.dtype != np.dtype("uint32"):
        raise QuantizationError("MLX affine weight must be a uint32 numpy array")
    if packed_u32.ndim < 1:
        raise QuantizationError("MLX affine weight must have rank >= 1")
    columns = packed_u32.shape[-1]
    total_bits = columns * 32
    if total_bits % bits:
        raise QuantizationError(
            f"MLX affine packed weight is misaligned: {columns} uint32 words "
            f"({total_bits} bits) is not divisible by {bits}-bit packing"
        )
    codes_per_row = total_bits // bits
    out_shape = (
        *packed_u32.shape[:-1],
        codes_per_row,
    )
    out = np.empty(out_shape, dtype=np.uint8)
    if columns == 0 or out.size == 0:
        return out
    leading_count = math.prod(packed_u32.shape[:-1])
    rows = np.ascontiguousarray(packed_u32).reshape(leading_count, columns)
    out_rows = out.reshape(leading_count, codes_per_row)
    row_bytes = columns * packed_u32.dtype.itemsize
    out_row_bytes = codes_per_row * np.dtype(np.uint8).itemsize
    chunk_rows = max(1, _UNPACK_CHUNK_BYTES // max(row_bytes, out_row_bytes))
    power_of_two = bits in (2, 4, 8)
    if power_of_two:
        pack_factor = 32 // bits
        shifts = np.arange(pack_factor, dtype=np.uint32) * np.uint32(bits)
        mask = np.uint32((1 << bits) - 1)
    for start in range(0, leading_count, chunk_rows):
        chunk = rows[start : start + chunk_rows]
        if power_of_two:
            codes = ((chunk[..., None] >> shifts) & mask).astype(np.uint8)
            out_rows[start : start + len(chunk)] = codes.reshape(
                len(chunk), codes_per_row
            )
        else:
            out_rows[start : start + len(chunk)] = _unpack_lsb_bitstream(
                chunk, bits, codes_per_row
            )
    return out


def _unpack_lsb_bitstream(
    chunk: np.ndarray, bits: int, codes_per_row: int
) -> np.ndarray:
    """Decode one contiguous chunk of non-power-of-two rows from LE words."""
    row_count = chunk.shape[0]
    little_endian_words = np.ascontiguousarray(chunk, dtype=np.dtype("<u4"))
    raw = little_endian_words.view(np.uint8).reshape(row_count, -1)
    if bits == 3:
        groups = raw.shape[1] // 3
        triplets = raw.reshape(row_count, groups, 3).astype(np.uint32)
        values = (
            triplets[..., 0]
            | (triplets[..., 1] << np.uint32(8))
            | (triplets[..., 2] << np.uint32(16))
        )
        shifts = np.arange(8, dtype=np.uint32) * np.uint32(3)
        codes = ((values[..., None] >> shifts) & np.uint32(0x7)).astype(np.uint8)
        return codes.reshape(row_count, codes_per_row)
    if bits == 5:
        groups = raw.shape[1] // 5
        quintuplets = raw.reshape(row_count, groups, 5).astype(np.uint64)
        values = (
            quintuplets[..., 0]
            | (quintuplets[..., 1] << np.uint64(8))
            | (quintuplets[..., 2] << np.uint64(16))
            | (quintuplets[..., 3] << np.uint64(24))
            | (quintuplets[..., 4] << np.uint64(32))
        )
        shifts = np.arange(8, dtype=np.uint64) * np.uint64(5)
        codes = ((values[..., None] >> shifts) & np.uint64(0x1F)).astype(np.uint8)
        return codes.reshape(row_count, codes_per_row)
    groups = raw.shape[1] // 3
    triplets = raw.reshape(row_count, groups, 3).astype(np.uint32)
    values = (
        triplets[..., 0]
        | (triplets[..., 1] << np.uint32(8))
        | (triplets[..., 2] << np.uint32(16))
    )
    shifts = np.arange(4, dtype=np.uint32) * np.uint32(6)
    codes = ((values[..., None] >> shifts) & np.uint32(0x3F)).astype(np.uint8)
    return codes.reshape(row_count, codes_per_row)


def _parameter_wire_dtype(array: np.ndarray) -> str:
    """Map a validated MLX parameter array to its InferRef wire dtype name."""
    if array.dtype == np.dtype("uint16"):
        return "bfloat16"
    if array.dtype == np.dtype("float16"):
        return "float16"
    if array.dtype == np.dtype("float32"):
        return "float32"
    raise QuantizationError(
        f"unsupported MLX affine parameter dtype {array.dtype.name!r}"
    )


def _validate_mlx_parameter(array: np.ndarray, label: str) -> np.ndarray:
    """Return an owned copy preserving the wire dtype after finite validation."""
    if not isinstance(array, np.ndarray) or array.dtype not in _MLX_PARAMETER_DTYPES:
        raise QuantizationError(
            f"MLX affine {label} must be a float32, float16 or bfloat16 "
            "(uint16 carrier) numpy array"
        )
    if array.dtype == np.dtype("uint16"):
        from inferref.tensor.dtype_numpy import bfloat16_bytes_to_float32

        decoded = bfloat16_bytes_to_float32(array)
    elif array.dtype == np.dtype("float16"):
        decoded = array.astype(np.float32)
    else:
        decoded = np.asarray(array, dtype=np.float32)
    if not np.all(np.isfinite(decoded)):
        raise QuantizationError(f"MLX affine {label} must be finite")
    return np.array(array, copy=True, order="C")


def _infer_mlx_affine_layout(
    weight: np.ndarray,
    scales: np.ndarray,
    *,
    bits: int | None,
    group_size: int | None,
) -> tuple[int, int]:
    """Resolve ``(bits, group_size)`` from explicit values or shapes only."""
    if bits is not None and (type(bits) is not int or bits not in _MLX_BITS):
        raise QuantizationError(
            "MLX affine bits must be one of 2, 3, 4, 5, 6, or 8"
        )
    if group_size is not None and (
        type(group_size) is not int or group_size not in _MLX_GROUP_SIZES
    ):
        raise QuantizationError("MLX affine group_size must be 32, 64, or 128")
    if scales.ndim != weight.ndim:
        raise QuantizationError(
            "MLX affine scales and biases must match the packed weight rank"
        )
    if scales.shape[:-1] != weight.shape[:-1]:
        raise QuantizationError(
            "MLX affine scales and biases leading dimensions must match the weight"
        )
    candidates: list[tuple[int, int]] = []
    for candidate_bits in _MLX_BITS:
        if bits is not None and candidate_bits != bits:
            continue
        total_bits = weight.shape[-1] * 32
        if total_bits % candidate_bits:
            continue
        in_features = total_bits // candidate_bits
        for candidate_group in _MLX_GROUP_SIZES:
            if group_size is not None and candidate_group != group_size:
                continue
            if scales.shape[-1] * candidate_group == in_features:
                candidates.append((candidate_bits, candidate_group))
    if not candidates:
        if bits is not None or group_size is not None:
            raise QuantizationError(
                "explicit MLX affine bits/group_size do not match the weight and "
                "scales shapes"
            )
        raise QuantizationError(
            "unsupported MLX affine weight/scales shapes: no bits/group_size "
            "combination matches"
        )
    if len(candidates) > 1:
        options = ", ".join(
            f"bits={candidate_bits}, group_size={candidate_group}"
            for candidate_bits, candidate_group in candidates
        )
        raise QuantizationError(
            f"ambiguous MLX affine bits/group_size inference ({options}); pass "
            "bits and/or group_size explicitly"
        )
    return candidates[0]


def import_mlx_affine_weight(
    weight: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    *,
    scale_value_id: int,
    bias_value_id: int,
    bits: int | None = None,
    group_size: int | None = None,
    mode: str = "affine",
) -> ImportedQuantization:
    """Project one MLX affine quantized weight into an ``ImportedQuantization``.

    ``mode`` must be exactly ``"affine"``. When ``bits``/``group_size`` are
    omitted, exactly one combination matching the packed weight and scales
    shapes is required; ambiguous or unsupported layouts fail closed. ``scales``
    and ``biases`` keep their native float32, float16 or bfloat16 (uint16
    carrier) wire dtype after finiteness validation.
    """
    if not isinstance(mode, str) or mode != "affine":
        raise QuantizationError(
            f"unsupported MLX quantization mode {mode!r}; only 'affine' is supported"
        )
    if not isinstance(weight, np.ndarray) or weight.dtype != np.dtype("uint32"):
        raise QuantizationError("MLX affine weight must be a uint32 numpy array")
    if weight.ndim < 2:
        raise QuantizationError("MLX affine weight must have rank >= 2")
    if not isinstance(scales, np.ndarray) or not isinstance(biases, np.ndarray):
        raise QuantizationError("MLX affine scales and biases must be numpy arrays")
    if scales.shape != biases.shape:
        raise QuantizationError("MLX affine scales and biases must have equal shape")
    resolved_bits, resolved_group_size = _infer_mlx_affine_layout(
        weight, scales, bits=bits, group_size=group_size
    )
    scales_checked = _validate_mlx_parameter(scales, "scales")
    biases_checked = _validate_mlx_parameter(biases, "biases")
    codes = unpack_mlx_uint32_weight(weight, bits=resolved_bits)
    scheme = f"mlx-affine-uint{resolved_bits}/v1"
    storage_dtype = MLX_AFFINE_SCHEMES[scheme]
    spec = QuantizationSpec(
        logical_shape=codes.shape,
        scale_value_id=scale_value_id,
        bias_value_id=bias_value_id,
        granularity="per_group",
        axis=len(codes.shape) - 1,
        group_size=resolved_group_size,
        scheme=scheme,
        storage_dtype=storage_dtype,
    )
    return _finalize(
        spec,
        codes,
        {
            scale_value_id: scales_checked,
            bias_value_id: biases_checked,
        },
    )


def _reject_duplicate_safetensors_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise QuantizationError(f"duplicate safetensors key {key!r}")
        result[key] = value
    return result


def _parse_safetensors_header(
    header_bytes: bytes, file_size: int
) -> tuple[dict[str, _SafetensorsEntry], int]:
    try:
        text = header_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise QuantizationError("safetensors header is not valid UTF-8") from None
    try:
        header = json.loads(
            text, object_pairs_hook=_reject_duplicate_safetensors_keys
        )
    except QuantizationError:
        raise
    except json.JSONDecodeError as exc:
        raise QuantizationError(f"invalid safetensors header JSON: {exc}") from None
    if not isinstance(header, dict):
        raise QuantizationError("safetensors header must be a JSON object")
    data_start = 8 + len(header_bytes)
    data_size = file_size - data_start
    if data_size < 0:
        raise QuantizationError("safetensors header exceeds file size")
    entries: dict[str, _SafetensorsEntry] = {}
    intervals: list[tuple[int, int, str]] = []
    for name, meta in header.items():
        if name == "__metadata__":
            if not isinstance(meta, dict) or not all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in meta.items()
            ):
                raise QuantizationError(
                    "safetensors __metadata__ must map strings to strings"
                )
            continue
        if not isinstance(name, str) or not name:
            raise QuantizationError("safetensors tensor names must be non-empty strings")
        if not isinstance(meta, dict):
            raise QuantizationError(f"safetensors entry {name!r} must be an object")
        expected_keys = {"dtype", "shape", "data_offsets"}
        if set(meta) != expected_keys:
            raise QuantizationError(
                f"safetensors entry {name!r} must have exactly "
                "dtype, shape, and data_offsets"
            )
        dtype_name = meta["dtype"]
        if not isinstance(dtype_name, str) or dtype_name not in _SAFETENSORS_ITEMSIZE:
            raise QuantizationError(
                f"unsupported safetensors dtype {dtype_name!r} for {name!r}"
            )
        shape_raw = meta["shape"]
        if not isinstance(shape_raw, list) or any(
            type(dim) is not int or dim < 0 for dim in shape_raw
        ):
            raise QuantizationError(
                f"safetensors shape for {name!r} must be a list of non-negative integers"
            )
        shape = tuple(shape_raw)
        offsets = meta["data_offsets"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(value) is not int for value in offsets)
        ):
            raise QuantizationError(
                f"safetensors data_offsets for {name!r} must be two integers"
            )
        begin, end = offsets
        if begin < 0 or end < begin or end > data_size:
            raise QuantizationError(
                f"safetensors data_offsets for {name!r} are out of bounds"
            )
        numpy_dtype = _SAFETENSORS_DTYPES.get(dtype_name)
        expected_nbytes = math.prod(shape) * _SAFETENSORS_ITEMSIZE[dtype_name]
        if end - begin != expected_nbytes:
            raise QuantizationError(
                f"safetensors data_offsets for {name!r} do not match dtype and shape"
            )
        intervals.append((begin, end, name))
        entries[name] = _SafetensorsEntry(
            dtype_name=dtype_name,
            numpy_dtype=numpy_dtype,
            shape=shape,
            data_offsets=(begin, end),
        )
    intervals.sort()
    previous_end = 0
    previous_name: str | None = None
    for begin, end, name in intervals:
        if begin < previous_end:
            raise QuantizationError(
                f"safetensors tensor {name!r} overlaps {previous_name!r}"
            )
        previous_end = end
        previous_name = name
    return entries, data_start


def read_safetensors(
    path: str | os.PathLike[str],
    *,
    names: Iterable[str] | str | None = None,
) -> dict[str, np.ndarray]:
    """Read a local ``.safetensors`` file with strict validation.

    Header offsets, exact byte lengths and non-overlap are validated for every
    standard safetensors dtype (``BOOL``, ``U8``/``I8``/``F8_E5M2``/``F8_E4M3``,
    ``I16``/``U16``/``F16``/``BF16``, ``I32``/``U32``/``F32``, ``I64``/``U64``/
    ``F64``). Selected tensors must use ``F32``, ``F16``, ``BF16`` (returned as
    its uint16 carrier), ``U32``, ``U8`` or ``I32``; unsupported selected dtypes
    fail closed. Returned arrays are owned writable copies.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise QuantizationError("safetensors path must be a local file path")
    file_path = Path(path)
    if not file_path.is_file():
        raise QuantizationError(f"safetensors file does not exist: {file_path}")
    try:
        file_size = file_path.stat().st_size
        if file_size < 8:
            raise QuantizationError("safetensors file is too short")
        with file_path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise QuantizationError("truncated safetensors header length")
            (header_len,) = struct.unpack("<Q", prefix)
            if header_len == 0 or header_len > file_size - 8:
                raise QuantizationError("safetensors header length is out of bounds")
            header_bytes = handle.read(header_len)
            if len(header_bytes) != header_len:
                raise QuantizationError("truncated safetensors header")
            entries, data_start = _parse_safetensors_header(header_bytes, file_size)
            if names is None:
                selected = list(entries)
            elif isinstance(names, str):
                selected = [names]
            else:
                selected = list(names)
            result: dict[str, np.ndarray] = {}
            for name in selected:
                if not isinstance(name, str) or name not in entries:
                    raise QuantizationError(
                        f"safetensors tensor {name!r} was not found"
                    )
                entry = entries[name]
                if entry.numpy_dtype is None:
                    raise QuantizationError(
                        f"unsupported safetensors dtype {entry.dtype_name!r} "
                        f"for selected tensor {name!r}"
                    )
                begin, end = entry.data_offsets
                handle.seek(data_start + begin)
                blob = handle.read(end - begin)
                if len(blob) != end - begin:
                    raise QuantizationError(
                        f"truncated safetensors tensor {name!r}"
                    )
                result[name] = (
                    np.frombuffer(blob, dtype=entry.numpy_dtype)
                    .reshape(entry.shape)
                    .copy()
                )
            return result
    except QuantizationError:
        raise
    except OSError as exc:
        raise QuantizationError(
            f"failed to read safetensors file {file_path}: {exc}"
        ) from None


def _allocate_value_ids(
    scale_value_id: int, bias_value_id: int
) -> tuple[int, int, int]:
    reserved = {scale_value_id, bias_value_id}
    allocated: list[int] = []
    candidate = 0
    while len(allocated) < 3:
        if candidate not in reserved:
            allocated.append(candidate)
        candidate += 1
    return allocated[0], allocated[1], allocated[2]


def _mlx_linear_contract_and_helper(
    bits: int, x_dtype: str
) -> tuple[str, Any]:
    from inferref.quantization.reference import (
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
    )

    helpers: dict[tuple[int, str], tuple[str, Any]] = {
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
    try:
        return helpers[(bits, x_dtype)]
    except KeyError:
        raise QuantizationError(
            f"unsupported MLX affine linear bit width {bits!r} or x_dtype {x_dtype!r}"
        ) from None


def import_mlx_affine_linear_testcase(
    x: np.ndarray,
    weight: np.ndarray | str | os.PathLike[str] | None = None,
    scales: np.ndarray | None = None,
    biases: np.ndarray | None = None,
    *,
    output_dir: str | os.PathLike[str],
    layer_prefix: str | None = None,
    safetensors_path: str | os.PathLike[str] | None = None,
    bits: int | None = None,
    group_size: int | None = None,
    mode: str = "affine",
    x_dtype: str = "float16",
    scale_value_id: int = 1,
    bias_value_id: int = 2,
    name: str | None = None,
    force: bool = False,
) -> ExtractedTestcase:
    """Write a standalone v0.4 MLX affine Linear testcase and return its summary.

    Parameters are accepted either as raw numpy arrays ``(x, weight, scales,
    biases)`` or as a local ``.safetensors`` path (passed as ``weight`` or
    ``safetensors_path``) plus a ``layer_prefix`` selecting
    ``<prefix>.{weight,scales,biases}``. The reference output is computed with
    the matching ``mlx_affine_linear_w{2,3,4,5,6,8}a16{,_bf16}`` helper. Saved ``v0.4``
    quantization parameters preserve the native float32/float16/bfloat16 wire
    dtype of ``scales`` and ``biases``.
    """
    if not isinstance(x_dtype, str) or x_dtype not in ("float16", "bfloat16"):
        raise QuantizationError("MLX affine testcase x_dtype must be 'float16' or 'bfloat16'")
    if safetensors_path is not None:
        if weight is not None or scales is not None or biases is not None:
            raise QuantizationError(
                "provide either a safetensors path or raw weight/scales/biases "
                "arrays, not both"
            )
        source_path: str | os.PathLike[str] | None = safetensors_path
    elif isinstance(weight, (str, os.PathLike)):
        if scales is not None or biases is not None:
            raise QuantizationError(
                "safetensors path import does not accept separate scales or biases"
            )
        source_path = weight
    else:
        source_path = None
        if layer_prefix is not None:
            raise QuantizationError(
                "layer_prefix is only valid with a safetensors path import"
            )
        if not isinstance(weight, np.ndarray) or scales is None or biases is None:
            raise QuantizationError(
                "MLX affine import requires raw weight, scales and biases arrays "
                "or a safetensors path"
            )

    if source_path is not None:
        if not isinstance(layer_prefix, str) or not layer_prefix:
            raise QuantizationError(
                "safetensors path import requires a non-empty layer_prefix"
            )
        keys = (
            f"{layer_prefix}.weight",
            f"{layer_prefix}.scales",
            f"{layer_prefix}.biases",
        )
        tensors = read_safetensors(source_path, names=keys)
        weight_array = tensors[keys[0]]
        scales_array = tensors[keys[1]]
        biases_array = tensors[keys[2]]
    else:
        assert isinstance(weight, np.ndarray)
        assert scales is not None and biases is not None
        weight_array, scales_array, biases_array = weight, scales, biases

    imported = import_mlx_affine_weight(
        weight_array,
        scales_array,
        biases_array,
        bits=bits,
        group_size=group_size,
        mode=mode,
        scale_value_id=scale_value_id,
        bias_value_id=bias_value_id,
    )
    spec = imported.spec
    if len(spec.logical_shape) != 2:
        raise QuantizationError(
            "MLX affine linear testcase requires a rank-2 weight [out_features, in_features]"
        )
    if not isinstance(x, np.ndarray) or x.ndim < 1:
        raise QuantizationError("MLX affine testcase x must be a rank >= 1 numpy array")
    expected_x_dtype = np.dtype("float16") if x_dtype == "float16" else np.dtype("uint16")
    if x.dtype != expected_x_dtype:
        raise QuantizationError(f"MLX affine testcase x must have dtype {x_dtype}")
    if x.shape[-1] != spec.logical_shape[1]:
        raise QuantizationError(
            "MLX affine testcase x last dimension must equal in_features"
        )
    assert spec.bias_value_id is not None
    bits_used = MLX_AFFINE_BITS[spec.scheme]
    contract_id, linear_helper = _mlx_linear_contract_and_helper(bits_used, x_dtype)
    x_id, weight_id, y_id = _allocate_value_ids(
        spec.scale_value_id, spec.bias_value_id
    )
    if name is None:
        resolved_name = (
            f"mlx-affine-w{bits_used}a16"
            + ("-bf16" if x_dtype == "bfloat16" else "")
        )
    elif isinstance(name, str) and name:
        resolved_name = name
    else:
        raise QuantizationError("MLX affine testcase name must be a non-empty string")
    prefix = layer_prefix or ""
    weight_qname = f"{prefix}.weight" if prefix else "weight"
    scale_qname = f"{prefix}.scales" if prefix else "scale"
    bias_qname = f"{prefix}.biases" if prefix else "bias"

    from inferref.ir.graph import Graph
    from inferref.ir.manifest import Manifest
    from inferref.ir.operator import OperatorRecord
    from inferref.ir.package import TracePackage
    from inferref.ir.tensor_value import CaptureInfo, TensorValueRecord
    from inferref.ir.values import TensorRef
    from inferref.tensor import codec
    from inferref.testcase.extract import extract_operator

    with tempfile.TemporaryDirectory(prefix="inferref-mlx-testcase-") as tmp:
        root = Path(tmp)
        (root / "tensors").mkdir()
        payloads: dict[int, str] = {}
        roles: dict[int, str] = {}
        qualified: dict[int, str | None] = {}

        x_rel = f"tensors/v{x_id}.irtensor"
        codec.write_array(root / x_rel, x, dtype=x_dtype)
        payloads[x_id] = x_rel
        roles[x_id] = "input"
        qualified[x_id] = None

        weight_rel = f"tensors/v{weight_id}.irtensor"
        codec.write_array(root / weight_rel, imported.codes, dtype=spec.storage_dtype)
        payloads[weight_id] = weight_rel
        roles[weight_id] = "parameter"
        qualified[weight_id] = weight_qname
        weight_view = codec.read(root / weight_rel)

        parameter_views = {}
        for value_id, qname in (
            (spec.scale_value_id, scale_qname),
            (spec.bias_value_id, bias_qname),
        ):
            rel = f"tensors/v{value_id}.irtensor"
            parameter = imported.parameters[value_id]
            codec.write_array(
                root / rel, parameter, dtype=_parameter_wire_dtype(parameter)
            )
            payloads[value_id] = rel
            roles[value_id] = "parameter"
            qualified[value_id] = qname
            parameter_views[value_id] = codec.read(root / rel)

        y = linear_helper(x, weight_view, spec, values=parameter_views)
        y_rel = f"tensors/v{y_id}.irtensor"
        codec.write_array(root / y_rel, y, dtype=x_dtype)
        payloads[y_id] = y_rel
        roles[y_id] = "output"
        qualified[y_id] = None

        values: list[TensorValueRecord] = []
        for value_id in sorted(payloads):
            header = codec.read_header(root / payloads[value_id])
            values.append(
                TensorValueRecord(
                    id=value_id,
                    dtype=header.dtype,
                    shape=header.shape,
                    stride=header.stride,
                    storage_offset_elements=header.storage_offset,
                    role=roles[value_id],
                    qualified_name=qualified[value_id],
                    capture=CaptureInfo(mode="full", payload=payloads[value_id]),
                    quantization=spec if value_id == weight_id else None,
                )
            )
        operator = OperatorRecord(
            id=0,
            execution_index=0,
            namespace="inferref",
            op=f"linear_mlx_affine_w{bits_used}a16",
            positional_args=(TensorRef(x_id), TensorRef(weight_id)),
            result=TensorRef(y_id),
        )
        graph = Graph(values=values, operators=[operator])
        graph.recompute_links()
        package = TracePackage(
            manifest=Manifest(format_version="1.0"),
            graph=graph,
            root=root,
        )
        package.save(root)
        return extract_operator(
            package,
            0,
            Path(output_dir),
            name=resolved_name,
            input_names=("x", "weight"),
            output_names=("y",),
            contracts=(contract_id,),
            origin={
                "trace": (
                    f"mlx-affine-importer:{prefix}"
                    if prefix
                    else "mlx-affine-importer"
                ),
                "operator_id": 0,
            },
            force=force,
        )
