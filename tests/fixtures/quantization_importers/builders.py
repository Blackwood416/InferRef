"""Deterministic fixture builders for offline quantization importer tests.

Committed ``gguf/*.gguf`` files are produced by these builders; tests also use
the low-level block packers to construct fail-closed negative cases. Pure
numpy and stdlib only, with no Torch or checkpoint-library imports.
"""

from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32

_SCALAR_FORMATS = {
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


def pack_string(text: str) -> bytes:
    encoded = text.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def pack_value(value_type: int, value: Any) -> bytes:
    fmt = _SCALAR_FORMATS.get(value_type)
    if fmt is not None:
        return struct.pack(fmt, value)
    if value_type == 7:
        return struct.pack("<B", 1 if value else 0)
    if value_type == 8:
        return pack_string(value)
    if value_type == 9:
        element_type, items = value
        return (
            struct.pack("<I", element_type)
            + struct.pack("<Q", len(items))
            + b"".join(pack_value(element_type, item) for item in items)
        )
    raise ValueError(f"unsupported metadata value type {value_type}")


def pack_kv(key: str, value_type: int, value: Any) -> bytes:
    return pack_string(key) + struct.pack("<I", value_type) + pack_value(value_type, value)


def pack_tensor_info(
    name: str, dims: tuple[int, ...], ggml_type: int, offset: int
) -> bytes:
    encoded_dims = b"".join(struct.pack("<Q", int(dim)) for dim in dims)
    return (
        pack_string(name)
        + struct.pack("<I", len(dims))
        + encoded_dims
        + struct.pack("<I", ggml_type)
        + struct.pack("<Q", offset)
    )


def build_gguf(
    version: int,
    metadata: list[bytes],
    tensors: list[bytes],
    data: bytes,
    *,
    alignment: int = DEFAULT_ALIGNMENT,
) -> bytes:
    header = GGUF_MAGIC + struct.pack("<IQQ", version, len(tensors), len(metadata))
    body = header + b"".join(metadata) + b"".join(tensors)
    padded = (len(body) + alignment - 1) // alignment * alignment
    return body + b"\x00" * (padded - len(body)) + data


# -- GGML block packers -----------------------------------------------------


def pack_q8_0_block(d: float, codes: np.ndarray) -> bytes:
    codes = np.asarray(codes, dtype=np.int8)
    if codes.shape != (32,):
        raise ValueError("Q8_0 block requires 32 codes")
    return struct.pack("<e", float(d)) + codes.tobytes()


def pack_q4_0_block(d: float, nibbles: np.ndarray) -> bytes:
    nibbles = np.asarray(nibbles, dtype=np.uint8)
    if nibbles.shape != (32,):
        raise ValueError("Q4_0 block requires 32 nibbles")
    packed = bytes(
        int(nibbles[i]) | (int(nibbles[i + 16]) << 4) for i in range(16)
    )
    return struct.pack("<e", float(d)) + packed


def pack_q4_1_block(d: float, m: float, nibbles: np.ndarray) -> bytes:
    nibbles = np.asarray(nibbles, dtype=np.uint8)
    if nibbles.shape != (32,):
        raise ValueError("Q4_1 block requires 32 nibbles")
    packed = bytes(
        int(nibbles[i]) | (int(nibbles[i + 16]) << 4) for i in range(16)
    )
    return struct.pack("<ee", float(d), float(m)) + packed


def pack_q4_k_block(
    d: float,
    dmin: float,
    scs: list[int],
    mins: list[int],
    codes: np.ndarray,
) -> bytes:
    if len(scs) != 8 or len(mins) != 8:
        raise ValueError("Q4_K requires 8 sub-block scales and mins")
    codes = np.asarray(codes, dtype=np.uint8)
    if codes.shape != (256,):
        raise ValueError("Q4_K block requires 256 codes")
    scales = bytearray(12)
    for j in range(4):
        scales[j] = (scs[j] & 0x3F) | (((scs[j + 4] >> 4) & 0x3) << 6)
        scales[j + 4] = (mins[j] & 0x3F) | (((mins[j + 4] >> 4) & 0x3) << 6)
    for j in range(4):
        scales[8 + j] = (scs[j + 4] & 0xF) | ((mins[j + 4] & 0xF) << 4)
    qs = bytearray(128)
    for chunk in range(4):
        for index in range(32):
            low = int(codes[64 * chunk + index]) & 0x0F
            high = int(codes[64 * chunk + 32 + index]) & 0x0F
            qs[32 * chunk + index] = low | (high << 4)
    return struct.pack("<ee", float(d), float(dmin)) + bytes(scales) + bytes(qs)


def pack_q2_k_block(
    d: float,
    dmin: float,
    scs: list[int],
    mins: list[int],
    codes: np.ndarray,
) -> bytes:
    if len(scs) != 16 or len(mins) != 16:
        raise ValueError("Q2_K requires 16 sub-block scales and mins")
    codes = np.asarray(codes, dtype=np.uint8)
    if codes.shape != (256,):
        raise ValueError("Q2_K block requires 256 codes")
    scales = bytes(
        ((mins[k] & 0xF) << 4) | (scs[k] & 0xF) for k in range(16)
    )
    qs = bytearray(64)
    for half in range(2):
        base = 32 * half
        for plane in range(4):
            shift = 2 * plane
            for side in range(2):
                block = half * 8 + 2 * plane + side
                for index in range(16):
                    byte_index = base + 16 * side + index
                    value = int(codes[block * 16 + index]) & 0x3
                    qs[byte_index] |= value << shift
    return scales + bytes(qs) + struct.pack("<ee", float(d), float(dmin))


# -- GGUF profile fixtures --------------------------------------------------


def q8_0_fixture(version: int = 2) -> dict[str, Any]:
    scales = np.array([0.5, 0.25], dtype=np.float32).reshape(2, 1)
    codes = np.array(
        [((i * 5) % 17) - 8 for i in range(64)], dtype=np.int8
    ).reshape(2, 32)
    payload = b"".join(
        pack_q8_0_block(float(scales[row, 0]), codes[row]) for row in range(2)
    )
    data = build_gguf(
        version, [], [pack_tensor_info("weight", (32, 2), 8, 0)], payload
    )
    dequant = codes.astype(np.float32) * np.repeat(scales, 32, axis=1)
    return {
        "data": data,
        "tensor": "weight",
        "expected": {
            "shape": (2, 32),
            "codes": codes,
            "scales": scales,
            "zero_points": None,
            "codebook": None,
            "dequant": dequant,
        },
    }


def q4_0_fixture(version: int = 3) -> dict[str, Any]:
    scales = np.array([0.5, 0.125], dtype=np.float32).reshape(2, 1)
    nibbles = np.array(
        [(i * 3) % 16 for i in range(64)], dtype=np.uint8
    ).reshape(2, 32)
    payload = b"".join(
        pack_q4_0_block(float(scales[row, 0]), nibbles[row]) for row in range(2)
    )
    data = build_gguf(
        version, [], [pack_tensor_info("weight", (32, 2), 2, 0)], payload
    )
    dequant = (nibbles.astype(np.float32) - np.float32(8.0)) * scales
    zero_points = np.full((2, 1), 8, dtype=np.uint8)
    return {
        "data": data,
        "tensor": "weight",
        "expected": {
            "shape": (2, 32),
            "codes": nibbles,
            "scales": scales,
            "zero_points": zero_points,
            "codebook": None,
            "dequant": dequant,
        },
    }


def q4_1_fixture(version: int = 3) -> dict[str, Any]:
    scales = np.array([0.5, 0.25], dtype=np.float32).reshape(2, 1)
    offsets = np.array([-4.0, -0.5], dtype=np.float32).reshape(2, 1)
    nibbles = np.array(
        [(i * 7) % 16 for i in range(64)], dtype=np.uint8
    ).reshape(2, 32)
    payload = b"".join(
        pack_q4_1_block(
            float(scales[row, 0]), float(offsets[row, 0]), nibbles[row]
        )
        for row in range(2)
    )
    data = build_gguf(
        version, [], [pack_tensor_info("weight", (32, 2), 3, 0)], payload
    )
    zero_points = np.array([8, 2], dtype=np.uint8).reshape(2, 1)
    dequant = nibbles.astype(np.float32) * scales + offsets
    return {
        "data": data,
        "tensor": "weight",
        "expected": {
            "shape": (2, 32),
            "codes": nibbles,
            "scales": scales,
            "zero_points": zero_points,
            "codebook": None,
            "dequant": dequant,
        },
    }


def q4_k_fixture(version: int = 3) -> dict[str, Any]:
    d, dmin = 0.5, 0.25
    scs = [1, 17, 2, 18, 3, 19, 4, 20]
    zs = [2, 1, 3, 1, 2, 1, 3, 1]
    mins = [2 * z * sc for z, sc in zip(zs, scs, strict=True)]
    codes = np.array(
        [(i * 11 + 3) % 16 for i in range(256)], dtype=np.uint8
    ).reshape(1, 256)
    payload = pack_q4_k_block(d, dmin, scs, mins, codes[0])
    data = build_gguf(
        version, [], [pack_tensor_info("weight", (256, 1), 12, 0)], payload
    )
    scales = np.array([d * sc for sc in scs], dtype=np.float32).reshape(1, 8)
    zero_points = np.array(zs, dtype=np.uint8).reshape(1, 8)
    group = np.arange(256) // 32
    scale_per = np.array([d * sc for sc in scs], dtype=np.float32)[group]
    offset_per = np.array([dmin * mn for mn in mins], dtype=np.float32)[group]
    dequant = (
        scale_per * codes[0].astype(np.float32) - offset_per
    ).reshape(1, 256)
    return {
        "data": data,
        "tensor": "weight",
        "expected": {
            "shape": (1, 256),
            "codes": codes,
            "scales": scales,
            "zero_points": zero_points,
            "codebook": None,
            "dequant": dequant,
        },
    }


def q2_k_fixture(version: int = 3, *, zero: int = 1) -> dict[str, Any]:
    d = 0.5
    dmin = d * zero
    group_scs = [1, 2, 3, 4, 5, 6, 7, 15]
    scs = [sc for sc in group_scs for _ in range(2)]
    mins = list(scs)
    codes = np.array(
        [(i * 3 + 1) % 4 for i in range(256)], dtype=np.uint8
    ).reshape(1, 256)
    payload = pack_q2_k_block(d, dmin, scs, mins, codes[0])
    data = build_gguf(
        version, [], [pack_tensor_info("weight", (256, 1), 10, 0)], payload
    )
    scales = np.array([d * sc for sc in group_scs], dtype=np.float32)
    codebook = np.array(
        [-zero, 1 - zero, 2 - zero, 3 - zero], dtype=np.float32
    )
    group = np.arange(256) // 32
    scale_per = scales[group]
    offset_per = np.array(
        [dmin * mn for mn in group_scs], dtype=np.float32
    )[group]
    dequant = (
        scale_per * codes[0].astype(np.float32) - offset_per
    ).reshape(1, 256)
    return {
        "data": data,
        "tensor": "weight",
        "expected": {
            "shape": (1, 256),
            "codes": codes,
            "scales": scales,
            "zero_points": None,
            "codebook": codebook,
            "dequant": dequant,
        },
    }


def metadata_fixture() -> dict[str, Any]:
    d = 0.5
    codes = np.array([(i % 9) - 4 for i in range(32)], dtype=np.int8).reshape(1, 32)
    payload = pack_q8_0_block(d, codes[0])
    entries = [
        pack_kv("k.u8", 0, 200),
        pack_kv("k.i8", 1, -5),
        pack_kv("k.u16", 2, 65000),
        pack_kv("k.i16", 3, -300),
        pack_kv("k.u32", 4, 4000000000),
        pack_kv("k.i32", 5, -123456),
        pack_kv("k.f32", 6, 1.5),
        pack_kv("k.bool", 7, True),
        pack_kv("k.str", 8, "hello"),
        pack_kv("k.arr", 9, (5, [1, -2, 3])),
        pack_kv("k.str_arr", 9, (8, ["a", "bb"])),
        pack_kv("k.u64", 10, 2**40),
        pack_kv("k.i64", 11, -(2**40)),
        pack_kv("k.f64", 12, 0.125),
        pack_kv("general.alignment", 4, 64),
    ]
    data = build_gguf(
        3,
        entries,
        [pack_tensor_info("weight", (32, 1), 8, 0)],
        payload,
        alignment=64,
    )
    scales = np.array([[0.5]], dtype=np.float32)
    dequant = codes.astype(np.float32) * scales[0, 0]
    return {
        "data": data,
        "tensor": "weight",
        "metadata": {
            "k.u8": 200,
            "k.i8": -5,
            "k.u16": 65000,
            "k.i16": -300,
            "k.u32": 4000000000,
            "k.i32": -123456,
            "k.f32": 1.5,
            "k.bool": True,
            "k.str": "hello",
            "k.arr": (1, -2, 3),
            "k.str_arr": ("a", "bb"),
            "k.u64": 2**40,
            "k.i64": -(2**40),
            "k.f64": 0.125,
            "general.alignment": 64,
        },
        "alignment": 64,
        "expected": {
            "shape": (1, 32),
            "codes": codes,
            "scales": scales,
            "zero_points": None,
            "codebook": None,
            "dequant": dequant,
        },
    }


def two_tensors_fixture() -> dict[str, Any]:
    nibbles = np.array([(i * 5 + 1) % 16 for i in range(32)], dtype=np.uint8)
    codes_a = nibbles.reshape(1, 32)
    codes_b = np.array([(i % 5) - 2 for i in range(32)], dtype=np.int8).reshape(1, 32)
    payload_a = pack_q4_0_block(0.5, nibbles)
    payload_b = pack_q8_0_block(0.25, codes_b[0])
    data_bytes = payload_a + b"\x00" * (32 - len(payload_a)) + payload_b
    tensors = [
        pack_tensor_info("a", (32, 1), 2, 0),
        pack_tensor_info("b", (32, 1), 8, 32),
    ]
    data = build_gguf(3, [], tensors, data_bytes)
    return {
        "data": data,
        "a": {
            "codes": codes_a,
            "scales": np.array([[0.5]], dtype=np.float32),
            "zero_points": np.array([[8]], dtype=np.uint8),
        },
        "b": {
            "codes": codes_b,
            "scales": np.array([[0.25]], dtype=np.float32),
        },
    }


# -- AWQ / GPTQ fixtures ----------------------------------------------------


def _pack_words_int32(nibble_groups: np.ndarray) -> np.ndarray:
    groups = np.asarray(nibble_groups, dtype=np.uint32)
    words = np.zeros(groups.shape[:-1], dtype=np.uint32)
    for index in range(8):
        words |= (groups[..., index] & np.uint32(0x0F)) << np.uint32(4 * index)
    return np.ascontiguousarray(words).view(np.int32)


def packed_affine_fixture(
    layout: str,
    *,
    in_features: int = 8,
    out_features: int = 16,
    group_size: int = 4,
    scale_dtype: str = "float32",
    awq_pack_order: str = "linear",
    gptq_version: int = 2,
) -> dict[str, Any]:
    num_groups = in_features // group_size
    codes = np.array(
        [[(o + 2 * i) % 16 for i in range(in_features)] for o in range(out_features)],
        dtype=np.uint8,
    )
    zero_points = np.array(
        [[(g * 3 + o) % 16 for g in range(num_groups)] for o in range(out_features)],
        dtype=np.uint8,
    )
    if layout == "gptq" and gptq_version == 1:
        # GPTQ v1 cannot represent a stored value below zero; keep the
        # logical zero points in [1, 15] so zero_point - 1 is packable.
        zero_points = ((zero_points % 15) + 1).astype(np.uint8)
    scales_param = np.array(
        [
            [0.25 + 0.125 * ((g + o) % 8) for g in range(num_groups)]
            for o in range(out_features)
        ],
        dtype=np.float32,
    )
    if scale_dtype == "bfloat16":
        source_scales = (
            scales_param.T.astype(np.float32).view(np.uint32) >> np.uint32(16)
        ).astype(np.uint16)
    else:
        source_scales = np.array(scales_param.T, dtype=scale_dtype)
    zero_groups = zero_points.reshape(out_features // 8, 8, num_groups).transpose(
        2, 0, 1
    )
    awq_order = np.array([0, 2, 4, 6, 1, 3, 5, 7], dtype=np.intp)
    if layout == "awq" and awq_pack_order == "awq_gemm":
        zero_groups = zero_groups[..., awq_order]
    if layout == "gptq" and gptq_version == 1:
        zero_groups = zero_groups - 1
    qzeros = _pack_words_int32(zero_groups)
    if layout == "gptq":
        weight_groups = codes.reshape(
            out_features, in_features // 8, 8
        ).transpose(1, 0, 2)
        qweight = _pack_words_int32(weight_groups)
    elif layout == "awq":
        weight_groups = codes.reshape(
            out_features // 8, 8, in_features
        ).transpose(2, 0, 1)
        if awq_pack_order == "awq_gemm":
            weight_groups = weight_groups[..., awq_order]
        qweight = _pack_words_int32(weight_groups)
    else:
        raise ValueError(f"unknown packed layout {layout!r}")
    indices = np.arange(in_features) // group_size
    scale_expanded = scales_param[:, indices]
    zero_expanded = zero_points[:, indices].astype(np.float32)
    dequant = (codes.astype(np.float32) - zero_expanded) * scale_expanded
    state = {
        "qweight": qweight,
        "qzeros": qzeros,
        "scales": source_scales,
        "bits": 4,
        "group_size": group_size,
        "desc_act": False,
    }
    return {
        "state": state,
        "expected": {
            "shape": (out_features, in_features),
            "codes": codes,
            "scales": scales_param,
            "zero_points": zero_points,
            "dequant": dequant,
        },
    }


# -- TorchAO fixtures -------------------------------------------------------


def torchao_int8_fixture() -> dict[str, Any]:
    codes = np.array(
        [((i * 37) % 256) - 128 for i in range(16)], dtype=np.int8
    ).reshape(2, 8)
    scale = np.array([[0.25, 0.5], [0.125, 0.75]], dtype=np.float32)
    zero_point = np.array(
        [[-3, 2], [5, -8]], dtype=np.int8
    )
    state = {
        "weight": codes,
        "scale": scale,
        "zero_point": zero_point,
        "bits": 8,
        "group_size": 4,
        "granularity": "per_group",
        "axis": 1,
        "layout": "affine",
    }
    indices = np.arange(8) // 4
    dequant = (
        codes.astype(np.float32) - zero_point[:, indices].astype(np.float32)
    ) * scale[:, indices]
    return {
        "state": state,
        "expected": {
            "scheme": "affine-int8/v1",
            "storage": "int8",
            "shape": codes.shape,
            "codes": codes,
            "scales": scale,
            "zero_points": zero_point,
            "dequant": dequant,
        },
    }


def torchao_int8_symmetric_fixture() -> dict[str, Any]:
    codes = np.array(
        [((i * 23) % 201) - 100 for i in range(12)], dtype=np.int8
    ).reshape(3, 4)
    scale = np.array(0.5, dtype=np.float32)
    state = {
        "weight": codes,
        "scale": scale,
        "bits": 8,
        "group_size": None,
        "granularity": "per_tensor",
        "axis": None,
        "layout": "affine",
    }
    dequant = codes.astype(np.float32) * scale
    return {
        "state": state,
        "expected": {
            "scheme": "affine-int8/v1",
            "storage": "int8",
            "shape": codes.shape,
            "codes": codes,
            "scales": scale,
            "zero_points": None,
            "dequant": dequant,
        },
    }


def torchao_int4_fixture() -> dict[str, Any]:
    codes = np.array(
        [(i * 5 + 1) % 16 for i in range(16)], dtype=np.uint8
    ).reshape(2, 8)
    scale = np.array([[0.25, 0.5], [0.125, 0.75]], dtype=np.float32)
    zero_point = np.array([[0, 3], [7, 15]], dtype=np.uint8)
    state = {
        "weight": codes,
        "scale": scale,
        "zero_point": zero_point,
        "bits": 4,
        "group_size": 4,
        "granularity": "per_group",
        "axis": 1,
        "layout": "affine",
    }
    indices = np.arange(8) // 4
    dequant = (
        codes.astype(np.float32) - zero_point[:, indices].astype(np.float32)
    ) * scale[:, indices]
    return {
        "state": state,
        "expected": {
            "scheme": "affine-uint4/v1",
            "storage": "uint4",
            "shape": codes.shape,
            "codes": codes,
            "scales": scale,
            "zero_points": zero_point,
            "dequant": dequant,
        },
    }


def torchao_int4_signed_fixture() -> dict[str, Any]:
    codes = np.array(
        [(i % 16) - 8 for i in range(16)], dtype=np.int8
    ).reshape(2, 8)
    scale = np.array([[0.25, 0.5], [0.125, 0.75]], dtype=np.float32)
    zero_point = np.array([[-8, -1], [0, 7]], dtype=np.int8)
    state = {
        "weight": codes,
        "scale": scale,
        "zero_point": zero_point,
        "bits": 4,
        "code_dtype": "int8",
        "group_size": 4,
        "granularity": "per_group",
        "axis": 1,
        "layout": "affine",
    }
    indices = np.arange(8) // 4
    dequant = (
        codes.astype(np.float32) - zero_point[:, indices].astype(np.float32)
    ) * scale[:, indices]
    return {
        "state": state,
        "expected": {
            "scheme": "affine-int4/v1",
            "storage": "int4",
            "shape": codes.shape,
            "codes": codes,
            "scales": scale,
            "zero_points": zero_point,
            "dequant": dequant,
        },
    }


# -- MLX affine fixtures ----------------------------------------------------

_SAFETENSORS_DTYPES = {
    "BOOL": np.dtype("?"),
    "U8": np.dtype("<u1"),
    "I8": np.dtype("<i1"),
    "F8_E5M2": np.dtype("<u1"),
    "F8_E4M3": np.dtype("<u1"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "F32": np.dtype("<f4"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
    "F64": np.dtype("<f8"),
}


def float32_to_bfloat16_carrier(values: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 bit patterns using round-to-nearest-even."""
    f32 = np.ascontiguousarray(values, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = (u32.astype(np.uint64) + rounding_bias).astype(np.uint32)
    result = (rounded >> np.uint32(16)).astype(np.uint16)
    nan_mask = np.isnan(f32)
    if nan_mask.any():
        result = np.where(nan_mask, np.uint16(0x7FC0), result)
    return result


def pack_mlx_uint32_codes(codes: np.ndarray, bits: int) -> np.ndarray:
    """Pack logical uint8 codes LSB-first into little-endian uint32 words.

    Power-of-two widths pack independent slots per word; 3/5/6-bit widths pack
    a contiguous little-endian LSB-first bit stream (3 bytes -> eight 3-bit or
    four 6-bit codes, 5 bytes -> eight 5-bit codes).
    """
    if bits not in (2, 3, 4, 5, 6, 8):
        raise ValueError("bits must be one of 2, 3, 4, 5, 6, or 8")
    codes = np.asarray(codes, dtype=np.uint8)
    if codes.ndim < 1 or (codes.shape[-1] * bits) % 32:
        raise ValueError("last dimension must pack into whole uint32 words")
    if np.any(codes > ((1 << bits) - 1)):
        raise ValueError("codes exceed the bit width")
    if bits in (2, 4, 8):
        pack_factor = 32 // bits
        grouped = codes.reshape(
            *codes.shape[:-1], codes.shape[-1] // pack_factor, pack_factor
        )
        words = np.zeros(grouped.shape[:-1], dtype=np.uint32)
        mask = np.uint32((1 << bits) - 1)
        for slot in range(pack_factor):
            words |= (grouped[..., slot].astype(np.uint32) & mask) << np.uint32(bits * slot)
        return np.ascontiguousarray(words)
    if bits == 3:
        grouped = codes.reshape(*codes.shape[:-1], -1, 8).astype(np.uint32)
        values = np.zeros(grouped.shape[:-1], dtype=np.uint32)
        for slot in range(8):
            values |= grouped[..., slot] << np.uint32(3 * slot)
        raw = np.empty((*values.shape, 3), dtype=np.uint8)
        raw[..., 0] = values & np.uint32(0xFF)
        raw[..., 1] = (values >> np.uint32(8)) & np.uint32(0xFF)
        raw[..., 2] = (values >> np.uint32(16)) & np.uint32(0xFF)
    elif bits == 5:
        grouped = codes.reshape(*codes.shape[:-1], -1, 8).astype(np.uint64)
        values = np.zeros(grouped.shape[:-1], dtype=np.uint64)
        for slot in range(8):
            values |= grouped[..., slot] << np.uint64(5 * slot)
        raw = np.empty((*values.shape, 5), dtype=np.uint8)
        for byte_index in range(5):
            raw[..., byte_index] = (
                (values >> np.uint64(8 * byte_index)) & np.uint64(0xFF)
            ).astype(np.uint8)
    else:  # bits == 6
        grouped = codes.reshape(*codes.shape[:-1], -1, 4).astype(np.uint32)
        values = np.zeros(grouped.shape[:-1], dtype=np.uint32)
        for slot in range(4):
            values |= grouped[..., slot] << np.uint32(6 * slot)
        raw = np.empty((*values.shape, 3), dtype=np.uint8)
        raw[..., 0] = values & np.uint32(0xFF)
        raw[..., 1] = (values >> np.uint32(8)) & np.uint32(0xFF)
        raw[..., 2] = (values >> np.uint32(16)) & np.uint32(0xFF)
    raw = np.ascontiguousarray(raw).reshape(*values.shape[:-1], -1)
    if raw.shape[-1] % 4:
        raise ValueError("packed byte stream must be a whole number of uint32 words")
    return np.ascontiguousarray(raw.view("<u4"), dtype=np.uint32)


def mlx_affine_fixture(
    *,
    bits: int = 4,
    group_size: int = 32,
    out_features: int = 4,
    in_features: int = 64,
    scale_dtype: str = "float32",
    bias_dtype: str = "float32",
) -> dict[str, Any]:
    """Deterministic MLX affine weight with exact float16/bfloat16 parameters."""
    if bits not in (2, 3, 4, 5, 6, 8):
        raise ValueError("bits must be one of 2, 3, 4, 5, 6, or 8")
    if group_size not in (32, 64, 128):
        raise ValueError("group_size must be 32, 64, or 128")
    if in_features % group_size or (in_features * bits) % 32:
        raise ValueError(
            "in_features must be divisible by group_size and pack into whole "
            "uint32 words"
        )
    num_groups = in_features // group_size
    codes = np.array(
        [
            [(o * 7 + i * 5 + 3) % (1 << bits) for i in range(in_features)]
            for o in range(out_features)
        ],
        dtype=np.uint8,
    )
    scale_pool = np.array(
        [0.25, -0.5, 1.0, 0.125, 2.0, -0.25, 0.5, -1.0], dtype=np.float32
    )
    bias_pool = np.array(
        [0.5, -1.0, 0.25, 0.0, -0.5, 1.5, -0.25, 0.75], dtype=np.float32
    )
    scales_f32 = np.array(
        [
            [scale_pool[(o + g) % 8] for g in range(num_groups)]
            for o in range(out_features)
        ],
        dtype=np.float32,
    )
    biases_f32 = np.array(
        [
            [bias_pool[(o + 2 * g) % 8] for g in range(num_groups)]
            for o in range(out_features)
        ],
        dtype=np.float32,
    )

    def encode_parameter(array: np.ndarray, dtype_name: str) -> np.ndarray:
        if dtype_name == "bfloat16":
            return float32_to_bfloat16_carrier(array)
        if dtype_name in ("float32", "float16"):
            return np.array(array, dtype=np.dtype(dtype_name))
        raise ValueError(f"unsupported parameter dtype {dtype_name!r}")

    indices = np.arange(in_features) // group_size
    dequant = (
        codes.astype(np.float32) * scales_f32[:, indices] + biases_f32[:, indices]
    ).astype(np.float32)
    return {
        "weight": pack_mlx_uint32_codes(codes, bits),
        "scales": encode_parameter(scales_f32, scale_dtype),
        "biases": encode_parameter(biases_f32, bias_dtype),
        "codes": codes,
        "scales_f32": scales_f32,
        "biases_f32": biases_f32,
        "dequant": dequant,
        "bits": bits,
        "group_size": group_size,
    }


FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

_FP8_E4M3_FINITE_POOL = np.asarray(
    [0x00, 0x38, 0xB8, 0x30, 0x40, 0x7E, 0xFE, 0x80, 0x01, 0x08, 0xC0, 0x34, 0x7D, 0xFD],
    dtype=np.uint8,
)


def decode_e8m0_bytes(raw: np.ndarray) -> np.ndarray:
    """Decode valid OCP E8M0 scale bytes (rejects 0xFF)."""
    array = np.asarray(raw, dtype=np.uint8)
    if np.any(array == 0xFF):
        raise ValueError("E8M0 scale byte 0xFF (NaN) is not allowed")
    bits = (array.astype(np.uint32) << np.uint32(23)).astype(np.uint32)
    bits = np.where(array == 0, np.uint32(0x00400000), bits).astype(np.uint32)
    return bits.view(np.float32).reshape(array.shape)


def decode_fp8_e4m3_bytes(raw: np.ndarray) -> np.ndarray:
    """Decode valid finite FP8 E4M3 bytes (rejects NaN)."""
    bits = np.asarray(raw, dtype=np.uint8)
    if np.any((bits & 0x7F) == 0x7F):
        raise ValueError("FP8 E4M3 NaN byte is not allowed")
    magnitude = bits & 0x7F
    exponent = (magnitude >> 3).astype(np.int32)
    mantissa = (magnitude & 0x07).astype(np.float32)
    significand = np.where(exponent == 0, mantissa, mantissa + 8.0)
    values = np.ldexp(significand, np.maximum(exponent, 1) - 10)
    return np.copysign(values, np.where(bits & 0x80, -1.0, 1.0)).astype(np.float32)


def mlx_microscaling_fixture(
    *,
    mode: str = "mxfp4",
    out_features: int = 4,
    in_features: int = 64,
    global_scale: float | None = None,
) -> dict[str, Any]:
    """Deterministic MLX microscaling fixture with expected float32 dequant.

    Weights are packed LSB-first uint32 words; scales are raw uint8 bytes
    (OCP E8M0 for mxfp4/mxfp8, FP8 E4M3 for nvfp4). The fixture includes
    E8M0 ``e=0``/``e=254`` edges and finite FP8 E4M3 scale edges while keeping
    every dequantized value finite.
    """
    if mode not in ("mxfp4", "mxfp8", "nvfp4"):
        raise ValueError("mode must be 'mxfp4', 'mxfp8', or 'nvfp4'")
    bits = 4 if mode in ("mxfp4", "nvfp4") else 8
    group_size = 16 if mode == "nvfp4" else 32
    if in_features % group_size or (in_features * bits) % 32:
        raise ValueError(
            "in_features must be divisible by group_size and pack into whole "
            "uint32 words"
        )
    num_groups = in_features // group_size
    if out_features < 1 or num_groups < 1:
        raise ValueError("out_features and in_features must be positive")
    if mode == "mxfp8":
        codes = np.empty((out_features, in_features), dtype=np.uint8)
        for o in range(out_features):
            for i in range(in_features):
                codes[o, i] = _FP8_E4M3_FINITE_POOL[
                    (o * 7 + i * 3) % len(_FP8_E4M3_FINITE_POOL)
                ]
    else:
        codes = np.array(
            [
                [(o * 5 + i * 3 + 1) % 16 for i in range(in_features)]
                for o in range(out_features)
            ],
            dtype=np.uint8,
        )
    if mode in ("mxfp4", "mxfp8"):
        e8m0_pool = np.asarray([127, 126, 128, 125, 129], dtype=np.uint8)
        scales = np.empty((out_features, num_groups), dtype=np.uint8)
        for o in range(out_features):
            for g in range(num_groups):
                scales[o, g] = e8m0_pool[(o * 3 + g * 2) % len(e8m0_pool)]
        # Include both E8M0 edges: e=0 (2**-127) and e=254 (2**127).
        scales[0, 0] = 0
        if out_features >= 2:
            scales[1, 0] = 254
            # Keep the largest finite E8M0 scale away from code overflow.
            codes[1, 0:group_size] = 0
        scales_f32 = decode_e8m0_bytes(scales)
    else:
        fp8_pool = np.asarray(
            [0x38, 0x30, 0x40, 0x7E, 0x00, 0x80, 0x01, 0xB8], dtype=np.uint8
        )
        scales = np.empty((out_features, num_groups), dtype=np.uint8)
        for o in range(out_features):
            for g in range(num_groups):
                scales[o, g] = fp8_pool[(o * 3 + g * 2) % len(fp8_pool)]
        # Guarantee FP8 E4M3 edge finite bytes (448.0 and 0.0).
        scales[0, 0] = 0x7E
        if out_features >= 2:
            scales[1, 0] = 0x00
        scales_f32 = decode_fp8_e4m3_bytes(scales)

    group_indices = np.arange(in_features) // group_size
    expanded = scales_f32[:, group_indices]
    if mode == "mxfp8":
        decoded_codes = decode_fp8_e4m3_bytes(codes)
    else:
        decoded_codes = np.asarray(FP4_E2M1_TABLE, dtype=np.float32)[codes]

    global_scale_array: np.ndarray | None = None
    if global_scale is not None:
        global_scale_array = np.asarray(global_scale, dtype=np.float32)
        if global_scale_array.shape != ():
            raise ValueError("global_scale must be a scalar")
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        if mode == "nvfp4" and global_scale_array is not None:
            inv = np.float32(
                np.float32(global_scale_array) / np.float32(448.0 * 6.0)
            )
            scaled = np.asarray(expanded * inv, dtype=np.float32)
            dequant = np.asarray(decoded_codes * scaled, dtype=np.float32)
        else:
            dequant = np.asarray(decoded_codes * expanded, dtype=np.float32)
    return {
        "mode": mode,
        "scheme": f"mlx-{mode}/v1",
        "bits": bits,
        "group_size": group_size,
        "weight": pack_mlx_uint32_codes(codes, bits),
        "scales": scales,
        "global_scale": global_scale_array,
        "codes": codes,
        "scales_f32": scales_f32,
        "dequant": dequant,
    }


def build_safetensors(
    tensors: dict[str, tuple[str, np.ndarray]],
    *,
    metadata: dict[str, str] | None = None,
) -> bytes:
    """Build a deterministic little-endian ``.safetensors`` file."""
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype_name, array) in tensors.items():
        np_dtype = _SAFETENSORS_DTYPES.get(dtype_name)
        if np_dtype is None:
            raise ValueError(f"unsupported safetensors dtype {dtype_name!r}")
        source = np.asarray(array)
        contiguous = np.ascontiguousarray(source, dtype=np_dtype).reshape(source.shape)
        blob = contiguous.tobytes()
        header[name] = {
            "dtype": dtype_name,
            "shape": list(source.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        chunks.append(blob)
        offset += len(blob)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def build_safetensors_raw(header: dict[str, Any] | bytes, data: bytes) -> bytes:
    """Build a safetensors file from a raw/object header for negative tests."""
    if isinstance(header, (bytes, bytearray)):
        header_bytes = bytes(header)
    else:
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + data
