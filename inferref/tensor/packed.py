"""Canonical sub-byte packing, independent of quantization.

Four-bit types use two logical elements per byte, low nibble first. Two-bit
types use four logical elements per byte, LSB-first. Signed values are stored
as two's-complement bit patterns; unused high bits in the final byte must be
zero.
"""

from __future__ import annotations

import numpy as np

from inferref.ir.dtypes import (
    PACKED_DTYPE_BITS,
    PACKED_DTYPES,
    dtype_payload_nbytes,
    packed_tail_mask,
)

_CARRIERS = {"int2": "int8", "int4": "int8", "uint2": "uint8", "uint4": "uint8"}
_RANGES = {"int2": (-2, 1), "int4": (-8, 7), "uint2": (0, 3), "uint4": (0, 15)}


def _tail_error(dtype: str) -> str:
    return "unused high nibble must be zero" if PACKED_DTYPE_BITS[dtype] == 4 else "unused high tail bits must be zero"


def pack_subbyte(values: np.ndarray, dtype: str) -> bytes:
    """Pack logical codes into canonical little-endian bytes for ``dtype``."""
    if dtype not in PACKED_DTYPES:
        raise ValueError(f"not a packed dtype: {dtype}")
    carrier = np.dtype(_CARRIERS[dtype])
    if not isinstance(values, np.ndarray) or values.dtype != carrier:
        raise ValueError(f"{dtype} packing requires logical {carrier.name} codes (no implicit cast)")
    low, high = _RANGES[dtype]
    if np.any(values < low) or np.any(values > high):
        raise ValueError(f"{dtype} codes must be in [{low}, {high}]")
    bits = PACKED_DTYPE_BITS[dtype]
    per_byte = 8 // bits
    mask = (1 << bits) - 1
    flat = values.reshape(-1).astype(np.uint8) & mask
    packed = np.zeros(dtype_payload_nbytes(dtype, flat.size), dtype=np.uint8)
    for slot in range(per_byte):
        chunk = flat[slot::per_byte]
        if chunk.size:
            packed[:chunk.size] |= chunk << (bits * slot)
    return packed.tobytes()


def unpack_subbyte(payload: bytes | bytearray | memoryview, dtype: str, numel: int) -> np.ndarray:
    """Unpack canonical little-endian bytes into logical codes for ``dtype``."""
    if dtype not in PACKED_DTYPES:
        raise ValueError(f"not a packed dtype: {dtype}")
    if len(payload) != dtype_payload_nbytes(dtype, numel):
        raise ValueError("packed payload length does not match logical numel")
    mask = packed_tail_mask(dtype, numel)
    if mask and payload[-1] & mask:
        raise ValueError(_tail_error(dtype))
    bits = PACKED_DTYPE_BITS[dtype]
    per_byte = 8 // bits
    packed = np.frombuffer(payload, dtype=np.uint8)
    if dtype in ("int2", "int4"):
        unpacked = np.empty((packed.size, per_byte), dtype=np.int8)
        right_shift = np.int8(8 - bits)
        for slot in range(per_byte):
            left_shift = 8 - bits * (slot + 1)
            shifted = (packed << np.uint8(left_shift)) if left_shift else packed
            unpacked[:, slot] = shifted.view(np.int8) >> right_shift
    else:
        code_mask = np.uint8((1 << bits) - 1)
        unpacked = np.empty((packed.size, per_byte), dtype=np.uint8)
        for slot in range(per_byte):
            unpacked[:, slot] = (packed >> np.uint8(bits * slot)) & code_mask
    flat = unpacked.reshape(-1)
    return flat if numel == flat.size else flat[:numel].copy()


def pack_nibbles(values: np.ndarray, dtype: str) -> bytes:
    """Pack INT4/UINT4 codes; 2-bit dtypes are intentionally rejected here."""
    if dtype not in {"int4", "uint4"}:
        raise ValueError(f"pack_nibbles supports only int4/uint4, got {dtype!r}")
    return pack_subbyte(values, dtype)


def unpack_nibbles(payload: bytes | bytearray | memoryview, dtype: str, numel: int) -> np.ndarray:
    """Unpack INT4/UINT4 codes; 2-bit dtypes are intentionally rejected here."""
    if dtype not in {"int4", "uint4"}:
        raise ValueError(f"unpack_nibbles supports only int4/uint4, got {dtype!r}")
    return unpack_subbyte(payload, dtype, numel)
