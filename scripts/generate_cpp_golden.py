"""Generate golden .irtensor fixtures for the Windows C++ cross-language check.

The Windows C++ job deliberately does not install PyTorch: MSVC compilation,
the reader self-test, and the Python-writer -> C++-reader agreement can all be
verified with numpy alone. This script emits a small set of tensors that the
job compares with ``inferref_compare`` in both the positive and a deliberately
corrupted negative direction.

``--quantization-goldens DIR`` additionally writes testcase format 0.4 fixtures
plus float32 bit-pattern expectations for ``inferref_quantization_selftest``.
The fixtures are deterministic and are checked into
``tests/fixtures/cpp_quantization_goldens`` so a mismatch is reviewable.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from inferref.ir.dtypes import FLOAT8_DTYPES
from inferref.quantization import QuantizationSpec, dequantize
from inferref.quantization.nf4 import NF4_CODEBOOK
from inferref.quantization.spec import (
    MLX_AFFINE_BITS,
    MLX_AFFINE_SCHEMES,
    MLX_MICROSCALING_GROUP_SIZE,
    MLX_MICROSCALING_SCHEMES,
)
from inferref.tensor import codec
from inferref.tensor.dtype_numpy import (
    float8_bytes_to_float32,
    float32_to_bfloat16_bytes,
)
from inferref.testcase.requirements import derive_requirements
from inferref.testcase.validate import validate_testcase

QUANTIZATION_GOLDEN_FORMAT = "inferref-cpp-quantization-goldens"
QUANTIZATION_GOLDEN_VERSION = "1.0"

# Value IDs are arbitrary but fixed: they exercise the value_id key, not
# positional indices, and keep regenerated fixtures byte-identical.
_WEIGHT_ID = 100
_OUTPUT_ID = 101
_SCALE_ID = 10
_ZERO_ID = 11
_CODEBOOK_ID = 12
_BIAS_ID = 13
_GLOBAL_SCALE_ID = 14

_AFFINE_STORAGE = {
    "affine-int8/v1": "int8",
    "affine-int4/v1": "int4",
    "affine-uint4/v1": "uint4",
}

_SCHEME_STORAGE = {
    **_AFFINE_STORAGE,
    **MLX_AFFINE_SCHEMES,
    **MLX_MICROSCALING_SCHEMES,
    "nf4/v1": "uint4",
    "lut-q2/v1": "uint2",
    "lut-q4/v1": "uint4",
    "scaled-fp8-e4m3fn/v1": "float8_e4m3fn",
    "scaled-fp8-e5m2/v1": "float8_e5m2",
}

_FP8_FINITE_CODES = np.asarray(
    [0x00, 0x38, 0xB8, 0x30, 0x40, 0x7E, 0xFE, 0x80, 0x01, 0x08, 0xC0, 0x34, 0x7D, 0xFD],
    dtype=np.uint8,
)

# E5M2 has IEEE-style exponent-31 infinities/NaNs (magnitude >= 0x7c), so its
# finite code list differs from E4M3FN.  It covers signed zero, subnormals,
# normal values and the maximum finite magnitudes 0x7b/0xfb.
_FP8_E5M2_FINITE_CODES = np.asarray(
    [
        0x00, 0x80, 0x01, 0x81, 0x02, 0x82, 0x03, 0x83, 0x38, 0xB8,
        0x3C, 0xBC, 0x40, 0xC0, 0x44, 0xC4, 0x48, 0xC8, 0x50, 0xD0,
        0x58, 0xD8, 0x60, 0xE0, 0x68, 0xE8, 0x70, 0xF0, 0x78, 0xF8,
        0x7B, 0xFB, 0x7A, 0xFA, 0x34, 0xB4,
    ],
    dtype=np.uint8,
)

_FP8_FINITE_CODES_BY_SCHEME = {
    "scaled-fp8-e4m3fn/v1": _FP8_FINITE_CODES,
    "scaled-fp8-e5m2/v1": _FP8_E5M2_FINITE_CODES,
}


@dataclass(frozen=True)
class ExtraQuantizationInput:
    """Another quantized input sharing the case scheme, granularity, and shape."""

    name: str
    value_id: int
    codes: np.ndarray
    scale: np.ndarray
    zero: np.ndarray | None = None
    scale_id: int = 20
    zero_id: int = 21
    codebook: np.ndarray | None = None
    codebook_id: int = 22


@dataclass(frozen=True)
class QuantizationCase:
    """One standalone quantized input plus the Python reference result."""

    name: str
    scheme: str
    granularity: str
    shape: tuple[int, ...]
    codes: np.ndarray
    scale: np.ndarray
    zero: np.ndarray | None = None
    axis: int | None = None
    group_size: int | None = None
    codebook: np.ndarray | None = None
    codebook_identity: str | None = None
    input_name: str = "weight"
    extra_inputs: tuple[ExtraQuantizationInput, ...] = ()
    plain_inputs: tuple[tuple[str, np.ndarray, str], ...] = ()
    rounding: str | None = None
    saturation: str | None = None
    block_shape: tuple[int, int] | None = None
    bias: np.ndarray | None = None
    global_scale: np.ndarray | None = None
    scale_dtype: str = "float32"
    bias_dtype: str = "float32"


def _canonical_stride(shape: tuple[int, ...]) -> list[int]:
    stride: list[int] = []
    running = 1
    for dim in reversed(shape):
        stride.append(running)
        running *= max(dim, 1)
    return list(reversed(stride))


def _tensor_metadata(
    dtype: str, shape: tuple[int, ...], value_id: int, quantization: dict | None = None
) -> dict:
    return {
        "dtype": dtype,
        "shape": list(shape),
        "stride": _canonical_stride(shape),
        "storage_offset": 0,
        "contiguous": True,
        "runtime_object_id": None,
        "storage_id": value_id,
        "storage_version": 0,
        **({"quantization": quantization} if quantization is not None else {}),
    }


def _cycle(values: list[float], shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape))
    return np.asarray([values[i % len(values)] for i in range(count)], dtype=np.float32).reshape(shape)


def _int8_codes(shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape))
    values = (np.arange(count, dtype=np.int64) * 37 + 11) % 256 - 128
    values[0] = -128
    values[-1] = 127
    return values.astype(np.int8).reshape(shape)


def _int4_codes(shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape))
    values = (np.arange(count, dtype=np.int64) * 7 + 3) % 16 - 8
    values[0] = -8
    values[-1] = 7
    return values.astype(np.int8).reshape(shape)


def _uint4_codes(shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape))
    values = (np.arange(count, dtype=np.int64) * 5 + 2) % 16
    values[0] = 0
    values[-1] = 15
    return values.astype(np.uint8).reshape(shape)


def _uint8_codes(shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape))
    values = (np.arange(count, dtype=np.int64) * 29 + 7) % 256
    values[0] = 0
    values[-1] = 255
    return values.astype(np.uint8).reshape(shape)


def _uint2_codes(shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape))
    values = (np.arange(count, dtype=np.int64) * 3 + 1) % 4
    return values.astype(np.uint8).reshape(shape)


def _fp8_codes(
    shape: tuple[int, ...],
    roll: int = 0,
    scheme: str = "scaled-fp8-e4m3fn/v1",
) -> np.ndarray:
    table = _FP8_FINITE_CODES_BY_SCHEME[scheme]
    count = int(np.prod(shape))
    indices = (np.arange(count, dtype=np.int64) + roll) % len(table)
    return table[indices].astype(np.uint8).reshape(shape)


def _nf4_indices(shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape))
    return (np.arange(count, dtype=np.int64) % 16).astype(np.uint8).reshape(shape)


def _quantization_cases() -> list[QuantizationCase]:
    """Deterministic coverage of storage dtypes, granularities, and tails."""

    return [
        QuantizationCase(
            "int8-per-tensor", "affine-int8/v1", "per_tensor", (2, 5),
            _int8_codes((2, 5)), np.float32(0.375), np.int8(3),
        ),
        QuantizationCase(
            "int8-per-axis", "affine-int8/v1", "per_axis", (3, 7),
            _int8_codes((3, 7)), _cycle([0.5, 0.25, 0.125], (3,)),
            np.asarray([-1, 3, 7], dtype=np.int8), axis=0,
        ),
        QuantizationCase(
            "int8-per-group", "affine-int8/v1", "per_group", (4, 10),
            _int8_codes((4, 10)),
            _cycle([0.5, 0.25, 0.125, 0.75], (4, 4)),
            np.asarray(
                [-3, 2, 5, -7, 4, -1, 6, 0, 7, -5, 3, 1, -8, 5, 2, 4], dtype=np.int8
            ).reshape(4, 4),
            axis=1, group_size=3,
        ),
        QuantizationCase(
            "int4-per-tensor-odd-tail", "affine-int4/v1", "per_tensor", (3, 5),
            _int4_codes((3, 5)), np.float32(0.25), np.int8(-2),
        ),
        QuantizationCase(
            "int4-per-axis", "affine-int4/v1", "per_axis", (5, 3),
            _int4_codes((5, 3)), _cycle([0.5, 0.25, 0.125, 0.75, 0.5], (5,)),
            np.asarray([-8, -4, 0, 3, 7], dtype=np.int8), axis=0,
        ),
        QuantizationCase(
            "int4-per-group", "affine-int4/v1", "per_group", (4, 7),
            _int4_codes((4, 7)),
            _cycle([0.5, 0.25, 0.125], (4, 3)),
            np.asarray(
                [-6, -2, 3, 1, 5, -4, 7, 0, -8, 4, 2, -1], dtype=np.int8
            ).reshape(4, 3),
            axis=1, group_size=3,
        ),
        QuantizationCase(
            "uint4-per-tensor-odd-tail", "affine-uint4/v1", "per_tensor", (3, 5),
            _uint4_codes((3, 5)), np.float32(0.75), np.uint8(7),
        ),
        QuantizationCase(
            "uint4-per-axis", "affine-uint4/v1", "per_axis", (4, 5),
            _uint4_codes((4, 5)), _cycle([0.5, 0.25, 0.125, 0.75, 1.5], (5,)),
            np.asarray([0, 4, 9, 12, 15], dtype=np.uint8), axis=1,
        ),
        QuantizationCase(
            "uint4-per-group", "affine-uint4/v1", "per_group", (5, 3),
            _uint4_codes((5, 3)),
            _cycle([0.5, 0.25, 0.125, 0.75, 1.5, 0.375, 2.0, 0.625, 0.875], (3, 3)),
            np.asarray(
                [1, 5, 9, 13, 2, 6, 10, 14, 3], dtype=np.uint8
            ).reshape(3, 3),
            axis=0, group_size=2,
        ),
        QuantizationCase(
            "nf4-per-block", "nf4/v1", "per_block", (5, 7),
            _nf4_indices((5, 7)),
            np.asarray([0.5, 0.0, 1.25], dtype=np.float32),
            group_size=16, codebook=np.asarray(NF4_CODEBOOK, dtype=np.float32),
        ),
        QuantizationCase(
            "nf4-per-block-tail", "nf4/v1", "per_block", (3, 3),
            _nf4_indices((3, 3)),
            np.asarray([0.25, 0.5, 1.5], dtype=np.float32),
            group_size=4, codebook=np.asarray(NF4_CODEBOOK, dtype=np.float32),
        ),
        QuantizationCase(
            "nf4-blocks-cross-rows", "nf4/v1", "per_block", (4, 8),
            _nf4_indices((4, 8)),
            np.asarray([0.125, 0.5, 0.0, 0.25, 0.75, 0.5, 0.25], dtype=np.float32),
            group_size=5, codebook=np.asarray(NF4_CODEBOOK, dtype=np.float32),
        ),
        QuantizationCase(
            "lut-q2-per-block-cross-row", "lut-q2/v1", "per_block", (2, 3),
            _uint2_codes((2, 3)),
            np.asarray([0.25, 2.0], dtype=np.float32),
            group_size=4,
            codebook=np.asarray([0.5, -1.25, 2.0, 3.5], dtype=np.float32),
            codebook_identity="custom-q2/v1",
        ),
        QuantizationCase(
            "lut-q2-per-group-odd-tail", "lut-q2/v1", "per_group", (2, 5),
            _uint2_codes((2, 5)),
            np.asarray([0.5, 2.0, 4.0], dtype=np.float32),
            group_size=4,
            codebook=np.asarray([1.0, 2.0, -0.5, 4.0], dtype=np.float32),
            codebook_identity="dflash2-q2/v1",
        ),
        QuantizationCase(
            "lut-q2-tail0", "lut-q2/v1", "per_block", (4,),
            _uint2_codes((4,)),
            np.asarray([0.5, 1.5], dtype=np.float32),
            group_size=2,
            codebook=np.asarray([0.5, -1.25, 2.0, 3.5], dtype=np.float32),
            codebook_identity="custom-q2/v1",
        ),
        QuantizationCase(
            "lut-q2-tail1", "lut-q2/v1", "per_group", (5,),
            _uint2_codes((5,)),
            np.asarray([0.25, 2.0], dtype=np.float32),
            group_size=3,
            codebook=np.asarray([1.0, 2.0, -0.5, 4.0], dtype=np.float32),
            codebook_identity="dflash2-q2/v1",
        ),
        QuantizationCase(
            "lut-q2-tail2", "lut-q2/v1", "per_block", (6,),
            _uint2_codes((6,)),
            np.asarray([0.5, 0.75], dtype=np.float32),
            group_size=4,
            codebook=np.asarray([0.5, -1.25, 2.0, 3.5], dtype=np.float32),
            codebook_identity="custom-q2/v1",
        ),
        QuantizationCase(
            "lut-q2-tail3", "lut-q2/v1", "per_group", (7,),
            _uint2_codes((7,)),
            np.asarray([0.5, 0.25, 1.0], dtype=np.float32),
            group_size=3,
            codebook=np.asarray([1.0, 2.0, -0.5, 4.0], dtype=np.float32),
            codebook_identity="custom-q2/v1",
        ),
        QuantizationCase(
            "lut-q4-per-block-cross-row", "lut-q4/v1", "per_block", (3, 3),
            _uint4_codes((3, 3)),
            np.asarray([0.5, 2.0, 0.75], dtype=np.float32),
            group_size=4,
            codebook=np.asarray([(i - 8) * 0.25 for i in range(16)], dtype=np.float32),
            codebook_identity="custom-q4/v1",
        ),
        QuantizationCase(
            "lut-q4-per-group-odd-tail", "lut-q4/v1", "per_group", (2, 5),
            _uint4_codes((2, 5)),
            np.asarray([0.25, 1.5, 0.5], dtype=np.float32),
            group_size=4,
            codebook=np.asarray([(i - 7) * 0.125 for i in range(16)], dtype=np.float32),
            codebook_identity="dflash2-q4/v1",
        ),
        QuantizationCase(
            "scaled-fp8-per-tensor", "scaled-fp8-e4m3fn/v1", "per_tensor", (2, 3),
            _fp8_codes((2, 3)), np.float32(0.5),
        ),
        QuantizationCase(
            "scaled-fp8-per-axis-head", "scaled-fp8-e4m3fn/v1", "per_axis", (1, 2, 4, 8),
            _fp8_codes((1, 2, 4, 8)),
            np.asarray([0.5, 2.0], dtype=np.float32),
            axis=1,
        ),
        QuantizationCase(
            "scaled-fp8-per-axis-token", "scaled-fp8-e4m3fn/v1", "per_axis", (1, 2, 4, 8),
            _fp8_codes((1, 2, 4, 8), roll=5),
            np.asarray([0.5, 0.25, 1.0, 2.0], dtype=np.float32),
            axis=2,
        ),
        QuantizationCase(
            "scaled-fp8-per-group", "scaled-fp8-e4m3fn/v1", "per_group", (1, 2, 3, 5),
            _fp8_codes((1, 2, 3, 5)),
            _cycle([0.5, 0.25, 1.0, 2.0, 0.75, 1.5, 0.125, 0.375, 0.625], (1, 2, 3, 3)),
            axis=3, group_size=2,
        ),
        QuantizationCase(
            "kv-affine-int8-per-head", "affine-int8/v1", "per_axis", (1, 2, 4, 4),
            _int8_codes((1, 2, 4, 4)),
            np.asarray([0.25, 0.5], dtype=np.float32),
            np.asarray([-3, 5], dtype=np.int8),
            axis=1,
            input_name="cache_k_in",
            extra_inputs=(
                ExtraQuantizationInput(
                    "cache_v_in", 102, np.roll(_int8_codes((1, 2, 4, 4)), 3, axis=-1),
                    np.asarray([0.75, 0.125], dtype=np.float32),
                    np.asarray([-7, 2], dtype=np.int8),
                    scale_id=20, zero_id=21,
                ),
            ),
            plain_inputs=(
                ("new_k", _cycle([0.5, -0.25, 1.0, -0.75], (1, 2, 1, 4)), "float32"),
                ("new_v", _cycle([-0.5, 0.25, -1.0, 0.75], (1, 2, 1, 4)), "float32"),
                ("position", np.asarray([1], dtype=np.int32), "int32"),
            ),
        ),
        QuantizationCase(
            "kv-scaled-fp8-per-group", "scaled-fp8-e4m3fn/v1", "per_group", (1, 2, 4, 5),
            _fp8_codes((1, 2, 4, 5)),
            _cycle([0.5, 0.25, 1.0, 2.0, 0.75, 1.5], (1, 2, 4, 3)),
            axis=3, group_size=2,
            input_name="cache_k_in",
            extra_inputs=(
                ExtraQuantizationInput(
                    "cache_v_in", 102, _fp8_codes((1, 2, 4, 5), roll=7),
                    _cycle([1.5, 0.5, 0.75, 0.25, 2.0, 1.0], (1, 2, 4, 3)),
                    scale_id=20,
                ),
            ),
            plain_inputs=(
                ("new_k", _cycle([0.5, -0.25, 1.0, -0.75, 0.25], (1, 2, 1, 5)), "float32"),
                ("new_v", _cycle([-0.5, 0.25, -1.0, 0.75, -0.25], (1, 2, 1, 5)), "float32"),
                ("position", np.asarray([1], dtype=np.int32), "int32"),
            ),
        ),
        # Wave 4b scaled FP8 coverage: both schemes, all four granularities,
        # normalized per_axis/per_group axes, and per_block (1,128)/(128,128)
        # including partial blocks in both dimensions.
        QuantizationCase(
            "scaled-fp8-e5m2-per-tensor", "scaled-fp8-e5m2/v1", "per_tensor", (2, 3),
            _fp8_codes((2, 3), scheme="scaled-fp8-e5m2/v1"),
            np.float32(0.5),
            rounding="none", saturation="none",
        ),
        QuantizationCase(
            "scaled-fp8-e4m3fn-per-axis-axis0", "scaled-fp8-e4m3fn/v1", "per_axis",
            (3, 5),
            _fp8_codes((3, 5), roll=2, scheme="scaled-fp8-e4m3fn/v1"),
            _cycle([0.5, 0.25, 1.0], (3,)),
            axis=0,
        ),
        QuantizationCase(
            "scaled-fp8-e5m2-per-axis-axis0", "scaled-fp8-e5m2/v1", "per_axis",
            (3, 5),
            _fp8_codes((3, 5), roll=3, scheme="scaled-fp8-e5m2/v1"),
            _cycle([0.5, 0.25, 1.0], (3,)),
            axis=0,
        ),
        QuantizationCase(
            "scaled-fp8-e5m2-per-axis-axis1", "scaled-fp8-e5m2/v1", "per_axis",
            (3, 5),
            _fp8_codes((3, 5), roll=5, scheme="scaled-fp8-e5m2/v1"),
            _cycle([0.5, 0.25, 1.0, 2.0, 0.125], (5,)),
            axis=1,
        ),
        QuantizationCase(
            "scaled-fp8-e4m3fn-per-group-axis1", "scaled-fp8-e4m3fn/v1", "per_group",
            (4, 7),
            _fp8_codes((4, 7), roll=4, scheme="scaled-fp8-e4m3fn/v1"),
            _cycle([0.5, 0.25, 1.0, 2.0, 0.125, 0.75, 1.5, 0.375, 0.625], (4, 3)),
            axis=1, group_size=3,
        ),
        QuantizationCase(
            "scaled-fp8-e5m2-per-group-axis1", "scaled-fp8-e5m2/v1", "per_group",
            (4, 7),
            _fp8_codes((4, 7), roll=1, scheme="scaled-fp8-e5m2/v1"),
            _cycle([0.5, 0.25, 1.0, 2.0, 0.125, 0.75, 1.5, 0.375, 0.625], (4, 3)),
            axis=1, group_size=3,
        ),
        QuantizationCase(
            "scaled-fp8-e5m2-per-group-axis0", "scaled-fp8-e5m2/v1", "per_group",
            (5, 3),
            _fp8_codes((5, 3), roll=2, scheme="scaled-fp8-e5m2/v1"),
            _cycle([0.5, 0.25, 1.0, 2.0, 0.125, 0.75, 1.5], (3, 3)),
            axis=0, group_size=2,
        ),
        QuantizationCase(
            "scaled-fp8-e4m3fn-per-block-1x128", "scaled-fp8-e4m3fn/v1", "per_block",
            (3, 129),
            _fp8_codes((3, 129), roll=3, scheme="scaled-fp8-e4m3fn/v1"),
            _cycle([0.5, 0.25, 1.0, 2.0, 0.125, 0.75], (3, 2)),
            block_shape=(1, 128), rounding="none", saturation="none",
        ),
        QuantizationCase(
            "scaled-fp8-e5m2-per-block-1x128", "scaled-fp8-e5m2/v1", "per_block",
            (3, 129),
            _fp8_codes((3, 129), roll=5, scheme="scaled-fp8-e5m2/v1"),
            _cycle([0.5, 0.25, 1.0, 2.0, 0.125, 0.75], (3, 2)),
            block_shape=(1, 128),
        ),
        QuantizationCase(
            "scaled-fp8-e4m3fn-per-block-128x128", "scaled-fp8-e4m3fn/v1", "per_block",
            (129, 129),
            _fp8_codes((129, 129), roll=7, scheme="scaled-fp8-e4m3fn/v1"),
            _cycle([0.5, 0.25, 1.0, 2.0], (2, 2)),
            block_shape=(128, 128), rounding="none", saturation="none",
        ),
        QuantizationCase(
            "scaled-fp8-e5m2-per-block-128x128", "scaled-fp8-e5m2/v1", "per_block",
            (129, 129),
            _fp8_codes((129, 129), roll=11, scheme="scaled-fp8-e5m2/v1"),
            _cycle([0.5, 0.25, 1.0, 2.0], (2, 2)),
            block_shape=(128, 128),
        ),
        QuantizationCase(
            "scaled-fp8-e5m2-per-block-default-shape", "scaled-fp8-e5m2/v1",
            "per_block", (2, 3),
            _fp8_codes((2, 3), roll=9, scheme="scaled-fp8-e5m2/v1"),
            _cycle([0.5, 1.0], (2, 1)),
        ),
        *_mlx_affine_cases(),
        *_mlx_microscaling_cases(),
    ]


def _mlx_affine_codes(scheme: str, shape: tuple[int, ...]) -> np.ndarray:
    """In-range MLX codes; uint4/uint8 keep their existing frozen patterns."""
    if scheme == "mlx-affine-uint4/v1":
        return _uint4_codes(shape)
    if scheme == "mlx-affine-uint8/v1":
        return _uint8_codes(shape)
    if scheme == "mlx-affine-uint2/v1":
        return _uint2_codes(shape)
    bits = MLX_AFFINE_BITS[scheme]
    count = int(np.prod(shape))
    values = (np.arange(count, dtype=np.int64) * 3 + 1) % (1 << bits)
    return values.astype(np.uint8).reshape(shape)


def _mlx_affine_case(
    scheme: str,
    group_size: int,
    scale_dtype: str,
    bias_dtype: str,
) -> QuantizationCase:
    shape = (2, group_size * 2)
    codes = _mlx_affine_codes(scheme, shape)
    parameter_shape = (shape[0], shape[1] // group_size)
    scale = _cycle([0.5, -0.25, 1.5, 0.125], parameter_shape)
    bias = _cycle([-1.0, 0.75, 0.25, -0.5], parameter_shape)
    dtype_tag = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}
    scheme_tag = scheme.removeprefix("mlx-affine-").removesuffix("/v1")
    name = (
        f"mlx-affine-{scheme_tag}-g{group_size}-"
        f"s{dtype_tag[scale_dtype]}-b{dtype_tag[bias_dtype]}"
    )
    return QuantizationCase(
        name,
        scheme,
        "per_group",
        shape,
        codes,
        scale,
        axis=1,
        group_size=group_size,
        bias=bias,
        scale_dtype=scale_dtype,
        bias_dtype=bias_dtype,
    )


def _mlx_affine_cases() -> list[QuantizationCase]:
    """MLX affine coverage: all six schemes, group sizes, and parameter dtypes."""

    cases: list[QuantizationCase] = []
    dtypes = ("float32", "float16", "bfloat16")
    # Existing uint4/uint8 cases stay first and unchanged; 0.14.3 appends the
    # remaining bit widths.
    for scheme in (
        "mlx-affine-uint4/v1",
        "mlx-affine-uint8/v1",
        "mlx-affine-uint2/v1",
        "mlx-affine-uint3/v1",
        "mlx-affine-uint5/v1",
        "mlx-affine-uint6/v1",
    ):
        for scale_dtype in dtypes:
            for bias_dtype in dtypes:
                cases.append(
                    _mlx_affine_case(scheme, 64, scale_dtype, bias_dtype)
                )
        cases.append(_mlx_affine_case(scheme, 32, "float16", "bfloat16"))
        cases.append(_mlx_affine_case(scheme, 128, "bfloat16", "float16"))
    return cases


def _fp4_codes(shape: tuple[int, ...]) -> np.ndarray:
    """All 16 FP4 codes in order, including signed zero at code 8."""
    count = int(np.prod(shape))
    return (np.arange(count, dtype=np.int64) % 16).astype(np.uint8).reshape(shape)


def _mlx_microscaling_cases() -> list[QuantizationCase]:
    """MLX microscaling coverage: all schemes, E8M0 edges, FP4 codes, global scale."""

    e8m0_scales = np.asarray([[0], [1], [127], [254]], dtype=np.uint8)
    mxfp4_codes = np.vstack(
        [
            _fp4_codes((3, 32)),
            (np.arange(32, dtype=np.int64) % 2).astype(np.uint8).reshape(1, 32),
        ]
    )
    finite_fp8 = _FP8_FINITE_CODES[np.arange(32) % len(_FP8_FINITE_CODES)]
    small_fp8 = np.asarray([[0x00, 0x80, 0x30, 0xB0] * 8], dtype=np.uint8)
    mxfp8_codes = np.vstack([np.tile(finite_fp8, (3, 1)), small_fp8])
    nvfp4_codes = _fp4_codes((2, 32))
    nvfp4_scales = np.asarray([[0x38, 0x40], [0xB8, 0x3C]], dtype=np.uint8)

    def nvfp4_case(
        name: str, global_scale: np.ndarray | None
    ) -> QuantizationCase:
        return QuantizationCase(
            name,
            "mlx-nvfp4/v1",
            "per_group",
            (2, 32),
            nvfp4_codes,
            nvfp4_scales,
            axis=1,
            group_size=MLX_MICROSCALING_GROUP_SIZE["mlx-nvfp4/v1"],
            global_scale=global_scale,
            scale_dtype="float8_e4m3fn",
        )

    return [
        QuantizationCase(
            "mlx-mxfp4-g32-e8m0",
            "mlx-mxfp4/v1",
            "per_group",
            (4, 32),
            mxfp4_codes,
            e8m0_scales,
            axis=1,
            group_size=MLX_MICROSCALING_GROUP_SIZE["mlx-mxfp4/v1"],
            scale_dtype="uint8",
        ),
        QuantizationCase(
            "mlx-mxfp8-g32-e8m0",
            "mlx-mxfp8/v1",
            "per_group",
            (4, 32),
            mxfp8_codes,
            e8m0_scales,
            axis=1,
            group_size=MLX_MICROSCALING_GROUP_SIZE["mlx-mxfp8/v1"],
            scale_dtype="uint8",
        ),
        nvfp4_case("mlx-nvfp4-g16", None),
        nvfp4_case(
            "mlx-nvfp4-g16-global-positive",
            np.asarray(3.0, dtype=np.float32),
        ),
        nvfp4_case(
            "mlx-nvfp4-g16-global-negative",
            np.asarray(-2.5, dtype=np.float32),
        ),
        nvfp4_case(
            "mlx-nvfp4-g16-global-zero",
            np.asarray(0.0, dtype=np.float32),
        ),
    ]


def _codebook_identity(case: QuantizationCase) -> str | None:
    if case.scheme == "nf4/v1":
        return "bitsandbytes-nf4/v1"
    if case.scheme in ("lut-q2/v1", "lut-q4/v1"):
        return case.codebook_identity or (
            "custom-q2/v1" if case.scheme == "lut-q2/v1" else "custom-q4/v1"
        )
    return None


def _spec_for(
    case: QuantizationCase,
    storage: str,
    *,
    scale_id: int,
    zero_id: int | None,
    codebook_id: int | None,
    codebook_identity: str | None,
    bias_id: int | None = None,
    global_scale_id: int | None = None,
) -> QuantizationSpec:
    codebook_scheme = case.scheme in ("nf4/v1", "lut-q2/v1", "lut-q4/v1")
    default_rounding = "none" if codebook_scheme else "nearest_even"
    default_saturation = "none" if codebook_scheme else "clamp"
    return QuantizationSpec(
        logical_shape=case.shape,
        scale_value_id=scale_id,
        zero_point_value_id=zero_id,
        bias_value_id=bias_id,
        global_scale_value_id=global_scale_id,
        granularity=case.granularity,
        axis=case.axis,
        group_size=case.group_size,
        scheme=case.scheme,
        storage_dtype=storage,
        rounding=case.rounding if case.rounding is not None else default_rounding,
        saturation=(
            case.saturation if case.saturation is not None else default_saturation
        ),
        codebook_value_id=codebook_id if codebook_scheme else None,
        codebook=codebook_identity if codebook_scheme else None,
        block_shape=case.block_shape,
    )


def _write_parameter(
    directory: Path,
    value_id: int,
    value,
    dtype: str,
    parameter_records: list[tuple[int, Path, str, tuple[int, ...]]],
    parameter_values: dict[int, codec.TensorView],
) -> None:
    path = directory / "quantization_parameters" / f"v{value_id}.irtensor"
    if dtype == "bfloat16":
        source = np.asarray(value, dtype=np.float32)
        array = float32_to_bfloat16_bytes(source).reshape(source.shape)
    elif dtype in FLOAT8_DTYPES:
        array = np.asarray(value, dtype=np.uint8)
    else:
        array = np.asarray(value, dtype=dtype)
    codec.write_array(path, array, dtype=dtype)
    parameter_values[value_id] = codec.read(path)
    parameter_records.append((value_id, path, dtype, array.shape))


def _expected_bits(expected: np.ndarray) -> list[str]:
    return [
        f"0x{int(value):08x}"
        for value in np.ascontiguousarray(expected, dtype=np.float32).reshape(-1).view(np.uint32)
    ]


def _write_quantization_case(root: Path, case: QuantizationCase) -> dict:
    codebook_scheme = case.scheme in ("nf4/v1", "lut-q2/v1", "lut-q4/v1")
    storage = _SCHEME_STORAGE[case.scheme]
    identity = _codebook_identity(case)
    primary_zero_id = _ZERO_ID if case.zero is not None else None
    primary_codebook_id = _CODEBOOK_ID if codebook_scheme else None
    primary_bias_id = _BIAS_ID if case.bias is not None else None
    primary_global_scale_id = (
        _GLOBAL_SCALE_ID if case.global_scale is not None else None
    )
    spec = _spec_for(
        case,
        storage,
        scale_id=_SCALE_ID,
        zero_id=primary_zero_id,
        codebook_id=primary_codebook_id,
        codebook_identity=identity,
        bias_id=primary_bias_id,
        global_scale_id=primary_global_scale_id,
    )
    descriptor = spec.to_dict()
    directory = root / "cases" / case.name
    weight_path = directory / "inputs" / f"{case.input_name}.irtensor"
    codec.write_array(weight_path, case.codes, dtype=storage)

    parameter_values: dict[int, codec.TensorView] = {}
    parameter_records: list[tuple[int, Path, str, tuple[int, ...]]] = []
    _write_parameter(
        directory, _SCALE_ID, case.scale, case.scale_dtype,
        parameter_records, parameter_values,
    )
    if case.zero is not None:
        _write_parameter(
            directory,
            _ZERO_ID,
            case.zero,
            spec.zero_point_dtype,
            parameter_records,
            parameter_values,
        )
    if case.bias is not None:
        _write_parameter(
            directory,
            _BIAS_ID,
            case.bias,
            case.bias_dtype,
            parameter_records,
            parameter_values,
        )
    if case.global_scale is not None:
        _write_parameter(
            directory,
            _GLOBAL_SCALE_ID,
            case.global_scale,
            "float32",
            parameter_records,
            parameter_values,
        )
    if codebook_scheme:
        assert case.codebook is not None
        _write_parameter(
            directory,
            _CODEBOOK_ID,
            case.codebook,
            "float32",
            parameter_records,
            parameter_values,
        )

    expected = np.asarray(
        dequantize(codec.read(weight_path), spec, values=parameter_values),
        dtype=np.float32,
    )
    assert expected.shape == case.shape, (case.name, expected.shape)
    reference_path = directory / "reference" / "y.irtensor"
    codec.write_array(reference_path, expected)

    input_entry = {
        "name": case.input_name,
        "value_id": _WEIGHT_ID,
        "payload": f"inputs/{case.input_name}.irtensor",
        "role": "parameter",
        "qualified_name": case.input_name,
        **_tensor_metadata(storage, case.shape, _WEIGHT_ID, descriptor),
    }

    extra_input_entries = []
    extra_value_records = []
    extra_golden = []
    for extra in case.extra_inputs:
        extra_zero_id = extra.zero_id if extra.zero is not None else None
        extra_codebook_id = extra.codebook_id if codebook_scheme else None
        extra_spec = _spec_for(
            case,
            storage,
            scale_id=extra.scale_id,
            zero_id=extra_zero_id,
            codebook_id=extra_codebook_id,
            codebook_identity=identity,
        )
        extra_descriptor = extra_spec.to_dict()
        extra_path = directory / "inputs" / f"{extra.name}.irtensor"
        codec.write_array(extra_path, extra.codes, dtype=storage)
        _write_parameter(
            directory,
            extra.scale_id,
            extra.scale,
            "float32",
            parameter_records,
            parameter_values,
        )
        if extra.zero is not None:
            _write_parameter(
                directory,
                extra.zero_id,
                extra.zero,
                extra_spec.zero_point_dtype,
                parameter_records,
                parameter_values,
            )
        if codebook_scheme:
            codebook = extra.codebook if extra.codebook is not None else case.codebook
            assert codebook is not None
            _write_parameter(
                directory,
                extra.codebook_id,
                codebook,
                "float32",
                parameter_records,
                parameter_values,
            )
        extra_expected = np.asarray(
            dequantize(codec.read(extra_path), extra_spec, values=parameter_values),
            dtype=np.float32,
        )
        assert extra_expected.shape == case.shape, (case.name, extra.name, extra_expected.shape)
        extra_input_entries.append(
            {
                "name": extra.name,
                "value_id": extra.value_id,
                "payload": f"inputs/{extra.name}.irtensor",
                "role": "parameter",
                "qualified_name": extra.name,
                **_tensor_metadata(storage, case.shape, extra.value_id, extra_descriptor),
            }
        )
        extra_value_records.append(
            {
                "id": extra.value_id,
                **_tensor_metadata(storage, case.shape, extra.value_id, extra_descriptor),
                "role": "parameter",
                "qualified_name": extra.name,
                "producer": None,
            }
        )
        extra_golden.append({"input": extra.name, "bits": _expected_bits(extra_expected)})

    plain_input_entries = []
    plain_value_records = []
    for index, (name, array, dtype) in enumerate(case.plain_inputs):
        plain_path = directory / "inputs" / f"{name}.irtensor"
        plain_array = np.asarray(array)
        codec.write_array(plain_path, plain_array, dtype=dtype)
        value_id = 200 + index
        metadata = _tensor_metadata(dtype, tuple(plain_array.shape), value_id)
        plain_input_entries.append(
            {
                "name": name,
                "value_id": value_id,
                "payload": f"inputs/{name}.irtensor",
                **metadata,
            }
        )
        plain_value_records.append(
            {
                "id": value_id,
                **metadata,
                "role": "input",
                "qualified_name": name,
                "producer": None,
            }
        )

    output_metadata = _tensor_metadata("float32", case.shape, _OUTPUT_ID)
    output_entry = {
        "name": "y",
        "value_id": _OUTPUT_ID,
        "payload": "reference/y.irtensor",
        **output_metadata,
    }
    value_records = [
        {
            "id": _WEIGHT_ID,
            **_tensor_metadata(storage, case.shape, _WEIGHT_ID, descriptor),
            "role": "parameter",
            "qualified_name": case.input_name,
            "producer": None,
        },
        *extra_value_records,
        *plain_value_records,
        {
            "id": _OUTPUT_ID,
            **output_metadata,
            "role": "output",
            "qualified_name": "y",
            "producer": None,
        },
    ]
    parameters = []
    for value_id, path, dtype, shape in parameter_records:
        relative = path.relative_to(directory).as_posix()
        parameters.append(
            {
                "value_id": value_id,
                "name": f"v{value_id}",
                "payload": relative,
                **_tensor_metadata(dtype, tuple(shape), value_id),
            }
        )
        value_records.append(
            {
                "id": value_id,
                **_tensor_metadata(dtype, tuple(shape), value_id),
                "role": "parameter",
                "qualified_name": f"v{value_id}",
                "producer": None,
            }
        )

    manifest = {
        "format": "inferref-testcase",
        "format_version": "0.4",
        "name": case.name,
        "origin": {"region": "quantization/reference/v1"},
        "reproducible": True,
        "inputs": [input_entry, *extra_input_entries, *plain_input_entries],
        "outputs": [output_entry],
        "nodes": [],
        "values": value_records,
        "quantization_parameters": parameters,
    }
    manifest["requirements"] = derive_requirements(manifest)
    (directory / "testcase.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    validate_testcase(directory).raise_for_errors()

    result = {
        "name": case.name,
        "testcase": f"cases/{case.name}",
        "input": case.input_name,
        "scheme": case.scheme,
        "granularity": case.granularity,
        "shape": list(case.shape),
        "bits": _expected_bits(expected),
    }
    if extra_golden:
        result["extra_inputs"] = extra_golden
    return result


def generate_quantization_goldens(root: Path) -> Path:
    """Write deterministic format-0.4 testcases and their float32 bit results."""

    root.mkdir(parents=True, exist_ok=True)
    cases = [_write_quantization_case(root, case) for case in _quantization_cases()]
    manifest = {
        "format": QUANTIZATION_GOLDEN_FORMAT,
        "format_version": QUANTIZATION_GOLDEN_VERSION,
        "cases": cases,
    }
    (root / "goldens.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return root


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="directory for the generated fixtures")
    parser.add_argument("--fp8-selftest", type=Path, help="run C++ FP8 reader and verify its writes")
    parser.add_argument("--packed-selftest", type=Path, help="run C++ packed reader and verify its writes")
    parser.add_argument(
        "--quantization-goldens",
        type=Path,
        help="write testcase 0.4 quantization goldens to this directory",
    )
    parser.add_argument(
        "--quantization-selftest",
        type=Path,
        help="run the C++ quantization self-test against the generated goldens",
    )
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    codec.write_array(output / "a.irtensor", a)
    codec.write_array(output / "a_equal.irtensor", a.copy())
    corrupted = a.copy()
    corrupted[1, 1] += 1.0
    codec.write_array(output / "a_corrupted.irtensor", corrupted)

    h = np.linspace(0.0, 1.0, 8, dtype=np.float16)
    codec.write_array(output / "h.irtensor", h)
    codec.write_array(output / "h_equal.irtensor", h.copy())

    raw = np.arange(256, dtype=np.uint8).reshape(16, 16)
    for dtype in sorted(FLOAT8_DTYPES):
        codec.write_array(output / f"{dtype}.irtensor", raw, dtype=dtype)
        codec.write_array(output / f"{dtype}.float32.irtensor", float8_bytes_to_float32(raw, dtype))
    if args.fp8_selftest:
        subprocess.run([str(args.fp8_selftest.resolve()), str(output.resolve())], check=True)
        for dtype in sorted(FLOAT8_DTYPES):
            original = (output / f"{dtype}.irtensor").read_bytes()
            rewritten = (output / f"{dtype}.roundtrip.irtensor").read_bytes()
            if original != rewritten:
                raise RuntimeError(f"C++ FP8 roundtrip changed wire bytes: {dtype}")

    for dtype, carrier, bits in (
        ("int4", "int8", 4),
        ("uint4", "uint8", 4),
        ("int2", "int8", 2),
        ("uint2", "uint8", 2),
    ):
        mask = (1 << bits) - 1
        per_byte = 8 // bits
        signed = dtype.startswith("int")
        raw_values: list[int] = []
        for byte in range(256):
            for slot in range(per_byte):
                code = (byte >> (bits * slot)) & mask
                if signed and code >= (1 << (bits - 1)):
                    code -= 1 << bits
                raw_values.append(code)
        values = np.array(raw_values, dtype=carrier)
        scalar = {"int2": 1, "uint2": 3}.get(dtype, 7)
        for label, codes in (("pairs", values), ("odd", values[:31]),
                             ("scalar", np.array(scalar, dtype=carrier)),
                             ("empty", np.empty((2, 0), dtype=carrier))):
            source = codec.write_array(output / f"{dtype}.{label}.irtensor", codes, dtype=dtype)
            if args.packed_selftest:
                target = output / f"{dtype}.{label}.roundtrip.irtensor"
                subprocess.run([str(args.packed_selftest.resolve()), str(source.resolve()), str(target.resolve())], check=True)
                if source.read_bytes() != target.read_bytes():
                    raise RuntimeError(f"C++ packed roundtrip changed wire bytes: {dtype}/{label}")

    if args.quantization_goldens or args.quantization_selftest:
        quantization_root = args.quantization_goldens or (output / "quantization")
        generate_quantization_goldens(quantization_root)
        if args.quantization_selftest:
            subprocess.run(
                [str(args.quantization_selftest.resolve()), str(quantization_root.resolve())],
                check=True,
            )

    print(f"wrote golden fixtures to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
