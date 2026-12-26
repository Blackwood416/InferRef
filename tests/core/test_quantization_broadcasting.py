"""Bit-exact parity, edge-shape, immutability, and peak-memory tests for reshaped broadcasting."""

from __future__ import annotations

import gc
import tracemalloc

import numpy as np
import pytest

from inferref.quantization.lut import dequantize_lut, lut_parameters
from inferref.quantization.nf4 import NF4_CODEBOOK, dequantize_nf4, nf4_parameters
from inferref.quantization.reference import (
    _FP4_E2M1_ARRAY,
    _apply_parameter_inplace,
    _fp8_parameters,
    _mlx_microscaling_parameters,
    _mlx_parameters,
    _parameters,
    dequantize_affine,
    dequantize_fp8,
    dequantize_mlx_affine,
    dequantize_mlx_microscaling,
    quantize_affine,
    validate_parameters,
)
from inferref.quantization.spec import QuantizationError, QuantizationSpec
from inferref.tensor.codec import TensorView, contiguous_stride
from inferref.tensor.dtype_numpy import (
    float8_bytes_to_float32,
    float32_to_bfloat16_bytes,
)


def _tv(arr: np.ndarray, dtype: str) -> TensorView:
    return TensorView(
        dtype=dtype,
        shape=arr.shape,
        stride=contiguous_stride(arr.shape),
        storage_offset=0,
        data=arr,
    )


def _assert_bit_exact(actual: np.ndarray, expected: np.ndarray) -> None:
    assert actual.dtype == np.float32
    assert expected.dtype == np.float32
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(
        np.ascontiguousarray(actual).view(np.uint32),
        np.ascontiguousarray(expected).view(np.uint32),
    )


def _measure_peak_bytes(fn) -> int:
    # Warm up once outside tracemalloc to avoid one-time import/cache noise.
    out = fn()
    del out
    gc.collect()
    tracemalloc.start()
    try:
        out = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    del out
    gc.collect()
    return peak


@pytest.mark.parametrize(
    ("shape", "group_size"),
    [
        ((1024, 1024), 64),
        ((1000, 1000), 64),
        ((13, 17), 64),
        ((7,), 64),
        ((3, 5, 7), 8),
        ((0, 16), 64),
        ((), 64),
    ],
)
def test_nf4_bit_exact_parity(shape: tuple[int, ...], group_size: int) -> None:
    rng = np.random.default_rng(101)
    spec = QuantizationSpec(
        scheme="nf4/v1",
        storage_dtype="uint4",
        logical_shape=shape,
        scale_value_id=1,
        codebook_value_id=2,
        codebook="bitsandbytes-nf4/v1",
        granularity="per_block",
        group_size=group_size,
        rounding="none",
        saturation="none",
    )
    codes_arr = rng.integers(0, 16, size=shape, dtype=np.uint8)
    codes_before = codes_arr.copy()
    scale_arr = rng.uniform(0.01, 2.5, size=spec.parameter_shape).astype(np.float32)
    book_arr = np.asarray(NF4_CODEBOOK, dtype=np.float32)
    values = {1: _tv(scale_arr, "float32"), 2: _tv(book_arr, "float32")}
    codes_tv = _tv(codes_arr, "uint4")

    actual = dequantize_nf4(codes_tv, spec, values=values)

    scale_ref, book_ref = nf4_parameters(spec, values)
    groups = np.arange(codes_arr.size, dtype=np.int64) // group_size
    expected = (book_ref[codes_arr.reshape(-1)] * scale_ref[groups]).reshape(shape)
    _assert_bit_exact(actual, expected)
    np.testing.assert_array_equal(codes_arr, codes_before)


@pytest.mark.parametrize("scheme", ["lut-q2/v1", "lut-q4/v1"])
@pytest.mark.parametrize(
    ("shape", "group_size"),
    [
        ((1024, 1024), 64),
        ((1000, 1000), 64),
        ((13, 17), 64),
        ((5,), 32),
        ((2, 3, 5), 4),
        ((0, 8), 16),
    ],
)
def test_lut_bit_exact_parity(scheme: str, shape: tuple[int, ...], group_size: int) -> None:
    rng = np.random.default_rng(202)
    storage = "uint2" if scheme == "lut-q2/v1" else "uint4"
    spec = QuantizationSpec(
        scheme=scheme,
        storage_dtype=storage,
        logical_shape=shape,
        scale_value_id=1,
        codebook_value_id=2,
        codebook=f"test-{scheme}",
        granularity="per_block",
        group_size=group_size,
        rounding="none",
        saturation="none",
    )
    high = 4 if scheme == "lut-q2/v1" else 16
    codes_arr = rng.integers(0, high, size=shape, dtype=np.uint8)
    scale_arr = rng.uniform(-3.0, 3.0, size=spec.parameter_shape).astype(np.float32)
    book_arr = rng.uniform(-2.0, 2.0, size=(high,)).astype(np.float32)
    values = {1: _tv(scale_arr, "float32"), 2: _tv(book_arr, "float32")}
    codes_tv = _tv(codes_arr, storage)

    actual = dequantize_lut(codes_tv, spec, values=values)

    scale_ref, book_ref = lut_parameters(spec, values)
    groups = np.arange(codes_arr.size, dtype=np.int64) // group_size
    expected = (book_ref[codes_arr.reshape(-1)] * scale_ref[groups]).reshape(shape)
    _assert_bit_exact(actual, expected)


@pytest.mark.parametrize(
    ("shape", "granularity", "axis", "group_size", "has_zp"),
    [
        ((1024, 1024), "per_group", 1, 64, True),
        ((1000, 1000), "per_group", 1, 64, True),
        ((1000, 1000), "per_group", 0, 64, False),
        ((13, 17), "per_group", 1, 64, True),
        ((13, 17), "per_group", 0, 32, True),
        ((19,), "per_group", 0, 64, True),
        ((3, 17, 11), "per_group", 1, 5, True),
        ((3, 17, 11), "per_group", 2, 16, False),
        ((4, 0), "per_group", 1, 8, True),
        ((0, 16), "per_group", 1, 8, True),
        ((13, 17), "per_axis", 0, None, True),
        ((13, 17), "per_axis", 1, None, False),
        ((13, 17), "per_tensor", None, None, True),
        ((), "per_tensor", None, None, True),
    ],
)
def test_affine_dequantize_and_quantize_bit_exact_parity(
    shape: tuple[int, ...],
    granularity: str,
    axis: int | None,
    group_size: int | None,
    has_zp: bool,
) -> None:
    rng = np.random.default_rng(303)
    spec = QuantizationSpec(
        scheme="affine-int8/v1",
        storage_dtype="int8",
        logical_shape=shape,
        scale_value_id=1,
        zero_point_value_id=2 if has_zp else None,
        granularity=granularity,
        axis=axis,
        group_size=group_size,
    )
    codes_arr = rng.integers(-128, 128, size=shape, dtype=np.int8)
    codes_before = codes_arr.copy()
    scale_arr = rng.uniform(0.01, 2.0, size=spec.parameter_shape).astype(np.float32)
    values: dict[int, TensorView] = {1: _tv(scale_arr, "float32")}
    if has_zp:
        zp_arr = rng.integers(-128, 128, size=spec.parameter_shape, dtype=np.int8)
        values[2] = _tv(zp_arr, "int8")
    codes_tv = _tv(codes_arr, "int8")

    actual = dequantize_affine(codes_tv, spec, values=values)
    exp_scale, exp_zero = _parameters(spec, values)
    expected = np.asarray((codes_arr.astype(np.float32) - exp_zero) * exp_scale, dtype=np.float32)
    _assert_bit_exact(actual, expected)
    np.testing.assert_array_equal(codes_arr, codes_before)

    # Also verify validate_parameters keeps expanded logical_shape contract.
    val_scale, val_zero = validate_parameters(spec, values)
    assert val_scale.shape == shape
    assert val_zero.shape == shape

    # Verify quantize_affine parity and source immutability.
    source = rng.uniform(-50.0, 50.0, size=shape).astype(np.float32)
    source_before = source.copy()
    q_actual = quantize_affine(source, spec, values=values)
    with np.errstate(over="ignore", invalid="raise", divide="raise", under="ignore"):
        q_expected = np.asarray(
            np.clip(np.rint(source / exp_scale) + exp_zero, *spec.code_range),
            dtype=np.int8,
        )
    np.testing.assert_array_equal(q_actual, q_expected)
    np.testing.assert_array_equal(source, source_before)


@pytest.mark.parametrize(
    ("shape", "axis", "group_size", "scale_dtype", "bias_dtype"),
    [
        ((1024, 1024), 1, 64, "float32", "float32"),
        ((64, 128), 0, 32, "float16", "bfloat16"),
        ((2, 64, 96), 2, 32, "bfloat16", "float16"),
        ((128,), 0, 64, "float32", "float16"),
    ],
)
def test_mlx_affine_bit_exact_parity(
    shape: tuple[int, ...],
    axis: int,
    group_size: int,
    scale_dtype: str,
    bias_dtype: str,
) -> None:
    rng = np.random.default_rng(404)
    spec = QuantizationSpec(
        scheme="mlx-affine-uint4/v1",
        storage_dtype="uint4",
        logical_shape=shape,
        scale_value_id=1,
        bias_value_id=2,
        granularity="per_group",
        axis=axis,
        group_size=group_size,
    )
    codes_arr = rng.integers(0, 16, size=shape, dtype=np.uint8)

    def _encode_param(dtype: str) -> TensorView:
        f32 = rng.uniform(-2.0, 2.0, size=spec.parameter_shape).astype(np.float32)
        if dtype == "float32":
            return _tv(f32, "float32")
        if dtype == "float16":
            return _tv(f32.astype(np.float16), "float16")
        return _tv(float32_to_bfloat16_bytes(f32), "bfloat16")

    values = {1: _encode_param(scale_dtype), 2: _encode_param(bias_dtype)}
    actual = dequantize_mlx_affine(_tv(codes_arr, "uint4"), spec, values=values)

    exp_scale, exp_bias = _mlx_parameters(spec, values)
    expected = np.asarray(codes_arr.astype(np.float32) * exp_scale + exp_bias, dtype=np.float32)
    _assert_bit_exact(actual, expected)


@pytest.mark.parametrize(
    ("scheme", "shape", "axis", "use_global"),
    [
        ("mlx-nvfp4/v1", (1024, 1024), 1, True),
        ("mlx-nvfp4/v1", (64, 48), 1, False),
        ("mlx-nvfp4/v1", (3, 32, 48), 1, True),
        ("mlx-mxfp4/v1", (64, 96), 1, False),
        ("mlx-mxfp8/v1", (64, 96), 1, False),
    ],
)
def test_mlx_microscaling_bit_exact_parity(
    scheme: str,
    shape: tuple[int, ...],
    axis: int,
    use_global: bool,
) -> None:
    rng = np.random.default_rng(505)
    group_size = 16 if scheme == "mlx-nvfp4/v1" else 32
    storage = "float8_e4m3fn" if scheme == "mlx-mxfp8/v1" else "uint4"
    spec = QuantizationSpec(
        scheme=scheme,
        storage_dtype=storage,
        logical_shape=shape,
        scale_value_id=1,
        global_scale_value_id=2 if use_global else None,
        granularity="per_group",
        axis=axis,
        group_size=group_size,
    )
    if storage == "uint4":
        codes_arr = rng.integers(0, 16, size=shape, dtype=np.uint8)
        decoded_ref = _FP4_E2M1_ARRAY[codes_arr]
    else:
        # Avoid 0x7F / 0xFF (FP8 E4M3FN NaN).
        codes_arr = rng.integers(0, 0x7F, size=shape, dtype=np.uint8)
        decoded_ref = float8_bytes_to_float32(codes_arr, "float8_e4m3fn")

    if scheme == "mlx-nvfp4/v1":
        scale_bytes = rng.integers(0x10, 0x7E, size=spec.parameter_shape, dtype=np.uint8)
        values: dict[int, TensorView] = {1: _tv(scale_bytes, "float8_e4m3fn")}
        if use_global:
            values[2] = _tv(np.asarray(3.75, dtype=np.float32), "float32")
    else:
        scale_bytes = rng.integers(100, 150, size=spec.parameter_shape, dtype=np.uint8)
        values = {1: _tv(scale_bytes, "uint8")}

    actual = dequantize_mlx_microscaling(_tv(codes_arr, storage), spec, values=values)

    exp_scale, inv = _mlx_microscaling_parameters(spec, values)
    if inv is not None:
        expected = np.asarray(decoded_ref * np.asarray(exp_scale * inv, dtype=np.float32), dtype=np.float32)
    else:
        expected = np.asarray(decoded_ref * exp_scale, dtype=np.float32)
    _assert_bit_exact(actual, expected)


@pytest.mark.parametrize("scheme", ["scaled-fp8-e4m3fn/v1", "scaled-fp8-e5m2/v1"])
@pytest.mark.parametrize(
    ("shape", "granularity", "axis", "group_size", "block_shape"),
    [
        ((1024, 1024), "per_block", None, None, (128, 128)),
        ((1000, 1000), "per_block", None, None, (128, 128)),
        ((13, 17), "per_block", None, None, (4, 5)),
        ((13, 17), "per_block", None, None, (32, 32)),
        ((13, 17), "per_block", None, None, (32, 5)),
        ((13, 17), "per_block", None, None, (4, 32)),
        ((13, 17), "per_group", 1, 6, None),
        ((13, 17), "per_group", 0, 32, None),
        ((13, 17), "per_axis", 0, None, None),
        ((13, 17), "per_tensor", None, None, None),
    ],
)
def test_fp8_bit_exact_parity(
    scheme: str,
    shape: tuple[int, ...],
    granularity: str,
    axis: int | None,
    group_size: int | None,
    block_shape: tuple[int, int] | None,
) -> None:
    rng = np.random.default_rng(606)
    storage = "float8_e4m3fn" if scheme == "scaled-fp8-e4m3fn/v1" else "float8_e5m2"
    spec = QuantizationSpec(
        scheme=scheme,
        storage_dtype=storage,
        logical_shape=shape,
        scale_value_id=1,
        granularity=granularity,
        axis=axis,
        group_size=group_size,
        block_shape=block_shape,
    )
    # Use finite byte range for both E4M3FN and E5M2.
    codes_arr = rng.integers(0x00, 0x7B, size=shape, dtype=np.uint8)
    scale_arr = rng.uniform(0.05, 3.0, size=spec.parameter_shape).astype(np.float32)
    values = {1: _tv(scale_arr, "float32")}

    actual = dequantize_fp8(_tv(codes_arr, storage), spec, values=values)

    exp_scale = _fp8_parameters(spec, values)
    decoded_ref = float8_bytes_to_float32(codes_arr, storage)
    expected = np.asarray(decoded_ref * exp_scale, dtype=np.float32)
    _assert_bit_exact(actual, expected)


def test_non_contiguous_input_does_not_mutate_and_matches_parity() -> None:
    rng = np.random.default_rng(707)
    base = rng.integers(-128, 128, size=(17, 13), dtype=np.int8)
    non_contig = base.T  # shape (13, 17), Fortran-contiguous
    assert not non_contig.flags["C_CONTIGUOUS"]
    before = non_contig.copy()

    spec = QuantizationSpec(
        scheme="affine-int8/v1",
        storage_dtype="int8",
        logical_shape=(13, 17),
        scale_value_id=1,
        zero_point_value_id=2,
        granularity="per_group",
        axis=1,
        group_size=5,
    )
    scale = rng.uniform(0.1, 2.0, size=spec.parameter_shape).astype(np.float32)
    zp = rng.integers(-10, 10, size=spec.parameter_shape, dtype=np.int8)
    values = {1: _tv(scale, "float32"), 2: _tv(zp, "int8")}
    tv = TensorView(
        dtype="int8",
        shape=non_contig.shape,
        stride=(1, 13),
        storage_offset=0,
        data=non_contig,
    )

    actual = dequantize_affine(tv, spec, values=values)
    exp_scale, exp_zero = _parameters(spec, values)
    expected = np.asarray((non_contig.astype(np.float32) - exp_zero) * exp_scale, dtype=np.float32)
    _assert_bit_exact(actual, expected)
    np.testing.assert_array_equal(non_contig, before)


def test_overflow_detection_in_remainder_tails() -> None:
    # NF4 overflow in tail block
    nf4_spec = QuantizationSpec(
        scheme="nf4/v1",
        storage_dtype="uint4",
        logical_shape=(10,),
        scale_value_id=1,
        codebook_value_id=2,
        codebook="bitsandbytes-nf4/v1",
        granularity="per_block",
        group_size=8,
        rounding="none",
        saturation="none",
    )
    nf4_codes = _tv(np.full((10,), 15, dtype=np.uint8), "uint4")
    # scale=3e38 * codebook=1.0 is fine; test LUT with codebook=2.0 * scale=3e38
    lut_spec = QuantizationSpec(
        scheme="lut-q2/v1",
        storage_dtype="uint2",
        logical_shape=(10,),
        scale_value_id=1,
        codebook_value_id=2,
        codebook="overflow-lut",
        granularity="per_block",
        group_size=8,
        rounding="none",
        saturation="none",
    )
    lut_codes = _tv(np.full((10,), 3, dtype=np.uint8), "uint2")
    lut_vals = {
        1: _tv(np.asarray([1.0, 3.0e38], dtype=np.float32), "float32"),
        2: _tv(np.asarray([0.0, 0.5, 1.0, 2.0], dtype=np.float32), "float32"),
    }
    with pytest.raises(QuantizationError, match="LUT dequantization overflow"):
        dequantize_lut(lut_codes, lut_spec, values=lut_vals)

    # Confirm NF4 tail does not falsely overflow when finite
    nf4_vals = {
        1: _tv(np.asarray([1.0, 1.0e38], dtype=np.float32), "float32"),
        2: _tv(np.asarray(NF4_CODEBOOK, dtype=np.float32), "float32"),
    }
    out = dequantize_nf4(nf4_codes, nf4_spec, values=nf4_vals)
    assert np.all(np.isfinite(out))

    # FP8 per_block overflow in bottom-right corner tail
    fp8_spec = QuantizationSpec(
        scheme="scaled-fp8-e4m3fn/v1",
        storage_dtype="float8_e4m3fn",
        logical_shape=(5, 5),
        scale_value_id=1,
        granularity="per_block",
        block_shape=(4, 4),
    )
    fp8_codes = _tv(np.full((5, 5), 0x40, dtype=np.uint8), "float8_e4m3fn")  # 2.0
    fp8_scale = np.ones((2, 2), dtype=np.float32)
    fp8_scale[1, 1] = 3.0e38
    with pytest.raises(QuantizationError, match="FP8 dequantization overflow"):
        dequantize_fp8(fp8_codes, fp8_spec, values={1: _tv(fp8_scale, "float32")})

    # Affine per_group overflow in remainder tail
    aff_spec = QuantizationSpec(
        scheme="affine-int8/v1",
        storage_dtype="int8",
        logical_shape=(2, 10),
        scale_value_id=1,
        zero_point_value_id=None,
        granularity="per_group",
        axis=1,
        group_size=8,
    )
    aff_codes = _tv(np.full((2, 10), 10, dtype=np.int8), "int8")
    aff_scale = np.asarray([[1.0, 1.0e38], [1.0, 1.0]], dtype=np.float32)
    with pytest.raises(QuantizationError, match="dequantization overflow"):
        dequantize_affine(aff_codes, aff_spec, values={1: _tv(aff_scale, "float32")})

    # MLX MXFP4 overflow in fp4 * scale (6.0 * 2**127 > FLT_MAX)
    mx_spec = QuantizationSpec(
        scheme="mlx-mxfp4/v1",
        storage_dtype="uint4",
        logical_shape=(1, 32),
        scale_value_id=1,
        granularity="per_group",
        axis=1,
        group_size=32,
    )
    mx_codes = _tv(np.full((1, 32), 7, dtype=np.uint8), "uint4")  # 6.0
    mx_vals = {
        1: _tv(np.asarray([[254]], dtype=np.uint8), "uint8"),  # 2**127
    }
    with pytest.raises(QuantizationError, match="MLX microscaling dequantization overflow"):
        dequantize_mlx_microscaling(mx_codes, mx_spec, values=mx_vals)


def test_bounded_peak_allocation_overhead() -> None:
    """Verify decoders avoid full-tensor int64 index and float32 parameter copies."""
    rng = np.random.default_rng(808)
    shape = (2048, 2048)
    g = 64
    numel = shape[0] * shape[1]
    out_bytes = numel * 4  # 16 MiB float32 output

    # 1. NF4: previously 4.0x output_bytes (int64 index + expanded scale); now ~1.0x
    nf4_spec = QuantizationSpec(
        scheme="nf4/v1",
        storage_dtype="uint4",
        logical_shape=shape,
        scale_value_id=1,
        codebook_value_id=2,
        codebook="bitsandbytes-nf4/v1",
        granularity="per_block",
        group_size=g,
        rounding="none",
        saturation="none",
    )
    u4_codes = _tv(rng.integers(0, 16, size=shape, dtype=np.uint8), "uint4")
    nf4_vals = {
        1: _tv(rng.uniform(0.01, 1.0, size=(numel // g,)).astype(np.float32), "float32"),
        2: _tv(np.asarray(NF4_CODEBOOK, dtype=np.float32), "float32"),
    }
    nf4_peak = _measure_peak_bytes(lambda: dequantize_nf4(u4_codes, nf4_spec, values=nf4_vals))
    assert nf4_peak < 1.5 * out_bytes, f"NF4 peak {nf4_peak} exceeded 1.5x output ({out_bytes})"

    # 2. LUT-Q4: previously 4.0x output_bytes; now ~1.0x
    lut_spec = QuantizationSpec(
        scheme="lut-q4/v1",
        storage_dtype="uint4",
        logical_shape=shape,
        scale_value_id=1,
        codebook_value_id=2,
        codebook="bench-lut-q4/v1",
        granularity="per_block",
        group_size=g,
        rounding="none",
        saturation="none",
    )
    lut_peak = _measure_peak_bytes(lambda: dequantize_lut(u4_codes, lut_spec, values=nf4_vals))
    assert lut_peak < 1.5 * out_bytes, f"LUT peak {lut_peak} exceeded 1.5x output ({out_bytes})"

    # 3. Affine per_group: previously 3.0x output_bytes; now ~1.02x
    aff_spec = QuantizationSpec(
        scheme="affine-int8/v1",
        storage_dtype="int8",
        logical_shape=shape,
        scale_value_id=1,
        zero_point_value_id=2,
        granularity="per_group",
        axis=1,
        group_size=g,
    )
    aff_codes = _tv(rng.integers(-128, 128, size=shape, dtype=np.int8), "int8")
    aff_vals = {
        1: _tv(rng.uniform(0.01, 1.0, size=(shape[0], shape[1] // g)).astype(np.float32), "float32"),
        2: _tv(rng.integers(-128, 128, size=(shape[0], shape[1] // g), dtype=np.int8), "int8"),
    }
    aff_peak = _measure_peak_bytes(lambda: dequantize_affine(aff_codes, aff_spec, values=aff_vals))
    assert aff_peak < 1.5 * out_bytes, f"Affine peak {aff_peak} exceeded 1.5x output ({out_bytes})"

    # 4. MLX affine: previously 3.25x output_bytes; now ~1.25x (output + bool isfinite mask)
    mlx_spec = QuantizationSpec(
        scheme="mlx-affine-uint4/v1",
        storage_dtype="uint4",
        logical_shape=shape,
        scale_value_id=1,
        bias_value_id=2,
        granularity="per_group",
        axis=1,
        group_size=g,
    )
    mlx_vals = {
        1: _tv(rng.uniform(0.01, 1.0, size=(shape[0], shape[1] // g)).astype(np.float32), "float32"),
        2: _tv(rng.uniform(-1.0, 1.0, size=(shape[0], shape[1] // g)).astype(np.float32), "float32"),
    }
    mlx_peak = _measure_peak_bytes(lambda: dequantize_mlx_affine(u4_codes, mlx_spec, values=mlx_vals))
    assert mlx_peak < 1.75 * out_bytes, f"MLX affine peak {mlx_peak} exceeded 1.75x output ({out_bytes})"

    # 5. FP8 per_block scale application (excluding FP8 byte decode): previously 2.0x; now ~0 extra
    fp8_spec = QuantizationSpec(
        scheme="scaled-fp8-e4m3fn/v1",
        storage_dtype="float8_e4m3fn",
        logical_shape=shape,
        scale_value_id=1,
        granularity="per_block",
        block_shape=(128, 128),
    )
    fp8_buf = np.ones(shape, dtype=np.float32)
    fp8_scale = rng.uniform(0.01, 1.0, size=fp8_spec.parameter_shape).astype(np.float32)
    fp8_peak = _measure_peak_bytes(
        lambda: _apply_parameter_inplace(fp8_buf, fp8_scale, fp8_spec, np.multiply)
    )
    assert fp8_peak < 0.25 * out_bytes, (
        f"FP8 per_block inplace multiply peak {fp8_peak} exceeded 0.25x output ({out_bytes})"
    )
