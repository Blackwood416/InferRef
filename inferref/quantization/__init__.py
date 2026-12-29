"""Explicit affine INT8/INT4/MLX affine/microscaling, NF4, LUT, and scaled FP8 semantics with lazy imports."""

from typing import TYPE_CHECKING, Any

from inferref.quantization.spec import QuantizationError, QuantizationSpec

if TYPE_CHECKING:
    from inferref.quantization.bitsandbytes import (
        import_bitsandbytes_nf4_projection,
        import_bitsandbytes_quant_state,
    )
    from inferref.quantization.importers import (
        GGUFModel,
        GGUFTensorInfo,
        ImportedQuantization,
        import_awq,
        import_gguf,
        import_gptq,
        import_mlx_affine_linear_testcase,
        import_mlx_affine_weight,
        import_mlx_microscaling_linear_testcase,
        import_mlx_microscaling_weight,
        import_torchao,
        parse_gguf,
        read_safetensors,
        unpack_mlx_uint32_weight,
    )
    from inferref.quantization.kv_cache import (
        QuantizedAppendResult,
        cosine_similarity,
        drift_metrics,
        encode_e4m3fn,
        l2_drift,
        max_abs_error,
        quantized_append_reference,
        sdpa_gqa_quant_kv_reference,
    )
    from inferref.quantization.nf4 import dequantize_nf4, import_bitsandbytes_nf4
    from inferref.quantization.reference import (
        FP4_E2M1_TABLE,
        decode_e8m0_scale,
        dequantize,
        dequantize_affine,
        dequantize_fp8,
        dequantize_lut,
        dequantize_mlx_affine,
        dequantize_mlx_microscaling,
        linear_int4_bf16_reference,
        linear_int4_reference,
        linear_int8_reference,
        linear_lut_q2_bf16_reference,
        linear_lut_q2_reference,
        linear_mlx_affine_w2a16_bf16_reference,
        linear_mlx_affine_w2a16_reference,
        linear_mlx_affine_w3a16_bf16_reference,
        linear_mlx_affine_w3a16_reference,
        linear_mlx_affine_w4a16_bf16_reference,
        linear_mlx_affine_w4a16_reference,
        linear_mlx_affine_w5a16_bf16_reference,
        linear_mlx_affine_w5a16_reference,
        linear_mlx_affine_w6a16_bf16_reference,
        linear_mlx_affine_w6a16_reference,
        linear_mlx_affine_w8a16_bf16_reference,
        linear_mlx_affine_w8a16_reference,
        linear_mlx_mxfp4_w4a16_bf16_reference,
        linear_mlx_mxfp4_w4a16_reference,
        linear_mlx_mxfp8_w8a16_bf16_reference,
        linear_mlx_mxfp8_w8a16_reference,
        linear_mlx_nvfp4_w4a16_bf16_reference,
        linear_mlx_nvfp4_w4a16_reference,
        linear_nf4_bf16_reference,
        linear_nf4_reference,
        linear_scaled_fp8_reference,
        linear_w8a8_int32_bias_reference,
        linear_w8a8_int32_reference,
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
        quantization_fingerprint,
        quantize_affine,
        switch_linear_mlx_reference,
    )


def __getattr__(name: str) -> Any:
    # Parsing a descriptor remains stdlib-only; load numpy for arithmetic only.
    if name in {
        "GGUFModel",
        "GGUFTensorInfo",
        "ImportedQuantization",
        "import_awq",
        "import_gguf",
        "import_gptq",
        "import_mlx_affine_linear_testcase",
        "import_mlx_affine_weight",
        "import_mlx_microscaling_linear_testcase",
        "import_mlx_microscaling_weight",
        "import_torchao",
        "parse_gguf",
        "read_safetensors",
        "unpack_mlx_uint32_weight",
    }:
        from inferref.quantization import importers

        value = getattr(importers, name)
        globals()[name] = value
        return value
    if name in {"import_bitsandbytes_nf4_projection", "import_bitsandbytes_quant_state"}:
        from inferref.quantization import bitsandbytes

        value = getattr(bitsandbytes, name)
        globals()[name] = value
        return value
    if name in {"dequantize_nf4", "import_bitsandbytes_nf4"}:
        from inferref.quantization import nf4

        value = getattr(nf4, name)
        globals()[name] = value
        return value
    if name in {
        "QuantizedAppendResult",
        "cosine_similarity",
        "drift_metrics",
        "encode_e4m3fn",
        "l2_drift",
        "max_abs_error",
        "quantized_append_reference",
        "sdpa_gqa_quant_kv_reference",
    }:
        from inferref.quantization import kv_cache

        value = getattr(kv_cache, name)
        globals()[name] = value
        return value
    if name in {"FP4_E2M1_TABLE", "decode_e8m0_scale", "dequantize", "dequantize_affine",
                "dequantize_fp8", "dequantize_lut",
                "dequantize_mlx_affine", "dequantize_mlx_microscaling",
                "linear_nf4_reference", "linear_int8_reference", "linear_int4_reference",
                "linear_nf4_bf16_reference", "linear_int4_bf16_reference",
                "linear_lut_q2_reference", "linear_lut_q2_bf16_reference",
                "linear_scaled_fp8_reference", "linear_w8a8_int32_bias_reference",
                "linear_w8a8_int32_reference",
                "linear_mlx_affine_w2a16_reference",
                "linear_mlx_affine_w2a16_bf16_reference",
                "linear_mlx_affine_w3a16_reference",
                "linear_mlx_affine_w3a16_bf16_reference",
                "linear_mlx_affine_w4a16_reference",
                "linear_mlx_affine_w4a16_bf16_reference",
                "linear_mlx_affine_w5a16_reference",
                "linear_mlx_affine_w5a16_bf16_reference",
                "linear_mlx_affine_w6a16_reference",
                "linear_mlx_affine_w6a16_bf16_reference",
                "linear_mlx_affine_w8a16_reference",
                "linear_mlx_affine_w8a16_bf16_reference",
                "linear_mlx_mxfp4_w4a16_reference",
                "linear_mlx_mxfp4_w4a16_bf16_reference",
                "linear_mlx_mxfp8_w8a16_reference",
                "linear_mlx_mxfp8_w8a16_bf16_reference",
                "linear_mlx_nvfp4_w4a16_reference",
                "linear_mlx_nvfp4_w4a16_bf16_reference",
                "mlx_affine_linear_w2a16", "mlx_affine_linear_w2a16_bf16",
                "mlx_affine_linear_w3a16", "mlx_affine_linear_w3a16_bf16",
                "mlx_affine_linear_w4a16", "mlx_affine_linear_w4a16_bf16",
                "mlx_affine_linear_w5a16", "mlx_affine_linear_w5a16_bf16",
                "mlx_affine_linear_w6a16", "mlx_affine_linear_w6a16_bf16",
                "mlx_affine_linear_w8a16", "mlx_affine_linear_w8a16_bf16",
                "mlx_mxfp4_linear_w4a16", "mlx_mxfp4_linear_w4a16_bf16",
                "mlx_mxfp8_linear_w8a16", "mlx_mxfp8_linear_w8a16_bf16",
                "mlx_nvfp4_linear_w4a16", "mlx_nvfp4_linear_w4a16_bf16",
                "quantization_fingerprint", "quantize_affine",
                "switch_linear_mlx_reference"}:
        from inferref.quantization import reference

        value = getattr(reference, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "FP4_E2M1_TABLE",
    "GGUFModel",
    "GGUFTensorInfo",
    "ImportedQuantization",
    "QuantizationError",
    "QuantizationSpec",
    "QuantizedAppendResult",
    "cosine_similarity",
    "decode_e8m0_scale",
    "dequantize",
    "dequantize_affine",
    "dequantize_fp8",
    "dequantize_lut",
    "dequantize_mlx_affine",
    "dequantize_mlx_microscaling",
    "dequantize_nf4",
    "drift_metrics",
    "encode_e4m3fn",
    "import_awq",
    "import_bitsandbytes_nf4",
    "import_bitsandbytes_nf4_projection",
    "import_bitsandbytes_quant_state",
    "import_gguf",
    "import_gptq",
    "import_mlx_affine_linear_testcase",
    "import_mlx_affine_weight",
    "import_mlx_microscaling_linear_testcase",
    "import_mlx_microscaling_weight",
    "import_torchao",
    "l2_drift",
    "linear_int4_bf16_reference",
    "linear_int4_reference",
    "linear_int8_reference",
    "linear_lut_q2_bf16_reference",
    "linear_lut_q2_reference",
    "linear_mlx_affine_w2a16_bf16_reference",
    "linear_mlx_affine_w2a16_reference",
    "linear_mlx_affine_w3a16_bf16_reference",
    "linear_mlx_affine_w3a16_reference",
    "linear_mlx_affine_w4a16_bf16_reference",
    "linear_mlx_affine_w4a16_reference",
    "linear_mlx_affine_w5a16_bf16_reference",
    "linear_mlx_affine_w5a16_reference",
    "linear_mlx_affine_w6a16_bf16_reference",
    "linear_mlx_affine_w6a16_reference",
    "linear_mlx_affine_w8a16_bf16_reference",
    "linear_mlx_affine_w8a16_reference",
    "linear_mlx_mxfp4_w4a16_bf16_reference",
    "linear_mlx_mxfp4_w4a16_reference",
    "linear_mlx_mxfp8_w8a16_bf16_reference",
    "linear_mlx_mxfp8_w8a16_reference",
    "linear_mlx_nvfp4_w4a16_bf16_reference",
    "linear_mlx_nvfp4_w4a16_reference",
    "linear_nf4_bf16_reference",
    "linear_nf4_reference",
    "linear_scaled_fp8_reference",
    "linear_w8a8_int32_bias_reference",
    "linear_w8a8_int32_reference",
    "max_abs_error",
    "mlx_affine_linear_w2a16",
    "mlx_affine_linear_w2a16_bf16",
    "mlx_affine_linear_w3a16",
    "mlx_affine_linear_w3a16_bf16",
    "mlx_affine_linear_w4a16",
    "mlx_affine_linear_w4a16_bf16",
    "mlx_affine_linear_w5a16",
    "mlx_affine_linear_w5a16_bf16",
    "mlx_affine_linear_w6a16",
    "mlx_affine_linear_w6a16_bf16",
    "mlx_affine_linear_w8a16",
    "mlx_affine_linear_w8a16_bf16",
    "mlx_mxfp4_linear_w4a16",
    "mlx_mxfp4_linear_w4a16_bf16",
    "mlx_mxfp8_linear_w8a16",
    "mlx_mxfp8_linear_w8a16_bf16",
    "mlx_nvfp4_linear_w4a16",
    "mlx_nvfp4_linear_w4a16_bf16",
    "parse_gguf",
    "quantization_fingerprint",
    "quantize_affine",
    "quantized_append_reference",
    "read_safetensors",
    "sdpa_gqa_quant_kv_reference",
    "switch_linear_mlx_reference",
    "unpack_mlx_uint32_weight",
]
