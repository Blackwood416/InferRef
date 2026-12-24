"""Version-gated artifact metadata; no numpy or framework imports at load time."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from inferref.quantization.dependencies import (
    DependencyClosure,
    quantization_dependencies,
)
from inferref.quantization.spec import (
    AFFINE_SCHEMES,
    FP8_SCHEMES,
    LUT_SCHEMES,
    MLX_AFFINE_SCHEMES,
    MLX_MICROSCALING_SCALE_DTYPES,
    MLX_MICROSCALING_SCHEMES,
    QuantizationError,
    QuantizationSpec,
)


def feature(spec: QuantizationSpec) -> str:
    return f"quantization/{spec.scheme}/{spec.granularity}"


QUANTIZATION_FEATURES = frozenset(
    f"quantization/{scheme}/{granularity}"
    for scheme in (*AFFINE_SCHEMES, *FP8_SCHEMES)
    for granularity in ("per_tensor", "per_axis", "per_group")
) | frozenset(
    f"quantization/{scheme}/per_block" for scheme in FP8_SCHEMES
) | frozenset(
    f"quantization/{scheme}/{granularity}"
    for scheme in LUT_SCHEMES
    for granularity in ("per_block", "per_group")
) | {
    f"quantization/{scheme}" for scheme in LUT_SCHEMES
} | {
    f"quantization/{scheme}/per_group" for scheme in MLX_AFFINE_SCHEMES
} | {
    f"quantization/{scheme}/per_group" for scheme in MLX_MICROSCALING_SCHEMES
} | {
    "quantization/mlx-affine/v1",
    "quantization/mlx-microscaling/v1",
    "quantization/nf4/v1/per_block",
    "quantization/scaled-fp8/v1",
    # Contract-level capability (freeze §1): an engine that declares it can run
    # ``linear/w8a8-int32-accum/v1`` with the granularities it also declares.
    "quantization/w8a8-int32-accum/v1",
    # M1 quantized KV-cache contracts (0.13 freeze §2).
    "quantization/kv-cache/v1",
}


def needs_quantization(requirements: Any) -> bool:
    return any(str(item).startswith("quantization/") for item in requirements.get("features", ()))


def validate_comparison(manifest: dict[str, Any], effective: Any) -> None:
    if any("quantization" in output for output in manifest.get("outputs", ())) and (
        effective.comparator != "tensor/numeric/v1" or effective.per_output
    ):
        raise QuantizationError("quantized testcase outputs support only the global numeric comparator; use trace comparison for raw codes")


def validate_registry(records: list[dict[str, Any]], roots: Iterable[int] | None = None) -> DependencyClosure:
    """Check descriptors, unique IDs, dependency shapes and unquantized params."""
    specs = {
        record["id"]: QuantizationSpec.from_dict(record["quantization"])
        for record in records if "quantization" in record
    }
    ids = [record["id"] for record in records]
    closure = quantization_dependencies(ids if roots is None else roots, specs=specs, available_ids=ids)
    registry = {record["id"]: record for record in records}
    for value_id in closure.quantized_ids:
        record, spec = registry[value_id], specs[value_id]
        if record.get("dtype") != spec.storage_dtype or record.get("shape") != list(spec.logical_shape):
            raise QuantizationError(f"value {value_id}: storage dtype/shape differs from quantization descriptor")
        mlx_affine = spec.scheme in MLX_AFFINE_SCHEMES
        mlx_microscaling = spec.scheme in MLX_MICROSCALING_SCHEMES
        for parameter_id in spec.dependencies:
            parameter = registry[parameter_id]
            if mlx_microscaling:
                if parameter_id == spec.scale_value_id:
                    dtype = MLX_MICROSCALING_SCALE_DTYPES[spec.scheme]
                    shape = spec.parameter_shape
                elif parameter_id == spec.global_scale_value_id:
                    dtype = "float32"
                    shape = ()
                else:
                    raise QuantizationError(
                        f"parameter {parameter_id}: unexpected microscaling dependency"
                    )
                if parameter.get("dtype") != dtype or parameter.get("shape") != list(shape):
                    raise QuantizationError(f"parameter {parameter_id}: expected {dtype} {shape}")
                continue
            if mlx_affine:
                if parameter.get("dtype") not in ("float32", "float16", "bfloat16"):
                    raise QuantizationError(
                        f"parameter {parameter_id}: expected float32, float16 or bfloat16"
                    )
                if parameter.get("shape") != list(spec.parameter_shape):
                    raise QuantizationError(
                        f"parameter {parameter_id}: expected shape {spec.parameter_shape}"
                    )
                continue
            dtype = "float32" if parameter_id == spec.scale_value_id else spec.zero_point_dtype
            shape = spec.parameter_shape
            if parameter_id == spec.codebook_value_id:
                length = spec.codebook_length
                if length is None:
                    raise QuantizationError(f"value {value_id}: codebook scheme has no codebook length")
                dtype, shape = "float32", (length,)
            if parameter.get("dtype") != dtype or parameter.get("shape") != list(shape):
                raise QuantizationError(f"parameter {parameter_id}: expected {dtype} {shape}")
    return closure


def validate_trace_metadata(package: Any) -> DependencyClosure | None:
    from inferref.ir.version import QUANTIZED_FORMAT_VERSION, check_format_version

    check_format_version(package.manifest.format, package.manifest.format_version)
    # to_dict also prevents smuggling a core descriptor through unknown fields.
    records = [value.to_dict() for value in package.graph.values]
    if not any("quantization" in record for record in records):
        return None
    if package.manifest.format_version != QUANTIZED_FORMAT_VERSION:
        raise QuantizationError("embedded quantization requires trace format_version 1.0")
    return validate_registry(records)
