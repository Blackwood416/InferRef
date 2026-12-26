"""Version-gated artifact metadata; no numpy or framework imports at load time."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from inferref.quantization.dependencies import (
    DependencyClosure,
    project_quantization_dependencies,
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
    _integer,
    reject_embedded_quantization,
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


def _validate_quantized_value(
    value_id: int,
    value_dtype: Any,
    value_shape: tuple[Any, ...] | None,
    spec: QuantizationSpec,
    lookup_dtype_shape: Callable[[int], tuple[Any, tuple[Any, ...] | None]],
) -> None:
    if value_dtype != spec.storage_dtype or value_shape != spec.logical_shape:
        raise QuantizationError(f"value {value_id}: storage dtype/shape differs from quantization descriptor")
    mlx_affine = spec.scheme in MLX_AFFINE_SCHEMES
    mlx_microscaling = spec.scheme in MLX_MICROSCALING_SCHEMES
    for parameter_id in spec.dependencies:
        param_dtype, param_shape = lookup_dtype_shape(parameter_id)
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
            if param_dtype != dtype or param_shape != shape:
                raise QuantizationError(f"parameter {parameter_id}: expected {dtype} {shape}")
            continue
        if mlx_affine:
            if param_dtype not in ("float32", "float16", "bfloat16"):
                raise QuantizationError(
                    f"parameter {parameter_id}: expected float32, float16 or bfloat16"
                )
            if param_shape != spec.parameter_shape:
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
        if param_dtype != dtype or param_shape != shape:
            raise QuantizationError(f"parameter {parameter_id}: expected {dtype} {shape}")


@dataclass(frozen=True)
class QuantizationRegistry:
    """Immutable, pre-indexed quantization metadata for a graph's values.

    Built once in O(V) directly from ``graph.values`` without dict
    serialization. Subsequent :meth:`closure` calls run DFS over only the
    requested roots and memoize per-quantized-value dtype/shape checks.
    """

    _entries: Mapping[int, tuple[Any, tuple[Any, ...] | None]]
    _specs: Mapping[int, QuantizationSpec]
    _validated: set[int] = field(default_factory=set, init=False, repr=False, compare=False)

    @classmethod
    def from_values(cls, values: Iterable[Any]) -> QuantizationRegistry:
        """Build a validated registry in one O(V) pass over ``TensorValueRecord``s."""
        entries: dict[int, tuple[Any, tuple[Any, ...] | None]] = {}
        specs: dict[int, QuantizationSpec] = {}
        for value in values:
            reject_embedded_quantization(value.unknown)
            value_id = value.id
            _integer(value_id, "available value ID")
            if value_id in entries:
                raise QuantizationError(f"duplicate value ID {value_id}")
            if value.quantization is not None:
                if not isinstance(value.quantization, QuantizationSpec):
                    raise QuantizationError("quantization must be a typed QuantizationSpec")
                specs[value_id] = value.quantization
            shape = value.shape
            if isinstance(shape, tuple):
                shape_tuple: tuple[Any, ...] | None = shape
            elif isinstance(shape, list):
                shape_tuple = tuple(shape)
            else:
                shape_tuple = None
            entries[value_id] = (value.dtype, shape_tuple)
        return cls(
            _entries=MappingProxyType(entries),
            _specs=MappingProxyType(specs),
        )

    @property
    def has_quantization(self) -> bool:
        return bool(self._specs)

    @property
    def specs(self) -> Mapping[int, QuantizationSpec]:
        return self._specs

    def _lookup_dtype_shape(self, value_id: int) -> tuple[Any, tuple[Any, ...] | None]:
        return self._entries[value_id]

    def closure(self, roots: Iterable[int]) -> DependencyClosure:
        """Compute dependency closure for ``roots`` and validate reachable quantized values."""
        closure = project_quantization_dependencies(
            roots,
            specs=self._specs,
            available=self._entries,
        )
        validated = self._validated
        entries = self._entries
        specs = self._specs
        for value_id in closure.quantized_ids:
            if value_id in validated:
                continue
            value_dtype, value_shape = entries[value_id]
            _validate_quantized_value(
                value_id,
                value_dtype,
                value_shape,
                specs[value_id],
                self._lookup_dtype_shape,
            )
            validated.add(value_id)
        return closure


def _dict_dtype_shape(record: Mapping[str, Any]) -> tuple[Any, tuple[Any, ...] | None]:
    shape = record.get("shape")
    return record.get("dtype"), tuple(shape) if isinstance(shape, list) else None


def validate_registry(records: list[dict[str, Any]], roots: Iterable[int] | None = None) -> DependencyClosure:
    """Check descriptors, unique IDs, dependency shapes and unquantized params."""
    specs = {
        record["id"]: QuantizationSpec.from_dict(record["quantization"])
        for record in records if "quantization" in record
    }
    ids = [record["id"] for record in records]
    closure = quantization_dependencies(ids if roots is None else roots, specs=specs, available_ids=ids)
    registry = {record["id"]: record for record in records}

    def lookup(value_id: int) -> tuple[Any, tuple[Any, ...] | None]:
        return _dict_dtype_shape(registry[value_id])

    for value_id in closure.quantized_ids:
        value_dtype, value_shape = _dict_dtype_shape(registry[value_id])
        _validate_quantized_value(value_id, value_dtype, value_shape, specs[value_id], lookup)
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
