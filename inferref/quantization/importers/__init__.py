"""Read-only, numpy-only offline quantization importers.

Each importer parses one pinned checkpoint layout and returns a canonical
``QuantizationSpec`` plus unpacked logical codes and owned parameter arrays.
Unknown profiles, layouts, bit widths, shapes, non-representable blocks and
out-of-range values fail closed with ``QuantizationError``. No Torch,
checkpoint library or model download is used, and inputs are never mutated.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Any

import numpy as np

from inferref.quantization.spec import (
    AFFINE_SCHEMES,
    MLX_AFFINE_SCHEMES,
    MLX_MICROSCALING_SCHEMES,
    QuantizationError,
    QuantizationSpec,
)

if TYPE_CHECKING:
    from inferref.quantization.importers.awq import import_awq
    from inferref.quantization.importers.gguf import (
        GGUFModel,
        GGUFTensorInfo,
        import_gguf,
        parse_gguf,
    )
    from inferref.quantization.importers.gptq import import_gptq
    from inferref.quantization.importers.mlx import (
        import_mlx_affine_linear_testcase,
        import_mlx_affine_weight,
        import_mlx_microscaling_linear_testcase,
        import_mlx_microscaling_weight,
        read_safetensors,
        unpack_mlx_uint32_weight,
    )
    from inferref.quantization.importers.torchao import import_torchao

_PACKED_STATE_KEYS = frozenset(
    {"qweight", "qzeros", "scales", "bits", "group_size", "desc_act"}
)


@dataclass(frozen=True)
class ImportedQuantization:
    """Canonical descriptor, unpacked logical codes, and unquantized parameters.

    ``codes`` is a logical numpy array with ``spec.logical_shape`` and the
    carrier dtype implied by ``spec.storage_dtype`` (int8 for ``int8``,
    ``int4`` and ``int2``; uint8 for ``uint4``, ``uint2``, ``uint8`` and
    ``float8_e4m3fn``). ``parameters`` maps every descriptor dependency ID to
    an owned array: integer/float32 for non-MLX schemes; MLX affine
    scale/bias preserve their native float32/float16/bfloat16 (uint16 carrier)
    wire dtype; MLX microscaling scales are owned uint8 raw bytes (E8M0 or FP8
    E4M3) and an optional nvfp4 ``global_scale`` is an owned float32 shape-()
    scalar.
    """

    spec: QuantizationSpec
    codes: np.ndarray
    parameters: Mapping[int, np.ndarray]


def _finalize(
    spec: QuantizationSpec,
    codes: np.ndarray,
    parameters: Mapping[int, np.ndarray],
) -> ImportedQuantization:
    """Validate and copy one importer result without aliasing its inputs."""
    if not isinstance(spec, QuantizationSpec):
        raise QuantizationError("importer result requires a validated QuantizationSpec")
    carrier = (
        np.dtype("int8")
        if spec.storage_dtype in ("int8", "int4", "int2")
        else np.dtype("uint8")
    )
    if (
        not isinstance(codes, np.ndarray)
        or codes.dtype != carrier
        or codes.shape != spec.logical_shape
    ):
        raise QuantizationError("logical codes must match the descriptor dtype and shape")
    low, high = spec.code_range
    if codes.size and (np.any(codes < low) or np.any(codes > high)):
        raise QuantizationError("logical codes outside the storage code range")
    if spec.scheme == "mlx-mxfp8/v1" and np.any((codes & 0x7F) == 0x7F):
        raise QuantizationError("FP8 E4M3 weight codes must not encode NaN")
    if not isinstance(parameters, Mapping) or set(parameters) != set(spec.dependencies):
        raise QuantizationError("parameter IDs must match the descriptor dependencies")
    copied: dict[int, np.ndarray] = {}
    is_mlx = spec.scheme in MLX_AFFINE_SCHEMES
    is_microscaling = spec.scheme in MLX_MICROSCALING_SCHEMES
    for value_id in spec.dependencies:
        array = parameters[value_id]
        if not isinstance(array, np.ndarray):
            raise QuantizationError("parameters must be numpy arrays")
        if is_microscaling:
            if value_id == spec.scale_value_id:
                if array.dtype != np.dtype("uint8") or array.shape != spec.parameter_shape:
                    raise QuantizationError(
                        "MLX microscaling scale must have dtype uint8 and shape "
                        f"{spec.parameter_shape}"
                    )
                if spec.scheme == "mlx-nvfp4/v1":
                    if np.any((array & 0x7F) == 0x7F):
                        raise QuantizationError(
                            "FP8 E4M3 scale bytes must not encode NaN"
                        )
                elif np.any(array == 0xFF):
                    raise QuantizationError(
                        "E8M0 scale byte 0xFF (NaN) is not allowed"
                    )
            elif value_id == spec.global_scale_value_id:
                if array.dtype != np.dtype("float32") or array.shape != ():
                    raise QuantizationError(
                        "MLX microscaling global scale must have dtype float32 "
                        "and shape ()"
                    )
                if not np.all(np.isfinite(array)):
                    raise QuantizationError("global scale must be finite")
            else:  # pragma: no cover - dependencies only reference known roles
                raise QuantizationError("unknown parameter dependency")
            copied[value_id] = np.array(array, copy=True, order="C")
            continue
        allowed_dtypes: tuple[np.dtype, ...] = (np.dtype("float32"),)
        if value_id == spec.scale_value_id:
            label, shape = "scale", spec.parameter_shape
            if is_mlx:
                allowed_dtypes = (
                    np.dtype("float32"),
                    np.dtype("float16"),
                    np.dtype("uint16"),
                )
        elif (
            value_id == spec.bias_value_id
            and is_mlx
        ):
            label, shape = "bias", spec.parameter_shape
            allowed_dtypes = (
                np.dtype("float32"),
                np.dtype("float16"),
                np.dtype("uint16"),
            )
        elif value_id == spec.zero_point_value_id:
            label = "zero point"
            dtype, shape = np.dtype(spec.zero_point_dtype), spec.parameter_shape
            allowed_dtypes = (dtype,)
        elif value_id == spec.codebook_value_id:
            length = spec.codebook_length
            if length is None:
                raise QuantizationError("codebook scheme requires a fixed codebook length")
            label, dtype, shape = "codebook", np.dtype("float32"), (length,)
            allowed_dtypes = (dtype,)
        else:  # pragma: no cover - dependencies only reference known roles
            raise QuantizationError("unknown parameter dependency")
        if array.dtype not in allowed_dtypes or array.shape != shape:
            expected = allowed_dtypes[0].name if len(allowed_dtypes) == 1 else "/".join(
                item.name for item in allowed_dtypes
            )
            raise QuantizationError(
                f"{label} must have dtype {expected} and shape {shape}"
            )
        if is_mlx and label in ("scale", "bias"):
            if array.dtype == np.dtype("uint16"):
                from inferref.tensor.dtype_numpy import bfloat16_bytes_to_float32

                finite_values = bfloat16_bytes_to_float32(array)
            elif array.dtype == np.dtype("float16"):
                finite_values = array.astype(np.float32)
            else:
                finite_values = np.asarray(array, dtype=np.float32)
            if not np.all(np.isfinite(finite_values)):
                raise QuantizationError(f"{label} must be finite")
        elif not np.all(np.isfinite(array)):
            raise QuantizationError(f"{label} must be finite")
        if (
            value_id == spec.scale_value_id
            and spec.scheme in AFFINE_SCHEMES
            and not np.all(array > 0)
        ):
            raise QuantizationError("affine scale must be strictly positive")
        if value_id == spec.zero_point_value_id and (
            np.any(array < low) or np.any(array > high)
        ):
            raise QuantizationError("zero point outside the storage code range")
        copied[value_id] = np.array(array, copy=True, order="C")
    return ImportedQuantization(
        spec=spec,
        codes=np.array(codes, copy=True, order="C"),
        parameters=copied,
    )


def _packed_affine_state(
    state: Mapping[str, Any], layout: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Validate exact AWQ/GPTQ keys, bits, desc_act and packed array dtypes."""
    if not isinstance(state, Mapping):
        raise QuantizationError(f"{layout} state must be a mapping")
    if set(state) != _PACKED_STATE_KEYS:
        raise QuantizationError(
            f"{layout} state keys must be exactly {sorted(_PACKED_STATE_KEYS)}"
        )
    if type(state["bits"]) is not int or state["bits"] != 4:
        raise QuantizationError(f"{layout} requires bits == 4")
    if state["desc_act"] is not False:
        raise QuantizationError(f"{layout} requires desc_act is False")
    group_size = state["group_size"]
    if type(group_size) is not int or group_size <= 0:
        raise QuantizationError(f"{layout} group_size must be a positive integer")
    qweight = state["qweight"]
    qzeros = state["qzeros"]
    scales = state["scales"]
    for name, value in (("qweight", qweight), ("qzeros", qzeros)):
        if not isinstance(value, np.ndarray) or value.dtype != np.dtype("int32"):
            raise QuantizationError(f"{layout} {name} must be an int32 numpy array")
    if not isinstance(scales, np.ndarray) or scales.dtype not in (
        np.dtype("float16"),
        np.dtype("float32"),
        np.dtype("uint16"),
    ):
        raise QuantizationError(
            f"{layout} scales must be a float16, bfloat16 (uint16 carrier) or float32 numpy array"
        )
    return qweight, qzeros, scales, group_size


def _scales_to_float32(scales: np.ndarray) -> np.ndarray:
    """Return owned float32 scales, decoding uint16 bfloat16 carriers."""

    if scales.dtype == np.dtype("uint16"):
        from inferref.tensor.dtype_numpy import bfloat16_bytes_to_float32

        decoded = bfloat16_bytes_to_float32(scales)
        return np.array(decoded, dtype=np.float32, copy=True)
    return np.array(scales, dtype=np.float32, copy=True)


def _unpack_int32_nibbles(words: np.ndarray) -> np.ndarray:
    """Unpack each int32 word into eight low-to-high uint8 nibbles."""
    bits = words.astype(np.uint32)
    shifts = np.arange(8, dtype=np.uint32) * np.uint32(4)
    return ((bits[..., None] >> shifts) & np.uint32(0x0F)).astype(np.uint8)


_EXPORTS = {
    "GGUFModel": "gguf",
    "GGUFTensorInfo": "gguf",
    "import_awq": "awq",
    "import_gguf": "gguf",
    "import_gptq": "gptq",
    "import_mlx_affine_linear_testcase": "mlx",
    "import_mlx_affine_weight": "mlx",
    "import_mlx_microscaling_linear_testcase": "mlx",
    "import_mlx_microscaling_weight": "mlx",
    "import_torchao": "torchao",
    "parse_gguf": "gguf",
    "read_safetensors": "mlx",
    "unpack_mlx_uint32_weight": "mlx",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module_name}"), name)
    globals()[name] = value
    return value


__all__ = [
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
]
