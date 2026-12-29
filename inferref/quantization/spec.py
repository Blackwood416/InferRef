"""Strict, framework-independent descriptors for explicit quantization.

This is a semantic contract, not an ignorable Trace IR extension. Artifact
embedding requires trace 1.0 or testcase 0.4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from inferref.errors import InferRefError

FORMAT = "inferref-quantization"
FORMAT_VERSION = "1.0"
SCHEME = "affine-int8/v1"
AFFINE_SCHEMES = {"affine-int8/v1": "int8", "affine-int4/v1": "int4", "affine-uint4/v1": "uint4"}
#: MLX affine ``q * scale + bias`` schemes and their unsigned storage dtypes.
MLX_AFFINE_SCHEMES = {
    "mlx-affine-uint2/v1": "uint2",
    "mlx-affine-uint3/v1": "uint8",
    "mlx-affine-uint4/v1": "uint4",
    "mlx-affine-uint5/v1": "uint8",
    "mlx-affine-uint6/v1": "uint8",
    "mlx-affine-uint8/v1": "uint8",
}
#: MLX affine bit widths; ``storage_dtype`` is uint8 for non-power-of-two widths.
MLX_AFFINE_BITS = {
    "mlx-affine-uint2/v1": 2,
    "mlx-affine-uint3/v1": 3,
    "mlx-affine-uint4/v1": 4,
    "mlx-affine-uint5/v1": 5,
    "mlx-affine-uint6/v1": 6,
    "mlx-affine-uint8/v1": 8,
}
#: MLX microscaling schemes and their weight storage dtypes.
MLX_MICROSCALING_SCHEMES: dict[str, str] = {
    "mlx-mxfp4/v1": "uint4",
    "mlx-mxfp8/v1": "float8_e4m3fn",
    "mlx-nvfp4/v1": "uint4",
}
#: Fixed per-group sizes for MLX microscaling schemes.
MLX_MICROSCALING_GROUP_SIZE: dict[str, int] = {
    "mlx-mxfp4/v1": 32,
    "mlx-mxfp8/v1": 32,
    "mlx-nvfp4/v1": 16,
}
#: Scale parameter wire dtypes for MLX microscaling schemes.
MLX_MICROSCALING_SCALE_DTYPES: dict[str, str] = {
    "mlx-mxfp4/v1": "uint8",
    "mlx-mxfp8/v1": "uint8",
    "mlx-nvfp4/v1": "float8_e4m3fn",
}
FP8_SCHEMES = {
    "scaled-fp8-e4m3fn/v1": "float8_e4m3fn",
    "scaled-fp8-e5m2/v1": "float8_e5m2",
}
#: Generalized LUT codebook schemes and their fixed codebook lengths.
LUT_SCHEMES = {"lut-q2/v1": "uint2", "lut-q4/v1": "uint4"}
LUT_CODEBOOK_LENGTHS = {"lut-q2/v1": 4, "lut-q4/v1": 16}
_MAX_I64 = (1 << 63) - 1


def _is_codebook_scheme(scheme: Any) -> bool:
    return isinstance(scheme, str) and (scheme == "nf4/v1" or scheme in LUT_SCHEMES)


class QuantizationError(InferRefError, ValueError):
    """Invalid or unsupported quantization metadata or numerical input."""


def reject_embedded_quantization(record: dict[str, Any]) -> None:
    """Reject critical metadata in legacy artifacts or untyped unknown fields.

    Existing formats must never silently lower an explicit quantized tensor
    into a plain integer tensor. Namespaced third-party extensions are separate.
    """
    if "quantization" in record:
        raise QuantizationError(
            "embedded quantization metadata requires a typed descriptor and "
            "trace format_version 1.0 or testcase format_version 0.4"
        )


def _integer(value: Any, name: str, *, minimum: int = 0) -> None:
    if type(value) is not int or not minimum <= value <= _MAX_I64:
        raise QuantizationError(f"{name} must be an integer in [{minimum}, {_MAX_I64}]")


@dataclass(frozen=True, kw_only=True)
class QuantizationSpec:
    """Affine INT8/INT4/UINT4, MLX affine, NF4, LUT, or scaled FP8 descriptors.

    ``zero_point_value_id=None`` explicitly means a symmetric zero point of 0.
    IDs are immutable tensor value IDs, not filenames or runtime addresses.
    Per-group parameters have the logical shape with ``axis`` replaced by
    ceil(axis length / group_size); the final group may be shorter. MLX affine
    schemes instead use an explicit float ``bias_value_id`` and require exact
    divisibility by ``group_size``. NF4 and LUT schemes use flattened row-major
    blocks and a separately referenced codebook instead of affine zero points.
    All schemes dequantize in float32.
    """

    logical_shape: tuple[int, ...]
    scale_value_id: int
    zero_point_value_id: int | None = None
    bias_value_id: int | None = None
    granularity: str = "per_tensor"
    axis: int | None = None
    group_size: int | None = None
    scheme: str = SCHEME
    storage_dtype: str = "int8"
    compute_dtype: str = "float32"
    rounding: str = "nearest_even"
    saturation: str = "clamp"
    codebook_value_id: int | None = None
    codebook: str | None = None
    block_shape: tuple[int, int] | None = None
    global_scale_value_id: int | None = None

    def __post_init__(self) -> None:
        nf4 = self.scheme == "nf4/v1"
        fp8 = isinstance(self.scheme, str) and self.scheme in FP8_SCHEMES
        lut = isinstance(self.scheme, str) and self.scheme in LUT_SCHEMES
        mlx_affine = isinstance(self.scheme, str) and self.scheme in MLX_AFFINE_SCHEMES
        mlx_microscaling = (
            isinstance(self.scheme, str) and self.scheme in MLX_MICROSCALING_SCHEMES
        )
        if not isinstance(self.scheme, str) or (
            self.scheme not in AFFINE_SCHEMES
            and not nf4
            and not fp8
            and not lut
            and not mlx_affine
            and not mlx_microscaling
        ):
            raise QuantizationError(f"unsupported scheme: {self.scheme!r}")
        if self.global_scale_value_id is not None and self.scheme != "mlx-nvfp4/v1":
            raise QuantizationError(
                "global_scale_value_id is only supported for mlx-nvfp4/v1"
            )
        if not mlx_affine and self.bias_value_id is not None:
            raise QuantizationError("bias_value_id is only supported for MLX affine schemes")
        expected_storage = (
            MLX_MICROSCALING_SCHEMES[self.scheme]
            if mlx_microscaling
            else MLX_AFFINE_SCHEMES[self.scheme]
            if mlx_affine
            else "uint4"
            if nf4
            else LUT_SCHEMES[self.scheme]
            if lut
            else FP8_SCHEMES[self.scheme]
            if fp8
            else AFFINE_SCHEMES[self.scheme]
        )
        if self.storage_dtype != expected_storage:
            raise QuantizationError(f"unsupported storage_dtype {self.storage_dtype!r} for {self.scheme}")
        codebook_scheme = nf4 or lut
        for name, supported in (
            ("compute_dtype", "float32"), ("rounding", "none" if codebook_scheme else "nearest_even"),
            ("saturation", "none" if codebook_scheme else "clamp"),
        ):
            if fp8 and name in ("rounding", "saturation"):
                continue
            if getattr(self, name) != supported:
                raise QuantizationError(f"unsupported {name}: {getattr(self, name)!r}")
        if fp8:
            if self.rounding not in ("nearest_even", "none"):
                raise QuantizationError(f"unsupported rounding: {self.rounding!r}")
            if self.saturation not in ("clamp", "none"):
                raise QuantizationError(f"unsupported saturation: {self.saturation!r}")
            if (self.rounding, self.saturation) not in (
                ("nearest_even", "clamp"),
                ("none", "none"),
            ):
                raise QuantizationError(
                    "unsupported FP8 rounding/saturation combination: "
                    f"{self.rounding!r}/{self.saturation!r}"
                )
        if not isinstance(self.logical_shape, tuple):
            raise QuantizationError("logical_shape must be an immutable tuple")
        for dim in self.logical_shape:
            _integer(dim, "logical_shape dimension")
        _integer(self.scale_value_id, "scale_value_id")
        if self.block_shape is not None:
            if not fp8 or self.granularity != "per_block":
                raise QuantizationError("block_shape requires scaled FP8 per_block")
            if not isinstance(self.block_shape, tuple) or len(self.block_shape) != 2:
                raise QuantizationError("block_shape must be a tuple of two positive integers")
            for dim in self.block_shape:
                _integer(dim, "block_shape dimension", minimum=1)
        if mlx_affine:
            if self.granularity != "per_group":
                raise QuantizationError("MLX affine quantization requires per_group granularity")
            _integer(self.axis, "axis")
            assert self.axis is not None
            if self.axis >= len(self.logical_shape):
                raise QuantizationError("axis must be less than the logical rank")
            _integer(self.group_size, "group_size", minimum=1)
            assert self.group_size is not None
            if self.group_size not in (32, 64, 128):
                raise QuantizationError("MLX affine group_size must be 32, 64, or 128")
            if self.zero_point_value_id is not None:
                raise QuantizationError("MLX affine quantization requires a null zero point")
            if self.codebook_value_id is not None or self.codebook is not None:
                raise QuantizationError("MLX affine quantization cannot declare a codebook")
            _integer(self.bias_value_id, "bias_value_id")
            if self.bias_value_id == self.scale_value_id:
                raise QuantizationError("scale and bias must have distinct value IDs")
            axis_length = self.logical_shape[self.axis]
            if axis_length < 1:
                raise QuantizationError("MLX affine logical_shape[axis] must be >= 1")
            if axis_length % self.group_size != 0:
                raise QuantizationError(
                    "MLX affine logical_shape[axis] must be divisible by group_size"
                )
            return
        if mlx_microscaling:
            if self.granularity != "per_group":
                raise QuantizationError(
                    "MLX microscaling quantization requires per_group granularity"
                )
            _integer(self.axis, "axis")
            assert self.axis is not None
            if self.axis >= len(self.logical_shape):
                raise QuantizationError("axis must be less than the logical rank")
            expected_group_size = MLX_MICROSCALING_GROUP_SIZE[self.scheme]
            _integer(self.group_size, "group_size", minimum=1)
            if self.group_size != expected_group_size:
                raise QuantizationError(
                    f"MLX microscaling {self.scheme} requires group_size "
                    f"{expected_group_size}"
                )
            if self.zero_point_value_id is not None:
                raise QuantizationError(
                    "MLX microscaling quantization requires a null zero point"
                )
            if self.codebook_value_id is not None or self.codebook is not None:
                raise QuantizationError(
                    "MLX microscaling quantization cannot declare a codebook"
                )
            axis_length = self.logical_shape[self.axis]
            if axis_length < 1:
                raise QuantizationError(
                    "MLX microscaling logical_shape[axis] must be >= 1"
                )
            if axis_length % expected_group_size != 0:
                raise QuantizationError(
                    "MLX microscaling logical_shape[axis] must be divisible by group_size"
                )
            if self.global_scale_value_id is not None:
                _integer(self.global_scale_value_id, "global_scale_value_id")
                if self.global_scale_value_id == self.scale_value_id:
                    raise QuantizationError(
                        "scale and global_scale must have distinct value IDs"
                    )
            return
        if nf4:
            _integer(self.codebook_value_id, "codebook_value_id")
            if self.codebook_value_id == self.scale_value_id or self.codebook != "bitsandbytes-nf4/v1":
                raise QuantizationError("NF4 requires a distinct codebook ID and bitsandbytes-nf4/v1 identity")
            if self.zero_point_value_id is not None or self.axis is not None or self.granularity != "per_block":
                raise QuantizationError("NF4 requires per_block granularity, null axis and null zero point")
            _integer(self.group_size, "group_size", minimum=1)
            return
        if lut:
            _integer(self.codebook_value_id, "codebook_value_id")
            if self.codebook_value_id == self.scale_value_id:
                raise QuantizationError("LUT quantization requires distinct scale and codebook IDs")
            if not isinstance(self.codebook, str) or not self.codebook.strip():
                raise QuantizationError("LUT quantization requires a non-empty codebook identity")
            if self.zero_point_value_id is not None:
                raise QuantizationError("LUT quantization requires a null zero point")
            if self.granularity not in ("per_block", "per_group"):
                raise QuantizationError(f"unsupported granularity: {self.granularity!r}")
            if self.axis is not None:
                raise QuantizationError("LUT quantization requires axis=null")
            _integer(self.group_size, "group_size", minimum=1)
            return
        if fp8:
            if self.zero_point_value_id is not None:
                raise QuantizationError("scaled FP8 requires a null zero point")
            if self.codebook_value_id is not None or self.codebook is not None:
                raise QuantizationError("scaled FP8 cannot declare a codebook")
            for dim in self.logical_shape:
                _integer(dim, "scaled FP8 logical_shape dimension", minimum=1)
            if self.granularity not in ("per_tensor", "per_axis", "per_group", "per_block"):
                raise QuantizationError(f"unsupported granularity: {self.granularity!r}")
            if self.granularity in ("per_tensor", "per_block"):
                if self.axis is not None or self.group_size is not None:
                    raise QuantizationError(f"{self.granularity} requires axis=null and group_size=null")
                if self.granularity == "per_block":
                    if len(self.logical_shape) != 2:
                        raise QuantizationError("scaled FP8 per_block requires rank 2")
                    if self.block_shape is None:
                        object.__setattr__(self, "block_shape", (1, self.logical_shape[1]))
            else:
                _integer(self.axis, "axis")
                assert self.axis is not None
                if self.axis >= len(self.logical_shape):
                    raise QuantizationError("axis must be less than the logical rank")
                if self.granularity == "per_axis":
                    if self.group_size is not None:
                        raise QuantizationError("per_axis requires group_size=null")
                else:
                    _integer(self.group_size, "group_size", minimum=1)
            return
        if self.codebook_value_id is not None or self.codebook is not None:
            raise QuantizationError("affine quantization cannot declare a codebook")
        if self.zero_point_value_id is not None:
            _integer(self.zero_point_value_id, "zero_point_value_id")
            if self.zero_point_value_id == self.scale_value_id:
                raise QuantizationError("scale and zero point must have distinct value IDs")
        if self.granularity not in ("per_tensor", "per_axis", "per_group"):
            raise QuantizationError(f"unsupported granularity: {self.granularity!r}")
        if self.granularity == "per_tensor":
            if self.axis is not None or self.group_size is not None:
                raise QuantizationError("per_tensor requires axis=null and group_size=null")
        else:
            _integer(self.axis, "axis")
            assert self.axis is not None
            if self.axis >= len(self.logical_shape):
                raise QuantizationError("axis must be less than the logical rank")
            if self.granularity == "per_axis" and self.group_size is not None:
                raise QuantizationError("per_axis requires group_size=null")
            if self.granularity == "per_group":
                _integer(self.group_size, "group_size", minimum=1)

    @property
    def code_range(self) -> tuple[int, int]:
        if self.scheme in MLX_AFFINE_SCHEMES:
            return (0, (1 << MLX_AFFINE_BITS[self.scheme]) - 1)
        if self.scheme in MLX_MICROSCALING_SCHEMES:
            return (0, 15) if self.storage_dtype == "uint4" else (0, 255)
        return {"int8": (-128, 127), "int4": (-8, 7), "uint4": (0, 15),
                "uint8": (0, 255), "int2": (-2, 1), "uint2": (0, 3),
                "float8_e4m3fn": (0, 255), "float8_e5m2": (0, 255)}[self.storage_dtype]

    @property
    def zero_point_dtype(self) -> str:
        return "uint8" if self.storage_dtype in ("uint4", "uint2") else "int8"

    @property
    def codebook_length(self) -> int | None:
        if self.scheme == "nf4/v1":
            return 16
        return LUT_CODEBOOK_LENGTHS.get(self.scheme)

    @property
    def parameter_shape(self) -> tuple[int, ...]:
        """Exact required shape of both scale and (when present) zero point."""
        if _is_codebook_scheme(self.scheme):
            numel = 1
            for dim in self.logical_shape:
                numel *= dim
            assert self.group_size is not None
            return ((numel + self.group_size - 1) // self.group_size,)
        if self.scheme in FP8_SCHEMES and self.granularity == "per_block":
            assert self.block_shape is not None
            return tuple((dim + block - 1) // block
                         for dim, block in zip(self.logical_shape, self.block_shape, strict=True))
        if self.scheme in MLX_AFFINE_SCHEMES or self.scheme in MLX_MICROSCALING_SCHEMES:
            assert self.axis is not None and self.group_size is not None
            shape = list(self.logical_shape)
            shape[self.axis] = shape[self.axis] // self.group_size
            return tuple(shape)
        if self.granularity == "per_tensor":
            return ()
        assert self.axis is not None
        if self.granularity == "per_axis":
            return (self.logical_shape[self.axis],)
        assert self.group_size is not None
        shape = list(self.logical_shape)
        shape[self.axis] = (shape[self.axis] + self.group_size - 1) // self.group_size
        return tuple(shape)

    @property
    def dependencies(self) -> tuple[int, ...]:
        if self.scheme in MLX_MICROSCALING_SCHEMES:
            if self.global_scale_value_id is None:
                return (self.scale_value_id,)
            return (self.scale_value_id, self.global_scale_value_id)
        if self.scheme in MLX_AFFINE_SCHEMES:
            assert self.bias_value_id is not None
            return (self.scale_value_id, self.bias_value_id)
        if self.codebook_value_id is not None:
            return (self.scale_value_id, self.codebook_value_id)
        if self.zero_point_value_id is None:
            return (self.scale_value_id,)
        return (self.scale_value_id, self.zero_point_value_id)

    def to_dict(self) -> dict[str, Any]:
        """Canonical descriptor; optional block_shape is omitted when null."""
        return {
            **({"block_shape": list(self.block_shape)} if self.block_shape is not None else {}),
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
            "scheme": self.scheme,
            "storage_dtype": self.storage_dtype,
            "logical_shape": list(self.logical_shape),
            "scale_value_id": self.scale_value_id,
            "zero_point_value_id": self.zero_point_value_id,
            **({"global_scale_value_id": self.global_scale_value_id} if self.global_scale_value_id is not None else {}),
            **({"bias_value_id": self.bias_value_id} if self.bias_value_id is not None else {}),
            "granularity": self.granularity,
            "axis": self.axis,
            "group_size": self.group_size,
            "compute_dtype": self.compute_dtype,
            "rounding": self.rounding,
            "saturation": self.saturation,
            **({"codebook_value_id": self.codebook_value_id, "codebook": self.codebook} if _is_codebook_scheme(self.scheme) else {}),
        }

    @classmethod
    def from_dict(cls, data: Any) -> QuantizationSpec:
        """Reject missing/unknown fields and unknown versions, without guessing."""
        if not isinstance(data, dict):
            raise QuantizationError("quantization descriptor must be an object")
        expected = {
            "format", "format_version", "scheme", "storage_dtype", "logical_shape",
            "scale_value_id", "zero_point_value_id", "granularity", "axis",
            "group_size", "compute_dtype", "rounding", "saturation",
        }
        if _is_codebook_scheme(data.get("scheme")):
            expected.update(("codebook_value_id", "codebook"))
        if isinstance(data.get("scheme"), str) and data["scheme"] in MLX_AFFINE_SCHEMES:
            expected.add("bias_value_id")
        if (
            data.get("scheme") == "mlx-nvfp4/v1"
            and "global_scale_value_id" in data
        ):
            expected.add("global_scale_value_id")
        if "block_shape" in data:
            expected.add("block_shape")
        if set(data) != expected:
            raise QuantizationError(
                f"quantization fields differ: missing={sorted(expected - set(data))}, "
                f"unknown={sorted(set(data) - expected, key=str)}"
            )
        if data["format"] != FORMAT or data["format_version"] != FORMAT_VERSION:
            raise QuantizationError("unsupported quantization format or format_version")
        if "global_scale_value_id" in data and data["global_scale_value_id"] is None:
            raise QuantizationError(
                "global_scale_value_id must be a non-negative integer when present"
            )
        if not isinstance(data["logical_shape"], list):
            raise QuantizationError("logical_shape must be a JSON array")
        fields = {k: v for k, v in data.items() if k not in ("format", "format_version")}
        fields["logical_shape"] = tuple(data["logical_shape"])
        if data.get("block_shape") is not None:
            if not isinstance(data["block_shape"], list):
                raise QuantizationError("block_shape must be a JSON array")
            fields["block_shape"] = tuple(data["block_shape"])
        return cls(**fields)
