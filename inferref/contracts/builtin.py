"""Built-in executable contracts, including explicit quantized Linear profiles.

The core profiles were migrated unchanged from the old hardcoded table in
``inferref/testcase/contracts.py``: same IDs, role names, validators, issue
messages and derived requirements. 0.12 adds explicit bias, bfloat16, SwiGLU,
SDPA and W8A8 int32 accumulation profiles next to them. They are registered
through the same registry as third-party plugin contracts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from inferref.contracts.schema import ExecutableContract


def _numel(shape: Sequence[Any]) -> int:
    total = 1
    for dimension in shape:
        if not isinstance(dimension, int) or isinstance(dimension, bool):
            return 0
        total *= dimension
    return total


def _shape(value: Any) -> list[int] | None:
    if not isinstance(value, dict):
        return None
    shape = value.get("shape")
    if not isinstance(shape, list) or not all(
        isinstance(dim, int) and not isinstance(dim, bool) for dim in shape
    ):
        return None
    return shape  # type: ignore[return-value]


def _rmsnorm_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    x = _shape(inputs.get("x"))
    weight = _shape(inputs.get("weight"))
    epsilon = _shape(inputs.get("epsilon"))
    issues: list[str] = []
    if x is None:
        return ["x must be a tensor"]
    if not x or x[-1] <= 0 or _numel(x) <= 0:
        issues.append("x must be non-empty with a positive last dimension")
    elif weight is not None and _numel(weight) != x[-1]:
        issues.append("weight numel must equal x.shape[-1]")
    if epsilon is None or _numel(epsilon) != 1:
        issues.append("epsilon must contain exactly one value")
    return issues


def _rope_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    query = _shape(inputs.get("query"))
    key = _shape(inputs.get("key"))
    cos = _shape(inputs.get("cos"))
    sin = _shape(inputs.get("sin"))
    issues: list[str] = []
    if query is None:
        return ["query must be a tensor"]
    if len(query) < 2 or _numel(query) <= 0 or query[-1] <= 0 or query[-1] % 2:
        issues.append(
            "query must be non-empty with rank >= 2 and a positive even last dimension"
        )
    else:
        if key is None:
            issues.append("key must be a tensor")
        elif len(key) < 2 or _numel(key) <= 0 or key[-1] != query[-1]:
            issues.append("key last dimension must equal query")
        if cos is None or sin is None:
            issues.append("cos and sin must be tensors")
        elif len(cos) != 2 or cos != sin or cos[-1] != query[-1] or cos[0] <= 0:
            issues.append("cos/sin must have matching [sequence, rotary_dim] shapes")
        elif key is not None and (query[-2] != cos[0] or key[-2] != cos[0]):
            issues.append("query/key sequence dimensions must equal cos.shape[0]")
    return issues


def _kv_append_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    cache = _shape(inputs.get("cache"))
    update = _shape(inputs.get("update"))
    issues: list[str] = []
    if cache is None or update is None:
        return ["cache and update must be tensors"]
    if (
        len(cache) < 2
        or len(update) != len(cache)
        or _numel(cache) <= 0
        or _numel(update) <= 0
    ):
        issues.append("cache/update must be non-empty with equal rank >= 2")
        return issues
    sequence_axis = len(cache) - 2
    if any(
        cache[axis] != update[axis]
        for axis in range(len(cache))
        if axis != sequence_axis
    ):
        issues.append("non-sequence dimensions must match")
    if cache[-1] <= 0 or cache[-2] <= 0 or update[-2] <= 0:
        issues.append("sequence and width dimensions must be positive")
    return issues


def _kv_indexed_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    issues = list(_kv_append_inputs(inputs))
    index = _shape(inputs.get("index"))
    if index is None:
        issues.append("index must be a tensor")
    elif _numel(index) != 1:
        issues.append("index must contain exactly one value")
    return issues


def _rmsnorm_outputs(outputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    y = _shape(outputs.get("y"))
    if y is None or _numel(y) <= 0:
        return ["y must be a non-empty tensor"]
    return []


def _y_matches_x_relation(
    inputs: Mapping[str, dict[str, Any]], outputs: Mapping[str, dict[str, Any]]
) -> Sequence[str]:
    x = _shape(inputs.get("x"))
    y = _shape(outputs.get("y"))
    if x is None or y is None:
        return []
    issues: list[str] = []
    if y != x:
        issues.append("y.shape must equal x.shape")
    if inputs.get("x", {}).get("dtype") is not None and outputs.get("y", {}).get(
        "dtype"
    ) != inputs["x"].get("dtype"):
        issues.append("y.dtype must equal x.dtype")
    return issues


def _rope_outputs(outputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    issues: list[str] = []
    for name in ("q_embed", "k_embed"):
        shape = _shape(outputs.get(name))
        if shape is None or _numel(shape) <= 0:
            issues.append(f"{name} must be a non-empty tensor")
    return issues


def _rope_relation(
    inputs: Mapping[str, dict[str, Any]], outputs: Mapping[str, dict[str, Any]]
) -> Sequence[str]:
    query = _shape(inputs.get("query"))
    key = _shape(inputs.get("key"))
    q_embed = _shape(outputs.get("q_embed"))
    k_embed = _shape(outputs.get("k_embed"))
    issues: list[str] = []
    if query is not None and q_embed is not None and q_embed != query:
        issues.append("q_embed.shape must equal query.shape")
    if key is not None and k_embed is not None and k_embed != key:
        issues.append("k_embed.shape must equal key.shape")
    for input_name, output_name in (("query", "q_embed"), ("key", "k_embed")):
        input_dtype = inputs.get(input_name, {}).get("dtype")
        output_dtype = outputs.get(output_name, {}).get("dtype")
        if input_dtype is not None and output_dtype != input_dtype:
            issues.append(f"{output_name}.dtype must equal {input_name}.dtype")
    return issues


def _kv_outputs(outputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    cache_out = _shape(outputs.get("cache_out"))
    if cache_out is None or _numel(cache_out) <= 0:
        return ["cache_out must be a non-empty tensor"]
    return []


def _kv_dtype_issues(
    inputs: Mapping[str, dict[str, Any]], outputs: Mapping[str, dict[str, Any]]
) -> Sequence[str]:
    dtypes = [
        value.get("dtype")
        for value in (
            inputs.get("cache"),
            inputs.get("update"),
            outputs.get("cache_out"),
        )
        if isinstance(value, dict) and value.get("dtype") is not None
    ]
    if len(dtypes) == 3 and len(set(dtypes)) != 1:
        return ["cache, update, and cache_out dtypes must match"]
    return []


def _kv_append_relation(
    inputs: Mapping[str, dict[str, Any]], outputs: Mapping[str, dict[str, Any]]
) -> Sequence[str]:
    cache = _shape(inputs.get("cache"))
    update = _shape(inputs.get("update"))
    cache_out = _shape(outputs.get("cache_out"))
    if cache is None or update is None or cache_out is None:
        return []
    if len(cache_out) != len(cache):
        return ["cache_out rank must equal cache rank"]
    issues: list[str] = []
    sequence_axis = len(cache) - 2
    if any(
        cache_out[axis] != cache[axis]
        for axis in range(len(cache))
        if axis != sequence_axis
    ):
        issues.append("cache_out non-sequence dimensions must equal cache")
    if cache_out[-1] != cache[-1]:
        issues.append("cache_out width must equal cache width")
    if cache_out[sequence_axis] != cache[sequence_axis] + update[sequence_axis]:
        issues.append(
            "cache_out sequence length must equal cache + update sequence lengths"
        )
    return [*issues, *_kv_dtype_issues(inputs, outputs)]


def _kv_indexed_relation(
    inputs: Mapping[str, dict[str, Any]], outputs: Mapping[str, dict[str, Any]]
) -> Sequence[str]:
    cache = _shape(inputs.get("cache"))
    cache_out = _shape(outputs.get("cache_out"))
    if cache is None or cache_out is None:
        return []
    if cache_out != cache:
        return ["cache_out.shape must equal cache.shape for an indexed update"]
    return list(_kv_dtype_issues(inputs, outputs))


def _int8_linear_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    from inferref.quantization.spec import QuantizationError, QuantizationSpec

    x, weight = inputs.get("x", {}), inputs.get("weight", {})
    issues = []
    if x.get("dtype") != "float32" or not _shape(x) or "quantization" in x:
        issues.append("x must be an ordinary float32 tensor with rank >= 1")
    try:
        spec = QuantizationSpec.from_dict(weight.get("quantization"))
        if len(spec.logical_shape) != 2 or weight.get("dtype") != "int8":
            issues.append("weight must be affine INT8 [out_features, in_features]")
        elif _shape(x) and x["shape"][-1] != spec.logical_shape[1]:
            issues.append("x last dimension must equal weight in_features")
    except QuantizationError as exc:
        issues.append(str(exc))
    return issues


def _linear_out_features(weight: Mapping[str, Any]) -> int | None:
    """Weight out_features from a valid rank-2 descriptor; None when unusable."""

    from inferref.quantization.spec import QuantizationError, QuantizationSpec

    try:
        spec = QuantizationSpec.from_dict(weight.get("quantization"))
    except QuantizationError:
        return None
    return spec.logical_shape[0] if len(spec.logical_shape) == 2 else None


def _int8_bias_linear_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    issues = list(_int8_linear_inputs(inputs))
    bias = inputs.get("bias", {})
    if bias.get("dtype") != "float32" or "quantization" in bias:
        issues.append("bias must be an ordinary float32 tensor")
        return issues
    shape = _shape(bias)
    if shape is None or len(shape) != 1:
        issues.append("bias must have rank 1 with shape [out_features]")
        return issues
    out_features = _linear_out_features(inputs.get("weight", {}))
    if out_features is not None and shape[0] != out_features:
        issues.append("bias length must equal weight out_features")
    return issues


def _linear_output_shape_issues(
    inputs: Mapping[str, dict[str, Any]], outputs: Mapping[str, dict[str, Any]]
) -> list[str]:
    x, weight, y = inputs.get("x", {}), inputs.get("weight", {}), outputs.get("y", {})
    if _shape(x) and _shape(weight) and y.get("shape") != x["shape"][:-1] + weight["shape"][:1]:
        return ["y shape must equal x leading dimensions plus weight out_features"]
    return []


def _int8_linear_relation(inputs, outputs) -> Sequence[str]:
    y = outputs.get("y", {})
    if y.get("dtype") != "float32" or "quantization" in y:
        return ["y must be an ordinary float32 tensor"]
    return _linear_output_shape_issues(inputs, outputs)


def _affine_w4_weight_issues(
    weight: Mapping[str, Any], x_shape: list[int] | None
) -> list[str]:
    """Affine INT4/UINT4 weight checks shared by the float16 and bf16 profiles."""

    from inferref.quantization.spec import (
        LUT_SCHEMES,
        MLX_AFFINE_SCHEMES,
        MLX_MICROSCALING_SCHEMES,
        QuantizationError,
        QuantizationSpec,
    )

    try:
        spec = QuantizationSpec.from_dict(weight.get("quantization"))
        if (
            spec.scheme in MLX_AFFINE_SCHEMES
            or spec.scheme in MLX_MICROSCALING_SCHEMES
            or spec.scheme == "nf4/v1"
            or spec.scheme in LUT_SCHEMES
            or spec.storage_dtype not in {"int4", "uint4"}
            or len(spec.logical_shape) != 2
            or weight.get("dtype") != spec.storage_dtype
        ):
            return ["weight must be affine INT4/UINT4 [out_features, in_features]"]
        if x_shape and x_shape[-1] != spec.logical_shape[1]:
            return ["x last dimension must equal weight in_features"]
    except QuantizationError as exc:
        return [str(exc)]
    return []


def _nf4_weight_issues(
    weight: Mapping[str, Any], x_shape: list[int] | None
) -> list[str]:
    """NF4 weight checks shared by the float16 and bf16 profiles."""

    from inferref.quantization.spec import QuantizationError, QuantizationSpec

    try:
        spec = QuantizationSpec.from_dict(weight.get("quantization"))
        if spec.scheme != "nf4/v1" or len(spec.logical_shape) != 2 or weight.get("dtype") != "uint4":
            return ["weight must be NF4 [out_features, in_features]"]
        if x_shape and x_shape[-1] != spec.logical_shape[1]:
            return ["x last dimension must equal weight in_features"]
    except QuantizationError as exc:
        return [str(exc)]
    return []


def _lut_q2_weight_issues(
    weight: Mapping[str, Any], x_shape: list[int] | None
) -> list[str]:
    """LUT-Q2 weight checks shared by the float16 and bf16 profiles."""

    from inferref.quantization.spec import QuantizationError, QuantizationSpec

    try:
        spec = QuantizationSpec.from_dict(weight.get("quantization"))
        if spec.scheme != "lut-q2/v1" or len(spec.logical_shape) != 2 or weight.get("dtype") != "uint2":
            return ["weight must be LUT-Q2 [out_features, in_features]"]
        if _shape(weight) != list(spec.logical_shape):
            return ["weight shape must equal its quantization logical_shape"]
        if x_shape and x_shape[-1] != spec.logical_shape[1]:
            return ["x last dimension must equal weight in_features"]
    except QuantizationError as exc:
        return [str(exc)]
    return []


def _w4a16_activation_issues(
    inputs: Mapping[str, dict[str, Any]], *, dtype: str, label: str
) -> list[str]:
    x = inputs.get("x", {})
    if x.get("dtype") != dtype or not _shape(x) or "quantization" in x:
        return [f"{label} x must be ordinary {dtype} with rank >= 1"]
    return []


def _w4a16_inputs(inputs) -> Sequence[str]:
    return [
        *_w4a16_activation_issues(inputs, dtype="float16", label="W4A16"),
        *_affine_w4_weight_issues(inputs.get("weight", {}), _shape(inputs.get("x"))),
    ]


def _w4a16_bf16_inputs(inputs) -> Sequence[str]:
    return [
        *_w4a16_activation_issues(inputs, dtype="bfloat16", label="W4A16 bf16"),
        *_affine_w4_weight_issues(inputs.get("weight", {}), _shape(inputs.get("x"))),
    ]


def _w4a16_relation(inputs, outputs) -> Sequence[str]:
    y = outputs.get("y", {})
    if y.get("dtype") != "float16" or "quantization" in y:
        return ["W4A16 y must be ordinary float16"]
    return _linear_output_shape_issues(inputs, outputs)


def _w4a16_bf16_relation(inputs, outputs) -> Sequence[str]:
    y = outputs.get("y", {})
    if y.get("dtype") != "bfloat16" or "quantization" in y:
        return ["W4A16 bf16 y must be ordinary bfloat16"]
    return _linear_output_shape_issues(inputs, outputs)


def _nf4_inputs(inputs) -> Sequence[str]:
    return [
        *_w4a16_activation_issues(inputs, dtype="float16", label="NF4"),
        *_nf4_weight_issues(inputs.get("weight", {}), _shape(inputs.get("x"))),
    ]


def _nf4_bf16_inputs(inputs) -> Sequence[str]:
    return [
        *_w4a16_activation_issues(inputs, dtype="bfloat16", label="NF4 bf16"),
        *_nf4_weight_issues(inputs.get("weight", {}), _shape(inputs.get("x"))),
    ]


def _lut_q2_inputs(inputs) -> Sequence[str]:
    return [
        *_w4a16_activation_issues(inputs, dtype="float16", label="LUT-Q2"),
        *_lut_q2_weight_issues(inputs.get("weight", {}), _shape(inputs.get("x"))),
    ]


def _lut_q2_bf16_inputs(inputs) -> Sequence[str]:
    return [
        *_w4a16_activation_issues(inputs, dtype="bfloat16", label="LUT-Q2 bf16"),
        *_lut_q2_weight_issues(inputs.get("weight", {}), _shape(inputs.get("x"))),
    ]


def _lut_q2_relation(inputs, outputs) -> Sequence[str]:
    y = outputs.get("y", {})
    if y.get("dtype") != "float16" or "quantization" in y:
        return ["LUT-Q2 y must be ordinary float16"]
    return _linear_output_shape_issues(inputs, outputs)


def _lut_q2_bf16_relation(inputs, outputs) -> Sequence[str]:
    y = outputs.get("y", {})
    if y.get("dtype") != "bfloat16" or "quantization" in y:
        return ["LUT-Q2 bf16 y must be ordinary bfloat16"]
    return _linear_output_shape_issues(inputs, outputs)


def _mlx_affine_activation_issues(
    inputs: Mapping[str, dict[str, Any]], *, dtype: str, label: str
) -> list[str]:
    x = inputs.get("x", {})
    if x.get("dtype") != dtype or not _shape(x) or "quantization" in x:
        return [f"{label} x must be ordinary {dtype} with rank >= 1"]
    return []


def _mlx_affine_weight_issues(
    weight: Mapping[str, Any],
    x_shape: list[int] | None,
    *,
    scheme: str,
    storage: str,
    label: str,
) -> list[str]:
    """MLX affine weight checks shared by the float16 and bf16 profiles."""

    from inferref.quantization.spec import QuantizationError, QuantizationSpec

    try:
        spec = QuantizationSpec.from_dict(weight.get("quantization"))
        if (
            spec.scheme != scheme
            or spec.storage_dtype != storage
            or len(spec.logical_shape) != 2
            or weight.get("dtype") != storage
        ):
            return [
                f"{label} weight must use {scheme} with {storage} storage "
                "[out_features, in_features]"
            ]
        if _shape(weight) != list(spec.logical_shape):
            return ["weight shape must equal its quantization logical_shape"]
        if x_shape and x_shape[-1] != spec.logical_shape[1]:
            return ["x last dimension must equal weight in_features"]
    except QuantizationError as exc:
        return [str(exc)]
    return []


def _mlx_affine_inputs(
    inputs: Mapping[str, dict[str, Any]],
    *,
    dtype: str,
    scheme: str,
    storage: str,
    label: str,
) -> Sequence[str]:
    return [
        *_mlx_affine_activation_issues(inputs, dtype=dtype, label=label),
        *_mlx_affine_weight_issues(
            inputs.get("weight", {}),
            _shape(inputs.get("x")),
            scheme=scheme,
            storage=storage,
            label=label,
        ),
    ]


def _mlx_affine_relation(
    inputs: Mapping[str, dict[str, Any]],
    outputs: Mapping[str, dict[str, Any]],
    *,
    dtype: str,
    label: str,
) -> Sequence[str]:
    y = outputs.get("y", {})
    if y.get("dtype") != dtype or "quantization" in y:
        return [f"{label} y must be ordinary {dtype}"]
    x_shape = _shape(inputs.get("x"))
    out_features = _linear_out_features(inputs.get("weight", {}))
    if (
        x_shape
        and out_features is not None
        and y.get("shape") != x_shape[:-1] + [out_features]
    ):
        return [
            f"{label} y shape must equal x leading dimensions plus "
            "weight out_features"
        ]
    return []


def _mlx_w2a16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="float16",
        scheme="mlx-affine-uint2/v1",
        storage="uint2",
        label="MLX affine W2A16",
    )


def _mlx_w2a16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="float16", label="MLX affine W2A16"
    )


def _mlx_w2a16_bf16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="bfloat16",
        scheme="mlx-affine-uint2/v1",
        storage="uint2",
        label="MLX affine W2A16 bf16",
    )


def _mlx_w2a16_bf16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="bfloat16", label="MLX affine W2A16 bf16"
    )


def _mlx_w3a16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="float16",
        scheme="mlx-affine-uint3/v1",
        storage="uint8",
        label="MLX affine W3A16",
    )


def _mlx_w3a16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="float16", label="MLX affine W3A16"
    )


def _mlx_w3a16_bf16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="bfloat16",
        scheme="mlx-affine-uint3/v1",
        storage="uint8",
        label="MLX affine W3A16 bf16",
    )


def _mlx_w3a16_bf16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="bfloat16", label="MLX affine W3A16 bf16"
    )


def _mlx_w4a16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="float16",
        scheme="mlx-affine-uint4/v1",
        storage="uint4",
        label="MLX affine W4A16",
    )


def _mlx_w4a16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="float16", label="MLX affine W4A16"
    )


def _mlx_w4a16_bf16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="bfloat16",
        scheme="mlx-affine-uint4/v1",
        storage="uint4",
        label="MLX affine W4A16 bf16",
    )


def _mlx_w4a16_bf16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="bfloat16", label="MLX affine W4A16 bf16"
    )


def _mlx_w5a16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="float16",
        scheme="mlx-affine-uint5/v1",
        storage="uint8",
        label="MLX affine W5A16",
    )


def _mlx_w5a16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="float16", label="MLX affine W5A16"
    )


def _mlx_w5a16_bf16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="bfloat16",
        scheme="mlx-affine-uint5/v1",
        storage="uint8",
        label="MLX affine W5A16 bf16",
    )


def _mlx_w5a16_bf16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="bfloat16", label="MLX affine W5A16 bf16"
    )


def _mlx_w6a16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="float16",
        scheme="mlx-affine-uint6/v1",
        storage="uint8",
        label="MLX affine W6A16",
    )


def _mlx_w6a16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="float16", label="MLX affine W6A16"
    )


def _mlx_w6a16_bf16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="bfloat16",
        scheme="mlx-affine-uint6/v1",
        storage="uint8",
        label="MLX affine W6A16 bf16",
    )


def _mlx_w6a16_bf16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="bfloat16", label="MLX affine W6A16 bf16"
    )


def _mlx_w8a16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="float16",
        scheme="mlx-affine-uint8/v1",
        storage="uint8",
        label="MLX affine W8A16",
    )


def _mlx_w8a16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="float16", label="MLX affine W8A16"
    )


def _mlx_w8a16_bf16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="bfloat16",
        scheme="mlx-affine-uint8/v1",
        storage="uint8",
        label="MLX affine W8A16 bf16",
    )


def _mlx_w8a16_bf16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="bfloat16", label="MLX affine W8A16 bf16"
    )


def _mlx_mxfp4_w4a16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="float16",
        scheme="mlx-mxfp4/v1",
        storage="uint4",
        label="MLX mxfp4 W4A16",
    )


def _mlx_mxfp4_w4a16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="float16", label="MLX mxfp4 W4A16"
    )


def _mlx_mxfp4_w4a16_bf16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="bfloat16",
        scheme="mlx-mxfp4/v1",
        storage="uint4",
        label="MLX mxfp4 W4A16 bf16",
    )


def _mlx_mxfp4_w4a16_bf16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="bfloat16", label="MLX mxfp4 W4A16 bf16"
    )


def _mlx_mxfp8_w8a16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="float16",
        scheme="mlx-mxfp8/v1",
        storage="float8_e4m3fn",
        label="MLX mxfp8 W8A16",
    )


def _mlx_mxfp8_w8a16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="float16", label="MLX mxfp8 W8A16"
    )


def _mlx_mxfp8_w8a16_bf16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="bfloat16",
        scheme="mlx-mxfp8/v1",
        storage="float8_e4m3fn",
        label="MLX mxfp8 W8A16 bf16",
    )


def _mlx_mxfp8_w8a16_bf16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="bfloat16", label="MLX mxfp8 W8A16 bf16"
    )


def _mlx_nvfp4_w4a16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="float16",
        scheme="mlx-nvfp4/v1",
        storage="uint4",
        label="MLX nvfp4 W4A16",
    )


def _mlx_nvfp4_w4a16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="float16", label="MLX nvfp4 W4A16"
    )


def _mlx_nvfp4_w4a16_bf16_inputs(inputs) -> Sequence[str]:
    return _mlx_affine_inputs(
        inputs,
        dtype="bfloat16",
        scheme="mlx-nvfp4/v1",
        storage="uint4",
        label="MLX nvfp4 W4A16 bf16",
    )


def _mlx_nvfp4_w4a16_bf16_relation(inputs, outputs) -> Sequence[str]:
    return _mlx_affine_relation(
        inputs, outputs, dtype="bfloat16", label="MLX nvfp4 W4A16 bf16"
    )


# -- 0.15 M3 MoE QuantizedSwitchLinear contracts ---------------------------

_MOE_SWITCH_LINEAR_FEATURE = "moe/mlx-switch-linear/v1"
_MOE_SWITCH_LINEAR_INDEX_DTYPES = ("int32", "uint32", "int64")


def _broadcast_shapes_python(
    left: Sequence[int], right: Sequence[int]
) -> list[int] | None:
    """NumPy broadcasting result of two shapes, or None when incompatible."""
    result: list[int] = []
    for offset in range(1, max(len(left), len(right)) + 1):
        left_dim = left[-offset] if offset <= len(left) else 1
        right_dim = right[-offset] if offset <= len(right) else 1
        if left_dim == right_dim:
            result.append(left_dim)
        elif left_dim == 1:
            result.append(right_dim)
        elif right_dim == 1:
            result.append(left_dim)
        else:
            return None
    result.reverse()
    return result


def _moe_switch_linear_inputs(
    inputs: Mapping[str, dict[str, Any]],
    *,
    dtype: str,
    scheme: str,
    storage: str,
    label: str,
) -> Sequence[str]:
    from inferref.quantization.spec import QuantizationError, QuantizationSpec

    issues: list[str] = []
    x = inputs.get("x")
    x_shape = _shape(x) if isinstance(x, dict) else None
    if (
        not isinstance(x, dict)
        or x.get("dtype") != dtype
        or "quantization" in x
        or x_shape is None
        or len(x_shape) < 2
    ):
        issues.append(f"{label} x must be ordinary {dtype} with rank >= 2")
        if x_shape is not None and len(x_shape) < 2:
            x_shape = None
    indices = inputs.get("indices")
    indices_shape = _shape(indices) if isinstance(indices, dict) else None
    if not isinstance(indices, dict):
        issues.append("indices must be a tensor")
    else:
        if "quantization" in indices:
            issues.append(
                "indices must be an ordinary integer tensor without quantization"
            )
        if indices.get("dtype") not in _MOE_SWITCH_LINEAR_INDEX_DTYPES:
            issues.append("indices dtype must be int32, uint32, or int64")
    if indices_shape is None:
        issues.append("indices must be a tensor with a valid shape")
    elif x_shape is not None and _broadcast_shapes_python(
        x_shape[:-1], indices_shape
    ) is None:
        issues.append(
            "indices shape must be broadcast-compatible with x leading dimensions"
        )
    weight = inputs.get("weight")
    if not isinstance(weight, dict):
        issues.append("weight must be a tensor")
        return issues
    try:
        spec = QuantizationSpec.from_dict(weight.get("quantization"))
    except QuantizationError as exc:
        issues.append(str(exc))
        return issues
    if (
        spec.scheme != scheme
        or spec.storage_dtype != storage
        or len(spec.logical_shape) != 3
        or spec.granularity != "per_group"
        or spec.axis != 2
        or weight.get("dtype") != storage
    ):
        issues.append(
            f"{label} weight must use {scheme} with {storage} storage, "
            "per_group axis 2 and 3D logical_shape [experts, out_features, "
            "in_features]"
        )
        return issues
    if _shape(weight) != list(spec.logical_shape):
        issues.append("weight shape must equal its quantization logical_shape")
    if x_shape is not None and x_shape[-1] != spec.logical_shape[2]:
        issues.append("x last dimension must equal weight in_features")
    return issues


def _moe_switch_linear_relation(
    inputs: Mapping[str, dict[str, Any]],
    outputs: Mapping[str, dict[str, Any]],
    *,
    dtype: str,
    label: str,
) -> Sequence[str]:
    from inferref.quantization.spec import QuantizationError, QuantizationSpec

    y = outputs.get("y")
    if not isinstance(y, dict) or y.get("dtype") != dtype or "quantization" in y:
        return [f"{label} y must be ordinary {dtype}"]
    y_shape = _shape(y)
    if y_shape is None:
        return [f"{label} y must be a tensor with a valid shape"]
    x = inputs.get("x")
    indices = inputs.get("indices")
    weight = inputs.get("weight")
    x_shape = _shape(x) if isinstance(x, dict) else None
    indices_shape = _shape(indices) if isinstance(indices, dict) else None
    if (
        x_shape is None
        or len(x_shape) < 2
        or indices_shape is None
        or not isinstance(weight, dict)
    ):
        return []
    try:
        spec = QuantizationSpec.from_dict(weight.get("quantization"))
    except QuantizationError:
        return []
    if len(spec.logical_shape) != 3:
        return []
    leading = _broadcast_shapes_python(x_shape[:-1], indices_shape)
    if leading is None:
        return []
    if y_shape != [*leading, spec.logical_shape[1]]:
        return [
            f"{label} y shape must equal broadcast(x leading dimensions, "
            "indices shape) plus weight out_features"
        ]
    return []


def _moe_switch_linear_contract(
    *,
    contract_id: str,
    dtype: str,
    scheme: str,
    storage: str,
    features: tuple[str, ...],
    label: str,
    description: str,
) -> ExecutableContract:
    def validate_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
        return _moe_switch_linear_inputs(
            inputs, dtype=dtype, scheme=scheme, storage=storage, label=label
        )

    def validate_relation(
        inputs: Mapping[str, dict[str, Any]],
        outputs: Mapping[str, dict[str, Any]],
    ) -> Sequence[str]:
        return _moe_switch_linear_relation(
            inputs, outputs, dtype=dtype, label=label
        )

    return ExecutableContract(
        id=contract_id,
        inputs=("x", "indices", "weight"),
        outputs=("y",),
        validate_inputs=validate_inputs,
        validate_relation=validate_relation,
        features=features,
        description=description,
    )


def _moe_switch_linear_contracts() -> tuple[ExecutableContract, ...]:
    from inferref.quantization.spec import (
        MLX_AFFINE_SCHEMES,
        MLX_MICROSCALING_SCHEMES,
    )

    contracts: list[ExecutableContract] = []
    for bits in (2, 3, 4, 5, 6, 8):
        scheme = f"mlx-affine-uint{bits}/v1"
        storage = MLX_AFFINE_SCHEMES[scheme]
        for suffix, dtype in (("", "float16"), ("-bf16", "bfloat16")):
            dtype_label = "bf16" if suffix else "float16"
            contracts.append(
                _moe_switch_linear_contract(
                    contract_id=(
                        f"moe/mlx-switch-linear-affine-w{bits}a16{suffix}/v1"
                    ),
                    dtype=dtype,
                    scheme=scheme,
                    storage=storage,
                    features=(
                        _MOE_SWITCH_LINEAR_FEATURE,
                        "quantization/mlx-affine/v1",
                    ),
                    label=f"MoE MLX affine W{bits}A16 {dtype_label}",
                    description=(
                        f"{dtype_label} x and integer expert indices, MLX "
                        f"affine uint{bits} per-group 3D [experts, "
                        "out_features, in_features] weight, sparse "
                        "active-expert float32 dequant/matmul, "
                        f"{dtype_label} y; no bias"
                    ),
                )
            )
    for mode, weight_tag in (
        ("mxfp4", "w4a16"),
        ("mxfp8", "w8a16"),
        ("nvfp4", "w4a16"),
    ):
        scheme = f"mlx-{mode}/v1"
        storage = MLX_MICROSCALING_SCHEMES[scheme]
        for suffix, dtype in (("", "float16"), ("-bf16", "bfloat16")):
            dtype_label = "bf16" if suffix else "float16"
            contracts.append(
                _moe_switch_linear_contract(
                    contract_id=(
                        f"moe/mlx-switch-linear-{mode}-{weight_tag}{suffix}/v1"
                    ),
                    dtype=dtype,
                    scheme=scheme,
                    storage=storage,
                    features=(
                        _MOE_SWITCH_LINEAR_FEATURE,
                        "quantization/mlx-microscaling/v1",
                    ),
                    label=(
                        f"MoE MLX {mode} {weight_tag.upper()} {dtype_label}"
                    ),
                    description=(
                        f"{dtype_label} x and integer expert indices, MLX "
                        f"{mode} {storage} per-group 3D [experts, "
                        "out_features, in_features] weight, sparse "
                        "active-expert float32 dequant/matmul, "
                        f"{dtype_label} y; no bias"
                    ),
                )
            )
    return tuple(contracts)


def _w8a8_operand(
    record: Mapping[str, Any], label: str
) -> tuple[Any, list[str]]:
    """Validated ``QuantizationSpec`` for one W8A8 operand plus its issues.

    Returns ``(None, issues)`` when the operand cannot join the cross-operand
    checks. Only the descriptor is validated here (freeze §2); the scale and
    zero-point payloads belong to testcase validation.
    """

    from inferref.quantization.spec import QuantizationError, QuantizationSpec

    if record.get("dtype") != "int8":
        return None, [f"{label} must be an int8 code tensor"]
    try:
        spec = QuantizationSpec.from_dict(record.get("quantization"))
    except QuantizationError as exc:
        return None, [f"{label} quantization descriptor is invalid: {exc}"]
    if spec.scheme != "affine-int8/v1":
        return None, [f"{label} must use the affine-int8/v1 scheme, got {spec.scheme!r}"]
    if len(spec.logical_shape) != 2:
        return None, [f"{label} must be rank 2 [rows, K]"]
    issues: list[str] = []
    shape = _shape(record)
    if shape is not None and shape != list(spec.logical_shape):
        issues.append(f"{label} shape must equal its quantization logical_shape")
    # QuantizationSpec stores non-negative axes, so the frozen per-token axis
    # ``-2`` already arrives normalized to the row axis 0 for both operands.
    if spec.granularity == "per_axis" and spec.axis != 0:
        issues.append(f"{label} per_axis must use axis 0")
    elif spec.granularity == "per_group" and spec.axis != 1:
        issues.append(f"{label} per_group must use the reduction axis 1")
    return (None if issues else spec), issues


def _w8a8_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    """W8A8 freeze §2: int8 codes, rank-2 shapes, allowed axes, group sizes."""

    x_record = inputs.get("x")
    weight_record = inputs.get("weight")
    missing = [
        f"{label} must be a tensor"
        for label, record in (("x", x_record), ("weight", weight_record))
        if not isinstance(record, dict)
    ]
    if missing:
        return missing
    assert isinstance(x_record, dict) and isinstance(weight_record, dict)
    x_spec, x_issues = _w8a8_operand(x_record, "x")
    weight_spec, weight_issues = _w8a8_operand(weight_record, "weight")
    issues = [*x_issues, *weight_issues]
    if x_spec is None or weight_spec is None:
        return issues
    if x_spec.logical_shape[1] != weight_spec.logical_shape[1]:
        issues.append("x and weight must agree on the reduction size K")
    elif (
        x_spec.granularity == "per_group"
        and weight_spec.granularity == "per_group"
        and x_spec.group_size != weight_spec.group_size
    ):
        issues.append("both per_group operands must declare the same group_size")
    return issues


# This validator owns the operand dtype checks, so the registry must not repeat them.
_w8a8_inputs._inferref_dtype_checked = True  # type: ignore[attr-defined]


def _w8a8_relation(inputs, outputs) -> Sequence[str]:
    y = outputs.get("y", {})
    if y.get("dtype") != "float32" or "quantization" in y:
        return ["W8A8 y must be an ordinary float32 tensor"]
    x_shape = _shape(inputs.get("x"))
    weight_shape = _shape(inputs.get("weight"))
    if (
        x_shape is not None
        and len(x_shape) == 2
        and weight_shape is not None
        and len(weight_shape) == 2
        and _shape(y) != [x_shape[0], weight_shape[0]]
    ):
        return ["W8A8 y shape must equal [M, N]"]
    return []


def _scaled_fp8_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    from inferref.quantization.spec import (
        FP8_SCHEMES,
        QuantizationError,
        QuantizationSpec,
    )

    specs = {}
    issues = ["scaled FP8 v1 has no bias"] if "bias" in inputs else []
    for label in ("x", "weight"):
        record = inputs.get(label)
        if not isinstance(record, dict):
            issues.append(f"{label} must be a tensor")
            continue
        try:
            spec = QuantizationSpec.from_dict(record.get("quantization"))
        except QuantizationError as exc:
            issues.append(f"{label} quantization descriptor is invalid: {exc}")
            continue
        if spec.scheme not in FP8_SCHEMES or record.get("dtype") != spec.storage_dtype:
            issues.append(f"{label} must use a scaled FP8 scheme with matching storage dtype")
        elif len(spec.logical_shape) != 2:
            issues.append(f"{label} must be rank 2 [rows, K]")
        elif _shape(record) != list(spec.logical_shape):
            issues.append(f"{label} shape must equal its quantization logical_shape")
        else:
            specs[label] = spec
    if len(specs) == 2 and specs["x"].logical_shape[1] != specs["weight"].logical_shape[1]:
        issues.append("x and weight must agree on the reduction size K")
    return issues


_scaled_fp8_inputs._inferref_dtype_checked = True  # type: ignore[attr-defined]


def _scaled_fp8_relation(inputs, outputs) -> Sequence[str]:
    y = outputs.get("y", {})
    if y.get("dtype") not in ("float32", "float16", "bfloat16") or "quantization" in y:
        return ["scaled FP8 y must be ordinary float32, float16 or bfloat16"]
    return _linear_output_shape_issues(inputs, outputs)


def _w8a8_bias_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    issues = list(_w8a8_inputs(inputs))
    bias = inputs.get("bias", {})
    if not isinstance(bias, dict) or bias.get("dtype") != "float32" or "quantization" in bias:
        issues.append("bias must be an ordinary float32 tensor")
        return issues
    shape = _shape(bias)
    weight = inputs.get("weight")
    out_features = _linear_out_features(weight) if isinstance(weight, dict) else None
    if shape is None or len(shape) != 1:
        issues.append("bias must have rank 1 with shape [N]")
    elif out_features is not None and shape[0] != out_features:
        issues.append("bias length must equal weight out_features")
    return issues


_w8a8_bias_inputs._inferref_dtype_checked = True  # type: ignore[attr-defined]


def _y_output_issues(outputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    """Shared non-empty shape/dtype check for ``y`` outputs that mirror ``x``.

    Agreement with ``x`` is a boundary relation (``_y_matches_x_relation``)
    because an output-only validator cannot see the inputs.
    """
    y = outputs.get("y")
    shape = _shape(y)
    if shape is None or _numel(shape) <= 0:
        return ["y must be a non-empty tensor"]
    if not isinstance(y, dict) or not isinstance(y.get("dtype"), str) or not y["dtype"]:
        return ["y must declare a non-empty dtype"]
    return []


# This validator owns the y dtype check, so the registry must not repeat it.
_y_output_issues._inferref_dtype_checked = True  # type: ignore[attr-defined]


def _swiglu_weight_shape(
    name: str, record: Mapping[str, Any]
) -> tuple[list[int] | None, list[str]]:
    """Logical shape of one SwiGLU weight plus any descriptor issue.

    A weight may be ordinary or carry an explicit quantization descriptor; the
    descriptor's logical shape is then the weight shape. Its record dtype is a
    storage dtype, not a logical dtype, so it does not join the activation
    dtype agreement.
    """
    if "quantization" not in record:
        return _shape(record), []

    from inferref.quantization.spec import QuantizationError, QuantizationSpec

    try:
        spec = QuantizationSpec.from_dict(record.get("quantization"))
    except QuantizationError as exc:
        return None, [f"{name} has an invalid quantization descriptor: {exc}"]
    return list(spec.logical_shape), []


def _swiglu_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    x = inputs.get("x", {})
    x_shape = _shape(x)
    issues: list[str] = []
    if "quantization" in x:
        issues.append("x must be an ordinary tensor")
    if x_shape is None or not x_shape or _numel(x_shape) <= 0 or x_shape[-1] <= 0:
        issues.append("x must be non-empty with a positive last dimension")

    shapes: dict[str, list[int] | None] = {}
    quantized: set[str] = set()
    for name in ("gate_weight", "up_weight", "down_weight"):
        record = inputs.get(name, {})
        shape, descriptor_issues = _swiglu_weight_shape(name, record)
        shapes[name] = shape
        issues.extend(descriptor_issues)
        if "quantization" in record:
            quantized.add(name)
        if shape is None or len(shape) != 2 or _numel(shape) <= 0:
            issues.append(f"{name} must be a non-empty rank-2 tensor")

    gate_shape = shapes["gate_weight"]
    up_shape = shapes["up_weight"]
    down_shape = shapes["down_weight"]
    if gate_shape is not None and len(gate_shape) == 2:
        if up_shape is not None and up_shape != gate_shape:
            issues.append("gate_weight and up_weight shapes must match")
        if x_shape and x_shape[-1] != gate_shape[1]:
            issues.append("x last dimension must equal gate_weight in_features")
        if down_shape is not None and down_shape != [gate_shape[1], gate_shape[0]]:
            issues.append("down_weight shape must be [hidden_size, intermediate_size]")
    dtypes = {
        record.get("dtype")
        for name, record in (
            ("x", x),
            ("gate_weight", inputs.get("gate_weight", {})),
            ("up_weight", inputs.get("up_weight", {})),
            ("down_weight", inputs.get("down_weight", {})),
        )
        if name not in quantized and record.get("dtype") is not None
    }
    if len(dtypes) > 1:
        issues.append("x, gate_weight, up_weight, and down_weight dtypes must match")
    return issues


def _sdpa_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    query = inputs.get("query", {})
    key = inputs.get("key", {})
    value = inputs.get("value", {})
    q_shape, k_shape, v_shape = _shape(query), _shape(key), _shape(value)
    if q_shape is None or len(q_shape) != 4 or _numel(q_shape) <= 0:
        return ["query must be a non-empty rank-4 [batch, heads, seq, head_dim] tensor"]
    issues: list[str] = [
        f"{name} must be a non-empty rank-4 [batch, kv_heads, seq, head_dim] tensor"
        for name, shape in (("key", k_shape), ("value", v_shape))
        if shape is None or len(shape) != 4 or _numel(shape) <= 0
    ]
    if issues:
        return issues
    assert k_shape is not None and v_shape is not None
    if k_shape[0] != q_shape[0] or v_shape[0] != q_shape[0]:
        issues.append("query, key, and value batch dimensions must match")
    if k_shape != v_shape:
        issues.append("key and value shapes must match")
    if k_shape[3] != q_shape[3] or v_shape[3] != q_shape[3]:
        issues.append("query, key, and value head dimensions must match")
    if q_shape[1] % k_shape[1]:
        issues.append(
            "query heads must be a multiple of key/value kv_heads (MHA, GQA, or MQA)"
        )
    dtypes = {
        record.get("dtype")
        for record in (query, key, value)
        if record.get("dtype") is not None
    }
    if len(dtypes) > 1:
        issues.append("query, key, and value dtypes must match")
    return issues


def _sdpa_outputs(outputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    shape = _shape(outputs.get("attn_output"))
    if shape is None or len(shape) != 4 or _numel(shape) <= 0:
        return ["attn_output must be a non-empty rank-4 [batch, heads, seq, head_dim] tensor"]
    return []


def _sdpa_relation(
    inputs: Mapping[str, dict[str, Any]], outputs: Mapping[str, dict[str, Any]]
) -> Sequence[str]:
    query = inputs.get("query", {})
    attn_output = outputs.get("attn_output", {})
    issues: list[str] = []
    if _shape(query) and _shape(attn_output) and _shape(attn_output) != _shape(query):
        issues.append("attn_output.shape must equal query.shape")
    if query.get("dtype") is not None and attn_output.get("dtype") != query.get("dtype"):
        issues.append("attn_output.dtype must equal query.dtype")
    return issues


_KV_CACHE_SCHEMES = {
    "affine-int8/v1": "int8",
    "scaled-fp8-e4m3fn/v1": "float8_e4m3fn",
}
_KV_FLOAT_DTYPES = ("float16", "bfloat16", "float32")


def _kv_spec(record: Any) -> Any:
    from inferref.quantization.spec import QuantizationError, QuantizationSpec

    if not isinstance(record, dict):
        return None
    try:
        return QuantizationSpec.from_dict(record.get("quantization"))
    except QuantizationError:
        return None


def _kv_quantized_operand(
    record: Any, label: str
) -> tuple[Any, list[str]]:
    """Validate one quantized KV cache operand from testcase role metadata."""

    from inferref.quantization.spec import QuantizationError, QuantizationSpec

    if not isinstance(record, dict):
        return None, [f"{label} must be a tensor"]
    shape = _shape(record)
    if shape is None:
        return None, [f"{label} must be a tensor with a valid shape"]
    issues: list[str] = []
    if "quantization" not in record:
        return None, [f"{label} must declare a quantization descriptor"]
    try:
        spec = QuantizationSpec.from_dict(record.get("quantization"))
    except QuantizationError as exc:
        return None, [f"{label} has an invalid quantization descriptor: {exc}"]
    if spec.scheme not in _KV_CACHE_SCHEMES:
        issues.append(f"{label} must use affine-int8/v1 or scaled-fp8-e4m3fn/v1")
    if len(spec.logical_shape) != 4:
        issues.append(
            f"{label} must be rank 4 [batch, kv_heads, capacity, head_dim]"
        )
    if shape != list(spec.logical_shape):
        issues.append(f"{label} shape must equal its quantization logical_shape")
    dtype = record.get("dtype")
    if not isinstance(dtype, str) or not dtype:
        issues.append(f"{label} must declare a non-empty dtype")
    elif dtype != spec.storage_dtype:
        issues.append(f"{label} dtype must equal its quantization storage_dtype")
    if len(shape) == 4 and any(dim <= 0 for dim in shape):
        issues.append(
            f"{label} must have positive batch, kv_heads, capacity, and head_dim"
        )
    if spec.scheme in _KV_CACHE_SCHEMES:
        if spec.granularity == "per_axis":
            if spec.axis not in (1, 2):
                issues.append(
                    f"{label} per_axis must use axis 1 (per_head) or axis 2 (per_token)"
                )
        elif spec.granularity == "per_group":
            if spec.axis != 3 or spec.group_size is None or spec.group_size < 1:
                issues.append(
                    f"{label} per_group must use axis 3 with group_size >= 1"
                )
        elif spec.granularity != "per_tensor":
            issues.append(
                f"{label} has unsupported KV granularity {spec.granularity!r}"
            )
    return spec, issues


def _kv_descriptor_structure(spec: Any) -> tuple[Any, ...]:
    """Descriptor identity ignoring parameter value IDs (dynamic updates)."""

    return (
        spec.scheme,
        spec.storage_dtype,
        spec.compute_dtype,
        spec.rounding,
        spec.saturation,
        spec.logical_shape,
        spec.granularity,
        spec.axis,
        spec.group_size,
        spec.zero_point_value_id is not None,
        spec.codebook_value_id is not None,
        spec.codebook,
    )


def _kv_float_operand(
    record: Any, label: str, description: str
) -> tuple[list[int] | None, str | None, list[str]]:
    if not isinstance(record, dict):
        return None, None, [f"{label} must be a tensor"]
    shape = _shape(record)
    if shape is None:
        return None, None, [f"{label} must be a tensor with a valid shape"]
    issues: list[str] = []
    if "quantization" in record:
        issues.append(f"{label} must be an ordinary tensor without quantization")
    dtype = record.get("dtype")
    if not isinstance(dtype, str) or not dtype:
        issues.append(f"{label} must declare a non-empty dtype")
        dtype_value = None
    else:
        dtype_value = dtype
        if dtype not in _KV_FLOAT_DTYPES:
            issues.append(
                f"{label} dtype must be float16, bfloat16, or float32"
            )
    if len(shape) != 4:
        issues.append(f"{label} must be rank 4 {description}")
    elif any(dim <= 0 for dim in shape):
        issues.append(
            f"{label} must have positive batch, heads, sequence, and head_dim"
        )
    return shape, dtype_value, issues


def _kv_mask_issues(record: Any, target: tuple[int, ...] | None) -> list[str]:
    if not isinstance(record, dict):
        return ["attention_mask must be a tensor"]
    shape = _shape(record)
    if shape is None:
        return ["attention_mask must be a tensor with a valid shape"]
    issues: list[str] = []
    if "quantization" in record:
        issues.append("attention_mask must be an ordinary bool tensor")
    dtype = record.get("dtype")
    if not isinstance(dtype, str) or not dtype:
        issues.append("attention_mask must declare a non-empty dtype")
    elif dtype != "bool":
        issues.append("attention_mask must have dtype bool")
    if target is not None and not _broadcastable_shape(tuple(shape), target):
        issues.append(
            "attention_mask must be broadcastable to [batch, query_heads, query_seq, capacity]"
        )
    return issues


def _broadcastable_shape(shape: tuple[int, ...], target: tuple[int, ...]) -> bool:
    if len(shape) > len(target):
        return False
    offset = len(target) - len(shape)
    for index, dim in enumerate(shape):
        target_dim = target[offset + index]
        if dim != 1 and dim != target_dim:
            return False
    return True


def _kv_scale_issues(record: Any) -> list[str]:
    if not isinstance(record, dict):
        return ["scale must be a tensor"]
    shape = _shape(record)
    if shape is None:
        return ["scale must be a tensor with a valid shape"]
    issues: list[str] = []
    if _numel(shape) != 1:
        issues.append("scale must be a scalar tensor containing one value")
    if "quantization" in record:
        issues.append("scale must be an ordinary floating tensor")
    dtype = record.get("dtype")
    if not isinstance(dtype, str) or not dtype:
        issues.append("scale must declare a non-empty dtype")
    elif dtype not in (*_KV_FLOAT_DTYPES, "float64"):
        issues.append("scale dtype must be float16, bfloat16, float32, or float64")
    return issues


def _quantized_kv_append_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    required = ("cache_k_in", "cache_v_in", "new_k", "new_v", "position")
    missing = [
        f"{name} must be a tensor"
        for name in required
        if not isinstance(inputs.get(name), dict)
    ]
    if missing:
        return missing
    issues: list[str] = []
    cache_k_shape = _shape(inputs.get("cache_k_in"))
    cache_v_shape = _shape(inputs.get("cache_v_in"))
    _, cache_k_issues = _kv_quantized_operand(inputs.get("cache_k_in"), "cache_k_in")
    _, cache_v_issues = _kv_quantized_operand(inputs.get("cache_v_in"), "cache_v_in")
    issues.extend(cache_k_issues)
    issues.extend(cache_v_issues)
    if (
        cache_k_shape is not None
        and cache_v_shape is not None
        and len(cache_k_shape) == 4
        and len(cache_v_shape) == 4
        and cache_k_shape != cache_v_shape
    ):
        issues.append("cache_k_in and cache_v_in shapes must match")

    new_k_shape, new_k_dtype, new_k_issues = _kv_float_operand(
        inputs.get("new_k"), "new_k", "[batch, kv_heads, new_tokens, head_dim]"
    )
    new_v_shape, new_v_dtype, new_v_issues = _kv_float_operand(
        inputs.get("new_v"), "new_v", "[batch, kv_heads, new_tokens, head_dim]"
    )
    issues.extend(new_k_issues)
    issues.extend(new_v_issues)
    if (
        new_k_shape is not None
        and new_v_shape is not None
        and len(new_k_shape) == 4
        and len(new_v_shape) == 4
        and new_k_shape != new_v_shape
    ):
        issues.append("new_k and new_v shapes must match")
    if new_k_dtype is not None and new_v_dtype is not None and new_k_dtype != new_v_dtype:
        issues.append("new_k and new_v dtypes must match")
    if (
        cache_k_shape is not None
        and len(cache_k_shape) == 4
        and new_k_shape is not None
        and len(new_k_shape) == 4
    ):
        if (
            new_k_shape[0] != cache_k_shape[0]
            or new_k_shape[1] != cache_k_shape[1]
            or new_k_shape[3] != cache_k_shape[3]
        ):
            issues.append(
                "new_k and new_v batch, kv_heads, and head_dim must match cache"
            )
        if new_k_shape[2] > cache_k_shape[2]:
            issues.append("new_tokens must not exceed cache capacity")

    position = inputs.get("position")
    if not isinstance(position, dict):
        issues.append("position must be a tensor")
    else:
        position_shape = _shape(position)
        if position_shape is None:
            issues.append("position must be a tensor with a valid shape")
        elif _numel(position_shape) != 1:
            issues.append("position must be a scalar tensor containing one value")
        dtype = position.get("dtype")
        if not isinstance(dtype, str) or not dtype:
            issues.append("position must declare a non-empty dtype")
        elif dtype not in ("int32", "int64"):
            issues.append("position must have dtype int32 or int64")
        if "quantization" in position:
            issues.append("position must be an ordinary integer tensor")
    return issues


_quantized_kv_append_inputs._inferref_dtype_checked = True  # type: ignore[attr-defined]


def _quantized_kv_append_outputs(outputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    missing = [
        f"{name} must be a tensor"
        for name in ("cache_k_out", "cache_v_out")
        if not isinstance(outputs.get(name), dict)
    ]
    if missing:
        return missing
    issues: list[str] = []
    for label in ("cache_k_out", "cache_v_out"):
        _, operand_issues = _kv_quantized_operand(outputs.get(label), label)
        issues.extend(operand_issues)
    shape_k = _shape(outputs.get("cache_k_out"))
    shape_v = _shape(outputs.get("cache_v_out"))
    if (
        shape_k is not None
        and shape_v is not None
        and len(shape_k) == 4
        and len(shape_v) == 4
        and shape_k != shape_v
    ):
        issues.append("cache_k_out and cache_v_out shapes must match")
    return issues


_quantized_kv_append_outputs._inferref_dtype_checked = True  # type: ignore[attr-defined]


def _quantized_kv_append_relation(
    inputs: Mapping[str, dict[str, Any]], outputs: Mapping[str, dict[str, Any]]
) -> Sequence[str]:
    issues: list[str] = []
    pairs = (
        ("cache_k_in", "cache_k_out"),
        ("cache_v_in", "cache_v_out"),
    )
    for input_name, output_name in pairs:
        input_record = inputs.get(input_name)
        output_record = outputs.get(output_name)
        input_shape = _shape(input_record)
        output_shape = _shape(output_record)
        if (
            input_shape is not None
            and output_shape is not None
            and output_shape != input_shape
        ):
            issues.append(f"{output_name}.shape must equal {input_name}.shape")
        input_dtype = input_record.get("dtype") if isinstance(input_record, dict) else None
        output_dtype = output_record.get("dtype") if isinstance(output_record, dict) else None
        if input_dtype is not None and output_dtype != input_dtype:
            issues.append(f"{output_name}.dtype must equal {input_name}.dtype")
        input_spec = _kv_spec(input_record)
        output_spec = _kv_spec(output_record)
        if input_spec is not None and output_spec is not None:
            if _kv_descriptor_structure(output_spec) != _kv_descriptor_structure(input_spec):
                issues.append(
                    f"{output_name} quantization descriptor must match {input_name} except parameter value IDs"
                )
            elif not _kv_dynamic_parameters(input_spec) and (
                input_spec.scale_value_id != output_spec.scale_value_id
                or input_spec.zero_point_value_id != output_spec.zero_point_value_id
                or input_spec.codebook_value_id != output_spec.codebook_value_id
            ):
                issues.append(
                    f"{output_name} static quantization parameter IDs must match {input_name}"
                )
    return issues


def _kv_dynamic_parameters(spec: Any) -> bool:
    return spec.granularity == "per_group" or (
        spec.granularity == "per_axis" and spec.axis == 2
    )


def _sdpa_quant_kv_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    required = ("query", "cache_k", "cache_v")
    missing = [
        f"{name} must be a tensor"
        for name in required
        if not isinstance(inputs.get(name), dict)
    ]
    if missing:
        return missing
    issues: list[str] = []
    query_shape, _, query_issues = _kv_float_operand(
        inputs.get("query"),
        "query",
        "[batch, query_heads, query_seq, head_dim]",
    )
    issues.extend(query_issues)
    cache_k_shape = _shape(inputs.get("cache_k"))
    cache_v_shape = _shape(inputs.get("cache_v"))
    _, cache_k_issues = _kv_quantized_operand(inputs.get("cache_k"), "cache_k")
    _, cache_v_issues = _kv_quantized_operand(inputs.get("cache_v"), "cache_v")
    issues.extend(cache_k_issues)
    issues.extend(cache_v_issues)
    if (
        cache_k_shape is not None
        and cache_v_shape is not None
        and len(cache_k_shape) == 4
        and len(cache_v_shape) == 4
        and cache_k_shape != cache_v_shape
    ):
        issues.append("cache_k and cache_v shapes must match")
    if (
        query_shape is not None
        and len(query_shape) == 4
        and cache_k_shape is not None
        and len(cache_k_shape) == 4
    ):
        if query_shape[0] != cache_k_shape[0]:
            issues.append("query and cache batch dimensions must match")
        if query_shape[3] != cache_k_shape[3]:
            issues.append("query and cache head dimensions must match")
        if cache_k_shape[1] > 0 and query_shape[1] % cache_k_shape[1]:
            issues.append(
                "query heads must be a multiple of cache kv_heads (MHA, GQA, or MQA)"
            )
    if "attention_mask" in inputs:
        target = None
        if (
            query_shape is not None
            and len(query_shape) == 4
            and cache_k_shape is not None
            and len(cache_k_shape) == 4
        ):
            target = (
                query_shape[0],
                query_shape[1],
                query_shape[2],
                cache_k_shape[2],
            )
        issues.extend(_kv_mask_issues(inputs.get("attention_mask"), target))
    if "scale" in inputs:
        issues.extend(_kv_scale_issues(inputs.get("scale")))
    return issues


_sdpa_quant_kv_inputs._inferref_dtype_checked = True  # type: ignore[attr-defined]


def _sdpa_quant_kv_outputs(outputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    record = outputs.get("attn_output")
    if not isinstance(record, dict):
        return ["attn_output must be a tensor"]
    shape = _shape(record)
    if shape is None:
        return ["attn_output must be a tensor with a valid shape"]
    issues: list[str] = []
    if len(shape) != 4 or any(dim <= 0 for dim in shape):
        issues.append(
            "attn_output must be a non-empty rank-4 [batch, heads, seq, head_dim] tensor"
        )
    if "quantization" in record:
        issues.append("attn_output must be an ordinary tensor without quantization")
    dtype = record.get("dtype")
    if not isinstance(dtype, str) or not dtype:
        issues.append("attn_output must declare a non-empty dtype")
    elif dtype not in _KV_FLOAT_DTYPES:
        issues.append("attn_output dtype must be float16, bfloat16, or float32")
    return issues


_sdpa_quant_kv_outputs._inferref_dtype_checked = True  # type: ignore[attr-defined]


def _sdpa_quant_kv_relation(
    inputs: Mapping[str, dict[str, Any]], outputs: Mapping[str, dict[str, Any]]
) -> Sequence[str]:
    query = inputs.get("query")
    attn_output = outputs.get("attn_output")
    issues: list[str] = []
    query_shape = _shape(query)
    output_shape = _shape(attn_output)
    if query_shape and output_shape and output_shape != query_shape:
        issues.append("attn_output.shape must equal query.shape")
    query_dtype = query.get("dtype") if isinstance(query, dict) else None
    output_dtype = attn_output.get("dtype") if isinstance(attn_output, dict) else None
    if query_dtype is not None and output_dtype != query_dtype:
        issues.append("attn_output.dtype must equal query.dtype")
    return issues


# -- 0.13 M4 MoE and Gated DeltaNet contracts ------------------------------

_M4_FLOAT_DTYPES = ("float32", "float16", "bfloat16")


def _m4_float_dtype(
    record: Mapping[str, Any], label: str, issues: list[str]
) -> str | None:
    """Check an ordinary floating contract role and return its dtype."""

    if "quantization" in record:
        issues.append(f"{label} must be an ordinary tensor without quantization")
    dtype = record.get("dtype")
    if not isinstance(dtype, str) or not dtype:
        issues.append(f"{label} must declare a non-empty dtype")
        return None
    if dtype not in _M4_FLOAT_DTYPES:
        issues.append(f"{label} dtype must be float32, float16, or bfloat16")
        return None
    return dtype


def _m4_positive_rank(
    shape: list[int] | None,
    label: str,
    rank: int,
    description: str,
    issues: list[str],
) -> bool:
    """Validate rank and positivity; return whether the shape is usable."""

    if shape is None:
        issues.append(f"{label} must be a tensor with a valid shape")
        return False
    if len(shape) != rank:
        issues.append(f"{label} must be rank {rank} {description}")
        return False
    if any(dimension <= 0 for dimension in shape):
        issues.append(f"{label} must have positive {description.strip('[]')} dimensions")
        return False
    return True


def _moe_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    required = (
        "hidden_states",
        "router_logits",
        "top_k",
        "norm_topk_prob",
        "expert_outputs",
    )
    missing = [
        f"{name} must be a tensor"
        for name in required
        if not isinstance(inputs.get(name), dict)
    ]
    if missing:
        return missing

    hidden = inputs["hidden_states"]
    logits = inputs["router_logits"]
    top_k = inputs["top_k"]
    norm = inputs["norm_topk_prob"]
    experts = inputs["expert_outputs"]
    issues: list[str] = []

    hidden_shape = _shape(hidden)
    logits_shape = _shape(logits)
    expert_shape = _shape(experts)
    top_k_shape = _shape(top_k)
    norm_shape = _shape(norm)

    hidden_dtype = _m4_float_dtype(hidden, "hidden_states", issues)
    logits_dtype = _m4_float_dtype(logits, "router_logits", issues)
    expert_dtype = _m4_float_dtype(experts, "expert_outputs", issues)

    hidden_ok = _m4_positive_rank(
        hidden_shape, "hidden_states", 2, "[T, H]", issues
    )
    logits_ok = _m4_positive_rank(
        logits_shape, "router_logits", 2, "[T, E]", issues
    )
    if (
        hidden_ok
        and logits_ok
        and hidden_shape is not None
        and logits_shape is not None
        and hidden_shape[0] != logits_shape[0]
    ):
        issues.append(
            "router_logits token dimension must equal hidden_states token dimension"
        )
    if (
        hidden_dtype is not None
        and logits_dtype is not None
        and hidden_dtype != logits_dtype
    ):
        issues.append("router_logits.dtype must equal hidden_states.dtype")

    if top_k_shape is None:
        issues.append("top_k must be a tensor with a valid shape")
    elif top_k_shape not in ([], [1]):
        issues.append("top_k must be a scalar tensor with shape [] or [1]")
    if "quantization" in top_k:
        issues.append("top_k must be an ordinary tensor without quantization")
    top_k_dtype = top_k.get("dtype")
    if not isinstance(top_k_dtype, str) or not top_k_dtype:
        issues.append("top_k must declare a non-empty dtype")
    elif top_k_dtype != "int32":
        issues.append("top_k must have dtype int32")
    top_k_value: int | None = None
    if "value" in top_k:
        raw_value = top_k["value"]
        if isinstance(raw_value, bool) or not isinstance(raw_value, int):
            issues.append("top_k value must be an integer")
        else:
            top_k_value = raw_value
    experts_count = logits_shape[1] if logits_ok and logits_shape is not None else None
    if (
        top_k_value is not None
        and experts_count is not None
        and not (1 <= top_k_value <= experts_count)
    ):
        issues.append(
            f"top_k value must be in [1, E] where E={experts_count}"
        )

    if norm_shape is None:
        issues.append("norm_topk_prob must be a tensor with a valid shape")
    elif norm_shape not in ([], [1]):
        issues.append(
            "norm_topk_prob must be a scalar tensor with shape [] or [1]"
        )
    if "quantization" in norm:
        issues.append(
            "norm_topk_prob must be an ordinary tensor without quantization"
        )
    norm_dtype = norm.get("dtype")
    if not isinstance(norm_dtype, str) or not norm_dtype:
        issues.append("norm_topk_prob must declare a non-empty dtype")
    elif norm_dtype != "bool":
        issues.append("norm_topk_prob must have dtype bool")
    if "value" in norm:
        raw_value = norm["value"]
        if not isinstance(raw_value, bool) and not (
            isinstance(raw_value, int) and raw_value in (0, 1)
        ):
            issues.append("norm_topk_prob value must be a boolean")

    expert_ok = _m4_positive_rank(
        expert_shape, "expert_outputs", 3, "[T, K, H]", issues
    )
    if expert_ok and expert_shape is not None:
        if hidden_ok and hidden_shape is not None:
            if expert_shape[0] != hidden_shape[0]:
                issues.append(
                    "expert_outputs token dimension must equal hidden_states token dimension"
                )
            if expert_shape[2] != hidden_shape[1]:
                issues.append(
                    "expert_outputs hidden dimension must equal hidden_states hidden dimension"
                )
        if experts_count is not None and expert_shape[1] > experts_count:
            issues.append(
                "expert_outputs.shape[1] must be in [1, E] where "
                f"E={experts_count} (top_k={expert_shape[1]})"
            )
        if top_k_value is not None and expert_shape[1] != top_k_value:
            issues.append("expert_outputs.shape[1] must equal top_k")
    if (
        hidden_dtype is not None
        and expert_dtype is not None
        and hidden_dtype != expert_dtype
    ):
        issues.append("expert_outputs.dtype must equal hidden_states.dtype")
    return issues


_moe_inputs._inferref_dtype_checked = True  # type: ignore[attr-defined]


def _moe_outputs(outputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    required = ("output", "topk_indices", "topk_weights")
    missing = [
        f"{name} must be a tensor"
        for name in required
        if not isinstance(outputs.get(name), dict)
    ]
    if missing:
        return missing

    output = outputs["output"]
    indices = outputs["topk_indices"]
    weights = outputs["topk_weights"]
    issues: list[str] = []

    _m4_float_dtype(output, "output", issues)
    output_shape = _shape(output)
    if output_shape is None:
        issues.append("output must be a tensor with a valid shape")
    elif len(output_shape) != 2:
        issues.append("output must be rank 2 [T, H]")
    elif any(dimension <= 0 for dimension in output_shape):
        issues.append("output must have positive T and H dimensions")

    if "quantization" in indices:
        issues.append("topk_indices must be an ordinary tensor without quantization")
    indices_dtype = indices.get("dtype")
    if not isinstance(indices_dtype, str) or not indices_dtype:
        issues.append("topk_indices must declare a non-empty dtype")
    elif indices_dtype not in ("int32", "int64"):
        issues.append("topk_indices dtype must be int32 or int64")
    indices_shape = _shape(indices)
    if indices_shape is None:
        issues.append("topk_indices must be a tensor with a valid shape")
    elif len(indices_shape) != 2:
        issues.append("topk_indices must be rank 2 [T, K]")
    elif any(dimension <= 0 for dimension in indices_shape):
        issues.append("topk_indices must have positive T and K dimensions")

    if "quantization" in weights:
        issues.append("topk_weights must be an ordinary tensor without quantization")
    weights_dtype = weights.get("dtype")
    if not isinstance(weights_dtype, str) or not weights_dtype:
        issues.append("topk_weights must declare a non-empty dtype")
    elif weights_dtype != "float32":
        issues.append("topk_weights must have dtype float32")
    weights_shape = _shape(weights)
    if weights_shape is None:
        issues.append("topk_weights must be a tensor with a valid shape")
    elif len(weights_shape) != 2:
        issues.append("topk_weights must be rank 2 [T, K]")
    elif any(dimension <= 0 for dimension in weights_shape):
        issues.append("topk_weights must have positive T and K dimensions")

    if (
        indices_shape is not None
        and weights_shape is not None
        and len(indices_shape) == 2
        and len(weights_shape) == 2
        and indices_shape != weights_shape
    ):
        issues.append("topk_indices and topk_weights shapes must match")
    return issues


_moe_outputs._inferref_dtype_checked = True  # type: ignore[attr-defined]


def _moe_relation(
    inputs: Mapping[str, dict[str, Any]], outputs: Mapping[str, dict[str, Any]]
) -> Sequence[str]:
    hidden = inputs.get("hidden_states", {})
    experts = inputs.get("expert_outputs", {})
    output = outputs.get("output", {})
    indices = outputs.get("topk_indices", {})
    weights = outputs.get("topk_weights", {})
    hidden_shape = _shape(hidden)
    expert_shape = _shape(experts)
    output_shape = _shape(output)
    issues: list[str] = []
    if (
        hidden_shape is not None
        and len(hidden_shape) == 2
        and output_shape is not None
        and len(output_shape) == 2
        and output_shape != hidden_shape
    ):
        issues.append("output.shape must equal hidden_states.shape")
    if (
        hidden.get("dtype") is not None
        and output.get("dtype") != hidden.get("dtype")
    ):
        issues.append("output.dtype must equal hidden_states.dtype")
    if (
        hidden_shape is not None
        and len(hidden_shape) == 2
        and expert_shape is not None
        and len(expert_shape) == 3
    ):
        expected = [hidden_shape[0], expert_shape[1]]
        indices_shape = _shape(indices)
        if (
            indices_shape is not None
            and len(indices_shape) == 2
            and indices_shape != expected
        ):
            issues.append("topk_indices.shape must equal [T, K]")
        weights_shape = _shape(weights)
        if (
            weights_shape is not None
            and len(weights_shape) == 2
            and weights_shape != expected
        ):
            issues.append("topk_weights.shape must equal [T, K]")
    return issues


def _gdn_inputs(inputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    required = ("q", "k", "v", "decay", "beta", "state_in")
    missing = [
        f"{name} must be a tensor"
        for name in required
        if not isinstance(inputs.get(name), dict)
    ]
    if missing:
        return missing

    issues: list[str] = []
    dtypes: dict[str, str | None] = {}
    for name in required:
        dtypes[name] = _m4_float_dtype(inputs[name], name, issues)
    declared = {dtype for dtype in dtypes.values() if dtype is not None}
    if len(declared) > 1:
        issues.append(
            "q, k, v, decay, beta, and state_in dtypes must match"
        )

    q_shape = _shape(inputs["q"])
    k_shape = _shape(inputs["k"])
    v_shape = _shape(inputs["v"])
    decay_shape = _shape(inputs["decay"])
    beta_shape = _shape(inputs["beta"])
    state_shape = _shape(inputs["state_in"])

    q_ok = _m4_positive_rank(q_shape, "q", 3, "[B, H, Dk]", issues)
    k_ok = _m4_positive_rank(k_shape, "k", 3, "[B, H, Dk]", issues)
    v_ok = _m4_positive_rank(v_shape, "v", 3, "[B, H, Dv]", issues)
    decay_ok = _m4_positive_rank(
        decay_shape, "decay", 2, "[B, H]", issues
    )
    beta_ok = _m4_positive_rank(beta_shape, "beta", 2, "[B, H]", issues)
    state_ok = _m4_positive_rank(
        state_shape, "state_in", 4, "[B, H, Dk, Dv]", issues
    )

    if q_ok and q_shape is not None:
        if k_ok and k_shape != q_shape:
            issues.append("k must share q's [B, H, Dk] shape")
        if v_ok and v_shape is not None and v_shape[:2] != q_shape[:2]:
            issues.append("v batch and head dimensions must match q")
        if decay_ok and decay_shape != q_shape[:2]:
            issues.append("decay must have shape [B, H] matching q")
        if beta_ok and beta_shape != q_shape[:2]:
            issues.append("beta must have shape [B, H] matching q")
        if state_ok and state_shape is not None:
            if state_shape[:3] != q_shape:
                issues.append(
                    "state_in must share q's [B, H, Dk] dimensions"
                )
            if v_ok and v_shape is not None and state_shape[3] != v_shape[2]:
                issues.append("state_in Dv dimension must equal v Dv")
    return issues


_gdn_inputs._inferref_dtype_checked = True  # type: ignore[attr-defined]


def _gdn_outputs(outputs: Mapping[str, dict[str, Any]]) -> Sequence[str]:
    required = ("output", "state_out")
    missing = [
        f"{name} must be a tensor"
        for name in required
        if not isinstance(outputs.get(name), dict)
    ]
    if missing:
        return missing

    issues: list[str] = []
    _m4_float_dtype(outputs["output"], "output", issues)
    _m4_float_dtype(outputs["state_out"], "state_out", issues)
    output_shape = _shape(outputs["output"])
    if output_shape is None:
        issues.append("output must be a tensor with a valid shape")
    elif len(output_shape) != 3:
        issues.append("output must be rank 3 [B, H, Dv]")
    elif any(dimension <= 0 for dimension in output_shape):
        issues.append("output must have positive B, H, and Dv dimensions")
    state_shape = _shape(outputs["state_out"])
    if state_shape is None:
        issues.append("state_out must be a tensor with a valid shape")
    elif len(state_shape) != 4:
        issues.append("state_out must be rank 4 [B, H, Dk, Dv]")
    elif any(dimension <= 0 for dimension in state_shape):
        issues.append("state_out must have positive B, H, Dk, and Dv dimensions")
    return issues


_gdn_outputs._inferref_dtype_checked = True  # type: ignore[attr-defined]


def _gdn_relation(
    inputs: Mapping[str, dict[str, Any]], outputs: Mapping[str, dict[str, Any]]
) -> Sequence[str]:
    q = inputs.get("q", {})
    v = inputs.get("v", {})
    output = outputs.get("output", {})
    state_out = outputs.get("state_out", {})
    q_shape = _shape(q)
    v_shape = _shape(v)
    output_shape = _shape(output)
    state_out_shape = _shape(state_out)
    issues: list[str] = []
    if q.get("dtype") is not None and output.get("dtype") != q.get("dtype"):
        issues.append("output.dtype must equal q.dtype")
    if (
        q.get("dtype") is not None
        and state_out.get("dtype") != q.get("dtype")
    ):
        issues.append("state_out.dtype must equal q.dtype")
    if (
        q_shape is not None
        and len(q_shape) == 3
        and v_shape is not None
        and len(v_shape) == 3
    ):
        expected_output = [q_shape[0], q_shape[1], v_shape[2]]
        if (
            output_shape is not None
            and len(output_shape) == 3
            and output_shape != expected_output
        ):
            issues.append("output.shape must equal [B, H, Dv]")
        expected_state = [q_shape[0], q_shape[1], q_shape[2], v_shape[2]]
        if (
            state_out_shape is not None
            and len(state_out_shape) == 4
            and state_out_shape != expected_state
        ):
            issues.append("state_out.shape must equal [B, H, Dk, Dv]")
    return issues


def _build_builtin_contracts() -> tuple[ExecutableContract, ...]:
    return tuple(
        sorted(
            (
                ExecutableContract(
                    id="linear/affine-int8/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_int8_linear_inputs, validate_relation=_int8_linear_relation,
                    description="Float32 x @ dequantized INT8 weight.T; no bias or integer accumulation",
                ),
                ExecutableContract(
                    id="linear/affine-int8-bias/v1", inputs=("x", "weight", "bias"), outputs=("y",),
                    validate_inputs=_int8_bias_linear_inputs, validate_relation=_int8_linear_relation,
                    description="Float32 x @ dequantized INT8 weight.T + float32 bias; no integer accumulation",
                ),
                ExecutableContract(
                    id="linear/affine-w4a16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_w4a16_inputs, validate_relation=_w4a16_relation,
                    description="Float16 x, affine INT4/UINT4 weight, float32 dequant/matmul, float16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/affine-w4a16-bf16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_w4a16_bf16_inputs, validate_relation=_w4a16_bf16_relation,
                    description="Bfloat16 x, affine INT4/UINT4 weight, float32 dequant/matmul, one nearest-even bfloat16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/nf4-w4a16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_nf4_inputs, validate_relation=_w4a16_relation,
                    description="Float16 x, explicit NF4 codebook/block scales, float32 dequant/matmul, float16 y",
                ),
                ExecutableContract(
                    id="linear/nf4-w4a16-bf16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_nf4_bf16_inputs, validate_relation=_w4a16_bf16_relation,
                    description="Bfloat16 x, explicit NF4 codebook/block scales, float32 dequant/matmul, one nearest-even bfloat16 y",
                ),
                ExecutableContract(
                    id="linear/lut-q2-w2a16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_lut_q2_inputs, validate_relation=_lut_q2_relation,
                    features=("quantization/lut-q2/v1",),
                    description="Float16 x, LUT-Q2 codebook/block scales, float32 dequant/matmul, float16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/lut-q2-w2a16-bf16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_lut_q2_bf16_inputs, validate_relation=_lut_q2_bf16_relation,
                    features=("quantization/lut-q2/v1",),
                    description="Bfloat16 x, LUT-Q2 codebook/block scales, float32 dequant/matmul, one nearest-even bfloat16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-affine-w2a16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_w2a16_inputs, validate_relation=_mlx_w2a16_relation,
                    features=("quantization/mlx-affine/v1",),
                    description="Float16 x, MLX affine uint2 per-group scale/bias, float32 dequant/matmul, float16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-affine-w2a16-bf16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_w2a16_bf16_inputs, validate_relation=_mlx_w2a16_bf16_relation,
                    features=("quantization/mlx-affine/v1",),
                    description="Bfloat16 x, MLX affine uint2 per-group scale/bias, float32 dequant/matmul, one nearest-even bfloat16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-affine-w3a16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_w3a16_inputs, validate_relation=_mlx_w3a16_relation,
                    features=("quantization/mlx-affine/v1",),
                    description="Float16 x, MLX affine uint3 per-group scale/bias, float32 dequant/matmul, float16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-affine-w3a16-bf16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_w3a16_bf16_inputs, validate_relation=_mlx_w3a16_bf16_relation,
                    features=("quantization/mlx-affine/v1",),
                    description="Bfloat16 x, MLX affine uint3 per-group scale/bias, float32 dequant/matmul, one nearest-even bfloat16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-affine-w4a16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_w4a16_inputs, validate_relation=_mlx_w4a16_relation,
                    features=("quantization/mlx-affine/v1",),
                    description="Float16 x, MLX affine uint4 per-group scale/bias, float32 dequant/matmul, float16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-affine-w4a16-bf16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_w4a16_bf16_inputs, validate_relation=_mlx_w4a16_bf16_relation,
                    features=("quantization/mlx-affine/v1",),
                    description="Bfloat16 x, MLX affine uint4 per-group scale/bias, float32 dequant/matmul, one nearest-even bfloat16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-affine-w5a16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_w5a16_inputs, validate_relation=_mlx_w5a16_relation,
                    features=("quantization/mlx-affine/v1",),
                    description="Float16 x, MLX affine uint5 per-group scale/bias, float32 dequant/matmul, float16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-affine-w5a16-bf16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_w5a16_bf16_inputs, validate_relation=_mlx_w5a16_bf16_relation,
                    features=("quantization/mlx-affine/v1",),
                    description="Bfloat16 x, MLX affine uint5 per-group scale/bias, float32 dequant/matmul, one nearest-even bfloat16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-affine-w6a16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_w6a16_inputs, validate_relation=_mlx_w6a16_relation,
                    features=("quantization/mlx-affine/v1",),
                    description="Float16 x, MLX affine uint6 per-group scale/bias, float32 dequant/matmul, float16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-affine-w6a16-bf16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_w6a16_bf16_inputs, validate_relation=_mlx_w6a16_bf16_relation,
                    features=("quantization/mlx-affine/v1",),
                    description="Bfloat16 x, MLX affine uint6 per-group scale/bias, float32 dequant/matmul, one nearest-even bfloat16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-affine-w8a16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_w8a16_inputs, validate_relation=_mlx_w8a16_relation,
                    features=("quantization/mlx-affine/v1",),
                    description="Float16 x, MLX affine uint8 per-group scale/bias, float32 dequant/matmul, float16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-affine-w8a16-bf16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_w8a16_bf16_inputs, validate_relation=_mlx_w8a16_bf16_relation,
                    features=("quantization/mlx-affine/v1",),
                    description="Bfloat16 x, MLX affine uint8 per-group scale/bias, float32 dequant/matmul, one nearest-even bfloat16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-mxfp4-w4a16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_mxfp4_w4a16_inputs, validate_relation=_mlx_mxfp4_w4a16_relation,
                    features=("quantization/mlx-microscaling/v1",),
                    description="Float16 x, MLX mxfp4 uint4 per-group E8M0 scales, float32 dequant/matmul, float16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-mxfp4-w4a16-bf16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_mxfp4_w4a16_bf16_inputs, validate_relation=_mlx_mxfp4_w4a16_bf16_relation,
                    features=("quantization/mlx-microscaling/v1",),
                    description="Bfloat16 x, MLX mxfp4 uint4 per-group E8M0 scales, float32 dequant/matmul, one nearest-even bfloat16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-mxfp8-w8a16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_mxfp8_w8a16_inputs, validate_relation=_mlx_mxfp8_w8a16_relation,
                    features=("quantization/mlx-microscaling/v1",),
                    description="Float16 x, MLX mxfp8 float8_e4m3fn per-group E8M0 scales, float32 dequant/matmul, float16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-mxfp8-w8a16-bf16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_mxfp8_w8a16_bf16_inputs, validate_relation=_mlx_mxfp8_w8a16_bf16_relation,
                    features=("quantization/mlx-microscaling/v1",),
                    description="Bfloat16 x, MLX mxfp8 float8_e4m3fn per-group E8M0 scales, float32 dequant/matmul, one nearest-even bfloat16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-nvfp4-w4a16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_nvfp4_w4a16_inputs, validate_relation=_mlx_nvfp4_w4a16_relation,
                    features=("quantization/mlx-microscaling/v1",),
                    description="Float16 x, MLX nvfp4 uint4 per-group FP8 E4M3 scales and optional global scale, float32 dequant/matmul, float16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/mlx-nvfp4-w4a16-bf16/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_mlx_nvfp4_w4a16_bf16_inputs, validate_relation=_mlx_nvfp4_w4a16_bf16_relation,
                    features=("quantization/mlx-microscaling/v1",),
                    description="Bfloat16 x, MLX nvfp4 uint4 per-group FP8 E4M3 scales and optional global scale, float32 dequant/matmul, one nearest-even bfloat16 y; no bias",
                ),
                ExecutableContract(
                    id="linear/w8a8-int32-accum/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_w8a8_inputs, validate_relation=_w8a8_relation,
                    features=("quantization/w8a8-int32-accum/v1",),
                    description="int8xint8 per-group int32 accumulation, float32 epilogue, no bias",
                ),
                ExecutableContract(
                    id="linear/scaled-fp8/v1", inputs=("x", "weight"), outputs=("y",),
                    validate_inputs=_scaled_fp8_inputs, validate_relation=_scaled_fp8_relation,
                    features=("quantization/scaled-fp8/v1",),
                    description="Scaled FP8 operands, float32 dequant/matmul, one output cast; no bias",
                ),
                ExecutableContract(
                    id="linear/w8a8-int32-accum-bias/v1", inputs=("x", "weight", "bias"), outputs=("y",),
                    validate_inputs=_w8a8_bias_inputs, validate_relation=_w8a8_relation,
                    features=("quantization/w8a8-int32-accum/v1",),
                    description="int8xint8 per-group int32 accumulation, float32 scale epilogue then float32 bias",
                ),
                ExecutableContract(
                    id="rmsnorm/last-dim/v1",
                    inputs=("x", "weight", "epsilon"),
                    outputs=("y",),
                    validate_inputs=_rmsnorm_inputs,
                    validate_outputs=_rmsnorm_outputs,
                    validate_relation=_y_matches_x_relation,
                    description="RMSNorm over the last dimension with weight and scalar epsilon",
                ),
                ExecutableContract(
                    id="swiglu/mlp/v1",
                    inputs=("x", "gate_weight", "up_weight", "down_weight"),
                    outputs=("y",),
                    validate_inputs=_swiglu_inputs,
                    validate_outputs=_y_output_issues,
                    validate_relation=_y_matches_x_relation,
                    description="SwiGLU MLP: down_weight @ (silu(gate_weight @ x) * (up_weight @ x)) over the last dimension",
                ),
                ExecutableContract(
                    id="attention/sdpa-gqa/v1",
                    inputs=("query", "key", "value"),
                    outputs=("attn_output",),
                    validate_inputs=_sdpa_inputs,
                    validate_outputs=_sdpa_outputs,
                    validate_relation=_sdpa_relation,
                    description="Scaled dot-product attention over rank-4 tensors with MHA, GQA, or MQA head grouping",
                ),
                ExecutableContract(
                    id="attention/sdpa-gqa-quant-kv/v1",
                    inputs=("query", "cache_k", "cache_v"),
                    outputs=("attn_output",),
                    validate_inputs=_sdpa_quant_kv_inputs,
                    validate_outputs=_sdpa_quant_kv_outputs,
                    validate_relation=_sdpa_quant_kv_relation,
                    features=("quantization/kv-cache/v1",),
                    description="Float32 SDPA over quantized rank-4 KV caches with GQA head expansion and single output cast",
                ),
                ExecutableContract(
                    id="rope/rotate-half/v1",
                    inputs=("query", "key", "cos", "sin"),
                    outputs=("q_embed", "k_embed"),
                    validate_inputs=_rope_inputs,
                    validate_outputs=_rope_outputs,
                    validate_relation=_rope_relation,
                    description="rotate-half RoPE with per-token cos/sin over the last dimension",
                ),
                ExecutableContract(
                    id="kv-cache/append/v1",
                    inputs=("cache", "update"),
                    outputs=("cache_out",),
                    validate_inputs=_kv_append_inputs,
                    validate_outputs=_kv_outputs,
                    validate_relation=_kv_append_relation,
                    description="append a new sequence block to the cache sequence axis",
                ),
                ExecutableContract(
                    id="kv-cache/indexed-update/v1",
                    inputs=("cache", "update", "index"),
                    outputs=("cache_out",),
                    validate_inputs=_kv_indexed_inputs,
                    validate_outputs=_kv_outputs,
                    validate_relation=_kv_indexed_relation,
                    description="overwrite one contiguous sequence block of the cache",
                ),
                ExecutableContract(
                    id="kv-cache/quantized-append/v1",
                    inputs=("cache_k_in", "cache_v_in", "new_k", "new_v", "position"),
                    outputs=("cache_k_out", "cache_v_out"),
                    validate_inputs=_quantized_kv_append_inputs,
                    validate_outputs=_quantized_kv_append_outputs,
                    validate_relation=_quantized_kv_append_relation,
                    features=("quantization/kv-cache/v1",),
                    description="quantize new K/V tokens and overwrite a position slice of quantized rank-4 caches",
                ),
                *_moe_switch_linear_contracts(),
                ExecutableContract(
                    id="moe/topk-route-combine/v1",
                    inputs=("hidden_states", "router_logits", "top_k", "norm_topk_prob", "expert_outputs"),
                    outputs=("output", "topk_indices", "topk_weights"),
                    validate_inputs=_moe_inputs,
                    validate_outputs=_moe_outputs,
                    validate_relation=_moe_relation,
                    description="MoE Top-K router selection, full-float32 softmax gather, optional renormalization, and float32 combine",
                ),
                ExecutableContract(
                    id="recurrence/gated-deltanet/v1",
                    inputs=("q", "k", "v", "decay", "beta", "state_in"),
                    outputs=("output", "state_out"),
                    validate_inputs=_gdn_inputs,
                    validate_outputs=_gdn_outputs,
                    validate_relation=_gdn_relation,
                    description="Gated DeltaNet recurrent step with decayed state and delta update in float32",
                ),
            ),
            key=lambda contract: contract.id,
        )
    )


EXECUTABLE_CONTRACTS: tuple[ExecutableContract, ...] = _build_builtin_contracts()


def builtin_contracts() -> tuple[ExecutableContract, ...]:
    """Return the always-present built-in contracts in sorted ID order."""

    return EXECUTABLE_CONTRACTS
