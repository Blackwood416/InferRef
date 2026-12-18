"""Strict GPTQ int32-packed 4-bit projection into ``affine-uint4/v1``.

Only the frozen ``bits=4``, ``desc_act=False``, input-packed layout is
accepted. No AutoGPTQ or Torch import is used, and inputs are never mutated.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from inferref.quantization.importers import (
    ImportedQuantization,
    _finalize,
    _packed_affine_state,
    _scales_to_float32,
    _unpack_int32_nibbles,
)
from inferref.quantization.spec import QuantizationError, QuantizationSpec

_GPTQ_VERSIONS = frozenset({1, 2})


def import_gptq(
    state: Mapping[str, Any],
    *,
    scale_value_id: int,
    zero_point_value_id: int,
    gptq_version: int,
) -> ImportedQuantization:
    """Project packed GPTQ tensors into logical ``[out_features, in_features]``.

    ``gptq_version`` must be declared explicitly: version 1 stores
    ``zero_point - 1`` nibbles and is offset by ``+1`` on import; version 2
    stores raw zero points.
    """
    if type(gptq_version) is not int or gptq_version not in _GPTQ_VERSIONS:
        raise QuantizationError("GPTQ gptq_version must be declared as 1 or 2")
    qweight, qzeros, scales, group_size = _packed_affine_state(state, "GPTQ")
    if qweight.ndim != 2 or qweight.shape[0] <= 0 or qweight.shape[1] <= 0:
        raise QuantizationError("GPTQ qweight must be a non-empty rank-2 int32 array")
    in_features = qweight.shape[0] * 8
    out_features = qweight.shape[1]
    if in_features % group_size != 0:
        raise QuantizationError("GPTQ group_size must divide in_features")
    num_groups = in_features // group_size
    if out_features % 8 != 0:
        raise QuantizationError("GPTQ out_features must be divisible by 8")
    if qzeros.shape != (num_groups, out_features // 8):
        raise QuantizationError(
            f"GPTQ qzeros must have shape {(num_groups, out_features // 8)}"
        )
    if scales.shape != (num_groups, out_features):
        raise QuantizationError(
            f"GPTQ scales must have shape {(num_groups, out_features)}"
        )
    scales32 = _scales_to_float32(scales)
    if not np.all(np.isfinite(scales32)) or not np.all(scales32 > 0):
        raise QuantizationError("GPTQ scales must be finite and strictly positive")
    weight_nibbles = _unpack_int32_nibbles(qweight)
    codes = weight_nibbles.transpose(1, 0, 2).reshape(
        out_features, in_features
    )
    zero_nibbles = _unpack_int32_nibbles(qzeros)
    zero_points = zero_nibbles.reshape(num_groups, out_features).T
    if gptq_version == 1:
        widened = zero_points.astype(np.int16) + 1
        if np.any(widened > 15):
            raise QuantizationError(
                "GPTQ v1 zero point offset exceeds the uint4 range [0, 15]"
            )
        zero_points = widened.astype(np.uint8)
    spec = QuantizationSpec(
        logical_shape=(out_features, in_features),
        scale_value_id=scale_value_id,
        zero_point_value_id=zero_point_value_id,
        granularity="per_group",
        axis=1,
        group_size=group_size,
        scheme="affine-uint4/v1",
        storage_dtype="uint4",
    )
    return _finalize(
        spec,
        codes,
        {
            scale_value_id: scales32.T,
            zero_point_value_id: zero_points,
        },
    )
