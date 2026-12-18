"""Strict AWQ int32-packed 4-bit projection into ``affine-uint4/v1``.

Only the frozen ``bits=4``, ``desc_act=False``, output-packed layout is
accepted. No AutoAWQ or Torch import is used, and inputs are never mutated.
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

_AWQ_GEMM_REVERSE_ORDER = np.asarray(
    [0, 4, 1, 5, 2, 6, 3, 7], dtype=np.intp
)
_AWQ_PACK_ORDERS = frozenset({"awq_gemm", "linear"})


def _unpack_awq_nibbles(words: np.ndarray, pack_order: str) -> np.ndarray:
    nibbles = _unpack_int32_nibbles(words)
    if pack_order == "awq_gemm":
        return nibbles[..., _AWQ_GEMM_REVERSE_ORDER]
    return nibbles


def import_awq(
    state: Mapping[str, Any],
    *,
    scale_value_id: int,
    zero_point_value_id: int,
    pack_order: str,
) -> ImportedQuantization:
    """Project packed AWQ tensors into logical ``[out_features, in_features]``.

    ``pack_order`` must be declared explicitly: ``"awq_gemm"`` is the
    AutoAWQ GEMM interleaved nibble layout (the real checkpoint format) and
    ``"linear"`` is the sequential low-to-high synthetic layout.
    """
    if not isinstance(pack_order, str) or pack_order not in _AWQ_PACK_ORDERS:
        raise QuantizationError(
            "AWQ pack_order must be declared as 'awq_gemm' or 'linear'"
        )
    qweight, qzeros, scales, group_size = _packed_affine_state(state, "AWQ")
    if qweight.ndim != 2 or qweight.shape[0] <= 0 or qweight.shape[1] <= 0:
        raise QuantizationError("AWQ qweight must be a non-empty rank-2 int32 array")
    in_features = qweight.shape[0]
    out_features = qweight.shape[1] * 8
    if in_features % group_size != 0:
        raise QuantizationError("AWQ group_size must divide in_features")
    num_groups = in_features // group_size
    if qzeros.shape != (num_groups, out_features // 8):
        raise QuantizationError(
            f"AWQ qzeros must have shape {(num_groups, out_features // 8)}"
        )
    if scales.shape != (num_groups, out_features):
        raise QuantizationError(
            f"AWQ scales must have shape {(num_groups, out_features)}"
        )
    scales32 = _scales_to_float32(scales)
    if not np.all(np.isfinite(scales32)) or not np.all(scales32 > 0):
        raise QuantizationError("AWQ scales must be finite and strictly positive")
    weight_nibbles = _unpack_awq_nibbles(qweight, pack_order)
    codes = weight_nibbles.transpose(1, 2, 0).reshape(
        out_features, in_features
    )
    zero_nibbles = _unpack_awq_nibbles(qzeros, pack_order)
    zero_points = zero_nibbles.reshape(num_groups, out_features).T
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
