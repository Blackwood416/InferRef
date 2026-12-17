"""Pure-metadata TorchAO affine INT8/INT4 projection helper.

Only ordinary numpy arrays are accepted; no Torch import or tensor object is
used. ``weight`` is the logical ``[rows, cols]`` code array. Unsigned INT4
codes use uint8 (``affine-uint4/v1``); signed int8 codes with ``bits=4`` are
rejected unless ``code_dtype="int8"`` explicitly selects ``affine-int4/v1``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from inferref.quantization.importers import ImportedQuantization, _finalize
from inferref.quantization.spec import QuantizationError, QuantizationSpec

_REQUIRED_KEYS = frozenset(
    {"weight", "scale", "bits", "group_size", "granularity", "axis", "layout"}
)
_OPTIONAL_KEYS = frozenset({"zero_point", "code_dtype"})
_ALLOWED_KEYS = _REQUIRED_KEYS | _OPTIONAL_KEYS


def import_torchao(
    state: Mapping[str, Any],
    *,
    scale_value_id: int,
    zero_point_value_id: int | None = None,
) -> ImportedQuantization:
    """Project a TorchAO affine metadata mapping without tensor objects."""
    if not isinstance(state, Mapping):
        raise QuantizationError("TorchAO state must be a mapping")
    keys = set(state)
    if not _REQUIRED_KEYS <= keys or not keys <= _ALLOWED_KEYS:
        raise QuantizationError(
            "TorchAO state keys must be the required affine fields plus "
            "optional zero_point/code_dtype"
        )
    if state["layout"] != "affine":
        raise QuantizationError("TorchAO layout must be 'affine'")
    bits = state["bits"]
    if type(bits) is not int or bits not in (4, 8):
        raise QuantizationError("TorchAO bits must be 4 or 8")
    weight = state["weight"]
    if (
        not isinstance(weight, np.ndarray)
        or weight.ndim != 2
        or weight.shape[0] <= 0
        or weight.shape[1] <= 0
    ):
        raise QuantizationError(
            "TorchAO weight must be a non-empty rank-2 numpy code array"
        )
    code_dtype = state.get("code_dtype")
    if "code_dtype" in state and code_dtype not in ("int8", "uint8"):
        raise QuantizationError("TorchAO code_dtype must be 'int8' or 'uint8'")
    if bits == 8:
        if weight.dtype != np.dtype("int8"):
            raise QuantizationError("TorchAO bits=8 requires int8 weight codes")
        if code_dtype not in (None, "int8"):
            raise QuantizationError("TorchAO bits=8 requires int8 weight codes")
        scheme, storage = "affine-int8/v1", "int8"
    elif weight.dtype == np.dtype("uint8"):
        if code_dtype == "int8":
            raise QuantizationError(
                "TorchAO code_dtype='int8' requires int8 weight codes"
            )
        scheme, storage = "affine-uint4/v1", "uint4"
    elif weight.dtype == np.dtype("int8"):
        if code_dtype != "int8":
            raise QuantizationError(
                "TorchAO int8 bits=4 codes require code_dtype='int8' "
                "to declare affine-int4/v1"
            )
        scheme, storage = "affine-int4/v1", "int4"
    else:
        raise QuantizationError("TorchAO bits=4 requires uint8 or int8 weight codes")
    zero_point = state.get("zero_point")
    has_zero_point = "zero_point" in state and zero_point is not None
    if has_zero_point:
        if zero_point_value_id is None:
            raise QuantizationError(
                "TorchAO zero_point requires a zero_point_value_id"
            )
    elif zero_point_value_id is not None:
        raise QuantizationError(
            "TorchAO symmetric state has no zero point parameter"
        )
    spec = QuantizationSpec(
        logical_shape=(weight.shape[0], weight.shape[1]),
        scale_value_id=scale_value_id,
        zero_point_value_id=zero_point_value_id if has_zero_point else None,
        granularity=state["granularity"],
        axis=state["axis"],
        group_size=state["group_size"],
        scheme=scheme,
        storage_dtype=storage,
    )
    scale = state["scale"]
    if not isinstance(scale, np.ndarray) or scale.dtype != np.dtype("float32"):
        raise QuantizationError("TorchAO scale must be a float32 numpy array")
    if scale.shape != spec.parameter_shape:
        raise QuantizationError(
            f"TorchAO scale must have shape {spec.parameter_shape}"
        )
    parameters: dict[int, np.ndarray] = {scale_value_id: scale}
    if has_zero_point:
        if not isinstance(zero_point, np.ndarray):
            raise QuantizationError("TorchAO zero_point must be a numpy array")
        if zero_point.dtype != np.dtype(spec.zero_point_dtype):
            raise QuantizationError(
                f"TorchAO zero_point must have dtype {spec.zero_point_dtype}"
            )
        if zero_point.shape != spec.parameter_shape:
            raise QuantizationError(
                f"TorchAO zero_point must have shape {spec.parameter_shape}"
            )
        assert zero_point_value_id is not None
        parameters[zero_point_value_id] = zero_point
    return _finalize(spec, weight, parameters)
