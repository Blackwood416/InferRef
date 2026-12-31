"""Safe MLX array materialization for the InferRef trace frontend.

MLX arrays are lazy; every conversion therefore materializes with ``mx.eval``
before reading values into numpy. ``bfloat16`` has no numpy dtype, so it is
preserved as raw ``uint16`` bit patterns with the InferRef dtype name
``"bfloat16"`` — it is never silently upcast to ``float32``.

The helpers accept an optional injected ``mx`` adapter (or duck-typed arrays
implementing ``dtype``/``shape``/``__array__``), so fake-MLX unit tests run
without the optional ``mlx`` package installed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from inferref.errors import InferRefError

#: InferRef dtype names this frontend can materialize from an MLX array.
SUPPORTED_DTYPES = (
    "float32",
    "float16",
    "bfloat16",
    "uint8",
    "uint32",
    "int32",
    "int64",
    "bool",
)

#: Numpy carriers for every supported non-bfloat16 dtype.
_NUMPY_DTYPES: dict[str, np.dtype] = {
    "float32": np.dtype("float32"),
    "float16": np.dtype("float16"),
    "uint8": np.dtype("uint8"),
    "uint32": np.dtype("uint32"),
    "int32": np.dtype("int32"),
    "int64": np.dtype("int64"),
    "bool": np.dtype("bool"),
}


class MLXConversionError(InferRefError, ValueError):
    """Raised when an MLX array cannot be represented faithfully in InferRef."""


def resolve_mx(mx: Any | None = None) -> Any | None:
    """Return the injected adapter or the real ``mlx.core`` module if available."""
    if mx is not None:
        return mx
    try:
        import mlx.core as real_mx
    except Exception:
        return None
    return real_mx


def inferref_dtype_name(dtype: Any) -> str:
    """Normalise an MLX/numpy/duck-typed dtype object to a stable name."""
    if isinstance(dtype, np.dtype):
        name = dtype.name
    elif isinstance(dtype, str):
        name = dtype
    else:
        attr = getattr(dtype, "name", None)
        name = attr if isinstance(attr, str) else str(dtype)
    name = name.strip()
    if "." in name:
        name = name.rsplit(".", 1)[-1]
    name = name.lower()
    if name in ("bool", "bool_"):
        return "bool"
    return name


def _is_ndarray(value: Any) -> bool:
    return isinstance(value, np.ndarray)


def _resolve_array_dtype(array: Any) -> str:
    dtype = getattr(array, "dtype", None)
    if dtype is None:
        raise MLXConversionError(
            f"object of type {type(array).__name__} is not an MLX array "
            "(missing dtype)"
        )
    return inferref_dtype_name(dtype)


def _eval_array(array: Any, adapter: Any | None) -> None:
    if adapter is None or _is_ndarray(array):
        return
    eval_fn = getattr(adapter, "eval", None)
    if callable(eval_fn):
        eval_fn(array)


def _numpy_from_array(array: Any, expected: np.dtype, label: str) -> np.ndarray:
    if isinstance(array, np.ndarray):
        raw = array
    else:
        try:
            raw = np.asarray(array)
        except Exception as exc:
            raise MLXConversionError(
                f"cannot convert {type(array).__name__} to numpy: {exc}"
            ) from exc
    if raw.dtype != expected:
        raise MLXConversionError(
            f"{label} converted to numpy dtype {raw.dtype} but expected "
            f"{expected}; refusing a lossy conversion"
        )
    return np.array(raw, dtype=expected, copy=True, order="C")


def _bfloat16_uint16(array: Any, adapter: Any | None) -> np.ndarray:
    view_dtype = getattr(adapter, "uint16", None) if adapter is not None else None
    if view_dtype is None:
        view_dtype = "uint16"
    view = getattr(array, "view", None)
    if not callable(view):
        raise MLXConversionError(
            "bfloat16 arrays require a .view(uint16) operation to preserve raw bits"
        )
    try:
        raw = view(view_dtype)
    except TypeError:
        try:
            raw = view(np.uint16)
        except Exception as exc:
            raise MLXConversionError(
                f"cannot view bfloat16 array as uint16: {exc}"
            ) from exc
    except Exception as exc:
        raise MLXConversionError(
            f"cannot view bfloat16 array as uint16: {exc}"
        ) from exc
    _eval_array(raw, adapter)
    return _numpy_from_array(raw, np.dtype("uint16"), "bfloat16 raw carrier")


def to_numpy(
    array: Any, *, mx: Any | None = None
) -> tuple[np.ndarray, str]:
    """Materialize ``array`` and return ``(owned_c_contiguous_numpy, dtype)``.

    ``mx`` is an optional injected/fake ``mlx.core`` adapter. The array is
    always evaluated first (unless it is already a numpy array), and the
    returned numpy array is an owned C-contiguous copy.
    """
    adapter = resolve_mx(mx)
    _eval_array(array, adapter)
    name = _resolve_array_dtype(array)
    if name == "bfloat16":
        raw = _bfloat16_uint16(array, adapter)
        return raw, "bfloat16"
    if name not in _NUMPY_DTYPES:
        raise MLXConversionError(
            f"unsupported MLX dtype {name!r}; supported dtypes are "
            + ", ".join(SUPPORTED_DTYPES)
        )
    expected = _NUMPY_DTYPES[name]
    data = _numpy_from_array(array, expected, f"array[{name}]")
    return data, name


def materialize_array(
    array: Any, *, mx: Any | None = None
) -> tuple[np.ndarray, str]:
    """Alias for :func:`to_numpy` (freeze §9.2 spelling)."""
    return to_numpy(array, mx=mx)
