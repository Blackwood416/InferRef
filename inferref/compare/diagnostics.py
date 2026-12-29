"""Deterministic, numpy-only diagnostic fingerprints for failing tensors.

``classify_failure`` compares a reference/actual pair and reports only
heuristics that fire on exact, inspectable evidence.  No cause is invented
when no pattern matches, and the patterns are always returned in the priority
order fixed by the 0.13 specification (section 9.4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

#: Priority order fixed by the diagnostic-fingerprint specification.
PATTERN_PRIORITY = (
    "nan_inf_propagation",
    "sign_inversion",
    "group_boundary_periodic",
    "single_slice_localized",
    "tail_padding_only",
    "uniform_scale_drift",
)

ROOT_CAUSE_CLASSES = {
    "nan_inf_propagation": "uninitialized/overflow",
    "sign_inversion": "rotation/zero-point/subtraction sign",
    "group_boundary_periodic": "scale/zero-point/block offset",
    "single_slice_localized": "dispatch/stride/position",
    "tail_padding_only": "SIMD tail/sub-byte padding",
    "uniform_scale_drift": "missing scale/eps/epilogue",
}

_MAX_EVIDENCE_INDICES = 8
_MAX_EVIDENCE_SLICES = 32
_DEFAULT_ATOL = 1e-6
_DEFAULT_RTOL = 1e-5
_CHANGE_RELATIVE_THRESHOLD = 1e-3
_SIGN_CORRELATION_THRESHOLD = 0.9
_HALF_SWAP_CORRELATION_THRESHOLD = 0.55
_GROUP_CHANGE_ALIGNED_FRACTION = 0.75
_GROUP_RESIDUE_CONCENTRATION = 0.8
_GROUP_RESIDUE_MEAN_RATIO = 4.0
_SINGLE_SLICE_MAX_MISMATCH_FRACTION = 0.5
_TAIL_MAX_SIZE = 8


def _round(value: float, digits: int = 6) -> float:
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0 else rounded


def _coerce_array(value: Any) -> np.ndarray:
    if hasattr(value, "as_comparable"):
        array = value.as_comparable()
    else:
        array = np.asarray(value)
    if np.iscomplexobj(array):
        raise ValueError("diagnostic fingerprints require real-valued tensors")
    return np.ascontiguousarray(array, dtype=np.float64)


def _resolve_tolerance(tolerance: Any) -> tuple[float, float]:
    if tolerance is None:
        return _DEFAULT_ATOL, _DEFAULT_RTOL
    if isinstance(tolerance, dict):
        atol = tolerance.get("atol", 0.0)
        rtol = tolerance.get("rtol", 0.0)
    elif isinstance(tolerance, (tuple, list)) and len(tolerance) == 2:
        atol, rtol = tolerance
    elif isinstance(tolerance, (int, float)) and not isinstance(tolerance, bool):
        atol, rtol = tolerance, 0.0
    else:
        raise ValueError("tolerance must be a number, (atol, rtol), or dict")
    if isinstance(atol, bool) or isinstance(rtol, bool):
        raise ValueError("tolerance values must be numeric")
    atol_f = float(atol)
    rtol_f = float(rtol)
    if not (np.isfinite(atol_f) and np.isfinite(rtol_f)) or atol_f < 0 or rtol_f < 0:
        raise ValueError("tolerance values must be finite and non-negative")
    return atol_f, rtol_f


def _mismatch_mask(
    reference: np.ndarray, actual: np.ndarray, atol: float, rtol: float
) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        close = np.isclose(actual, reference, atol=atol, rtol=rtol, equal_nan=True)
    return ~close


@dataclass
class _DiagnosticContext:
    """Lazy shared context of precomputed arrays, masks, and ratios for diagnostics."""

    reference: np.ndarray
    actual: np.ndarray
    atol: float
    rtol: float
    mismatch: np.ndarray | None = None
    mismatch_count: int | None = None
    first_mismatch: int | None = None
    reference_finite: np.ndarray | None = None
    actual_finite: np.ndarray | None = None
    all_finite: bool | None = None
    finite_both: np.ndarray | None = None
    abs_reference: np.ndarray | None = None
    _ratio_computed: bool = False
    _ratio_max_abs_reference: float = 0.0
    _ratio_scale_epsilon: float = 0.0
    _ratio_indices: np.ndarray | None = None
    _ratios: np.ndarray | None = None

    @classmethod
    def from_precomputed(
        cls,
        reference: np.ndarray,
        actual: np.ndarray,
        *,
        atol: float,
        rtol: float,
        mismatch: np.ndarray | None = None,
        mismatch_count: int | None = None,
        first_mismatch: int | None = None,
        reference_finite: np.ndarray | None = None,
        actual_finite: np.ndarray | None = None,
        all_finite: bool | None = None,
        abs_reference: np.ndarray | None = None,
    ) -> _DiagnosticContext:
        return cls(
            reference=np.ascontiguousarray(reference, dtype=np.float64),
            actual=np.ascontiguousarray(actual, dtype=np.float64),
            atol=atol,
            rtol=rtol,
            mismatch=mismatch,
            mismatch_count=mismatch_count,
            first_mismatch=first_mismatch,
            reference_finite=reference_finite,
            actual_finite=actual_finite,
            all_finite=all_finite,
            abs_reference=abs_reference,
        )

    def get_mismatch(self) -> np.ndarray:
        if self.mismatch is None:
            self.mismatch = _mismatch_mask(
                self.reference, self.actual, self.atol, self.rtol
            )
        return self.mismatch

    def get_mismatch_count(self) -> int:
        if self.mismatch_count is None:
            self.mismatch_count = int(self.get_mismatch().sum())
        return self.mismatch_count

    def get_first_mismatch(self) -> int:
        if self.first_mismatch is None:
            self.first_mismatch = int(np.argmax(self.get_mismatch().reshape(-1)))
        return self.first_mismatch

    def get_reference_finite(self) -> np.ndarray:
        if self.reference_finite is None:
            self.reference_finite = np.isfinite(self.reference)
        return self.reference_finite

    def get_actual_finite(self) -> np.ndarray:
        if self.actual_finite is None:
            self.actual_finite = np.isfinite(self.actual)
        return self.actual_finite

    def is_all_finite(self) -> bool:
        if self.all_finite is None:
            ref_fin = self.get_reference_finite()
            act_fin = self.get_actual_finite()
            self.all_finite = bool(ref_fin.all()) and bool(act_fin.all())
        return self.all_finite

    def get_finite_both(self) -> np.ndarray:
        if self.finite_both is None:
            self.finite_both = self.get_reference_finite() & self.get_actual_finite()
        return self.finite_both

    def get_abs_reference(self) -> np.ndarray:
        if self.abs_reference is None:
            self.abs_reference = np.abs(self.reference)
        return self.abs_reference

    def get_group_ratio_data(
        self,
    ) -> tuple[float, float, np.ndarray | None, np.ndarray]:
        if not self._ratio_computed:
            flat_reference = self.reference.reshape(-1)
            flat_actual = self.actual.reshape(-1)
            if self.is_all_finite():
                abs_ref_flat = self.get_abs_reference().reshape(-1)
                max_abs_reference = (
                    float(abs_ref_flat.max()) if abs_ref_flat.size else 0.0
                )
                scale_epsilon = max(self.atol, 1e-6 * max_abs_reference, 1e-12)
                valid = abs_ref_flat > scale_epsilon
            else:
                ref_finite_flat = self.get_reference_finite().reshape(-1)
                finite_reference = flat_reference[ref_finite_flat]
                max_abs_reference = (
                    float(np.max(np.abs(finite_reference)))
                    if finite_reference.size
                    else 0.0
                )
                scale_epsilon = max(self.atol, 1e-6 * max_abs_reference, 1e-12)
                finite_both_flat = self.get_finite_both().reshape(-1)
                valid = finite_both_flat & (np.abs(flat_reference) > scale_epsilon)

            if bool(valid.all()):
                ratio_indices: np.ndarray | None = None
                ratios = (
                    flat_actual / flat_reference
                    if flat_reference.size
                    else np.empty(0, dtype=np.float64)
                )
            else:
                ratio_indices = np.flatnonzero(valid)
                ratios = (
                    flat_actual[ratio_indices] / flat_reference[ratio_indices]
                    if ratio_indices.size
                    else np.empty(0, dtype=np.float64)
                )
            self._ratio_max_abs_reference = max_abs_reference
            self._ratio_scale_epsilon = scale_epsilon
            self._ratio_indices = ratio_indices
            self._ratios = ratios
            self._ratio_computed = True
        assert self._ratios is not None
        return (
            self._ratio_max_abs_reference,
            self._ratio_scale_epsilon,
            self._ratio_indices,
            self._ratios,
        )

    def get_uniform_ratio_data(
        self,
    ) -> tuple[float, np.ndarray | None, np.ndarray] | None:
        if self.is_all_finite():
            if self.reference.size == 0:
                return None
            _, scale_epsilon, ratio_indices, ratios = self.get_group_ratio_data()
            return scale_epsilon, ratio_indices, ratios

        flat_reference = self.reference.reshape(-1)
        flat_actual = self.actual.reshape(-1)
        finite_both_flat = self.get_finite_both().reshape(-1)
        if not finite_both_flat.any():
            return None
        max_abs_reference = float(np.max(np.abs(flat_reference[finite_both_flat])))
        scale_epsilon = max(self.atol, 1e-6 * max_abs_reference, 1e-12)
        if self._ratio_computed and self._ratio_scale_epsilon == scale_epsilon:
            assert self._ratios is not None
            return scale_epsilon, self._ratio_indices, self._ratios
        valid = finite_both_flat & (np.abs(flat_reference) > scale_epsilon)
        if bool(valid.all()):
            return scale_epsilon, None, flat_actual / flat_reference
        indices = np.flatnonzero(valid)
        ratios = (
            flat_actual[indices] / flat_reference[indices]
            if indices.size
            else np.empty(0, dtype=np.float64)
        )
        return scale_epsilon, indices, ratios


def _entry(
    pattern_id: str, confidence: float, evidence: dict[str, Any]
) -> dict[str, Any]:
    return {
        "pattern_id": pattern_id,
        "confidence": _round(max(0.0, min(1.0, confidence))),
        "root_cause_class": ROOT_CAUSE_CLASSES[pattern_id],
        "evidence": evidence,
    }


def _correlation_centered(
    x_centered: np.ndarray, x_norm: float, y: np.ndarray
) -> float | None:
    if x_norm <= 1e-15 or y.size < 2:
        return None
    y_centered = y - y.mean()
    y_flat = y_centered.reshape(-1)
    y_norm = float(np.linalg.norm(y_flat))
    if y_norm <= 1e-15:
        return None
    value = float(np.dot(x_centered, y_flat) / (x_norm * y_norm))
    return max(-1.0, min(1.0, value))


def _correlation_prefiltered(first: np.ndarray, second: np.ndarray) -> float | None:
    if first.size < 2 or second.size < 2:
        return None
    x_centered = first - first.mean()
    x_flat = x_centered.reshape(-1)
    x_norm = float(np.linalg.norm(x_flat))
    return _correlation_centered(x_flat, x_norm, second)


def _correlation_centered_signed_split(
    x_pos: np.ndarray,
    x_neg: np.ndarray,
    x_norm: float,
    r_pos: np.ndarray,
    r_neg: np.ndarray,
) -> float | None:
    total = r_pos.size + r_neg.size
    if x_norm <= 1e-15 or total < 2:
        return None
    y_mean = (float(r_pos.sum()) - float(r_neg.sum())) / total
    pos_c = r_pos - y_mean
    pos_norm = float(np.linalg.norm(pos_c.reshape(-1)))
    pos_c *= x_pos
    dot_pos = float(pos_c.sum())
    neg_c = r_neg + y_mean
    neg_norm = float(np.linalg.norm(neg_c.reshape(-1)))
    neg_c *= x_neg
    dot_neg = float(neg_c.sum())
    y_norm = math.hypot(pos_norm, neg_norm)
    if y_norm <= 1e-15:
        return None
    value = (dot_pos - dot_neg) / (x_norm * y_norm)
    return max(-1.0, min(1.0, value))


def _correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    if first.size < 2 or second.size < 2:
        return None
    x = first.astype(np.float64, copy=False).reshape(-1)
    y = second.astype(np.float64, copy=False).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    if bool(mask.all()):
        return _correlation_prefiltered(x, y)
    if int(mask.sum()) < 2:
        return None
    return _correlation_prefiltered(x[mask], y[mask])


def _detect_nan_inf(
    reference: np.ndarray,
    actual: np.ndarray,
    mismatch_count: int,
    *,
    context: _DiagnosticContext | None = None,
) -> dict[str, Any] | None:
    if context is not None:
        if context.is_all_finite():
            return None
        reference_finite = context.get_reference_finite()
        actual_nonfinite = ~context.get_actual_finite()
    else:
        reference_finite = np.isfinite(reference)
        actual_nonfinite = ~np.isfinite(actual)
    bad = reference_finite & actual_nonfinite
    if not bad.any():
        return None
    flat = np.flatnonzero(bad.reshape(-1))
    indices = [int(index) for index in flat[:_MAX_EVIDENCE_INDICES]]
    positions = [
        [int(dim) for dim in np.unravel_index(index, reference.shape)]
        for index in indices
    ]
    count = int(bad.sum())
    confidence = min(1.0, 0.9 + 0.1 * count / max(1, mismatch_count))
    return _entry(
        "nan_inf_propagation",
        confidence,
        {
            "nonfinite_count": count,
            "nan_count": int((np.isnan(actual) & reference_finite).sum()),
            "inf_count": int((np.isinf(actual) & reference_finite).sum()),
            "reference_finite_count": int(reference_finite.sum()),
            "mismatch_count": int(mismatch_count),
            "indices": indices,
            "positions": positions,
            "element_count": int(reference.size),
        },
    )


def _detect_sign_inversion(
    reference: np.ndarray,
    actual: np.ndarray,
    *,
    context: _DiagnosticContext | None = None,
) -> dict[str, Any] | None:
    if reference.size < 2:
        return None
    if context is None:
        reference = np.asarray(reference, dtype=np.float64)
        actual = np.asarray(actual, dtype=np.float64)
        finite_ref = np.isfinite(reference)
        finite_act = np.isfinite(actual)
        all_finite = bool(finite_ref.all()) and bool(finite_act.all())
    else:
        all_finite = context.is_all_finite()
    if all_finite:
        finite: np.ndarray | None = None
        finite_count = int(reference.size)
        x_centered = actual - actual.mean()
        x_centered_flat = x_centered.reshape(-1)
        x_norm = float(np.linalg.norm(x_centered_flat))
        if x_norm <= 1e-15:
            return None
        plain = _correlation_centered(
            x_centered_flat, x_norm, reference.reshape(-1)
        )
        reference_finite: np.ndarray | None = None
    else:
        finite = (
            context.get_finite_both()
            if context is not None
            else (finite_ref & finite_act)
        )
        finite_count = int(finite.sum())
        if finite_count < 2:
            return None
        reference_finite = reference[finite]
        actual_finite = actual[finite]
        x_centered = actual_finite - actual_finite.mean()
        x_centered_flat = x_centered
        x_norm = float(np.linalg.norm(x_centered_flat))
        if x_norm <= 1e-15:
            return None
        plain = _correlation_centered(x_centered_flat, x_norm, reference_finite)

    if plain is not None and plain <= -_SIGN_CORRELATION_THRESHOLD:
        return _entry(
            "sign_inversion",
            abs(plain),
            {
                "signal": "negative_correlation",
                "correlation": _round(plain),
                "element_count": finite_count,
            },
        )

    if reference.ndim < 1:
        return None
    last = int(reference.shape[-1])
    if last < 2:
        return None
    if last % 2 == 0:
        half = last // 2
        if plain is None or plain < 0.95:
            if all_finite:
                plus = _correlation_centered_signed_split(
                    x_centered[..., :half],
                    x_centered[..., half:],
                    x_norm,
                    reference[..., :half],
                    reference[..., half:],
                )
                finite_cols: np.ndarray | None = None
            else:
                assert finite is not None and reference_finite is not None
                finite_cols = np.flatnonzero(finite) % last
                signed_reference = np.where(
                    finite_cols < half, reference_finite, -reference_finite
                )
                plus = _correlation_centered(
                    x_centered_flat, x_norm, signed_reference
                )
            best: float | None = None
            description = ""
            if plus is not None:
                if plus >= _SIGN_CORRELATION_THRESHOLD:
                    best = plus
                    description = "first_half_positive_second_half_negative"
                elif -plus >= _SIGN_CORRELATION_THRESHOLD:
                    best = -plus
                    description = "first_half_negative_second_half_positive"
            if best is not None and (plain is None or best > plain + 0.05):
                return _entry(
                    "sign_inversion",
                    abs(best),
                    {
                        "signal": "half_sign_flip",
                        "correlation": _round(best),
                        "pattern": description,
                        "last_axis_half": half,
                        "element_count": finite_count,
                    },
                )

            if all_finite:
                plus = _correlation_centered_signed_split(
                    x_centered[..., 0::2],
                    x_centered[..., 1::2],
                    x_norm,
                    reference[..., 0::2],
                    reference[..., 1::2],
                )
            else:
                assert finite_cols is not None and reference_finite is not None
                signed_alternating = np.where(
                    (finite_cols & 1) == 0, reference_finite, -reference_finite
                )
                plus = _correlation_centered(
                    x_centered_flat, x_norm, signed_alternating
                )
            best = None
            description = ""
            if plus is not None:
                if plus >= _SIGN_CORRELATION_THRESHOLD:
                    best = plus
                    description = "even_positive_odd_negative"
                elif -plus >= _SIGN_CORRELATION_THRESHOLD:
                    best = -plus
                    description = "even_negative_odd_positive"
            if best is not None and (plain is None or best > plain + 0.05):
                return _entry(
                    "sign_inversion",
                    abs(best),
                    {
                        "signal": "alternating_sign_flip",
                        "correlation": _round(best),
                        "pattern": description,
                        "element_count": finite_count,
                    },
                )

        first_reference = reference[..., :half]
        second_reference = reference[..., half:]
        first_actual = actual[..., :half]
        second_actual = actual[..., half:]
        if all_finite:
            cross_first = _correlation_prefiltered(
                first_actual, second_reference
            )
            if (
                cross_first is not None
                and abs(cross_first) >= _HALF_SWAP_CORRELATION_THRESHOLD
            ):
                cross_second = _correlation_prefiltered(
                    second_actual, first_reference
                )
            else:
                cross_second = None
        else:
            assert finite is not None
            cross_mask = finite[..., :half] & finite[..., half:]
            if int(cross_mask.sum()) >= 2:
                cross_first = _correlation_prefiltered(
                    first_actual[cross_mask], second_reference[cross_mask]
                )
                if (
                    cross_first is not None
                    and abs(cross_first) >= _HALF_SWAP_CORRELATION_THRESHOLD
                ):
                    cross_second = _correlation_prefiltered(
                        second_actual[cross_mask], first_reference[cross_mask]
                    )
                else:
                    cross_second = None
            else:
                cross_first = None
                cross_second = None
        if cross_first is not None and cross_second is not None:
            opposite = (
                cross_first >= _HALF_SWAP_CORRELATION_THRESHOLD
                and cross_second <= -_HALF_SWAP_CORRELATION_THRESHOLD
            ) or (
                cross_first <= -_HALF_SWAP_CORRELATION_THRESHOLD
                and cross_second >= _HALF_SWAP_CORRELATION_THRESHOLD
            )
            if opposite:
                confidence = (abs(cross_first) + abs(cross_second)) / 2.0
                return _entry(
                    "sign_inversion",
                    confidence,
                    {
                        "signal": "half_swap_sign",
                        "actual_first_vs_reference_second": _round(cross_first),
                        "actual_second_vs_reference_first": _round(cross_second),
                        "mean_abs_correlation": _round(confidence),
                        "last_axis_half": half,
                        "element_count": finite_count,
                    },
                )
    return None


def _is_divisible(values: np.ndarray, divisor: int) -> np.ndarray:
    if divisor & (divisor - 1) == 0:
        return (values & (divisor - 1)) == 0
    return (values % divisor) == 0


def _ratio_change_indices(
    flat_reference: np.ndarray,
    flat_actual: np.ndarray,
    scale_epsilon: float,
    *,
    indices: np.ndarray | None = None,
    ratios: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if ratios is None:
        valid = (
            np.isfinite(flat_reference)
            & np.isfinite(flat_actual)
            & (np.abs(flat_reference) > scale_epsilon)
        )
        if bool(valid.all()):
            if flat_reference.size < 2:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
            ratios = flat_actual / flat_reference
            indices = None
        else:
            indices = np.flatnonzero(valid)
            if indices.size < 2:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
            ratios = flat_actual[indices] / flat_reference[indices]
    elif ratios.size < 2:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    previous = ratios[:-1]
    current = ratios[1:]
    abs_ratios = np.abs(ratios)
    with np.errstate(invalid="ignore"):
        scale = np.maximum(1.0, np.maximum(abs_ratios[:-1], abs_ratios[1:]))
        mask = np.abs(current - previous) > _CHANGE_RELATIVE_THRESHOLD * scale
    if indices is None:
        changes = np.flatnonzero(mask) + 1
    else:
        changes = indices[1:][mask]
    return changes, ratios


def _error_change_indices(error: np.ndarray) -> np.ndarray:
    valid = np.isfinite(error)
    if bool(valid.all()):
        if error.size < 2:
            return np.empty(0, dtype=np.int64)
        values = error
        indices: np.ndarray | None = None
    else:
        indices = np.flatnonzero(valid)
        if indices.size < 2:
            return np.empty(0, dtype=np.int64)
        values = error[indices]
    scale = float(np.max(np.abs(values)))
    if scale <= 0.0:
        return np.empty(0, dtype=np.int64)
    threshold = 1e-4 * scale
    mask = np.abs(np.diff(values)) > threshold
    if indices is None:
        return np.flatnonzero(mask) + 1
    return indices[1:][mask]


def _classify_boundary(
    index: int, group_size: int, last_dim: int | None, ndim: int
) -> str | None:
    if index % group_size == 0:
        return "flat_group_boundary"
    if ndim >= 2 and last_dim is not None and last_dim > 0:
        column = index % last_dim
        if column == 0:
            return "row_boundary"
        if column % group_size == 0:
            return "row_group_boundary"
    return None


def _evaluate_group_changes(
    changes: np.ndarray,
    *,
    group_size: int,
    last_dim: int | None,
    ndim: int,
    source: str,
    mismatch_count: int,
    element_count: int,
    ratios: np.ndarray | None,
    error_range: tuple[float, float] | None = None,
    error: np.ndarray | None = None,
) -> dict[str, Any] | None:
    change_array = np.asarray(changes, dtype=np.int64)
    change_count = int(change_array.size)
    if change_count < 3:
        return None
    flat_boundary = _is_divisible(change_array, group_size)
    if (
        ndim >= 2
        and last_dim is not None
        and last_dim > 0
        and last_dim % group_size != 0
    ):
        columns = change_array % last_dim
        aligned_mask = (
            flat_boundary | (columns == 0) | _is_divisible(columns, group_size)
        )
    else:
        aligned_mask = flat_boundary
    aligned_count = int(np.count_nonzero(aligned_mask))
    if aligned_count < 2:
        return None
    fraction = aligned_count / change_count
    if fraction < _GROUP_CHANGE_ALIGNED_FRACTION:
        return None
    aligned_indices_arr = change_array[aligned_mask]
    unaligned_indices_arr = change_array[~aligned_mask]
    aligned_sample = [
        int(index) for index in aligned_indices_arr[:_MAX_EVIDENCE_SLICES]
    ]
    kinds = [
        kind
        for index in aligned_sample
        if (kind := _classify_boundary(index, group_size, last_dim, ndim)) is not None
    ]
    evidence: dict[str, Any] = {
        "group_size": int(group_size),
        "signal": "boundary_change",
        "source": source,
        "basis": "flattened",
        "change_count": change_count,
        "change_indices": [
            int(index) for index in change_array[:_MAX_EVIDENCE_SLICES]
        ],
        "aligned_count": aligned_count,
        "aligned_indices": aligned_sample,
        "boundary_kinds": kinds,
        "unaligned_count": change_count - aligned_count,
        "unaligned_indices": [
            int(index) for index in unaligned_indices_arr[:_MAX_EVIDENCE_SLICES]
        ],
        "aligned_fraction": _round(fraction),
        "mismatch_count": int(mismatch_count),
        "element_count": int(element_count),
    }
    if ratios is not None:
        rounded = np.round(np.asarray(ratios, dtype=np.float64), 6)
        distinct = np.unique(rounded)
        evidence["distinct_ratios"] = [
            _round(float(value)) for value in distinct[:_MAX_EVIDENCE_SLICES]
        ]
    if error_range is None and error is not None:
        finite_error = error[np.isfinite(error)]
        if finite_error.size:
            error_range = (float(finite_error.min()), float(finite_error.max()))
    if error_range is not None:
        evidence["error_range"] = [_round(error_range[0]), _round(error_range[1])]
    return _entry(
        "group_boundary_periodic", 0.5 + 0.5 * fraction, evidence
    )


def _evaluate_group_residues(
    error: np.ndarray,
    residues: np.ndarray | None,
    *,
    group_size: int,
    basis: str,
    mismatch_count: int,
    element_count: int,
) -> dict[str, Any] | None:
    magnitude = np.abs(error)
    valid = np.isfinite(magnitude)
    if not valid.any():
        return None
    if residues is None and bool(valid.all()) and magnitude.size % group_size == 0:
        reshaped = magnitude.reshape(-1, group_size)
        sums = reshaped.sum(axis=0)
        counts = np.full(group_size, reshaped.shape[0], dtype=np.int64)
        total = float(sums.sum())
    else:
        if residues is None:
            flat_indices = np.arange(magnitude.size, dtype=np.int64)
            residues = (
                flat_indices & (group_size - 1)
                if group_size & (group_size - 1) == 0
                else flat_indices % group_size
            )
        values = magnitude[valid]
        residue_values = residues[valid]
        total = float(values.sum())
        if total <= 0.0:
            return None
        sums = np.bincount(residue_values, weights=values, minlength=group_size)
        counts = np.bincount(residue_values, minlength=group_size)
    if total <= 0.0:
        return None
    means = np.divide(
        sums, counts, out=np.zeros(group_size, dtype=np.float64), where=counts > 0
    )
    top_count = max(1, min(group_size - 1, max(2, group_size // 4)))
    order = sorted(range(group_size), key=lambda item: (-float(sums[item]), item))[
        :top_count
    ]
    concentration = float(sums[order].sum()) / total
    if concentration < _GROUP_RESIDUE_CONCENTRATION:
        return None
    active_means = means[counts > 0]
    if active_means.size == 0:
        return None
    outside = [
        float(means[item])
        for item in range(group_size)
        if item not in set(order) and counts[item] > 0
    ]
    max_mean = float(means[order[0]])
    if max_mean <= 0.0:
        return None
    if outside:
        outside_median = float(np.median(outside))
        if outside_median > 0.0 and max_mean < _GROUP_RESIDUE_MEAN_RATIO * outside_median:
            return None
    return _entry(
        "group_boundary_periodic",
        0.5 + 0.5 * concentration,
        {
            "group_size": int(group_size),
            "signal": "residue_concentration",
            "basis": basis,
            "residues": [int(item) for item in order[:_MAX_EVIDENCE_SLICES]],
            "residue_means": [
                _round(float(means[item])) for item in order[:_MAX_EVIDENCE_SLICES]
            ],
            "concentration": _round(concentration),
            "mismatch_count": int(mismatch_count),
            "element_count": int(element_count),
        },
    )


def _detect_group_boundary(
    reference: np.ndarray,
    actual: np.ndarray,
    group_size: int | None,
    *,
    atol: float,
    tail_only: bool,
    mismatch_count: int,
    context: _DiagnosticContext | None = None,
) -> dict[str, Any] | None:
    if group_size is None:
        return None
    if (
        isinstance(group_size, bool)
        or not isinstance(group_size, int)
        or group_size < 1
    ):
        raise ValueError("group_size must be a positive integer")
    numel = int(reference.size)
    if group_size < 2 or group_size >= numel or tail_only:
        return None
    flat_reference = reference.reshape(-1)
    flat_actual = actual.reshape(-1)
    last_dim = int(reference.shape[-1]) if reference.ndim >= 1 else None
    if context is not None:
        _, scale_epsilon, ratio_indices, shared_ratios = context.get_group_ratio_data()
        ratio_changes, ratios = _ratio_change_indices(
            flat_reference,
            flat_actual,
            scale_epsilon,
            indices=ratio_indices,
            ratios=shared_ratios,
        )
    else:
        finite_reference = flat_reference[np.isfinite(flat_reference)]
        max_abs_reference = (
            float(np.max(np.abs(finite_reference))) if finite_reference.size else 0.0
        )
        scale_epsilon = max(atol, 1e-6 * max_abs_reference, 1e-12)
        ratio_changes, ratios = _ratio_change_indices(
            flat_reference, flat_actual, scale_epsilon
        )
    candidate = _evaluate_group_changes(
        ratio_changes,
        group_size=group_size,
        last_dim=last_dim,
        ndim=reference.ndim,
        source="ratio",
        mismatch_count=mismatch_count,
        element_count=numel,
        ratios=ratios,
        error_range=None,
    )
    if candidate is not None:
        return candidate
    error = flat_actual - flat_reference
    error_changes = _error_change_indices(error)
    candidate = _evaluate_group_changes(
        error_changes,
        group_size=group_size,
        last_dim=last_dim,
        ndim=reference.ndim,
        source="error",
        mismatch_count=mismatch_count,
        element_count=numel,
        ratios=None,
        error=error,
    )
    if candidate is not None:
        return candidate
    candidate = _evaluate_group_residues(
        error,
        None,
        group_size=group_size,
        basis="flat",
        mismatch_count=mismatch_count,
        element_count=numel,
    )
    if candidate is not None:
        return candidate
    if (
        reference.ndim >= 2
        and last_dim is not None
        and group_size < last_dim
        and last_dim % group_size != 0
    ):
        row_residues = np.broadcast_to(
            np.arange(last_dim, dtype=np.int64) % group_size,
            reference.shape,
        ).reshape(-1)
        candidate = _evaluate_group_residues(
            error,
            row_residues,
            group_size=group_size,
            basis="row_local",
            mismatch_count=mismatch_count,
            element_count=numel,
        )
        if candidate is not None:
            return candidate
    return None


def _detect_single_slice(
    reference: np.ndarray,
    mismatch: np.ndarray,
    *,
    tail_only: bool,
    mismatch_count: int,
) -> dict[str, Any] | None:
    if tail_only or reference.ndim < 2:
        return None
    numel = int(reference.size)
    mismatch_fraction = mismatch_count / max(1, numel)
    if (
        mismatch_fraction <= 0.0
        or mismatch_fraction > _SINGLE_SLICE_MAX_MISMATCH_FRACTION
    ):
        return None
    best: tuple[tuple[float, float, int], dict[str, Any], float] | None = None
    for axis in range(reference.ndim):
        dim = int(reference.shape[axis])
        if dim <= 1:
            continue
        other_axes = tuple(index for index in range(reference.ndim) if index != axis)
        counts = mismatch.sum(axis=other_axes)
        affected = np.flatnonzero(counts > 0)
        if affected.size == 0 or affected.size >= dim:
            continue
        # A localized failure must be a single slice or a strict minority of
        # slices; a failure spanning half the axis is a broad mismatch, not a
        # single-slice fingerprint.
        if affected.size != 1 and affected.size * 2 >= dim:
            continue
        total = int(counts.sum())
        dominant = int(np.argmax(counts))
        dominant_fraction = float(counts[dominant]) / max(1, total)
        clean_fraction = 1.0 - float(affected.size) / float(dim)
        contiguous = int(affected[-1]) - int(affected[0]) + 1 == affected.size
        score = (float(affected.size) / float(dim), -dominant_fraction, axis)
        evidence = {
            "axis": int(axis),
            "affected_slice_count": int(affected.size),
            "affected_slices": [int(index) for index in affected[:_MAX_EVIDENCE_SLICES]],
            "slice_mismatch_counts": [
                int(counts[index]) for index in affected[:_MAX_EVIDENCE_SLICES]
            ],
            "slice_count": dim,
            "dominant_slice": dominant,
            "dominant_fraction": _round(dominant_fraction),
            "clean_fraction": _round(clean_fraction),
            "contiguous": contiguous,
            "mismatch_count": int(mismatch_count),
            "mismatch_fraction": _round(mismatch_fraction),
            "element_count": numel,
        }
        confidence = 0.5 * dominant_fraction + 0.5 * clean_fraction
        if best is None or score < best[0]:
            best = (score, evidence, confidence)
    if best is None:
        return None
    return _entry("single_slice_localized", best[2], best[1])


def _detect_tail(
    mismatch: np.ndarray,
    *,
    first_mismatch: int,
    mismatch_count: int,
) -> dict[str, Any] | None:
    numel = int(mismatch.size)
    if numel < _TAIL_MAX_SIZE:
        return None
    tail_size = numel - first_mismatch
    if tail_size <= 0 or tail_size >= _TAIL_MAX_SIZE:
        return None
    flat_indices = [
        int(index)
        for index in np.flatnonzero(mismatch.reshape(-1))
    ]
    confidence = 1.0 - 0.05 * (tail_size - 1)
    return _entry(
        "tail_padding_only",
        confidence,
        {
            "tail_size": int(tail_size),
            "tail_start_flat_index": int(first_mismatch),
            "mismatch_flat_indices": flat_indices,
            "interior_match_count": int(first_mismatch),
            "mismatch_count": int(mismatch_count),
            "element_count": numel,
        },
    )


def _detect_uniform_scale(
    reference: np.ndarray,
    actual: np.ndarray,
    *,
    atol: float,
    rtol: float,
    mismatch_count: int,
    context: _DiagnosticContext | None = None,
) -> dict[str, Any] | None:
    flat_reference = reference.reshape(-1)
    flat_actual = actual.reshape(-1)
    numel = int(flat_reference.size)
    if context is not None:
        ratio_data = context.get_uniform_ratio_data()
        if ratio_data is None:
            return None
        scale_epsilon, indices, ratios = ratio_data
        sample_count = numel if indices is None else int(indices.size)
    else:
        finite = np.isfinite(flat_reference) & np.isfinite(flat_actual)
        if not finite.any():
            return None
        max_abs_reference = float(np.max(np.abs(flat_reference[finite])))
        scale_epsilon = max(atol, 1e-6 * max_abs_reference, 1e-12)
        valid = finite & (np.abs(flat_reference) > scale_epsilon)
        if bool(valid.all()):
            indices = None
            sample_count = numel
            ratios = (
                flat_actual / flat_reference
                if numel
                else np.empty(0, dtype=np.float64)
            )
        else:
            indices = np.flatnonzero(valid)
            sample_count = int(indices.size)
            ratios = (
                flat_actual[indices] / flat_reference[indices]
                if sample_count
                else np.empty(0, dtype=np.float64)
            )
    if sample_count == 0:
        return None
    if numel >= 2 and sample_count < 2:
        return None
    ratio_min = float(ratios.min())
    ratio_max = float(ratios.max())
    if not (np.isfinite(ratio_min) and np.isfinite(ratio_max)):
        return None
    if ratio_max <= 0.0:
        return None
    spread_limit = max(0.05, 4.0 * rtol)
    if (ratio_max - ratio_min) / max(ratio_max, scale_epsilon) > spread_limit:
        return None
    ratio = float(np.median(ratios))
    if not np.isfinite(ratio) or ratio <= 0.0:
        return None
    if abs(ratio - 1.0) <= 1e-6:
        return None
    relative_spread = (ratio_max - ratio_min) / max(abs(ratio), scale_epsilon)
    if relative_spread > spread_limit:
        return None
    scaled = ratio * reference
    if context is not None and context.is_all_finite():
        max_abs_actual = float(np.max(np.abs(actual))) if actual.size else 1.0
    elif context is not None:
        actual_finite = context.get_actual_finite()
        max_abs_actual = (
            float(np.max(np.abs(actual[actual_finite])))
            if actual_finite.any()
            else 1.0
        )
    else:
        actual_finite = np.isfinite(actual)
        max_abs_actual = (
            float(np.max(np.abs(actual[actual_finite])))
            if actual_finite.any()
            else 1.0
        )
    residual_atol = max(atol, 1e-7 * max(1.0, max_abs_actual))
    residual_rtol = max(rtol, 1e-6)
    if _mismatch_mask(scaled, actual, residual_atol, residual_rtol).any():
        return None
    confidence = 1.0 - relative_spread
    if indices is None:
        sample_indices = list(range(min(4, numel)))
    else:
        sample_indices = [int(index) for index in indices[:4]]
    return _entry(
        "uniform_scale_drift",
        confidence,
        {
            "ratio": _round(ratio),
            "ratio_min": _round(ratio_min),
            "ratio_max": _round(ratio_max),
            "relative_spread": _round(relative_spread),
            "sample_count": sample_count,
            "sample_flat_indices": sample_indices,
            "mismatch_count": int(mismatch_count),
            "element_count": numel,
        },
    )


def classify_failure(
    reference: Any,
    actual: Any,
    *,
    group_size: int | None = None,
    tolerance: Any = None,
    _context: _DiagnosticContext | None = None,
) -> list[dict[str, Any]]:
    """Return deterministic diagnostic fingerprints for a failing tensor pair.

    ``reference`` and ``actual`` may be :class:`inferref.tensor.codec.TensorView`
    instances or numpy arrays of the same shape.  The returned entries are in
    the priority order of :data:`PATTERN_PRIORITY`; matching arrays and pairs
    with no matching heuristic return an empty list.
    """

    if _context is None:
        reference_array = _coerce_array(reference)
        actual_array = _coerce_array(actual)
        if reference_array.shape != actual_array.shape:
            raise ValueError(
                f"shape mismatch: {reference_array.shape} vs {actual_array.shape}"
            )
        if reference_array.size == 0:
            return []
        atol, rtol = _resolve_tolerance(tolerance)
        reference_finite = np.isfinite(reference_array)
        actual_finite = np.isfinite(actual_array)
        all_finite = bool(reference_finite.all()) and bool(actual_finite.all())
        abs_reference: np.ndarray | None = None
        if all_finite:
            diff = actual_array - reference_array
            if diff.ndim > 0:
                np.abs(diff, out=diff)
            else:
                diff = np.abs(diff)
            abs_reference = np.abs(reference_array)
            with np.errstate(invalid="ignore"):
                tol = abs_reference * rtol
                tol += atol
                mismatch = ~(diff <= tol)
        else:
            mismatch = _mismatch_mask(reference_array, actual_array, atol, rtol)
        if not mismatch.any():
            return []
        mismatch_count = int(mismatch.sum())
        first_mismatch = int(np.argmax(mismatch.reshape(-1)))
        context = _DiagnosticContext(
            reference=reference_array,
            actual=actual_array,
            atol=atol,
            rtol=rtol,
            mismatch=mismatch,
            mismatch_count=mismatch_count,
            first_mismatch=first_mismatch,
            reference_finite=reference_finite,
            actual_finite=actual_finite,
            all_finite=all_finite,
            abs_reference=abs_reference,
        )
    else:
        context = _context
        reference_array = context.reference
        actual_array = context.actual
        if reference_array.shape != actual_array.shape:
            raise ValueError(
                f"shape mismatch: {reference_array.shape} vs {actual_array.shape}"
            )
        if reference_array.size == 0:
            return []
        atol, rtol = context.atol, context.rtol
        mismatch = context.get_mismatch()
        mismatch_count = context.get_mismatch_count()
        if mismatch_count == 0:
            return []
        first_mismatch = context.get_first_mismatch()

    numel = int(reference_array.size)
    tail_only = numel >= _TAIL_MAX_SIZE and (numel - first_mismatch) < _TAIL_MAX_SIZE

    results: list[dict[str, Any]] = []
    nan_entry = _detect_nan_inf(
        reference_array, actual_array, mismatch_count, context=context
    )
    if nan_entry is not None:
        results.append(nan_entry)
    sign_entry = _detect_sign_inversion(
        reference_array, actual_array, context=context
    )
    if sign_entry is not None:
        results.append(sign_entry)
    group_entry = _detect_group_boundary(
        reference_array,
        actual_array,
        group_size,
        atol=atol,
        tail_only=tail_only,
        mismatch_count=mismatch_count,
        context=context,
    )
    if group_entry is not None:
        results.append(group_entry)
    slice_entry = _detect_single_slice(
        reference_array,
        mismatch,
        tail_only=tail_only,
        mismatch_count=mismatch_count,
    )
    if slice_entry is not None:
        results.append(slice_entry)
    tail_entry = _detect_tail(
        mismatch,
        first_mismatch=first_mismatch,
        mismatch_count=mismatch_count,
    )
    if tail_entry is not None:
        results.append(tail_entry)
    scale_entry = _detect_uniform_scale(
        reference_array,
        actual_array,
        atol=atol,
        rtol=rtol,
        mismatch_count=mismatch_count,
        context=context,
    )
    if scale_entry is not None:
        results.append(scale_entry)
    return results
