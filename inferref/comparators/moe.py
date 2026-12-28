"""Built-in MoE Top-K index-set comparator and pure-numpy reference helpers.

Implements the 0.13 D6 frozen contract semantics for
``moe/topk-route-combine/v1`` and ``recurrence/gated-deltanet/v1``. All
arithmetic is performed in ``float32`` with a single final cast to the declared
input dtype; there is no torch dependency.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import numpy as np

from inferref.comparators.protocol import (
    ArtifactSet,
    ComparatorResult,
)
from inferref.tensor import codec
from inferref.tensor.dtype_numpy import (
    bfloat16_bytes_to_float32,
    float32_to_bfloat16_bytes,
)

TOPK_INDEX_SET_COMPARATOR_ID = "topk/index-set/v1"
TOPK_INDICES_ROLE = "topk_indices"

_DEFAULT_LOGITS_ROLE = "router_logits"
_DEFAULT_NEAR_TIE_MARGIN = 0.01
_ALLOWED_CONFIG_KEYS = frozenset({"logits_role", "near_tie_margin"})

_FLOAT_DTYPES = ("float32", "float16", "bfloat16")


# -- Reference helpers ------------------------------------------------------


def _resolve_dtype(arrays: tuple[np.ndarray, ...], dtype: str | None) -> str:
    if dtype is not None:
        if dtype not in _FLOAT_DTYPES:
            raise ValueError(
                "dtype must be float32, float16, or bfloat16, "
                f"got {dtype!r}"
            )
        return dtype
    inferred: set[str] = set()
    for array in arrays:
        name = np.asarray(array).dtype
        if name == np.dtype("float16"):
            inferred.add("float16")
        elif name == np.dtype("float32"):
            inferred.add("float32")
        elif name == np.dtype("float64"):
            inferred.add("float64")
        else:
            raise ValueError(
                "floating input arrays must be float32, float16, or float64; "
                "pass dtype='bfloat16' for raw uint16 bfloat16 carriers"
            )
    if len(inferred) != 1:
        raise ValueError(f"input dtypes must match, got {sorted(inferred)}")
    return next(iter(inferred))


def _to_float32(array: Any, dtype: str) -> np.ndarray:
    arr = np.asarray(array)
    if dtype == "bfloat16":
        if arr.dtype == np.dtype("uint16"):
            return bfloat16_bytes_to_float32(arr).astype(np.float32, copy=False)
        return arr.astype(np.float32, copy=False)
    return arr.astype(np.float32, copy=False)


def _cast_from_float32(values: np.ndarray, dtype: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if dtype == "bfloat16":
        return float32_to_bfloat16_bytes(values)
    if dtype == "float16":
        return values.astype(np.float16)
    if dtype == "float64":
        return values.astype(np.float64)
    return values.astype(np.float32)


def _extract_top_k(value: Any) -> int:
    arr = np.asarray(value)
    if arr.shape not in ((), (1,)):
        raise ValueError("top_k must be a scalar tensor with shape [] or [1]")
    if arr.dtype == np.dtype("bool") or arr.dtype.kind not in "iu":
        raise ValueError("top_k must be an integer scalar")
    return int(arr.reshape(-1)[0])


def _extract_norm_topk_prob(value: Any) -> bool:
    arr = np.asarray(value)
    if arr.shape not in ((), (1,)):
        raise ValueError(
            "norm_topk_prob must be a scalar tensor with shape [] or [1]"
        )
    if arr.dtype == np.dtype("bool"):
        return bool(arr.reshape(-1)[0])
    raise ValueError("norm_topk_prob must be a boolean scalar")


def renormalize_topk_weights(weights: np.ndarray) -> np.ndarray:
    """Normalize top-k weights to sum to 1 in float32; zero sums become zero.

    ``weights`` may be any shape with the top-k axis last. Rows whose float32
    sum is exactly zero produce all-zero rows without NaN.
    """

    w = np.asarray(weights, dtype=np.float32)
    sums = np.sum(w, axis=-1, keepdims=True, dtype=np.float32)
    zero = sums == np.float32(0.0)
    safe = np.where(zero, np.float32(1.0), sums)
    normalized = np.where(zero, np.float32(0.0), w / safe)
    return normalized.astype(np.float32)


def moe_topk_route_combine_reference(
    hidden_states: np.ndarray,
    router_logits: np.ndarray,
    top_k: Any,
    norm_topk_prob: Any,
    expert_outputs: np.ndarray,
    *,
    dtype: str | None = None,
) -> dict[str, np.ndarray]:
    """Pure-numpy reference for ``moe/topk-route-combine/v1`` (D6 §1.2).

    Returns a mapping with ``output``, ``topk_indices`` (int32) and
    ``topk_weights`` (float32). ``hidden_states`` supplies the output dtype and
    shape; expert FFN weights are represented by the pre-computed
    ``expert_outputs``.
    """

    resolved = _resolve_dtype(
        (
            np.asarray(hidden_states),
            np.asarray(router_logits),
            np.asarray(expert_outputs),
        ),
        dtype,
    )
    hidden = np.asarray(hidden_states)
    logits = np.asarray(router_logits)
    experts = np.asarray(expert_outputs)
    if hidden.ndim != 2:
        raise ValueError("hidden_states must be rank 2 [T, H]")
    if logits.ndim != 2:
        raise ValueError("router_logits must be rank 2 [T, E]")
    if experts.ndim != 3:
        raise ValueError("expert_outputs must be rank 3 [T, K, H]")
    tokens, hidden_size = hidden.shape
    if tokens < 1 or hidden_size < 1:
        raise ValueError("hidden_states must have positive T and H dimensions")
    if logits.shape[0] != tokens:
        raise ValueError(
            "router_logits token dimension must equal hidden_states token dimension"
        )
    experts_count = logits.shape[1]
    if experts_count < 1:
        raise ValueError("router_logits must have a positive expert dimension E")
    if experts.shape != (tokens, experts.shape[1], hidden_size):
        raise ValueError(
            "expert_outputs must have shape [T, K, H] matching hidden_states"
        )
    k_count = experts.shape[1]
    if k_count < 1:
        raise ValueError("expert_outputs must have a positive K dimension")
    selected = _extract_top_k(top_k)
    if not (1 <= selected <= experts_count):
        raise ValueError(
            f"top_k must be in [1, E] where E={experts_count}, got {selected}"
        )
    if k_count != selected:
        raise ValueError("expert_outputs.shape[1] must equal top_k")
    normalize = _extract_norm_topk_prob(norm_topk_prob)

    logits32 = _to_float32(logits, resolved)
    experts32 = _to_float32(experts, resolved)

    # Descending logit order with ties broken by the lower expert index.
    indices = np.argsort(-logits32, axis=1, kind="stable")[:, :selected].astype(
        np.int32
    )

    # Numerically stable full float32 softmax over all E logits.
    row_max = np.max(logits32, axis=1, keepdims=True)
    with np.errstate(invalid="ignore"):
        shifted = logits32 - row_max
    exponentials = np.exp(shifted)
    denominator = np.sum(exponentials, axis=1, keepdims=True, dtype=np.float32)
    probabilities = exponentials / denominator

    weights = np.take_along_axis(probabilities, indices, axis=1)
    if normalize:
        weights = renormalize_topk_weights(weights)

    combined = np.zeros((tokens, hidden_size), dtype=np.float32)
    for slot in range(selected):
        combined += weights[:, slot : slot + 1] * experts32[:, slot, :]

    return {
        "output": _cast_from_float32(combined, resolved),
        "topk_indices": indices,
        "topk_weights": weights.astype(np.float32, copy=False),
    }


def gated_deltanet_reference(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    decay: np.ndarray,
    beta: np.ndarray,
    state_in: np.ndarray,
    *,
    dtype: str | None = None,
) -> dict[str, np.ndarray]:
    """Pure-numpy reference for ``recurrence/gated-deltanet/v1`` (D6 §2.2).

    Returns ``output`` and ``state_out`` cast once to the input dtype.
    """

    resolved = _resolve_dtype(
        (
            np.asarray(q),
            np.asarray(k),
            np.asarray(v),
            np.asarray(decay),
            np.asarray(beta),
            np.asarray(state_in),
        ),
        dtype,
    )
    q_arr = np.asarray(q)
    k_arr = np.asarray(k)
    v_arr = np.asarray(v)
    decay_arr = np.asarray(decay)
    beta_arr = np.asarray(beta)
    state_arr = np.asarray(state_in)
    if q_arr.ndim != 3:
        raise ValueError("q must be rank 3 [B, H, Dk]")
    batch, heads, dk = q_arr.shape
    if batch < 1 or heads < 1 or dk < 1:
        raise ValueError("q must have positive B, H, and Dk dimensions")
    if k_arr.shape != (batch, heads, dk):
        raise ValueError("k must have shape [B, H, Dk] matching q")
    if v_arr.ndim != 3 or v_arr.shape[:2] != (batch, heads):
        raise ValueError("v must have shape [B, H, Dv] matching q batch/heads")
    dv = v_arr.shape[2]
    if dv < 1:
        raise ValueError("v must have a positive Dv dimension")
    if decay_arr.shape != (batch, heads):
        raise ValueError("decay must have shape [B, H]")
    if beta_arr.shape != (batch, heads):
        raise ValueError("beta must have shape [B, H]")
    if state_arr.shape != (batch, heads, dk, dv):
        raise ValueError("state_in must have shape [B, H, Dk, Dv]")

    q32 = _to_float32(q_arr, resolved)
    k32 = _to_float32(k_arr, resolved)
    v32 = _to_float32(v_arr, resolved)
    decay32 = _to_float32(decay_arr, resolved)
    beta32 = _to_float32(beta_arr, resolved)
    state32 = _to_float32(state_arr, resolved)

    pred = np.sum(k32[..., :, None] * state32, axis=2, dtype=np.float32)
    delta = (beta32[..., None] * (v32 - pred)).astype(np.float32)
    outer = (k32[..., :, None] * delta[..., None, :]).astype(np.float32)
    state_out = (
        decay32[..., None, None] * state32 + outer
    ).astype(np.float32)
    output = np.sum(q32[..., :, None] * state_out, axis=2, dtype=np.float32)

    return {
        "output": _cast_from_float32(output, resolved),
        "state_out": _cast_from_float32(state_out, resolved),
    }


# -- Comparator -------------------------------------------------------------


class TopKIndexSetComparator:
    """Exact per-token Top-K index-set comparator (``topk/index-set/v1``)."""

    id: str = TOPK_INDEX_SET_COMPARATOR_ID

    def validate_config(self, config: dict[str, Any] | None = None) -> None:
        """Validate comparator configuration; fail closed on invalid input."""

        if config is None:
            return
        if not isinstance(config, dict):
            raise ValueError(
                "comparator_config_invalid: config must be a dictionary, "
                f"got {type(config).__name__}"
            )
        unknown = set(config) - _ALLOWED_CONFIG_KEYS
        if unknown:
            raise ValueError(
                "comparator_config_invalid: unknown config key(s): "
                f"{sorted(unknown)}; allowed keys: {sorted(_ALLOWED_CONFIG_KEYS)}"
            )
        if "logits_role" in config:
            value = config["logits_role"]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    "comparator_config_invalid: logits_role must be a "
                    f"non-empty string, got {value!r}"
                )
        if "near_tie_margin" in config:
            value = config["near_tie_margin"]
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(float(value))
                or float(value) < 0
            ):
                raise ValueError(
                    "comparator_config_invalid: near_tie_margin must be a "
                    f"finite non-negative float, got {value!r}"
                )

    def _load_indices(
        self, artifact: Any, label: str
    ) -> tuple[np.ndarray | None, dict[str, Any] | None]:
        try:
            view = codec.read(artifact.path)
        except Exception as exc:
            return None, {
                "output": TOPK_INDICES_ROLE,
                "code": f"{label}_read_error",
                "message": f"cannot read {label} artifact {artifact.path}: {exc}",
            }
        if view.dtype not in ("int32", "int64"):
            return None, {
                "output": TOPK_INDICES_ROLE,
                "code": "topk_indices_dtype_invalid",
                "message": (
                    f"{label} topk_indices dtype must be int32 or int64, "
                    f"got {view.dtype!r}"
                ),
            }
        if len(view.shape) != 2:
            return None, {
                "output": TOPK_INDICES_ROLE,
                "code": "topk_indices_rank_invalid",
                "message": (
                    f"{label} topk_indices must be rank 2 [T, K], "
                    f"got shape {list(view.shape)}"
                ),
            }
        return np.asarray(view.data).reshape(view.shape), None

    def _load_logits(
        self,
        reference: ArtifactSet,
        actual: ArtifactSet,
        role: str,
        tokens: int,
    ) -> np.ndarray | None:
        artifact = reference.get(role)
        if artifact is None:
            artifact = actual.get(role)
        if artifact is None:
            return None
        try:
            view = codec.read(artifact.path)
            if view.dtype not in ("float32", "float16", "bfloat16"):
                return None
            logits: np.ndarray = view.as_float32().reshape(view.shape)
        except Exception:
            return None
        if logits.ndim != 2 or logits.shape[0] != tokens:
            return None
        return logits.astype(np.float32, copy=False)

    def compare(
        self,
        reference: ArtifactSet,
        actual: ArtifactSet,
        config: dict[str, Any] | None = None,
    ) -> ComparatorResult:
        """Compare ``topk_indices`` per token as exact index sets."""

        self.validate_config(config)
        cfg = config or {}
        logits_role = cfg.get("logits_role", _DEFAULT_LOGITS_ROLE)
        near_tie_margin = float(
            cfg.get("near_tie_margin", _DEFAULT_NEAR_TIE_MARGIN)
        )

        if TOPK_INDICES_ROLE not in reference:
            message = f"reference artifact set has no {TOPK_INDICES_ROLE!r} output"
            return ComparatorResult(
                status="error",
                comparator=self.id,
                diagnostics=[
                    {
                        "output": TOPK_INDICES_ROLE,
                        "code": "missing_reference_role",
                        "message": message,
                    }
                ],
                first_failure={"output": TOPK_INDICES_ROLE, "message": message},
            )
        if TOPK_INDICES_ROLE not in actual:
            message = f"engine produced no output for role {TOPK_INDICES_ROLE!r}"
            return ComparatorResult(
                status="error",
                comparator=self.id,
                diagnostics=[
                    {
                        "output": TOPK_INDICES_ROLE,
                        "code": "missing_output_role",
                        "message": message,
                    }
                ],
                first_failure={"output": TOPK_INDICES_ROLE, "message": message},
            )

        ref_data, ref_issue = self._load_indices(
            reference[TOPK_INDICES_ROLE], "reference"
        )
        if ref_issue is not None:
            return ComparatorResult(
                status="error",
                comparator=self.id,
                diagnostics=[ref_issue],
                first_failure={
                    "output": TOPK_INDICES_ROLE,
                    "message": ref_issue["message"],
                },
            )
        act_data, act_issue = self._load_indices(
            actual[TOPK_INDICES_ROLE], "candidate"
        )
        if act_issue is not None:
            return ComparatorResult(
                status="error",
                comparator=self.id,
                diagnostics=[act_issue],
                first_failure={
                    "output": TOPK_INDICES_ROLE,
                    "message": act_issue["message"],
                },
            )
        assert ref_data is not None and act_data is not None
        if ref_data.shape != act_data.shape:
            message = (
                "topk_indices shapes differ: reference "
                f"{list(ref_data.shape)} vs candidate {list(act_data.shape)}"
            )
            return ComparatorResult(
                status="error",
                comparator=self.id,
                diagnostics=[
                    {
                        "output": TOPK_INDICES_ROLE,
                        "code": "topk_indices_shape_mismatch",
                        "message": message,
                    }
                ],
                first_failure={"output": TOPK_INDICES_ROLE, "message": message},
            )

        tokens = int(ref_data.shape[0])

        diagnostics: list[dict[str, Any]] = []
        first_failure: dict[str, Any] | None = None
        order_changed_tokens: list[int] = []
        near_tie_flips = 0
        gross_flips = 0

        exact_match = np.all(ref_data == act_data, axis=1)
        diff_tokens = np.flatnonzero(~exact_match)

        if diff_tokens.size > 0:
            ref_sorted = np.sort(ref_data[diff_tokens], axis=1)
            act_sorted = np.sort(act_data[diff_tokens], axis=1)
            has_dup = np.any(
                ref_sorted[:, 1:] == ref_sorted[:, :-1], axis=1
            ) | np.any(act_sorted[:, 1:] == act_sorted[:, :-1], axis=1)
            same_sorted = np.all(ref_sorted == act_sorted, axis=1)
            order_only_mask = (~has_dup) & same_sorted
            order_changed_tokens = diff_tokens[order_only_mask].tolist()

            fallback_tokens = diff_tokens[~order_only_mask]
            if fallback_tokens.size > 0:
                logits: np.ndarray | None = None
                logits_loaded = False
                fallback_order_changed: list[int] = []
                for token in fallback_tokens.tolist():
                    ref_row = [int(value) for value in ref_data[token]]
                    act_row = [int(value) for value in act_data[token]]
                    ref_set = set(ref_row)
                    act_set = set(act_row)
                    if ref_set == act_set:
                        if ref_row != act_row:
                            fallback_order_changed.append(token)
                        continue
                    if not logits_loaded:
                        logits = self._load_logits(
                            reference, actual, logits_role, tokens
                        )
                        logits_loaded = True
                    missing = sorted(ref_set - act_set)
                    unexpected = sorted(act_set - ref_set)
                    margin: float | None = None
                    if (
                        logits is not None
                        and missing
                        and unexpected
                        and logits.shape[1] > 0
                        and all(
                            0 <= index < logits.shape[1]
                            for index in [*missing, *unexpected]
                        )
                    ):
                        largest_unexpected = np.max(logits[token, unexpected])
                        smallest_missing = np.min(logits[token, missing])
                        diff = np.float32(largest_unexpected) - np.float32(
                            smallest_missing
                        )
                        margin = float(np.float32(np.abs(diff)))
                    classification = (
                        "near_tie"
                        if margin is not None and margin < near_tie_margin
                        else "gross"
                    )
                    if classification == "near_tie":
                        near_tie_flips += 1
                    else:
                        gross_flips += 1
                    message = (
                        f"routing_flip at token {token}: missing_indices={missing}, "
                        f"unexpected_indices={unexpected}, logit_margin={margin!r}, "
                        f"classification={classification}"
                    )
                    diagnostic = {
                        "output": TOPK_INDICES_ROLE,
                        "code": "routing_flip",
                        "token": token,
                        "missing_indices": missing,
                        "unexpected_indices": unexpected,
                        "logit_margin": margin,
                        "classification": classification,
                        "message": message,
                    }
                    diagnostics.append(diagnostic)
                    if first_failure is None:
                        first_failure = {
                            "output": TOPK_INDICES_ROLE,
                            "code": "routing_flip",
                            "token": token,
                            "missing_indices": missing,
                            "unexpected_indices": unexpected,
                            "logit_margin": margin,
                            "classification": classification,
                            "message": message,
                        }
                if fallback_order_changed:
                    order_changed_tokens.extend(fallback_order_changed)
                    order_changed_tokens.sort()

        metrics: dict[str, Any] = {
            "tokens_compared": tokens,
            "order_changed_tokens": order_changed_tokens,
            "order_changed_count": len(order_changed_tokens),
            "routing_flip_count": len(diagnostics),
            "near_tie_flip_count": near_tie_flips,
            "gross_flip_count": gross_flips,
            "evidence": {"order_changed_tokens": order_changed_tokens},
        }
        return ComparatorResult(
            status="pass" if not diagnostics else "fail",
            comparator=self.id,
            metrics=metrics,
            diagnostics=diagnostics,
            first_failure=first_failure,
        )


__all__ = [
    "TOPK_INDEX_SET_COMPARATOR_ID",
    "TOPK_INDICES_ROLE",
    "TopKIndexSetComparator",
    "gated_deltanet_reference",
    "moe_topk_route_combine_reference",
    "renormalize_topk_weights",
]
