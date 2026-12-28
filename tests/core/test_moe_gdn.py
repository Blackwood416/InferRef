"""0.13 M4 MoE and Gated DeltaNet contracts, references, comparator and scenario."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inferref.comparators import Artifact, ArtifactSet, run_comparator
from inferref.comparators.moe import (
    TOPK_INDEX_SET_COMPARATOR_ID,
    TopKIndexSetComparator,
    gated_deltanet_reference,
    moe_topk_route_combine_reference,
    renormalize_topk_weights,
)
from inferref.compare import compare_testcase
from inferref.comparison.schema import (
    ComparisonSpec,
    ComparisonSpecValidationError,
)
from inferref.scenario import run_scenario, validate_scenario
from inferref.tensor import codec
from inferref.testcase.requirements import derive_requirements

MOE_CONTRACT = "moe/topk-route-combine/v1"
GDN_CONTRACT = "recurrence/gated-deltanet/v1"


# -- helpers ---------------------------------------------------------------


def _write_tensor(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    codec.write_array(path, array)
    return path


def _metadata(path: Path) -> dict[str, Any]:
    return codec.read(path).to_metadata()


def _artifact_set(
    root: Path,
    indices: np.ndarray,
    *,
    logits: np.ndarray | None = None,
    index_dtype: str | None = None,
) -> ArtifactSet:
    root.mkdir(parents=True, exist_ok=True)
    indices_path = _write_tensor(
        root / "topk_indices.irtensor",
        np.asarray(indices, dtype=np.int32 if index_dtype is None else index_dtype),
    )
    artifacts: dict[str, Artifact] = {
        "topk_indices": Artifact("topk_indices", indices_path)
    }
    if logits is not None:
        logits_path = _write_tensor(
            root / "router_logits.irtensor", np.asarray(logits, dtype=np.float32)
        )
        artifacts["router_logits"] = Artifact("router_logits", logits_path)
    return artifacts


def _moe_arrays() -> tuple[np.ndarray, ...]:
    hidden_states = np.array([[1.0, -1.0], [0.5, 2.0]], dtype=np.float32)
    router_logits = np.array(
        [[1.0, 3.0, 2.0, 0.0], [2.0, 2.0, 0.5, 2.0]], dtype=np.float32
    )
    top_k = np.array([2], dtype=np.int32)
    norm_topk_prob = np.array([False], dtype=np.bool_)
    expert_outputs = np.array(
        [
            [[10.0, 20.0], [-10.0, -20.0]],
            [[1.0, 2.0], [3.0, 4.0]],
        ],
        dtype=np.float32,
    )
    return hidden_states, router_logits, top_k, norm_topk_prob, expert_outputs


# -- MoE reference semantics ------------------------------------------------


def test_moe_reference_matches_frozen_softmax_gather_combine_order() -> None:
    hidden, logits, top_k, norm, experts = _moe_arrays()

    reference = moe_topk_route_combine_reference(
        hidden, logits, top_k, norm, experts
    )
    assert reference["topk_indices"].dtype == np.int32
    assert reference["topk_weights"].dtype == np.float32
    assert reference["output"].dtype == np.float32
    # Token 1 has a three-way tie at logit 2.0; lower expert indices win.
    assert reference["topk_indices"].tolist() == [[1, 2], [0, 1]]
    np.testing.assert_allclose(
        reference["topk_weights"],
        np.array(
            [
                [0.64391428, 0.23688281],
                [0.31025740, 0.31025740],
            ],
            dtype=np.float32,
        ),
        rtol=0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        reference["output"],
        np.array(
            [
                [4.0703144, 8.140629],
                [1.2410296, 1.8615444],
            ],
            dtype=np.float32,
        ),
        rtol=0,
        atol=1e-5,
    )


def test_moe_reference_norm_topk_prob_true_and_tie_break() -> None:
    hidden, logits, top_k, _, experts = _moe_arrays()
    reference = moe_topk_route_combine_reference(
        hidden,
        logits,
        top_k,
        np.array([True], dtype=np.bool_),
        experts,
    )
    assert reference["topk_indices"].tolist() == [[1, 2], [0, 1]]
    np.testing.assert_allclose(
        reference["topk_weights"],
        np.array(
            [
                [0.73105860, 0.26894140],
                [0.5, 0.5],
            ],
            dtype=np.float32,
        ),
        rtol=0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        reference["output"],
        np.array(
            [
                [4.6211720, 9.2423440],
                [2.0, 3.0],
            ],
            dtype=np.float32,
        ),
        rtol=0,
        atol=1e-5,
    )
    # A lower-index tie among equal top logits selects the lower indices.
    tie_logits = np.array([[2.0, 2.0, 2.0, 1.0]], dtype=np.float32)
    tie_experts = np.array([[[1.0], [2.0]]], dtype=np.float32)
    tie = moe_topk_route_combine_reference(
        np.zeros((1, 1), dtype=np.float32),
        tie_logits,
        np.array([2], dtype=np.int32),
        np.array([False], dtype=np.bool_),
        tie_experts,
    )
    assert tie["topk_indices"].tolist() == [[0, 1]]


def test_moe_reference_zero_sum_renormalization_returns_zero_not_nan() -> None:
    weights = np.zeros((2, 2), dtype=np.float32)
    normalized = renormalize_topk_weights(weights)
    assert normalized.dtype == np.float32
    np.testing.assert_array_equal(normalized, np.zeros((2, 2), dtype=np.float32))
    assert not np.isnan(normalized).any()

    mixed = np.array([[0.0, 0.0], [2.0, 2.0]], dtype=np.float32)
    normalized_mixed = renormalize_topk_weights(mixed)
    np.testing.assert_array_equal(
        normalized_mixed,
        np.array([[0.0, 0.0], [0.5, 0.5]], dtype=np.float32),
    )


def test_moe_reference_validates_scalar_ranges_and_shapes() -> None:
    hidden, logits, top_k, norm, experts = _moe_arrays()
    with pytest.raises(ValueError, match="top_k must be in"):
        moe_topk_route_combine_reference(
            hidden, logits, np.array([0], dtype=np.int32), norm, experts
        )
    with pytest.raises(ValueError, match="top_k must be in"):
        moe_topk_route_combine_reference(
            hidden, logits, np.array([5], dtype=np.int32), norm, experts
        )
    with pytest.raises(ValueError, match="top_k"):
        moe_topk_route_combine_reference(
            hidden, logits, np.array([1.0], dtype=np.float32), norm, experts
        )
    with pytest.raises(ValueError, match="norm_topk_prob"):
        moe_topk_route_combine_reference(
            hidden, logits, top_k, np.array([2], dtype=np.int32), experts
        )
    with pytest.raises(ValueError, match="expert_outputs.shape\\[1\\]"):
        moe_topk_route_combine_reference(
            hidden,
            logits,
            np.array([3], dtype=np.int32),
            norm,
            experts,
        )


# -- topk/index-set/v1 comparator -------------------------------------------


def test_comparator_order_only_change_passes_with_evidence(tmp_path: Path) -> None:
    comp = TopKIndexSetComparator()
    reference = _artifact_set(
        tmp_path / "ref",
        np.array([[0, 1], [1, 2]], dtype=np.int32),
        logits=np.array([[2.0, 1.0, 0.5], [0.1, 2.0, 1.0]], dtype=np.float32),
    )
    actual = _artifact_set(
        tmp_path / "act",
        np.array([[1, 0], [1, 2]], dtype=np.int32),
        logits=np.array([[2.0, 1.0, 0.5], [0.1, 2.0, 1.0]], dtype=np.float32),
    )
    result = comp.compare(reference, actual)
    assert result.passed is True
    assert result.status == "pass"
    assert result.comparator == TOPK_INDEX_SET_COMPARATOR_ID
    assert result.metrics["order_changed_tokens"] == [0]
    assert result.metrics["evidence"]["order_changed_tokens"] == [0]
    assert result.diagnostics == []
    assert result.first_failure is None


def test_comparator_near_tie_routing_flip_emits_margin_evidence(
    tmp_path: Path,
) -> None:
    comp = TopKIndexSetComparator()
    logits = np.array([[2.0, 1.005, 1.0, 0.0]], dtype=np.float32)
    reference = _artifact_set(
        tmp_path / "ref", np.array([[0, 1]], dtype=np.int32), logits=logits
    )
    actual = _artifact_set(
        tmp_path / "act", np.array([[0, 2]], dtype=np.int32), logits=logits
    )
    result = comp.compare(reference, actual, config={"near_tie_margin": 0.01})
    assert result.passed is False
    assert result.status == "fail"
    assert len(result.diagnostics) == 1
    diag = result.diagnostics[0]
    assert diag["code"] == "routing_flip"
    assert diag["token"] == 0
    assert diag["missing_indices"] == [1]
    assert diag["unexpected_indices"] == [2]
    assert diag["classification"] == "near_tie"
    expected_margin = float(
        np.float32(np.abs(np.float32(logits[0, 2]) - np.float32(logits[0, 1])))
    )
    assert diag["logit_margin"] == expected_margin
    assert expected_margin < 0.01
    assert "routing_flip" in result.first_failure["message"]
    assert "token 0" in result.first_failure["message"]
    assert "near_tie" in result.first_failure["message"]
    assert str(expected_margin) in result.first_failure["message"]


def test_comparator_gross_index_bug_is_not_classified_near_tie(
    tmp_path: Path,
) -> None:
    comp = TopKIndexSetComparator()
    logits = np.array([[2.0, 1.0, 0.5, 0.0]], dtype=np.float32)
    reference = _artifact_set(
        tmp_path / "ref", np.array([[0, 1]], dtype=np.int32), logits=logits
    )
    actual = _artifact_set(
        tmp_path / "act", np.array([[0, 2]], dtype=np.int32), logits=logits
    )
    result = comp.compare(reference, actual)
    assert result.passed is False
    diag = result.diagnostics[0]
    assert diag["classification"] == "gross"
    assert diag["logit_margin"] == pytest.approx(0.5)
    assert "gross" in result.first_failure["message"]


def test_comparator_null_margin_when_logits_unavailable(tmp_path: Path) -> None:
    comp = TopKIndexSetComparator()
    reference = _artifact_set(
        tmp_path / "ref", np.array([[0, 1]], dtype=np.int32), logits=None
    )
    actual = _artifact_set(
        tmp_path / "act", np.array([[0, 2]], dtype=np.int32), logits=None
    )
    result = comp.compare(reference, actual)
    assert result.passed is False
    diag = result.diagnostics[0]
    assert diag["logit_margin"] is None
    assert diag["classification"] == "gross"
    assert "logit_margin=None" in result.first_failure["message"]


def test_comparator_accepts_int64_indices_and_custom_logits_role(
    tmp_path: Path,
) -> None:
    comp = TopKIndexSetComparator()
    logits = np.array([[2.0, 1.0, 1.0, 0.0]], dtype=np.float32)
    ref_dir = tmp_path / "ref"
    act_dir = tmp_path / "act"
    ref_indices = _write_tensor(
        ref_dir / "topk_indices.irtensor", np.array([[0, 1]], dtype=np.int64)
    )
    act_indices = _write_tensor(
        act_dir / "topk_indices.irtensor", np.array([[0, 2]], dtype=np.int64)
    )
    custom_ref = _write_tensor(
        ref_dir / "custom_logits.irtensor", logits
    )
    custom_act = _write_tensor(
        act_dir / "custom_logits.irtensor", logits
    )
    reference: ArtifactSet = {
        "topk_indices": Artifact("topk_indices", ref_indices),
        "custom_logits": Artifact("custom_logits", custom_ref),
    }
    actual: ArtifactSet = {
        "topk_indices": Artifact("topk_indices", act_indices),
        "custom_logits": Artifact("custom_logits", custom_act),
    }
    result = comp.compare(
        reference,
        actual,
        config={"logits_role": "custom_logits", "near_tie_margin": 0.0},
    )
    assert result.passed is False
    diag = result.diagnostics[0]
    assert diag["logit_margin"] == 0.0
    # margin == near_tie_margin is gross (strictly less is near_tie).
    assert diag["classification"] == "gross"


def test_comparator_invalid_config_fails_closed(tmp_path: Path) -> None:
    comp = TopKIndexSetComparator()
    for config in (
        {"unknown": 1},
        {"logits_role": 5},
        {"near_tie_margin": -0.01},
        {"near_tie_margin": float("nan")},
        {"near_tie_margin": float("inf")},
        {"near_tie_margin": "0.01"},
        ["not", "a", "dict"],
    ):
        with pytest.raises(ValueError, match="comparator_config_invalid"):
            comp.validate_config(config)  # type: ignore[arg-type]

    with pytest.raises(
        ComparisonSpecValidationError, match="invalid_comparison_config"
    ):
        ComparisonSpec(
            comparator="tensor/numeric/v1",
            outputs={
                "topk_indices": {
                    "comparator": TOPK_INDEX_SET_COMPARATOR_ID,
                    "config": {"unknown": 1},
                }
            },
        ).validate()

    ref = _artifact_set(
        tmp_path / "ref", np.array([[0, 1]], dtype=np.int32)
    )
    result = run_comparator(
        TOPK_INDEX_SET_COMPARATOR_ID,
        ref,
        ref,
        config={"near_tie_margin": -1.0},
    )
    assert result.status == "error"
    assert "comparator_config_invalid" in result.first_failure["message"]


def test_compare_per_output_dispatches_topk_index_set(tmp_path: Path) -> None:
    hidden, logits, top_k, norm, experts = _moe_arrays()
    reference = moe_topk_route_combine_reference(
        hidden, logits, top_k, norm, experts
    )

    case_root = tmp_path / "moe_case"
    case_root.mkdir()
    input_payloads = {
        "hidden_states": hidden,
        "router_logits": logits,
        "top_k": top_k,
        "norm_topk_prob": norm,
        "expert_outputs": experts,
    }
    output_payloads = {
        "output": reference["output"],
        "topk_indices": reference["topk_indices"],
        "topk_weights": reference["topk_weights"],
    }
    inputs = []
    outputs = []
    values = []
    value_id = 1
    for name, array in input_payloads.items():
        path = _write_tensor(case_root / "inputs" / f"{name}.irtensor", array)
        metadata = _metadata(path)
        inputs.append(
            {
                "name": name,
                "value_id": value_id,
                "payload": f"inputs/{name}.irtensor",
                **metadata,
            }
        )
        values.append({"id": value_id, **metadata})
        value_id += 1
    for name, array in output_payloads.items():
        path = _write_tensor(case_root / "reference" / f"{name}.irtensor", array)
        metadata = _metadata(path)
        outputs.append(
            {
                "name": name,
                "value_id": value_id,
                "payload": f"reference/{name}.irtensor",
                **metadata,
            }
        )
        values.append({"id": value_id, **metadata})
        value_id += 1

    manifest: dict[str, Any] = {
        "format": "inferref-testcase",
        "format_version": "0.3",
        "name": "moe-topk-case",
        "reproducible": True,
        "inputs": inputs,
        "outputs": outputs,
        "nodes": [],
        "values": values,
        "contracts": [MOE_CONTRACT],
        "comparison": {
            "format": "inferref-comparison",
            "format_version": "0.1",
            "comparator": "tensor/numeric/v1",
            "outputs": {
                "topk_indices": {
                    "comparator": TOPK_INDEX_SET_COMPARATOR_ID,
                    "config": {"near_tie_margin": 0.01},
                }
            },
        },
    }
    manifest["requirements"] = derive_requirements(manifest)
    (case_root / "testcase.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    engine_root = tmp_path / "moe_engine"
    engine_root.mkdir()
    _write_tensor(engine_root / "output.irtensor", reference["output"])
    _write_tensor(engine_root / "topk_weights.irtensor", reference["topk_weights"])
    # Routing flip in token 0: expert 1 replaced by expert 2.
    flipped = np.array([[1, 3], [0, 1]], dtype=np.int32)
    _write_tensor(engine_root / "topk_indices.irtensor", flipped)

    report = compare_testcase(case_root, engine_root)
    assert report.status == "fail"
    topk_comparison = next(
        comparison
        for comparison in report.comparisons
        if comparison.name == "topk_indices"
    )
    assert topk_comparison.status == "fail"
    assert "routing_flip" in topk_comparison.message
    assert "token 0" in topk_comparison.message
    routing = topk_comparison.diagnostics[0]
    assert routing["code"] == "routing_flip"
    assert routing["classification"] == "gross"
    assert routing["logit_margin"] == pytest.approx(2.0)
    output_comparison = next(
        comparison
        for comparison in report.comparisons
        if comparison.name == "output"
    )
    assert output_comparison.status == "pass"

    # Order-only change passes the index-set check.
    _write_tensor(
        engine_root / "topk_indices.irtensor",
        np.array([[2, 1], [0, 1]], dtype=np.int32),
    )
    order_report = compare_testcase(case_root, engine_root)
    order_comparison = next(
        comparison
        for comparison in order_report.comparisons
        if comparison.name == "topk_indices"
    )
    assert order_comparison.status == "pass"

    # A near-tie flip carries the reference router-logit margin and classification.
    near_logits = logits.copy()
    near_logits[0] = np.array([1.0, 3.0, 2.995, 2.99], dtype=np.float32)
    _write_tensor(case_root / "inputs" / "router_logits.irtensor", near_logits)
    _write_tensor(engine_root / "topk_indices.irtensor", flipped)
    near_report = compare_testcase(case_root, engine_root)
    near_comparison = next(
        comparison
        for comparison in near_report.comparisons
        if comparison.name == "topk_indices"
    )
    near_routing = near_comparison.diagnostics[0]
    assert near_routing["classification"] == "near_tie"
    assert near_routing["logit_margin"] == pytest.approx(0.005, abs=1e-6)

    # Duplicate/subset candidate indices must not raise when logits are loaded.
    _write_tensor(
        engine_root / "topk_indices.irtensor",
        np.array([[1, 1], [0, 1]], dtype=np.int32),
    )
    duplicate_report = compare_testcase(case_root, engine_root)
    duplicate_comparison = next(
        comparison
        for comparison in duplicate_report.comparisons
        if comparison.name == "topk_indices"
    )
    assert duplicate_comparison.status == "fail"
    duplicate_routing = duplicate_comparison.diagnostics[0]
    assert duplicate_routing["classification"] == "gross"
    assert duplicate_routing["logit_margin"] is None
    assert duplicate_routing["missing_indices"] == [2]
    assert duplicate_routing["unexpected_indices"] == []


def _lexsort_moe_oracle(
    hidden_states: np.ndarray,
    router_logits: np.ndarray,
    top_k: int,
    norm_topk_prob: bool,
    expert_outputs: np.ndarray,
) -> dict[str, np.ndarray]:
    logits32 = np.asarray(router_logits, dtype=np.float32)
    experts32 = np.asarray(expert_outputs, dtype=np.float32)
    tokens, experts_count = logits32.shape
    hidden_size = hidden_states.shape[1]
    indices = np.empty((tokens, top_k), dtype=np.int32)
    for token in range(tokens):
        order = np.lexsort(
            (np.arange(experts_count, dtype=np.int64), -logits32[token])
        )
        indices[token] = order[:top_k].astype(np.int32)
    row_max = np.max(logits32, axis=1, keepdims=True)
    with np.errstate(invalid="ignore"):
        shifted = logits32 - row_max
    exponentials = np.exp(shifted).astype(np.float32)
    denominator = np.sum(exponentials, axis=1, keepdims=True, dtype=np.float32)
    probabilities = (exponentials / denominator).astype(np.float32)
    weights = np.take_along_axis(probabilities, indices, axis=1).astype(np.float32)
    if norm_topk_prob:
        weights = renormalize_topk_weights(weights)
    combined = np.zeros((tokens, hidden_size), dtype=np.float32)
    for slot in range(top_k):
        contribution = (
            weights[:, slot : slot + 1].astype(np.float32)
            * experts32[:, slot, :].astype(np.float32)
        ).astype(np.float32)
        combined = (combined + contribution).astype(np.float32)
    return {
        "output": combined.astype(np.float32),
        "topk_indices": indices,
        "topk_weights": weights.astype(np.float32),
    }


def _python_comparator_oracle(
    ref_data: np.ndarray,
    act_data: np.ndarray,
    logits: np.ndarray | None,
    *,
    near_tie_margin: float = 0.01,
) -> dict[str, Any]:
    tokens = int(ref_data.shape[0])
    diagnostics: list[dict[str, Any]] = []
    first_failure: dict[str, Any] | None = None
    order_changed_tokens: list[int] = []
    near_tie_flips = 0
    gross_flips = 0
    for token in range(tokens):
        ref_row = [int(value) for value in ref_data[token]]
        act_row = [int(value) for value in act_data[token]]
        ref_set = set(ref_row)
        act_set = set(act_row)
        if ref_set == act_set:
            if ref_row != act_row:
                order_changed_tokens.append(token)
            continue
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
            diff = np.float32(largest_unexpected) - np.float32(smallest_missing)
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
            "output": "topk_indices",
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
            first_failure = dict(diagnostic)
    return {
        "status": "pass" if not diagnostics else "fail",
        "metrics": {
            "tokens_compared": tokens,
            "order_changed_tokens": order_changed_tokens,
            "order_changed_count": len(order_changed_tokens),
            "routing_flip_count": len(diagnostics),
            "near_tie_flip_count": near_tie_flips,
            "gross_flip_count": gross_flips,
            "evidence": {"order_changed_tokens": order_changed_tokens},
        },
        "diagnostics": diagnostics,
        "first_failure": first_failure,
    }


@pytest.mark.parametrize("norm_topk_prob", [False, True])
def test_moe_reference_vectorized_matches_lexsort_oracle_on_edge_cases(
    norm_topk_prob: bool,
) -> None:
    logits = np.array(
        [
            # Exact ties across all experts
            [1.5, 1.5, 1.5, 1.5, 1.5, 1.5],
            # Signed zeros: -0.0 and +0.0 must tie-break by lower index
            [-0.0, 0.0, -0.0, 0.0, -1.0, -2.0],
            [0.0, -0.0, 0.0, -0.0, 0.0, -0.0],
            # +inf and -inf with ties
            [np.inf, 1.0, np.inf, -np.inf, -np.inf, 0.0],
            [-np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf],
            # NaNs mixed with finite values and multiple NaNs
            [np.nan, 2.0, np.nan, 2.0, -np.inf, np.inf],
            [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            # Negative values and close ties
            [-3.0, -1.0, -1.0, -2.0, -1.0, -4.0],
        ],
        dtype=np.float32,
    )
    rng = np.random.default_rng(12345)
    random_logits = rng.standard_normal((16, 6), dtype=np.float32)
    all_logits = np.concatenate([logits, random_logits], axis=0)
    tokens = all_logits.shape[0]
    top_k = 4
    hidden_size = 5
    hidden = rng.standard_normal((tokens, hidden_size), dtype=np.float32)
    experts = rng.standard_normal((tokens, top_k, hidden_size), dtype=np.float32)

    actual = moe_topk_route_combine_reference(
        hidden,
        all_logits,
        np.array([top_k], dtype=np.int32),
        np.array([norm_topk_prob], dtype=np.bool_),
        experts,
    )
    expected = _lexsort_moe_oracle(
        hidden, all_logits, top_k, norm_topk_prob, experts
    )

    np.testing.assert_array_equal(actual["topk_indices"], expected["topk_indices"])
    np.testing.assert_array_equal(actual["topk_weights"], expected["topk_weights"])
    np.testing.assert_array_equal(actual["output"], expected["output"])


@pytest.mark.parametrize(
    "case_name",
    [
        "exact_match",
        "order_only",
        "sparse_flips",
        "dense_flips",
        "duplicate_indices",
    ],
)
def test_comparator_vectorized_parity_against_python_oracle(
    tmp_path: Path, case_name: str
) -> None:
    rng = np.random.default_rng(7)
    tokens, k_count, experts = 32, 4, 16
    logits = rng.standard_normal((tokens, experts), dtype=np.float32)
    ref_idx = np.argsort(-logits, axis=1, kind="stable")[:, :k_count].astype(
        np.int32
    )

    if case_name == "exact_match":
        act_idx = ref_idx.copy()
    elif case_name == "order_only":
        act_idx = ref_idx.copy()
        act_idx[::2] = act_idx[::2, ::-1]
        act_idx[1::4] = np.roll(act_idx[1::4], 1, axis=1)
    elif case_name == "sparse_flips":
        act_idx = ref_idx.copy()
        # Token 3: near-tie flip
        logits[3] = np.linspace(0.0, 1.0, experts, dtype=np.float32)
        logits[3, 0] = 5.0
        logits[3, 1] = 4.0
        logits[3, 2] = 3.0
        logits[3, 3] = 2.004
        logits[3, 4] = 2.0
        ref_idx[3] = np.array([0, 1, 2, 3], dtype=np.int32)
        act_idx[3] = np.array([0, 1, 2, 4], dtype=np.int32)
        # Token 17: gross flip
        act_idx[17, -1] = (act_idx[17, -1] + 5) % experts
        # Token 25: order-only change
        act_idx[25] = ref_idx[25, ::-1]
    elif case_name == "dense_flips":
        act_idx = (ref_idx + 1) % experts
    else:  # duplicate_indices
        ref_idx = np.array(
            [
                [1, 1, 2, 3],  # exact match with duplicate
                [1, 1, 2, 3],  # equal set, different multiplicity -> order_changed
                [1, 2, 2, 3],  # equal set, different multiplicity -> order_changed
                [1, 1, 2, 2],  # routing flip with duplicates
                [0, 1, 2, 3],  # candidate has duplicates -> routing flip
                [0, 0, 0, 0],  # exact match all identical
                [2, 2, 1, 1],  # equal set reordered -> order_changed
                [3, 2, 1, 0],  # non-dup order-only
            ],
            dtype=np.int32,
        )
        act_idx = np.array(
            [
                [1, 1, 2, 3],
                [1, 2, 2, 3],
                [3, 2, 1, 1],
                [1, 1, 2, 4],
                [0, 1, 2, 2],
                [0, 0, 0, 0],
                [1, 2, 1, 2],
                [0, 1, 2, 3],
            ],
            dtype=np.int32,
        )
        logits = logits[: ref_idx.shape[0]]

    comp = TopKIndexSetComparator()
    reference = _artifact_set(tmp_path / case_name / "ref", ref_idx, logits=logits)
    actual = _artifact_set(tmp_path / case_name / "act", act_idx, logits=logits)
    result = comp.compare(reference, actual, config={"near_tie_margin": 0.01})
    expected = _python_comparator_oracle(
        ref_idx, act_idx, logits, near_tie_margin=0.01
    )

    assert result.status == expected["status"]
    assert result.metrics == expected["metrics"]
    assert result.diagnostics == expected["diagnostics"]
    assert result.first_failure == expected["first_failure"]


def test_comparator_preserves_ascending_token_order_when_interleaved(
    tmp_path: Path,
) -> None:
    # Interleave:
    # token 0: exact match
    # token 1: non-dup order-only change
    # token 2: duplicate-index routing flip (first_failure)
    # token 3: duplicate-index order-only change ([1, 1, 2] == [1, 2, 2] as set)
    # token 4: non-dup order-only change
    # token 5: non-dup routing flip
    # token 6: duplicate-index order-only change
    # token 7: non-dup order-only change
    ref_idx = np.array(
        [
            [0, 1, 2],
            [0, 1, 2],
            [1, 1, 2],
            [1, 1, 2],
            [2, 3, 4],
            [0, 1, 2],
            [3, 4, 4],
            [4, 5, 6],
        ],
        dtype=np.int32,
    )
    act_idx = np.array(
        [
            [0, 1, 2],
            [2, 1, 0],
            [1, 1, 3],
            [1, 2, 2],
            [4, 2, 3],
            [0, 1, 5],
            [4, 3, 3],
            [6, 5, 4],
        ],
        dtype=np.int32,
    )
    logits = np.arange(ref_idx.shape[0] * 8, dtype=np.float32).reshape(
        ref_idx.shape[0], 8
    )

    comp = TopKIndexSetComparator()
    reference = _artifact_set(tmp_path / "ref", ref_idx, logits=logits)
    actual = _artifact_set(tmp_path / "act", act_idx, logits=logits)
    result = comp.compare(reference, actual)
    expected = _python_comparator_oracle(ref_idx, act_idx, logits)

    assert result.metrics["order_changed_tokens"] == [1, 3, 4, 6, 7]
    assert result.metrics["evidence"]["order_changed_tokens"] == [1, 3, 4, 6, 7]
    assert [diag["token"] for diag in result.diagnostics] == [2, 5]
    assert result.first_failure is not None
    assert result.first_failure["token"] == 2
    assert result.status == expected["status"]
    assert result.metrics == expected["metrics"]
    assert result.diagnostics == expected["diagnostics"]
    assert result.first_failure == expected["first_failure"]


# -- Gated DeltaNet reference and injected bugs -----------------------------


def _gdn_arrays() -> tuple[np.ndarray, ...]:
    q = np.array([[[1.0, 0.5]]], dtype=np.float32)
    k = np.array([[[0.5, -1.0]]], dtype=np.float32)
    v = np.array([[[2.0, -1.0]]], dtype=np.float32)
    decay = np.array([[0.75]], dtype=np.float32)
    beta = np.array([[0.5]], dtype=np.float32)
    state_in = np.array([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=np.float32)
    return q, k, v, decay, beta, state_in


def test_gated_deltanet_reference_matches_frozen_equation() -> None:
    q, k, v, decay, beta, state_in = _gdn_arrays()
    result = gated_deltanet_reference(q, k, v, decay, beta, state_in)
    assert result["output"].dtype == np.float32
    assert result["state_out"].dtype == np.float32
    assert result["output"].shape == (1, 1, 2)
    assert result["state_out"].shape == (1, 1, 2, 2)
    np.testing.assert_array_equal(
        result["output"], np.array([[[1.875, 3.0]]], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        result["state_out"],
        np.array([[[[1.875, 2.0], [0.0, 2.0]]]], dtype=np.float32),
    )

    # Single cast to float16: compute in float32, cast once.
    half = gated_deltanet_reference(
        q.astype(np.float16),
        k.astype(np.float16),
        v.astype(np.float16),
        decay.astype(np.float16),
        beta.astype(np.float16),
        state_in.astype(np.float16),
    )
    assert half["output"].dtype == np.float16
    assert half["state_out"].dtype == np.float16
    np.testing.assert_array_equal(
        half["output"], result["output"].astype(np.float16)
    )
    np.testing.assert_array_equal(
        half["state_out"], result["state_out"].astype(np.float16)
    )


def _gdn_buggy(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    decay: np.ndarray,
    beta: np.ndarray,
    state_in: np.ndarray,
    bug: str,
) -> dict[str, np.ndarray]:
    q32 = q.astype(np.float32)
    k32 = k.astype(np.float32)
    v32 = v.astype(np.float32)
    decay32 = decay.astype(np.float32)
    beta32 = beta.astype(np.float32)
    state32 = state_in.astype(np.float32)
    pred = np.sum(k32[..., :, None] * state32, axis=2, dtype=np.float32)
    if bug == "delta_sign":
        delta = (beta32[..., None] * (pred - v32)).astype(np.float32)
    else:
        delta = (beta32[..., None] * (v32 - pred)).astype(np.float32)
    outer = (k32[..., :, None] * delta[..., None, :]).astype(np.float32)
    if bug == "missing_decay":
        state_out = outer.astype(np.float32)
    else:
        state_out = (
            decay32[..., None, None] * state32 + outer
        ).astype(np.float32)
    output = np.sum(q32[..., :, None] * state_out, axis=2, dtype=np.float32)
    return {"output": output, "state_out": state_out}


@pytest.mark.parametrize("bug", ["missing_decay", "delta_sign"])
def test_gated_deltanet_injected_bugs_detected_by_numeric_comparator(
    tmp_path: Path, bug: str
) -> None:
    q, k, v, decay, beta, state_in = _gdn_arrays()
    reference = gated_deltanet_reference(q, k, v, decay, beta, state_in)
    buggy = _gdn_buggy(q, k, v, decay, beta, state_in, bug)

    ref_set: ArtifactSet = {}
    bug_set: ArtifactSet = {}
    for role in ("output", "state_out"):
        ref_path = _write_tensor(
            tmp_path / "ref" / f"{role}.irtensor", reference[role]
        )
        bug_path = _write_tensor(
            tmp_path / "bug" / f"{role}.irtensor", buggy[role]
        )
        ref_set[role] = Artifact(role, ref_path)
        bug_set[role] = Artifact(role, bug_path)

    result = run_comparator("tensor/numeric/v1", ref_set, bug_set)
    assert result.passed is False
    assert result.status == "fail"
    assert result.comparator == "tensor/numeric/v1"
    assert result.first_failure is not None
    mismatched = {diag["output"] for diag in result.diagnostics}
    assert mismatched
    assert "state_out" in mismatched

    # The exact reference passes against itself.
    self_result = run_comparator("tensor/numeric/v1", ref_set, ref_set)
    assert self_result.passed is True


# -- GDN scenario state-carry ------------------------------------------------


def _gdn_testcase(
    root: Path,
    *,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    decay: np.ndarray,
    beta: np.ndarray,
    state_in: np.ndarray,
    dtype: str | None = None,
) -> None:
    reference = gated_deltanet_reference(
        q, k, v, decay, beta, state_in, dtype=dtype
    )
    root.mkdir(parents=True, exist_ok=True)
    payloads = {
        "q": q,
        "k": k,
        "v": v,
        "decay": decay,
        "beta": beta,
        "state_in": state_in,
    }
    inputs = []
    values = []
    value_id = 1
    for name, array in payloads.items():
        path = _write_tensor(root / "inputs" / f"{name}.irtensor", array)
        metadata = _metadata(path)
        inputs.append(
            {
                "name": name,
                "value_id": value_id,
                "payload": f"inputs/{name}.irtensor",
                **metadata,
            }
        )
        values.append({"id": value_id, **metadata})
        value_id += 1
    outputs = []
    for name in ("output", "state_out"):
        path = _write_tensor(
            root / "reference" / f"{name}.irtensor", reference[name]
        )
        metadata = _metadata(path)
        outputs.append(
            {
                "name": name,
                "value_id": value_id,
                "payload": f"reference/{name}.irtensor",
                **metadata,
            }
        )
        values.append({"id": value_id, **metadata})
        value_id += 1
    manifest: dict[str, Any] = {
        "format": "inferref-testcase",
        "format_version": "0.2",
        "name": root.name,
        "reproducible": True,
        "inputs": inputs,
        "outputs": outputs,
        "nodes": [],
        "values": values,
        "contracts": [GDN_CONTRACT],
    }
    manifest["requirements"] = derive_requirements(manifest)
    (root / "testcase.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


GDN_ENGINE = r'''
import json
import os
import sys
from pathlib import Path

import numpy as np

from inferref.tensor import codec


def main() -> int:
    testcase = Path(sys.argv[1])
    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((testcase / "testcase.json").read_text(encoding="utf-8"))
    inputs = {
        entry["name"]: entry
        for entry in manifest.get("inputs", [])
        if isinstance(entry, dict)
    }

    def load(name: str) -> np.ndarray:
        return codec.read(testcase / inputs[name]["payload"]).data

    q = load("q")
    k = load("k")
    v = load("v")
    decay = load("decay")
    beta = load("beta")
    state = load("state_in")
    q32 = q.astype(np.float32)
    k32 = k.astype(np.float32)
    v32 = v.astype(np.float32)
    decay32 = decay.astype(np.float32)
    beta32 = beta.astype(np.float32)
    state32 = state.astype(np.float32)
    pred = np.sum(k32[..., :, None] * state32, axis=2, dtype=np.float32)
    delta = (beta32[..., None] * (v32 - pred)).astype(np.float32)
    outer = (k32[..., :, None] * delta[..., None, :]).astype(np.float32)
    state_out = (
        decay32[..., None, None] * state32 + outer
    ).astype(np.float32)
    out = np.sum(q32[..., :, None] * state_out, axis=2, dtype=np.float32)
    if q.dtype == np.float16:
        out = out.astype(np.float16)
        state_out = state_out.astype(np.float16)
    codec.write_array(output / "output.irtensor", np.ascontiguousarray(out))
    codec.write_array(
        output / "state_out.irtensor", np.ascontiguousarray(state_out)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _gdn_scenario(
    tmp_path: Path,
    *,
    step1_dv: int = 2,
    step1_dtype: str = "float32",
) -> Path:
    scenario = tmp_path / "gdn_scenario"
    scenario.mkdir()
    q0, k0, v0, decay0, beta0, state0 = _gdn_arrays()
    step0_reference = gated_deltanet_reference(
        q0, k0, v0, decay0, beta0, state0
    )
    state1 = step0_reference["state_out"]

    # Step 1 uses the carried state; variants change its declared shape/dtype.
    if step1_dv == 2:
        q1 = np.array([[[0.5, 1.0]]], dtype=np.float32)
        k1 = np.array([[[-0.25, 0.75]]], dtype=np.float32)
        v1 = np.array([[[1.0, 0.5]]], dtype=np.float32)
        decay1 = np.array([[0.5]], dtype=np.float32)
        beta1 = np.array([[0.25]], dtype=np.float32)
        state1_embedded = state1
    else:
        q1 = np.array([[[0.5, 1.0]]], dtype=np.float32)
        k1 = np.array([[[-0.25, 0.75]]], dtype=np.float32)
        v1 = np.array([[[1.0, 0.5, 0.25]]], dtype=np.float32)
        decay1 = np.array([[0.5]], dtype=np.float32)
        beta1 = np.array([[0.25]], dtype=np.float32)
        state1_embedded = np.ones((1, 1, 2, 3), dtype=np.float32)
    if step1_dtype == "float16":
        q1 = q1.astype(np.float16)
        k1 = k1.astype(np.float16)
        v1 = v1.astype(np.float16)
        decay1 = decay1.astype(np.float16)
        beta1 = beta1.astype(np.float16)
        state1_embedded = state1_embedded.astype(np.float16)

    _gdn_testcase(
        scenario / "cases" / "step0",
        q=q0,
        k=k0,
        v=v0,
        decay=decay0,
        beta=beta0,
        state_in=state0,
    )
    _gdn_testcase(
        scenario / "cases" / "step1",
        q=q1,
        k=k1,
        v=v1,
        decay=decay1,
        beta=beta1,
        state_in=state1_embedded,
    )
    _write_tensor(scenario / "inputs" / "initial_state.irtensor", state0)
    manifest = {
        "format": "inferref-scenario",
        "format_version": "0.1",
        "id": "gdn-chain",
        "description": "Two-step Gated DeltaNet state carry",
        "inputs": {"initial_state": {"kind": "tensor"}},
        "state": {
            "gdn": {
                "kind": "tensor",
                "init": "scenario.inputs.initial_state",
            }
        },
        "steps": [
            {
                "id": "step0",
                "testcase": "cases/step0",
                "bindings": {
                    "inputs": {"state_in": "scenario.inputs.initial_state"},
                    "outputs": {"state_out": "state.gdn"},
                },
            },
            {
                "id": "step1",
                "testcase": "cases/step1",
                "bindings": {
                    "inputs": {"state_in": "state.gdn"},
                    "outputs": {"state_out": "state.gdn"},
                },
            },
        ],
    }
    (scenario / "scenario.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return scenario


def _gdn_adapter(tmp_path: Path) -> Path:
    engine_path = tmp_path / "gdn_engine.py"
    engine_path.write_text(GDN_ENGINE, encoding="utf-8")
    adapter = {
        "format": "inferref-engine-adapter",
        "format_version": "0.2",
        "name": "gdn-copy",
        "target_device": "cpu",
        "capabilities": {
            "device_types": ["cpu"],
            "dtypes": ["float32", "float16"],
            "max_rank": 4,
            "features": ["multiple_outputs"],
            "contracts": [GDN_CONTRACT],
        },
        "command": ["{python}", str(engine_path), "{testcase}", "{output}"],
    }
    path = tmp_path / "adapter.json"
    path.write_text(json.dumps(adapter), encoding="utf-8")
    return path


def test_gdn_two_step_scenario_state_carry_succeeds(tmp_path: Path) -> None:
    scenario = _gdn_scenario(tmp_path)
    validation = validate_scenario(scenario)
    assert validation["status"] == "pass"
    assert validation["schema_valid"] is True
    assert validation["runnable"] is True

    report = run_scenario(
        scenario,
        _gdn_adapter(tmp_path),
        tmp_path / "runs",
        state_mode="engine",
        compare_state=True,
    )
    assert report["status"] == "pass"
    assert report["accepted"] is True
    assert [step["id"] for step in report["steps"]] == ["step0", "step1"]
    assert [step["status"] for step in report["steps"]] == ["pass", "pass"]
    assert [step["state_status"] for step in report["steps"]] == ["ok", "ok"]


@pytest.mark.parametrize(
    ("kwargs", "expected_message"),
    [
        ({"step1_dv": 3}, "state_in"),
        ({"step1_dtype": "float16"}, "dtypes must match"),
    ],
)
def test_gdn_wrong_carried_state_shape_or_dtype_fails_validation(
    tmp_path: Path, kwargs: dict[str, Any], expected_message: str
) -> None:
    scenario = _gdn_scenario(tmp_path, **kwargs)
    report = run_scenario(
        scenario,
        _gdn_adapter(tmp_path),
        tmp_path / "runs",
        state_mode="engine",
        compare_state=True,
    )
    assert report["status"] in ("fail", "error")
    assert report["accepted"] is False
    assert report["steps"][0]["status"] == "pass"
    step1 = report["steps"][1]
    assert step1["id"] == "step1"
    assert step1["status"] == "error"
    assert step1["run"]["status"] == "validation_error"
    message = step1["run"]["error"]["message"]
    assert GDN_CONTRACT in message
    assert expected_message in message


# -- no-Torch core path ------------------------------------------------------


def test_moe_gdn_core_path_never_imports_torch() -> None:
    script = r"""
import sys
import numpy as np

class TorchBlocker:
    FORBIDDEN = ("torch", "torchvision", "functorch")
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.FORBIDDEN:
            raise ImportError(f"torch is blocked for this test (tried {name!r})")
        return None

sys.meta_path.insert(0, TorchBlocker())
from inferref.comparators import get_comparator
from inferref.comparators.moe import (
    gated_deltanet_reference,
    moe_topk_route_combine_reference,
)
from inferref.contracts import get_contract

assert get_contract("moe/topk-route-combine/v1") is not None
assert get_contract("recurrence/gated-deltanet/v1") is not None
assert get_comparator("topk/index-set/v1") is not None
hidden = np.zeros((1, 2), dtype=np.float32)
logits = np.array([[2.0, 1.0, 0.5]], dtype=np.float32)
experts = np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)
moe = moe_topk_route_combine_reference(
    hidden, logits, np.array([2], dtype=np.int32),
    np.array([False], dtype=np.bool_), experts)
assert moe["topk_indices"].tolist() == [[0, 1]]
q = np.ones((1, 1, 2), dtype=np.float32)
k = np.ones((1, 1, 2), dtype=np.float32)
v = np.ones((1, 1, 2), dtype=np.float32)
decay = np.array([[0.5]], dtype=np.float32)
beta = np.array([[0.5]], dtype=np.float32)
state = np.ones((1, 1, 2, 2), dtype=np.float32)
gdn = gated_deltanet_reference(q, k, v, decay, beta, state)
assert gdn["output"].shape == (1, 1, 2)
assert gdn["state_out"].shape == (1, 1, 2, 2)
print("moe-gdn-without-torch: ok")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "moe-gdn-without-torch: ok" in result.stdout
