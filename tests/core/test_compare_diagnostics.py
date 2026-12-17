"""Tests for the 0.13 deterministic diagnostic fingerprints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from inferref.compare.compare import compare_tensors, compare_testcase
from inferref.compare.diagnostics import PATTERN_PRIORITY, classify_failure
from inferref.compare.tolerance import TolerancePolicy
from inferref.tensor import codec


def _view(values: np.ndarray):
    array = np.asarray(values, dtype=np.float32)
    return codec.decode(
        codec.encode(
            dtype="float32",
            shape=array.shape,
            stride=codec.contiguous_stride(array.shape),
            storage_offset=0,
            payload=array.tobytes(),
        )
    )


def _make_testcase(root: Path, outputs: dict[str, np.ndarray]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    entries = []
    values = []
    for index, (name, array) in enumerate(outputs.items(), start=1):
        relative = f"payloads/{name}.irtensor"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        codec.write_array(path, array)
        entries.append(
            {
                "name": name,
                "value_id": index,
                "payload": relative,
                **codec.read(path).to_metadata(),
            }
        )
        values.append({"id": index})
    (root / "testcase.json").write_text(
        json.dumps(
            {
                "format": "inferref-testcase",
                "format_version": "0.1",
                "name": "diagnostics",
                "inputs": [],
                "outputs": entries,
                "values": values,
            }
        ),
        encoding="utf-8",
    )


def test_pattern_priority_is_fixed() -> None:
    assert PATTERN_PRIORITY == (
        "nan_inf_propagation",
        "sign_inversion",
        "group_boundary_periodic",
        "single_slice_localized",
        "tail_padding_only",
        "uniform_scale_drift",
    )


def test_nan_inf_propagation() -> None:
    reference = np.ones(16, dtype=np.float32)
    actual = reference.copy()
    actual[1] = np.nan
    actual[7] = np.inf
    results = classify_failure(reference, actual)
    assert [item["pattern_id"] for item in results] == ["nan_inf_propagation"]
    evidence = results[0]["evidence"]
    assert evidence["nonfinite_count"] == 2
    assert evidence["nan_count"] == 1
    assert evidence["inf_count"] == 1
    assert evidence["indices"] == [1, 7]


def test_sign_inversion() -> None:
    reference = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    results = classify_failure(reference, -reference)
    assert [item["pattern_id"] for item in results] == ["sign_inversion"]
    assert results[0]["evidence"]["signal"] == "negative_correlation"
    assert results[0]["confidence"] == 1.0


def test_half_sign_flip_is_sign_inversion() -> None:
    reference = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    actual = reference * np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float32)
    results = classify_failure(reference, actual)
    assert results[0]["pattern_id"] == "sign_inversion"
    assert results[0]["evidence"]["signal"] == "half_sign_flip"


def test_group_boundary_periodic() -> None:
    reference = np.arange(1, 25, dtype=np.float32)
    multiplier = np.where(
        (np.arange(24) // 4) % 2 == 0, 2.0, 0.5
    ).astype(np.float32)
    actual = reference * multiplier
    results = classify_failure(reference, actual, group_size=4)
    assert [item["pattern_id"] for item in results] == ["group_boundary_periodic"]
    evidence = results[0]["evidence"]
    assert evidence["group_size"] == 4
    assert evidence["signal"] == "boundary_change"
    assert evidence["aligned_fraction"] == 1.0


def test_group_boundary_requires_group_size() -> None:
    reference = np.arange(1, 25, dtype=np.float32)
    actual = reference * np.where(
        (np.arange(24) // 4) % 2 == 0, 2.0, 0.5
    ).astype(np.float32)
    results = classify_failure(reference, actual)
    assert "group_boundary_periodic" not in {
        item["pattern_id"] for item in results
    }


def test_single_slice_localized() -> None:
    reference = np.ones((2, 4, 4), dtype=np.float32)
    actual = reference.copy()
    actual[:, 1, :] += 1.0
    results = classify_failure(reference, actual)
    assert [item["pattern_id"] for item in results] == ["single_slice_localized"]
    evidence = results[0]["evidence"]
    assert evidence["axis"] == 1
    assert evidence["affected_slices"] == [1]
    assert evidence["dominant_slice"] == 1


def test_tail_padding_only() -> None:
    reference = np.ones((4, 4), dtype=np.float32)
    actual = reference.copy()
    actual.reshape(-1)[-2:] += 1.0
    results = classify_failure(reference, actual)
    assert [item["pattern_id"] for item in results] == ["tail_padding_only"]
    evidence = results[0]["evidence"]
    assert evidence["tail_size"] == 2
    assert evidence["tail_start_flat_index"] == 14


def test_uniform_scale_drift() -> None:
    reference = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    results = classify_failure(reference, reference * 1.5)
    assert [item["pattern_id"] for item in results] == ["uniform_scale_drift"]
    evidence = results[0]["evidence"]
    assert evidence["ratio"] == 1.5
    assert evidence["relative_spread"] == 0.0


def test_matching_arrays_and_no_pattern_return_empty() -> None:
    values = np.arange(16, dtype=np.float32)
    assert classify_failure(values, values) == []
    reference = np.arange(1, 17, dtype=np.float32)
    actual = reference.copy()
    actual[3] = 100.0
    actual[11] = -50.0
    results = classify_failure(reference, actual)
    assert results == []


def test_pattern_negative_fixtures() -> None:
    positive = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    scaled = classify_failure(positive, positive * 1.5)
    assert "sign_inversion" not in {item["pattern_id"] for item in scaled}

    offset = classify_failure(positive, positive + 1.0)
    assert "uniform_scale_drift" not in {item["pattern_id"] for item in offset}

    reference = np.ones(16, dtype=np.float32)
    interior = reference.copy()
    interior[3] = 2.0
    interior[7] = 2.0
    assert "tail_padding_only" not in {
        item["pattern_id"] for item in classify_failure(reference, interior)
    }

    infinite = np.array([np.inf, -np.inf], dtype=np.float32)
    assert classify_failure(infinite, infinite.copy()) == []

    broad_reference = np.ones((8, 8), dtype=np.float32)
    broad_actual = broad_reference.copy()
    broad_actual[:4, :] = 2.0
    assert "single_slice_localized" not in {
        item["pattern_id"]
        for item in classify_failure(broad_reference, broad_actual)
    }


def test_group_size_two_residue_detection() -> None:
    reference = np.ones(8, dtype=np.float32)
    actual = reference.copy()
    actual[::2] = 2.0
    results = classify_failure(reference, actual, group_size=2)
    assert "group_boundary_periodic" in {
        item["pattern_id"] for item in results
    }
    uniform = classify_failure(
        np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32) * 1.5,
        group_size=2,
    )
    assert "group_boundary_periodic" not in {
        item["pattern_id"] for item in uniform
    }
    assert "uniform_scale_drift" in {
        item["pattern_id"] for item in uniform
    }


def test_evidence_lists_are_capped() -> None:
    reference = np.arange(1, 201, dtype=np.float32)
    actual = reference * np.where(
        (np.arange(200) // 4) % 2 == 0, 2.0, 0.5
    ).astype(np.float32)
    results = classify_failure(reference, actual, group_size=4)
    group = next(
        item for item in results if item["pattern_id"] == "group_boundary_periodic"
    )
    evidence = group["evidence"]
    assert evidence["change_count"] > 32
    assert len(evidence["change_indices"]) == 32
    assert len(evidence["aligned_indices"]) == 32
    assert len(evidence["boundary_kinds"]) == 32

    reference = np.ones(512, dtype=np.float32)
    actual = reference.copy()
    actual[0] = 2.0
    actual[256] = 2.0
    results = classify_failure(reference, actual, group_size=256)
    group = next(
        item for item in results if item["pattern_id"] == "group_boundary_periodic"
    )
    assert group["evidence"]["signal"] == "residue_concentration"
    assert len(group["evidence"]["residues"]) <= 32
    assert len(group["evidence"]["residue_means"]) <= 32


def test_edge_cases_and_input_validation() -> None:
    assert classify_failure(np.array([]), np.array([])) == []
    assert classify_failure(
        np.zeros(4, dtype=np.float32), np.ones(4, dtype=np.float32)
    ) == []
    reference_nan = np.array([np.nan, 1.0], dtype=np.float32)
    assert classify_failure(
        reference_nan, np.array([1.0, 1.0], dtype=np.float32)
    ) == []

    reference = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    actual = -reference
    for tolerance in ({"atol": 1e-6, "rtol": 1e-5}, (1e-6, 1e-5), 1e-6):
        results = classify_failure(reference, actual, tolerance=tolerance)
        assert results[0]["pattern_id"] == "sign_inversion"
        assert 0.0 <= results[0]["confidence"] <= 1.0
        assert results == classify_failure(reference, actual, tolerance=tolerance)
        json.dumps(results)
    for bad in (True, -1.0, float("nan"), (1e-6, -1.0), {"atol": True}):
        with pytest.raises(ValueError):
            classify_failure(reference, actual, tolerance=bad)
    for bad_group in (0, -1, True, "4"):
        with pytest.raises(ValueError):
            classify_failure(reference, actual, group_size=bad_group)


def test_compare_tensors_group_size_diagnostics() -> None:
    reference = np.arange(1, 25, dtype=np.float32)
    actual = reference * np.where(
        (np.arange(24) // 4) % 2 == 0, 2.0, 0.5
    ).astype(np.float32)
    comparison = compare_tensors(
        "out",
        _view(reference),
        _view(actual),
        policy=TolerancePolicy(),
        group_size=4,
    )
    assert comparison.diagnostics[0]["pattern_id"] == "group_boundary_periodic"



def test_shape_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError):
        classify_failure(np.ones(4), np.ones(5))


def test_tensor_view_inputs_are_supported() -> None:
    reference = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    results = classify_failure(_view(reference), _view(-reference))
    assert results[0]["pattern_id"] == "sign_inversion"


def test_compare_tensors_attaches_diagnostics_only_on_value_failure() -> None:
    reference = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    failed = compare_tensors(
        "out", _view(reference), _view(-reference), policy=TolerancePolicy()
    )
    assert failed.diagnostics
    assert failed.diagnostics[0]["pattern_id"] == "sign_inversion"
    assert "diagnostics" in failed.to_dict()

    passed = compare_tensors(
        "out", _view(reference), _view(reference), policy=TolerancePolicy()
    )
    assert passed.diagnostics == []
    assert "diagnostics" not in passed.to_dict()


def test_compare_testcase_json_has_diagnostics_for_first_failure(
    tmp_path: Path,
) -> None:
    reference = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    _make_testcase(tmp_path / "tc", {"out": reference})
    codec.write_array(tmp_path / "engine" / "out.irtensor", -reference)

    report = compare_testcase(tmp_path / "tc", tmp_path / "engine")
    payload = report.to_dict()
    assert payload["status"] == "fail"
    diagnostics = payload["first_failure"]["diagnostics"]
    assert diagnostics[0]["pattern_id"] == "sign_inversion"
    assert payload["comparisons"][0]["diagnostics"] == diagnostics


def test_compare_testcase_passing_report_has_no_diagnostics(tmp_path: Path) -> None:
    reference = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    _make_testcase(tmp_path / "tc", {"out": reference})
    codec.write_array(tmp_path / "engine" / "out.irtensor", reference)

    payload = compare_testcase(tmp_path / "tc", tmp_path / "engine").to_dict()
    assert payload["status"] == "pass"
    assert payload["first_failure"] is None
    assert all("diagnostics" not in item for item in payload["comparisons"])


def test_status_only_evaluation_data_omits_diagnostics() -> None:
    from inferref.agent.evaluation import sanitize_evaluation_response
    from inferref.agent.protocol import AgentResponse

    reference = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    failed = compare_tensors(
        "out", _view(reference), _view(-reference), policy=TolerancePolicy()
    )
    response = AgentResponse(
        operation="run_engine",
        status="fail",
        data={
            "run_id": "r1",
            "kind": "rope",
            "case": {"id": "visible"},
            "status": "mismatch",
            "comparison": {
                "status": "fail",
                "first_failure": failed.to_dict(),
                "comparisons": [failed.to_dict()],
            },
        },
    )
    sanitized = sanitize_evaluation_response(response, "status_only")
    encoded = json.dumps(sanitized.data)
    assert "diagnostics" not in sanitized.data
    assert '"diagnostics"' not in encoded
    assert "sign_inversion" not in encoded
    # Full mode keeps the response untouched.
    assert sanitize_evaluation_response(response, "full") is response
