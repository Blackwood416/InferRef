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


def _baseline_detect_group_boundary(
    reference: np.ndarray,
    actual: np.ndarray,
    group_size: int | None,
    *,
    atol: float,
    tail_only: bool,
    mismatch_count: int,
) -> dict[str, object] | None:
    """Reference Python-loop implementation matching the pre-vectorization logic."""
    from inferref.compare import diagnostics as diag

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
    finite_reference = flat_reference[np.isfinite(flat_reference)]
    max_abs_reference = (
        float(np.max(np.abs(finite_reference))) if finite_reference.size else 0.0
    )
    scale_epsilon = max(atol, 1e-6 * max_abs_reference, 1e-12)

    valid_ratio = (
        np.isfinite(flat_reference)
        & np.isfinite(flat_actual)
        & (np.abs(flat_reference) > scale_epsilon)
    )
    ratio_indices = np.flatnonzero(valid_ratio)
    ratio_changes: list[int] = []
    ratios_list: list[float] = []
    if ratio_indices.size >= 2:
        ratios_arr = flat_actual[ratio_indices] / flat_reference[ratio_indices]
        previous = float(ratios_arr[0])
        for position in range(1, ratios_arr.size):
            current = float(ratios_arr[position])
            if abs(current - previous) > diag._CHANGE_RELATIVE_THRESHOLD * max(
                1.0, abs(previous), abs(current)
            ):
                ratio_changes.append(int(ratio_indices[position]))
            previous = current
        ratios_list = [float(value) for value in ratios_arr]

    error = flat_actual - flat_reference
    valid_error = np.isfinite(error)
    error_indices = np.flatnonzero(valid_error)
    error_changes: list[int] = []
    if error_indices.size >= 2:
        values = error[error_indices]
        scale = float(np.max(np.abs(values)))
        if scale > 0.0:
            threshold = 1e-4 * scale
            previous = float(values[0])
            for position in range(1, values.size):
                current = float(values[position])
                if abs(current - previous) > threshold:
                    error_changes.append(int(error_indices[position]))
                previous = current

    finite_error = error[np.isfinite(error)]
    error_range = (
        (float(finite_error.min()), float(finite_error.max()))
        if finite_error.size
        else None
    )
    last_dim = int(reference.shape[-1]) if reference.ndim >= 1 else None

    def _eval_changes(
        changes: list[int],
        *,
        source: str,
        ratios: list[float] | None,
        err_range: tuple[float, float] | None,
    ) -> dict[str, object] | None:
        if len(changes) < 3:
            return None
        aligned: list[int] = []
        kinds: list[str] = []
        unaligned: list[int] = []
        for index in changes:
            kind = diag._classify_boundary(index, group_size, last_dim, reference.ndim)
            if kind is None:
                unaligned.append(index)
            else:
                aligned.append(index)
                kinds.append(kind)
        if len(aligned) < 2:
            return None
        fraction = len(aligned) / len(changes)
        if fraction < diag._GROUP_CHANGE_ALIGNED_FRACTION:
            return None
        evidence: dict[str, object] = {
            "group_size": int(group_size),
            "signal": "boundary_change",
            "source": source,
            "basis": "flattened",
            "change_count": len(changes),
            "change_indices": [
                int(index) for index in changes[: diag._MAX_EVIDENCE_SLICES]
            ],
            "aligned_count": len(aligned),
            "aligned_indices": [
                int(index) for index in aligned[: diag._MAX_EVIDENCE_SLICES]
            ],
            "boundary_kinds": kinds[: diag._MAX_EVIDENCE_SLICES],
            "unaligned_count": len(unaligned),
            "unaligned_indices": [
                int(index) for index in unaligned[: diag._MAX_EVIDENCE_SLICES]
            ],
            "aligned_fraction": diag._round(fraction),
            "mismatch_count": int(mismatch_count),
            "element_count": int(numel),
        }
        if ratios is not None:
            distinct = sorted({diag._round(value) for value in ratios})
            evidence["distinct_ratios"] = distinct[:32]
        if err_range is not None:
            evidence["error_range"] = [
                diag._round(err_range[0]),
                diag._round(err_range[1]),
            ]
        return diag._entry("group_boundary_periodic", 0.5 + 0.5 * fraction, evidence)

    candidate = _eval_changes(
        ratio_changes, source="ratio", ratios=ratios_list, err_range=None
    )
    if candidate is not None:
        return candidate
    candidate = _eval_changes(
        error_changes, source="error", ratios=None, err_range=error_range
    )
    if candidate is not None:
        return candidate
    flat_indices = np.arange(numel, dtype=np.int64)
    candidate = diag._evaluate_group_residues(
        error,
        flat_indices % group_size,
        group_size=group_size,
        basis="flat",
        mismatch_count=mismatch_count,
        element_count=numel,
    )
    if candidate is not None:
        return candidate
    if reference.ndim >= 2 and last_dim is not None and group_size < last_dim:
        columns = flat_indices % last_dim
        candidate = diag._evaluate_group_residues(
            error,
            columns % group_size,
            group_size=group_size,
            basis="row_local",
            mismatch_count=mismatch_count,
            element_count=numel,
        )
        if candidate is not None:
            return candidate
    return None


def test_detect_group_boundary_vectorized_equivalence() -> None:
    import math

    from inferref.compare import diagnostics as diag

    rng = np.random.default_rng(12345)
    cases: list[tuple[str, np.ndarray, np.ndarray, int, bool]] = []

    # 1D periodic ratio failure (power-of-two and non-power-of-two group sizes)
    ref_1d = np.arange(1, 161, dtype=np.float64)
    mult_1d = np.where((np.arange(160) // 4) % 2 == 0, 2.0, 0.5)
    cases.append(("1d_periodic_pow2", ref_1d, ref_1d * mult_1d, 4, False))
    mult_1d_g3 = np.where((np.arange(160) // 3) % 2 == 0, 1.5, 0.75)
    cases.append(("1d_periodic_non_pow2", ref_1d, ref_1d * mult_1d_g3, 3, False))

    # 2D periodic ratio failure (last_dim divisible by group_size)
    ref_2d = rng.uniform(0.5, 2.0, size=(8, 16)).astype(np.float64)
    mult_2d = np.where((np.arange(ref_2d.size) // 4) % 2 == 0, 2.0, 0.5).reshape(
        ref_2d.shape
    )
    cases.append(("2d_periodic_divisible", ref_2d, ref_2d * mult_2d, 4, False))

    # 2D row-local boundaries (last_dim=10 not divisible by group_size=4)
    # Mixes flat_group_boundary, row_boundary, and row_group_boundary.
    ref_row = np.ones((6, 10), dtype=np.float64) * 2.0
    actual_row = ref_row.copy()
    for r in range(6):
        for c in range(10):
            block = c // 4
            actual_row[r, c] = ref_row[r, c] * (1.5 if (r + block) % 2 == 0 else 0.5)
    cases.append(("2d_row_local_boundaries", ref_row, actual_row, 4, False))

    # 3D periodic failure with non-divisible last_dim
    ref_3d = rng.uniform(1.0, 3.0, size=(2, 4, 10)).astype(np.float64)
    actual_3d = ref_3d.copy()
    for idx in range(ref_3d.size):
        col = idx % 10
        actual_3d.reshape(-1)[idx] *= 2.0 if (col // 4) % 2 == 0 else 0.5
    cases.append(("3d_row_local", ref_3d, actual_3d, 4, False))

    # Error-only periodic failure (ratio changes every element, error steps per group)
    ref_err = np.linspace(1.0, 100.0, 128, dtype=np.float64)
    step = np.where((np.arange(128) // 8) % 2 == 0, 5.0, -5.0)
    cases.append(("1d_error_only", ref_err, ref_err + step, 8, False))

    # Dense noise (1D and 2D)
    ref_noise = rng.uniform(0.5, 2.0, size=(16, 16)).astype(np.float64)
    act_noise = ref_noise + rng.normal(0.0, 0.2, size=(16, 16))
    cases.append(("2d_dense_noise", ref_noise, act_noise, 4, False))
    cases.append(("1d_dense_noise_g3", ref_noise.reshape(-1), act_noise.reshape(-1), 3, False))

    # Non-finite values in periodic and noise tensors
    ref_nf = ref_1d.copy()
    act_nf = (ref_1d * mult_1d).copy()
    ref_nf[5] = np.nan
    act_nf[17] = np.inf
    act_nf[29] = -np.inf
    cases.append(("1d_periodic_nonfinite", ref_nf, act_nf, 4, False))

    ref_nf_noise = ref_noise.copy()
    act_nf_noise = act_noise.copy()
    act_nf_noise[0, 1] = np.nan
    ref_nf_noise[3, 5] = np.inf
    cases.append(("2d_noise_nonfinite", ref_nf_noise, act_nf_noise, 4, False))

    # Negative-zero ratio normalization and >32 distinct ratios cap
    ref_neg0 = np.ones(160, dtype=np.float64)
    act_neg0 = np.empty(160, dtype=np.float64)
    for g in range(40):
        val = -1e-9 if g == 0 else (g + 1) * 0.25
        act_neg0[g * 4 : (g + 1) * 4] = val
    cases.append(("1d_neg_zero_and_cap", ref_neg0, act_neg0, 4, False))

    # Row-local residue concentration (last_dim=11 coprime to group_size=4)
    ref_res_row = np.ones((8, 11), dtype=np.float64)
    act_res_row = ref_res_row.copy()
    act_res_row[:, 1::4] += 10.0
    cases.append(("2d_row_local_residue", ref_res_row, act_res_row, 4, False))

    # Flat residue concentration with numel not divisible by group_size
    ref_res_flat = np.ones(35, dtype=np.float64)
    act_res_flat = ref_res_flat.copy()
    act_res_flat[::4] += 5.0
    cases.append(("1d_flat_residue_nondiv", ref_res_flat, act_res_flat, 4, False))

    # tail_only=True
    cases.append(("tail_only_skip", ref_1d, ref_1d * mult_1d, 4, True))

    for name, ref, act, group_size, tail_only in cases:
        mismatch_count = int(diag._mismatch_mask(ref, act, 1e-6, 1e-5).sum())
        expected = _baseline_detect_group_boundary(
            ref,
            act,
            group_size,
            atol=1e-6,
            tail_only=tail_only,
            mismatch_count=mismatch_count,
        )
        got = diag._detect_group_boundary(
            ref,
            act,
            group_size,
            atol=1e-6,
            tail_only=tail_only,
            mismatch_count=mismatch_count,
        )
        assert got == expected, f"Mismatch on case {name}: {got} != {expected}"
        if name == "1d_neg_zero_and_cap":
            assert got is not None
            distinct = got["evidence"]["distinct_ratios"]
            assert len(distinct) == 32
            assert distinct[0] == 0.0
            assert math.copysign(1.0, distinct[0]) == 1.0
        if name == "2d_row_local_boundaries":
            assert got is not None
            kinds = set(got["evidence"]["boundary_kinds"])
            assert "flat_group_boundary" in kinds
            assert "row_boundary" in kinds
            assert "row_group_boundary" in kinds
        if name == "1d_error_only":
            assert got is not None
            assert got["evidence"]["source"] == "error"
            assert "error_range" in got["evidence"]
        if name == "2d_row_local_residue":
            assert got is not None
            assert got["evidence"]["signal"] == "residue_concentration"
            assert got["evidence"]["basis"] == "row_local"


def test_detect_group_boundary_short_circuits_error_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inferref.compare import diagnostics as diag

    def _fail_if_called(error: np.ndarray) -> np.ndarray:
        raise AssertionError("_error_change_indices should not run on ratio match")

    monkeypatch.setattr(diag, "_error_change_indices", _fail_if_called)
    reference = np.arange(1, 65, dtype=np.float64)
    actual = reference * np.where((np.arange(64) // 4) % 2 == 0, 2.0, 0.5)
    result = diag._detect_group_boundary(
        reference,
        actual,
        4,
        atol=1e-6,
        tail_only=False,
        mismatch_count=64,
    )
    assert result is not None
    assert result["pattern_id"] == "group_boundary_periodic"
    assert result["evidence"]["source"] == "ratio"


def _make_large_group_boundary_arrays() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    rng = np.random.default_rng(7)
    shape = (512, 512)
    reference = rng.uniform(0.5, 2.0, size=shape).astype(np.float32)
    mult = (
        np.where((np.arange(reference.size) // 32) % 2 == 0, 2.0, 0.5)
        .astype(np.float32)
        .reshape(shape)
    )
    actual_periodic = reference * mult
    actual_noise = reference + rng.normal(0.0, 0.1, size=shape).astype(np.float32)
    return (
        reference,
        actual_periodic,
        actual_noise,
        reference.astype(np.float64),
        actual_periodic.astype(np.float64),
        actual_noise.astype(np.float64),
    )


def test_group_boundary_large_tensor_performance_regression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inferref.compare import diagnostics as diag

    reference, actual_periodic, actual_noise, ref64, per64, noi64 = (
        _make_large_group_boundary_arrays()
    )

    classify_calls = 0
    error_change_calls = 0
    real_classify_boundary = diag._classify_boundary
    real_error_change_indices = diag._error_change_indices

    def _counting_classify_boundary(
        index: int, group_size: int, last_dim: int | None, ndim: int
    ) -> str | None:
        nonlocal classify_calls
        classify_calls += 1
        return real_classify_boundary(index, group_size, last_dim, ndim)

    def _counting_error_change_indices(error: np.ndarray) -> np.ndarray:
        nonlocal error_change_calls
        error_change_calls += 1
        return real_error_change_indices(error)

    with monkeypatch.context() as mp:
        mp.setattr(diag, "_classify_boundary", _counting_classify_boundary)
        mp.setattr(diag, "_error_change_indices", _counting_error_change_indices)

        periodic_result = diag._detect_group_boundary(
            ref64, per64, 32, atol=1e-6, tail_only=False, mismatch_count=ref64.size
        )
        assert periodic_result is not None
        assert periodic_result["pattern_id"] == "group_boundary_periodic"
        # Vectorized alignment check only classifies the capped evidence sample.
        assert 0 < classify_calls <= diag._MAX_EVIDENCE_SLICES
        # Ratio pass matches periodic input and short-circuits _error_change_indices.
        assert error_change_calls == 0

        classify_calls = 0
        noise_result = diag._detect_group_boundary(
            ref64, noi64, 32, atol=1e-6, tail_only=False, mismatch_count=ref64.size
        )
        assert noise_result is None
        assert classify_calls == 0

    # End-to-end classify_failure sanity check with group_size=32
    results = classify_failure(reference, actual_periodic, group_size=32)
    assert any(item["pattern_id"] == "group_boundary_periodic" for item in results)
    assert classify_failure(reference, actual_noise, group_size=32) == []


@pytest.mark.benchmark
def test_group_boundary_large_tensor_benchmark() -> None:
    import statistics
    import time

    from inferref.compare import diagnostics as diag

    _reference, _actual_periodic, _actual_noise, ref64, per64, noi64 = (
        _make_large_group_boundary_arrays()
    )
    trials = 5

    # Warmup
    diag._detect_group_boundary(
        ref64, per64, 32, atol=1e-6, tail_only=False, mismatch_count=ref64.size
    )
    diag._detect_group_boundary(
        ref64, noi64, 32, atol=1e-6, tail_only=False, mismatch_count=ref64.size
    )

    periodic_samples: list[float] = []
    noise_samples: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        periodic_result = diag._detect_group_boundary(
            ref64, per64, 32, atol=1e-6, tail_only=False, mismatch_count=ref64.size
        )
        periodic_samples.append(time.perf_counter() - t0)
        assert periodic_result is not None
        assert periodic_result["pattern_id"] == "group_boundary_periodic"

        t1 = time.perf_counter()
        noise_result = diag._detect_group_boundary(
            ref64, noi64, 32, atol=1e-6, tail_only=False, mismatch_count=ref64.size
        )
        noise_samples.append(time.perf_counter() - t1)
        assert noise_result is None

    periodic_elapsed = statistics.median(periodic_samples)
    noise_elapsed = statistics.median(noise_samples)
    # Python element loops take >500 ms on 512x512; vectorized path takes <25 ms.
    assert periodic_elapsed < 0.25, f"periodic group check too slow: {periodic_elapsed:.3f}s"
    assert noise_elapsed < 0.25, f"noise group check too slow: {noise_elapsed:.3f}s"


def _baseline_correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    if first.size < 2 or second.size < 2:
        return None
    x = first.astype(np.float64, copy=False).reshape(-1)
    y = second.astype(np.float64, copy=False).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 2:
        return None
    x = x[mask]
    y = y[mask]
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    x_norm = float(np.linalg.norm(x_centered))
    y_norm = float(np.linalg.norm(y_centered))
    if x_norm <= 1e-15 or y_norm <= 1e-15:
        return None
    value = float(np.dot(x_centered, y_centered) / (x_norm * y_norm))
    return max(-1.0, min(1.0, value))


def _baseline_detect_sign_inversion(
    reference: np.ndarray, actual: np.ndarray
) -> dict[str, object] | None:
    """Reference implementation matching the pre-optimization logic."""
    from inferref.compare import diagnostics as diag

    finite = np.isfinite(reference) & np.isfinite(actual)
    finite_count = int(finite.sum())
    if finite_count < 2:
        return None
    plain = _baseline_correlation(actual[finite], reference[finite])
    if plain is not None and plain <= -diag._SIGN_CORRELATION_THRESHOLD:
        return diag._entry(
            "sign_inversion",
            abs(plain),
            {
                "signal": "negative_correlation",
                "correlation": diag._round(plain),
                "element_count": finite_count,
            },
        )
    if reference.ndim < 1:
        return None
    last = int(reference.shape[-1])
    if last < 2:
        return None
    shape = (1,) * (reference.ndim - 1) + (last,)
    if last % 2 == 0:
        half = last // 2
        half_pattern = np.ones(last, dtype=np.float64)
        half_pattern[half:] = -1.0
        signed_reference = reference * half_pattern.reshape(shape)
        plus = _baseline_correlation(actual[finite], signed_reference[finite])
        minus = _baseline_correlation(actual[finite], -signed_reference[finite])
        best: float | None = None
        description = ""
        if plus is not None and plus >= diag._SIGN_CORRELATION_THRESHOLD:
            best = plus
            description = "first_half_positive_second_half_negative"
        if (
            minus is not None
            and minus >= diag._SIGN_CORRELATION_THRESHOLD
            and (best is None or minus > best)
        ):
            best = minus
            description = "first_half_negative_second_half_positive"
        if best is not None and (plain is None or best > plain + 0.05):
            return diag._entry(
                "sign_inversion",
                abs(best),
                {
                    "signal": "half_sign_flip",
                    "correlation": diag._round(best),
                    "pattern": description,
                    "last_axis_half": half,
                    "element_count": finite_count,
                },
            )

        alternating = np.where(np.arange(last) % 2 == 0, 1.0, -1.0)
        signed_alternating = reference * alternating.reshape(shape)
        plus = _baseline_correlation(actual[finite], signed_alternating[finite])
        minus = _baseline_correlation(actual[finite], -signed_alternating[finite])
        best = None
        description = ""
        if plus is not None and plus >= diag._SIGN_CORRELATION_THRESHOLD:
            best = plus
            description = "even_positive_odd_negative"
        if (
            minus is not None
            and minus >= diag._SIGN_CORRELATION_THRESHOLD
            and (best is None or minus > best)
        ):
            best = minus
            description = "even_negative_odd_positive"
        if best is not None and (plain is None or best > plain + 0.05):
            return diag._entry(
                "sign_inversion",
                abs(best),
                {
                    "signal": "alternating_sign_flip",
                    "correlation": diag._round(best),
                    "pattern": description,
                    "element_count": finite_count,
                },
            )

        first_reference = reference[..., :half]
        second_reference = reference[..., half:]
        first_actual = actual[..., :half]
        second_actual = actual[..., half:]
        cross_mask = finite[..., :half] & finite[..., half:]
        cross_first = _baseline_correlation(
            first_actual[cross_mask], second_reference[cross_mask]
        )
        cross_second = _baseline_correlation(
            second_actual[cross_mask], first_reference[cross_mask]
        )
        if cross_first is not None and cross_second is not None:
            opposite = (
                cross_first >= diag._HALF_SWAP_CORRELATION_THRESHOLD
                and cross_second <= -diag._HALF_SWAP_CORRELATION_THRESHOLD
            ) or (
                cross_first <= -diag._HALF_SWAP_CORRELATION_THRESHOLD
                and cross_second >= diag._HALF_SWAP_CORRELATION_THRESHOLD
            )
            if opposite:
                confidence = (abs(cross_first) + abs(cross_second)) / 2.0
                return diag._entry(
                    "sign_inversion",
                    confidence,
                    {
                        "signal": "half_swap_sign",
                        "actual_first_vs_reference_second": diag._round(cross_first),
                        "actual_second_vs_reference_first": diag._round(cross_second),
                        "mean_abs_correlation": diag._round(confidence),
                        "last_axis_half": half,
                        "element_count": finite_count,
                    },
                )
    return None


def test_sign_inversion_all_patterns_and_polarities() -> None:
    rng = np.random.default_rng(2026)
    ref = rng.uniform(0.5, 5.0, size=(4, 8)).astype(np.float32)

    # negative_correlation
    neg = classify_failure(ref, -ref)
    assert neg[0]["pattern_id"] == "sign_inversion"
    assert neg[0]["evidence"]["signal"] == "negative_correlation"
    assert neg[0]["confidence"] == 1.0

    # half_sign_flip: both polarities
    half_pos_neg = np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=np.float32)
    res_h1 = classify_failure(ref, ref * half_pos_neg)
    assert res_h1[0]["pattern_id"] == "sign_inversion"
    assert res_h1[0]["evidence"]["signal"] == "half_sign_flip"
    assert res_h1[0]["evidence"]["pattern"] == "first_half_positive_second_half_negative"
    assert res_h1[0]["evidence"]["last_axis_half"] == 4

    res_h2 = classify_failure(ref, ref * (-half_pos_neg))
    assert res_h2[0]["pattern_id"] == "sign_inversion"
    assert res_h2[0]["evidence"]["signal"] == "half_sign_flip"
    assert res_h2[0]["evidence"]["pattern"] == "first_half_negative_second_half_positive"
    assert res_h2[0]["evidence"]["last_axis_half"] == 4

    # alternating_sign_flip: both polarities
    alt_pos_neg = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.float32)
    res_a1 = classify_failure(ref, ref * alt_pos_neg)
    assert res_a1[0]["pattern_id"] == "sign_inversion"
    assert res_a1[0]["evidence"]["signal"] == "alternating_sign_flip"
    assert res_a1[0]["evidence"]["pattern"] == "even_positive_odd_negative"

    res_a2 = classify_failure(ref, ref * (-alt_pos_neg))
    assert res_a2[0]["pattern_id"] == "sign_inversion"
    assert res_a2[0]["evidence"]["signal"] == "alternating_sign_flip"
    assert res_a2[0]["evidence"]["pattern"] == "even_negative_odd_positive"

    # half_swap_sign: both polarities (zero-mean so half_sign_flip does not fire first)
    ref_swap = rng.normal(0.0, 1.0, size=(4, 8)).astype(np.float32)
    swap_1 = np.concatenate([ref_swap[:, 4:], -ref_swap[:, :4]], axis=-1)
    res_s1 = classify_failure(ref_swap, swap_1)
    assert res_s1[0]["pattern_id"] == "sign_inversion"
    assert res_s1[0]["evidence"]["signal"] == "half_swap_sign"
    assert res_s1[0]["evidence"]["actual_first_vs_reference_second"] == 1.0
    assert res_s1[0]["evidence"]["actual_second_vs_reference_first"] == -1.0

    swap_2 = np.concatenate([-ref_swap[:, 4:], ref_swap[:, :4]], axis=-1)
    res_s2 = classify_failure(ref_swap, swap_2)
    assert res_s2[0]["pattern_id"] == "sign_inversion"
    assert res_s2[0]["evidence"]["signal"] == "half_swap_sign"
    assert res_s2[0]["evidence"]["actual_first_vs_reference_second"] == -1.0
    assert res_s2[0]["evidence"]["actual_second_vs_reference_first"] == 1.0


def test_sign_inversion_edge_cases_and_nonfinite() -> None:
    from inferref.compare import diagnostics as diag

    # Constant actual tensor (all-finite and with NaN/Inf)
    ref = np.arange(1.0, 9.0, dtype=np.float64)
    assert diag._detect_sign_inversion(ref, np.full_like(ref, 3.0)) is None
    const_nf = np.full_like(ref, 3.0)
    const_nf[0] = np.nan
    const_nf[5] = np.inf
    assert diag._detect_sign_inversion(ref, const_nf) is None

    # 0D and 1D small tensors
    assert diag._detect_sign_inversion(np.array(1.0), np.array(-1.0)) is None
    assert diag._detect_sign_inversion(np.array([1.0]), np.array([-1.0])) is None
    # 1D length 2 where half=1 so cross halves have size 1 < 2
    assert diag._detect_sign_inversion(np.array([1.0, 2.0]), np.array([1.0, 2.0])) is None
    res_len2 = diag._detect_sign_inversion(np.array([1.0, 2.0]), np.array([-1.0, -2.0]))
    assert res_len2 is not None
    assert res_len2["evidence"]["signal"] == "negative_correlation"

    # Odd last dimension: negative correlation fires, even-last patterns skip cleanly
    ref_odd = np.arange(1.0, 16.0, dtype=np.float64).reshape(3, 5)
    assert diag._detect_sign_inversion(ref_odd, ref_odd + 0.5) is None
    res_odd = diag._detect_sign_inversion(ref_odd, -ref_odd)
    assert res_odd is not None
    assert res_odd["evidence"]["signal"] == "negative_correlation"

    # Fewer than 2 finite pairs
    assert (
        diag._detect_sign_inversion(
            np.array([np.nan, np.inf, 1.0, 2.0]),
            np.array([1.0, 2.0, np.nan, -2.0]),
        )
        is None
    )

    # Sparse NaN/Inf where finite_count >= 2 but cross_mask reduces valid pairs below 2
    ref_cross = np.array([1.0, -2.0, 3.0, -4.0, 5.0, -6.0], dtype=np.float64)
    act_cross = np.array([1.0, np.nan, 3.0, -4.0, 5.0, np.inf], dtype=np.float64)
    assert diag._detect_sign_inversion(ref_cross, act_cross) is None

    # Mixed NaN/Inf with valid sign-inversion patterns
    rng = np.random.default_rng(99)
    ref_2d = rng.uniform(1.0, 5.0, size=(4, 8)).astype(np.float64)
    alt = np.where(np.arange(8) % 2 == 0, 1.0, -1.0)
    act_alt_nf = ref_2d * (-alt)
    act_alt_nf[0, 1] = np.nan
    ref_2d_nf = ref_2d.copy()
    ref_2d_nf[2, 6] = np.inf
    res_alt_nf = diag._detect_sign_inversion(ref_2d_nf, act_alt_nf)
    assert res_alt_nf is not None
    assert res_alt_nf["evidence"]["signal"] == "alternating_sign_flip"
    assert res_alt_nf["evidence"]["pattern"] == "even_negative_odd_positive"
    assert res_alt_nf["evidence"]["element_count"] == 30

    # Shifted large-magnitude tensors: two-pass mean subtraction avoids cancellation
    base = 1e9
    small = rng.normal(0.0, 1.0, size=(8, 8)).astype(np.float64)
    ref_shifted = base + small
    act_shifted_neg = base - small
    res_shift_neg = diag._detect_sign_inversion(ref_shifted, act_shifted_neg)
    assert res_shift_neg is not None
    assert res_shift_neg["evidence"]["signal"] == "negative_correlation"
    assert res_shift_neg["evidence"]["correlation"] == -1.0

    half_sign = np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=np.float64)
    ref_half_shifted = (base + small) * half_sign
    act_half_shifted = base + small
    res_shift_half = diag._detect_sign_inversion(ref_half_shifted, act_half_shifted)
    assert res_shift_half is not None
    assert res_shift_half["evidence"]["signal"] == "half_sign_flip"
    assert res_shift_half["evidence"]["correlation"] == 1.0


def test_detect_sign_inversion_equivalence_against_baseline() -> None:
    from inferref.compare import diagnostics as diag

    rng = np.random.default_rng(777)
    ref_2d = rng.uniform(0.5, 4.0, size=(6, 8)).astype(np.float64)
    ref_2d_zm = rng.normal(0.0, 1.0, size=(6, 8)).astype(np.float64)
    ref_3d = rng.uniform(0.5, 4.0, size=(2, 3, 6)).astype(np.float64)
    ref_3d_zm = rng.normal(0.0, 1.0, size=(2, 3, 6)).astype(np.float64)
    half_8 = np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=np.float64)
    alt_8 = np.where(np.arange(8) % 2 == 0, 1.0, -1.0)
    half_6 = np.array([1, 1, 1, -1, -1, -1], dtype=np.float64)
    alt_6 = np.where(np.arange(6) % 2 == 0, 1.0, -1.0)

    cases: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("2d_neg", ref_2d, -ref_2d),
        ("2d_half_pos_neg", ref_2d, ref_2d * half_8),
        ("2d_half_neg_pos", ref_2d, ref_2d * (-half_8)),
        ("2d_alt_pos_neg", ref_2d, ref_2d * alt_8),
        ("2d_alt_neg_pos", ref_2d, ref_2d * (-alt_8)),
        ("2d_swap_pos_neg", ref_2d_zm, np.concatenate([ref_2d_zm[:, 4:], -ref_2d_zm[:, :4]], axis=-1)),
        ("2d_swap_neg_pos", ref_2d_zm, np.concatenate([-ref_2d_zm[:, 4:], ref_2d_zm[:, :4]], axis=-1)),
        ("2d_noise", ref_2d, ref_2d + rng.normal(0.0, 0.3, size=ref_2d.shape)),
        ("2d_const_actual", ref_2d, np.ones_like(ref_2d) * 2.0),
        ("2d_const_ref", np.ones_like(ref_2d) * 2.0, ref_2d),
        ("3d_half", ref_3d, ref_3d * (-half_6)),
        ("3d_alt", ref_3d, ref_3d * alt_6),
        ("3d_swap", ref_3d_zm, np.concatenate([ref_3d_zm[..., 3:], -ref_3d_zm[..., :3]], axis=-1)),
        ("1d_odd", np.arange(1.0, 10.0), np.arange(1.0, 10.0) * 1.5),
        ("2d_non_contiguous", ref_2d.T, (-ref_2d).T),
    ]

    # Add non-finite variants for all 2D pattern cases
    for label, ref, act in list(cases[:8]):
        ref_nf = ref.copy()
        act_nf = act.copy()
        ref_nf[0, 0] = np.nan
        act_nf[1, 3] = np.inf
        act_nf[4, 7] = -np.inf
        cases.append((f"{label}_nonfinite", ref_nf, act_nf))

    for name, ref, act in cases:
        expected = _baseline_detect_sign_inversion(ref, act)
        got = diag._detect_sign_inversion(ref, act)
        assert got == expected, f"Mismatch on case {name}: {got} != {expected}"


def test_compare_tensors_and_standalone_classify_failure_parity() -> None:
    policy = TolerancePolicy()
    atol, rtol = policy.for_dtype("float32")
    rng = np.random.default_rng(42)

    ref_2d = rng.uniform(0.5, 2.0, size=(16, 16)).astype(np.float32)

    # 1. Finite dense noise
    act_noise = ref_2d + rng.normal(0.0, 0.15, size=ref_2d.shape).astype(np.float32)

    # 2. Non-finite (NaN, +Inf, -Inf) including large ref where actual is NaN
    ref_nf = ref_2d.copy()
    act_nf = (ref_2d * 1.5).astype(np.float32)
    ref_nf[0, 0] = 1e6
    act_nf[0, 0] = np.nan
    act_nf[1, 2] = np.inf
    act_nf[3, 4] = -np.inf
    ref_nf[5, 6] = np.inf

    # 3. Periodic group boundary
    mult = (
        np.where((np.arange(ref_2d.size) // 4) % 2 == 0, 2.0, 0.5)
        .astype(np.float32)
        .reshape(ref_2d.shape)
    )
    act_periodic = ref_2d * mult

    # 4. Sign inversion (negative correlation, half flip, alternating flip)
    act_neg = -ref_2d
    half_mask = np.where(np.arange(16) < 8, 1.0, -1.0).astype(np.float32)
    act_half = ref_2d * half_mask
    alt_mask = np.where(np.arange(16) % 2 == 0, 1.0, -1.0).astype(np.float32)
    act_alt = ref_2d * alt_mask

    # 5. Single-slice localized
    act_slice = ref_2d.copy()
    act_slice[3, :] += 5.0

    # 6. Tail-padding only
    act_tail = ref_2d.copy()
    act_tail.reshape(-1)[-3:] += 2.5

    # 7. Uniform-scale drift
    act_scale = (ref_2d * 1.25).astype(np.float32)

    # 8. 1D array
    ref_1d = np.arange(1.0, 65.0, dtype=np.float32)
    act_1d = ref_1d * np.where((np.arange(64) // 4) % 2 == 0, 1.5, 0.75).astype(
        np.float32
    )

    # 9. Zero-sized array
    ref_empty = np.empty((0, 4), dtype=np.float32)
    act_empty = np.empty((0, 4), dtype=np.float32)

    cases: list[tuple[str, np.ndarray, np.ndarray, int | None]] = [
        ("finite_noise", ref_2d, act_noise, 4),
        ("nonfinite_mixed", ref_nf, act_nf, 4),
        ("periodic_group", ref_2d, act_periodic, 4),
        ("sign_neg", ref_2d, act_neg, None),
        ("sign_half", ref_2d, act_half, None),
        ("sign_alt", ref_2d, act_alt, None),
        ("single_slice", ref_2d, act_slice, 4),
        ("tail_padding", ref_2d, act_tail, 4),
        ("uniform_scale", ref_2d, act_scale, 4),
        ("1d_periodic", ref_1d, act_1d, 4),
        ("empty", ref_empty, act_empty, 4),
    ]

    for label, ref, act, group_size in cases:
        ref_v = _view(ref)
        act_v = _view(act)
        comp = compare_tensors(
            label, ref_v, act_v, policy=policy, group_size=group_size
        )
        standalone = classify_failure(
            ref_v,
            act_v,
            group_size=group_size,
            tolerance={"atol": atol, "rtol": rtol},
        )
        assert comp.diagnostics == standalone, f"Parity mismatch on {label}"

    # Complex tensors: compare_tensors returns empty diagnostics; standalone raises ValueError
    ref_c = np.array([1.0 + 2.0j, 3.0 + 4.0j], dtype=np.complex64)
    act_c = np.array([2.0 + 2.0j, 3.0 + 5.0j], dtype=np.complex64)
    ref_cv = codec.decode(
        codec.encode(
            dtype="complex64",
            shape=ref_c.shape,
            stride=codec.contiguous_stride(ref_c.shape),
            storage_offset=0,
            payload=ref_c.tobytes(),
        )
    )
    act_cv = codec.decode(
        codec.encode(
            dtype="complex64",
            shape=act_c.shape,
            stride=codec.contiguous_stride(act_c.shape),
            storage_offset=0,
            payload=act_c.tobytes(),
        )
    )
    comp_c = compare_tensors("complex", ref_cv, act_cv, policy=policy)
    assert comp_c.diagnostics == []
    with pytest.raises(ValueError, match="real-valued"):
        classify_failure(ref_cv, act_cv)


def test_sign_inversion_skips_signed_splits_when_plain_high(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inferref.compare import diagnostics as diag

    def _fail_signed_split(*args: object, **kwargs: object) -> float | None:
        raise AssertionError(
            "_correlation_centered_signed_split should be skipped when plain >= 0.95"
        )

    monkeypatch.setattr(diag, "_correlation_centered_signed_split", _fail_signed_split)

    rng = np.random.default_rng(123)
    ref = rng.uniform(0.5, 5.0, size=(8, 16)).astype(np.float64)
    # Uniformly scaled tensor has plain correlation == 1.0 >= 0.95.
    act = ref * 1.25
    assert diag._detect_sign_inversion(ref, act) is None

    # Non-finite path with plain >= 0.95 should call _correlation_centered only for
    # plain correlation and half_swap cross_first (2 calls), skipping both
    # half_sign_flip and alternating_sign_flip (which would otherwise make 4 calls).
    calls = 0
    real_corr = diag._correlation_centered

    def _counting_corr(
        x_centered: np.ndarray, x_norm: float, y: np.ndarray
    ) -> float | None:
        nonlocal calls
        calls += 1
        return real_corr(x_centered, x_norm, y)

    monkeypatch.setattr(diag, "_correlation_centered", _counting_corr)
    ref_nf = ref.copy()
    act_nf = act.copy()
    act_nf[0, 0] = np.nan
    assert diag._detect_sign_inversion(ref_nf, act_nf) is None
    assert calls == 2


def test_uniform_scale_skips_mismatch_mask_when_spread_exceeds_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inferref.compare import diagnostics as diag

    def _fail_mismatch(*args: object, **kwargs: object) -> np.ndarray:
        raise AssertionError(
            "_mismatch_mask should be skipped when ratio spread exceeds threshold"
        )

    monkeypatch.setattr(diag, "_mismatch_mask", _fail_mismatch)

    # Case 1: wide spread exits before np.median AND before _mismatch_mask.
    ref = np.linspace(1.0, 10.0, 64, dtype=np.float64)
    act_wide = ref * np.linspace(0.5, 2.0, 64, dtype=np.float64)

    def _fail_median(*args: object, **kwargs: object) -> float:
        raise AssertionError(
            "np.median should be skipped when ratio_min/ratio_max bound fails"
        )

    monkeypatch.setattr(diag.np, "median", _fail_median)
    assert (
        diag._detect_uniform_scale(
            ref, act_wide, atol=1e-6, rtol=1e-5, mismatch_count=64
        )
        is None
    )

    # Case 2: tighter spread where (ratio_max - ratio_min)/ratio_max <= 0.05
    # passes the pre-median bound, but exact relative_spread using median > 0.05
    # still exits before _mismatch_mask.
    monkeypatch.undo()
    monkeypatch.setattr(diag, "_mismatch_mask", _fail_mismatch)
    ratios = np.full(64, 1.20, dtype=np.float64)
    ratios[-1] = 1.262  # (1.262 - 1.20) / 1.262 = 0.0491 <= 0.05, but / 1.20 = 0.0517 > 0.05
    act_tight = ref * ratios
    assert (
        diag._detect_uniform_scale(
            ref, act_tight, atol=1e-6, rtol=1e-5, mismatch_count=64
        )
        is None
    )


def test_compare_tensors_calls_as_comparable_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inferref.tensor.codec import TensorView

    calls = 0
    orig = TensorView.as_comparable

    def _counting_as_comparable(self: TensorView) -> np.ndarray:
        nonlocal calls
        calls += 1
        return orig(self)

    monkeypatch.setattr(TensorView, "as_comparable", _counting_as_comparable)
    ref = _view(np.linspace(1.0, 10.0, 64, dtype=np.float32).reshape(8, 8))
    act = _view((np.linspace(1.0, 10.0, 64, dtype=np.float32) * 1.5).reshape(8, 8))
    comp = compare_tensors("scaled", ref, act, policy=TolerancePolicy(), group_size=4)
    assert comp.diagnostics
    assert comp.diagnostics[0]["pattern_id"] == "uniform_scale_drift"
    assert calls == 2



