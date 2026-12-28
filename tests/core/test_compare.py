"""Comparator tests (SPEC §26-§31, §35).

Covers the metric definitions, the per-dtype tolerance policy, the layout /
value distinction of SPEC §29, and first-divergence search.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from inferref.compare.compare import (
    STATUS_FAIL,
    STATUS_MISSING,
    STATUS_PASS,
    compare_tensors,
    compare_testcase,
)
from inferref.compare.metrics import compute_metrics
from inferref.compare.report import render_report, render_short
from inferref.compare.tolerance import DEFAULT_TOLERANCES, TolerancePolicy
from inferref.tensor import codec


def _view(values, dtype="float32", stride=None, storage_offset=0):
    array = np.asarray(values, dtype=np.float32 if dtype == "float32" else dtype)
    shape = array.shape
    return codec.decode(
        codec.encode(
            dtype=dtype,
            shape=shape,
            stride=stride or codec.contiguous_stride(shape),
            storage_offset=storage_offset,
            payload=array.tobytes(),
        )
    )


# -- metrics ---------------------------------------------------------------


def test_identical_tensors() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0])
    m = compute_metrics(a, a)
    assert m.exact_match
    assert m.max_abs_error == 0.0
    assert m.mismatch_count == 0
    assert m.cosine_similarity == pytest.approx(1.0)
    assert m.first_mismatch_index is None


def test_metric_values() -> None:
    reference = np.array([1.0, 2.0, 4.0])
    actual = np.array([1.0, 2.5, 3.0])
    m = compute_metrics(reference, actual)

    assert not m.exact_match
    assert m.max_abs_error == pytest.approx(1.0)          # |3 - 4|
    assert m.max_rel_error == pytest.approx(0.25)         # 0.5/2 vs 1.0/4
    assert m.mean_abs_error == pytest.approx(1.5 / 3)
    assert m.rmse == pytest.approx(np.sqrt((0 + 0.25 + 1.0) / 3))
    assert m.mismatch_count == 2
    assert m.element_count == 3


def test_first_mismatch_is_located_by_flat_order() -> None:
    reference = np.zeros((2, 3, 4))
    actual = np.zeros((2, 3, 4))
    actual[1, 2, 3] = 5.0
    actual[0, 1, 2] = 7.0

    m = compute_metrics(reference, actual)
    assert m.mismatch_count == 2
    # Row-major flat order: [0,1,2] comes first.
    assert m.first_mismatch_index == (0, 1, 2)
    assert m.first_mismatch_reference == 0.0
    assert m.first_mismatch_actual == 7.0


def test_tolerance_is_respected() -> None:
    reference = np.array([1.0, 100.0])
    actual = np.array([1.0009, 100.09])

    strict = compute_metrics(reference, actual, atol=0.0, rtol=0.0)
    assert strict.mismatch_count == 2

    loose = compute_metrics(reference, actual, atol=0.0, rtol=1e-3)
    assert loose.mismatch_count == 0


def test_nan_handling() -> None:
    reference = np.array([1.0, np.nan, 3.0])
    matching = np.array([1.0, np.nan, 3.0])
    differing = np.array([1.0, 2.0, 3.0])

    same = compute_metrics(reference, matching)
    assert same.mismatch_count == 0
    assert same.reference_nan_count == 1
    assert same.nan_count == 1
    assert not same.nan_mismatch

    diff = compute_metrics(reference, differing)
    assert diff.mismatch_count == 1
    assert diff.nan_mismatch
    assert diff.first_mismatch_index == (1,)


def test_inf_sign_matters() -> None:
    reference = np.array([np.inf, -np.inf])
    same = compute_metrics(reference, np.array([np.inf, -np.inf]))
    assert same.mismatch_count == 0

    flipped = compute_metrics(reference, np.array([np.inf, np.inf]))
    assert flipped.mismatch_count == 1
    assert flipped.first_mismatch_index == (1,)


def test_nonfinite_values_do_not_poison_aggregates() -> None:
    """A single inf must not turn every metric into nan."""
    reference = np.array([1.0, 2.0, np.inf])
    actual = np.array([1.0, 2.5, np.inf])
    m = compute_metrics(reference, actual)
    assert np.isfinite(m.max_abs_error)
    assert m.max_abs_error == pytest.approx(0.5)
    assert np.isfinite(m.rmse)
    assert np.isfinite(m.cosine_similarity)


def test_cosine_similarity_of_opposite_vectors() -> None:
    a = np.array([1.0, 2.0, 3.0])
    m = compute_metrics(a, -a)
    assert m.cosine_similarity == pytest.approx(-1.0)


def test_zero_vectors_are_similar() -> None:
    zeros = np.zeros(4)
    assert compute_metrics(zeros, zeros).cosine_similarity == pytest.approx(1.0)


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_metrics(np.zeros(3), np.zeros(4))


def test_empty_tensors_match() -> None:
    m = compute_metrics(np.zeros(0), np.zeros(0))
    assert m.exact_match
    assert m.mismatch_count == 0


def _reference_compute_metrics(
    reference: np.ndarray,
    actual: np.ndarray,
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
    equal_nan: bool = True,
) -> dict[str, object]:
    """Reference implementation matching original compute_metrics semantics."""
    from inferref.compare.metrics import Metrics, _cosine, _nonfinite_agreement, _scalar

    ref = np.asarray(reference)
    act = np.asarray(actual)
    metrics = Metrics(element_count=int(ref.size))
    if ref.size == 0:
        metrics.exact_match = True
        return metrics.to_dict()

    is_complex = np.iscomplexobj(ref) or np.iscomplexobj(act)
    ref_f = ref.astype(np.complex128) if is_complex else ref.astype(np.float64)
    act_f = act.astype(np.complex128) if is_complex else act.astype(np.float64)

    metrics.nan_count = int(np.isnan(act_f).sum())
    metrics.inf_count = int(np.isinf(act_f).sum())
    metrics.reference_nan_count = int(np.isnan(ref_f).sum())
    metrics.reference_inf_count = int(np.isinf(ref_f).sum())
    metrics.exact_match = bool(np.array_equal(ref_f, act_f, equal_nan=equal_nan))

    finite = np.isfinite(ref_f) & np.isfinite(act_f)
    nonfinite_agree = _nonfinite_agreement(ref_f, act_f, equal_nan=equal_nan)
    metrics.nan_mismatch = bool((~finite & ~nonfinite_agree).any())

    with np.errstate(invalid="ignore"):
        diff = np.abs(act_f - ref_f)
    if finite.any():
        finite_diff = diff[finite]
        metrics.max_abs_error = float(finite_diff.max())
        metrics.mean_abs_error = float(finite_diff.mean())
        metrics.rmse = float(np.sqrt(np.mean(np.square(finite_diff))))
        denom = np.abs(ref_f[finite])
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(denom > 0, finite_diff / denom, 0.0)
        metrics.max_rel_error = float(np.nanmax(rel)) if rel.size else 0.0
        metrics.cosine_similarity = _cosine(ref_f[finite], act_f[finite])
    else:
        metrics.cosine_similarity = 1.0 if metrics.exact_match else 0.0

    with np.errstate(invalid="ignore"):
        within = np.zeros(ref_f.shape, dtype=bool)
        within[finite] = diff[finite] <= (atol + rtol * np.abs(ref_f[finite]))
        within[~finite] = nonfinite_agree[~finite]

    mismatches = ~within
    metrics.mismatch_count = int(mismatches.sum())
    if metrics.mismatch_count:
        flat = int(np.argmax(mismatches.reshape(-1)))
        metrics.first_mismatch_flat_index = flat
        metrics.first_mismatch_index = tuple(
            int(i) for i in np.unravel_index(flat, ref_f.shape)
        )
        metrics.first_mismatch_reference = _scalar(ref_f.reshape(-1)[flat])
        metrics.first_mismatch_actual = _scalar(act_f.reshape(-1)[flat])
    return metrics.to_dict()


def _assert_metrics_dict_equal(actual: dict[str, object], expected: dict[str, object]) -> None:
    assert actual.keys() == expected.keys()
    for key, exp_val in expected.items():
        act_val = actual[key]
        if key == "first_mismatch":
            assert isinstance(act_val, dict) and isinstance(exp_val, dict)
            assert act_val["flat_index"] == exp_val["flat_index"]
            assert act_val["index"] == exp_val["index"]
            for field in ("reference", "actual"):
                a_f = act_val[field]
                e_f = exp_val[field]
                if np.isnan(e_f):
                    assert np.isnan(a_f), f"{key}.{field}: expected nan, got {a_f}"
                else:
                    assert a_f == pytest.approx(e_f, rel=1e-12, abs=1e-15)
        elif isinstance(exp_val, float):
            if np.isnan(exp_val):
                assert np.isnan(act_val), f"{key}: expected nan, got {act_val}"
            else:
                assert act_val == pytest.approx(exp_val, rel=1e-12, abs=1e-15), key
        else:
            assert act_val == exp_val, f"{key}: {act_val!r} != {exp_val!r}"


@pytest.mark.parametrize(
    ("name", "reference", "actual", "atol", "rtol", "equal_nan"),
    [
        ("empty_1d", np.zeros(0), np.zeros(0), 0.0, 0.0, True),
        ("empty_nd", np.zeros((2, 0, 3)), np.zeros((2, 0, 3)), 1e-5, 1e-5, True),
        ("scalar_exact", np.array(3.5), np.array(3.5), 0.0, 0.0, True),
        ("scalar_mismatch", np.array(1.0), np.array(2.0), 0.0, 0.0, True),
        ("scalar_nan_equal", np.array(np.nan), np.array(np.nan), 0.0, 0.0, True),
        ("scalar_nan_unequal", np.array(np.nan), np.array(np.nan), 0.0, 0.0, False),
        ("all_zero_exact", np.zeros((2, 3)), np.zeros((2, 3)), 0.0, 0.0, True),
        ("all_zero_vs_nonzero", np.zeros(4), np.array([0.0, 1e-3, 0.0, 0.0]), 0.0, 0.0, True),
        ("exact_match_signed_zero", np.array([-0.0, 1.5, -2.5]), np.array([0.0, 1.5, -2.5]), 0.0, 0.0, True),
        ("exact_match_noncontiguous", np.arange(12.0).reshape(3, 4).T, np.arange(12.0).reshape(3, 4).T.copy(), 0.0, 0.0, True),
        ("close_pass", np.array([[1.0, -2.0], [0.0, 10.0]]), np.array([[1.0 + 1e-6, -2.0 - 1e-6], [1e-7, 10.0 + 1e-5]]), 1e-5, 1e-5, True),
        ("close_mismatch", np.array([[1.0, -2.0], [0.0, 10.0]]), np.array([[1.0 + 1e-6, -2.0 - 0.1], [1e-7, 10.0 + 0.5]]), 1e-5, 1e-5, True),
        ("mixed_nan_inf_match", np.array([1.0, np.nan, np.inf, -np.inf, 2.0]), np.array([1.0, np.nan, np.inf, -np.inf, 2.0001]), 1e-3, 0.0, True),
        ("mixed_nan_inf_mismatch", np.array([1.0, np.nan, np.inf, -np.inf, 2.0]), np.array([1.0, 5.0, -np.inf, -np.inf, 2.5]), 1e-3, 0.0, True),
        ("mixed_one_side_nonfinite", np.array([1.0, 2.0, 3.0]), np.array([1.0, np.nan, np.inf]), 0.0, 0.0, True),
        ("equal_nan_false_mixed", np.array([1.0, np.nan, 3.0]), np.array([1.0, np.nan, 3.0]), 0.0, 0.0, False),
        ("all_nonfinite_match", np.array([np.nan, np.inf, -np.inf]), np.array([np.nan, np.inf, -np.inf]), 0.0, 0.0, True),
        ("all_nonfinite_equal_nan_false", np.array([np.nan, np.inf, -np.inf]), np.array([np.nan, np.inf, -np.inf]), 0.0, 0.0, False),
        ("all_nonfinite_inf_flip", np.array([np.inf, -np.inf]), np.array([-np.inf, -np.inf]), 0.0, 0.0, True),
        ("complex64_exact", np.array([1 + 2j, -3 + 4j], dtype=np.complex64), np.array([1 + 2j, -3 + 4j], dtype=np.complex64), 0.0, 0.0, True),
        ("complex64_close_mismatch", np.array([1 + 2j, -3 + 4j], dtype=np.complex64), np.array([1 + 2j, -3 + 4.5j], dtype=np.complex64), 1e-3, 0.0, True),
        ("complex128_nonfinite", np.array([1 + 0j, complex(np.nan, np.inf), complex(np.inf, 1.0)], dtype=np.complex128), np.array([1 + 0j, complex(np.nan, np.inf), complex(np.inf, 2.0)], dtype=np.complex128), 0.0, 0.0, True),
        ("complex128_equal_nan_false", np.array([complex(np.nan, np.inf)], dtype=np.complex128), np.array([complex(np.nan, np.inf)], dtype=np.complex128), 0.0, 0.0, False),
    ],
)
def test_compute_metrics_parity_across_edge_cases(
    name: str,
    reference: np.ndarray,
    actual: np.ndarray,
    atol: float,
    rtol: float,
    equal_nan: bool,
) -> None:
    got = compute_metrics(reference, actual, atol=atol, rtol=rtol, equal_nan=equal_nan).to_dict()
    expected = _reference_compute_metrics(reference, actual, atol=atol, rtol=rtol, equal_nan=equal_nan)
    _assert_metrics_dict_equal(got, expected)


def test_compute_metrics_does_not_copy_comparable_dtypes() -> None:
    class _NoCopyCheckArray(np.ndarray):
        def astype(self, dtype, order="K", casting="unsafe", subok=True, copy=True):
            if copy and np.dtype(dtype) == self.dtype:
                raise AssertionError(f"unexpected copy=True astype({dtype})")
            return super().astype(
                dtype, order=order, casting=casting, subok=subok, copy=copy
            )

    ref_f64 = np.array([1.0, 2.0, 3.0], dtype=np.float64).view(_NoCopyCheckArray)
    act_f64 = np.array([1.0, 2.5, 3.0], dtype=np.float64).view(_NoCopyCheckArray)
    m = compute_metrics(ref_f64, act_f64)
    assert m.mismatch_count == 1

    m_exact = compute_metrics(ref_f64, ref_f64)
    assert m_exact.exact_match

    ref_c128 = np.array([1 + 2j, 3 - 4j], dtype=np.complex128).view(_NoCopyCheckArray)
    act_c128 = np.array([1 + 2j, 3 - 5j], dtype=np.complex128).view(_NoCopyCheckArray)
    m_c = compute_metrics(ref_c128, act_c128)
    assert m_c.mismatch_count == 1


def test_compute_metrics_exact_match_bypasses_full_error_computation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inferref.compare import metrics as metrics_mod

    def _should_not_run(*args, **kwargs):
        raise AssertionError("exact-match fast path should bypass full error computation")

    monkeypatch.setattr(metrics_mod, "_cosine", _should_not_run)
    monkeypatch.setattr(metrics_mod, "_record_mismatches", _should_not_run)

    a = np.array([1.0, -2.5, 0.0, 4.0], dtype=np.float64)
    m = compute_metrics(a, a.copy())
    assert m.exact_match is True
    assert m.cosine_similarity == 1.0
    assert m.max_abs_error == 0.0
    assert m.max_rel_error == 0.0
    assert m.mean_abs_error == 0.0
    assert m.rmse == 0.0
    assert m.mismatch_count == 0
    assert m.first_mismatch_index is None


# -- tolerance policy ------------------------------------------------------


def test_default_tolerances_scale_with_precision() -> None:
    policy = TolerancePolicy()
    f32_atol, _ = policy.for_dtype("float32")
    f16_atol, _ = policy.for_dtype("float16")
    bf16_atol, _ = policy.for_dtype("bfloat16")
    # bfloat16 has 8 mantissa bits; a float32 tolerance would be meaningless.
    assert f32_atol < f16_atol < bf16_atol
    assert policy.for_dtype("int64") == (0.0, 0.0)   # integers must be exact


def test_tolerance_override() -> None:
    policy = TolerancePolicy(override_atol=0.5, override_rtol=0.0)
    assert policy.for_dtype("float32") == (0.5, 0.0)
    assert policy.for_dtype("int32") == (0.5, 0.0)


def test_tolerance_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "tol.json"
    path.write_text(json.dumps({"float32": {"atol": 1e-2, "rtol": 1e-3}}))
    policy = TolerancePolicy.load(path)
    assert policy.for_dtype("float32") == (1e-2, 1e-3)
    # Unlisted dtypes keep their defaults.
    assert policy.for_dtype("float16") == DEFAULT_TOLERANCES["float16"]


# -- layout vs value (SPEC §29) --------------------------------------------


def test_stride_difference_passes_but_is_reported() -> None:
    """A fused engine need not reproduce PyTorch's layout (SPEC §20)."""
    reference = _view([1.0, 2.0, 3.0, 4.0], stride=(2,))
    actual = _view([1.0, 2.0, 3.0, 4.0], stride=(1,))

    result = compare_tensors("t", reference, actual, policy=TolerancePolicy())
    assert result.status == STATUS_PASS
    assert result.layout.stride_mismatch
    assert "identical when interpreted logically" in result.message


def test_strict_layout_makes_stride_fatal() -> None:
    reference = _view([1.0, 2.0], stride=(2,))
    actual = _view([1.0, 2.0], stride=(1,))
    result = compare_tensors(
        "t", reference, actual, policy=TolerancePolicy(), strict_layout=True
    )
    assert result.status == STATUS_FAIL
    assert result.metrics.mismatch_count == 0   # values were fine


def test_ignore_stride_suppresses_the_report() -> None:
    reference = _view([1.0, 2.0], stride=(2,))
    actual = _view([1.0, 2.0], stride=(1,))
    result = compare_tensors(
        "t", reference, actual, policy=TolerancePolicy(), ignore_stride=True
    )
    assert result.status == STATUS_PASS
    assert not result.layout.stride_mismatch
    assert result.message == ""


def test_shape_mismatch_is_not_comparable() -> None:
    result = compare_tensors(
        "t", _view([1.0, 2.0]), _view([1.0, 2.0, 3.0]), policy=TolerancePolicy()
    )
    assert result.status == STATUS_FAIL
    assert result.layout.shape_mismatch
    assert result.metrics is None       # values were never compared
    assert "shape" in result.message


def test_dtype_mismatch_is_not_comparable() -> None:
    result = compare_tensors(
        "t",
        _view([1.0, 2.0], dtype="float32"),
        _view([1.0, 2.0], dtype="float64"),
        policy=TolerancePolicy(),
    )
    assert result.status == STATUS_FAIL
    assert result.layout.dtype_mismatch
    assert result.metrics is None


# -- testcase comparison ---------------------------------------------------


def _make_testcase(root: Path, outputs: dict[str, np.ndarray]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"format": "inferref-testcase", "format_version": "0.1",
                "name": "t", "inputs": [], "outputs": []}
    for name, array in outputs.items():
        relative = f"reference/{name}.irtensor"
        path = codec.write_array(root / relative, array)
        manifest["outputs"].append(
            {
                "name": name,
                "value_id": None,
                "payload": relative,
                **codec.read(path).to_metadata(),
            }
        )
    (root / "testcase.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_testcase_comparison_passes(tmp_path: Path) -> None:
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    _make_testcase(tmp_path / "tc", {"out": values})
    codec.write_array(tmp_path / "engine" / "out.irtensor", values)

    report = compare_testcase(tmp_path / "tc", tmp_path / "engine")
    assert report.status == STATUS_PASS
    assert report.passed_count == 1
    assert report.first_failure is None
    assert "PASS" in render_short(report)


def test_testcase_comparison_detects_missing_output(tmp_path: Path) -> None:
    _make_testcase(tmp_path / "tc", {"out": np.zeros(3, dtype=np.float32)})
    (tmp_path / "engine").mkdir()

    report = compare_testcase(tmp_path / "tc", tmp_path / "engine")
    assert report.status == STATUS_FAIL
    assert report.missing_count == 1
    assert report.first_failure.status == STATUS_MISSING


def test_testcase_comparison_reports_missing_reference_payload(tmp_path: Path) -> None:
    testcase = tmp_path / "tc"
    testcase.mkdir()
    (testcase / "testcase.json").write_text(
        json.dumps(
            {
                "format": "inferref-testcase",
                "format_version": "0.1",
                "name": "hash-only",
                "inputs": [],
                "outputs": [
                    {
                        "name": "out",
                        "value_id": 7,
                        "payload": None,
                        "capture": {"mode": "hash"},
                    }
                ],
                "values": [{"id": 7}],
            }
        ),
        encoding="utf-8",
    )

    report = compare_testcase(testcase, tmp_path / "engine")

    assert report.status == STATUS_FAIL
    assert report.first_failure.status == STATUS_MISSING
    assert report.first_failure.value_id == 7
    assert "capture mode hash" in report.first_failure.message


def test_first_failure_stops_early(tmp_path: Path) -> None:
    good = np.zeros(3, dtype=np.float32)
    _make_testcase(tmp_path / "tc", {"a": good, "b": good, "c": good})
    # Break the first output only.
    codec.write_array(tmp_path / "engine" / "a.irtensor", good + 1.0)
    codec.write_array(tmp_path / "engine" / "b.irtensor", good)
    codec.write_array(tmp_path / "engine" / "c.irtensor", good)

    full = compare_testcase(tmp_path / "tc", tmp_path / "engine")
    assert len(full.comparisons) == 3
    assert not full.stopped_early

    early = compare_testcase(tmp_path / "tc", tmp_path / "engine", first_failure=True)
    assert len(early.comparisons) == 1
    assert early.stopped_early
    assert early.first_failure.name == "a"


def test_engine_manifest_is_honoured(tmp_path: Path) -> None:
    """SPEC §22: an engine may declare its outputs rather than match filenames."""
    values = np.ones(4, dtype=np.float32)
    _make_testcase(tmp_path / "tc", {"out": values})
    codec.write_array(tmp_path / "engine" / "weird_name.bin", values)
    (tmp_path / "engine" / "manifest.json").write_text(
        json.dumps({"outputs": [{"name": "out", "payload": "weird_name.bin"}]})
    )

    report = compare_testcase(tmp_path / "tc", tmp_path / "engine")
    assert report.status == STATUS_PASS


def test_testcase_reference_payload_cannot_escape_directory(tmp_path: Path) -> None:
    testcase = tmp_path / "tc"
    _make_testcase(testcase, {"out": np.ones(4, dtype=np.float32)})
    manifest_path = testcase / "testcase.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["outputs"][0]["payload"] = "../outside.irtensor"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="escapes root"):
        compare_testcase(testcase, tmp_path / "engine")


def test_engine_manifest_payload_cannot_escape_directory(tmp_path: Path) -> None:
    values = np.ones(4, dtype=np.float32)
    _make_testcase(tmp_path / "tc", {"out": values})
    codec.write_array(tmp_path / "outside.irtensor", values)
    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "manifest.json").write_text(
        json.dumps({"outputs": [{"name": "out", "payload": "../outside.irtensor"}]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="escapes root"):
        compare_testcase(tmp_path / "tc", engine)


def test_engine_manifest_symlink_cannot_escape_directory(tmp_path: Path) -> None:
    values = np.ones(4, dtype=np.float32)
    _make_testcase(tmp_path / "tc", {"out": values})
    engine = tmp_path / "engine"
    engine.mkdir()
    outside = tmp_path / "outside-manifest.json"
    outside.write_text(json.dumps({"outputs": []}), encoding="utf-8")
    try:
        (engine / "manifest.json").symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")

    with pytest.raises(ValueError, match="escapes root"):
        compare_testcase(tmp_path / "tc", engine)


def test_output_name_cannot_escape_engine_directory_fallback(tmp_path: Path) -> None:
    values = np.ones(4, dtype=np.float32)
    _make_testcase(tmp_path / "tc", {"out": values})
    manifest_path = tmp_path / "tc" / "testcase.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["outputs"][0]["name"] = "../outside"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    codec.write_array(tmp_path / "outside.irtensor", values)

    with pytest.raises(ValueError, match="boundary_name_invalid"):
        compare_testcase(tmp_path / "tc", tmp_path / "engine")


def test_report_contains_spec_appendix_b_fields(tmp_path: Path) -> None:
    reference = np.zeros((2, 2), dtype=np.float32)
    actual = reference.copy()
    actual[1, 1] = 0.25
    _make_testcase(tmp_path / "tc", {"out": reference})
    codec.write_array(tmp_path / "engine" / "out.irtensor", actual)

    report = compare_testcase(tmp_path / "tc", tmp_path / "engine")
    text = render_report(report, verbose=True)

    for expected in (
        "First divergence:",
        "max_abs_error:",
        "cosine_similarity:",
        "First mismatching element:",
        "index:     [1, 1]",
        "Result: FAIL",
    ):
        assert expected in text, text

    payload = report.to_dict()
    assert payload["status"] == "fail"
    assert payload["first_failure"]["metrics"]["max_abs_error"] == pytest.approx(0.25)
    assert payload["first_failure"]["metrics"]["first_mismatch"]["index"] == [1, 1]
    # The JSON form must be serialisable for agent/CI consumption (SPEC §42).
    json.dumps(payload)


def test_compare_testcase_prevalidated_skips_revalidation_and_stays_compatible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inferref.compare import compare as compare_mod
    from inferref.testcase.validate import require_valid_testcase

    values = np.arange(4, dtype=np.float32)
    tc_dir = tmp_path / "tc"
    eng_dir = tmp_path / "engine"
    _make_testcase(tc_dir, {"out": values})
    codec.write_array(eng_dir / "out.irtensor", values)

    validation = require_valid_testcase(tc_dir)

    calls = 0
    orig_req = compare_mod.require_valid_testcase

    def counted_req(path):
        nonlocal calls
        calls += 1
        return orig_req(path)

    monkeypatch.setattr(compare_mod, "require_valid_testcase", counted_req)

    # Pre-validated path skips require_valid_testcase
    prevalidated_report = compare_testcase(tc_dir, eng_dir, validated_testcase=validation)
    assert prevalidated_report.status == STATUS_PASS
    assert calls == 0

    # Omitting validated_testcase preserves backwards compatibility
    default_report = compare_testcase(tc_dir, eng_dir)
    assert default_report.status == STATUS_PASS
    assert calls == 1


def test_execute_adapter_validates_testcase_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inferref.agent import executor as executor_mod
    from inferref.agent.protocol import (
        ENGINE_ADAPTER_FORMAT,
        ENGINE_ADAPTER_VERSION,
        EngineAdapter,
    )
    from inferref.compare import compare as compare_mod

    values = np.arange(4, dtype=np.float32)
    tc_dir = tmp_path / "tc"
    _make_testcase(tc_dir, {"out": values})

    adapter_path = tmp_path / "adapter.json"
    adapter_path.write_text(
        json.dumps(
            {
                "format": ENGINE_ADAPTER_FORMAT,
                "format_version": ENGINE_ADAPTER_VERSION,
                "name": "copy-py",
                "target_device": "cpu",
                "capabilities": {
                    "device_types": ["cpu"],
                    "dtypes": ["float32"],
                    "max_rank": 4,
                    "features": [],
                },
                "command": [
                    "{python}",
                    "-c",
                    "import shutil, sys; from pathlib import Path; "
                    "shutil.copytree(Path(sys.argv[1]) / 'reference', Path(sys.argv[2]), dirs_exist_ok=True)",
                    "{testcase}",
                    "{output}",
                ],
            }
        ),
        encoding="utf-8",
    )
    adapter = EngineAdapter.load(adapter_path)

    calls = 0
    orig_req = executor_mod.require_valid_testcase

    def counted_req(path):
        nonlocal calls
        calls += 1
        return orig_req(path)

    monkeypatch.setattr(executor_mod, "require_valid_testcase", counted_req)
    monkeypatch.setattr(compare_mod, "require_valid_testcase", counted_req)

    result = executor_mod.execute_adapter(tc_dir, adapter, tmp_path / "runs")
    assert result["status"] == "pass"
    assert calls == 1

