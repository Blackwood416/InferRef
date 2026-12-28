"""Tests for Evidence v0.1 normalization and Fixture Matrix (0.10 L3)."""

from __future__ import annotations

import pytest

from inferref.alignment.evidence import (
    build_comparison_evidence,
    build_manual_note_evidence,
    is_comparable,
)
from inferref.alignment.matrix import build_fixture_matrix
from inferref.alignment.schema import AlignmentSnapshot

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64


def _mock_session(engine_rev: str = "rev-1") -> AlignmentSnapshot:
    return AlignmentSnapshot(
        session_id="al-1234567812345678",
        created_at="2026-09-03T00:00:00Z",
        updated_at="2026-09-03T00:00:00Z",
        last_event_seq=1,
        source={"trace": {"path": "trace.irtrace", "metadata_sha256": DIGEST_A}},
        target={
            "model": "model",
            "engine": "engine",
            "adapter": {"path": "adapter.json", "normalized_sha256": DIGEST_B},
        },
        required_fixture_kinds=("reference_derived",),
    )


def _mock_provenance(engine_rev: str = "rev-1") -> dict:
    return {
        "trace_metadata_sha256": DIGEST_A,
        "testcase": {"path": "testcases/tc1", "tree_sha256": DIGEST_C},
        "run_record": {"path": "runs/run1/inferref-run.json", "sha256": DIGEST_C},
        "adapter_normalized_sha256": DIGEST_B,
        "engine_identity": {"kind": "git", "revision": engine_rev, "dirty": False},
        "effective_comparison_sha256": DIGEST_A,
    }


def test_build_comparison_evidence_observations() -> None:
    # Pass report
    pass_report = {"status": "pass", "results": {"out": {"status": "pass"}}}
    ev_pass = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=_mock_provenance(),
        comparison_report=pass_report,
    )
    assert ev_pass.result == "pass"
    assert ev_pass.observations["outputs_match"] is True
    assert ev_pass.observations["layout_match"] is True
    assert ev_pass.observations["provided_inputs_valid"] is True
    # Crucial 0.10 invariant: engine inputs never claimed to be observed
    assert ev_pass.observations["engine_inputs_observed"] is False
    assert ev_pass.observations["first_failure"] is None

    # Fail report with first_failure
    fail_report = {
        "status": "fail",
        "first_failure": {"output": "out", "max_abs_error": 0.123},
        "diagnostics": {"layout_mismatch": False},
    }
    ev_fail = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=_mock_provenance(),
        comparison_report=fail_report,
    )
    assert ev_fail.result == "fail"
    assert ev_fail.observations["outputs_match"] is False
    assert ev_fail.observations["first_failure"]["max_abs_error"] == 0.123

    # Layout failure report
    layout_fail_report = {
        "status": "fail",
        "first_failure": {"output": "out", "max_abs_error": 0.0},
        "diagnostics": {"layout_mismatch": True},
    }
    ev_layout = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=_mock_provenance(),
        comparison_report=layout_fail_report,
    )
    assert ev_layout.observations["layout_match"] is False


def test_comparability_equivalence_class() -> None:
    ev1 = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": ["fp16"]},
        provenance=_mock_provenance("rev-1"),
        comparison_report={"status": "pass"},
    )
    ev2 = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": ["fp16"]},
        provenance=_mock_provenance("rev-1"),
        comparison_report={"status": "fail", "first_failure": {"max_abs_error": 0.5}},
    )
    # Same boundary, fixture, testcase, adapter, engine, policy
    assert is_comparable(ev1, ev2)

    # Different engine revision -> not comparable
    ev3 = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": ["fp16"]},
        provenance=_mock_provenance("rev-2"),
        comparison_report={"status": "pass"},
    )
    assert not is_comparable(ev1, ev3)


def test_fixture_matrix_state_aggregation_and_stale_detection() -> None:
    session = _mock_session()
    prov_rev1 = _mock_provenance("rev-1")

    # 1. Synthetic pass alone does not verify a boundary requiring reference_derived
    ev_synth = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "synthetic", "tags": []},
        provenance=prov_rev1,
        comparison_report={"status": "pass"},
        created_at="2026-09-03T00:10:00Z",
    )
    matrix = build_fixture_matrix([ev_synth], session, known_boundaries=["region:1", "region:2"])
    assert matrix.boundary_states["region:1"] == "untested"
    assert matrix.boundary_states["region:2"] == "untested"

    # 2. Reference-derived pass verifies the boundary
    ev_ref = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov_rev1,
        comparison_report={"status": "pass"},
        created_at="2026-09-03T00:20:00Z",
    )
    matrix = build_fixture_matrix([ev_synth, ev_ref], session, known_boundaries=["region:1"])
    assert matrix.boundary_states["region:1"] == "verified"
    assert matrix.verified_boundaries == ("region:1",)

    # 3. Newer failing evidence makes it failing
    ev_fail = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov_rev1,
        comparison_report={"status": "fail"},
        created_at="2026-09-03T00:30:00Z",
    )
    matrix = build_fixture_matrix([ev_synth, ev_ref, ev_fail], session, known_boundaries=["region:1"])
    assert matrix.boundary_states["region:1"] == "failing"

    # 4. Changing engine revision marks previous verification as stale
    matrix_rev2 = build_fixture_matrix(
        [ev_ref],
        session,
        known_boundaries=["region:1"],
        active_engine_identity={"kind": "git", "revision": "rev-2", "dirty": False},
    )
    assert matrix_rev2.boundary_states["region:1"] == "stale"
    assert matrix_rev2.stale_boundaries == ("region:1",)


def test_workflow_metrics_and_notes() -> None:
    session = _mock_session()
    ev1 = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "synthetic", "tags": []},
        provenance=_mock_provenance("rev-1"),
        comparison_report={"status": "pass"},
    )
    ev2 = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=_mock_provenance("rev-1"),
        comparison_report={"status": "pass"},
    )
    note1 = build_manual_note_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        category="custom-tool",
        reason="inspected memory dump",
        duration_minutes=15.0,
    )
    note2 = build_manual_note_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        category="milestone",
        reason="model matches reference",
        milestone="first-correct-model",
        created_at="2026-09-03T01:00:00Z",
    )

    matrix = build_fixture_matrix([ev1, ev2, note1, note2], session, known_boundaries=["region:1"])
    metrics = matrix.metrics
    assert metrics["inferref_validation_steps"] == 2
    assert metrics["ad_hoc_debugging_steps"] == 1
    assert metrics["ad_hoc_debugging_minutes"] == 15.0
    # 2 validation steps / (2 + 1 ad-hoc) = 2/3 = 0.6667
    assert metrics["adoption_ratio"] == 0.6667
    assert metrics["tfcm_seconds"] == 3600.0

    # Note without duration reports ad_hoc_debugging_minutes as None (unknown)
    note_no_dur = build_manual_note_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        category="custom-tool",
        reason="quick inspect without duration",
    )
    matrix_no_dur = build_fixture_matrix([ev1, ev2, note_no_dur], session, known_boundaries=["region:1"])
    assert matrix_no_dur.metrics["ad_hoc_debugging_steps"] == 1
    assert matrix_no_dur.metrics["ad_hoc_debugging_minutes"] is None

    # If partial notes lack duration, ad_hoc_debugging_minutes must also be None (unknown)
    note_with_dur = build_manual_note_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        category="custom-tool",
        reason="note with duration",
        duration_minutes=5.0,
    )
    matrix_partial_dur = build_fixture_matrix(
        [ev1, ev2, note_with_dur, note_no_dur],
        session,
        known_boundaries=["region:1"],
    )
    assert matrix_partial_dur.metrics["ad_hoc_debugging_steps"] == 2
    assert matrix_partial_dur.metrics["ad_hoc_debugging_minutes"] is None

    # Test numerical_alignment_time_seconds
    ev_fail_early = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=_mock_provenance("rev-1"),
        comparison_report={"status": "fail"},
        created_at="2026-09-03T00:30:00Z",
    )
    ev_pass_late = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=_mock_provenance("rev-1"),
        comparison_report={"status": "pass"},
        created_at="2026-09-03T01:00:00Z",
    )
    # When session.status is "aligning", numerical_alignment_time_seconds must be None
    matrix_nat_aligning = build_fixture_matrix(
        [ev_fail_early, ev_pass_late],
        session,
        known_boundaries=["region:1"],
    )
    assert matrix_nat_aligning.metrics["numerical_alignment_time_seconds"] is None

    # Even with verified + unsupported boundaries, if session is still aligning, must be None
    ev_unsupported = build_comparison_evidence(
        subject={"boundary": "region:2", "name": "layer2"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=_mock_provenance("rev-1"),
        comparison_report={"status": "unsupported"},
        created_at="2026-09-03T01:05:00Z",
    )
    matrix_nat_unsupp = build_fixture_matrix(
        [ev_fail_early, ev_pass_late, ev_unsupported],
        session,
        known_boundaries=["region:1", "region:2"],
    )
    assert matrix_nat_unsupp.metrics["numerical_alignment_time_seconds"] is None

    # When session.status is "verified", numerical_alignment_time_seconds is computed
    verified_session = AlignmentSnapshot(
        session_id=session.session_id,
        created_at=session.created_at,
        updated_at="2026-09-03T01:00:00Z",
        status="verified",
        last_event_seq=2,
        source=session.source,
        target=session.target,
        required_fixture_kinds=session.required_fixture_kinds,
    )
    from inferref.alignment.schema import AlignmentEvent
    fail_event = AlignmentEvent(
        seq=1,
        timestamp="2026-09-03T00:30:00Z",
        event="boundary_failed",
        data={"boundary": "region:1"},
        evidence_ids=[ev_fail_early.id],
    )
    pass_event = AlignmentEvent(
        seq=2,
        timestamp="2026-09-03T01:00:00Z",
        event="boundary_verified",
        data={"boundary": "region:1"},
        evidence_ids=[ev_pass_late.id],
    )
    ver_event = AlignmentEvent(
        seq=3,
        timestamp="2026-09-03T01:00:00Z",
        event="session_verified",
        data={"verified_boundaries": ["region:1"]},
    )
    matrix_nat_verified = build_fixture_matrix(
        [ev_fail_early, ev_pass_late],
        verified_session,
        known_boundaries=["region:1"],
        events=[fail_event, pass_event, ver_event],
    )
    assert matrix_nat_verified.metrics["numerical_alignment_time_seconds"] == 1800.0


def test_build_comparison_evidence_with_real_comparison_report() -> None:
    comp_report = {
        "format": "inferref-comparison-report",
        "format_version": "0.2",
        "status": "fail",
        "first_failure": {
            "name": "hidden_states",
            "metrics": {"max_abs_error": 0.042, "max_rel_error": 0.001},
            "layout": {
                "dtype_mismatch": False,
                "shape_mismatch": False,
                "stride_mismatch": True,
                "storage_offset_mismatch": False,
            },
        },
        "comparisons": [
            {
                "name": "hidden_states",
                "status": "fail",
                "metrics": {"max_abs_error": 0.042, "max_rel_error": 0.001},
                "layout": {
                    "dtype_mismatch": False,
                    "shape_mismatch": False,
                    "stride_mismatch": True,
                    "storage_offset_mismatch": False,
                },
            }
        ],
    }
    ev = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=_mock_provenance(),
        comparison_report=comp_report,
    )
    assert ev.result == "fail"
    assert ev.observations["outputs_match"] is False
    assert ev.observations["layout_match"] is False
    assert ev.observations["first_failure"]["output"] == "hidden_states"
    assert ev.observations["first_failure"]["max_abs_error"] == 0.042
    assert ev.observations["first_failure"]["max_rel_error"] == 0.001


def test_matrix_deterministic_evidence_ordering_same_timestamp_reverse_files() -> None:
    session = _mock_session()
    prov_old = _mock_provenance(engine_rev="rev-old")
    prov_new = _mock_provenance(engine_rev="rev-new")

    # Identical ISO timestamp string (same second)
    same_time = "2026-09-04T12:00:00Z"

    ev_pass = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov_old,
        comparison_report={"status": "pass"},
        created_at=same_time,
    )
    ev_fail = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov_new,
        comparison_report={"status": "fail", "mismatch_count": 10},
        created_at=same_time,
    )

    from inferref.alignment.schema import AlignmentEvent

    events = [
        AlignmentEvent(seq=1, timestamp=same_time, event="session_initialized", data={}),
        AlignmentEvent(seq=2, timestamp=same_time, event="boundary_verified", data={"boundary": "region:1"}, evidence_ids=[ev_pass.id]),
        AlignmentEvent(seq=3, timestamp=same_time, event="boundary_failed", data={"boundary": "region:1"}, evidence_ids=[ev_fail.id]),
    ]

    # Order 1: Reverse file order (ev_fail first, ev_pass second)
    matrix1 = build_fixture_matrix(
        [ev_fail, ev_pass],
        session,
        known_boundaries=["region:1"],
        events=events,
    )
    assert matrix1.active_engine["revision"] == "rev-new"
    assert matrix1.boundary_states["region:1"] == "failing"
    assert any(ev.id == ev_fail.id for ev in matrix1.current_evidence.values())

    # Order 2: Forward order (ev_pass first, ev_fail second)
    matrix2 = build_fixture_matrix(
        [ev_pass, ev_fail],
        session,
        known_boundaries=["region:1"],
        events=events,
    )
    assert matrix2.active_engine["revision"] == "rev-new"
    assert matrix2.boundary_states["region:1"] == "failing"
    assert any(ev.id == ev_fail.id for ev in matrix2.current_evidence.values())


def test_matrix_excludes_uncommitted_crash_orphans_and_accepts_prospective_evidence() -> None:
    session = _mock_session()
    prov_old = _mock_provenance("rev-old")
    prov_new = _mock_provenance("rev-new")

    # Committed evidence: rev-old, verified
    ev_committed = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov_old,
        comparison_report={"status": "pass"},
        created_at="2026-09-03T00:10:00Z",
    )

    # Crash orphan evidence: written to disk during an interrupted run, rev-new, failing
    # NOT referenced by any event in events.jsonl
    ev_orphan = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov_new,
        comparison_report={"status": "fail", "mismatch_count": 5},
        created_at="2026-09-03T00:20:00Z",
    )

    from inferref.alignment.schema import AlignmentEvent

    events = [
        AlignmentEvent(seq=1, timestamp="2026-09-03T00:00:00Z", event="session_initialized", data={}),
        AlignmentEvent(
            seq=2,
            timestamp="2026-09-03T00:10:00Z",
            event="boundary_verified",
            data={"boundary": "region:1"},
            evidence_ids=[ev_committed.id],
        ),
    ]

    # When building matrix from loaded evidence (which includes the orphan on disk):
    matrix_reloaded = build_fixture_matrix(
        [ev_committed, ev_orphan],
        session,
        known_boundaries=["region:1"],
        events=events,
    )
    # The orphan MUST be excluded: active_engine remains rev-old, boundary state remains verified
    assert matrix_reloaded.active_engine["revision"] == "rev-old"
    assert matrix_reloaded.boundary_states["region:1"] == "verified"
    assert any(ev.id == ev_committed.id for ev in matrix_reloaded.current_evidence.values())
    assert not any(ev.id == ev_orphan.id for ev in matrix_reloaded.current_evidence.values())

    # Now runner executes a new prospective run with prospective_evidence:
    ev_prospective = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov_new,
        comparison_report={"status": "fail", "mismatch_count": 2},
        created_at="2026-09-03T00:30:00Z",
    )
    matrix_prospective = build_fixture_matrix(
        [ev_committed, ev_orphan],
        session,
        known_boundaries=["region:1"],
        events=events,
        prospective_evidence=ev_prospective,
    )
    # The prospective candidate is evaluated as newest, while the crash orphan remains excluded
    assert matrix_prospective.active_engine["revision"] == "rev-new"
    assert matrix_prospective.boundary_states["region:1"] == "failing"
    assert any(ev.id == ev_prospective.id for ev in matrix_prospective.current_evidence.values())
    assert not any(ev.id == ev_orphan.id for ev in matrix_prospective.current_evidence.values())


def test_fixture_matrix_duplicate_prospective_and_none_ids() -> None:
    from types import SimpleNamespace

    session = _mock_session()
    prov = _mock_provenance("rev-1")

    ev_existing = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov,
        comparison_report={"status": "pass"},
        created_at="2026-09-03T00:10:00Z",
        evidence_id="ev-11111111",
    )
    # Prospective record duplicating an existing evidence_list ID must be ignored
    ev_dup_existing = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov,
        comparison_report={"status": "fail"},
        created_at="2026-09-03T00:20:00Z",
        evidence_id="ev-11111111",
    )
    # Duplicate IDs within prospective_list: only the first is kept
    ev_prosp_first = build_comparison_evidence(
        subject={"boundary": "region:2", "name": "layer2"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov,
        comparison_report={"status": "pass"},
        created_at="2026-09-03T00:30:00Z",
        evidence_id="ev-22222222",
    )
    ev_prosp_dup = build_comparison_evidence(
        subject={"boundary": "region:2", "name": "layer2"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov,
        comparison_report={"status": "fail"},
        created_at="2026-09-03T00:40:00Z",
        evidence_id="ev-22222222",
    )

    matrix = build_fixture_matrix(
        [ev_existing],
        session,
        known_boundaries=["region:1", "region:2"],
        prospective_evidence=[ev_dup_existing, ev_prosp_first, ev_prosp_dup],
    )
    cell_1 = ("region:1", "reference_derived", (), DIGEST_C, DIGEST_A)
    cell_2 = ("region:2", "reference_derived", (), DIGEST_C, DIGEST_A)

    assert matrix.boundary_states == {"region:1": "verified", "region:2": "verified"}
    assert set(matrix.current_evidence.keys()) == {cell_1, cell_2}
    assert matrix.current_evidence[cell_1] is ev_existing
    assert matrix.current_evidence[cell_2] is ev_prosp_first
    assert matrix.historical_evidence == {}
    assert matrix.to_dict() == {
        "boundary_states": {"region:1": "verified", "region:2": "verified"},
        "metrics": {
            "inferref_validation_steps": 2,
            "engine_builds_count": 1,
            "run_records_count": 1,
            "ad_hoc_debugging_steps": 0,
            "ad_hoc_debugging_minutes": 0.0,
            "numerical_alignment_time_seconds": None,
            "tfcm_seconds": None,
            "adoption_ratio": 1.0,
            "adoption_complete": False,
            "boundary_counts": {
                "verified": 2,
                "failing": 0,
                "untested": 0,
                "stale": 0,
                "unsupported": 0,
                "blocked": 0,
            },
        },
        "active_engine_identity": {"kind": "git", "revision": "rev-1", "dirty": False},
        "counts": {"verified": 2, "failing": 0, "untested": 0, "stale": 0},
    }

    # Exact None-ID deduplication parity:
    # 1) When evidence_list already has a None ID, prospective None ID is skipped.
    none_existing = SimpleNamespace(
        id=None,
        type="numerical_comparison",
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov,
        result="pass",
        created_at="2026-09-03T00:10:00Z",
    )
    none_prospective = SimpleNamespace(
        id=None,
        type="numerical_comparison",
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov,
        result="fail",
        created_at="2026-09-03T00:20:00Z",
    )
    matrix_none_existing = build_fixture_matrix(
        [none_existing],  # type: ignore[list-item]
        session,
        known_boundaries=["region:1"],
        prospective_evidence=[none_prospective],  # type: ignore[list-item]
    )
    assert matrix_none_existing.boundary_states == {"region:1": "verified"}
    assert matrix_none_existing.current_evidence[cell_1] is none_existing
    assert matrix_none_existing.historical_evidence == {}
    assert matrix_none_existing.metrics["inferref_validation_steps"] == 1

    # 2) When only prospective_list has None IDs, only the first None ID is appended.
    none_prospective_2 = SimpleNamespace(
        id=None,
        type="numerical_comparison",
        subject={"boundary": "region:2", "name": "layer2"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov,
        result="pass",
        created_at="2026-09-03T00:30:00Z",
    )
    matrix_none_prosp = build_fixture_matrix(
        [ev_existing],
        session,
        known_boundaries=["region:1", "region:2"],
        prospective_evidence=[none_prospective, none_prospective_2],  # type: ignore[list-item]
    )
    assert matrix_none_prosp.boundary_states == {"region:1": "failing", "region:2": "untested"}
    assert matrix_none_prosp.current_evidence[cell_1] is none_prospective
    assert matrix_none_prosp.historical_evidence[cell_1] == [ev_existing]
    assert matrix_none_prosp.metrics["inferref_validation_steps"] == 2


def test_fixture_matrix_tied_timestamps_eviction_and_stale_boundaries(monkeypatch) -> None:
    import inferref.alignment.matrix as matrix_mod

    session = _mock_session()
    prov_old = _mock_provenance("rev-1")
    prov_new = _mock_provenance("rev-2")
    tied_ts = "2026-09-03T00:30:00Z"

    # Region 1: two comparable records with tied timestamps (no events -> evidence_index breaks ties).
    # First is fail (evicted), second is pass (wins) -> must be verified, not failing.
    ev_r1_fail = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov_new,
        comparison_report={"status": "fail"},
        created_at=tied_ts,
        evidence_id="ev-aaaaaaaa",
    )
    ev_r1_pass = build_comparison_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov_new,
        comparison_report={"status": "pass"},
        created_at=tied_ts,
        evidence_id="ev-bbbbbbbb",
    )
    # Region 2: only historical evidence from old engine -> stale
    ev_r2_stale = build_comparison_evidence(
        subject={"boundary": "region:2", "name": "layer2"},
        fixture={"kind": "reference_derived", "tags": []},
        provenance=prov_old,
        comparison_report={"status": "pass"},
        created_at="2026-09-03T00:10:00Z",
        evidence_id="ev-cccccccc",
    )

    parse_calls = 0
    orig_parse = matrix_mod._parse_timestamp

    def _counting_parse(iso_str: str):
        nonlocal parse_calls
        parse_calls += 1
        return orig_parse(iso_str)

    monkeypatch.setattr(matrix_mod, "_parse_timestamp", _counting_parse)

    matrix = build_fixture_matrix(
        [ev_r2_stale, ev_r1_fail, ev_r1_pass],
        session,
        known_boundaries=["region:1", "region:2", "region:3"],
    )

    cell_r1 = ("region:1", "reference_derived", (), DIGEST_C, DIGEST_A)
    cell_r2 = ("region:2", "reference_derived", (), DIGEST_C, DIGEST_A)

    assert matrix.active_engine_identity == {"kind": "git", "revision": "rev-2", "dirty": False}
    assert matrix.boundary_states == {
        "region:1": "verified",
        "region:2": "stale",
        "region:3": "untested",
    }
    assert matrix.current_evidence == {cell_r1: ev_r1_pass}
    assert matrix.historical_evidence == {
        cell_r2: [ev_r2_stale],
        cell_r1: [ev_r1_fail],
    }
    assert matrix.to_dict() == {
        "boundary_states": {
            "region:1": "verified",
            "region:2": "stale",
            "region:3": "untested",
        },
        "metrics": {
            "inferref_validation_steps": 3,
            "engine_builds_count": 2,
            "run_records_count": 1,
            "ad_hoc_debugging_steps": 0,
            "ad_hoc_debugging_minutes": 0.0,
            "numerical_alignment_time_seconds": None,
            "tfcm_seconds": None,
            "adoption_ratio": 1.0,
            "adoption_complete": False,
            "boundary_counts": {
                "verified": 1,
                "failing": 0,
                "untested": 1,
                "stale": 1,
                "unsupported": 0,
                "blocked": 0,
            },
        },
        "active_engine_identity": {"kind": "git", "revision": "rev-2", "dirty": False},
        "counts": {"verified": 1, "failing": 0, "untested": 1, "stale": 1},
    }
    # Order keys are precomputed once per record (3 records + 1 session_start + 1 failing_numerical_times = 5)
    assert parse_calls <= 5


def _build_scaling_inputs(num_boundaries: int, num_prospective: int = 0):
    prov_cur = _mock_provenance("rev-2")
    prov_old = _mock_provenance("rev-1")
    boundaries = [f"region:{i:04d}" for i in range(num_boundaries)]
    evidence = []
    for i, b in enumerate(boundaries):
        evidence.append(
            build_comparison_evidence(
                subject={"boundary": b, "name": f"layer{i}"},
                fixture={"kind": "reference_derived", "tags": []},
                provenance=prov_old if i % 5 == 0 else prov_cur,
                comparison_report={"status": "pass"},
                created_at=f"2026-09-03T00:{(i // 60) % 60:02d}:{i % 60:02d}Z",
                evidence_id=f"ev-{i:08x}0001",
            )
        )
        evidence.append(
            build_comparison_evidence(
                subject={"boundary": b, "name": f"layer{i}"},
                fixture={"kind": "reference_derived", "tags": []},
                provenance=prov_cur,
                comparison_report={"status": "pass"},
                created_at=f"2026-09-03T01:{(i // 60) % 60:02d}:{i % 60:02d}Z",
                evidence_id=f"ev-{i:08x}0002",
            )
        )
    prospective = [
        build_comparison_evidence(
            subject={"boundary": boundaries[j % num_boundaries], "name": f"layer{j}"},
            fixture={"kind": "reference_derived", "tags": []},
            provenance=prov_cur,
            comparison_report={"status": "pass"},
            created_at=f"2026-09-03T02:{(j // 60) % 60:02d}:{j % 60:02d}Z",
            evidence_id=f"ev-f{j:07x}0003",
        )
        for j in range(num_prospective)
    ]
    return boundaries, evidence, prospective


def test_fixture_matrix_subquadratic_work_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    import inferref.alignment.matrix as matrix_mod

    session = _mock_session()
    orig_parse = matrix_mod._parse_timestamp
    orig_engine_eq = matrix_mod.engine_identities_equal
    orig_normalize = matrix_mod.normalize_engine_identity

    def _measure_work(num_boundaries: int, num_prospective: int = 0) -> dict[str, int]:
        boundaries, evidence, prospective = _build_scaling_inputs(
            num_boundaries, num_prospective
        )
        counts = {"parse": 0, "engine_eq": 0, "normalize": 0}

        def _counting_parse(iso_str: str):
            counts["parse"] += 1
            return orig_parse(iso_str)

        def _counting_engine_eq(left, right):
            counts["engine_eq"] += 1
            return orig_engine_eq(left, right)

        def _counting_normalize(identity):
            counts["normalize"] += 1
            return orig_normalize(identity)

        with monkeypatch.context() as mp:
            mp.setattr(matrix_mod, "_parse_timestamp", _counting_parse)
            mp.setattr(matrix_mod, "engine_identities_equal", _counting_engine_eq)
            mp.setattr(matrix_mod, "normalize_engine_identity", _counting_normalize)
            res = build_fixture_matrix(
                evidence,
                session,
                known_boundaries=boundaries,
                prospective_evidence=prospective or None,
            )

        total_records = len(evidence) + len(prospective)
        assert res.to_dict()["counts"]["verified"] == num_boundaries
        assert res.metrics["inferref_validation_steps"] == total_records
        # Each record's timestamp is parsed once (+1 for session.created_at).
        assert counts["parse"] == total_records + 1
        # Engine identity equality is checked once per numerical record.
        assert counts["engine_eq"] == total_records
        # Normalization runs at most twice per record (active_engine scan + distinct_engines).
        assert counts["normalize"] <= 2 * total_records
        return counts

    # 4x increase in boundaries & evidence: linear work grows ~4x, quadratic grows ~16x.
    small = _measure_work(50)
    large = _measure_work(200)
    assert large["parse"] / small["parse"] <= 4.5
    assert large["engine_eq"] / small["engine_eq"] <= 4.5
    assert large["normalize"] / small["normalize"] <= 4.5

    # 4x increase with prospective evidence: linear work grows ~4x, O(P*(E+P)) grows ~16x.
    p_small = _measure_work(50, num_prospective=25)
    p_large = _measure_work(200, num_prospective=100)
    assert p_large["parse"] / p_small["parse"] <= 4.5
    assert p_large["engine_eq"] / p_small["engine_eq"] <= 4.5
    assert p_large["normalize"] / p_small["normalize"] <= 4.5


@pytest.mark.benchmark
def test_fixture_matrix_subquadratic_scaling() -> None:
    import statistics
    import time

    session = _mock_session()

    def _median_seconds(num_boundaries: int, num_prospective: int = 0, repeats: int = 3) -> float:
        boundaries, evidence, prospective = _build_scaling_inputs(
            num_boundaries, num_prospective
        )
        # Warmup and correctness check
        res = build_fixture_matrix(
            evidence,
            session,
            known_boundaries=boundaries,
            prospective_evidence=prospective or None,
        )
        assert res.to_dict()["counts"]["verified"] == num_boundaries
        samples = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            build_fixture_matrix(
                evidence,
                session,
                known_boundaries=boundaries,
                prospective_evidence=prospective or None,
            )
            samples.append(time.perf_counter() - t0)
        return statistics.median(samples)

    # 8x increase in boundaries & evidence: O(N log N) grows ~8-10x, O(N^2) grows ~64x.
    t_small = _median_seconds(200)
    t_large = _median_seconds(1600)
    assert t_large / max(t_small, 1e-6) < 25.0, (
        f"Expected sub-quadratic boundary scaling for 8x input, got {t_large / t_small:.1f}x "
        f"({t_small * 1000:.2f}ms -> {t_large * 1000:.2f}ms)"
    )

    # 6x increase with prospective evidence: O(E + P + B log B) grows ~6-8x, O(P*(E+P)) grows ~36x.
    t_p_small = _median_seconds(200, num_prospective=100)
    t_p_large = _median_seconds(1200, num_prospective=600)
    assert t_p_large / max(t_p_small, 1e-6) < 20.0, (
        f"Expected sub-quadratic prospective scaling for 6x input, got {t_p_large / t_p_small:.1f}x "
        f"({t_p_small * 1000:.2f}ms -> {t_p_large * 1000:.2f}ms)"
    )

