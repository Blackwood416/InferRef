from __future__ import annotations

import json
from pathlib import Path

import pytest

from inferref.alignment.hashing import (
    HashingError,
    normalize_adapter,
    normalized_adapter_sha256,
    sha256_file,
    tree_sha256,
)
from inferref.alignment.schema import (
    AlignmentEvent,
    AlignmentSchemaError,
    Evidence,
    make_evidence_id,
)
from inferref.alignment.store import (
    AlignmentIntegrityError,
    AlignmentLockedError,
    AlignmentSequenceError,
    AlignmentStaleLockError,
    AlignmentStore,
    validate_internal_path,
)

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64


def _store(tmp_path: Path) -> AlignmentStore:
    return AlignmentStore.initialize(
        tmp_path / "alignment",
        trace_path=tmp_path / "trace.irtrace",
        adapter_path=tmp_path / "adapter.json",
        trace_metadata_digest=DIGEST_A,
        adapter_digest=DIGEST_B,
        target_model="model",
        target_engine="engine",
    )


def _manual_note(evidence_id: str | None = None) -> Evidence:
    return Evidence(
        id=evidence_id or make_evidence_id(),
        created_at="2026-09-03T00:00:00Z",
        type="manual_note",
        subject={"boundary": "region:1", "name": "root"},
        fixture={"kind": "other", "tags": []},
        result="recorded",
        observations={},
        provenance={},
        note={"category": "custom-tool", "reason": "inspect a custom dump"},
    )


def test_initialize_is_atomic_and_loads_layout(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.manifest_path.is_file()
    assert store.events_path.is_file()
    assert (store.root / "evidence").is_dir()
    assert (store.root / "testcases").is_dir()
    assert (store.root / "runs").is_dir()
    assert (store.root / "reports").is_dir()
    loaded = AlignmentStore.load(store.root, validate_artifacts=False)
    assert loaded.snapshot.session_id == store.snapshot.session_id
    assert loaded.snapshot.last_event_seq == 1
    assert loaded.events[0].event == "session_initialized"

    with pytest.raises(FileExistsError):
        AlignmentStore.initialize(
            store.root,
            trace_path=tmp_path / "trace.irtrace",
            adapter_path=tmp_path / "adapter.json",
            trace_metadata_digest=DIGEST_A,
            adapter_digest=DIGEST_B,
        )


def test_manual_evidence_commit_is_immutable_and_replayed(tmp_path: Path) -> None:
    store = _store(tmp_path)
    evidence = _manual_note()
    store.commit_evidence(evidence)
    assert store.snapshot.last_event_seq == 2
    # A note event does not invent a numerical boundary state.
    assert "region:1" not in store.snapshot.boundaries
    with pytest.raises(AlignmentIntegrityError):
        store.commit_evidence(evidence)
    loaded = AlignmentStore.load(store.root, validate_artifacts=False)
    assert evidence.id in loaded.evidence
    assert loaded.snapshot.last_event_seq == 2


def test_replay_recovers_event_committed_before_snapshot(tmp_path: Path, monkeypatch) -> None:
    store = _store(tmp_path)
    evidence = _manual_note()

    # Simulate a process dying after the event append.  The test uses the
    # public evidence API's durable files and leaves alignment.json untouched.
    event = AlignmentEvent(
        seq=2,
        timestamp="2026-09-03T00:01:00Z",
        event="note_recorded",
        data={"category": "custom-tool"},
        evidence_ids=(evidence.id,),
    )
    evidence_path = store.root / "evidence" / f"{evidence.id}.json"
    evidence_path.write_text(json.dumps(evidence.to_dict()), encoding="utf-8")
    store.evidence[evidence.id] = evidence
    with store.events_path.open("ab") as stream:
        stream.write(
            (json.dumps(event.to_dict(), separators=(",", ":")) + "\n").encode()
        )
    recovered = AlignmentStore.load(store.root, validate_artifacts=False)
    assert recovered.snapshot.last_event_seq == 2
    assert recovered.snapshot.updated_at == event.timestamp
    assert recovered.rebuild_snapshot(persist=False).last_event_seq == 2


def test_sequence_gap_and_missing_evidence_fail_closed(tmp_path: Path) -> None:
    store = _store(tmp_path)
    raw = json.loads(store.events_path.read_text(encoding="utf-8")).copy()
    raw["seq"] = 3
    store.events_path.write_text(json.dumps(raw) + "\n", encoding="utf-8")
    with pytest.raises(AlignmentSequenceError):
        AlignmentStore.load(store.root, validate_artifacts=False)

    store = _store(tmp_path / "second")
    event = {
        "format": "inferref-alignment-event",
        "format_version": "0.1",
        "seq": 2,
        "timestamp": "2026-09-03T00:01:00Z",
        "event": "note_recorded",
        "data": {},
        "evidence_ids": ["ev-missing"],
    }
    with store.events_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event) + "\n")
    with pytest.raises(AlignmentIntegrityError, match="missing evidence"):
        AlignmentStore.load(store.root, validate_artifacts=False)


def test_internal_paths_and_digest_links_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        validate_internal_path(tmp_path, "../escape")
    with pytest.raises(ValueError):
        validate_internal_path(tmp_path, "C:/escape")
    with pytest.raises(ValueError):
        validate_internal_path(tmp_path, "a\\b")

    evidence = _manual_note()
    # Manual notes have no artifact links, but malformed numerical evidence is
    # rejected by schema before it can become an uncheckable audit record.
    raw = {
        **evidence.to_dict(),
        "id": make_evidence_id(),
        "type": "numerical_comparison",
        "result": "pass",
        "observations": {"provided_inputs_valid": True, "engine_inputs_observed": False},
        "provenance": {
            "trace_metadata_sha256": DIGEST_A,
            "testcase": {"path": "../escape", "tree_sha256": DIGEST_A},
            "run_record": {"path": "runs/r.json", "sha256": DIGEST_A},
            "adapter_normalized_sha256": DIGEST_B,
            "engine_identity": {"kind": "git", "revision": "abc", "dirty": False},
            "effective_comparison_sha256": DIGEST_A,
        },
    }
    with pytest.raises(AlignmentSchemaError):
        Evidence.from_dict(raw)


def test_live_and_stale_lock_recovery_are_explicit(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with store.lock():
        other = AlignmentStore.load(store.root, validate_artifacts=False)
        with pytest.raises(AlignmentLockedError, match="alignment_locked"):
            other.acquire_lock()

    store.lock_path.write_text(
        json.dumps(
            {
                "format": "inferref-alignment-lock",
                "format_version": "0.1",
                "pid": 2_147_483_647,
                "hostname": "test-host",
                "start_time": "2020-01-01T00:00:00Z",
                "token": "old",
            }
        ),
        encoding="utf-8",
    )
    # A foreign host is conservatively considered live.  A malformed local
    # lock is a stale lock but cannot be removed without explicit recovery.
    store.lock_path.write_text("not-json", encoding="utf-8")
    with pytest.raises(AlignmentStaleLockError, match="recover_stale_lock"):
        store.acquire_lock()
    assert store.recover_stale_lock() is True
    with store.lock():
        assert store.lock_path.is_file()


def test_tree_and_adapter_hashes_are_canonical_and_redacted(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    (tree / "b").mkdir(parents=True)
    (tree / "a.txt").write_text("a", encoding="utf-8")
    (tree / "b" / "z.txt").write_text("z", encoding="utf-8")
    first = tree_sha256(tree)
    (tree / "a.txt").touch()
    assert tree_sha256(tree) == first

    adapter = {
        "format": "inferref-engine-adapter",
        "format_version": "0.2",
        "name": "engine",
        "command": ["python", "{testcase}", "{output}"],
        "environment": {"TOKEN": "super-secret"},
        "capabilities": {"device_types": ["cpu"]},
    }
    normalized = normalize_adapter(adapter)
    assert "super-secret" not in json.dumps(normalized)
    changed = {**adapter, "environment": {"TOKEN": "another-secret"}}
    assert normalized_adapter_sha256(adapter) == normalized_adapter_sha256(changed)
    assert normalized_adapter_sha256({**adapter, "environment": {"OTHER": "value"}}) != normalized_adapter_sha256(adapter)

    try:
        (tree / "link").symlink_to(tree / "a.txt")
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable on this host")
    with pytest.raises(HashingError):
        tree_sha256(tree)


def test_lock_liveness_probe_does_not_terminate_process() -> None:
    import os
    import socket

    current_pid = os.getpid()
    info = {
        "format": "inferref-alignment-lock",
        "format_version": "0.1",
        "pid": current_pid,
        "hostname": socket.gethostname(),
        "start_time": "2026-09-03T00:00:00Z",
        "token": "probe-test",
    }
    # Current process must be recognized as alive (not stale)
    assert AlignmentStore._lock_is_stale(info) is False
    # And probe must not have terminated or mutated current process
    assert os.getpid() == current_pid

    # Stale PID on local host must be recognized as stale
    stale_info = {
        "format": "inferref-alignment-lock",
        "format_version": "0.1",
        "pid": 2_147_483_647,
        "hostname": socket.gethostname(),
        "start_time": "2020-01-01T00:00:00Z",
        "token": "dead",
    }
    assert AlignmentStore._lock_is_stale(stale_info) is True

    # Foreign host must be conservatively recognized as live (not stale)
    foreign_info = {
        "format": "inferref-alignment-lock",
        "format_version": "0.1",
        "pid": 2_147_483_647,
        "hostname": "other-host",
        "start_time": "2020-01-01T00:00:00Z",
        "token": "other",
    }
    assert AlignmentStore._lock_is_stale(foreign_info) is False


def test_stale_writer_rejected_and_log_preserved(tmp_path: Path) -> None:
    from inferref.alignment.evidence import build_manual_note_evidence
    from inferref.alignment.store import AlignmentConflictError

    # Two separate instances loaded concurrently at seq=1
    store_a = _store(tmp_path)
    session_dir = store_a.root
    store_b = AlignmentStore.load(session_dir)

    assert len(store_a.events) == 1
    assert len(store_b.events) == 1

    # Writer A commits a note evidence -> seq=2
    note_a = build_manual_note_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        category="custom-tool",
        reason="note from writer A",
    )
    store_a.commit_evidence(note_a)
    assert len(store_a.events) == 2
    assert store_a.events[-1].seq == 2

    # Writer B attempts to commit a note evidence while stale
    note_b = build_manual_note_evidence(
        subject={"boundary": "region:1", "name": "layer1"},
        category="custom-tool",
        reason="note from writer B",
    )
    with pytest.raises(AlignmentConflictError):
        store_b.commit_evidence(note_b)

    # Writer B attempts to commit an event while stale
    with pytest.raises(AlignmentConflictError):
        store_b.commit_event({"event": "note_recorded", "data": {"test": "val"}})

    # Disk must NOT have duplicate seq=2 or corrupted events.jsonl
    reloaded = AlignmentStore.load(session_dir)
    seqs = [e.seq for e in reloaded.events]
    assert seqs == [1, 2]


def test_read_last_non_empty_line_edge_cases(tmp_path: Path) -> None:
    from inferref.alignment.store import _read_last_non_empty_line

    # Empty file
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    assert _read_last_non_empty_line(empty, chunk_size=16) is None

    # Whitespace and blank lines only
    blank = tmp_path / "blank.jsonl"
    blank.write_bytes(b"\n  \r\n\t\n\r\n")
    assert _read_last_non_empty_line(blank, chunk_size=8) is None

    # Small file without trailing newline
    small_no_nl = tmp_path / "small_no_nl.jsonl"
    small_no_nl.write_text('{"seq":1}', encoding="utf-8")
    assert _read_last_non_empty_line(small_no_nl, chunk_size=64) == '{"seq":1}'

    # Trailing blank lines and Windows CRLF line endings
    crlf = tmp_path / "crlf.jsonl"
    crlf.write_bytes(b'{"seq":1}\r\n{"seq":2,"msg":"ok"}\r\n   \r\n\r\n')
    assert _read_last_non_empty_line(crlf, chunk_size=16) == '{"seq":2,"msg":"ok"}'

    # Multi-byte UTF-8 characters split across chunk boundaries
    # 4-byte emoji + 3-byte CJK repeated so chunk boundaries cut mid-codepoint
    utf8_payload = json.dumps({"seq": 7, "msg": "🚀中文测试" * 20}, ensure_ascii=False)
    utf8_file = tmp_path / "utf8.jsonl"
    utf8_file.write_bytes(b'{"seq":1}\n' + utf8_payload.encode("utf-8") + b"\n")
    for chunk_size in (7, 13, 32, 64):
        assert _read_last_non_empty_line(utf8_file, chunk_size=chunk_size) == utf8_payload

    # Oversized final line larger than chunk_size (> 3x chunk_size)
    oversized_payload = json.dumps({"seq": 99, "blob": "x" * 15000})
    oversized = tmp_path / "oversized.jsonl"
    oversized.write_bytes(b'{"seq":1}\n' + oversized_payload.encode("utf-8") + b"\n\n")
    assert _read_last_non_empty_line(oversized, chunk_size=4096) == oversized_payload


def test_verify_not_stale_reads_only_tail_and_handles_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    from inferref.alignment.store import AlignmentConflictError

    store = _store(tmp_path)
    # Grow events.jsonl well beyond the 4096-byte tail chunk size.
    for i in range(40):
        store.commit_event(
            {
                "event": "boundary_verified",
                "data": {"boundary": f"layer:{i}", "name": f"layer_{i}", "note": "a" * 200},
            }
        )
    file_size = store.events_path.stat().st_size
    assert file_size > 12_000

    # Spy on bytes read from events.jsonl during _verify_not_stale_locked.
    real_open = builtins.open
    bytes_read_from_events = 0

    class _CountingBinaryReader:
        def __init__(self, stream):
            self._stream = stream

        def read(self, size=-1):
            nonlocal bytes_read_from_events
            data = self._stream.read(size)
            bytes_read_from_events += len(data)
            return data

        def __getattr__(self, name):
            return getattr(self._stream, name)

        def __enter__(self):
            self._stream.__enter__()
            return self

        def __exit__(self, *args):
            return self._stream.__exit__(*args)

    def _tracking_open(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        if Path(file) == store.events_path and "b" in mode:
            return _CountingBinaryReader(handle)
        return handle

    monkeypatch.setattr(builtins, "open", _tracking_open)
    with store.lock():
        store._verify_not_stale_locked()
    assert 0 < bytes_read_from_events <= 4096

    # Trailing blank lines + multi-byte UTF-8 + oversized final line (> 4096 bytes)
    bytes_read_from_events = 0
    store.commit_event(
        {
            "event": "note_recorded",
            "data": {"label": "🚀中文" * 500, "padding": "z" * 6000},
        }
    )
    with real_open(store.events_path, "ab") as f:
        f.write(b"\r\n   \r\n")
    bytes_read_from_events = 0
    with store.lock():
        store._verify_not_stale_locked()
    # Must read the oversized tail line without reading the entire earlier log.
    assert bytes_read_from_events < store.events_path.stat().st_size

    monkeypatch.undo()

    # Missing events.jsonl with non-zero memory_last_seq -> AlignmentConflictError
    events_backup = store.events_path.read_bytes()
    store.events_path.unlink()
    with pytest.raises(AlignmentConflictError, match="missing"), store.lock():
        store._verify_not_stale_locked()
    store.events_path.write_bytes(events_backup)

    # Manifest seq mismatch -> AlignmentConflictError
    manifest_data = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    manifest_data["last_event_seq"] = 1
    store.manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    with pytest.raises(AlignmentConflictError, match="manifest seq"), store.lock():
        store._verify_not_stale_locked()


def test_failed_apply_event_does_not_mutate_snapshot(tmp_path: Path) -> None:
    import copy

    store = _store(tmp_path)
    store.commit_event(
        {
            "event": "boundary_verified",
            "data": {"boundary": "b:1", "name": "first"},
        }
    )
    store.commit_event(
        {
            "event": "boundary_verified",
            "data": {"boundary": "b:2", "name": "second"},
        }
    )
    before = copy.deepcopy(store.snapshot.to_dict())

    # 1. Missing required data.boundary
    bad_missing_boundary = AlignmentEvent(
        seq=4,
        timestamp="2026-09-03T00:05:00Z",
        event="boundary_verified",
        data={"boundary_states": {"b:1": "failing"}},
    )
    with pytest.raises(AlignmentIntegrityError, match="requires data.boundary"):
        AlignmentStore._apply_event(store.snapshot, bad_missing_boundary)
    assert store.snapshot.to_dict() == before

    # 2. Invalid session_status alongside boundary_states update
    bad_status = AlignmentEvent(
        seq=4,
        timestamp="2026-09-03T00:05:00Z",
        event="boundary_verified",
        data={
            "boundary": "b:1",
            "session_status": "not-a-valid-status",
            "boundary_states": {"b:2": "stale"},
        },
    )
    with pytest.raises(AlignmentSchemaError, match="unknown alignment session status"):
        AlignmentStore._apply_event(store.snapshot, bad_status)
    assert store.snapshot.to_dict() == before

    # 3. Non-dict boundary aggregate
    store.snapshot.boundaries["b:bad"] = "not-a-dict"
    bad_aggregate = AlignmentEvent(
        seq=4,
        timestamp="2026-09-03T00:05:00Z",
        event="boundary_failed",
        data={"boundary": "b:bad"},
    )
    with pytest.raises(AlignmentIntegrityError, match="is not an object"):
        AlignmentStore._apply_event(store.snapshot, bad_aggregate)
    assert store.snapshot.boundaries["b:bad"] == "not-a-dict"
    del store.snapshot.boundaries["b:bad"]
    assert store.snapshot.to_dict() == before


def test_replayed_snapshot_matches_single_event_commits_byte_for_byte(tmp_path: Path) -> None:
    from inferref.alignment.hashing import canonical_json

    store = _store(tmp_path)
    initial_manifest = store.manifest_path.read_bytes()

    events = [
        {
            "event": "boundary_verified",
            "data": {
                "boundary": "b:0",
                "name": "embed",
                "step": 0,
                "region": "root",
                "boundary_metadata": {"max_abs_err": 1e-6},
            },
        },
        {
            "event": "boundary_failed",
            "data": {"boundary": "b:1", "name": "attn", "phase": "prefill"},
        },
        {
            "event": "boundary_unsupported",
            "data": {"boundary": "b:2", "name": "moe"},
        },
        {
            "event": "execution_error",
            "data": {
                "boundary": "b:3",
                "boundary_metadata": {"stderr": "boom"},
            },
        },
        {
            "event": "failure_domain_changed",
            "data": {"classification": {"domain": "numerical", "confidence": 0.9}},
        },
        {
            "event": "first_divergence_changed",
            "data": {"narrowing": {"boundary": "b:1", "depth": 2}},
        },
        {
            "event": "note_recorded",
            "data": {
                "metrics": {"verified_count": 1, "failed_count": 1},
                "boundary_states": {"b:0": "stale", "b:4": "untested"},
            },
        },
        {
            "event": "session_verified",
            "data": {},
        },
        {
            "event": "note_recorded",
            "data": {"status": "aligning"},
        },
    ]
    for ev in events:
        store.commit_event(ev)

    expected_bytes = canonical_json(store.snapshot.to_dict())

    # Full rebuild from event log must match single-event commit snapshot byte for byte.
    rebuilt = store.rebuild_snapshot(persist=False, full=True)
    assert canonical_json(rebuilt.to_dict()) == expected_bytes

    # Crash recovery replay (alignment.json left at seq=1) must also match byte for byte.
    store.manifest_path.write_bytes(initial_manifest)
    recovered = AlignmentStore.load(
        store.root, replay=True, validate_artifacts=False, refresh_external=False
    )
    assert canonical_json(recovered.snapshot.to_dict()) == expected_bytes


def _numerical_evidence(
    *,
    testcase_rel: str,
    testcase_sha: str,
    run_rel: str,
    run_sha: str,
    boundary: str = "region:1",
    evidence_id: str | None = None,
) -> Evidence:
    return Evidence(
        id=evidence_id or make_evidence_id(),
        created_at="2026-09-03T00:00:00Z",
        type="numerical_comparison",
        subject={"boundary": boundary, "name": boundary},
        fixture={"kind": "other", "tags": []},
        result="pass",
        observations={"provided_inputs_valid": True, "engine_inputs_observed": False},
        provenance={
            "trace_metadata_sha256": DIGEST_A,
            "testcase": {"path": testcase_rel, "tree_sha256": testcase_sha},
            "run_record": {"path": run_rel, "sha256": run_sha},
            "adapter_normalized_sha256": DIGEST_B,
            "engine_identity": {"kind": "git", "revision": "abc", "dirty": False},
            "effective_comparison_sha256": DIGEST_A,
        },
    )


def _create_testcase_and_runs(
    store: AlignmentStore, count: int
) -> tuple[Path, str, list[tuple[str, str]]]:
    tc_rel = "testcases/shared-tc"
    tc_dir = store.root / tc_rel
    tc_dir.mkdir(parents=True, exist_ok=True)
    (tc_dir / "input.bin").write_bytes(b"shared testcase payload")
    tc_sha = tree_sha256(tc_dir)

    runs: list[tuple[str, str]] = []
    for idx in range(count):
        run_rel = f"runs/run-{idx}.json"
        run_path = store.root / run_rel
        run_path.write_text(json.dumps({"run": idx}), encoding="utf-8")
        runs.append((run_rel, sha256_file(run_path)))
    return tc_dir, tc_sha, runs


def test_load_deduplicates_shared_testcase_tree_hashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inferref.alignment.store as store_mod

    store = _store(tmp_path)
    _, tc_sha, runs = _create_testcase_and_runs(store, count=3)
    for idx, (run_rel, run_sha) in enumerate(runs):
        ev = _numerical_evidence(
            testcase_rel="testcases/shared-tc",
            testcase_sha=tc_sha,
            run_rel=run_rel,
            run_sha=run_sha,
            boundary=f"region:{idx}",
        )
        store.commit_evidence(ev)

    tree_calls: list[Path] = []
    real_tree_sha256 = store_mod.tree_sha256

    def _counting_tree_sha256(path: Path) -> str:
        tree_calls.append(path)
        return real_tree_sha256(path)

    monkeypatch.setattr(store_mod, "tree_sha256", _counting_tree_sha256)

    AlignmentStore.load(store.root, refresh_external=False)
    assert len(tree_calls) == 1

    # A second load must re-hash from disk once again (no cross-load cache).
    AlignmentStore.load(store.root, refresh_external=False)
    assert len(tree_calls) == 2


def test_tampered_digest_on_second_record_sharing_cached_path_names_record(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    _, tc_sha, runs = _create_testcase_and_runs(store, count=2)

    first = _numerical_evidence(
        testcase_rel="testcases/shared-tc",
        testcase_sha=tc_sha,
        run_rel=runs[0][0],
        run_sha=runs[0][1],
        boundary="region:0",
        evidence_id="ev-first-valid",
    )
    second = _numerical_evidence(
        testcase_rel="testcases/shared-tc",
        testcase_sha=tc_sha,
        run_rel=runs[1][0],
        run_sha=runs[1][1],
        boundary="region:1",
        evidence_id="ev-second-tampered",
    )
    store.commit_evidence(first)
    store.commit_evidence(second)

    # Tamper with the recorded testcase digest on the second evidence record only.
    second_path = store.root / "evidence" / f"{second.id}.json"
    tampered = json.loads(second_path.read_text(encoding="utf-8"))
    tampered["provenance"]["testcase"]["tree_sha256"] = "0" * 64
    second_path.write_text(json.dumps(tampered), encoding="utf-8")

    with pytest.raises(AlignmentIntegrityError, match=second.id):
        AlignmentStore.load(store.root, refresh_external=False)


def test_validate_detects_on_disk_testcase_mutation_between_calls(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    tc_dir, tc_sha, runs = _create_testcase_and_runs(store, count=2)
    for idx, (run_rel, run_sha) in enumerate(runs):
        ev = _numerical_evidence(
            testcase_rel="testcases/shared-tc",
            testcase_sha=tc_sha,
            run_rel=run_rel,
            run_sha=run_sha,
            boundary=f"region:{idx}",
        )
        store.commit_evidence(ev)

    loaded = AlignmentStore.load(store.root, refresh_external=False)
    loaded.validate()

    # Mutate on-disk testcase content after the first validate() call.
    (tc_dir / "input.bin").write_bytes(b"tampered testcase payload")

    with pytest.raises(AlignmentIntegrityError, match="digest mismatch"):
        loaded.validate()


