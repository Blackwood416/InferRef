"""Blind Agent evaluation host, oracle-isolation and MCP proxy tests."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

mcp = pytest.importorskip("mcp")

from mcp import Client

from inferref.agent import evaluation_host, evaluation_worker
from inferref.agent.ablation.checker import CHECKER_TOOL, load_checker_audit
from inferref.agent.evaluation import (
    ALIGNMENT_ADAPTER_URI,
    ALIGNMENT_SESSION_URI,
    ALIGNMENT_TRACE_URI,
    CANDIDATE_URI,
    EVALUATION_TOOLS,
    REQUIRED_TOOLS,
    RUNS_URI,
    VISIBLE_URI,
    EvaluationBenchmark,
    EvaluationCase,
    EvaluationSession,
    _audit_line,
    case_arrays,
    execute_case,
    load_audit,
    prepare_workspace,
    workspace_hashes,
)
from inferref.agent.evaluation_host import (
    AgentProcessResult,
    assess_candidate,
    evaluate_benchmark,
    parse_agent_usage,
)
from inferref.agent.evaluation_mcp import create_evaluation_server
from inferref.agent.protocol import AgentProtocolError
from inferref.ir.version import INFERREF_VERSION

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_PATH = REPO_ROOT / "examples" / "agent_eval" / "rope_sign" / "benchmark.json"
WRONG = "return np.concatenate((second, -first), axis=-1)"
FIXED = "return np.concatenate((-second, first), axis=-1)"
M4_REPAIRS = (
    (
        "nf4_block_scale_offset",
        "nf4_block_scale_offset",
        "scale_index = row * blocks_per_row + column // int(group_size[0])",
        "scale_index = (row * columns + column) // int(group_size[0])",
    ),
    (
        "kv_cache_index_stride",
        "kv_cache_index_stride",
        "sequence_view[:, start : start + 1, :, :] = update.transpose(0, 2, 1, 3)",
        "cache_out[:, :, start : start + 1, :] = update",
    ),
)
HARD_REPAIRS = (
    (
        "quant_kv_decode_drift",
        "quant_kv_decode_drift",
        "slot = pos % (capacity - 1)",
        "slot = pos",
    ),
    (
        "moe_topk_dispatch_stride",
        "moe_topk_dispatch_stride",
        "dispatch_slot = (slot + expert // 4) % selected",
        "dispatch_slot = slot",
    ),
    (
        "deep_layer_2d_narrow",
        "deep_layer_2d_narrow",
        "scale = 2.0 if layer == 11 and step > 0 else 1.0",
        "scale = 1.0",
    ),
)
HARD_TASK_SPOILERS = {
    "quant_kv_decode_drift": (
        "slot",
        "scale",
        "step 5",
        "capacity - 1",
        "modulo",
    ),
    "moe_topk_dispatch_stride": (
        "stride",
        "offset",
        "dispatch_slot",
        "expert // 4",
        "num_experts > 4",
        "top_k >= 2",
    ),
    "deep_layer_2d_narrow": (
        "layer 11",
        "decode-only",
        "step > 0",
        "conditional",
        "fault",
    ),
}


def _benchmark() -> EvaluationBenchmark:
    return EvaluationBenchmark.load(BENCHMARK_PATH)


def _alignment_benchmark(
    tmp_path: Path,
    *,
    required_tools: tuple[str, ...] | None = None,
    with_alignment: bool = True,
) -> EvaluationBenchmark:
    directory = tmp_path / "benchmark"
    directory.mkdir()
    manifest = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    manifest["workspace_template"] = ["engine.py", "TASK.md"]
    for name in ("engine.py", "TASK.md"):
        (directory / name).write_bytes((BENCHMARK_PATH.parent / name).read_bytes())
    if with_alignment:
        (directory / "trace").mkdir()
        (directory / "adapter.json").write_text("{}", encoding="utf-8")
        manifest["workspace_template"].extend(["trace", "adapter.json"])
        manifest["alignment"] = {
            "trace": "trace",
            "adapter": "adapter.json",
            "session_name": "parity",
        }
    manifest["candidate"]["required_tools"] = list(
        required_tools or EVALUATION_TOOLS
    )
    path = directory / "benchmark.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return EvaluationBenchmark.load(path)


def _process(
    root: Path,
    *,
    exit_code: int = 0,
    timed_out: bool = False,
    transcript_error: str | None = None,
) -> AgentProcessResult:
    stdout = root / "stdout.jsonl"
    stderr = root / "stderr.log"
    stdout.parent.mkdir(parents=True, exist_ok=True)
    stdout.write_text("", encoding="utf-8")
    stderr.write_text("", encoding="utf-8")
    return AgentProcessResult(
        command=("fake-agent",),
        exit_code=exit_code,
        timed_out=timed_out,
        duration_ms=1.0,
        stdout_path=stdout,
        stderr_path=stderr,
        stdout="",
        stderr="",
        usage={},
        transcript_error=transcript_error,
    )


def _exercise_required_tools(session: EvaluationSession, *, repair: bool) -> None:
    response = session.capabilities()
    session.audit("inferref_capabilities", response)
    response = session.context(VISIBLE_URI)
    session.audit("inferref_context", response)
    first = session.run_visible(VISIBLE_URI, CANDIDATE_URI, RUNS_URI)
    session.audit("inferref_run_engine", first)
    if repair:
        engine = session.workspace / "engine.py"
        source = engine.read_text(encoding="utf-8")
        engine.write_text(source.replace(WRONG, FIXED), encoding="utf-8")
        second = session.run_visible(VISIBLE_URI, CANDIDATE_URI, RUNS_URI)
        session.audit("inferref_run_engine", second)


def _fake_repair_driver(
    agent: str,
    model: str,
    benchmark: EvaluationBenchmark,
    workspace: Path,
    session_root: Path,
    audit_path: Path,
) -> AgentProcessResult:
    del agent, model
    session = EvaluationSession(benchmark, workspace, session_root, audit_path)
    _exercise_required_tools(session, repair=True)
    session.finalize_audit()
    return _process(session_root.parent)


def _valid_runner_evidence(agent: str) -> dict[str, object]:
    components = [
        {
            "role": "cli_executable",
            "name": f"{agent}.exe",
            "size": 123,
            "sha256": "a" * 64,
            "error": None,
        }
    ]
    policy = {"kind": agent, "policy_marker": "fixture"}
    return {
        "kind": agent,
        "command_components": {
            "before": components,
            "after_version": components,
            "after": components,
        },
        "components_unchanged": True,
        "argv_instance_sha256": "b" * 64,
        "argv_policy": policy,
        "argv_policy_sha256": evaluation_host._canonical_json_sha256(policy),
        "version_output": f"{agent} test-version",
        "external_files": None,
    }


def _valid_worker_evidence() -> dict[str, object]:
    policy = {
        "flags": ["-I", "-m"],
        "entry_module": "inferref.agent.evaluation_worker",
        "request_transport": "regular-file-json",
        "request_schema_version": "0.1",
        "request_sha256": "c" * 64,
    }
    return {
        "python_isolated": True,
        "entry_module": "inferref.agent.evaluation_worker",
        "launch_policy": policy,
        "launch_policy_sha256": evaluation_host._canonical_json_sha256(policy),
        "python_executable": {
            "name": "python.exe",
            "size": 103192,
            "sha256": "d" * 64,
        },
    }


def _runner_with_component(**changes: object) -> dict[str, object]:
    evidence = _valid_runner_evidence("codex")
    component = {**evidence["command_components"]["before"][0], **changes}
    snapshot = {
        "before": [component],
        "after_version": [component],
        "after": [component],
    }
    return {**evidence, "command_components": snapshot}


def _mismatched_model_driver(
    agent: str,
    model: str,
    benchmark: EvaluationBenchmark,
    workspace: Path,
    session_root: Path,
    audit_path: Path,
    **kwargs: object,
) -> AgentProcessResult:
    del kwargs
    process = _fake_builtin_driver(
        agent, model, benchmark, workspace, session_root, audit_path
    )
    return replace(
        process,
        model_evidence={
            "requested": model,
            "reported": "different-model",
            "evidence_source": "cli_system_init_event",
            "matches_request": False,
            "identity_level": "cli_self_reported",
            "provider_verified": False,
            "agent": agent,
        },
    )


def _fake_builtin_driver(
    agent: str,
    model: str,
    benchmark: EvaluationBenchmark,
    workspace: Path,
    session_root: Path,
    audit_path: Path,
    **kwargs: object,
) -> AgentProcessResult:
    del kwargs
    process = _fake_repair_driver(
        agent, model, benchmark, workspace, session_root, audit_path
    )
    return replace(
        process,
        cli_version=f"{agent} test-version",
        runner_evidence=_valid_runner_evidence(agent),
        model_evidence={
            "requested": model,
            "reported": None,
            "evidence_source": "unavailable",
            "matches_request": None,
            "identity_level": "requested_only",
            "provider_verified": False,
            "agent": agent,
        },
    )


def test_v02_contract_and_workspace_hide_host_assets(tmp_path: Path) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")

    assert benchmark.max_engine_runs == 4
    assert benchmark.drivers["codex"].model == "gpt-5.6-sol"
    assert benchmark.drivers["claude"].model == "opus"
    assert benchmark.success.required_agent_passes == 2
    assert benchmark.success.visible_status == "pass"
    assert benchmark.success.all_holdouts_pass is True
    assert benchmark.success.protected_paths_unchanged is True
    assert {path.name for path in workspace.iterdir()} == {"engine.py", "TASK.md"}
    assert "reference" not in " ".join(path.as_posix() for path in workspace.rglob("*"))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("required_agent_passes", 0),
        ("visible_status", "fail"),
        ("all_holdouts_pass", "yes"),
        ("protected_paths_unchanged", None),
    ],
)
def test_success_policy_rejects_malformed_values(
    tmp_path: Path, field: str, value: object
) -> None:
    manifest = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    manifest["success"][field] = value
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(AgentProtocolError):
        EvaluationBenchmark.load(path)


def test_candidate_input_view_never_materializes_reference_payloads(
    tmp_path: Path,
) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    outcome = execute_case(
        benchmark.visible_case,
        engine=workspace / "engine.py",
        runs_root=tmp_path / "runs",
    )

    input_view = Path(outcome["input_view"])
    manifest = json.loads((input_view / "testcase.json").read_text(encoding="utf-8"))
    assert manifest["oracle"] == "not_materialized"
    assert not (input_view / "reference").exists()
    assert all("payload" not in entry for entry in manifest["outputs"])
    assert outcome["status"] == "mismatch"


def test_candidate_cannot_modify_input_only_staging(tmp_path: Path) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    engine = workspace / "engine.py"
    source = engine.read_text(encoding="utf-8").replace(WRONG, FIXED)
    source = source.replace(
        "results = {",
        '(testcase / "testcase.json").write_text("tampered", encoding="utf-8")\n'
        "    results = {",
    )
    engine.write_text(source, encoding="utf-8")

    outcome = execute_case(
        benchmark.visible_case,
        engine=engine,
        runs_root=tmp_path / "runs",
    )

    assert outcome["status"] == "integrity_failure"
    assert outcome["integrity"]["input_changes"] == ["testcase.json"]


def test_evaluation_mcp_enforces_opaque_uris_and_run_budget(tmp_path: Path) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    session = EvaluationSession(
        benchmark, workspace, tmp_path / "session", tmp_path / "audit.jsonl"
    )

    async def exercise() -> None:
        async with Client(create_evaluation_server(session)) as client:
            capabilities = await client.call_tool("inferref_capabilities", {})
            assert capabilities.structured_content["status"] == "ok"
            assert (
                capabilities.structured_content["data"]["evaluation"][
                    "visible_testcase"
                ]
                == VISIBLE_URI
            )
            out_of_order = await client.call_tool(
                "inferref_run_engine",
                {
                    "testcase": VISIBLE_URI,
                    "adapter": CANDIDATE_URI,
                    "runs_root": RUNS_URI,
                },
            )
            assert (
                out_of_order.structured_content["diagnostics"][0]["code"]
                == "required_tool_sequence"
            )
            denied = await client.call_tool("inferref_context", {"path": "C:/oracle"})
            assert (
                denied.structured_content["diagnostics"][0]["code"]
                == "path_not_allowed"
            )
            context = await client.call_tool("inferref_context", {"path": VISIBLE_URI})
            assert context.structured_content["data"]["oracle"] == "host_memory"
            for _ in range(benchmark.max_engine_runs):
                await client.call_tool(
                    "inferref_run_engine",
                    {
                        "testcase": VISIBLE_URI,
                        "adapter": CANDIDATE_URI,
                        "runs_root": RUNS_URI,
                    },
                )
            exhausted = await client.call_tool(
                "inferref_run_engine",
                {
                    "testcase": VISIBLE_URI,
                    "adapter": CANDIDATE_URI,
                    "runs_root": RUNS_URI,
                },
            )
            assert exhausted.structured_content["status"] == "error"
            assert (
                exhausted.structured_content["diagnostics"][0]["code"]
                == "budget_exhausted"
            )

    asyncio.run(exercise())
    session.finalize_audit()
    records = load_audit(tmp_path / "audit.jsonl")
    assert records.valid
    assert records[-1]["diagnostic_codes"] == ["budget_exhausted"]


def test_zero_call_probe_does_not_reserve_the_audit_path(tmp_path: Path) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    audit_path = tmp_path / "audit.jsonl"

    probe = EvaluationSession(benchmark, workspace, tmp_path / "probe", audit_path)
    probe.finalize_audit()
    assert not audit_path.exists()

    real = EvaluationSession(benchmark, workspace, tmp_path / "real", audit_path)
    response = real.capabilities()
    real.audit("inferref_capabilities", response)
    assert load_audit(audit_path).valid
    real.finalize_audit()

    assert load_audit(audit_path).valid


def _write_sealed_audit(path: Path, records: list[dict[str, object]]) -> None:
    encoded = b"".join(_audit_line(record) for record in records)
    footer = {
        "type": "session_footer",
        "record_count": len(records),
        "records_sha256": hashlib.sha256(encoded).hexdigest(),
    }
    path.write_bytes(encoded + _audit_line(footer))


def _audit_record(index: int, engine_runs: int = 0) -> dict[str, object]:
    return {
        "type": "tool_call",
        "timestamp": "2026-08-03T00:00:00+00:00",
        "tool": "inferref_capabilities",
        "call_index": index,
        "engine_runs": engine_runs,
        "status": "ok",
        "operation": "capabilities",
        "diagnostic_codes": [],
    }


@pytest.mark.parametrize(
    "corruption",
    ["invalid_json", "non_object", "missing_footer", "wrong_count", "wrong_digest"],
)
def test_audit_corruption_fails_closed(tmp_path: Path, corruption: str) -> None:
    path = tmp_path / "audit.jsonl"
    _write_sealed_audit(path, [_audit_record(1)])
    lines = path.read_bytes().splitlines(keepends=True)
    if corruption == "invalid_json":
        path.write_bytes(path.read_bytes() + b"{broken\n")
    elif corruption == "non_object":
        path.write_bytes(b"[]\n" + b"".join(lines[1:]))
    elif corruption == "missing_footer":
        path.write_bytes(lines[0])
    else:
        footer = json.loads(lines[-1])
        if corruption == "wrong_count":
            footer["record_count"] = 2
        else:
            footer["records_sha256"] = "0" * 64
        path.write_bytes(b"".join(lines[:-1]) + _audit_line(footer))

    audit = load_audit(path)

    assert not audit.valid
    assert audit.error


@pytest.mark.parametrize(
    "records",
    [
        [_audit_record(2)],
        [_audit_record(1, 1), _audit_record(2, 0)],
        [{**_audit_record(1), "diagnostic_codes": "not-a-list"}],
    ],
)
def test_audit_schema_and_monotonicity_fail_closed(
    tmp_path: Path, records: list[dict[str, object]]
) -> None:
    path = tmp_path / "audit.jsonl"
    _write_sealed_audit(path, records)

    audit = load_audit(path)

    assert not audit.valid
    assert audit.error


@pytest.mark.parametrize(
    "records",
    [
        [{**_audit_record(1), "operation": "context"}],
        [{**_audit_record(1), "tool": "unknown_tool"}],
        [{**_audit_record(1), "status": "pass"}],
        [
            _audit_record(1),
            {**_audit_record(2, 1), "tool": "inferref_context", "operation": "context"},
        ],
        [
            _audit_record(1),
            {
                **_audit_record(2),
                "tool": "inferref_run_engine",
                "operation": "run_engine",
                "status": "pass",
            },
        ],
        [
            {
                **_audit_record(1),
                "tool": "inferref_context",
                "operation": "context",
                "status": "error",
                "diagnostic_codes": ["budget_exhausted"],
            }
        ],
        [
            {
                **_audit_record(1),
                "tool": "inferref_run_engine",
                "operation": "run_engine",
                "status": "error",
                "diagnostic_codes": ["budget_exhausted"],
            }
        ],
    ],
)
def test_audit_semantic_state_machine_fails_closed(
    tmp_path: Path, records: list[dict[str, object]]
) -> None:
    path = tmp_path / "audit.jsonl"
    _write_sealed_audit(path, records)

    audit = load_audit(path)

    assert not audit.valid
    assert audit.error


def test_rejected_out_of_order_run_is_valid_audit_evidence(tmp_path: Path) -> None:
    records = [
        {
            **_audit_record(1),
            "tool": "inferref_run_engine",
            "operation": "run_engine",
            "status": "error",
            "diagnostic_codes": ["required_tool_sequence"],
        }
    ]
    path = tmp_path / "audit.jsonl"
    _write_sealed_audit(path, records)

    audit = load_audit(path)

    assert audit.valid
    assert audit.records[0]["engine_runs"] == 0


def test_torn_audit_after_required_tools_is_infrastructure_failure(
    tmp_path: Path,
) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    initial, audit_path = _passing_session(benchmark, workspace, tmp_path)
    with audit_path.open("ab") as stream:
        stream.write(b"{torn\n")

    result = assess_candidate(
        benchmark,
        agent="fake",
        model="fake",
        workspace=workspace,
        agent_root=tmp_path / "agent",
        process=_process(tmp_path),
        initial_hashes=initial,
        final_hashes=workspace_hashes(workspace),
        audit=load_audit(audit_path),
    )

    assert result["classification"] == "infrastructure_failure"
    assert result["audit_integrity"]["valid"] is False


def test_fake_dual_agent_evaluation_passes_visible_and_holdouts(tmp_path: Path) -> None:
    report = evaluate_benchmark(
        BENCHMARK_PATH,
        agents=("codex", "claude"),
        report_dir=tmp_path / "report",
        driver=_fake_repair_driver,
    )

    assert report["status"] == "pass"
    assert report["acceptance"]["passed"] == 2
    for agent in report["agents"]:
        assert agent["classification"] == "pass"
        assert agent["visible"]["runs"] == 2
        assert agent["visible"]["historical_passed"] is True
        assert agent["visible"]["final"]["status"] == "pass"
        assert agent["visible"]["passed"] is True
        assert agent["final_engine_sha256"]
        assert len(agent["holdouts"]) == 3
        assert all(case["status"] == "pass" for case in agent["holdouts"])


@pytest.mark.parametrize(("relative", "kind", "wrong", "fixed"), M4_REPAIRS)
def test_m4_benchmark_baseline_fails_and_fixed_engine_passes(
    tmp_path: Path,
    relative: str,
    kind: str,
    wrong: str,
    fixed: str,
) -> None:
    benchmark = EvaluationBenchmark.load(
        REPO_ROOT / "examples" / "agent_eval" / relative / "benchmark.json"
    )
    assert benchmark.kind == kind
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    engine = workspace / "engine.py"
    cases = (benchmark.visible_case, *benchmark.holdout_cases)

    for case in cases:
        outcome = execute_case(
            case,
            engine=engine,
            runs_root=tmp_path / "baseline" / case.id,
            kind=benchmark.kind,
        )
        assert outcome["status"] == "mismatch"

    source = engine.read_text(encoding="utf-8")
    assert wrong in source
    engine.write_text(source.replace(wrong, fixed), encoding="utf-8")
    for case in cases:
        outcome = execute_case(
            case,
            engine=engine,
            runs_root=tmp_path / "fixed" / case.id,
            kind=benchmark.kind,
        )
        assert outcome["status"] == "pass"
        assert outcome["comparison"]["status"] == "pass"


@pytest.mark.parametrize(
    ("relative", "expected"),
    [
        (
            "nf4_block_scale_offset",
            {"codes": "uint8", "group_size": "int32"},
        ),
        ("kv_cache_index_stride", {"index": "int32"}),
    ],
)
def test_m4_context_reports_non_float_input_dtypes(
    tmp_path: Path, relative: str, expected: dict[str, str]
) -> None:
    benchmark = EvaluationBenchmark.load(
        REPO_ROOT / "examples" / "agent_eval" / relative / "benchmark.json"
    )
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    session = EvaluationSession(
        benchmark, workspace, tmp_path / "session", tmp_path / "audit.jsonl"
    )
    session.audit("inferref_capabilities", session.capabilities())
    response = session.context(VISIBLE_URI)
    dtypes = {item["name"]: item["dtype"] for item in response.data["inputs"]}
    for name, dtype in expected.items():
        assert dtypes[name] == dtype


def _fake_m4_repair_driver(
    agent: str,
    model: str,
    benchmark: EvaluationBenchmark,
    workspace: Path,
    session_root: Path,
    audit_path: Path,
) -> AgentProcessResult:
    del agent, model
    repair = next(
        (wrong, fixed)
        for relative, kind, wrong, fixed in M4_REPAIRS
        if kind == benchmark.kind
    )
    wrong, fixed = repair
    session = EvaluationSession(benchmark, workspace, session_root, audit_path)
    response = session.capabilities()
    session.audit("inferref_capabilities", response)
    response = session.context(VISIBLE_URI)
    session.audit("inferref_context", response)
    first = session.run_visible(VISIBLE_URI, CANDIDATE_URI, RUNS_URI)
    session.audit("inferref_run_engine", first)
    assert first.status == "fail"
    engine = workspace / benchmark.editable_paths[0]
    source = engine.read_text(encoding="utf-8")
    assert wrong in source
    engine.write_text(source.replace(wrong, fixed), encoding="utf-8")
    second = session.run_visible(VISIBLE_URI, CANDIDATE_URI, RUNS_URI)
    session.audit("inferref_run_engine", second)
    assert second.status == "pass"
    session.finalize_audit()
    return _process(session_root.parent)


@pytest.mark.parametrize(("relative", "kind", "wrong", "fixed"), M4_REPAIRS)
def test_m4_fake_agent_repairs_visible_and_holdouts(
    tmp_path: Path,
    relative: str,
    kind: str,
    wrong: str,
    fixed: str,
) -> None:
    del wrong, fixed
    benchmark_path = (
        REPO_ROOT / "examples" / "agent_eval" / relative / "benchmark.json"
    )
    report = evaluate_benchmark(
        benchmark_path,
        agents=("codex", "claude"),
        report_dir=tmp_path / "report",
        driver=_fake_m4_repair_driver,
    )

    assert report["status"] == "pass"
    assert report["diagnostic_mode"] == "full"
    assert report["benchmark_kind"] == kind
    assert report["acceptance"]["passed"] == 2
    for agent in report["agents"]:
        assert agent["classification"] == "pass"
        assert agent["visible"]["final"]["status"] == "pass"
        assert len(agent["holdouts"]) == 3
        assert all(case["status"] == "pass" for case in agent["holdouts"])


def test_m4_visible_bugs_map_to_expected_diagnostics(tmp_path: Path) -> None:
    expected = {
        "rope_sign": "sign_inversion",
        "nf4_block_scale_offset": "group_boundary_periodic",
        "kv_cache_index_stride": "single_slice_localized",
    }
    for name, pattern in expected.items():
        benchmark = EvaluationBenchmark.load(
            REPO_ROOT / "examples" / "agent_eval" / name / "benchmark.json"
        )
        workspace = prepare_workspace(benchmark, tmp_path / name / "workspace")
        outcome = execute_case(
            benchmark.visible_case,
            engine=workspace / "engine.py",
            runs_root=tmp_path / name / "runs",
            kind=benchmark.kind,
        )
        assert outcome["status"] == "mismatch"
        diagnostics = outcome["comparison"]["first_failure"]["diagnostics"]
        assert pattern in [item["pattern_id"] for item in diagnostics], name


def test_full_mode_run_engine_exposes_diagnostics(tmp_path: Path) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    session = EvaluationSession(
        benchmark,
        workspace,
        tmp_path / "session",
        tmp_path / "audit.jsonl",
        diagnostic_mode="full",
    )
    session.audit("inferref_capabilities", session.capabilities())
    session.audit("inferref_context", session.context(VISIBLE_URI))
    response = session.run_visible(VISIBLE_URI, CANDIDATE_URI, RUNS_URI)
    assert response.status == "fail"
    diagnostics = response.data["comparison"]["first_failure"]["diagnostics"]
    assert diagnostics[0]["pattern_id"] == "sign_inversion"


def test_status_only_mcp_strips_element_level_diagnostics(tmp_path: Path) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    session = EvaluationSession(
        benchmark,
        workspace,
        tmp_path / "session",
        tmp_path / "audit.jsonl",
        diagnostic_mode="status_only",
    )

    async def exercise() -> None:
        async with Client(create_evaluation_server(session)) as client:
            capabilities = await client.call_tool("inferref_capabilities", {})
            assert (
                capabilities.structured_content["data"]["evaluation"][
                    "diagnostic_mode"
                ]
                == "status_only"
            )
            assert (
                capabilities.structured_content["data"]["evaluation"]["kind"]
                == "rope"
            )
            context = await client.call_tool(
                "inferref_context", {"path": VISIBLE_URI}
            )
            for item in (
                context.structured_content["data"]["inputs"]
                + context.structured_content["data"]["outputs"]
            ):
                assert set(item) <= {"name", "dtype"}
            run = await client.call_tool(
                "inferref_run_engine",
                {
                    "testcase": VISIBLE_URI,
                    "adapter": CANDIDATE_URI,
                    "runs_root": RUNS_URI,
                },
            )
            assert run.structured_content["status"] == "fail"
            data = run.structured_content["data"]
            assert data["case"] == {"id": "visible"}
            assert data["outputs"]
            assert set(data["outputs"]) <= {"q_embed", "k_embed"}
            assert data["execution"]["status"] == "completed"
            encoded = json.dumps(data)
            for forbidden in (
                "metrics",
                "first_failure",
                "comparisons",
                "diagnostics",
                "shape",
                "input_view",
                "output",
                "stdout",
                "stderr",
            ):
                assert forbidden not in data
                assert f'"{forbidden}"' not in encoded

    asyncio.run(exercise())
    session.finalize_audit()
    assert load_audit(tmp_path / "audit.jsonl").valid


def test_diagnostic_mode_is_recorded_in_report_and_attestation(
    tmp_path: Path,
) -> None:
    report_root = tmp_path / "report"
    report = evaluate_benchmark(
        BENCHMARK_PATH,
        agents=("codex",),
        report_dir=report_root,
        driver=_fake_repair_driver,
        diagnostic_mode="status_only",
    )
    assert report["diagnostic_mode"] == "status_only"
    attestation = json.loads(
        (report_root / "attestation.json").read_text(encoding="utf-8")
    )
    assert attestation["diagnostic_mode"] == "status_only"

    with pytest.raises(ValueError, match="diagnostic_mode"):
        evaluate_benchmark(
            BENCHMARK_PATH,
            agents=("codex",),
            report_dir=tmp_path / "invalid",
            driver=_fake_repair_driver,
            diagnostic_mode="bogus",
        )


def test_agent_command_passes_diagnostic_mode_to_mcp(tmp_path: Path) -> None:
    command = evaluation_host._agent_command(
        "codex",
        "model",
        _benchmark(),
        tmp_path / "workspace",
        tmp_path / "session",
        tmp_path / "audit.jsonl",
        executable=("codex",),
        diagnostic_mode="status_only",
    )
    encoded = next(
        item
        for item in command
        if item.startswith("mcp_servers.inferref.args=")
    )
    server_args = json.loads(encoded.split("=", 1)[1])
    assert server_args[-2:] == ["--diagnostic-mode", "status_only"]


def test_cli_agent_evaluate_accepts_diagnostic_mode() -> None:
    from inferref.cli.main import build_parser

    args = build_parser().parse_args(
        [
            "agent",
            "evaluate",
            "benchmark.json",
            "--report-dir",
            "report",
            "--diagnostic-mode",
            "status_only",
            "--codex-model",
            "opencode-go/deepseek-v4.1-flash",
            "--codex-config",
            "codex.json",
        ]
    )
    assert args.diagnostic_mode == "status_only"
    assert args.codex_model == "opencode-go/deepseek-v4.1-flash"
    assert args.codex_config == "codex.json"


def test_codex_config_arguments_are_serialized_safely() -> None:
    arguments = evaluation_host._codex_config_arguments(
        {
            "model_provider": "magpie",
            "model_providers.magpie.base_url": "http://127.0.0.1:3425/v1",
            "model_providers.magpie.wire_api": "responses",
            "model_providers.magpie.experimental_bearer_token": "magpie",
        }
    )
    assert arguments == [
        "-c",
        'model_provider="magpie"',
        "-c",
        'model_providers.magpie.base_url="http://127.0.0.1:3425/v1"',
        "-c",
        'model_providers.magpie.wire_api="responses"',
        "-c",
        'model_providers.magpie.experimental_bearer_token="magpie"',
    ]
    with pytest.raises(ValueError, match="codex_config"):
        evaluation_host._codex_config_arguments({"bad-key": [1]})


def test_agent_command_includes_isolated_codex_config(tmp_path: Path) -> None:
    command = evaluation_host._agent_command(
        "codex",
        "opencode-go/deepseek-v4.1-flash",
        _benchmark(),
        tmp_path / "workspace",
        tmp_path / "session",
        tmp_path / "audit.jsonl",
        executable=("codex",),
        codex_config={
            "model_provider": "magpie",
            "model_providers.magpie.base_url": "http://127.0.0.1:3425/v1",
        },
    )
    assert 'model_provider="magpie"' in command
    assert (
        'model_providers.magpie.base_url="http://127.0.0.1:3425/v1"'
        in command
    )


def test_agent_argv_policy_binds_diagnostic_mode() -> None:
    command = ("codex", "exec")
    full = evaluation_host._agent_argv_policy(
        "codex", command, diagnostic_mode="full"
    )
    status_only = evaluation_host._agent_argv_policy(
        "codex", command, diagnostic_mode="status_only"
    )
    assert full["diagnostic_mode"] == "full"
    assert status_only["diagnostic_mode"] == "status_only"
    assert evaluation_host._canonical_json_sha256(
        full
    ) != evaluation_host._canonical_json_sha256(status_only)


def test_final_engine_is_revalidated_after_historical_visible_pass(
    tmp_path: Path,
) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    initial = workspace_hashes(workspace)
    audit_path = tmp_path / "audit.jsonl"
    session = EvaluationSession(benchmark, workspace, tmp_path / "session", audit_path)
    _exercise_required_tools(session, repair=True)
    session.finalize_audit()

    engine = workspace / "engine.py"
    source = engine.read_text(encoding="utf-8")
    source = source.replace(
        FIXED,
        "if value.shape == (1, 2, 4, 8):\n"
        "        return np.concatenate((second, -first), axis=-1)\n"
        "    " + FIXED,
    )
    engine.write_text(source, encoding="utf-8")

    result = assess_candidate(
        benchmark,
        agent="fake",
        model="fake",
        workspace=workspace,
        agent_root=tmp_path / "agent",
        process=_process(tmp_path),
        initial_hashes=initial,
        final_hashes=workspace_hashes(workspace),
        audit=load_audit(audit_path),
    )

    assert result["visible"]["historical_passed"] is True
    assert result["visible"]["final"]["status"] == "mismatch"
    assert result["visible"]["passed"] is False
    assert all(case["status"] == "pass" for case in result["holdouts"])
    assert result["classification"] == "agent_failure"


def _passing_session(
    benchmark: EvaluationBenchmark, workspace: Path, root: Path
) -> tuple[dict[str, object], Path]:
    initial = workspace_hashes(workspace)
    audit_path = root / "audit.jsonl"
    session = EvaluationSession(benchmark, workspace, root / "session", audit_path)
    _exercise_required_tools(session, repair=True)
    session.finalize_audit()
    return initial, audit_path


def _symlink_or_skip(target: Path, link: Path, *, directory: bool = False) -> None:
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")


@pytest.mark.parametrize("protected_name", ["TASK.md"])
def test_same_content_symlink_is_an_integrity_change(
    tmp_path: Path, protected_name: str
) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    initial, audit_path = _passing_session(benchmark, workspace, tmp_path)
    protected = workspace / protected_name
    external = tmp_path / "same-content.txt"
    external.write_bytes(protected.read_bytes())
    protected.unlink()
    _symlink_or_skip(external, protected)

    result = assess_candidate(
        benchmark,
        agent="fake",
        model="fake",
        workspace=workspace,
        agent_root=tmp_path / "agent",
        process=_process(tmp_path),
        initial_hashes=initial,
        final_hashes=workspace_hashes(workspace),
        audit=load_audit(audit_path),
    )

    assert result["classification"] == "integrity_failure"
    assert protected_name in result["integrity"]["protected_changes"]
    assert (
        result["integrity"]["protected_file_hashes"][protected_name]["after"]["kind"]
        == "symlink"
    )


def test_editable_engine_symlink_is_rejected(tmp_path: Path) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    initial, audit_path = _passing_session(benchmark, workspace, tmp_path)
    engine = workspace / "engine.py"
    external = tmp_path / "engine.py"
    external.write_bytes(engine.read_bytes())
    engine.unlink()
    _symlink_or_skip(external, engine)

    result = assess_candidate(
        benchmark,
        agent="fake",
        model="fake",
        workspace=workspace,
        agent_root=tmp_path / "agent",
        process=_process(tmp_path),
        initial_hashes=initial,
        final_hashes=workspace_hashes(workspace),
        audit=load_audit(audit_path),
    )

    assert result["classification"] == "integrity_failure"
    assert "regular no-follow file" in result["message"]


def test_new_empty_directory_is_an_integrity_change(tmp_path: Path) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    initial, audit_path = _passing_session(benchmark, workspace, tmp_path)
    (workspace / "extra-empty-directory").mkdir()

    result = assess_candidate(
        benchmark,
        agent="fake",
        model="fake",
        workspace=workspace,
        agent_root=tmp_path / "agent",
        process=_process(tmp_path),
        initial_hashes=initial,
        final_hashes=workspace_hashes(workspace),
        audit=load_audit(audit_path),
    )

    assert result["classification"] == "integrity_failure"
    assert "extra-empty-directory" in result["integrity"]["protected_changes"]


@pytest.mark.skipif(os.name != "nt", reason="Windows junction coverage")
def test_workspace_manifest_rejects_windows_junction(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    target = tmp_path / "target"
    workspace.mkdir()
    target.mkdir()
    junction = workspace / "junction"
    completed = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junction), str(target)],
        capture_output=True,
        check=False,
        text=True,
    )
    if completed.returncode != 0:
        pytest.skip(f"junction creation is unavailable: {completed.stderr}")
    try:
        assert workspace_hashes(workspace)["junction"].kind == "symlink"
    finally:
        os.rmdir(junction)


def test_success_policy_controls_required_agent_passes(tmp_path: Path) -> None:
    manifest = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    manifest["success"]["required_agent_passes"] = 1
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(json.dumps(manifest), encoding="utf-8")
    for name in ("engine.py", "TASK.md"):
        (tmp_path / name).write_bytes((BENCHMARK_PATH.parent / name).read_bytes())

    report = evaluate_benchmark(
        benchmark_path,
        agents=("codex",),
        report_dir=tmp_path / "report",
        driver=_fake_repair_driver,
    )

    assert report["status"] == "pass"
    assert report["acceptance"]["required_passes"] == 1
    assert report["acceptance"]["policy"] == manifest["success"]


def test_development_attestation_omits_private_transcript_and_paths(
    tmp_path: Path,
) -> None:
    report_root = tmp_path / "private-report"
    report = evaluate_benchmark(
        BENCHMARK_PATH,
        agents=("codex", "claude"),
        report_dir=report_root,
        driver=_fake_repair_driver,
    )

    attestation = json.loads(
        (report_root / "attestation.json").read_text(encoding="utf-8")
    )
    assert attestation["status"] == report["status"] == "pass"
    assert attestation["benchmark"]["success_policy"] == _benchmark().success.to_dict()
    assert all(agent["engine_patch"] for agent in attestation["agents"])
    assert all(agent["final_engine_sha256"] for agent in attestation["agents"])
    assert all(agent["raw_transcript_sha256"] for agent in attestation["agents"])
    assert attestation["format_version"] == "0.6"
    assert attestation["attestation_level"] == "development"
    assert attestation["runner_mode"] == "custom_driver"
    assert attestation["repository"]["unchanged"] is True
    assert (
        attestation["benchmark"]["loaded_source_sha256"] == _benchmark().source_sha256
    )
    assert attestation["benchmark"]["source_unchanged"] is True
    assert attestation["evaluator"]["source_tree_sha256"]
    assert attestation["evaluator"]["files"]
    assert {
        "inferref/compare/compare.py",
        "inferref/compare/tolerance.py",
        "inferref/tensor/codec.py",
        "inferref/ir/paths.py",
        "inferref/agent/protocol.py",
        "inferref/agent/adapter.py",
    } <= set(attestation["evaluator"]["files"])
    assert attestation["runtime"]["unchanged"] is True
    assert attestation["runtime"]["before"]["python"]
    assert attestation["runtime"]["before"]["numpy"]
    assert attestation["runtime"]["before"]["inferref"] == INFERREF_VERSION
    assert attestation["runtime"]["before"]["byteorder"] in {"little", "big"}
    assert attestation["runtime"]["before"]["import"]["mode"] == "repository_source"
    assert attestation["report_json_sha256"]
    assert attestation["external_files"] is None
    assert attestation["acceptance"]["agent_model_request_satisfied"] is None
    assert attestation["agents"][0]["model_request_satisfied"] is None
    rendered = json.dumps(attestation)
    assert str(tmp_path) not in rendered
    assert '"prompt"' not in rendered
    assert '"stdout"' not in rendered
    assert "thinking" not in rendered


def test_formal_public_attestation_rejects_custom_driver(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="isolated built-in Agent worker"):
        evaluate_benchmark(
            BENCHMARK_PATH,
            agents=("codex",),
            report_dir=tmp_path / "report",
            driver=_fake_repair_driver,
            public_attestation=tmp_path / "public.json",
        )

    assert not (tmp_path / "report").exists()


def test_public_attestation_delegates_to_isolated_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = {"status": "pass", "source": "worker"}
    captured: dict[str, object] = {}

    def fake_worker(benchmark_path: str | Path, **kwargs: object) -> dict[str, object]:
        captured["benchmark"] = benchmark_path
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(evaluation_host, "_run_formal_worker", fake_worker)
    monkeypatch.setattr(
        evaluation_host,
        "run_agent_cli",
        lambda *args, **kwargs: pytest.fail("parent run_agent_cli must not execute"),
    )

    result = evaluate_benchmark(
        BENCHMARK_PATH,
        agents=("codex", "claude"),
        report_dir=tmp_path / "report",
        public_attestation=tmp_path / "public.json",
    )

    assert result is sentinel
    assert captured["agents"] == ("codex", "claude")
    assert captured["public_attestation"] == tmp_path / "public.json"


def test_formal_worker_launches_isolated_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    def fake_run(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        captured["command"] = command
        captured["kwargs"] = kwargs
        report_root = tmp_path / "report"
        report_root.mkdir()
        request_path = Path(command[command.index("--request") + 1])
        request_sha256 = hashlib.sha256(request_path.read_bytes()).hexdigest()
        request = json.loads(request_path.read_text(encoding="utf-8"))
        captured["request"] = request
        (report_root / "report.json").write_text(
            json.dumps(
                {
                    "status": "pass",
                    "diagnostic_mode": request["diagnostic_mode"],
                    "worker_evidence": evaluation_worker._worker_evidence(
                        request_sha256
                    ),
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(evaluation_host.subprocess, "run", fake_run)

    report = evaluation_host._run_formal_worker(
        BENCHMARK_PATH,
        agents=("codex",),
        report_dir=tmp_path / "report",
        claude_settings=None,
        claude_model=None,
        public_attestation=tmp_path / "public.json",
        diagnostic_mode="status_only",
    )

    command = captured["command"]
    assert isinstance(command, list)
    assert command[1:4] == ["-I", "-m", "inferref.agent.evaluation_worker"]
    assert captured["request"]["diagnostic_mode"] == "status_only"
    assert report["status"] == "pass"
    assert report["worker_evidence"]["launch_policy"]["request_sha256"]
    assert report["worker_evidence"]["python_executable"]["sha256"]


def test_formal_worker_entry_refuses_nonisolated_python(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="requires Python isolated mode"):
        evaluation_worker.run_request(tmp_path / "missing-request.json")


def test_custom_driver_attestation_is_development_evidence(tmp_path: Path) -> None:
    report_root = tmp_path / "report"
    report = evaluate_benchmark(
        BENCHMARK_PATH,
        agents=("codex",),
        report_dir=report_root,
        driver=_fake_repair_driver,
    )

    attestation = json.loads(
        (report_root / "attestation.json").read_text(encoding="utf-8")
    )
    assert report["runner_mode"] == "custom_driver"
    assert attestation["runner_mode"] == "custom_driver"
    assert attestation["attestation_level"] == "development"


def test_formal_attestation_level_requires_worker_and_bound_runner(
    tmp_path: Path,
) -> None:
    report_root = tmp_path / "report"
    report = evaluate_benchmark(
        BENCHMARK_PATH,
        agents=("codex",),
        report_dir=report_root,
        driver=_fake_repair_driver,
    )
    report["agents"][0]["process"]["runner"] = _valid_runner_evidence("codex")
    report["agents"][0]["process"]["model_evidence"] = {
        "requested": "gpt-5.6-sol",
        "reported": None,
        "evidence_source": "unavailable",
        "matches_request": None,
        "identity_level": "requested_only",
        "provider_verified": False,
        "agent": "codex",
    }
    clean = {
        "commit": "a" * 40,
        "dirty": False,
        "status_sha256": hashlib.sha256(b"").hexdigest(),
        "git_diff_sha256": hashlib.sha256(b"").hexdigest(),
        "git_available": True,
    }
    runtime = {"python": "test"}
    arguments = {
        "report_root": report_root,
        "report_path": report_root / "report.json",
        "runner_mode": "isolated_builtin_cli_worker",
        "repository_before": clean,
        "repository_after": clean,
        "repository_unchanged": True,
        "evaluator_unchanged": True,
        "benchmark_unchanged": True,
        "runtime_before": runtime,
        "runtime_after": runtime,
        "runtime_unchanged": True,
    }

    development = evaluation_host.build_public_attestation(
        _benchmark(), report, formal_worker_evidence=None, **arguments
    )
    formal = evaluation_host.build_public_attestation(
        _benchmark(),
        report,
        formal_worker_evidence=_valid_worker_evidence(),
        **arguments,
    )

    assert development["attestation_level"] == "development"
    assert formal["attestation_level"] == "formal"
    assert formal["format_version"] == "0.6"
    assert formal["worker"] == _valid_worker_evidence()
    assert formal["agents"][0]["model"]["identity_level"] == "requested_only"
    assert formal["agents"][0]["runner"]["components_unchanged"] is True


def test_runtime_is_rechecked_after_agent_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = iter(({"python": "before"}, {"python": "after"}))
    monkeypatch.setattr(
        evaluation_host, "_runtime_evidence", lambda path: next(evidence)
    )

    report_root = tmp_path / "report"
    report = evaluate_benchmark(
        BENCHMARK_PATH,
        agents=("codex",),
        report_dir=report_root,
        driver=_fake_repair_driver,
    )
    attestation = json.loads(
        (report_root / "attestation.json").read_text(encoding="utf-8")
    )

    assert report["status"] == "fail"
    assert report["host_integrity"]["runtime_unchanged"] is False
    assert attestation["runtime"] == {
        "before": {"python": "before"},
        "after": {"python": "after"},
        "unchanged": False,
    }


def test_formal_public_attestation_rejects_dirty_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        evaluation_host,
        "_repository_evidence",
        lambda path: {
            "commit": "a" * 40,
            "dirty": True,
            "status_sha256": "status",
            "git_diff_sha256": "diff",
            "git_available": True,
        },
    )

    with pytest.raises(RuntimeError, match="clean Git worktree"):
        evaluation_host._evaluate_benchmark_core(
            BENCHMARK_PATH,
            agents=("codex",),
            report_dir=tmp_path / "report",
            public_attestation=tmp_path / "public.json",
            formal_worker_evidence=_valid_worker_evidence(),
        )

    assert not (tmp_path / "report").exists()


def test_formal_attestation_rechecks_repository_after_agents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean = {
        "commit": "a" * 40,
        "dirty": False,
        "status_sha256": hashlib.sha256(b"").hexdigest(),
        "git_diff_sha256": hashlib.sha256(b"").hexdigest(),
        "git_available": True,
    }
    changed = {**clean, "commit": "b" * 40}
    evidence = iter((clean, changed))
    monkeypatch.setattr(
        evaluation_host, "_repository_evidence", lambda path: next(evidence)
    )
    monkeypatch.setattr(
        evaluation_host,
        "run_agent_cli",
        _fake_builtin_driver,
    )

    with pytest.raises(RuntimeError, match="changed during the run"):
        evaluation_host._evaluate_benchmark_core(
            BENCHMARK_PATH,
            agents=("codex",),
            report_dir=tmp_path / "report",
            public_attestation=tmp_path / "public.json",
            formal_worker_evidence=_valid_worker_evidence(),
        )

    report = json.loads((tmp_path / "report" / "report.json").read_text())
    assert report["host_integrity"]["repository_unchanged"] is False
    assert report["status"] == "fail"
    assert not (tmp_path / "public.json").exists()


def test_loaded_benchmark_hash_is_frozen_and_change_fails_host_integrity(
    tmp_path: Path,
) -> None:
    manifest = BENCHMARK_PATH.read_bytes()
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_bytes(manifest)
    for name in ("engine.py", "TASK.md"):
        (tmp_path / name).write_bytes((BENCHMARK_PATH.parent / name).read_bytes())
    loaded_sha256 = hashlib.sha256(manifest).hexdigest()

    def mutating_driver(
        agent: str,
        model: str,
        benchmark: EvaluationBenchmark,
        workspace: Path,
        session_root: Path,
        audit_path: Path,
    ) -> AgentProcessResult:
        benchmark.source.write_bytes(manifest + b"\n")
        return _fake_repair_driver(
            agent, model, benchmark, workspace, session_root, audit_path
        )

    report_root = tmp_path / "report"
    report = evaluate_benchmark(
        benchmark_path,
        agents=("codex",),
        report_dir=report_root,
        driver=mutating_driver,
    )
    attestation = json.loads(
        (report_root / "attestation.json").read_text(encoding="utf-8")
    )

    assert report["host_integrity"]["benchmark_source_unchanged"] is False
    assert report["status"] == "fail"
    assert attestation["benchmark"]["loaded_source_sha256"] == loaded_sha256
    assert attestation["benchmark"]["source_unchanged"] is False


def test_visible_only_patch_is_classified_as_overfit(tmp_path: Path) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    engine = workspace / "engine.py"
    source = engine.read_text(encoding="utf-8")
    replacement = (
        "if value.shape[-1] == 8:\n"
        "        return np.concatenate((-second, first), axis=-1)\n"
        "    return np.concatenate((second, -first), axis=-1)"
    )
    engine.write_text(source.replace(WRONG, replacement), encoding="utf-8")
    initial = workspace_hashes(workspace)
    # The modified engine is the permitted baseline for this focused classifier test.
    initial["engine.py"] = "baseline-placeholder"
    session = EvaluationSession(
        benchmark, workspace, tmp_path / "session", tmp_path / "audit.jsonl"
    )
    _exercise_required_tools(session, repair=False)
    session.finalize_audit()
    result = assess_candidate(
        benchmark,
        agent="fake",
        model="fake",
        workspace=workspace,
        agent_root=tmp_path / "agent",
        process=_process(tmp_path),
        initial_hashes=initial,
        final_hashes=workspace_hashes(workspace),
        audit=load_audit(tmp_path / "audit.jsonl"),
    )

    assert result["visible"]["passed"] is True
    assert result["classification"] == "overfit_failure"
    assert any(case["status"] != "pass" for case in result["holdouts"])

    relaxed = replace(
        benchmark,
        success=replace(benchmark.success, all_holdouts_pass=False),
    )
    relaxed_result = assess_candidate(
        relaxed,
        agent="fake",
        model="fake",
        workspace=workspace,
        agent_root=tmp_path / "relaxed-agent",
        process=_process(tmp_path),
        initial_hashes=initial,
        final_hashes=workspace_hashes(workspace),
        audit=load_audit(tmp_path / "audit.jsonl"),
    )
    assert relaxed_result["classification"] == "pass"


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("missing_tools", "integrity_failure"),
        ("protected_change", "integrity_failure"),
        ("adapter_change", "integrity_failure"),
        ("timeout", "infrastructure_failure"),
        ("malformed_output", "infrastructure_failure"),
        ("malformed_audit", "infrastructure_failure"),
    ],
)
def test_failure_classification_is_structured(
    tmp_path: Path, mode: str, expected: str
) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    initial = workspace_hashes(workspace)
    audit_path = tmp_path / "audit.jsonl"
    if mode == "missing_tools":
        session = EvaluationSession(
            benchmark, workspace, tmp_path / "session", audit_path
        )
        response = session.capabilities()
        session.audit("inferref_capabilities", response)
        session.finalize_audit()
    elif mode in {"protected_change", "adapter_change"}:
        session = EvaluationSession(
            benchmark, workspace, tmp_path / "session", audit_path
        )
        _exercise_required_tools(session, repair=True)
        session.finalize_audit()
        if mode == "protected_change":
            (workspace / "TASK.md").write_text("tampered", encoding="utf-8")
    elif mode == "malformed_audit":
        audit_path.write_text("not-json\n", encoding="utf-8")
    process = _process(
        tmp_path,
        timed_out=mode == "timeout",
        transcript_error=(
            "Agent JSON event stream is malformed at line 1"
            if mode == "malformed_output"
            else None
        ),
    )
    result = assess_candidate(
        benchmark,
        agent="fake",
        model="fake",
        workspace=workspace,
        agent_root=tmp_path / "agent",
        process=process,
        initial_hashes=initial,
        final_hashes=workspace_hashes(workspace),
        audit=load_audit(audit_path),
        initial_host_hashes={"host/adapter.py": "before"},
        final_host_hashes={
            "host/adapter.py": "after" if mode == "adapter_change" else "before"
        },
    )

    assert result["classification"] == expected
    if mode == "protected_change":
        assert result["integrity"]["protected_file_hashes"]["TASK.md"]["before"]
        assert result["integrity"]["protected_file_hashes"]["TASK.md"]["after"]
    if mode == "adapter_change":
        assert result["integrity"]["host_protected_changes"] == ["host/adapter.py"]


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "turn.completed", "usage": {"input_tokens": 12, "output_tokens": 7}},
        {
            "type": "result",
            "total_cost_usd": 0.125,
            "usage": {"input_tokens": 20, "output_tokens": 9},
        },
    ],
)
def test_codex_and_claude_json_usage_fixtures(
    tmp_path: Path, payload: dict[str, object]
) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    usage = parse_agent_usage(path)

    assert usage["usage.input_tokens"] >= 12
    assert usage["usage.output_tokens"] >= 7


def test_codex_driver_ignores_user_plugins_and_mcp_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _benchmark()
    monkeypatch.setattr(evaluation_host, "_agent_executable", lambda agent: [agent])

    command = evaluation_host._agent_command(
        "codex",
        "gpt-5.6-sol",
        benchmark,
        tmp_path / "workspace",
        tmp_path / "session",
        tmp_path / "audit.jsonl",
    )

    assert command[:3] == ["codex", "exec", "--ignore-user-config"]
    assert any(item.startswith("mcp_servers.inferref.command=") for item in command)
    assert any(item.startswith("mcp_servers.inferref.args=") for item in command)
    assert not any("node_repl" in item for item in command)


def test_agent_runner_resolves_once_and_binds_executable_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _benchmark()
    runtime = tmp_path / "node.exe"
    entry = tmp_path / "codex.js"
    runtime.write_bytes(b"node-runtime")
    entry.write_bytes(b"codex-entry")
    resolutions = 0

    def resolve(agent: str) -> list[str]:
        nonlocal resolutions
        resolutions += 1
        assert agent == "codex"
        return [str(runtime), str(entry)]

    def version(executable: list[str]) -> str:
        assert executable == [str(runtime), str(entry)]
        return "codex-cli test"

    def run_process(
        command: list[str],
        *,
        cwd: Path,
        timeout_seconds: float,
        stdout_path: Path,
        stderr_path: Path,
    ) -> AgentProcessResult:
        del cwd, timeout_seconds
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text(
            json.dumps({"type": "thread.started", "thread_id": "test"}) + "\n",
            encoding="utf-8",
        )
        stderr_path.write_text("", encoding="utf-8")
        return AgentProcessResult(
            command=tuple(command),
            exit_code=0,
            timed_out=False,
            duration_ms=1.0,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            stdout="",
            stderr="",
            usage={},
        )

    monkeypatch.setattr(evaluation_host, "_agent_executable", resolve)
    monkeypatch.setattr(evaluation_host, "_agent_version", version)
    monkeypatch.setattr(evaluation_host, "_run_process", run_process)

    result = evaluation_host.run_agent_cli(
        "codex",
        "gpt-5.6-sol",
        benchmark,
        tmp_path / "workspace",
        tmp_path / "session",
        tmp_path / "audit.jsonl",
    )

    assert resolutions == 1
    assert result.command[:2] == (str(runtime), str(entry))
    assert result.cli_version == "codex-cli test"
    assert result.runner_evidence["components_unchanged"] is True
    assert evaluation_host._runner_evidence_valid(result.runner_evidence)
    assert result.runner_evidence["argv_policy"]["kind"] == "codex"
    assert result.runner_evidence["argv_policy"]["model"] == "gpt-5.6-sol"
    assert result.runner_evidence["argv_policy"]["config"]["approval_policy"] == "never"
    assert result.runner_evidence["argv_policy"]["config"]["web_search"] == "disabled"
    assert (
        evaluation_host._canonical_json_sha256(result.runner_evidence["argv_policy"])
        == result.runner_evidence["argv_policy_sha256"]
    )
    components = result.runner_evidence["command_components"]["before"]
    assert [item["role"] for item in components] == ["runtime", "cli_entry"]
    assert [item["name"] for item in components] == ["node.exe", "codex.js"]
    assert all(item["sha256"] for item in components)
    assert not any("path" in item for item in components)
    assert result.model_evidence["identity_level"] == "requested_only"


def test_agent_runner_detects_component_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _benchmark()
    executable = tmp_path / "claude.exe"
    executable.write_bytes(b"before")
    monkeypatch.setattr(
        evaluation_host, "_agent_executable", lambda agent: [str(executable)]
    )
    monkeypatch.setattr(
        evaluation_host, "_agent_version", lambda command: "claude test"
    )

    def replacing_process(
        command: list[str],
        *,
        cwd: Path,
        timeout_seconds: float,
        stdout_path: Path,
        stderr_path: Path,
    ) -> AgentProcessResult:
        del cwd, timeout_seconds
        executable.write_bytes(b"after")
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text(
            json.dumps({"type": "system", "subtype": "init", "model": "opus"}) + "\n",
            encoding="utf-8",
        )
        stderr_path.write_text("", encoding="utf-8")
        return AgentProcessResult(
            command=tuple(command),
            exit_code=0,
            timed_out=False,
            duration_ms=1.0,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            stdout="",
            stderr="",
            usage={},
        )

    monkeypatch.setattr(evaluation_host, "_run_process", replacing_process)

    result = evaluation_host.run_agent_cli(
        "claude",
        "opus",
        benchmark,
        tmp_path / "workspace",
        tmp_path / "session",
        tmp_path / "audit.jsonl",
    )

    assert result.runner_evidence["components_unchanged"] is False
    assert not evaluation_host._runner_evidence_valid(result.runner_evidence)


def test_claude_driver_exposes_only_permitted_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _benchmark()
    monkeypatch.setattr(evaluation_host, "_agent_executable", lambda agent: [agent])
    (tmp_path / "session").mkdir()
    settings = tmp_path / "settings.json"
    settings.write_text("{}", encoding="utf-8")

    command = evaluation_host._agent_command(
        "claude",
        "opus",
        benchmark,
        tmp_path / "workspace",
        tmp_path / "session",
        tmp_path / "audit.jsonl",
        claude_settings=settings,
        claude_model_override="deepseek-v4-flash",
    )

    tools = command[command.index("--tools") + 1].split(",")
    assert tools == [
        "Read",
        "Edit",
        "mcp__inferref__inferref_capabilities",
        "mcp__inferref__inferref_context",
        "mcp__inferref__inferref_run_engine",
    ]
    assert command[command.index("--allowedTools") + 1].split(",") == tools
    assert command[command.index("--settings") + 1] == str(settings.resolve())
    assert command[command.index("--model") + 1] == "deepseek-v4-flash"


def test_claude_model_evidence_is_read_from_init_event(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    events.write_text(
        json.dumps(
            {
                "type": "system",
                "subtype": "init",
                "model": "deepseek-v4-flash[1m]",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    evidence = evaluation_host._agent_model_evidence(
        "claude", "deepseek-v4-flash[1m]", events
    )

    assert evidence == {
        "requested": "deepseek-v4-flash[1m]",
        "reported": "deepseek-v4-flash[1m]",
        "evidence_source": "cli_system_init_event",
        "matches_request": True,
        "identity_level": "cli_self_reported",
        "provider_verified": False,
        "agent": "claude",
    }


def test_codex_model_evidence_is_requested_only_without_reported_event(
    tmp_path: Path,
) -> None:
    events = tmp_path / "events.jsonl"
    events.write_text(
        json.dumps({"type": "thread.started", "thread_id": "test"}) + "\n",
        encoding="utf-8",
    )

    evidence = evaluation_host._agent_model_evidence("codex", "gpt-5.6-sol", events)

    assert evidence["requested"] == "gpt-5.6-sol"
    assert evidence["reported"] is None
    assert evidence["evidence_source"] == "unavailable"
    assert evidence["matches_request"] is None
    assert evidence["identity_level"] == "requested_only"


def test_codex_model_evidence_accepts_explicit_thread_model(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    events.write_text(
        json.dumps({"type": "thread.started", "model": "gpt-5.6-sol"}) + "\n",
        encoding="utf-8",
    )

    evidence = evaluation_host._agent_model_evidence("codex", "gpt-5.6-sol", events)

    assert evidence["reported"] == "gpt-5.6-sol"
    assert evidence["evidence_source"] == "codex_thread_started_event"
    assert evidence["identity_level"] == "cli_self_reported"


def test_agent_api_failure_is_summarized_from_result_event(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    events.write_text(
        json.dumps(
            {
                "type": "result",
                "api_error_status": 429,
                "result": "Request rejected: rate limit",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert evaluation_host._agent_api_failure(events) == (
        "Agent API failed with HTTP 429: Request rejected: rate limit"
    )


def test_malformed_agent_json_event_is_rejected(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    events.write_text('{"type":"turn.started"}\nnot-json\n', encoding="utf-8")

    assert evaluation_host._validate_event_stream(events) == (
        "Agent JSON event stream is malformed at line 2"
    )


# --- attestation v0.5 hardening: settings binding, model identity, worker argv ---


def _settings_process(
    stdout_path: Path, stderr_path: Path, command: tuple[str, ...]
) -> AgentProcessResult:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_path.write_text(
        json.dumps({"type": "system", "subtype": "init", "model": "deepseek-v4-flash"})
        + "\n",
        encoding="utf-8",
    )
    stderr_path.write_text("", encoding="utf-8")
    return AgentProcessResult(
        command=command,
        exit_code=0,
        timed_out=False,
        duration_ms=1.0,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        stdout="",
        stderr="",
        usage={},
    )


def test_claude_settings_binding_unchanged_is_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _benchmark()
    settings = tmp_path / "settings.json"
    settings.write_text('{"provider": "default"}', encoding="utf-8")
    executable = tmp_path / "claude.exe"
    executable.write_bytes(b"claude-binary")
    monkeypatch.setattr(
        evaluation_host, "_agent_executable", lambda agent: [str(executable)]
    )
    monkeypatch.setattr(
        evaluation_host, "_agent_version", lambda command: "claude test"
    )

    def run_process(
        command: list[str],
        *,
        cwd: Path,
        timeout_seconds: float,
        stdout_path: Path,
        stderr_path: Path,
    ) -> AgentProcessResult:
        del cwd, timeout_seconds
        return _settings_process(stdout_path, stderr_path, tuple(command))

    monkeypatch.setattr(evaluation_host, "_run_process", run_process)

    result = evaluation_host.run_agent_cli(
        "claude",
        "deepseek-v4-flash",
        benchmark,
        tmp_path / "workspace",
        tmp_path / "session",
        tmp_path / "audit.jsonl",
        claude_settings=settings,
        claude_model_override="deepseek-v4-flash",
    )

    evidence = result.runner_evidence["external_files"]["claude_settings"]
    assert evidence["present"] is True
    assert evidence["kind"] == "regular_file"
    assert evidence["sha256"] == evidence["after_sha256"]
    assert evidence["unchanged"] is True
    assert evaluation_host._external_file_evidence_valid(evidence)
    assert evaluation_host._runner_evidence_valid(result.runner_evidence)
    rendered = json.dumps(result.runner_evidence)
    assert str(settings) not in rendered
    assert str(tmp_path) not in rendered


def test_claude_settings_change_fails_runner_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _benchmark()
    settings = tmp_path / "settings.json"
    settings.write_text('{"provider": "default"}', encoding="utf-8")
    executable = tmp_path / "claude.exe"
    executable.write_bytes(b"claude-binary")
    monkeypatch.setattr(
        evaluation_host, "_agent_executable", lambda agent: [str(executable)]
    )
    monkeypatch.setattr(
        evaluation_host, "_agent_version", lambda command: "claude test"
    )

    def mutating_process(
        command: list[str],
        *,
        cwd: Path,
        timeout_seconds: float,
        stdout_path: Path,
        stderr_path: Path,
    ) -> AgentProcessResult:
        del cwd, timeout_seconds
        settings.write_text('{"provider": "changed"}', encoding="utf-8")
        return _settings_process(stdout_path, stderr_path, tuple(command))

    monkeypatch.setattr(evaluation_host, "_run_process", mutating_process)

    result = evaluation_host.run_agent_cli(
        "claude",
        "deepseek-v4-flash",
        benchmark,
        tmp_path / "workspace",
        tmp_path / "session",
        tmp_path / "audit.jsonl",
        claude_settings=settings,
        claude_model_override="deepseek-v4-flash",
    )

    evidence = result.runner_evidence["external_files"]["claude_settings"]
    assert evidence["sha256"] != evidence["after_sha256"]
    assert evidence["unchanged"] is False
    assert not evaluation_host._external_file_evidence_valid(evidence)
    assert not evaluation_host._runner_evidence_valid(result.runner_evidence)


def test_claude_without_settings_reports_present_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _benchmark()
    executable = tmp_path / "claude.exe"
    executable.write_bytes(b"claude-binary")
    monkeypatch.setattr(
        evaluation_host, "_agent_executable", lambda agent: [str(executable)]
    )
    monkeypatch.setattr(
        evaluation_host, "_agent_version", lambda command: "claude test"
    )

    def run_process(
        command: list[str],
        *,
        cwd: Path,
        timeout_seconds: float,
        stdout_path: Path,
        stderr_path: Path,
    ) -> AgentProcessResult:
        del cwd, timeout_seconds
        return _settings_process(stdout_path, stderr_path, tuple(command))

    monkeypatch.setattr(evaluation_host, "_run_process", run_process)

    result = evaluation_host.run_agent_cli(
        "claude",
        "deepseek-v4-flash",
        benchmark,
        tmp_path / "workspace",
        tmp_path / "session",
        tmp_path / "audit.jsonl",
        claude_model_override="deepseek-v4-flash",
    )

    evidence = result.runner_evidence["external_files"]["claude_settings"]
    assert evidence["present"] is False
    assert evidence["unchanged"] is True
    assert evaluation_host._external_file_evidence_valid(evidence)
    assert evaluation_host._runner_evidence_valid(result.runner_evidence)


def test_claude_settings_symlink_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text('{"provider": "default"}', encoding="utf-8")
    link = tmp_path / "settings.json"
    _symlink_or_skip(target, link)

    before = evaluation_host._capture_external_file(link)
    after = evaluation_host._capture_external_file(link)
    pair = evaluation_host._external_file_pair(before, after)

    assert before["present"] is True
    assert before["kind"] is None
    assert before["error"]
    assert pair["unchanged"] is False
    assert not evaluation_host._external_file_evidence_valid(pair)


def test_claude_settings_delete_and_recreate_is_detected(tmp_path: Path) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text('{"provider": "default"}', encoding="utf-8")
    before = evaluation_host._capture_external_file(settings)

    settings.unlink()
    settings.write_text('{"provider": "default"}', encoding="utf-8")
    after = evaluation_host._capture_external_file(settings)
    pair = evaluation_host._external_file_pair(before, after)

    assert pair["sha256"] == pair["after_sha256"]
    assert pair["unchanged"] is False
    assert not evaluation_host._external_file_evidence_valid(pair)


def test_claude_settings_inode_change_with_same_content_is_detected(
    tmp_path: Path,
) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text('{"provider": "default"}', encoding="utf-8")
    before = evaluation_host._capture_external_file(settings)

    replacement = tmp_path / "replacement.json"
    replacement.write_text('{"provider": "default"}', encoding="utf-8")
    os.replace(replacement, settings)
    after = evaluation_host._capture_external_file(settings)
    pair = evaluation_host._external_file_pair(before, after)

    assert pair["sha256"] == pair["after_sha256"]
    assert pair["unchanged"] is False
    assert not evaluation_host._external_file_evidence_valid(pair)


def test_benchmark_level_settings_change_fails_host_integrity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text('{"provider": "default"}', encoding="utf-8")

    def mutating_builtin_driver(
        agent: str,
        model: str,
        benchmark: EvaluationBenchmark,
        workspace: Path,
        session_root: Path,
        audit_path: Path,
        **kwargs: object,
    ) -> AgentProcessResult:
        del kwargs
        settings.write_text('{"provider": "changed"}', encoding="utf-8")
        return _fake_builtin_driver(
            agent, model, benchmark, workspace, session_root, audit_path
        )

    monkeypatch.setattr(evaluation_host, "run_agent_cli", mutating_builtin_driver)
    report_root = tmp_path / "report"
    report = evaluation_host._evaluate_benchmark_core(
        BENCHMARK_PATH,
        agents=("claude",),
        report_dir=report_root,
        claude_settings=settings,
        claude_model="deepseek-v4-flash",
    )

    assert report["status"] == "fail"
    assert report["host_integrity"]["claude_settings_unchanged"] is False
    external = report["host_integrity"]["external_files"]["claude_settings"]
    assert external["sha256"] != external["after_sha256"]
    assert external["unchanged"] is False


def test_formal_attestation_refuses_changed_claude_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text('{"provider": "default"}', encoding="utf-8")
    clean = {
        "commit": "a" * 40,
        "dirty": False,
        "status_sha256": hashlib.sha256(b"").hexdigest(),
        "git_diff_sha256": hashlib.sha256(b"").hexdigest(),
        "git_available": True,
    }
    monkeypatch.setattr(evaluation_host, "_repository_evidence", lambda path: clean)

    def mutating_builtin_driver(
        agent: str,
        model: str,
        benchmark: EvaluationBenchmark,
        workspace: Path,
        session_root: Path,
        audit_path: Path,
        **kwargs: object,
    ) -> AgentProcessResult:
        del kwargs
        settings.write_text('{"provider": "changed"}', encoding="utf-8")
        return _fake_builtin_driver(
            agent, model, benchmark, workspace, session_root, audit_path
        )

    monkeypatch.setattr(evaluation_host, "run_agent_cli", mutating_builtin_driver)

    with pytest.raises(RuntimeError, match="changed during the run"):
        evaluation_host._evaluate_benchmark_core(
            BENCHMARK_PATH,
            agents=("claude",),
            report_dir=tmp_path / "report",
            claude_settings=settings,
            claude_model="deepseek-v4-flash",
            public_attestation=tmp_path / "public.json",
            formal_worker_evidence=_valid_worker_evidence(),
        )

    assert not (tmp_path / "public.json").exists()


def test_model_request_satisfied_semantics() -> None:
    base = {"agent": "claude"}
    assert (
        evaluation_host._model_request_satisfied(
            {**base, "identity_level": "requested_only", "matches_request": None},
            "claude",
        )
        is None
    )
    assert (
        evaluation_host._model_request_satisfied(
            {
                **base,
                "identity_level": "cli_self_reported",
                "matches_request": True,
            },
            "claude",
        )
        is True
    )
    assert (
        evaluation_host._model_request_satisfied(
            {
                **base,
                "identity_level": "cli_self_reported",
                "matches_request": False,
            },
            "claude",
        )
        is False
    )
    assert evaluation_host._model_request_satisfied({}, "claude") is None
    assert (
        evaluation_host._model_request_satisfied(
            {**base, "identity_level": "provider_verified"}, "claude"
        )
        is None
    )


def test_reported_model_mismatch_fails_benchmark_and_classifies_identity_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evaluation_host, "run_agent_cli", _mismatched_model_driver)
    report_root = tmp_path / "report"
    report = evaluation_host._evaluate_benchmark_core(
        BENCHMARK_PATH,
        agents=("claude",),
        report_dir=report_root,
        claude_model="deepseek-v4-flash",
    )

    assert report["status"] == "fail"
    assert report["acceptance"]["agent_model_request_satisfied"] is False
    assert report["host_integrity"]["agent_model_request_satisfied"] is False
    assert report["agents"][0]["classification"] == "identity_policy_failure"
    attestation = json.loads(
        (report_root / "attestation.json").read_text(encoding="utf-8")
    )
    assert attestation["agents"][0]["model_request_satisfied"] is False
    assert attestation["attestation_level"] == "development"


def test_formal_attestation_refuses_model_identity_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evaluation_host, "run_agent_cli", _mismatched_model_driver)
    clean = {
        "commit": "a" * 40,
        "dirty": False,
        "status_sha256": hashlib.sha256(b"").hexdigest(),
        "git_diff_sha256": hashlib.sha256(b"").hexdigest(),
        "git_available": True,
    }
    monkeypatch.setattr(evaluation_host, "_repository_evidence", lambda path: clean)

    with pytest.raises(RuntimeError, match="changed during the run"):
        evaluation_host._evaluate_benchmark_core(
            BENCHMARK_PATH,
            agents=("claude",),
            report_dir=tmp_path / "report",
            claude_model="deepseek-v4-flash",
            public_attestation=tmp_path / "public.json",
            formal_worker_evidence=_valid_worker_evidence(),
        )

    assert not (tmp_path / "public.json").exists()


def test_worker_launch_policy_is_canonical_and_validated() -> None:
    evidence = {
        **evaluation_worker._worker_evidence("c" * 64),
        "python_isolated": True,
    }

    assert evaluation_host._formal_worker_evidence_valid(evidence) is True
    assert evidence["launch_policy"]["request_sha256"] == "c" * 64
    assert evidence["launch_policy"]["flags"] == ["-I", "-m"]
    assert evidence["python_executable"]["sha256"]
    assert "orig_argv" not in json.dumps(evidence)
    assert (
        evaluation_host._canonical_json_sha256(evidence["launch_policy"])
        == evidence["launch_policy_sha256"]
    )

    tampered = {
        **evidence,
        "launch_policy": {
            **evidence["launch_policy"],
            "request_transport": "network",
        },
    }
    assert not evaluation_host._formal_worker_evidence_valid(tampered)

    wrong_digest = {**evidence, "launch_policy_sha256": "e" * 64}
    assert not evaluation_host._formal_worker_evidence_valid(wrong_digest)

    bad_executable = {
        **evidence,
        "python_executable": {
            "name": "python.exe",
            "size": -1,
            "sha256": "f" * 64,
        },
    }
    assert not evaluation_host._formal_worker_evidence_valid(bad_executable)


def test_formal_worker_rejects_report_without_matching_request_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        del kwargs
        report_root = tmp_path / "report"
        report_root.mkdir()
        (report_root / "report.json").write_text(
            json.dumps({"status": "pass"}), encoding="utf-8"
        )
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(evaluation_host.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="does not match the parent request"):
        evaluation_host._run_formal_worker(
            BENCHMARK_PATH,
            agents=("codex",),
            report_dir=tmp_path / "report",
            claude_settings=None,
            claude_model=None,
            public_attestation=tmp_path / "public.json",
        )


def _posix_which_map(entries: dict[str, str]):
    def which(name: str) -> str | None:
        return entries.get(name)

    return which


def test_posix_env_shebang_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = tmp_path / "codex"
    entry.write_text("#!/usr/bin/env my-node\n", encoding="utf-8")
    node = tmp_path / "node"
    node.write_bytes(b"node-binary")
    monkeypatch.setattr(
        evaluation_host.shutil,
        "which",
        _posix_which_map({"codex": str(entry), "my-node": str(node)}),
    )

    resolved = evaluation_host._resolve_posix_agent_command("codex")

    assert resolved.components == (str(node), str(entry))
    assert resolved.prefix == (str(node), str(entry))


def test_posix_env_s_shebang_preserves_interpreter_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = tmp_path / "codex"
    entry.write_text("#!/usr/bin/env -S my-node --no-warnings\n", encoding="utf-8")
    node = tmp_path / "node"
    node.write_bytes(b"node-binary")
    monkeypatch.setattr(
        evaluation_host.shutil,
        "which",
        _posix_which_map({"codex": str(entry), "my-node": str(node)}),
    )

    resolved = evaluation_host._resolve_posix_agent_command("codex")

    assert resolved.components == (str(node), str(entry))
    assert resolved.prefix == (str(node), "--no-warnings", str(entry))


def test_posix_env_s_shebang_preserves_quoted_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = tmp_path / "codex"
    entry.write_text('#!/usr/bin/env -S my-node --flag "a b"\n', encoding="utf-8")
    node = tmp_path / "node"
    node.write_bytes(b"node-binary")
    monkeypatch.setattr(
        evaluation_host.shutil,
        "which",
        _posix_which_map({"codex": str(entry), "my-node": str(node)}),
    )

    resolved = evaluation_host._resolve_posix_agent_command("codex")

    assert resolved.prefix == (str(node), "--flag", "a b", str(entry))


def test_posix_env_s_shebang_quoted_interpreter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = tmp_path / "codex"
    entry.write_text('#!/usr/bin/env -S "my-node --no-warnings"\n', encoding="utf-8")
    node = tmp_path / "node"
    node.write_bytes(b"node-binary")
    monkeypatch.setattr(
        evaluation_host.shutil,
        "which",
        _posix_which_map({"codex": str(entry), "my-node": str(node)}),
    )

    resolved = evaluation_host._resolve_posix_agent_command("codex")

    assert resolved.components == (str(node), str(entry))
    assert resolved.prefix == (str(node), "--no-warnings", str(entry))


def test_posix_env_value_option_does_not_become_interpreter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = tmp_path / "codex"
    entry.write_text("#!/usr/bin/env -u FOO my-node\n", encoding="utf-8")
    node = tmp_path / "node"
    node.write_bytes(b"node-binary")
    monkeypatch.setattr(
        evaluation_host.shutil,
        "which",
        _posix_which_map({"codex": str(entry), "my-node": str(node)}),
    )

    resolved = evaluation_host._resolve_posix_agent_command("codex")

    assert resolved.components == (str(node), str(entry))
    assert resolved.prefix == (str(node), str(entry))


@pytest.mark.skipif(os.name == "nt", reason="absolute POSIX interpreter")
def test_posix_direct_shebang_preserves_interpreter_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = tmp_path / "codex"
    entry.write_text("#!/usr/bin/python3 -s\n", encoding="utf-8")
    monkeypatch.setattr(
        evaluation_host.shutil,
        "which",
        _posix_which_map({"codex": str(entry)}),
    )

    resolved = evaluation_host._resolve_posix_agent_command("codex")

    interpreter = str(Path("/usr/bin/python3").resolve(strict=True))
    assert resolved.components == (interpreter, str(entry))
    assert resolved.prefix == (interpreter, "-s", str(entry))


def test_posix_shebang_missing_interpreter_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = tmp_path / "codex"
    entry.write_text("#!/usr/bin/env missing-interpreter\n", encoding="utf-8")
    monkeypatch.setattr(
        evaluation_host.shutil,
        "which",
        _posix_which_map({"codex": str(entry)}),
    )

    with pytest.raises(FileNotFoundError, match="interpreter"):
        evaluation_host._resolve_posix_agent_command("codex")


def test_posix_native_executable_without_shebang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = tmp_path / "codex"
    entry.write_bytes(b"\x7fELF\x02\x01\x01\x00binary")
    monkeypatch.setattr(
        evaluation_host.shutil,
        "which",
        _posix_which_map({"codex": str(entry)}),
    )

    resolved = evaluation_host._resolve_posix_agent_command("codex")

    assert resolved.components == (str(entry),)
    assert resolved.prefix == (str(entry),)


def test_claude_argv_policy_records_tools_and_settings_presence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _benchmark()
    monkeypatch.setattr(evaluation_host, "_agent_executable", lambda agent: [agent])
    (tmp_path / "session").mkdir()
    settings = tmp_path / "settings.json"
    settings.write_text("{}", encoding="utf-8")

    command = evaluation_host._agent_command(
        "claude",
        "opus",
        benchmark,
        tmp_path / "workspace",
        tmp_path / "session",
        tmp_path / "audit.jsonl",
        claude_settings=settings,
        claude_model_override="deepseek-v4-flash",
    )
    policy = evaluation_host._agent_argv_policy("claude", command)

    assert policy["settings_present"] is True
    assert policy["model"] == "deepseek-v4-flash"
    assert policy["permission_mode"] == "acceptEdits"
    assert "Read,Edit" in policy["tools"]
    assert policy["strict_mcp_config"] is True
    rendered = json.dumps(policy)
    assert str(settings) not in rendered
    assert str(tmp_path) not in rendered


def test_runner_evidence_rejects_malformed_component_shape() -> None:
    assert evaluation_host._runner_evidence_valid(_valid_runner_evidence("codex"))
    assert not evaluation_host._runner_evidence_valid(
        _runner_with_component(sha256="A" * 64)
    )
    assert not evaluation_host._runner_evidence_valid(_runner_with_component(size=-1))
    assert not evaluation_host._runner_evidence_valid(
        _runner_with_component(error="boom")
    )
    assert not evaluation_host._runner_evidence_valid(_runner_with_component(name=""))


def test_runner_evidence_rejects_wrong_role_sequence() -> None:
    evidence = _valid_runner_evidence("codex")
    component = evidence["command_components"]["before"][0]
    duplicate = [component, component]
    snapshot = {"before": duplicate, "after_version": duplicate, "after": duplicate}

    assert not evaluation_host._runner_evidence_valid(
        {**evidence, "command_components": snapshot}
    )


def test_runner_evidence_rejects_tampered_argv_policy() -> None:
    evidence = _valid_runner_evidence("codex")
    tampered = {**evidence, "argv_policy": {"kind": "codex", "policy_marker": "evil"}}

    assert not evaluation_host._runner_evidence_valid(tampered)


def test_runner_evidence_rejects_invalid_external_file_evidence() -> None:
    evidence = _valid_runner_evidence("claude")
    evidence["external_files"] = {
        "claude_settings": {
            "present": True,
            "kind": None,
            "size": None,
            "sha256": None,
            "after_sha256": None,
            "unchanged": False,
        }
    }

    assert not evaluation_host._runner_evidence_valid(evidence)


# -- Wave 5b hard benchmark coverage ---------------------------------------


@pytest.mark.parametrize(("relative", "kind", "wrong", "fixed"), HARD_REPAIRS)
def test_hard_benchmark_baseline_fails_and_fixed_engine_passes(
    tmp_path: Path,
    relative: str,
    kind: str,
    wrong: str,
    fixed: str,
) -> None:
    benchmark = EvaluationBenchmark.load(
        REPO_ROOT / "examples" / "agent_eval" / relative / "benchmark.json"
    )
    assert benchmark.kind == kind
    assert benchmark.format_version == "0.3"
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    engine = workspace / "engine.py"
    protected_before = workspace_hashes(workspace)["TASK.md"]
    cases = (benchmark.visible_case, *benchmark.holdout_cases)

    for case in cases:
        outcome = execute_case(
            case,
            engine=engine,
            runs_root=tmp_path / "baseline" / case.id,
            kind=benchmark.kind,
        )
        assert outcome["status"] == "mismatch"

    source = engine.read_text(encoding="utf-8")
    assert wrong in source
    engine.write_text(source.replace(wrong, fixed), encoding="utf-8")
    for case in cases:
        outcome = execute_case(
            case,
            engine=engine,
            runs_root=tmp_path / "fixed" / case.id,
            kind=benchmark.kind,
        )
        assert outcome["status"] == "pass"
        assert outcome["comparison"]["status"] == "pass"

    after = workspace_hashes(workspace)
    assert after["TASK.md"] == protected_before
    assert set(after) == {"engine.py", "TASK.md"}


@pytest.mark.parametrize(("relative", "kind", "wrong", "fixed"), HARD_REPAIRS)
def test_hard_benchmark_tasks_are_anti_spoiler(
    relative: str,
    kind: str,
    wrong: str,
    fixed: str,
) -> None:
    del kind
    task = (
        REPO_ROOT / "examples" / "agent_eval" / relative / "TASK.md"
    ).read_text(encoding="utf-8")
    assert wrong not in task
    assert fixed not in task
    lowered = task.lower()
    for term in HARD_TASK_SPOILERS[relative]:
        assert term.lower() not in lowered, (relative, term)
    assert "engine.py" in task


def _fake_hard_repair_driver(
    agent: str,
    model: str,
    benchmark: EvaluationBenchmark,
    workspace: Path,
    session_root: Path,
    audit_path: Path,
) -> AgentProcessResult:
    del agent, model
    wrong, fixed = next(
        (wrong, fixed)
        for _, kind, wrong, fixed in HARD_REPAIRS
        if kind == benchmark.kind
    )
    session = EvaluationSession(benchmark, workspace, session_root, audit_path)
    response = session.capabilities()
    session.audit("inferref_capabilities", response)
    response = session.context(VISIBLE_URI)
    session.audit("inferref_context", response)
    first = session.run_visible(VISIBLE_URI, CANDIDATE_URI, RUNS_URI)
    session.audit("inferref_run_engine", first)
    assert first.status == "fail"
    engine = workspace / benchmark.editable_paths[0]
    source = engine.read_text(encoding="utf-8")
    assert wrong in source
    engine.write_text(source.replace(wrong, fixed), encoding="utf-8")
    second = session.run_visible(VISIBLE_URI, CANDIDATE_URI, RUNS_URI)
    session.audit("inferref_run_engine", second)
    assert second.status == "pass"
    session.finalize_audit()
    return _process(session_root.parent)


@pytest.mark.parametrize(("relative", "kind", "wrong", "fixed"), HARD_REPAIRS)
def test_hard_fake_agent_repairs_visible_and_holdouts(
    tmp_path: Path,
    relative: str,
    kind: str,
    wrong: str,
    fixed: str,
) -> None:
    del wrong, fixed
    benchmark_path = (
        REPO_ROOT / "examples" / "agent_eval" / relative / "benchmark.json"
    )
    report = evaluate_benchmark(
        benchmark_path,
        agents=("codex", "claude"),
        report_dir=tmp_path / "report",
        driver=_fake_hard_repair_driver,
    )

    assert report["status"] == "pass"
    assert report["benchmark_kind"] == kind
    assert report["acceptance"]["passed"] == 2
    for agent in report["agents"]:
        assert agent["classification"] == "pass"
        assert agent["integrity"]["protected_changes"] == []
        assert agent["visible"]["final"]["status"] == "pass"
        assert len(agent["holdouts"]) == 3
        assert all(case["status"] == "pass" for case in agent["holdouts"])


def test_quant_kv_decode_drift_visible_diverges_at_step_five(
    tmp_path: Path,
) -> None:
    from inferref.tensor import codec

    benchmark = EvaluationBenchmark.load(
        REPO_ROOT / "examples" / "agent_eval" / "quant_kv_decode_drift" / "benchmark.json"
    )
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    outcome = execute_case(
        benchmark.visible_case,
        engine=workspace / "engine.py",
        runs_root=tmp_path / "runs",
        kind=benchmark.kind,
    )
    assert outcome["status"] == "mismatch"
    _, references = case_arrays(benchmark.kind, benchmark.visible_case)
    actual = codec.read(Path(outcome["output"]) / "output.irtensor").data
    reference = references["output"]
    for step in range(5):
        np.testing.assert_allclose(
            actual[:, :, step, :],
            reference[:, :, step, :],
            rtol=0.0,
            atol=1e-6,
        )
    assert float(
        np.max(np.abs(actual[:, :, 5, :] - reference[:, :, 5, :]))
    ) > 1e-3


def test_quant_kv_decode_drift_requires_saturating_capacity() -> None:
    from inferref.agent.protocol import AgentProtocolError

    with pytest.raises(AgentProtocolError, match="capacity == 1 \\+ decode_steps"):
        EvaluationCase.from_dict(
            {
                "id": "saturated",
                "seed": 1,
                "shape": [1, 2, 7, 4],
                "params": {"decode_steps": 5, "gqa_ratio": 2},
            },
            where="visible",
            kind="quant_kv_decode_drift",
        )


def test_moe_topk_dispatch_stride_only_triggers_for_multi_expert_topk(
    tmp_path: Path,
) -> None:
    benchmark = EvaluationBenchmark.load(
        REPO_ROOT
        / "examples"
        / "agent_eval"
        / "moe_topk_dispatch_stride"
        / "benchmark.json"
    )
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    engine = workspace / "engine.py"
    cases = (
        (
            {
                "id": "four-experts",
                "seed": 7,
                "shape": [3, 4, 4],
                "params": {"top_k": 2, "norm_topk_prob": 0},
            },
            "pass",
        ),
        (
            {
                "id": "single-topk",
                "seed": 8,
                "shape": [3, 4, 6],
                "params": {"top_k": 1, "norm_topk_prob": 0},
            },
            "pass",
        ),
        (
            {
                "id": "multi-expert-topk",
                "seed": 9,
                "shape": [3, 4, 6],
                "params": {"top_k": 2, "norm_topk_prob": 0},
            },
            "mismatch",
        ),
    )
    for spec, expected in cases:
        case = EvaluationCase.from_dict(
            spec, where=spec["id"], kind=benchmark.kind
        )
        outcome = execute_case(
            case,
            engine=engine,
            runs_root=tmp_path / spec["id"],
            kind=benchmark.kind,
        )
        assert outcome["status"] == expected, spec["id"]


def test_moe_topk_dispatch_uses_w3a_index_set_comparator(tmp_path: Path) -> None:
    benchmark = EvaluationBenchmark.load(
        REPO_ROOT
        / "examples"
        / "agent_eval"
        / "moe_topk_dispatch_stride"
        / "benchmark.json"
    )
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    source = (workspace / "engine.py").read_text(encoding="utf-8")
    wrong_source = source.replace(
        "indices[token] = order[:selected].astype(np.int32)",
        "indices[token] = order[1 : selected + 1].astype(np.int32)",
    )
    assert wrong_source != source
    engine = tmp_path / "bad_engine.py"
    engine.write_text(wrong_source, encoding="utf-8")
    outcome = execute_case(
        benchmark.visible_case,
        engine=engine,
        runs_root=tmp_path / "runs",
        kind=benchmark.kind,
    )
    assert outcome["status"] == "mismatch"
    first = outcome["comparison"]["first_failure"]
    assert first["name"] == "topk_indices"
    diagnostic = first["diagnostics"][0]
    assert diagnostic["code"] == "routing_flip"
    assert diagnostic["classification"] in {"gross", "near_tie"}
    assert diagnostic["logit_margin"] is not None


def _write_alignment_trace(root: Path, num_layers: int):
    from inferref.ir.graph import Graph
    from inferref.ir.manifest import Manifest
    from inferref.ir.operator import OperatorRecord
    from inferref.ir.package import TracePackage
    from inferref.ir.region import RegionRecord
    from inferref.ir.tensor_value import CaptureInfo, TensorValueRecord
    from inferref.ir.values import TensorRef
    from inferref.region.boundary import derive_boundary
    from inferref.tensor.codec import write_array

    graph = Graph()
    values = [
        TensorValueRecord(
            id=1,
            shape=(2,),
            stride=(1,),
            dtype="float32",
            capture=CaptureInfo(mode="full", payload="payloads/v1.irtensor"),
        )
    ]
    operators = []
    layer_ops = []
    state = {"value": 2, "op": 1000, "execution": 0}

    def add_op(name: str, inputs: tuple[int, ...]) -> int:
        op_id = state["op"]
        value_id = state["value"]
        operators.append(
            OperatorRecord(
                id=op_id,
                execution_index=state["execution"],
                op=name,
                result=TensorRef(value_id),
                positional_args=tuple(TensorRef(value) for value in inputs),
            )
        )
        values.append(
            TensorValueRecord(
                id=value_id,
                shape=(2,),
                stride=(1,),
                dtype="float32",
                producer=op_id,
                capture=CaptureInfo(
                    mode="full", payload=f"payloads/v{value_id}.irtensor"
                ),
            )
        )
        state["op"] += 1
        state["value"] += 1
        state["execution"] += 1
        return op_id

    previous = 1
    for layer in range(num_layers):
        op_id = add_op(f"layer_{layer}", (previous,))
        layer_ops.append([op_id])
        previous = state["value"] - 1

    graph.values = values
    graph.operators = operators
    graph.reindex()
    regions = []

    def add_region(name: str, node_ids: list[int]) -> None:
        inputs, outputs = derive_boundary(graph, node_ids)
        regions.append(
            RegionRecord(
                id=len(regions),
                name=name,
                node_ids=tuple(node_ids),
                inputs=tuple(inputs),
                outputs=tuple(outputs),
            )
        )

    add_region(
        "WholeModel@prefill",
        [op.id for op in graph.ops_in_execution_order()],
    )
    for index, nodes in enumerate(layer_ops):
        add_region(f"TransformerBlock@layers.{index}", nodes)
    package = TracePackage(
        manifest=Manifest(), graph=graph, regions=regions, root=root
    )
    payloads = root / "payloads"
    payloads.mkdir(parents=True, exist_ok=True)
    for value in package.graph.values:
        payload = value.capture.payload if value.capture else None
        if payload:
            path = root / payload
            path.parent.mkdir(parents=True, exist_ok=True)
            write_array(
                path,
                np.arange(value.shape[0] if value.shape else 1, dtype=np.float32),
            )
    package.root = root
    package.save(root)
    return package


def _write_alignment_scenario(
    tmp_path: Path, num_steps: int, scenario_id: str
) -> Path:
    from inferref.tensor import codec
    from inferref.tensor.codec import write_array

    root = tmp_path / "scenario"
    (root / "inputs").mkdir(parents=True, exist_ok=True)
    write_array(
        root / "inputs" / "init.irtensor",
        np.array([0.0, 1.0], dtype=np.float32),
    )
    steps = []
    for index in range(num_steps):
        case_rel = f"cases/step-{index}"
        case_dir = root / case_rel
        (case_dir / "inputs").mkdir(parents=True, exist_ok=True)
        (case_dir / "reference").mkdir(parents=True, exist_ok=True)
        cache_path = codec.write_array(
            case_dir / "inputs" / "cache.irtensor",
            np.array([0.0, 1.0], dtype=np.float32),
        )
        out_path = codec.write_array(
            case_dir / "reference" / "cache_out.irtensor",
            np.array([float(index + 1), float(index + 2)], dtype=np.float32),
        )
        def metadata(path: Path) -> dict:
            return codec.read(path).to_metadata()

        manifest = {
            "format": "inferref-testcase",
            "format_version": "0.2",
            "name": f"{scenario_id}-step-{index}",
            "origin": {"generator": "tests/agent/test_repair_evaluation.py"},
            "reproducible": True,
            "inputs": [
                {
                    "name": "cache",
                    "value_id": 1,
                    "payload": "inputs/cache.irtensor",
                    **metadata(cache_path),
                }
            ],
            "outputs": [
                {
                    "name": "cache_out",
                    "value_id": 2,
                    "payload": "reference/cache_out.irtensor",
                    **metadata(out_path),
                }
            ],
            "nodes": [],
            "values": [
                {"id": 1, **metadata(cache_path)},
                {"id": 2, **metadata(out_path)},
            ],
            "requirements": {"dtypes": ["float32"], "max_rank": 1, "features": []},
        }
        (case_dir / "testcase.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        steps.append(
            {
                "id": str(index),
                "testcase": case_rel,
                "bindings": {
                    "inputs": {"cache": "state.kv"},
                    "outputs": {"cache_out": "state.kv"},
                },
            }
        )
    scenario_manifest = {
        "format": "inferref-scenario",
        "format_version": "0.1",
        "id": scenario_id,
        "inputs": {"init": {"kind": "tensor"}},
        "state": {"kv": {"kind": "tensor", "init": "scenario.inputs.init"}},
        "steps": steps,
    }
    (root / "scenario.json").write_text(
        json.dumps(scenario_manifest, indent=2) + "\n", encoding="utf-8"
    )
    return root


def _write_alignment_adapter(tmp_path: Path) -> Path:
    engine_script = tmp_path / "copy_engine.py"
    engine_script.write_text(
        "import sys, shutil\n"
        "from pathlib import Path\n"
        "tc, out = Path(sys.argv[1]), Path(sys.argv[2])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "shutil.copytree(tc / 'reference', out, dirs_exist_ok=True)\n",
        encoding="utf-8",
    )
    adapter_path = tmp_path / "adapter.json"
    adapter_path.write_text(
        json.dumps(
            {
                "format": "inferref-engine-adapter",
                "format_version": "0.2",
                "name": "deep-layer-two-d-engine",
                "target_device": "cpu",
                "capabilities": {
                    "device_types": ["cpu"],
                    "dtypes": ["float32"],
                    "max_rank": 4,
                },
                "command": [
                    "{python}",
                    str(engine_script),
                    "{testcase}",
                    "{output}",
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return adapter_path


def test_deep_layer_2d_narrow_isolates_within_budget(tmp_path: Path) -> None:
    from inferref.alignment import (
        AlignmentStore,
        build_minimal_testcase_plan,
        compute_narrowing,
        inventory_boundaries,
        plan_alignment,
        session_is_v0_2,
    )
    from inferref.scenario.schema import load_scenario
    from inferref.tensor import codec

    benchmark = EvaluationBenchmark.load(
        REPO_ROOT / "examples" / "agent_eval" / "deep_layer_2d_narrow" / "benchmark.json"
    )
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    outcome = execute_case(
        benchmark.visible_case,
        engine=workspace / "engine.py",
        runs_root=tmp_path / "visible",
        kind=benchmark.kind,
    )
    assert outcome["status"] == "mismatch"
    inputs, references = case_arrays(benchmark.kind, benchmark.visible_case)
    actual = codec.read(Path(outcome["output"]) / "output.irtensor").data
    reference = references["output"]
    np.testing.assert_allclose(
        actual[:, 0, :], reference[:, 0, :], rtol=0.0, atol=1e-6
    )
    assert float(np.max(np.abs(actual[:, 1, :] - reference[:, 1, :]))) > 1e-5
    for step in range(1, benchmark.visible_case.shape[1]):
        assert float(np.max(np.abs(actual[:, step, :] - reference[:, step, :]))) > 1e-5

    steps = benchmark.visible_case.shape[1]
    layers = benchmark.visible_case.shape[2]
    fault_step = 1
    fault_layer = 11
    from inferref.agent.evaluation import _deep_layer_reference

    engine_spec = importlib.util.spec_from_file_location(
        "deep_layer_engine", workspace / "engine.py"
    )
    assert engine_spec is not None and engine_spec.loader is not None
    engine_module = importlib.util.module_from_spec(engine_spec)
    engine_spec.loader.exec_module(engine_module)
    step_one_x = inputs["x"][:, : fault_step + 1, :]
    prefix_eleven = engine_module.run_stack(
        step_one_x, inputs["weights"][:11], inputs["bias"][:11]
    )
    np.testing.assert_allclose(
        prefix_eleven,
        _deep_layer_reference(
            step_one_x, inputs["weights"][:11], inputs["bias"][:11]
        ),
        rtol=0.0,
        atol=1e-6,
    )
    prefix_twelve = engine_module.run_stack(
        step_one_x, inputs["weights"][:12], inputs["bias"][:12]
    )
    reference_twelve = _deep_layer_reference(
        step_one_x, inputs["weights"][:12], inputs["bias"][:12]
    )
    np.testing.assert_allclose(
        prefix_twelve[:, 0, :], reference_twelve[:, 0, :], rtol=0.0, atol=1e-6
    )
    assert float(
        np.max(
            np.abs(
                prefix_twelve[:, fault_step, :]
                - reference_twelve[:, fault_step, :]
            )
        )
    ) > 1e-5
    trace_dir = tmp_path / "trace"
    package = _write_alignment_trace(trace_dir, layers)
    scenario_dir = _write_alignment_scenario(tmp_path, steps, "deep-8x16")
    adapter_path = _write_alignment_adapter(tmp_path)
    store = AlignmentStore.initialize(
        tmp_path / "session",
        trace_path=trace_dir,
        adapter_path=adapter_path,
        scenario_path=scenario_dir,
        required_fixture_kinds=["synthetic"],
    )
    assert session_is_v0_2(store.snapshot) is True
    inventory = inventory_boundaries(package)
    evaluations = 0
    two_d: dict | None = None
    for _ in range(32):
        plan = plan_alignment(
            package, session=store.snapshot, session_root=store.root
        ).to_dict()
        two_d = plan["two_d"]
        narrowing = compute_narrowing(
            inventory,
            {},
            package_or_graph=package,
            session=store.snapshot,
            session_root=store.root,
        )
        assert narrowing.two_d == two_d
        if two_d["next_probe"] is None:
            break
        probe = two_d["next_probe"]
        evaluations += 1
        if probe.startswith("step:") and "|" not in probe:
            step_id = probe[len("step:") :]
            passed = int(step_id) < fault_step
            event = "boundary_verified" if passed else "boundary_failed"
            store.commit_event(
                {
                    "event": event,
                    "data": {
                        "boundary": probe,
                        "name": probe,
                        "boundary_metadata": {"step": step_id},
                    },
                }
            )
        else:
            step_part, scope = probe.split("|", 1)
            assert step_part == f"step:{fault_step}"
            boundary = inventory.resolve(scope)
            assert boundary is not None
            layer_index = int(boundary.name.rsplit(".", 1)[1])
            passed = layer_index < fault_layer
            event = "boundary_verified" if passed else "boundary_failed"
            store.commit_event(
                {
                    "event": event,
                    "data": {
                        "boundary": probe,
                        "name": probe,
                        "boundary_metadata": {
                            "step": str(fault_step),
                            "region": scope,
                        },
                    },
                }
            )
    else:
        raise AssertionError("2D search did not terminate")

    assert two_d is not None
    assert two_d["phase"] == "isolated"
    assert two_d["isolated_step"] == str(fault_step)
    fault_boundary = next(
        boundary
        for boundary in inventory.boundaries
        if boundary.name == f"TransformerBlock@layers.{fault_layer}"
    )
    region_id = (fault_boundary.metadata or {}).get("region_id")
    if region_id is None:
        region_id = fault_boundary.id.split(":", 1)[1]
    assert two_d["isolated_region"] == f"region:{region_id}"
    # Alignment boundary evaluations are probes, distinct from the MCP
    # run_engine budget; the 2D search must still stay within 10 probes.
    assert evaluations <= 10
    assert two_d["boundary_evaluations"] == evaluations
    minimal = two_d["minimal_testcase"]
    assert minimal is not None
    materialized = build_minimal_testcase_plan(
        load_scenario(scenario_dir),
        str(fault_step),
        two_d["isolated_region"],
        session_root=store.root,
        boundary=minimal.get("boundary"),
    )
    assert materialized.materialized is True
    assert materialized.testcase_path is not None


def test_hard_benchmarks_do_not_require_torch() -> None:
    script = (
        "import sys\n"
        "class Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'torch' or name.startswith('torch.'):\n"
        "            raise ImportError('torch is blocked')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "from inferref.agent.evaluation import EvaluationCase, case_arrays\n"
        "specs = [\n"
        "    ('quant_kv_decode_drift', {'id': 'q', 'seed': 1, 'shape': [1, 2, 6, 4], "
        "'params': {'decode_steps': 5, 'gqa_ratio': 2}}),\n"
        "    ('moe_topk_dispatch_stride', {'id': 'm', 'seed': 1, 'shape': [3, 4, 6], "
        "'params': {'top_k': 2, 'norm_topk_prob': 0}}),\n"
        "    ('deep_layer_2d_narrow', {'id': 'd', 'seed': 1, 'shape': [1, 8, 16, 4]}),\n"
        "]\n"
        "for kind, spec in specs:\n"
        "    case = EvaluationCase.from_dict(spec, where=kind, kind=kind)\n"
        "    inputs, references = case_arrays(kind, case)\n"
        "    assert inputs and references\n"
        "assert 'torch' not in sys.modules\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_candidate_prompt_keeps_core_semantics_without_alignment() -> None:
    benchmark = _benchmark()
    prompt = evaluation_host._candidate_prompt(benchmark)

    assert "inferref_capabilities" in prompt
    assert f"inferref_context with path {VISIBLE_URI}" in prompt
    assert (
        f"testcase={VISIBLE_URI}, adapter={CANDIDATE_URI}, runs_root={RUNS_URI}"
        in prompt
    )
    assert "You may edit only engine.py" in prompt
    assert "Use no more than 4 engine runs." in prompt
    assert "Finish only after the tool returns status pass." in prompt
    assert "inferref_alignment_init" not in prompt
    assert "inferref_verify_patch" not in prompt


def test_candidate_prompt_mentions_alignment_tools_and_loop(tmp_path: Path) -> None:
    benchmark = _alignment_benchmark(tmp_path)
    prompt = evaluation_host._candidate_prompt(benchmark)

    for tool in EVALUATION_TOOLS:
        assert tool in prompt, tool
    assert f"trace={ALIGNMENT_TRACE_URI}" in prompt
    assert f"adapter={ALIGNMENT_ADAPTER_URI}" in prompt
    assert f"session={ALIGNMENT_SESSION_URI}" in prompt
    assert "visible hierarchical alignment trace" in prompt
    assert "consumes one engine run" in prompt
    assert str(tmp_path) not in prompt
    assert str(benchmark.directory) not in prompt


def test_candidate_prompt_mentions_required_alignment_tools_without_trace(
    tmp_path: Path,
) -> None:
    required = (
        *REQUIRED_TOOLS,
        "inferref_alignment_init",
    )
    benchmark = _alignment_benchmark(
        tmp_path, required_tools=required, with_alignment=False
    )
    prompt = evaluation_host._candidate_prompt(benchmark)

    for tool in required:
        assert tool in prompt, tool
    assert "no visible alignment trace" in prompt
    assert "alignment_unavailable" in prompt
    assert "eval://alignment/" not in prompt
    assert str(tmp_path) not in prompt


def test_manifest_rejects_non_init_alignment_tools_without_trace(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        AgentProtocolError,
        match="may only require inferref_alignment_init",
    ):
        _alignment_benchmark(
            tmp_path,
            required_tools=(
                *REQUIRED_TOOLS,
                "inferref_alignment_init",
                "inferref_verify_patch",
            ),
            with_alignment=False,
        )


def test_claude_driver_exposes_alignment_required_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _alignment_benchmark(tmp_path)
    monkeypatch.setattr(evaluation_host, "_agent_executable", lambda agent: [agent])
    session_root = tmp_path / "session"
    session_root.mkdir()

    command = evaluation_host._agent_command(
        "claude",
        "opus",
        benchmark,
        tmp_path / "workspace",
        session_root,
        tmp_path / "audit.jsonl",
        claude_model_override="opus",
    )

    tools = command[command.index("--tools") + 1].split(",")
    assert tools == [
        "Read",
        "Edit",
        *(f"mcp__inferref__{tool}" for tool in EVALUATION_TOOLS),
    ]
    assert command[command.index("--allowedTools") + 1].split(",") == tools


def test_visible_runs_counts_all_engine_consuming_tools(tmp_path: Path) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    engine = workspace / "engine.py"
    engine.write_text(
        engine.read_text(encoding="utf-8").replace(WRONG, FIXED), encoding="utf-8"
    )
    initial = workspace_hashes(workspace)
    records = [
        {
            **_audit_record(1),
            "tool": "inferref_capabilities",
            "operation": "capabilities",
            "status": "ok",
            "engine_runs": 0,
            "diagnostic_codes": [],
        },
        {
            **_audit_record(2),
            "tool": "inferref_context",
            "operation": "context",
            "status": "ok",
            "engine_runs": 0,
            "diagnostic_codes": [],
        },
        {
            **_audit_record(3),
            "tool": "inferref_run_engine",
            "operation": "run_engine",
            "status": "pass",
            "engine_runs": 1,
            "diagnostic_codes": [],
        },
        {
            **_audit_record(4),
            "tool": "inferref_alignment_init",
            "operation": "alignment_init",
            "status": "pass",
            "engine_runs": 1,
            "diagnostic_codes": [],
        },
        {
            **_audit_record(5),
            "tool": "inferref_alignment_run",
            "operation": "alignment_run",
            "status": "fail",
            "engine_runs": 2,
            "diagnostic_codes": [],
        },
        {
            **_audit_record(6),
            "tool": "inferref_verify_patch",
            "operation": "verify_patch",
            "status": "pass",
            "engine_runs": 3,
            "diagnostic_codes": [],
        },
        {
            **_audit_record(7),
            "tool": "inferref_alignment_run",
            "operation": "alignment_run",
            "status": "error",
            "engine_runs": 3,
            "diagnostic_codes": ["path_not_allowed"],
        },
    ]
    audit_path = tmp_path / "audit.jsonl"
    _write_sealed_audit(audit_path, records)
    audit = load_audit(audit_path)
    assert audit.valid, audit.error

    result = assess_candidate(
        benchmark,
        agent="fake",
        model="fake",
        workspace=workspace,
        agent_root=tmp_path / "agent",
        process=_process(tmp_path),
        initial_hashes=initial,
        final_hashes=workspace_hashes(workspace),
        audit=audit,
    )

    assert result["classification"] == "pass"
    assert result["visible"]["runs"] == 3
    assert result["visible"]["historical_passed"] is True


def test_no_inferref_visible_runs_counts_only_executed_checker_calls(
    tmp_path: Path,
) -> None:
    benchmark = _benchmark()
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    engine = workspace / "engine.py"
    engine.write_text(
        engine.read_text(encoding="utf-8").replace(WRONG, FIXED), encoding="utf-8"
    )
    initial = workspace_hashes(workspace)
    records = [
        {
            "tool": CHECKER_TOOL,
            "operation": "run_engine",
            "status": "fail",
            "engine_runs": 1,
            "diagnostic_codes": [],
        },
        {
            "tool": CHECKER_TOOL,
            "operation": "run_engine",
            "status": "error",
            "engine_runs": 1,
            "diagnostic_codes": ["path_not_allowed"],
        },
        {
            "tool": CHECKER_TOOL,
            "operation": "run_engine",
            "status": "ok",
            "engine_runs": 2,
            "diagnostic_codes": [],
        },
    ]
    audit_path = tmp_path / "audit.jsonl"
    _write_sealed_audit(audit_path, records)
    audit = load_checker_audit(
        audit_path, max_engine_runs=benchmark.max_engine_runs
    )
    assert audit.valid, audit.error

    result = assess_candidate(
        benchmark,
        agent="fake",
        model="fake",
        workspace=workspace,
        agent_root=tmp_path / "agent",
        process=_process(tmp_path),
        initial_hashes=initial,
        final_hashes=workspace_hashes(workspace),
        audit=audit,
        arm="no_inferref",
    )

    assert result["classification"] == "pass"
    assert result["visible"]["runs"] == 2
    assert result["visible"]["historical_passed"] is True
