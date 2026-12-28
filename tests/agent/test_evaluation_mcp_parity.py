"""Blind evaluation MCP tool parity tests for InferRef 0.14 D9."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inferref.agent.evaluation import (
    ALIGNMENT_ADAPTER_URI,
    ALIGNMENT_SCENARIO_URI,
    ALIGNMENT_SESSION_URI,
    ALIGNMENT_TOOLS,
    ALIGNMENT_TRACE_URI,
    EVALUATION_TOOLS,
    REQUIRED_TOOLS,
    VISIBLE_URI,
    EvaluationBenchmark,
    EvaluationSession,
    _ALIGNMENT_METADATA_NUMERIC_KEYS,
    _audit_line,
    load_audit,
    prepare_workspace,
    sanitize_alignment_response,
    workspace_hashes,
)
from inferref.agent.evaluation_host import _protected_host_paths
from inferref.agent.evaluation_mcp import create_evaluation_server
from inferref.agent.protocol import AgentProtocolError, AgentResponse
from inferref.ir.graph import Graph
from inferref.ir.manifest import Manifest
from inferref.ir.module import ModuleRecord
from inferref.ir.operator import OperatorRecord
from inferref.ir.package import TracePackage
from inferref.ir.region import RegionRecord
from inferref.ir.tensor_value import CaptureInfo, TensorValueRecord
from inferref.ir.values import TensorRef
from inferref.tensor import codec
from inferref.tensor.codec import write_array

mcp = pytest.importorskip("mcp")

from mcp import Client

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = REPO_ROOT / "examples" / "agent_eval"

BASELINE_ENGINE = """\
import shutil
import struct
import sys
from pathlib import Path

tc, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
shutil.copytree(tc / "reference", out, dirs_exist_ok=True)
for tensor in sorted(out.glob("*.irtensor")):
    data = bytearray(tensor.read_bytes())
    header_size = int.from_bytes(data[6:8], "little")
    value = struct.unpack_from("<f", data, header_size)[0]
    struct.pack_into("<f", data, header_size, value + 1.0)
    tensor.write_bytes(data)
"""

FIXED_ENGINE = """\
import shutil
import sys
from pathlib import Path

tc, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
shutil.copytree(tc / "reference", out, dirs_exist_ok=True)
"""


def _write_alignment_trace(root: Path) -> None:
    payloads = root / "payloads"
    payloads.mkdir(parents=True, exist_ok=True)
    write_array(payloads / "v1.irtensor", np.array([1.0, 2.0], dtype=np.float32))
    write_array(payloads / "v2.irtensor", np.array([2.0, 4.0], dtype=np.float32))
    write_array(payloads / "v3.irtensor", np.array([4.0, 8.0], dtype=np.float32))
    write_array(payloads / "v4.irtensor", np.array([8.0, 16.0], dtype=np.float32))
    graph = Graph()
    graph.values = [
        TensorValueRecord(
            id=1,
            shape=(2,),
            stride=(1,),
            dtype="float32",
            capture=CaptureInfo(mode="full", payload="payloads/v1.irtensor"),
        ),
        TensorValueRecord(
            id=2,
            shape=(2,),
            stride=(1,),
            dtype="float32",
            producer=10,
            capture=CaptureInfo(mode="full", payload="payloads/v2.irtensor"),
        ),
        TensorValueRecord(
            id=3,
            shape=(2,),
            stride=(1,),
            dtype="float32",
            producer=20,
            capture=CaptureInfo(mode="full", payload="payloads/v3.irtensor"),
        ),
        TensorValueRecord(
            id=4,
            shape=(2,),
            stride=(1,),
            dtype="float32",
            producer=30,
            capture=CaptureInfo(mode="full", payload="payloads/v4.irtensor"),
        ),
    ]
    graph.operators = [
        OperatorRecord(
            id=10,
            execution_index=0,
            op="double",
            result=TensorRef(2),
            positional_args=(TensorRef(1),),
            module_stack=(100,),
        ),
        OperatorRecord(
            id=20,
            execution_index=1,
            op="double",
            result=TensorRef(3),
            positional_args=(TensorRef(2),),
            module_stack=(100,),
        ),
        OperatorRecord(
            id=30,
            execution_index=2,
            op="cast",
            result=TensorRef(4),
            positional_args=(TensorRef(3),),
            module_stack=(100,),
        ),
    ]
    graph.reindex()
    package = TracePackage(
        manifest=Manifest(),
        graph=graph,
        modules=[ModuleRecord(id=100, path="model")],
        regions=[
            RegionRecord(
                id=1,
                name="first_step",
                node_ids=(10,),
                inputs=(1,),
                outputs=(2,),
            ),
            RegionRecord(
                id=2,
                name="second_step",
                node_ids=(20,),
                inputs=(2,),
                outputs=(3,),
            ),
            RegionRecord(
                id=3,
                name="third_step",
                node_ids=(30,),
                inputs=(3,),
                outputs=(4,),
            ),
        ],
        root=root,
    )
    package.save(root)


def _write_minimal_testcase(case_dir: Path, name: str) -> None:
    (case_dir / "inputs").mkdir(parents=True, exist_ok=True)
    (case_dir / "reference").mkdir(parents=True, exist_ok=True)
    cache_path = case_dir / "inputs" / "cache.irtensor"
    out_path = case_dir / "reference" / "cache_out.irtensor"
    write_array(cache_path, np.array([0.0, 1.0], dtype=np.float32))
    write_array(out_path, np.array([1.0, 2.0], dtype=np.float32))

    def meta(path: Path) -> dict[str, Any]:
        return codec.read(path).to_metadata()

    manifest = {
        "format": "inferref-testcase",
        "format_version": "0.2",
        "name": name,
        "origin": {"generator": "tests/agent/test_evaluation_mcp_parity.py"},
        "reproducible": True,
        "inputs": [
            {
                "name": "cache",
                "value_id": 1,
                "payload": "inputs/cache.irtensor",
                **meta(cache_path),
            }
        ],
        "outputs": [
            {
                "name": "cache_out",
                "value_id": 2,
                "payload": "reference/cache_out.irtensor",
                **meta(out_path),
            }
        ],
        "nodes": [],
        "values": [
            {"id": 1, **meta(cache_path)},
            {"id": 2, **meta(out_path)},
        ],
        "requirements": {"dtypes": ["float32"], "max_rank": 1, "features": []},
    }
    (case_dir / "testcase.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def _write_scenario(root: Path, num_steps: int = 3) -> None:
    (root / "inputs").mkdir(parents=True, exist_ok=True)
    write_array(
        root / "inputs" / "init.irtensor",
        np.array([0.0, 1.0], dtype=np.float32),
    )
    steps = []
    for index in range(num_steps):
        case_rel = f"cases/step-{index}"
        case_dir = root / case_rel
        _write_minimal_testcase(case_dir, f"parity-step-{index}")
        write_array(
            case_dir / "reference" / "cache_out.irtensor",
            np.array([float(index + 1), float(index + 2)], dtype=np.float32),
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
    manifest = {
        "format": "inferref-scenario",
        "format_version": "0.1",
        "id": "parity-scenario",
        "inputs": {"init": {"kind": "tensor"}},
        "state": {"kv": {"kind": "tensor", "init": "scenario.inputs.init"}},
        "steps": steps,
    }
    (root / "scenario.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def _write_benchmark_fixture(
    base: Path,
    *,
    with_scenario: bool = False,
    max_engine_runs: int = 5,
    required_tools: list[str] | None = None,
) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    _write_alignment_trace(base / "trace")
    if with_scenario:
        _write_scenario(base / "scenario")
    (base / "TASK.md").write_text("Repair engine.py.\n", encoding="utf-8")
    (base / "engine.py").write_text(BASELINE_ENGINE, encoding="utf-8")
    adapter = {
        "format": "inferref-engine-adapter",
        "format_version": "0.2",
        "name": "parity-engine",
        "target_device": "cpu",
        "capabilities": {
            "device_types": ["cpu"],
            "dtypes": ["float32"],
            "max_rank": 4,
        },
        "command": [
            "{python}",
            "{adapter_dir}/engine.py",
            "{testcase}",
            "{output}",
        ],
    }
    (base / "adapter.json").write_text(
        json.dumps(adapter, indent=2) + "\n", encoding="utf-8"
    )
    templates = ["engine.py", "TASK.md", "adapter.json", "trace"]
    alignment: dict[str, Any] = {
        "trace": "trace",
        "adapter": "adapter.json",
        "session_name": "parity",
    }
    if with_scenario:
        templates.append("scenario")
        alignment["scenario"] = "scenario"
    manifest = {
        "format": "inferref-agent-evaluation",
        "format_version": "0.3",
        "kind": "rope",
        "id": "parity-hierarchical",
        "title": "Parity hierarchical evaluation benchmark",
        "task": "TASK.md",
        "workspace_template": templates,
        "candidate": {
            "editable_paths": ["engine.py"],
            "required_tools": required_tools or list(EVALUATION_TOOLS),
            "max_engine_runs": max_engine_runs,
            "max_wall_seconds": 300,
        },
        "alignment": alignment,
        "cases": {
            "visible": {"id": "visible", "seed": 1, "shape": [1, 2, 4, 8]},
            "holdouts": [
                {"id": "holdout-dim4", "seed": 2, "shape": [1, 2, 3, 4]}
            ],
        },
        "drivers": {
            "codex": {"model": "gpt-5.6-sol"},
            "claude": {"model": "opus"},
        },
        "success": {
            "required_agent_passes": 1,
            "visible_status": "pass",
            "all_holdouts_pass": True,
            "protected_paths_unchanged": True,
        },
    }
    path = base / "benchmark.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def _hierarchical_session(
    tmp_path: Path,
    *,
    diagnostic_mode: str = "full",
    with_scenario: bool = False,
    max_engine_runs: int = 5,
) -> tuple[EvaluationBenchmark, Path, EvaluationSession, Path]:
    benchmark = EvaluationBenchmark.load(
        _write_benchmark_fixture(
            tmp_path / "benchmark",
            with_scenario=with_scenario,
            max_engine_runs=max_engine_runs,
        )
    )
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    audit_path = tmp_path / "audit.jsonl"
    session = EvaluationSession(
        benchmark,
        workspace,
        tmp_path / "session",
        audit_path,
        diagnostic_mode=diagnostic_mode,
    )
    return benchmark, workspace, session, audit_path


def _host_path_variants(
    benchmark: EvaluationBenchmark,
    workspace: Path,
    session: EvaluationSession,
) -> list[str]:
    paths = [
        workspace,
        session.root,
        benchmark.directory,
        benchmark.source,
        session.root / "alignment-session",
    ]
    if benchmark.alignment is not None:
        paths.extend(
            [
                workspace / benchmark.alignment.trace,
                workspace / benchmark.alignment.adapter,
            ]
        )
        if benchmark.alignment.scenario:
            paths.append(workspace / benchmark.alignment.scenario)
    variants: list[str] = []
    for path in paths:
        variants.append(str(path))
        variants.append(path.as_posix())
        variants.append(json.dumps(str(path))[1:-1])
    return sorted(set(variants))


def _assert_no_host_paths(
    payload: Any,
    benchmark: EvaluationBenchmark,
    workspace: Path,
    session: EvaluationSession,
) -> None:
    text = json.dumps(payload)
    for host_path in _host_path_variants(benchmark, workspace, session):
        assert host_path not in text, host_path


_FORBIDDEN_PAYLOAD_KEYS = {
    "values",
    "reference_values",
    "reference_payload",
    "raw_values",
    "raw_reference",
    "tensor_values",
    "tensor_payload",
    "payload_data",
    "inputs_data",
}

_METADATA_NUMERIC_KEYS = _ALIGNMENT_METADATA_NUMERIC_KEYS


def _assert_no_reference_payloads(
    payload: Any, *, key: str | None = None
) -> None:
    if isinstance(payload, Mapping):
        for item_key, value in payload.items():
            assert str(item_key) not in _FORBIDDEN_PAYLOAD_KEYS, item_key
            _assert_no_reference_payloads(value, key=str(item_key))
        return
    if isinstance(payload, list):
        if (
            payload
            and all(
                isinstance(item, (int, float)) and not isinstance(item, bool)
                for item in payload
            )
            and not (
                key in _METADATA_NUMERIC_KEYS
                and all(
                    isinstance(item, int) and not isinstance(item, bool)
                    for item in payload
                )
            )
        ):
            raise AssertionError("reference numeric payload leaked")
        for item in payload:
            _assert_no_reference_payloads(item)


def _write_sealed_audit(path: Path, records: list[dict[str, Any]]) -> None:
    encoded = b"".join(_audit_line(record) for record in records)
    footer = {
        "type": "session_footer",
        "record_count": len(records),
        "records_sha256": hashlib.sha256(encoded).hexdigest(),
    }
    path.write_bytes(encoded + _audit_line(footer))


def _record(
    index: int,
    tool: str,
    operation: str,
    *,
    engine_runs: int = 0,
    status: str = "ok",
    codes: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "tool_call",
        "timestamp": "2026-08-03T00:00:00+00:00",
        "tool": tool,
        "call_index": index,
        "engine_runs": engine_runs,
        "status": status,
        "operation": operation,
        "diagnostic_codes": codes or [],
    }


def test_evaluation_tool_set_and_manifest_compatibility(tmp_path: Path) -> None:
    assert REQUIRED_TOOLS == (
        "inferref_capabilities",
        "inferref_context",
        "inferref_run_engine",
    )
    assert len(ALIGNMENT_TOOLS) == 9
    assert len(EVALUATION_TOOLS) == 12
    assert set(EVALUATION_TOOLS) == set(REQUIRED_TOOLS) | set(ALIGNMENT_TOOLS)

    for name in (
        "rope_sign",
        "nf4_block_scale_offset",
        "deep_layer_2d_narrow",
        "cpp_lut_q2_kernel",
    ):
        benchmark = EvaluationBenchmark.load(EXAMPLES / name / "benchmark.json")
        assert set(benchmark.required_tools) == set(REQUIRED_TOOLS)
        assert benchmark.alignment is None

    benchmark_path = _write_benchmark_fixture(tmp_path / "benchmark")
    benchmark = EvaluationBenchmark.load(benchmark_path)
    assert benchmark.alignment is not None
    assert benchmark.alignment.trace == "trace"
    assert benchmark.alignment.adapter == "adapter.json"
    assert benchmark.alignment.scenario is None
    assert benchmark.alignment.session_name == "parity"
    assert set(benchmark.required_tools) == set(EVALUATION_TOOLS)

    manifest = json.loads(benchmark_path.read_text(encoding="utf-8"))
    subset = json.loads(json.dumps(manifest))
    subset["candidate"]["required_tools"] = [
        *REQUIRED_TOOLS,
        "inferref_alignment_init",
        "inferref_verify_patch",
    ]
    subset_path = benchmark_path.parent / "subset.json"
    subset_path.write_text(json.dumps(subset), encoding="utf-8")
    assert EvaluationBenchmark.load(subset_path).required_tools == tuple(
        subset["candidate"]["required_tools"]
    )

    invalid_required = [
        [*REQUIRED_TOOLS, "inferref_unknown_tool"],
        ["inferref_capabilities", "inferref_context"],
        ["inferref_alignment_init", "inferref_alignment_run"],
    ]
    for index, required_tools in enumerate(invalid_required):
        candidate = json.loads(json.dumps(manifest))
        candidate["candidate"]["required_tools"] = required_tools
        path = benchmark_path.parent / f"bad-required-{index}.json"
        path.write_text(json.dumps(candidate), encoding="utf-8")
        with pytest.raises(AgentProtocolError):
            EvaluationBenchmark.load(path)

    invalid_alignment = [
        {"trace": "missing-trace", "adapter": "adapter.json"},
        {"trace": "trace", "adapter": "engine.py/sub"},
        {"trace": "trace", "adapter": "adapter.json", "unknown": "x"},
        {"trace": "trace", "adapter": "adapter.json", "scenario": "missing"},
        {"trace": "trace", "adapter": "adapter.json", "session_name": "bad/name"},
    ]
    for index, alignment in enumerate(invalid_alignment):
        candidate = json.loads(json.dumps(manifest))
        candidate["alignment"] = alignment
        path = benchmark_path.parent / f"bad-alignment-{index}.json"
        path.write_text(json.dumps(candidate), encoding="utf-8")
        with pytest.raises(AgentProtocolError):
            EvaluationBenchmark.load(path)


def test_prepare_workspace_copies_alignment_directories_and_protects_them(
    tmp_path: Path,
) -> None:
    benchmark = EvaluationBenchmark.load(
        _write_benchmark_fixture(tmp_path / "benchmark", with_scenario=True)
    )
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    assert (workspace / "trace" / "manifest.json").is_file()
    assert (workspace / "scenario" / "scenario.json").is_file()
    hashes = workspace_hashes(workspace)
    assert hashes["trace"].kind == "directory"
    assert hashes["scenario"].kind == "directory"
    assert hashes["trace/manifest.json"].kind == "file"
    assert hashes["scenario/cases/step-0/testcase.json"].kind == "file"

    trace_file = workspace / "trace" / "manifest.json"
    trace_file.write_text(
        trace_file.read_text(encoding="utf-8") + "\n", encoding="utf-8"
    )
    changed = workspace_hashes(workspace)
    assert changed["trace/manifest.json"] != hashes["trace/manifest.json"]

    host_paths = _protected_host_paths(benchmark)
    assert "benchmark/alignment/adapter" in host_paths
    assert "benchmark/alignment/trace/manifest.json" in host_paths
    assert "benchmark/alignment/scenario/scenario.json" in host_paths


def test_single_testcase_benchmark_alignment_errors_and_audit(
    tmp_path: Path,
) -> None:
    benchmark = EvaluationBenchmark.load(EXAMPLES / "rope_sign" / "benchmark.json")
    workspace = prepare_workspace(benchmark, tmp_path / "workspace")
    audit_path = tmp_path / "audit.jsonl"
    session = EvaluationSession(benchmark, workspace, tmp_path / "session", audit_path)
    responses: list[dict[str, Any]] = []

    async def exercise() -> None:
        async with Client(create_evaluation_server(session)) as client:
            listed = await client.list_tools()
            assert {tool.name for tool in listed.tools} == set(EVALUATION_TOOLS)
            capabilities = (
                await client.call_tool("inferref_capabilities", {})
            ).structured_content
            responses.append(capabilities)
            evaluation = capabilities["data"]["evaluation"]
            assert capabilities["data"]["mcp_tools"] == list(EVALUATION_TOOLS)
            assert evaluation["alignment_available"] is False
            assert evaluation["alignment_uris"] is None
            assert (
                await client.call_tool("inferref_context", {"path": VISIBLE_URI})
            ).structured_content["status"] == "ok"
            init = (
                await client.call_tool(
                    "inferref_alignment_init",
                    {
                        "trace": ALIGNMENT_TRACE_URI,
                        "adapter": ALIGNMENT_ADAPTER_URI,
                    },
                )
            ).structured_content
            responses.append(init)
            assert init["status"] == "error"
            assert init["diagnostics"][0]["code"] == "alignment_unavailable"
            calls = [
                ("inferref_alignment_plan", {}),
                (
                    "inferref_alignment_run",
                    {
                        "session": ALIGNMENT_SESSION_URI,
                        "adapter": ALIGNMENT_ADAPTER_URI,
                    },
                ),
                ("inferref_alignment_status", {"session": ALIGNMENT_SESSION_URI}),
                ("inferref_alignment_summary", {"session": ALIGNMENT_SESSION_URI}),
                ("inferref_alignment_narrow", {"session": ALIGNMENT_SESSION_URI}),
                (
                    "inferref_alignment_note",
                    {
                        "session": ALIGNMENT_SESSION_URI,
                        "boundary": "region:1",
                        "category": "missing-observation",
                        "text": "no alignment trace",
                    },
                ),
                ("inferref_alignment_report", {"session": ALIGNMENT_SESSION_URI}),
                ("inferref_verify_patch", {"session": ALIGNMENT_SESSION_URI}),
            ]
            for tool, arguments in calls:
                payload = (await client.call_tool(tool, arguments)).structured_content
                responses.append(payload)
                assert payload["status"] == "error", tool
                assert payload["diagnostics"][0]["code"] == "required_tool_sequence"

    asyncio.run(exercise())
    session.finalize_audit()
    audit = load_audit(audit_path)
    assert audit.valid, audit.error
    assert session.engine_runs == 0
    assert all(record["engine_runs"] == 0 for record in audit.records)
    _assert_no_host_paths(responses, benchmark, workspace, session)
    _assert_no_reference_payloads(responses)

    # alignment_init before capabilities must be rejected in sequence.
    probe_audit = tmp_path / "probe-audit.jsonl"
    probe = EvaluationSession(
        benchmark, workspace, tmp_path / "probe-session", probe_audit
    )

    async def early_init() -> None:
        async with Client(create_evaluation_server(probe)) as client:
            payload = (
                await client.call_tool(
                    "inferref_alignment_init",
                    {
                        "trace": ALIGNMENT_TRACE_URI,
                        "adapter": ALIGNMENT_ADAPTER_URI,
                    },
                )
            ).structured_content
            assert payload["status"] == "error"
            assert payload["diagnostics"][0]["code"] == "required_tool_sequence"

    asyncio.run(early_init())
    probe.finalize_audit()
    assert load_audit(probe_audit).valid


@pytest.mark.parametrize("diagnostic_mode", ["full", "status_only"])
def test_hierarchical_evaluation_alignment_and_verify_flow(
    tmp_path: Path, diagnostic_mode: str
) -> None:
    benchmark, workspace, session, audit_path = _hierarchical_session(
        tmp_path, diagnostic_mode=diagnostic_mode
    )
    responses: list[dict[str, Any]] = []

    async def exercise() -> None:
        async with Client(create_evaluation_server(session)) as client:
            capabilities = (
                await client.call_tool("inferref_capabilities", {})
            ).structured_content
            responses.append(capabilities)
            evaluation = capabilities["data"]["evaluation"]
            assert evaluation["alignment_available"] is True
            assert evaluation["alignment_uris"] == {
                "trace": ALIGNMENT_TRACE_URI,
                "adapter": ALIGNMENT_ADAPTER_URI,
                "session": ALIGNMENT_SESSION_URI,
            }
            assert capabilities["data"]["mcp_tools"] == list(EVALUATION_TOOLS)

            context = (
                await client.call_tool("inferref_context", {"path": VISIBLE_URI})
            ).structured_content
            responses.append(context)
            assert context["status"] == "ok"

            early = (
                await client.call_tool(
                    "inferref_alignment_run",
                    {
                        "session": ALIGNMENT_SESSION_URI,
                        "adapter": ALIGNMENT_ADAPTER_URI,
                    },
                )
            ).structured_content
            responses.append(early)
            assert early["diagnostics"][0]["code"] == "required_tool_sequence"
            assert session.engine_runs == 0

            init = (
                await client.call_tool(
                    "inferref_alignment_init",
                    {
                        "trace": ALIGNMENT_TRACE_URI,
                        "adapter": ALIGNMENT_ADAPTER_URI,
                    },
                )
            ).structured_content
            responses.append(init)
            assert init["status"] == "pass"
            assert init["data"]["session_id"] == "al-parity"

            verify_early = (
                await client.call_tool(
                    "inferref_verify_patch", {"session": ALIGNMENT_SESSION_URI}
                )
            ).structured_content
            responses.append(verify_early)
            assert verify_early["diagnostics"][0]["code"] == "required_tool_sequence"

            wrong_uri = (
                await client.call_tool(
                    "inferref_alignment_status",
                    {"session": str(workspace / "alignment-session")},
                )
            ).structured_content
            responses.append(wrong_uri)
            assert wrong_uri["status"] == "error"
            assert wrong_uri["diagnostics"][0]["code"] == "path_not_allowed"

            bad_report = (
                await client.call_tool(
                    "inferref_alignment_report",
                    {
                        "session": ALIGNMENT_SESSION_URI,
                        "output": str(tmp_path / "outside.md"),
                    },
                )
            ).structured_content
            responses.append(bad_report)
            assert bad_report["diagnostics"][0]["code"] == "path_not_allowed"

            external = (
                await client.call_tool(
                    "inferref_alignment_run",
                    {
                        "session": ALIGNMENT_SESSION_URI,
                        "adapter": ALIGNMENT_ADAPTER_URI,
                        "external_testcase": "eval://external",
                    },
                )
            ).structured_content
            responses.append(external)
            assert external["diagnostics"][0]["code"] == "path_not_allowed"
            assert session.engine_runs == 0

            too_many = (
                await client.call_tool(
                    "inferref_alignment_run",
                    {
                        "session": ALIGNMENT_SESSION_URI,
                        "adapter": ALIGNMENT_ADAPTER_URI,
                        "limit": 2,
                    },
                )
            ).structured_content
            responses.append(too_many)
            assert too_many["status"] == "error"
            assert too_many["diagnostics"][0]["code"] == "invalid_request"
            assert session.engine_runs == 0

            plan = (
                await client.call_tool("inferref_alignment_plan", {})
            ).structured_content
            responses.append(plan)
            assert plan["status"] == "ok"
            assert plan["data"]["recommended_boundary"]

            run = (
                await client.call_tool(
                    "inferref_alignment_run",
                    {
                        "session": ALIGNMENT_SESSION_URI,
                        "adapter": ALIGNMENT_ADAPTER_URI,
                    },
                )
            ).structured_content
            responses.append(run)
            assert run["status"] == "fail"
            assert run["data"]["results"][0]["status"] == "fail"
            assert session.engine_runs == 1
            boundary = run["data"]["results"][0]["boundary"]

            narrow = (
                await client.call_tool(
                    "inferref_alignment_narrow",
                    {"session": ALIGNMENT_SESSION_URI},
                )
            ).structured_content
            responses.append(narrow)
            assert narrow["status"] == "ok"
            assert (
                narrow["data"]["narrowing"]["smallest_confirmed_failure"]
                == boundary
            )

            status = (
                await client.call_tool(
                    "inferref_alignment_status",
                    {"session": ALIGNMENT_SESSION_URI},
                )
            ).structured_content
            responses.append(status)
            assert status["status"] == "ok"
            assert status["data"]["counts"]["failing"] == 1

            summary = (
                await client.call_tool(
                    "inferref_alignment_summary",
                    {"session": ALIGNMENT_SESSION_URI},
                )
            ).structured_content
            responses.append(summary)
            assert summary["status"] == "ok"

            report = (
                await client.call_tool(
                    "inferref_alignment_report",
                    {"session": ALIGNMENT_SESSION_URI},
                )
            ).structured_content
            responses.append(report)
            assert report["status"] == "ok"
            report_dir = session.root / "alignment-session" / "reports"
            assert (report_dir / "alignment-report.md").is_file()
            assert (report_dir / "alignment-report.json").is_file()

            note = (
                await client.call_tool(
                    "inferref_alignment_note",
                    {
                        "session": ALIGNMENT_SESSION_URI,
                        "boundary": boundary,
                        "category": "missing-observation",
                        "text": "baseline engine offsets reference output",
                    },
                )
            ).structured_content
            responses.append(note)
            assert note["status"] == "pass"

            engine = workspace / "engine.py"
            engine.write_text(FIXED_ENGINE, encoding="utf-8")
            verify = (
                await client.call_tool(
                    "inferref_verify_patch",
                    {"session": ALIGNMENT_SESSION_URI},
                )
            ).structured_content
            responses.append(verify)
            assert verify["status"] == "pass"
            assert verify["data"]["current_status"] == "pass"
            assert verify["data"]["boundary"] == boundary
            assert session.engine_runs == 2

    asyncio.run(exercise())
    session.finalize_audit()
    audit = load_audit(audit_path)
    assert audit.valid, audit.error
    assert session.engine_runs == 2
    assert audit.records[-1]["tool"] == "inferref_verify_patch"
    assert audit.records[-1]["engine_runs"] == 2
    _assert_no_host_paths(responses, benchmark, workspace, session)
    _assert_no_reference_payloads(responses)

    if diagnostic_mode == "status_only":
        by_operation = {
            payload["operation"]: payload for payload in responses if "operation" in payload
        }
        assert by_operation["alignment_run"]["data"]["results"] == [
            {"boundary": by_operation["alignment_run"]["data"]["results"][0]["boundary"], "status": "fail"}
        ]
        assert set(by_operation["alignment_status"]["data"]) <= {
            "session_id",
            "status",
            "counts",
            "active_failure",
            "smallest_confirmed_failure",
            "classification",
        }
        assert set(by_operation["alignment_report"]["data"]) <= {
            "session_id",
            "status",
            "counts",
            "smallest_confirmed_failure",
            "classification",
        }
        for payload in responses:
            for diagnostic in payload.get("diagnostics", []):
                if diagnostic.get("code") != "evaluation_error":
                    assert diagnostic["message"] in {
                        "diagnostic details suppressed by status_only mode",
                    }


def test_alignment_and_verify_budget_exhaustion(tmp_path: Path) -> None:
    benchmark, workspace, session, audit_path = _hierarchical_session(
        tmp_path, max_engine_runs=2
    )
    responses: list[dict[str, Any]] = []

    async def exercise() -> None:
        async with Client(create_evaluation_server(session)) as client:
            await client.call_tool("inferref_capabilities", {})
            await client.call_tool("inferref_context", {"path": VISIBLE_URI})
            init = (
                await client.call_tool(
                    "inferref_alignment_init",
                    {
                        "trace": ALIGNMENT_TRACE_URI,
                        "adapter": ALIGNMENT_ADAPTER_URI,
                    },
                )
            ).structured_content
            assert init["status"] == "pass"
            run = (
                await client.call_tool(
                    "inferref_alignment_run",
                    {
                        "session": ALIGNMENT_SESSION_URI,
                        "adapter": ALIGNMENT_ADAPTER_URI,
                    },
                )
            ).structured_content
            assert run["status"] == "fail"
            assert session.engine_runs == 1
            (workspace / "engine.py").write_text(FIXED_ENGINE, encoding="utf-8")
            verify = (
                await client.call_tool(
                    "inferref_verify_patch", {"session": ALIGNMENT_SESSION_URI}
                )
            ).structured_content
            responses.append(verify)
            assert verify["status"] == "pass"
            assert session.engine_runs == 2
            exhausted_run = (
                await client.call_tool(
                    "inferref_alignment_run",
                    {
                        "session": ALIGNMENT_SESSION_URI,
                        "adapter": ALIGNMENT_ADAPTER_URI,
                    },
                )
            ).structured_content
            responses.append(exhausted_run)
            assert exhausted_run["status"] == "error"
            assert exhausted_run["diagnostics"][0]["code"] == "budget_exhausted"
            assert session.engine_runs == 2
            exhausted_verify = (
                await client.call_tool(
                    "inferref_verify_patch", {"session": ALIGNMENT_SESSION_URI}
                )
            ).structured_content
            responses.append(exhausted_verify)
            assert exhausted_verify["status"] == "error"
            assert exhausted_verify["diagnostics"][0]["code"] == "budget_exhausted"
            assert session.engine_runs == 2

    asyncio.run(exercise())
    session.finalize_audit()
    audit = load_audit(audit_path)
    assert audit.valid, audit.error
    assert [record["diagnostic_codes"] for record in audit.records[-2:]] == [
        ["budget_exhausted"],
        ["budget_exhausted"],
    ]
    _assert_no_host_paths(responses, benchmark, workspace, session)
    _assert_no_reference_payloads(responses)


def test_scenario_uri_is_supported_in_alignment_session(tmp_path: Path) -> None:
    benchmark, workspace, session, audit_path = _hierarchical_session(
        tmp_path, with_scenario=True, max_engine_runs=4
    )
    responses: list[dict[str, Any]] = []

    async def exercise() -> None:
        async with Client(create_evaluation_server(session)) as client:
            capabilities = (
                await client.call_tool("inferref_capabilities", {})
            ).structured_content
            responses.append(capabilities)
            assert capabilities["data"]["evaluation"]["alignment_uris"][
                "scenario"
            ] == ALIGNMENT_SCENARIO_URI
            await client.call_tool("inferref_context", {"path": VISIBLE_URI})
            init = (
                await client.call_tool(
                    "inferref_alignment_init",
                    {
                        "trace": ALIGNMENT_TRACE_URI,
                        "adapter": ALIGNMENT_ADAPTER_URI,
                        "scenario": ALIGNMENT_SCENARIO_URI,
                    },
                )
            ).structured_content
            responses.append(init)
            assert init["status"] == "pass"
            assert init["data"]["session_version"] == "0.2"
            plan = (
                await client.call_tool("inferref_alignment_plan", {})
            ).structured_content
            responses.append(plan)
            assert plan["status"] == "ok"
            assert plan["data"]["two_d"]["phase"] == "temporal"
            run = (
                await client.call_tool(
                    "inferref_alignment_run",
                    {
                        "session": ALIGNMENT_SESSION_URI,
                        "adapter": ALIGNMENT_ADAPTER_URI,
                    },
                )
            ).structured_content
            responses.append(run)
            assert run["status"] == "fail"
            narrow = (
                await client.call_tool(
                    "inferref_alignment_narrow",
                    {"session": ALIGNMENT_SESSION_URI},
                )
            ).structured_content
            responses.append(narrow)
            assert narrow["status"] == "ok"
            assert narrow["data"]["two_d"]["phase"] in {"temporal", "spatial"}
            (workspace / "engine.py").write_text(FIXED_ENGINE, encoding="utf-8")
            verify = (
                await client.call_tool(
                    "inferref_verify_patch", {"session": ALIGNMENT_SESSION_URI}
                )
            ).structured_content
            responses.append(verify)
            assert verify["status"] == "pass"

    asyncio.run(exercise())
    session.finalize_audit()
    assert load_audit(audit_path).valid
    _assert_no_host_paths(responses, benchmark, workspace, session)
    _assert_no_reference_payloads(responses)


def test_alignment_audit_state_machine_rejects_invalid_records(
    tmp_path: Path,
) -> None:
    capabilities = _record(1, "inferref_capabilities", "capabilities")
    init = _record(
        2, "inferref_alignment_init", "alignment_init", status="pass"
    )
    invalid_cases = [
        [
            capabilities,
            _record(
                2,
                "inferref_alignment_run",
                "alignment_run",
                engine_runs=1,
                status="fail",
            ),
        ],
        [
            capabilities,
            init,
            _record(
                3,
                "inferref_verify_patch",
                "verify_patch",
                engine_runs=1,
                status="pass",
            ),
        ],
        [
            capabilities,
            _record(
                2,
                "inferref_alignment_init",
                "alignment_init",
                status="error",
                codes=["invalid_request"],
            ),
        ],
        [
            capabilities,
            init,
            _record(
                3,
                "inferref_alignment_run",
                "alignment_run",
                status="error",
                codes=["not_a_known_code"],
            ),
        ],
        [
            capabilities,
            init,
            _record(
                3,
                "inferref_verify_patch",
                "verify_patch",
                status="error",
                codes=["invalid_request"],
            ),
        ],
    ]
    for index, records in enumerate(invalid_cases):
        path = tmp_path / f"invalid-{index}.jsonl"
        _write_sealed_audit(path, records)
        audit = load_audit(path)
        assert not audit.valid, index
        assert audit.error

    valid_records = [
        capabilities,
        init,
        _record(
            3,
            "inferref_alignment_run",
            "alignment_run",
            status="error",
            codes=["invalid_request"],
        ),
        _record(4, "inferref_alignment_plan", "alignment_plan"),
        _record(
            5,
            "inferref_alignment_run",
            "alignment_run",
            engine_runs=1,
            status="fail",
        ),
        _record(
            6,
            "inferref_verify_patch",
            "verify_patch",
            engine_runs=2,
            status="pass",
        ),
    ]
    path = tmp_path / "valid.jsonl"
    _write_sealed_audit(path, valid_records)
    audit = load_audit(path)
    assert audit.valid, audit.error


def test_alignment_scrubber_redacts_flat_and_nested_numeric_payloads(
    tmp_path: Path,
) -> None:
    _, _, session, _ = _hierarchical_session(tmp_path)
    response = AgentResponse(
        operation="alignment_plan",
        status="ok",
        data={
            "shape": [1, 2, 4, 8],
            "stride": [64, 32, 8, 1],
            "node_ids": [10, 20],
            "inputs": [1, 2],
            "outputs": [3],
            "counts": {"failing": 1},
            "samples": [1.5, 2.5, 3.5],
            "nested": [[1.0, 2.0], [3.0, 4.0]],
            "deep": [[[1.0, 2.0], [3.0, 4.0]]],
            "mixed": [1.0, [2.0, 3.0]],
            "values": [9.0, 8.0],
            "payload": {"nested": [7.0, 6.0]},
        },
    )

    scrubbed = sanitize_alignment_response(response, session)

    assert scrubbed.data["shape"] == [1, 2, 4, 8]
    assert scrubbed.data["stride"] == [64, 32, 8, 1]
    assert scrubbed.data["node_ids"] == [10, 20]
    assert scrubbed.data["inputs"] == [1, 2]
    assert scrubbed.data["outputs"] == [3]
    assert scrubbed.data["counts"] == {"failing": 1}
    assert scrubbed.data["samples"] == {
        "redacted": "numeric_payload",
        "length": 3,
    }
    assert scrubbed.data["nested"] == {
        "redacted": "numeric_payload",
        "length": 2,
    }
    assert scrubbed.data["deep"] == {
        "redacted": "numeric_payload",
        "length": 1,
    }
    assert scrubbed.data["mixed"] == {
        "redacted": "numeric_payload",
        "length": 2,
    }
    assert "values" not in scrubbed.data
    assert "payload" not in scrubbed.data
    _assert_no_reference_payloads(scrubbed.data)
    rendered = json.dumps(scrubbed.data)
    for leaked in ("1.5", "2.5", "3.5", "9.0", "7.0"):
        assert leaked not in rendered
