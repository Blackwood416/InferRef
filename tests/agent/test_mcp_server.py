"""The optional MCP transport exposes the same structured Agent contract."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

mcp = pytest.importorskip("mcp")

from mcp import Client

import inferref.agent.mcp_server as mcp_server_module
from inferref.agent.mcp_server import create_server
from inferref.agent.protocol import AgentResponse
from inferref.ir.version import INFERREF_VERSION


def test_mcp_capabilities_roundtrip_in_memory() -> None:
    async def exercise() -> None:
        async with Client(create_server()) as client:
            result = await client.call_tool("inferref_capabilities", {})
            payload = result.structured_content
            assert payload["operation"] == "capabilities"
            assert payload["status"] == "ok"
            assert payload["data"]["inferref_version"] == INFERREF_VERSION

    asyncio.run(exercise())


def test_mcp_rejects_paths_outside_host_roots(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()

    async def exercise() -> None:
        async with Client(
            create_server(read_roots=[allowed], write_roots=[allowed])
        ) as client:
            result = await client.call_tool("inferref_context", {"path": str(outside)})
            payload = result.structured_content
            assert payload["status"] == "error"
            assert payload["diagnostics"][0]["code"] == "path_not_allowed"

            extraction = await client.call_tool(
                "inferref_extract_testcase",
                {
                    "trace": str(allowed / "trace"),
                    "output": str(outside / "testcase"),
                    "op_id": 1,
                },
            )
            extraction_payload = extraction.structured_content
            assert extraction_payload["status"] == "error"
            assert extraction_payload["diagnostics"][0]["code"] == "path_not_allowed"

    asyncio.run(exercise())


def test_mcp_extract_forwards_executable_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed = tmp_path / "allowed"
    trace = allowed / "trace"
    allowed.mkdir()
    trace.mkdir()
    observed: dict[str, object] = {}

    def fake_extract(trace_path: Path, output_path: Path, **kwargs: object) -> AgentResponse:
        observed.update(kwargs)
        return AgentResponse(
            operation="extract_testcase",
            status="pass",
            data={"trace": str(trace_path), "output": str(output_path)},
        )

    monkeypatch.setattr(mcp_server_module, "extract_testcase", fake_extract)

    async def exercise() -> None:
        async with Client(
            create_server(read_roots=[allowed], write_roots=[allowed])
        ) as client:
            result = await client.call_tool(
                "inferref_extract_testcase",
                {
                    "trace": str(trace),
                    "output": str(allowed / "testcase"),
                    "op_id": 1,
                    "contracts": ["rope/rotate-half/v1"],
                },
            )
            assert result.structured_content["status"] == "pass"

    asyncio.run(exercise())
    assert observed["contracts"] == ["rope/rotate-half/v1"]


def test_mcp_run_scenario_enforces_paths_and_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()

    scenario = allowed / "scenarios" / "kv-chain"
    scenario.parent.mkdir(parents=True)
    import shutil
    from pathlib import Path

    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "scenarios"
        / "kv-chain"
    )
    shutil.copytree(fixture, scenario)
    adapter = allowed / "adapter.json"
    engine = fixture.parent.parent / "adapters" / "copy_engine.py"
    adapter.write_text(
        json.dumps(
            {
                "format": "inferref-engine-adapter",
                "format_version": "0.2",
                "name": "kv-copy",
                "target_device": "cpu",
                "capabilities": {
                    "device_types": ["cpu"],
                    "dtypes": ["float32"],
                    "max_rank": 8,
                    "features": ["multiple_outputs"],
                },
                "command": ["{python}", str(engine), "{testcase}", "{output}"],
            }
        ),
        encoding="utf-8",
    )

    async def exercise() -> None:
        async with Client(
            create_server(read_roots=[allowed], write_roots=[allowed])
        ) as client:
            blocked = await client.call_tool(
                "inferref_run_scenario",
                {
                    "scenario": str(outside / "scenario"),
                    "adapter": str(adapter),
                    "runs_root": str(allowed / "runs"),
                },
            )
            payload = blocked.structured_content
            assert payload["status"] == "error"
            assert payload["diagnostics"][0]["code"] == "path_not_allowed"

            result = await client.call_tool(
                "inferref_run_scenario",
                {
                    "scenario": str(scenario),
                    "adapter": str(adapter),
                    "runs_root": str(allowed / "runs"),
                    "state_mode": "engine",
                    "compare_state": True,
                },
            )
            payload = result.structured_content
            assert payload["operation"] == "run_scenario"
            assert payload["status"] == "pass"
            assert payload["data"]["format"] == "inferref-scenario-run"
            assert payload["data"]["status"] == "pass"

    asyncio.run(exercise())


def test_mcp_server_tools_support_comparator(tmp_path: Path) -> None:
    import numpy as np

    from inferref.tensor import codec
    from inferref.testcase.requirements import derive_requirements

    tc_dir = tmp_path / "tc_mcp"
    tc_dir.mkdir(parents=True, exist_ok=True)
    in_path = codec.write_array(
        tc_dir / "inputs" / "x.irtensor", np.array([1.0, 2.0], dtype=np.float32)
    )
    ref_path = codec.write_array(
        tc_dir / "reference" / "y.irtensor", np.array([2.0, 4.0], dtype=np.float32)
    )
    in_meta = codec.read(in_path).to_metadata()
    ref_meta = codec.read(ref_path).to_metadata()
    manifest = {
        "format": "inferref-testcase",
        "format_version": "0.3",
        "name": "test_op",
        "origin": {"trace": "trace", "operator_id": 1},
        "reproducible": True,
        "inputs": [{"name": "x", "value_id": 1, "payload": "inputs/x.irtensor", **in_meta}],
        "outputs": [
            {"name": "y", "value_id": 2, "payload": "reference/y.irtensor", **ref_meta}
        ],
        "nodes": [
            {
                "id": 1,
                "operator": "aten::mul",
                "positional_args": [{"kind": "tensor", "value_id": 1}],
                "keyword_args": {},
                "result": {"kind": "tensor", "value_id": 2},
            }
        ],
        "values": [
            {"id": 1, "storage_id": 11, **in_meta},
            {"id": 2, "storage_id": 12, **ref_meta},
        ],
    }
    manifest["requirements"] = derive_requirements(manifest)
    (tc_dir / "testcase.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    engine_out = tmp_path / "engine_out_mcp"
    engine_out.mkdir(parents=True, exist_ok=True)
    codec.write_array(
        engine_out / "y.irtensor", np.array([2.0, 4.0], dtype=np.float32)
    )

    async def exercise() -> None:
        async with Client(
            create_server(read_roots=[tmp_path], write_roots=[tmp_path])
        ) as client:
            result = await client.call_tool(
                "inferref_compare_outputs",
                {
                    "testcase": str(tc_dir),
                    "engine_output": str(engine_out),
                    "comparator": "tensor/numeric/v1",
                    "atol": 0.001,
                },
            )
            payload = result.structured_content
            assert payload["operation"] == "compare_outputs"
            assert payload["status"] == "pass"
            assert "effective_comparison" in payload["data"]
            assert payload["data"]["effective_comparison"]["comparator"] == "tensor/numeric/v1"
            assert payload["data"]["effective_comparison"]["config"]["atol"] == 0.001

    asyncio.run(exercise())
