"""Contract tests for MCP tool schemas, enum constraints, and comparison_config."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from inferref.agent.evaluation import EvaluationSession
from inferref.agent.evaluation_mcp import create_evaluation_server
from inferref.agent.mcp_server import create_server
from inferref.alignment.schema import FIXTURE_KINDS, NOTE_CATEGORIES
from inferref.scenario import STATE_MODES

mcp_client = pytest.importorskip("mcp.client")
Client = mcp_client.Client


def _allowed_values(prop_schema: dict[str, Any]) -> list[str] | None:
    if "enum" in prop_schema:
        return list(prop_schema["enum"])
    if "const" in prop_schema:
        return [prop_schema["const"]]
    for option in prop_schema.get("anyOf", []):
        if "enum" in option:
            return list(option["enum"])
        if "const" in option:
            return [option["const"]]
    return None


def _list_tools_sync(server: Any) -> list[Any]:
    async def _run() -> list[Any]:
        async with Client(server) as client:
            result = await client.list_tools()
            return list(result.tools)

    return asyncio.run(_run())


def _make_dummy_evaluation_session() -> Any:
    return SimpleNamespace(diagnostic_mode="full")


def test_mcp_server_description_and_all_15_tool_schemas() -> None:
    server = create_server()
    desc = (server.description or "").lower()
    assert "alignment orchestration" in desc
    assert "patch verification" in desc

    tools = _list_tools_sync(server)
    assert len(tools) == 15
    by_name = {tool.name: tool for tool in tools}

    for tool in tools:
        props = tool.input_schema.get("properties", {})
        for param_name, prop_schema in props.items():
            param_desc = prop_schema.get("description")
            assert isinstance(param_desc, str) and param_desc.strip(), (
                f"mcp_server tool {tool.name}.{param_name} missing description"
            )

    assert _allowed_values(
        by_name["inferref_run_scenario"].input_schema["properties"]["state_mode"]
    ) == list(STATE_MODES)
    assert _allowed_values(
        by_name["inferref_alignment_run"].input_schema["properties"]["fixture_kind"]
    ) == list(FIXTURE_KINDS)
    assert _allowed_values(
        by_name["inferref_alignment_note"].input_schema["properties"]["category"]
    ) == list(NOTE_CATEGORIES)
    assert _allowed_values(
        by_name["inferref_alignment_note"].input_schema["properties"]["milestone"]
    ) == ["first-correct-model"]

    assert "comparison_config" in by_name["inferref_alignment_run"].input_schema["properties"]


def test_evaluation_mcp_all_12_tool_schemas() -> None:
    session = _make_dummy_evaluation_session()
    server = create_evaluation_server(session)

    tools = _list_tools_sync(server)
    assert len(tools) == 12
    by_name = {tool.name: tool for tool in tools}

    for tool in tools:
        props = tool.input_schema.get("properties", {})
        for param_name, prop_schema in props.items():
            param_desc = prop_schema.get("description")
            assert isinstance(param_desc, str) and param_desc.strip(), (
                f"evaluation_mcp tool {tool.name}.{param_name} missing description"
            )

    assert _allowed_values(
        by_name["inferref_alignment_run"].input_schema["properties"]["fixture_kind"]
    ) == list(FIXTURE_KINDS)
    assert _allowed_values(
        by_name["inferref_alignment_note"].input_schema["properties"]["category"]
    ) == list(NOTE_CATEGORIES)
    assert _allowed_values(
        by_name["inferref_alignment_note"].input_schema["properties"]["milestone"]
    ) == ["first-correct-model"]

    assert "comparison_config" in by_name["inferref_alignment_run"].input_schema["properties"]


def test_alignment_run_plumbs_comparison_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inferref.agent import service

    captured: dict[str, Any] = {}

    class FakeRunner:
        def __init__(self, store: Any, pkg: Any, adapter: Any) -> None:
            pass

        def run(self, **kwargs: Any) -> list[Any]:
            captured.update(kwargs)
            return []

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    (session_dir / "alignment.json").write_text("{}", encoding="utf-8")
    adapter_file = tmp_path / "adapter.json"
    adapter_file.write_text("{}", encoding="utf-8")
    trace_dir = tmp_path / "trace"
    trace_dir.mkdir()

    class FakeStore:
        class _Snap:
            source = {"trace": {"path": str(trace_dir)}}
            target = {"adapter": {"normalized_sha256": "abc"}}
            scenario = None

            def to_dict(self) -> dict[str, Any]:
                return {"status": "aligning"}

        snapshot = _Snap()

        @classmethod
        def load(cls, path: Path) -> FakeStore:
            return cls()

    class FakeAdapter:
        def to_dict(self) -> dict[str, Any]:
            return {}

        @classmethod
        def load(cls, path: Path) -> FakeAdapter:
            return cls()

    monkeypatch.setattr("inferref.alignment.AlignmentRunner", FakeRunner)
    monkeypatch.setattr("inferref.alignment.AlignmentStore", FakeStore)
    monkeypatch.setattr("inferref.alignment.hashing.normalized_adapter_sha256", lambda _: "abc")
    monkeypatch.setattr(service.EngineAdapter, "load", FakeAdapter.load)
    monkeypatch.setattr(service.TracePackage, "load", lambda _: object())

    resp = service.alignment_run(
        session_dir,
        adapter_file,
        comparator="numeric/v1",
        comparison_config={"atol": 1e-2, "custom_key": "value"},
    )
    assert resp.status == "pass", resp.to_dict()
    assert captured["comparator_overrides"] == {
        "comparator": "numeric/v1",
        "comparison_config": {"atol": 1e-2, "custom_key": "value"},
    }

    # Verify EvaluationSession.alignment_run also exposes comparison_config
    import inspect

    eval_sig = inspect.signature(EvaluationSession.alignment_run)
    assert "comparison_config" in eval_sig.parameters
    assert eval_sig.parameters["comparison_config"].default is None
