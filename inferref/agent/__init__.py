"""Framework-neutral Agent and engine-adapter API (SPEC §21, §42, Phase 7)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from inferref.agent.protocol import (
    AGENT_PROTOCOL_FORMAT,
    AGENT_PROTOCOL_VERSION,
    ENGINE_ADAPTER_FORMAT,
    ENGINE_ADAPTER_VERSION,
    AdapterCapabilities,
    AgentProtocolError,
    AgentResponse,
    EngineAdapter,
)
from inferref.agent.summary import (
    AGENT_SUMMARY_FORMAT,
    AGENT_SUMMARY_FORMAT_VERSION,
    build_agent_summary,
    summarize_report,
)

if TYPE_CHECKING:
    from inferref.agent.adapter import execute_adapter
    from inferref.agent.evaluation import EvaluationBenchmark, prepare_workspace
    from inferref.agent.service import (
        alignment_init,
        alignment_narrow,
        alignment_note,
        alignment_plan,
        alignment_report,
        alignment_run,
        alignment_status,
        alignment_summary,
        capabilities,
        compare_outputs,
        context,
        extract_testcase,
        run_engine,
        run_scenario,
        verify_patch,
    )

_SERVICE_OPERATIONS = frozenset(
    {
        "alignment_init",
        "alignment_narrow",
        "alignment_note",
        "alignment_plan",
        "alignment_report",
        "alignment_run",
        "alignment_status",
        "alignment_summary",
        "capabilities",
        "compare_outputs",
        "context",
        "extract_testcase",
        "run_engine",
        "run_scenario",
        "verify_patch",
    }
)
_EVALUATION_EXPORTS = frozenset({"EvaluationBenchmark", "prepare_workspace"})

__all__ = [
    "AGENT_PROTOCOL_FORMAT",
    "AGENT_PROTOCOL_VERSION",
    "AGENT_SUMMARY_FORMAT",
    "AGENT_SUMMARY_FORMAT_VERSION",
    "ENGINE_ADAPTER_FORMAT",
    "ENGINE_ADAPTER_VERSION",
    "AdapterCapabilities",
    "AgentProtocolError",
    "AgentResponse",
    "EngineAdapter",
    "EvaluationBenchmark",
    "alignment_init",
    "alignment_narrow",
    "alignment_note",
    "alignment_plan",
    "alignment_report",
    "alignment_run",
    "alignment_status",
    "alignment_summary",
    "build_agent_summary",
    "capabilities",
    "compare_outputs",
    "context",
    "execute_adapter",
    "extract_testcase",
    "prepare_workspace",
    "run_engine",
    "run_scenario",
    "summarize_report",
    "verify_patch",
]


def __getattr__(name: str) -> Any:
    """Lazily expose service, adapter, and evaluation symbols to avoid import cycles."""

    if name in _SERVICE_OPERATIONS:
        from inferref.agent import service

        return getattr(service, name)
    if name == "execute_adapter":
        from inferref.agent.adapter import execute_adapter

        return execute_adapter
    if name in _EVALUATION_EXPORTS:
        from inferref.agent import evaluation

        return getattr(evaluation, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
