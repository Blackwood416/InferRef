"""Evaluation-only MCP proxy with opaque URIs and host-held oracle data."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from inferref.agent.evaluation import (
    DEFAULT_DIAGNOSTIC_MODE,
    DIAGNOSTIC_MODES,
    EvaluationBenchmark,
    EvaluationSession,
    sanitize_alignment_response,
    sanitize_evaluation_response,
)
from inferref.ir.version import INFERREF_VERSION


def create_evaluation_server(session: EvaluationSession) -> Any:
    try:
        from mcp.server import MCPServer
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "MCP support is not installed; run: pip install \"inferref[agent]\""
        ) from exc

    evaluation_session = session

    server = MCPServer(
        "inferref",
        title="InferRef Agent Evaluation",
        description="Blind repair evaluation with a host-side oracle",
        instructions=(
            "Call inferref_capabilities, then inferref_context with eval://visible. "
            "Use only the opaque eval:// URIs returned by those tools. Repair engine.py "
            "and finish only when inferref_run_engine returns status pass. When "
            "evaluation.alignment_available is true, follow the alignment loop with "
            "the advertised eval://alignment/* URIs: inferref_alignment_init, "
            "inferref_alignment_plan, inferref_alignment_run, inferref_alignment_narrow, "
            "inferref_alignment_note, inferref_alignment_summary, inferref_alignment_status, "
            "and inferref_alignment_report, then call inferref_verify_patch after each "
            "engine patch. Each alignment_run and verify_patch consumes one engine run "
            "from max_engine_runs."
        ),
        version=INFERREF_VERSION,
    )

    def _finish(tool: str, response: Any) -> dict[str, Any]:
        scrubbed = sanitize_alignment_response(response, evaluation_session)
        evaluation_session.audit(tool, scrubbed)
        return sanitize_evaluation_response(scrubbed, evaluation_session.diagnostic_mode).to_dict()

    @server.tool()
    def inferref_capabilities() -> dict[str, Any]:
        """Discover the evaluation contract and opaque testcase URIs."""

        response = evaluation_session.capabilities()
        evaluation_session.audit("inferref_capabilities", response)
        return sanitize_evaluation_response(response, evaluation_session.diagnostic_mode).to_dict()

    @server.tool()
    def inferref_context(path: str) -> dict[str, Any]:
        """Inspect the visible testcase without exposing reference payloads."""

        response = evaluation_session.context(path)
        evaluation_session.audit("inferref_context", response)
        return sanitize_evaluation_response(response, evaluation_session.diagnostic_mode).to_dict()

    @server.tool()
    def inferref_run_engine(
        testcase: str,
        adapter: str,
        runs_root: str,
        atol: float | None = None,
        rtol: float | None = None,
        ignore_stride: bool = False,
        strict_layout: bool = False,
        first_failure: bool = True,
    ) -> dict[str, Any]:
        """Run the candidate against the visible host-oracle testcase."""

        del atol, rtol, ignore_stride, strict_layout, first_failure
        response = evaluation_session.run_visible(testcase, adapter, runs_root)
        evaluation_session.audit("inferref_run_engine", response)
        return sanitize_evaluation_response(response, evaluation_session.diagnostic_mode).to_dict()

    @server.tool()
    def inferref_alignment_init(
        trace: str,
        adapter: str,
        session_dir: str | None = None,
        name: str | None = None,
        force: bool = False,
        scenario: str | None = None,
    ) -> dict[str, Any]:
        """Initialize an alignment session using opaque evaluation URIs."""

        response = evaluation_session.alignment_init(
            trace,
            adapter,
            session_dir=session_dir,
            name=name,
            force=force,
            scenario=scenario,
        )
        return _finish("inferref_alignment_init", response)

    @server.tool()
    def inferref_alignment_plan(
        session: str | None = None,
        trace: str | None = None,
        adapter: str | None = None,
    ) -> dict[str, Any]:
        """Inspect alignment candidates and the recommended next boundary."""

        response = evaluation_session.alignment_plan(
            session=session,
            trace=trace,
            adapter=adapter,
        )
        return _finish("inferref_alignment_plan", response)

    @server.tool()
    def inferref_alignment_run(
        session: str,
        adapter: str,
        limit: int = 1,
        boundaries: list[str] | None = None,
        continue_on_fail: bool = False,
        engine_revision: str | None = None,
        external_testcase: str | None = None,
        fixture_kind: str | None = None,
        fixture_tags: list[str] | None = None,
        comparator: str | None = None,
        atol: float | None = None,
        rtol: float | None = None,
        ignore_stride: bool = False,
        strict_layout: bool = False,
    ) -> dict[str, Any]:
        """Execute at most one alignment boundary against the candidate engine."""

        response = evaluation_session.alignment_run(
            session,
            adapter,
            limit=limit,
            boundaries=boundaries,
            continue_on_fail=continue_on_fail,
            engine_revision=engine_revision,
            external_testcase=external_testcase,
            fixture_kind=fixture_kind,
            fixture_tags=fixture_tags,
            comparator=comparator,
            atol=atol,
            rtol=rtol,
            ignore_stride=ignore_stride,
            strict_layout=strict_layout,
        )
        return _finish("inferref_alignment_run", response)

    @server.tool()
    def inferref_alignment_status(session: str) -> dict[str, Any]:
        """Inspect alignment progress, boundary counts, and active failure."""

        response = evaluation_session.alignment_status(session)
        return _finish("inferref_alignment_status", response)

    @server.tool()
    def inferref_alignment_summary(session: str) -> dict[str, Any]:
        """Summarize alignment metrics, TFCM, and adoption ratio."""

        response = evaluation_session.alignment_summary(session)
        return _finish("inferref_alignment_summary", response)

    @server.tool()
    def inferref_alignment_narrow(
        session: str,
        boundary: str | None = None,
    ) -> dict[str, Any]:
        """Compute the smallest confirmed failing boundary and classification."""

        response = evaluation_session.alignment_narrow(session, boundary=boundary)
        return _finish("inferref_alignment_narrow", response)

    @server.tool()
    def inferref_alignment_note(
        session: str,
        boundary: str,
        category: str,
        text: str,
        duration_minutes: float | None = None,
        milestone: str | None = None,
        target: str | None = None,
        author: str = "agent",
    ) -> dict[str, Any]:
        """Record manual note evidence for an alignment boundary."""

        response = evaluation_session.alignment_note(
            session,
            boundary,
            category,
            text,
            duration_minutes=duration_minutes,
            milestone=milestone,
            target=target,
            author=author,
        )
        return _finish("inferref_alignment_note", response)

    @server.tool()
    def inferref_alignment_report(
        session: str,
        output: str | None = None,
        json_sidecar: str | None = None,
    ) -> dict[str, Any]:
        """Generate the host-owned alignment report and JSON sidecar."""

        response = evaluation_session.alignment_report(
            session, output=output, json_sidecar=json_sidecar
        )
        return _finish("inferref_alignment_report", response)

    @server.tool()
    def inferref_verify_patch(
        session: str,
        rebuild: bool = False,
        include_neighbors: bool = True,
    ) -> dict[str, Any]:
        """Verify the candidate engine patch against the alignment session."""

        response = evaluation_session.verify_patch(
            session, rebuild=rebuild, include_neighbors=include_neighbors
        )
        return _finish("inferref_verify_patch", response)

    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--session-root", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument(
        "--diagnostic-mode",
        choices=sorted(DIAGNOSTIC_MODES),
        default=DEFAULT_DIAGNOSTIC_MODE,
    )
    args = parser.parse_args(argv)
    benchmark = EvaluationBenchmark.load(args.benchmark)
    session = EvaluationSession(
        benchmark=benchmark,
        workspace=Path(args.workspace),
        root=Path(args.session_root),
        audit_path=Path(args.audit),
        diagnostic_mode=args.diagnostic_mode,
    )
    try:
        create_evaluation_server(session).run(transport="stdio")
    finally:
        session.finalize_audit()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
