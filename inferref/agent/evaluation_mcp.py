"""Evaluation-only MCP proxy with opaque URIs and host-held oracle data."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Annotated, Any, Literal

Field: Any
try:
    from pydantic import Field as _pydantic_field

    Field = _pydantic_field
except ImportError:  # pragma: no cover - optional agent extra
    Field = None

FixtureKind = Literal[
    "synthetic",
    "reference_derived",
    "real_weight",
    "end_to_end",
    "other",
]
NoteCategory = Literal[
    "missing-observation",
    "custom-tool",
    "external-blocker",
    "milestone",
    "classification-reject",
    "classification-override",
]
MilestoneTag = Literal["first-correct-model"]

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
    def inferref_context(
        path: Annotated[
            str,
            Field(description="Opaque evaluation URI (e.g. 'eval://visible') to inspect."),
        ],
    ) -> dict[str, Any]:
        """Inspect the visible testcase without exposing reference payloads."""

        response = evaluation_session.context(path)
        evaluation_session.audit("inferref_context", response)
        return sanitize_evaluation_response(response, evaluation_session.diagnostic_mode).to_dict()

    @server.tool()
    def inferref_run_engine(
        testcase: Annotated[
            str,
            Field(description="Opaque evaluation testcase URI returned by inferref_capabilities."),
        ],
        adapter: Annotated[
            str,
            Field(description="Opaque evaluation adapter URI returned by inferref_capabilities."),
        ],
        runs_root: Annotated[
            str,
            Field(description="Opaque evaluation runs-root URI returned by inferref_capabilities."),
        ],
        atol: Annotated[
            float | None,
            Field(description="Optional absolute tolerance override (host policy governs evaluation)."),
        ] = None,
        rtol: Annotated[
            float | None,
            Field(description="Optional relative tolerance override (host policy governs evaluation)."),
        ] = None,
        ignore_stride: Annotated[
            bool,
            Field(description="Optional stride-ignore flag (host policy governs evaluation)."),
        ] = False,
        strict_layout: Annotated[
            bool,
            Field(description="Optional strict-layout flag (host policy governs evaluation)."),
        ] = False,
        first_failure: Annotated[
            bool,
            Field(description="Optional first-failure flag (host policy governs evaluation)."),
        ] = True,
    ) -> dict[str, Any]:
        """Run the candidate against the visible host-oracle testcase."""

        del atol, rtol, ignore_stride, strict_layout, first_failure
        response = evaluation_session.run_visible(testcase, adapter, runs_root)
        evaluation_session.audit("inferref_run_engine", response)
        return sanitize_evaluation_response(response, evaluation_session.diagnostic_mode).to_dict()

    @server.tool()
    def inferref_alignment_init(
        trace: Annotated[
            str,
            Field(description="Opaque evaluation alignment trace URI (e.g. 'eval://alignment/trace')."),
        ],
        adapter: Annotated[
            str,
            Field(description="Opaque evaluation alignment adapter URI (e.g. 'eval://alignment/adapter')."),
        ],
        session_dir: Annotated[
            str | None,
            Field(description="Optional opaque evaluation alignment session URI."),
        ] = None,
        name: Annotated[
            str | None,
            Field(description="Optional human-readable name for the alignment session."),
        ] = None,
        force: Annotated[
            bool,
            Field(description="Overwrite an existing alignment session if present."),
        ] = False,
        scenario: Annotated[
            str | None,
            Field(description="Optional opaque evaluation scenario URI for 2D alignment."),
        ] = None,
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
        session: Annotated[
            str | None,
            Field(description="Opaque evaluation alignment session URI."),
        ] = None,
        trace: Annotated[
            str | None,
            Field(description="Optional opaque evaluation alignment trace URI."),
        ] = None,
        adapter: Annotated[
            str | None,
            Field(description="Optional opaque evaluation alignment adapter URI."),
        ] = None,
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
        session: Annotated[
            str,
            Field(description="Opaque evaluation alignment session URI."),
        ],
        adapter: Annotated[
            str,
            Field(description="Opaque evaluation alignment adapter URI."),
        ],
        limit: Annotated[
            int,
            Field(description="Maximum boundaries to run (must be 1 in blind evaluation)."),
        ] = 1,
        boundaries: Annotated[
            list[str] | None,
            Field(description="Optional explicit boundary ID list to execute."),
        ] = None,
        continue_on_fail: Annotated[
            bool,
            Field(description="Continue running remaining boundaries after a failure."),
        ] = False,
        engine_revision: Annotated[
            str | None,
            Field(description="Optional engine revision label recorded on evidence."),
        ] = None,
        external_testcase: Annotated[
            str | None,
            Field(description="External testcase path (disallowed in blind evaluation)."),
        ] = None,
        fixture_kind: Annotated[
            FixtureKind | None,
            Field(description="Provenance classification of the testcase fixture."),
        ] = None,
        fixture_tags: Annotated[
            list[str] | None,
            Field(description="Optional list of free-form tags attached to fixture evidence."),
        ] = None,
        comparator: Annotated[
            str | None,
            Field(description="Optional comparator plugin ID override (e.g. 'numeric/v1')."),
        ] = None,
        comparison_config: Annotated[
            dict[str, Any] | None,
            Field(description="Optional comparator-specific JSON configuration dictionary."),
        ] = None,
        atol: Annotated[
            float | None,
            Field(description="Optional absolute tolerance override for numeric comparison."),
        ] = None,
        rtol: Annotated[
            float | None,
            Field(description="Optional relative tolerance override for numeric comparison."),
        ] = None,
        ignore_stride: Annotated[
            bool,
            Field(description="Ignore tensor stride mismatches when checking layout compatibility."),
        ] = False,
        strict_layout: Annotated[
            bool,
            Field(description="Fail comparison on any tensor stride or storage-offset mismatch."),
        ] = False,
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
            comparison_config=comparison_config,
            atol=atol,
            rtol=rtol,
            ignore_stride=ignore_stride,
            strict_layout=strict_layout,
        )
        return _finish("inferref_alignment_run", response)

    @server.tool()
    def inferref_alignment_status(
        session: Annotated[
            str,
            Field(description="Opaque evaluation alignment session URI."),
        ],
    ) -> dict[str, Any]:
        """Inspect alignment progress, boundary counts, and active failure."""

        response = evaluation_session.alignment_status(session)
        return _finish("inferref_alignment_status", response)

    @server.tool()
    def inferref_alignment_summary(
        session: Annotated[
            str,
            Field(description="Opaque evaluation alignment session URI."),
        ],
    ) -> dict[str, Any]:
        """Summarize alignment metrics, TFCM, and adoption ratio."""

        response = evaluation_session.alignment_summary(session)
        return _finish("inferref_alignment_summary", response)

    @server.tool()
    def inferref_alignment_narrow(
        session: Annotated[
            str,
            Field(description="Opaque evaluation alignment session URI."),
        ],
        boundary: Annotated[
            str | None,
            Field(description="Optional boundary ID to narrow from instead of the active failing boundary."),
        ] = None,
    ) -> dict[str, Any]:
        """Compute the smallest confirmed failing boundary and classification."""

        response = evaluation_session.alignment_narrow(session, boundary=boundary)
        return _finish("inferref_alignment_narrow", response)

    @server.tool()
    def inferref_alignment_note(
        session: Annotated[
            str,
            Field(description="Opaque evaluation alignment session URI."),
        ],
        boundary: Annotated[
            str,
            Field(description="Boundary ID that this manual note applies to."),
        ],
        category: Annotated[
            NoteCategory,
            Field(description="Structured category for the manual note evidence."),
        ],
        text: Annotated[
            str,
            Field(description="Human- or agent-authored explanation recorded in the note."),
        ],
        duration_minutes: Annotated[
            float | None,
            Field(description="Optional investigation time spent in minutes."),
        ] = None,
        milestone: Annotated[
            MilestoneTag | None,
            Field(description="Optional milestone tag (e.g. 'first-correct-model' to close TFCM timing)."),
        ] = None,
        target: Annotated[
            str | None,
            Field(description="Optional failure-domain target when overriding or rejecting a classification."),
        ] = None,
        author: Annotated[
            str,
            Field(description="Author identifier recorded on the note evidence."),
        ] = "agent",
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
        session: Annotated[
            str,
            Field(description="Opaque evaluation alignment session URI."),
        ],
        output: Annotated[
            str | None,
            Field(description="Optional opaque evaluation output URI for the Markdown report."),
        ] = None,
        json_sidecar: Annotated[
            str | None,
            Field(description="Optional opaque evaluation output URI for the JSON sidecar."),
        ] = None,
    ) -> dict[str, Any]:
        """Generate the host-owned alignment report and JSON sidecar."""

        response = evaluation_session.alignment_report(
            session, output=output, json_sidecar=json_sidecar
        )
        return _finish("inferref_alignment_report", response)

    @server.tool()
    def inferref_verify_patch(
        session: Annotated[
            str,
            Field(description="Opaque evaluation alignment session URI."),
        ],
        rebuild: Annotated[
            bool,
            Field(description="Run the adapter's configured build command before verifying the patch."),
        ] = False,
        include_neighbors: Annotated[
            bool,
            Field(description="Also re-run immediate upstream and downstream neighbor boundaries for regressions."),
        ] = True,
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
