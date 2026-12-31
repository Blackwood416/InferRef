"""Optional MCP stdio transport for InferRef's framework-neutral Agent API."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

Field: Any
try:
    from pydantic import Field as _pydantic_field

    Field = _pydantic_field
except ImportError:  # pragma: no cover - optional agent extra
    Field = None

StateMode = Literal["reference", "engine"]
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

from inferref.agent.path_policy import MCPPathPolicy
from inferref.agent.protocol import AgentResponse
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
from inferref.ir.version import INFERREF_VERSION


def create_server(
    *,
    read_roots: Sequence[str | Path] | None = None,
    write_roots: Sequence[str | Path] | None = None,
) -> Any:
    """Create an MCP v2 server without making MCP a core dependency."""

    try:
        from mcp.server import MCPServer
    except ImportError as exc:  # pragma: no cover - exercised by subprocess test
        raise RuntimeError(
            "MCP support is not installed; run: pip install \"inferref[agent]\""
        ) from exc

    policy = MCPPathPolicy.create(read_roots=read_roots, write_roots=write_roots)
    server = MCPServer(
        "inferref",
        title="InferRef",
        description=(
            "Trace inspection, testcase extraction, engine comparison, "
            "stateful scenario execution, alignment orchestration, and "
            "patch verification"
        ),
        instructions=(
            "Call inferref_capabilities first. Inspect an artifact with "
            "inferref_context before extraction or execution. Engine adapter files "
            "are executable configuration and must be trusted by the host user."
        ),
        version=INFERREF_VERSION,
    )

    @server.tool()
    def inferref_capabilities() -> dict[str, Any]:
        """Discover InferRef formats, operations, and recommended first action."""

        payload = capabilities().to_dict()
        payload["data"]["mcp_path_policy"] = policy.to_dict()
        return payload

    @server.tool()
    def inferref_context(
        path: Annotated[
            str,
            Field(description="Path to an InferRef trace package or standalone testcase directory."),
        ],
    ) -> dict[str, Any]:
        """Summarise and validate an InferRef trace or standalone testcase."""

        try:
            allowed = policy.read(path, kind="context artifact")
        except ValueError as exc:
            return AgentResponse.error(
                "context", str(exc), code="path_not_allowed"
            ).to_dict()
        return context(allowed).to_dict()

    @server.tool()
    def inferref_extract_testcase(
        trace: Annotated[
            str,
            Field(description="Path to the source InferRef trace package directory."),
        ],
        output: Annotated[
            str,
            Field(description="Destination directory where the extracted testcase will be written."),
        ],
        region: Annotated[
            str | None,
            Field(description="Region name or ID to extract (mutually exclusive with op_id)."),
        ] = None,
        op_id: Annotated[
            int | None,
            Field(description="Operator ID to extract as a single-op testcase (mutually exclusive with region)."),
        ] = None,
        name: Annotated[
            str | None,
            Field(description="Optional display name override for the extracted testcase."),
        ] = None,
        input_names: Annotated[
            list[str] | None,
            Field(description="Optional ordered list of logical names to assign to testcase inputs."),
        ] = None,
        output_names: Annotated[
            list[str] | None,
            Field(description="Optional ordered list of logical names to assign to testcase outputs."),
        ] = None,
        contracts: Annotated[
            list[str] | None,
            Field(description="Optional list of executable contract IDs to attach to the testcase."),
        ] = None,
    ) -> dict[str, Any]:
        """Extract one operator or region as a portable engine testcase."""

        try:
            allowed_trace = policy.read(trace, kind="trace input")
            allowed_output = policy.write(output, kind="testcase output")
        except ValueError as exc:
            return AgentResponse.error(
                "extract_testcase", str(exc), code="path_not_allowed"
            ).to_dict()
        return extract_testcase(
            allowed_trace,
            allowed_output,
            region=region,
            op_id=op_id,
            name=name,
            input_names=input_names,
            output_names=output_names,
            contracts=contracts,
        ).to_dict()

    @server.tool()
    def inferref_compare_outputs(
        testcase: Annotated[
            str,
            Field(description="Path to the standalone testcase directory containing reference outputs."),
        ],
        engine_output: Annotated[
            str,
            Field(description="Path to the directory containing engine output tensors to compare."),
        ],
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
        first_failure: Annotated[
            bool,
            Field(description="Localise and report the first diverging output element."),
        ] = True,
    ) -> dict[str, Any]:
        """Compare engine tensors with a testcase and localise the first divergence."""

        try:
            allowed_testcase = policy.read(testcase, kind="testcase input")
            allowed_engine_output = policy.read(
                engine_output, kind="engine output input"
            )
        except ValueError as exc:
            return AgentResponse.error(
                "compare_outputs", str(exc), code="path_not_allowed"
            ).to_dict()
        return compare_outputs(
            allowed_testcase,
            allowed_engine_output,
            comparator=comparator,
            comparison_config=comparison_config,
            atol=atol,
            rtol=rtol,
            ignore_stride=ignore_stride,
            strict_layout=strict_layout,
            first_failure=first_failure,
        ).to_dict()

    @server.tool()
    def inferref_run_engine(
        testcase: Annotated[
            str,
            Field(description="Path to the standalone testcase directory to execute."),
        ],
        adapter: Annotated[
            str,
            Field(description="Path to the trusted engine adapter JSON configuration file."),
        ],
        runs_root: Annotated[
            str,
            Field(description="Writable root directory where isolated engine run outputs are stored."),
        ],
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
        first_failure: Annotated[
            bool,
            Field(description="Localise and report the first diverging output element."),
        ] = True,
    ) -> dict[str, Any]:
        """Run a trusted adapter in a fresh directory and compare its output."""

        try:
            allowed_testcase = policy.read(testcase, kind="testcase input")
            allowed_adapter = policy.read(adapter, kind="engine adapter")
            allowed_runs = policy.write(runs_root, kind="engine runs output")
        except ValueError as exc:
            return AgentResponse.error(
                "run_engine", str(exc), code="path_not_allowed"
            ).to_dict()
        return run_engine(
            allowed_testcase,
            allowed_adapter,
            allowed_runs,
            comparator=comparator,
            comparison_config=comparison_config,
            atol=atol,
            rtol=rtol,
            ignore_stride=ignore_stride,
            strict_layout=strict_layout,
            first_failure=first_failure,
        ).to_dict()

    @server.tool()
    def inferref_run_scenario(
        scenario: Annotated[
            str,
            Field(description="Path to the scenario directory or scenario.json manifest."),
        ],
        adapter: Annotated[
            str,
            Field(description="Path to the trusted engine adapter JSON configuration file."),
        ],
        runs_root: Annotated[
            str,
            Field(description="Writable root directory where scenario step outputs are stored."),
        ],
        state_mode: Annotated[
            StateMode,
            Field(description="State threading mode across steps: 'reference' or 'engine'."),
        ] = "reference",
        compare_state: Annotated[
            bool,
            Field(description="Also compare intermediate state tensors after each scenario step."),
        ] = False,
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
        first_failure: Annotated[
            bool,
            Field(description="Localise and report the first diverging output element."),
        ] = True,
    ) -> dict[str, Any]:
        """Run a stateful scenario chain through a trusted engine adapter."""

        try:
            allowed_scenario = policy.read(scenario, kind="scenario input")
            allowed_adapter = policy.read(adapter, kind="engine adapter")
            allowed_runs = policy.write(runs_root, kind="scenario runs output")
        except ValueError as exc:
            return AgentResponse.error(
                "run_scenario", str(exc), code="path_not_allowed"
            ).to_dict()
        return run_scenario(
            allowed_scenario,
            allowed_adapter,
            allowed_runs,
            state_mode=state_mode,
            compare_state=compare_state,
            comparator=comparator,
            comparison_config=comparison_config,
            atol=atol,
            rtol=rtol,
            ignore_stride=ignore_stride,
            strict_layout=strict_layout,
            first_failure=first_failure,
        ).to_dict()

    @server.tool()
    def inferref_alignment_init(
        trace: Annotated[
            str,
            Field(description="Path to the reference InferRef trace package directory."),
        ],
        adapter: Annotated[
            str,
            Field(description="Path to the trusted engine adapter JSON configuration file."),
        ],
        session_dir: Annotated[
            str | None,
            Field(description="Writable directory for the alignment session (defaults to ./alignment)."),
        ] = None,
        name: Annotated[
            str | None,
            Field(description="Optional human-readable name for the alignment session."),
        ] = None,
        force: Annotated[
            bool,
            Field(description="Overwrite an existing alignment session directory if present."),
        ] = False,
        scenario: Annotated[
            str | None,
            Field(description="Optional path to a multi-step scenario for 2D temporal/spatial alignment."),
        ] = None,
    ) -> dict[str, Any]:
        """Initialize an InferRef alignment session."""
        try:
            allowed_trace = policy.read(trace, kind="trace")
            allowed_adapter = policy.read(adapter, kind="adapter")
            s_target = session_dir or (str(Path.cwd() / "alignment"))
            allowed_session = policy.write(s_target, kind="alignment session")
            allowed_scenario = (
                policy.read(scenario, kind="scenario input") if scenario else None
            )
        except ValueError as exc:
            return AgentResponse.error("alignment_init", str(exc), code="path_not_allowed").to_dict()

        return alignment_init(
            allowed_trace,
            allowed_adapter,
            session_dir=allowed_session,
            name=name,
            force=force,
            access_policy=policy.read,
            scenario=allowed_scenario,
        ).to_dict()

    @server.tool()
    def inferref_alignment_plan(
        session: Annotated[
            str | None,
            Field(description="Path to an existing alignment session directory."),
        ] = None,
        trace: Annotated[
            str | None,
            Field(description="Path to a trace package when planning without an existing session."),
        ] = None,
        adapter: Annotated[
            str | None,
            Field(description="Path to an engine adapter when planning without an existing session."),
        ] = None,
    ) -> dict[str, Any]:
        """Inspect alignment candidates and recommended next boundary."""
        try:
            allowed_session = policy.read(session, kind="alignment session") if session else None
            allowed_trace = policy.read(trace, kind="trace") if trace else None
            allowed_adapter = policy.read(adapter, kind="adapter") if adapter else None
        except ValueError as exc:
            return AgentResponse.error("alignment_plan", str(exc), code="path_not_allowed").to_dict()

        return alignment_plan(
            session_dir=allowed_session,
            trace_path=allowed_trace,
            adapter_path=allowed_adapter,
            access_policy=policy.read,
        ).to_dict()

    @server.tool()
    def inferref_alignment_run(
        session: Annotated[
            str,
            Field(description="Path to the alignment session directory."),
        ],
        adapter: Annotated[
            str,
            Field(description="Path to the trusted engine adapter JSON configuration file."),
        ],
        limit: Annotated[
            int,
            Field(description="Maximum number of boundaries to execute in this call."),
        ] = 1,
        boundaries: Annotated[
            list[str] | None,
            Field(description="Optional explicit list of boundary IDs to run instead of the planner recommendation."),
        ] = None,
        continue_on_fail: Annotated[
            bool,
            Field(description="Continue running remaining boundaries even after a boundary fails."),
        ] = False,
        engine_revision: Annotated[
            str | None,
            Field(description="Optional engine revision label (e.g. git SHA) recorded on evidence."),
        ] = None,
        external_testcase: Annotated[
            str | None,
            Field(description="Optional path to an external standalone testcase for a single boundary."),
        ] = None,
        fixture_kind: Annotated[
            FixtureKind | None,
            Field(description="Provenance classification of the testcase fixture (required with external_testcase)."),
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
        """Execute boundary alignment runs against an explicit engine adapter."""
        try:
            allowed_session = policy.write(session, kind="alignment session")
            allowed_adapter = policy.read(adapter, kind="adapter")
            allowed_external_tc = policy.read(external_testcase, kind="external testcase") if external_testcase else None
        except ValueError as exc:
            return AgentResponse.error("alignment_run", str(exc), code="path_not_allowed").to_dict()

        return alignment_run(
            allowed_session,
            allowed_adapter,
            limit=limit,
            boundary_ids=boundaries or (),
            continue_on_fail=continue_on_fail,
            engine_revision=engine_revision,
            external_testcase=allowed_external_tc,
            fixture_kind=fixture_kind,
            fixture_tags=fixture_tags or (),
            comparator=comparator,
            comparison_config=comparison_config,
            atol=atol,
            rtol=rtol,
            ignore_stride=ignore_stride,
            strict_layout=strict_layout,
            access_policy=policy.read,
        ).to_dict()

    @server.tool()
    def inferref_alignment_status(
        session: Annotated[
            str,
            Field(description="Path to the alignment session directory."),
        ],
    ) -> dict[str, Any]:
        """Inspect alignment session progress, boundary counts, and active failure."""
        try:
            allowed_session = policy.read(session, kind="alignment session")
        except ValueError as exc:
            return AgentResponse.error("alignment_status", str(exc), code="path_not_allowed").to_dict()

        return alignment_status(allowed_session, access_policy=policy.read).to_dict()

    @server.tool()
    def inferref_alignment_summary(
        session: Annotated[
            str,
            Field(description="Path to the alignment session directory."),
        ],
    ) -> dict[str, Any]:
        """Summarize alignment metrics, TFCM, and adoption ratio (compact Spec §11.3)."""
        try:
            allowed_session = policy.read(session, kind="alignment session")
        except ValueError as exc:
            return AgentResponse.error("alignment_summary", str(exc), code="path_not_allowed").to_dict()

        return alignment_summary(allowed_session, access_policy=policy.read).to_dict()

    @server.tool()
    def inferref_alignment_narrow(
        session: Annotated[
            str,
            Field(description="Path to the alignment session directory."),
        ],
        boundary: Annotated[
            str | None,
            Field(description="Optional boundary ID to narrow from instead of the active failing boundary."),
        ] = None,
    ) -> dict[str, Any]:
        """Compute smallest confirmed failing boundary and failure domain classification."""
        try:
            allowed_session = policy.read(session, kind="alignment session")
        except ValueError as exc:
            return AgentResponse.error("alignment_narrow", str(exc), code="path_not_allowed").to_dict()

        return alignment_narrow(allowed_session, boundary_id=boundary, access_policy=policy.read).to_dict()

    @server.tool()
    def inferref_alignment_note(
        session: Annotated[
            str,
            Field(description="Path to the alignment session directory."),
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
        """Record human/agent manual note evidence."""
        try:
            allowed_session = policy.write(session, kind="alignment session")
            allowed_author = author
        except ValueError as exc:
            return AgentResponse.error("alignment_note", str(exc), code="path_not_allowed").to_dict()

        return alignment_note(
            allowed_session,
            boundary_id=boundary,
            category=category,
            text=text,
            duration_minutes=duration_minutes,
            milestone=milestone,
            target=target,
            author=allowed_author,
            access_policy=policy.read,
        ).to_dict()

    @server.tool()
    def inferref_alignment_report(
        session: Annotated[
            str,
            Field(description="Path to the alignment session directory."),
        ],
        output: Annotated[
            str | None,
            Field(description="Optional output path for the generated Markdown alignment report."),
        ] = None,
        json_sidecar: Annotated[
            str | None,
            Field(description="Optional output path for the structured JSON sidecar report."),
        ] = None,
    ) -> dict[str, Any]:
        """Generate markdown and JSON sidecar alignment reports."""
        try:
            allowed_session = policy.write(session, kind="alignment session")
            allowed_output = policy.write(output, kind="report output") if output else None
            allowed_sidecar = policy.write(json_sidecar, kind="sidecar output") if json_sidecar else None
        except ValueError as exc:
            return AgentResponse.error("alignment_report", str(exc), code="path_not_allowed").to_dict()

        return alignment_report(
            allowed_session,
            output=allowed_output,
            json_sidecar=allowed_sidecar,
            access_policy=policy.read,
        ).to_dict()

    @server.tool()
    def inferref_verify_patch(
        session: Annotated[
            str,
            Field(description="Path to the alignment session directory."),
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
        """Verify an engine patch against an alignment session."""
        try:
            allowed_session = policy.write(session, kind="alignment session")
        except ValueError as exc:
            return AgentResponse.error(
                "verify_patch", str(exc), code="path_not_allowed"
            ).to_dict()

        return verify_patch(
            allowed_session,
            rebuild=rebuild,
            include_neighbors=include_neighbors,
            access_policy=policy.read,
            build_policy=policy.write,
        ).to_dict()

    return server


def main(argv: Sequence[str] | None = None) -> int:
    """Run the local stdio server used by MCP hosts."""

    parser = argparse.ArgumentParser(prog="inferref-mcp", description=__doc__)
    parser.add_argument(
        "--version",
        action="version",
        version=f"inferref-mcp {INFERREF_VERSION}",
        help="show program version and exit",
    )
    parser.add_argument(
        "--read-root",
        action="append",
        help="allowed artifact/workspace read root (repeatable; default: cwd)",
    )
    parser.add_argument(
        "--write-root",
        action="append",
        help="allowed extraction/run write root (repeatable; default: read roots)",
    )
    args = parser.parse_args(argv)
    try:
        server = create_server(
            read_roots=args.read_root,
            write_roots=args.write_root,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
