"""InferRef command line interface (SPEC §32-§37, §42).

::

    inferref
    ├── trace
    ├── inspect
    ├── analyze
    ├── compare
    ├── validate
    ├── align    {init, plan, run, status, summary, narrow, note, report, verify-patch}
    ├── testcase {extract, dedup}
    ├── contract {list, show, validate}
    ├── comparator {list, show}
    ├── adapter  {scaffold}
    ├── region   {list, create, detect, delete}
    ├── agent    {capabilities, context, extract, compare, run, evaluate}
    └── export

Built on :mod:`argparse` so that the reader/comparator side installs with numpy
alone. ``torch`` is imported only inside the ``trace`` handler, keeping Trace IR
v0.1 acceptance criterion #10 (a trace is readable without PyTorch) true of the
CLI itself.

Every command supports ``--json`` for agent and CI consumption (SPEC §42).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, TypeVar, overload

from inferref.cli._errors import EXIT_FAIL, EXIT_OK, EXIT_USAGE, emit_cli_error
from inferref.ir.package import TracePackage
from inferref.ir.version import INFERREF_VERSION
from inferref.semantic.base import CONFIDENCE_FLOOR
from inferref.semantic.registry import detector_names


def _emit(payload: Any, text: str, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    else:
        print(text)


def _load(path: str | Path) -> TracePackage:
    return TracePackage.load(path)


# -- doctor ----------------------------------------------------------------


def cmd_doctor(args: argparse.Namespace) -> int:
    from inferref.doctor import render_doctor, run_doctor

    report = run_doctor(
        args.device,
        verify_plugins=args.verify_plugins,
        frontend=getattr(args, "frontend", "auto"),
    )
    _emit(report, render_doctor(report), args.json)
    return EXIT_FAIL if report["status"] == "fail" else EXIT_OK


# -- trace -----------------------------------------------------------------


def cmd_trace(args: argparse.Namespace) -> int:
    try:
        from inferref.frontend.pytorch.runner import run_script
        from inferref.frontend.pytorch.session import TraceSession
    except ImportError as exc:
        return emit_cli_error(
            f"tracing requires PyTorch ({exc}).\n"
            'Install it with:  pip install "inferref[torch]"',
            args=args,
            exc_type=type(exc).__name__,
            exit_code=EXIT_USAGE,
        )

    session = TraceSession(
        output=args.output,
        scope=args.scope,
        exclude=tuple(args.exclude or ()),
        capture_tensors=args.capture_tensors,
        source_map=not args.no_source_map,
        module_map=True,
        semantic_analysis=args.semantic_analysis,
        embed_source_text=args.embed_source_text,
        path_mode=args.path_mode,
        max_ops=args.max_ops,
        max_capture_elements=args.max_capture_elements,
        model_name=args.model_name,
        seed=args.seed,
        device=None if args.device == "auto" else args.device,
    )
    run_script(args.script, session, argv=args.script_args or ())

    package = session.package
    if package is None:
        return emit_cli_error(
            "trace produced no package",
            args=args,
            exit_code=EXIT_FAIL,
        )

    payload = {
        "output": str(args.output),
        "operators": len(package.graph.operators),
        "values": len(package.graph.values),
        "modules": len(package.modules),
        "sources": len(package.sources),
        "storages": len(package.storages),
        "regions": len(package.regions),
    }
    text = (
        f"Wrote trace to {args.output}\n"
        f"  operators: {payload['operators']}\n"
        f"  values:    {payload['values']}\n"
        f"  modules:   {payload['modules']}\n"
        f"  sources:   {payload['sources']}"
    )
    if package.regions:
        text += f"\n  regions:   {payload['regions']} (semantic analysis)"
    _emit(payload, text, args.json)
    return EXIT_OK


# -- inspect ---------------------------------------------------------------


def cmd_inspect(args: argparse.Namespace) -> int:
    from inferref.inspect.text import render_tensor_detail, render_trace, trace_to_dict

    package = _load(args.trace)
    if args.tensor is not None:
        graph = package.graph
        if not graph.has_value(args.tensor):
            return emit_cli_error(
                f"no such value: {args.tensor}",
                args=args,
                exc_type="LookupError",
                exit_code=EXIT_FAIL,
            )
        text = render_tensor_detail(package, args.tensor)
        if args.json:
            _emit(graph.value(args.tensor).to_dict(), text, True)
        else:
            print(text)
        return EXIT_OK

    if args.json:
        _emit(trace_to_dict(package, limit=args.limit), "", True)
    else:
        print(
            render_trace(
                package,
                verbose=args.verbose,
                limit=args.limit,
                module=args.module,
                operator=args.operator,
                show_sources=not args.no_sources,
            )
        )
    return EXIT_OK


# -- analyze ---------------------------------------------------------------


def cmd_analyze(args: argparse.Namespace) -> int:
    from inferref.inspect.analyze import analyze, render_analysis

    package = _load(args.trace)
    result = analyze(package)
    _emit(result.to_dict(), render_analysis(result, top=args.top), args.json)
    return EXIT_OK


# -- validate --------------------------------------------------------------


def cmd_validate(args: argparse.Namespace) -> int:
    from inferref.ir.validate import validate_package

    package = _load(args.trace)
    issues = validate_package(package)
    errors = [i for i in issues if i.severity == "error"]
    warnings = [i for i in issues if i.severity != "error"]

    payload = {
        "status": "pass" if not errors else "fail",
        "errors": len(errors),
        "warnings": len(warnings),
        "issues": [i.to_dict() for i in issues],
    }
    if issues:
        text = "\n".join(str(i) for i in issues)
        text += f"\n\n{len(errors)} error(s), {len(warnings)} warning(s)"
    else:
        text = "All Trace IR v0.1 invariants hold (IR §48)."
    _emit(payload, text, args.json)
    return EXIT_OK if not errors else EXIT_FAIL


# -- compare ---------------------------------------------------------------


def _parse_comparison_config(val: str | None) -> dict[str, Any] | None:
    if val is None:
        return None
    val_str = str(val).strip()
    if not val_str:
        return None
    cand_path = Path(val_str)
    if cand_path.is_file():
        parsed = json.loads(cand_path.read_text(encoding="utf-8"))
    else:
        parsed = json.loads(val_str)
    if not isinstance(parsed, dict):
        raise ValueError("comparison configuration must be a JSON object")
    return parsed


def cmd_compare(args: argparse.Namespace) -> int:
    from inferref.compare.compare import compare_testcase, compare_traces
    from inferref.compare.report import render_report
    from inferref.compare.tolerance import TolerancePolicy
    from inferref.ir.package import is_trace_package

    policy = (
        TolerancePolicy.load(args.tolerance) if args.tolerance else TolerancePolicy()
    )
    policy.override_atol = args.atol
    policy.override_rtol = args.rtol

    reference = Path(args.reference)
    actual = Path(args.actual)

    comp_cfg = None
    if getattr(args, "comparison_config", None) is not None:
        try:
            comp_cfg = _parse_comparison_config(args.comparison_config)
        except Exception as exc:
            raise ValueError(f"invalid comparison config: {exc}") from exc

    if is_trace_package(reference) and is_trace_package(actual):
        report = compare_traces(
            reference,
            actual,
            policy=policy,
            ignore_stride=args.ignore_stride,
            strict_layout=args.strict_layout,
            first_failure=args.first_failure,
            comparator=getattr(args, "comparator", None),
            comparison_config=comp_cfg,
            quantization_mode=getattr(args, "quantization_mode", None) or "dequantized",
        )
    elif (reference / "testcase.json").is_file():
        if getattr(args, "quantization_mode", None) is not None:
            raise ValueError("--quantization-mode is available only for trace-vs-trace comparison")
        report = compare_testcase(
            reference,
            actual,
            policy=policy,
            ignore_stride=args.ignore_stride,
            strict_layout=args.strict_layout,
            first_failure=args.first_failure,
            comparator=getattr(args, "comparator", None),
            comparison_config=comp_cfg,
        )
    else:
        raise ValueError(f"{reference} is neither a trace package nor a testcase directory")

    if getattr(args, "json_summary", False):
        from inferref.agent.summary import summarize_report

        summary = summarize_report("compare", report)
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
        return EXIT_OK if report.status == "pass" else EXIT_FAIL

    _emit(report.to_dict(), render_report(report, verbose=args.verbose), args.json)
    return EXIT_OK if report.status == "pass" else EXIT_FAIL


# -- testcase --------------------------------------------------------------


def cmd_testcase_extract(args: argparse.Namespace) -> int:
    from inferref.testcase.extract import (
        ExtractionError,
        extract_operator,
        extract_region,
        format_missing_payload,
    )

    package = _load(args.trace)
    input_names = args.input_names.split(",") if args.input_names else None
    output_names = args.output_names.split(",") if args.output_names else None
    try:
        if args.region is not None:
            region = package.region(args.region)
            if region is None:
                return emit_cli_error(
                    f"no region named {args.region!r}",
                    args=args,
                    exit_code=EXIT_USAGE,
                )
            result = extract_region(
                package,
                region,
                args.output,
                name=args.name,
                input_names=input_names,
                output_names=output_names,
                contracts=args.contract,
                force=args.force,
            )
        elif args.op is not None:
            result = extract_operator(
                package,
                args.op,
                args.output,
                name=args.name,
                input_names=input_names,
                output_names=output_names,
                contracts=args.contract,
                force=args.force,
            )
        else:
            return emit_cli_error(
                "pass either --op or --region",
                args=args,
                exit_code=EXIT_USAGE,
            )
    except ExtractionError as exc:
        return emit_cli_error(
            str(exc),
            args=args,
            exc_type=type(exc).__name__,
            exit_code=EXIT_USAGE,
        )

    text = f"Wrote testcase to {result.path}\n"
    text += f"  inputs:  {', '.join(result.inputs) or '(none)'}\n"
    text += f"  outputs: {', '.join(result.outputs) or '(none)'}"
    if not result.reproducible:
        text += "\n  WARNING: not independently reproducible"
        if result.missing_payloads:
            text += (
                f"\n    {len(set(result.missing_payloads))} value(s) have no payload; "
                "details:"
            )
            for detail in result.missing_payload_details:
                text += f"\n      - {format_missing_payload(detail)}"
        if result.non_portable:
            text += f"\n    non-portable values: {', '.join(sorted(set(result.non_portable)))}"
    _emit(result.to_dict(), text, args.json)
    return EXIT_OK if result.reproducible else EXIT_FAIL


def cmd_testcase_dedup(args: argparse.Namespace) -> int:
    from inferref.testcase.dedup import dedup_operators, summarise

    package = _load(args.trace)
    groups = dedup_operators(package, operator=args.operator)
    summary = summarise(groups)

    lines = [
        (
            f"{summary['total_executions']} executions -> "
            f"{summary['total_signatures']} unique signatures"
        ),
        "",
    ]
    for group in groups[: args.limit]:
        shapes = " x ".join(str(s) for s in group.input_shapes) or "(no tensor inputs)"
        lines.append(f"  {group.count:5d}x  {group.canonical_name}")
        lines.append(f"          inputs: {shapes}")
        lines.append(f"          representative op id: {group.representative}")
    if len(groups) > args.limit:
        lines.append(f"  ... and {len(groups) - args.limit} more signatures")

    payload = {"summary": summary, "signatures": [g.to_dict() for g in groups]}
    _emit(payload, "\n".join(lines), args.json)
    return EXIT_OK


# -- contract ---------------------------------------------------------------


def cmd_contract_list(args: argparse.Namespace) -> int:
    from inferref.contracts import contract_list, verify_contracts

    # verify_contracts() performs the fresh load and populates the process
    # cache; contract_list() then reuses that single load so every factory
    # runs exactly once per command invocation.
    statuses = verify_contracts()
    entries = contract_list()
    errors = [
        {
            "entry_point": status.entry_point,
            "distribution": status.distribution,
            "message": status.error or f"{status.entry_point}: {status.status}",
        }
        for status in statuses
        if status.status == "error"
    ]
    payload = {
        "format": "inferref-contract-list",
        "contracts": [entry.to_dict() for entry in entries],
        "errors": errors,
    }
    lines = [
        f"{'Contract':<40} {'Source':<15} Status",
        f"{'-' * 40} {'-' * 15} -------",
    ]
    for entry in entries:
        source = entry.distribution or entry.source
        lines.append(f"{entry.id:<40} {source:<15} {entry.status}")
    if errors:
        lines.append("")
        for error in errors:
            distribution = error["distribution"] or "unknown distribution"
            lines.append(
                f"  {error['entry_point']} ({distribution}): {error['message']}"
            )
    _emit(payload, "\n".join(lines), args.json)
    # Discovery errors are data, not CLI failures (section 12.1).
    return EXIT_OK


def cmd_contract_show(args: argparse.Namespace) -> int:
    from inferref.contracts import get_contract

    contract = get_contract(args.id)
    if contract is None:
        return emit_cli_error(
            f"unknown contract {args.id!r}",
            args=args,
            code="contract_unknown",
            fmt="inferref-contract-show",
            exit_code=EXIT_FAIL,
        )
    payload = {
        "format": "inferref-contract-show",
        "status": "ok",
        "contract": contract.to_dict(),
    }
    _emit(
        payload,
        json.dumps(contract.to_dict(), indent=2, ensure_ascii=False),
        args.json,
    )
    return EXIT_OK


def cmd_contract_validate(args: argparse.Namespace) -> int:
    from inferref.contracts import validate_contract_file

    payload = validate_contract_file(args.path)
    payload = {"format": "inferref-contract-validation", **payload}
    if payload["status"] == "fail":
        text = "\n".join(
            f"{issue['code']}: {issue['message']}" for issue in payload["issues"]
        )
    elif "contract" in payload:
        text = f"valid contract {payload['contract']['id']}"
    else:
        text = "valid contracts: " + ", ".join(
            contract["id"] for contract in payload["contracts"]
        )
    _emit(payload, text, args.json)
    return EXIT_OK if payload["status"] == "pass" else EXIT_FAIL


# -- comparator -------------------------------------------------------------


def cmd_comparator_list(args: argparse.Namespace) -> int:
    from inferref.comparators import comparator_list, verify_comparators

    statuses = verify_comparators()
    entries = comparator_list()
    errors = [
        {
            "entry_point": status.entry_point,
            "distribution": status.distribution,
            "message": status.error or f"{status.entry_point}: {status.status}",
        }
        for status in statuses
        if status.status == "error"
    ]
    payload = {
        "format": "inferref-comparator-list",
        "comparators": [entry.to_dict() for entry in entries],
        "errors": errors,
    }
    lines = [
        f"{'Comparator':<40} {'Source':<15} Status",
        f"{'-' * 40} {'-' * 15} -------",
    ]
    for entry in entries:
        source = entry.distribution or entry.source
        lines.append(f"{entry.id:<40} {source:<15} {entry.status}")
    if errors:
        lines.append("")
        for error in errors:
            distribution = error["distribution"] or "unknown distribution"
            lines.append(
                f"  {error['entry_point']} ({distribution}): {error['message']}"
            )
    _emit(payload, "\n".join(lines), args.json)
    return EXIT_OK


def cmd_comparator_show(args: argparse.Namespace) -> int:
    from inferref.comparators import get_comparator

    try:
        comparator = get_comparator(args.id)
    except Exception as exc:
        return emit_cli_error(
            str(exc),
            args=args,
            code="comparator_error",
            fmt="inferref-comparator-show",
            exit_code=EXIT_FAIL,
        )

    if comparator is None:
        return emit_cli_error(
            f"unknown comparator {args.id!r}",
            args=args,
            code="comparator_unknown",
            fmt="inferref-comparator-show",
            exit_code=EXIT_FAIL,
        )

    comp_dict = {
        "id": comparator.id,
        "type": type(comparator).__name__,
        "module": type(comparator).__module__,
        "doc": getattr(comparator, "__doc__", None) or getattr(type(comparator), "__doc__", None) or "",
    }
    payload = {
        "format": "inferref-comparator-show",
        "status": "ok",
        "comparator": comp_dict,
    }
    _emit(
        payload,
        json.dumps(comp_dict, indent=2, ensure_ascii=False),
        args.json,
    )
    return EXIT_OK


# -- adapter ----------------------------------------------------------------


def cmd_adapter_scaffold(args: argparse.Namespace) -> int:
    from inferref.adapter import ScaffoldError, scaffold_adapter

    try:
        result = scaffold_adapter(
            args.testcase,
            args.output,
            language=args.language,
            runtime_bridge=args.runtime_bridge,
        )
    except ScaffoldError as exc:
        return emit_cli_error(
            str(exc),
            args=args,
            exc_type=type(exc).__name__,
            exit_code=EXIT_USAGE,
        )
    payload = {
        "format": "inferref-adapter-scaffold",
        "status": "pass",
        **result.to_dict(),
    }
    lines = [f"Wrote scaffolded adapter to {result.path}"]
    lines.extend(f"  {name}" for name in result.files)
    _emit(payload, "\n".join(lines), args.json)
    return EXIT_OK


# -- region ----------------------------------------------------------------


def cmd_region_list(args: argparse.Namespace) -> int:
    from inferref.region.analysis import analyze_region

    package = _load(args.trace)
    if not package.regions:
        _emit({"regions": []}, "No regions defined.", args.json)
        return EXIT_OK

    if getattr(args, "details", False):
        region_details = [analyze_region(package, r) for r in package.regions]
        if args.json:
            _emit({"regions": [d.to_dict() for d in region_details]}, "", True)
            return EXIT_OK
        lines = []
        for d in region_details:
            lines.append(f"{d.id}: {d.name}")
            lines.append(f"  operators:           {d.operators}")
            lines.append(f"  inputs:              {d.inputs}")
            lines.append(f"  outputs:             {d.outputs}")
            lines.append(f"  activation_bytes:    {d.activation_bytes}")
            lines.append(f"  parameter_bytes:     {d.parameter_bytes} (estimated)")
            lines.append(f"  largest_tensor:      {d.largest_tensor}")
            lines.append(f"  payload_coverage:    {d.payload_coverage:.2%}")
            lines.append(f"  reproducible:        {d.reproducible}")
            lines.append(f"  mutation:            {d.mutation}")
            if d.semantic_confidence is not None:
                lines.append(f"  semantic_confidence: {d.semantic_confidence:.2f}")
        _emit({"regions": [d.to_dict() for d in region_details]}, "\n".join(lines), False)
        return EXIT_OK

    lines = []
    for region in package.regions:
        lines.append(f"{region.id}: {region.name}")
        lines.append(f"  nodes:   {len(region.node_ids)} ({region.creation_method})")
        lines.append(f"  inputs:  {list(region.inputs)}")
        lines.append(f"  outputs: {list(region.outputs)}")
        if region.engine_op:
            lines.append(f"  engine:  {region.engine_op}")
    _emit(
        {"regions": [r.to_dict() for r in package.regions]}, "\n".join(lines), args.json
    )
    return EXIT_OK


def cmd_region_recommend(args: argparse.Namespace) -> int:
    from inferref.region.recommend import recommend_regions

    package = _load(args.trace)
    recommendations = recommend_regions(
        package, min_score=args.min_score, top=args.top
    )
    payload = {
        "format": "inferref-region-recommendations",
        "recommendations": [r.to_dict() for r in recommendations],
    }
    if args.json:
        _emit(payload, "", True)
        return EXIT_OK

    if not recommendations:
        print("No recommended regions found.")
        return EXIT_OK

    lines = ["Recommended regions:"]
    for rec in recommendations:
        d = rec.details
        total_boundary = (d.activation_bytes + d.parameter_bytes) / (1024 * 1024)
        lines.append(f"  [{rec.score:+3d} pts]  {rec.region_id}: {rec.region_name}")
        lines.append(
            f"          ops: {d.operators}, in: {d.inputs}, out: {d.outputs}, "
            f"boundary: {total_boundary:.2f} MB"
        )
        for reason in rec.reasons:
            lines.append(f"            {reason}")
        for warning in rec.warnings:
            lines.append(f"            WARNING: {warning}")
    _emit(payload, "\n".join(lines), False)
    return EXIT_OK


def cmd_region_create(args: argparse.Namespace) -> int:
    from inferref.region.manager import (
        RegionError,
        create_region_from_module,
        create_region_from_ops,
        create_region_from_source_function,
    )

    package = _load(args.trace)
    try:
        if args.from_op is not None and args.to_op is not None:
            region = create_region_from_ops(
                package,
                args.name,
                args.from_op,
                args.to_op,
                semantic=args.semantic,
                engine_op=args.engine_op,
            )
        elif args.module is not None:
            region = create_region_from_module(
                package,
                args.name,
                args.module,
                semantic=args.semantic,
                engine_op=args.engine_op,
            )
        elif args.source_function is not None:
            region = create_region_from_source_function(
                package,
                args.name,
                args.source_function,
                semantic=args.semantic,
                engine_op=args.engine_op,
            )
        else:
            return emit_cli_error(
                "pass --from-op/--to-op, --module, or --source-function",
                args=args,
                exit_code=EXIT_USAGE,
            )
    except (RegionError, KeyError) as exc:
        return emit_cli_error(
            str(exc),
            args=args,
            exc_type=type(exc).__name__,
            exit_code=EXIT_USAGE,
        )

    package.save_regions()
    text = (
        f"Created region {region.id}: {region.name}\n"
        f"  nodes:   {len(region.node_ids)}\n"
        f"  inputs:  {list(region.inputs)}\n"
        f"  outputs: {list(region.outputs)}"
    )
    _emit(region.to_dict(), text, args.json)
    return EXIT_OK


def cmd_region_delete(args: argparse.Namespace) -> int:
    from inferref.region.manager import RegionError, delete_region

    package = _load(args.trace)
    try:
        region = delete_region(package, args.name)
    except RegionError as exc:
        return emit_cli_error(
            str(exc),
            args=args,
            exc_type=type(exc).__name__,
            exit_code=EXIT_USAGE,
        )
    package.save_regions()
    _emit(region.to_dict(), f"Deleted region {region.id}: {region.name}", args.json)
    return EXIT_OK


def cmd_region_detect(args: argparse.Namespace) -> int:
    from inferref.semantic import apply_detections, clear_semantic_annotations, detect

    package = _load(args.trace)
    try:
        detections = detect(
            package,
            detector_names=args.detector,
            min_confidence=args.min_confidence,
        )
    except ValueError as exc:
        return emit_cli_error(
            str(exc),
            args=args,
            exc_type=type(exc).__name__,
            exit_code=EXIT_USAGE,
        )

    if not detections:
        _emit(
            {"detections": [], "counts": {"detections": 0}},
            "No semantic regions detected.",
            args.json,
        )
        return EXIT_OK

    if args.dry_run:
        lines = [f"{len(detections)} semantic region(s) would be created:", ""]
        for detection in detections:
            lines.append(
                f"  {detection.confidence:.2f}  {detection.region_name:44s} "
                f"{len(detection.node_ids):4d} ops  [{detection.method}]"
            )
            if args.verbose:
                lines.append(f"        {detection.evidence}")
        lines.append("")
        lines.append("Re-run without --dry-run to write them to regions.json.")
        _emit(
            {"dry_run": True, "detections": [d.to_dict() for d in detections]},
            "\n".join(lines),
            args.json,
        )
        return EXIT_OK

    if args.replace:
        clear_semantic_annotations(package)
        package.regions = [r for r in package.regions if r.semantic is None]

    result = apply_detections(package, detections)
    package.save_regions()
    # Annotations live in graph.json, so the whole package is rewritten.
    assert package.root is not None
    package.save(package.root)

    lines = [
        (
            f"Detected {len(result.detections)} semantic region(s), "
            f"created {len(result.regions)}:"
        ),
        "",
    ]
    for name, count in result.summary_by_name().items():
        lines.append(f"  {count:4d}x  {name}")
    if result.skipped:
        lines.append("")
        lines.append(f"  {len(result.skipped)} skipped:")
        for detection, reason in result.skipped:
            lines.append(f"    {detection.region_name}: {reason}")
    lines.append("")
    lines.append(f"Annotated {result.annotated_operators} operator(s).")
    _emit(result.to_dict(), "\n".join(lines), args.json)
    return EXIT_OK


# -- agent -----------------------------------------------------------------


def _agent_exit(status: str) -> int:
    if status in {"ok", "pass"}:
        return EXIT_OK
    if status == "fail":
        return EXIT_FAIL
    return EXIT_USAGE


def _agent_emit(response: Any, args: argparse.Namespace) -> int:
    if getattr(args, "json_summary", False):
        from inferref.agent.summary import summarize_report

        summary = summarize_report(response.operation, response)
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
        return _agent_exit(response.status)

    payload = response.to_dict()
    text = f"{response.operation}: {response.status}"
    if response.diagnostics:
        text += "\n" + "\n".join(
            f"  {item.get('severity', 'info')}: {item.get('message', '')}"
            for item in response.diagnostics
        )
    _emit(payload, text, args.json)
    return _agent_exit(response.status)


def cmd_agent_capabilities(args: argparse.Namespace) -> int:
    from inferref.agent import capabilities

    return _agent_emit(capabilities(), args)


def cmd_agent_context(args: argparse.Namespace) -> int:
    from inferref.agent import context

    return _agent_emit(context(args.artifact), args)


def cmd_agent_extract(args: argparse.Namespace) -> int:
    from inferref.agent import extract_testcase

    response = extract_testcase(
        args.trace,
        args.output,
        region=args.region,
        op_id=args.op,
        name=args.name,
        input_names=args.input_names.split(",") if args.input_names else None,
        output_names=args.output_names.split(",") if args.output_names else None,
        contracts=args.contract,
    )
    return _agent_emit(response, args)


def cmd_agent_compare(args: argparse.Namespace) -> int:
    from inferref.agent import compare_outputs

    comp_cfg = _parse_comparison_config(getattr(args, "comparison_config", None))
    response = compare_outputs(
        args.testcase,
        args.engine_output,
        comparator=getattr(args, "comparator", None),
        comparison_config=comp_cfg,
        atol=args.atol,
        rtol=args.rtol,
        ignore_stride=args.ignore_stride,
        strict_layout=args.strict_layout,
        first_failure=args.first_failure,
    )
    return _agent_emit(response, args)


def cmd_agent_run(args: argparse.Namespace) -> int:
    from inferref.agent import run_engine

    comp_cfg = _parse_comparison_config(getattr(args, "comparison_config", None))
    response = run_engine(
        args.testcase,
        args.adapter,
        args.runs_dir,
        comparator=getattr(args, "comparator", None),
        comparison_config=comp_cfg,
        atol=args.atol,
        rtol=args.rtol,
        ignore_stride=args.ignore_stride,
        strict_layout=args.strict_layout,
        first_failure=args.first_failure,
    )
    return _agent_emit(response, args)


def cmd_agent_run_scenario(args: argparse.Namespace) -> int:
    from inferref.agent import run_scenario

    comp_cfg = _parse_comparison_config(getattr(args, "comparison_config", None))
    response = run_scenario(
        args.scenario,
        args.adapter,
        args.runs_dir,
        state_mode=args.state_mode,
        compare_state=args.compare_state,
        comparator=getattr(args, "comparator", None),
        comparison_config=comp_cfg,
        atol=args.atol,
        rtol=args.rtol,
        ignore_stride=args.ignore_stride,
        strict_layout=args.strict_layout,
        first_failure=args.first_failure,
    )
    return _agent_emit(response, args)


class _ArmListAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        from inferref.agent.ablation.arms import ARMS

        if getattr(namespace, "arm_supplied", False):
            current = getattr(namespace, self.dest, None) or []
        else:
            current = []
            namespace.arm_supplied = True
        parsed = [item.strip() for item in str(values).split(",") if item.strip()]
        if not parsed:
            parser.error(f"argument {option_string}: at least one arm is required")
        invalid = [item for item in parsed if item not in ARMS]
        if invalid:
            parser.error(
                f"argument {option_string}: invalid choice: "
                + ", ".join(repr(item) for item in invalid)
                + " (choose from "
                + ", ".join(repr(item) for item in ARMS)
                + ")"
            )
        setattr(namespace, self.dest, [*current, *parsed])


class _DiagnosticModeAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.diagnostic_mode_supplied = True


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer >= 1") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be an integer >= 1")
    return parsed


def cmd_agent_evaluate(args: argparse.Namespace) -> int:
    from inferref.agent.ablation.arms import resolve_arms
    from inferref.agent.evaluation_host import evaluate_benchmark

    agents = tuple(item.strip() for item in args.agents.split(",") if item.strip())
    if hasattr(args, "diagnostic_mode_supplied"):
        diagnostic_mode = (
            args.diagnostic_mode if args.diagnostic_mode_supplied else None
        )
    else:
        diagnostic_mode = getattr(args, "diagnostic_mode", None)
    if hasattr(args, "arm_supplied"):
        arms = args.arm if args.arm_supplied else None
    else:
        arms = getattr(args, "arm", None)
    try:
        resolve_arms(arms, diagnostic_mode)
    except ValueError as exc:
        return emit_cli_error(
            str(exc),
            args=args,
            exc_type=type(exc).__name__,
            exit_code=EXIT_USAGE,
        )
    codex_config = None
    if args.codex_config:
        try:
            payload = json.loads(
                Path(args.codex_config).read_text(encoding="utf-8-sig")
            )
        except (OSError, json.JSONDecodeError) as exc:
            return emit_cli_error(
                f"cannot read --codex-config: {exc}",
                args=args,
                exc_type=type(exc).__name__,
                exit_code=EXIT_USAGE,
            )
        if not isinstance(payload, dict):
            return emit_cli_error(
                "--codex-config must contain a JSON object",
                args=args,
                exit_code=EXIT_USAGE,
            )
        codex_config = payload
    report = evaluate_benchmark(
        args.benchmark,
        agents=agents,
        report_dir=args.report_dir,
        claude_settings=args.claude_settings,
        claude_model=args.claude_model,
        public_attestation=args.public_attestation,
        diagnostic_mode=diagnostic_mode,
        arms=arms,
        repeats=getattr(args, "repeats", 1),
        randomize_order=getattr(args, "randomize_order", False),
        codex_config=codex_config,
        codex_model=args.codex_model,
    )
    summary = (
        f"agent evaluation: {report['status']} "
        f"({report['acceptance']['passed']}/{report['acceptance']['required_passes']})"
    )
    _emit(report, summary, args.json)
    return EXIT_OK if report["status"] == "pass" else EXIT_FAIL


def cmd_agent_alignment_init(args: argparse.Namespace) -> int:
    from inferref.agent.service import alignment_init

    res = alignment_init(
        args.trace,
        args.adapter,
        session_dir=getattr(args, "dir", None),
        name=getattr(args, "name", None),
        force=getattr(args, "force", False),
    )
    return _agent_emit(res, args)


def cmd_agent_alignment_plan(args: argparse.Namespace) -> int:
    from inferref.agent.service import alignment_plan

    res = alignment_plan(
        getattr(args, "session", None),
        trace_path=getattr(args, "trace", None),
        adapter_path=getattr(args, "adapter", None),
    )
    return _agent_emit(res, args)


def cmd_agent_alignment_run(args: argparse.Namespace) -> int:
    from inferref.agent.service import alignment_run

    adapter = getattr(args, "adapter", None)
    if not adapter:
        return emit_cli_error(
            "--adapter is required for agent alignment run",
            args=args,
            exit_code=EXIT_USAGE,
        )
    session = getattr(args, "session", None) or "alignment"

    testcase = getattr(args, "testcase", None)
    fixture_kind = getattr(args, "fixture_kind", None)
    if testcase and not fixture_kind:
        return emit_cli_error(
            "--testcase requires an explicit --fixture-kind",
            args=args,
            exit_code=EXIT_USAGE,
        )

    res = alignment_run(
        session,
        adapter=adapter,
        limit=getattr(args, "limit", 1),
        boundary_ids=getattr(args, "boundary", None) or (),
        continue_on_fail=getattr(args, "continue_on_fail", False),
        engine_revision=getattr(args, "engine_revision", None),
        external_testcase=testcase,
        fixture_kind=fixture_kind,
        fixture_tags=getattr(args, "fixture_tag", None) or (),
        comparator=getattr(args, "comparator", None),
        atol=getattr(args, "atol", None),
        rtol=getattr(args, "rtol", None),
        ignore_stride=getattr(args, "ignore_stride", False),
        strict_layout=getattr(args, "strict_layout", False),
    )
    return _agent_emit(res, args)


def cmd_agent_alignment_status(args: argparse.Namespace) -> int:
    from inferref.agent.service import alignment_status

    res = alignment_status(getattr(args, "session", None) or "alignment")
    return _agent_emit(res, args)


def cmd_agent_alignment_summary(args: argparse.Namespace) -> int:
    from inferref.agent.service import alignment_summary

    res = alignment_summary(getattr(args, "session", None) or "alignment")
    return _agent_emit(res, args)


def cmd_agent_alignment_narrow(args: argparse.Namespace) -> int:
    from inferref.agent.service import alignment_narrow

    res = alignment_narrow(
        getattr(args, "session", None) or "alignment",
        boundary_id=getattr(args, "boundary", None),
    )
    return _agent_emit(res, args)


def cmd_agent_alignment_note(args: argparse.Namespace) -> int:
    from inferref.agent.service import alignment_note

    target = getattr(args, "target", None) or getattr(args, "override_domain", None) or getattr(args, "candidate_id", None)
    res = alignment_note(
        getattr(args, "session", None) or "alignment",
        boundary_id=args.boundary,
        category=args.category,
        text=args.text,
        duration_minutes=getattr(args, "duration_minutes", None),
        milestone=getattr(args, "milestone", None),
        target=target,
        author=getattr(args, "author", "agent"),
    )
    return _agent_emit(res, args)


def cmd_agent_alignment_report(args: argparse.Namespace) -> int:
    from inferref.agent.service import alignment_report

    res = alignment_report(
        getattr(args, "session", None) or "alignment",
        output=getattr(args, "output", None),
        json_sidecar=getattr(args, "json_sidecar", None),
    )
    return _agent_emit(res, args)



# -- suite -----------------------------------------------------------------


def _format_validation_details(report: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    if report.get("error"):
        lines.append(f"  error: {report['error']}")
    for issue in report.get("issues") or ():
        if isinstance(issue, dict):
            severity = issue.get("severity", "error")
            code = issue.get("code")
            where = issue.get("where")
            message = issue.get("message", "")
            prefix = str(severity)
            if code:
                prefix += f" [{code}]"
            if where:
                prefix += f" ({where})"
            lines.append(f"  - {prefix}: {message}")
        else:
            lines.append(f"  - {issue}")
    return lines


def cmd_suite_validate(args: argparse.Namespace) -> int:
    from inferref.suite import validate_suite

    report = validate_suite(
        args.suite, allow_nonreproducible=args.allow_nonreproducible
    )
    header = f"Suite {report['name']}:" if report.get("name") else "Suite:"
    summary = (
        f"{header} schema_valid={report.get('schema_valid')} "
        f"runnable={report.get('runnable')}"
    )
    if report.get("cases") is not None:
        summary += f" ({report['cases']} case(s))"
    if report.get("non_runnable_cases"):
        summary += "; non-runnable: " + ", ".join(report["non_runnable_cases"])
    details = _format_validation_details(report)
    if details:
        summary = "\n".join([summary, *details])
    _emit(report, summary, args.json)
    if not report.get("schema_valid"):
        return EXIT_FAIL
    if not report.get("runnable") and not args.allow_nonreproducible:
        return EXIT_FAIL
    return EXIT_OK


def cmd_suite_run(args: argparse.Namespace) -> int:
    from inferref.suite import run_suite

    comp_cfg = _parse_comparison_config(getattr(args, "comparison_config", None))
    report = run_suite(
        args.suite,
        args.adapter,
        args.runs_dir,
        allow_unsupported=args.allow_unsupported,
        fail_fast=args.fail_fast,
        comparator=getattr(args, "comparator", None),
        comparison_config=comp_cfg,
        tolerance=getattr(args, "tolerance", None),
        atol=getattr(args, "atol", None),
        rtol=getattr(args, "rtol", None),
        ignore_stride=getattr(args, "ignore_stride", False),
        strict_layout=getattr(args, "strict_layout", False),
    )
    if getattr(args, "json_summary", False):
        from inferref.agent.summary import summarize_report

        summary = summarize_report("suite_run", report)
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
        return EXIT_OK if report["exit_code_policy_satisfied"] else EXIT_FAIL

    _emit(
        report,
        f"Suite run: {report['status'].upper()} ({report['counts']['pass']}/{report['counts']['total']} passed)",
        args.json,
    )
    return EXIT_OK if report["exit_code_policy_satisfied"] else EXIT_FAIL


def cmd_suite_report(args: argparse.Namespace) -> int:
    from inferref.suite import render_suite_report

    report = render_suite_report(args.run, args.output)
    _emit(
        report,
        f"Wrote suite report to {report['html']} and {report['json']}",
        args.json,
    )
    return EXIT_OK


# -- scenario --------------------------------------------------------------


def cmd_scenario_validate(args: argparse.Namespace) -> int:
    from inferref.scenario import validate_scenario

    report = validate_scenario(
        args.scenario, allow_nonreproducible=args.allow_nonreproducible
    )
    header = (
        f"Scenario {report['scenario_id']}:" if report.get("scenario_id") else "Scenario:"
    )
    summary = (
        f"{header} "
        f"schema_valid={report.get('schema_valid')} "
        f"runnable={report.get('runnable')}"
    )
    if report.get("steps") is not None:
        summary += f" ({report['steps']} step(s))"
    if report.get("non_runnable_steps"):
        summary += "; non-runnable: " + ", ".join(report["non_runnable_steps"])
    details = _format_validation_details(report)
    if details:
        summary = "\n".join([summary, *details])
    _emit(report, summary, args.json)
    if not report.get("schema_valid"):
        return EXIT_FAIL
    if not report.get("runnable") and not args.allow_nonreproducible:
        return EXIT_FAIL
    return EXIT_OK


def cmd_scenario_run(args: argparse.Namespace) -> int:
    from inferref.scenario import run_scenario

    comp_cfg = _parse_comparison_config(getattr(args, "comparison_config", None))
    report = run_scenario(
        args.scenario,
        args.adapter,
        args.runs_dir,
        state_mode=args.state_mode,
        compare_state=args.compare_state,
        allow_unsupported=args.allow_unsupported,
        fail_fast=args.fail_fast,
        comparator=getattr(args, "comparator", None),
        comparison_config=comp_cfg,
        tolerance=getattr(args, "tolerance", None),
        atol=args.atol,
        rtol=args.rtol,
        ignore_stride=args.ignore_stride,
        strict_layout=args.strict_layout,
        first_failure=args.first_failure,
    )
    if getattr(args, "json_summary", False):
        from inferref.agent.summary import summarize_report

        summary = summarize_report("scenario_run", report)
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
        return EXIT_OK if report["accepted"] else EXIT_FAIL

    _emit(
        report,
        f"Scenario run: {report['status'].upper()} "
        f"({sum(1 for step in report['steps'] if step['status'] == 'pass')}/"
        f"{len(report['steps'])} steps passed)",
        args.json,
    )
    return EXIT_OK if report["accepted"] else EXIT_FAIL


# -- export ----------------------------------------------------------------


def cmd_export(args: argparse.Namespace) -> int:
    package = _load(args.trace)
    payload = {
        "manifest": package.manifest.to_dict(),
        "graph": package.graph.to_dict(),
        "modules": [m.to_dict() for m in package.modules],
        "sources": [s.to_dict() for s in package.sources],
        "regions": [r.to_dict() for r in package.regions],
        "storages": [s.to_dict() for s in package.storages],
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
        _emit(
            {"status": "ok", "output": str(args.output)},
            f"Wrote {args.output}",
            getattr(args, "json", False),
        )
    else:
        print(text)
    return EXIT_OK


# -- parser ----------------------------------------------------------------


def _add_json(
    parser: argparse.ArgumentParser, *, allow_summary: bool = False
) -> None:
    if allow_summary:
        group = parser.add_mutually_exclusive_group()
        group.add_argument(
            "--json", action="store_true", help="emit machine-readable JSON output"
        )
        group.add_argument(
            "--json-summary",
            action="store_true",
            help="emit compact agent summary JSON",
        )
    else:
        parser.add_argument(
            "--json", action="store_true", help="emit machine-readable JSON output"
        )


def _add_layout_options(
    parser: argparse.ArgumentParser,
    *,
    ignore_help: str = "do not report stride/storage-offset differences",
    strict_help: str = "treat stride/storage-offset differences as failures",
) -> None:
    layout_group = parser.add_mutually_exclusive_group()
    layout_group.add_argument(
        "--ignore-stride",
        action="store_true",
        help=ignore_help,
    )
    layout_group.add_argument(
        "--strict-layout",
        action="store_true",
        help=strict_help,
    )


_NamespaceT = TypeVar("_NamespaceT")


class _InferRefArgumentParser(argparse.ArgumentParser):
    """Argument parser that preserves trace script args after ``--`` on Python 3.10."""

    @overload
    def parse_args(
        self,
        args: Iterable[str] | None = None,
        namespace: None = None,
    ) -> argparse.Namespace: ...

    @overload
    def parse_args(
        self,
        args: Iterable[str] | None,
        namespace: _NamespaceT,
    ) -> _NamespaceT: ...

    @overload
    def parse_args(
        self,
        *,
        namespace: _NamespaceT,
    ) -> _NamespaceT: ...

    def parse_args(
        self,
        args: Iterable[str] | None = None,
        namespace: Any = None,
    ) -> Any:
        raw = list(sys.argv[1:] if args is None else args)
        trace_tail: list[str] | None = None
        if raw and raw[0] == "trace" and "--" in raw:
            split = raw.index("--")
            trace_tail = raw[split + 1 :]
            raw = raw[:split]
        parsed = super().parse_args(raw, namespace)
        if trace_tail is not None:
            existing = list(getattr(parsed, "script_args", None) or ())
            parsed.script_args = [*existing, *trace_tail]
        return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = _InferRefArgumentParser(
        prog="inferref",
        description=(
            "Reference execution tracing, testcase extraction and numerical "
            "comparison for inference engine development."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"inferref {INFERREF_VERSION}",
        help="show program version and exit",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    # doctor
    p = sub.add_parser("doctor", help="diagnose InferRef and accelerator readiness")
    p.add_argument(
        "--device",
        default="auto",
        help="require a device such as cpu, cuda, cuda:1, xpu or metal (default: inventory)",
    )
    p.add_argument(
        "--frontend",
        choices=("auto", "pytorch", "mlx", "all"),
        default="auto",
        help=(
            "require installed frontend(s): auto reports available frontends "
            "(default), pytorch or mlx require that frontend, all requires both"
        ),
    )
    p.add_argument(
        "--verify-plugins",
        action="store_true",
        help="import and instantiate discovered detector plugins",
    )
    _add_json(p)
    p.set_defaults(func=cmd_doctor)

    # trace
    p = sub.add_parser(
        "trace",
        help="run a script and record a reference trace",
        epilog=(
            "Arguments for the traced script go after a '--' separator, e.g. "
            "inferref trace run.py -o trace/ -- --batch 4"
        ),
    )
    p.add_argument("script", help="Python script to execute under tracing")
    # nargs="*" rather than REMAINDER: REMAINDER would swallow every option
    # after `script`, so `-o` would never reach this parser. With "*", argparse's
    # built-in `--` separator passes trailing arguments through to the script.
    p.add_argument(
        "script_args",
        nargs="*",
        help="arguments passed to the script (place them after '--')",
    )
    p.add_argument("-o", "--output", default="trace/", help="output trace directory")
    p.add_argument("--scope", help="only trace operators under this module path")
    p.add_argument(
        "--exclude",
        action="append",
        help="skip operators under this module path (repeatable)",
    )
    p.add_argument(
        "--capture-tensors",
        default="metadata",
        choices=[
            "none",
            "metadata",
            "metadata-only",
            "hash",
            "hash-only",
            "outputs",
            "selected",
            "all",
            "full",
        ],
        help="tensor payload capture policy (default: metadata)",
    )
    p.add_argument(
        "--device",
        default="auto",
        help="manifest device override; auto infers from observed tensors",
    )
    p.add_argument(
        "--max-ops", type=int, help="stop recording after this many operators"
    )
    p.add_argument(
        "--max-capture-elements",
        type=int,
        default=0,
        help="skip payloads larger than this many elements (0 = no limit)",
    )
    p.add_argument(
        "--no-source-map", action="store_true", help="disable source mapping"
    )
    p.add_argument(
        "--semantic-analysis",
        action="store_true",
        help=(
            "detect semantic regions after tracing; off by default so "
            "physical tracing stays usable without it"
        ),
    )
    p.add_argument(
        "--embed-source-text",
        action="store_true",
        help="embed source code lines in the trace package (off by default)",
    )
    p.add_argument(
        "--path-mode",
        default="relative",
        choices=["absolute", "relative", "redacted"],
        help="how to record source file paths in the trace (default: relative)",
    )
    p.add_argument(
        "--model-name", default="unknown", help="model name for the manifest"
    )
    p.add_argument("--seed", type=int, help="seed torch RNG and record it")
    _add_json(p)
    p.set_defaults(func=cmd_trace)

    # inspect
    p = sub.add_parser("inspect", help="print a trace's operators, tensors and sources")
    p.add_argument("trace", help="trace package directory")
    p.add_argument(
        "-v", "--verbose", action="store_true", help="show layout and alias detail"
    )
    p.add_argument("--limit", type=int, help="show at most this many operators")
    p.add_argument("--module", help="only show operators under this module path")
    p.add_argument("--operator", help="only show this canonical operator name")
    p.add_argument("--tensor", type=int, help="show detail for one tensor value id")
    p.add_argument("--no-sources", action="store_true", help="hide source locations")
    _add_json(p)
    p.set_defaults(func=cmd_inspect)

    # analyze
    p = sub.add_parser("analyze", help="summarise operator and region coverage")
    p.add_argument("trace", help="trace package directory")
    p.add_argument("--top", type=int, default=15, help="how many operators to list")
    _add_json(p)
    p.set_defaults(func=cmd_analyze)

    # validate
    p = sub.add_parser(
        "validate", help="validate Trace IR package structure and invariants"
    )
    p.add_argument("trace", help="trace package directory")
    _add_json(p)
    p.set_defaults(func=cmd_validate)

    # compare
    p = sub.add_parser("compare", help="compare reference and engine outputs")
    p.add_argument("--quantization-mode", choices=("dequantized", "raw_codes"),
                   help="trace-only quantized comparison domain (default: dequantized)")
    p.add_argument("reference", help="reference trace or testcase directory")
    p.add_argument("actual", help="engine trace or engine output directory")
    p.add_argument(
        "--first-failure",
        action="store_true",
        help="stop at the earliest divergence (default: off, compares all outputs)",
    )
    p.add_argument("--comparator", help="comparator ID (default: tensor/numeric/v1)")
    p.add_argument(
        "--comparison-config",
        help="JSON string or file path for comparator configuration",
    )
    p.add_argument("--atol", type=float, help="absolute tolerance override")
    p.add_argument("--rtol", type=float, help="relative tolerance override")
    p.add_argument(
        "--tolerance", help="JSON file specifying per-dtype numerical tolerances"
    )
    _add_layout_options(
        p,
        ignore_help="do not report stride/storage-offset differences at all",
        strict_help=(
            "treat stride/storage-offset differences as failures; off by default "
            "because a fused engine need not reproduce the reference layout"
        ),
    )
    p.add_argument(
        "-v", "--verbose", action="store_true", help="list every compared tensor"
    )
    _add_json(p, allow_summary=True)
    p.set_defaults(func=cmd_compare)

    # testcase
    p = sub.add_parser("testcase", help="extract and deduplicate testcases")
    p.set_defaults(_group_parser=p)
    tsub = p.add_subparsers(dest="testcase_command", metavar="<subcommand>")

    q = tsub.add_parser("extract", help="extract a standalone testcase")
    q.add_argument("trace", help="trace package directory")
    selection = q.add_mutually_exclusive_group()
    selection.add_argument("--op", type=int, help="operator id to extract")
    selection.add_argument("--region", help="region name or id to extract")
    q.add_argument("-o", "--output", required=True, help="output testcase directory")
    q.add_argument(
        "--name", help="testcase name (defaults to the operator/region name)"
    )
    q.add_argument(
        "--input-names",
        help="comma-separated names for the boundary inputs, e.g. query,key,cos,sin",
    )
    q.add_argument(
        "--output-names",
        help="comma-separated names for the boundary outputs, e.g. q_embed,k_embed",
    )
    q.add_argument(
        "--contract",
        action="append",
        help="versioned executable contract (v0.2 allows exactly one)",
    )
    q.add_argument(
        "--force",
        action="store_true",
        help="atomically replace an existing testcase output directory",
    )
    _add_json(q)
    q.set_defaults(func=cmd_testcase_extract)

    q = tsub.add_parser(
        "dedup", help="group operators by unique input/output signatures"
    )
    q.add_argument("trace", help="trace package directory")
    q.add_argument("--operator", help="restrict to one canonical operator name")
    q.add_argument("--limit", type=int, default=20, help="how many signatures to show")
    _add_json(q)
    q.set_defaults(func=cmd_testcase_dedup)

    # contract
    p = sub.add_parser(
        "contract",
        help="inspect executable contracts and validate contract files",
    )
    p.set_defaults(_group_parser=p)
    csub = p.add_subparsers(dest="contract_command", metavar="<subcommand>")

    q = csub.add_parser(
        "list", help="list built-in and discovered plugin contracts"
    )
    _add_json(q)
    q.set_defaults(func=cmd_contract_list)

    q = csub.add_parser("show", help="show one resolved executable contract")
    q.add_argument("id", help="versioned contract ID, e.g. swiglu/fused/v1")
    _add_json(q)
    q.set_defaults(func=cmd_contract_show)

    q = csub.add_parser(
        "validate", help="validate a .contract.json schema file (no entry points)"
    )
    q.add_argument("path", help="contract JSON file")
    _add_json(q)
    q.set_defaults(func=cmd_contract_validate)

    # comparator
    p = sub.add_parser(
        "comparator",
        help="inspect comparison plugins and registry",
    )
    p.set_defaults(_group_parser=p)
    csub = p.add_subparsers(dest="comparator_command", metavar="<subcommand>")

    q = csub.add_parser(
        "list", help="list built-in and discovered comparator plugins"
    )
    _add_json(q)
    q.set_defaults(func=cmd_comparator_list)

    q = csub.add_parser("show", help="show one resolved comparator plugin")
    q.add_argument("id", help="versioned comparator ID, e.g. tensor/numeric/v1")
    _add_json(q)
    q.set_defaults(func=cmd_comparator_show)

    # adapter
    p = sub.add_parser(
        "adapter", help="scaffold engine adapter projects from testcases"
    )
    p.set_defaults(_group_parser=p)
    asub = p.add_subparsers(dest="adapter_command", metavar="<subcommand>")

    q = asub.add_parser(
        "scaffold",
        help="generate a compilable adapter project from one testcase",
    )
    q.add_argument("testcase", help="standalone testcase directory")
    q.add_argument(
        "--language",
        choices=["cpp"],
        default="cpp",
        help="generated language (default: cpp)",
    )
    q.add_argument(
        "-o",
        "--output",
        default="adapter/",
        help="output directory (default: adapter/)",
    )
    q.add_argument(
        "--runtime-bridge",
        action="store_true",
        help=(
            "generate a runtime bridge that delegates to a DebugInvoke "
            "callback instead of a RunYourEngine function"
        ),
    )
    _add_json(q)
    q.set_defaults(func=cmd_adapter_scaffold)

    # region
    p = sub.add_parser("region", help="create and list reference regions")
    p.set_defaults(_group_parser=p)
    rsub = p.add_subparsers(dest="region_command", metavar="<subcommand>")

    q = rsub.add_parser("list", help="list regions")
    q.add_argument("trace", help="trace package directory")
    q.add_argument(
        "--details",
        action="store_true",
        help="show detailed boundary and reproducibility metrics",
    )
    _add_json(q)
    q.set_defaults(func=cmd_region_list)

    q = rsub.add_parser(
        "recommend",
        help="score and rank regions deterministically for engine extraction",
    )
    q.add_argument("trace", help="trace package directory")
    q.add_argument("--top", type=int, help="show at most this many recommendations")
    q.add_argument(
        "--min-score", type=int, help="only show regions with score >= min-score"
    )
    _add_json(q)
    q.set_defaults(func=cmd_region_recommend)

    q = rsub.add_parser("create", help="create a region")
    q.add_argument("trace", help="trace package directory")
    q.add_argument("--name", required=True, help="region name")
    q.add_argument("--from-op", type=int, help="first operator id (inclusive)")
    q.add_argument("--to-op", type=int, help="last operator id (inclusive)")
    q.add_argument("--module", help="create from a module boundary")
    q.add_argument("--source-function", help="create from a source function boundary")
    q.add_argument("--semantic", help="semantic label, e.g. RoPE")
    q.add_argument("--engine-op", help="engine kernel name this region maps to")
    _add_json(q)
    q.set_defaults(func=cmd_region_create)

    q = rsub.add_parser("delete", help="delete a region")
    q.add_argument("trace", help="trace package directory")
    q.add_argument("name", help="region name or id")
    _add_json(q)
    q.set_defaults(func=cmd_region_delete)

    q = rsub.add_parser(
        "detect",
        help="detect semantic regions automatically",
        description=(
            "Recognise Linear / RMSNorm / RoPE / Attention and friends from the "
            "module hierarchy and source functions already recorded in the trace, "
            "and turn each invocation into a region."
        ),
    )
    q.add_argument("trace", help="trace package directory")
    q.add_argument(
        "--dry-run",
        action="store_true",
        help="list what would be created, write nothing",
    )
    q.add_argument(
        "--min-confidence",
        type=float,
        default=CONFIDENCE_FLOOR,
        help=(
            "drop detections below this confidence (1.0 deterministic, "
            "0.90-0.99 very strong, 0.70-0.89 likely)"
        ),
    )
    q.add_argument(
        "--detector",
        action="append",
        help=f"only run this detector (repeatable); available: {', '.join(detector_names())}",
    )
    q.add_argument(
        "--replace",
        action="store_true",
        help="discard existing semantic regions and annotations first",
    )
    q.add_argument(
        "-v", "--verbose", action="store_true", help="show why each was detected"
    )
    _add_json(q)
    q.set_defaults(func=cmd_region_detect)

    # agent
    p = sub.add_parser(
        "agent",
        help="stable JSON workflow for coding agents and MCP hosts",
    )
    p.set_defaults(_group_parser=p)
    asub = p.add_subparsers(dest="agent_command", metavar="<subcommand>")

    q = asub.add_parser(
        "capabilities", help="discover the Agent protocol and operations"
    )
    _add_json(q)
    q.set_defaults(func=cmd_agent_capabilities)

    q = asub.add_parser("context", help="summarise a trace or testcase for an agent")
    q.add_argument("artifact", help="trace or testcase directory")
    _add_json(q)
    q.set_defaults(func=cmd_agent_context)

    q = asub.add_parser("extract", help="extract a portable operator/region testcase")
    q.add_argument("trace", help="trace package directory")
    selection = q.add_mutually_exclusive_group(required=True)
    selection.add_argument("--op", type=int, help="operator id to extract")
    selection.add_argument("--region", help="region name or id to extract")
    q.add_argument("-o", "--output", required=True, help="output testcase directory")
    q.add_argument("--name", help="testcase name")
    q.add_argument("--input-names", help="comma-separated boundary input names")
    q.add_argument("--output-names", help="comma-separated boundary output names")
    q.add_argument("--contract", action="append", help="versioned executable contract")
    _add_json(q)
    q.set_defaults(func=cmd_agent_extract)

    q = asub.add_parser("compare", help="compare engine outputs with a testcase")
    q.add_argument("testcase", help="standalone testcase directory")
    q.add_argument("engine_output", help="engine output directory")
    _add_agent_compare_options(q)
    _add_json(q, allow_summary=True)
    q.set_defaults(func=cmd_agent_compare)

    q = asub.add_parser(
        "run",
        help="execute a trusted engine adapter and compare its output",
    )
    q.add_argument("testcase", help="standalone testcase directory")
    q.add_argument("--adapter", required=True, help="trusted adapter JSON file")
    q.add_argument(
        "--runs-dir",
        default="inferref-runs",
        help="parent directory for fresh per-run outputs",
    )
    _add_agent_compare_options(q)
    _add_json(q, allow_summary=True)
    q.set_defaults(func=cmd_agent_run)

    q = asub.add_parser(
        "run_scenario",
        help="execute a stateful scenario chain through one engine adapter",
    )
    q.add_argument("scenario", help="scenario root directory")
    q.add_argument("--adapter", required=True, help="trusted adapter JSON file")
    q.add_argument(
        "--runs-dir",
        default="inferref-runs",
        help="parent directory for fresh per-run outputs",
    )
    q.add_argument(
        "--state-mode",
        default="reference",
        choices=["reference", "engine"],
        help="fill state slots from reference or engine outputs (default: reference)",
    )
    q.add_argument(
        "--compare-state",
        action="store_true",
        help="compare engine-produced state against reference state in engine mode",
    )
    _add_agent_compare_options(q)
    _add_json(q, allow_summary=True)
    q.set_defaults(func=cmd_agent_run_scenario)

    q = asub.add_parser(
        "evaluate",
        help="run a manual blind repair benchmark with external coding Agents",
    )
    q.add_argument("benchmark", help="InferRef Agent evaluation v0.2 manifest")
    q.add_argument(
        "--agents",
        default="codex,claude",
        help="comma-separated configured Agent drivers (default: codex,claude)",
    )
    q.add_argument(
        "--report-dir",
        required=True,
        help="fresh host-side report directory",
    )
    q.add_argument(
        "--claude-settings",
        help="local Claude Code settings override (path and contents are not reported)",
    )
    q.add_argument(
        "--claude-model",
        help="Claude Code model override, useful with a custom provider settings file",
    )
    q.add_argument(
        "--codex-model",
        help="Codex model override",
    )
    q.add_argument(
        "--codex-config",
        help=(
            "JSON object of Codex -c key/value overrides for an isolated model gateway; "
            "values are passed without a shell"
        ),
    )
    q.add_argument(
        "--arm",
        action=_ArmListAction,
        default=["inferref_full"],
        metavar="ARM",
        help=(
            "repeatable or comma-separated ablation arms: inferref_full, "
            "inferref_status_only, no_inferref (default: inferref_full)"
        ),
    )
    q.add_argument(
        "--repeats",
        type=_positive_int,
        default=1,
        metavar="N",
        help="fresh isolated trials per (agent, arm) cell (default: 1)",
    )
    q.add_argument(
        "--randomize-order",
        action="store_true",
        default=False,
        help="shuffle trial execution order with the frozen deterministic seed",
    )
    q.add_argument(
        "--diagnostic-mode",
        action=_DiagnosticModeAction,
        choices=("full", "status_only"),
        default="full",
        help=(
            "full returns tensor metrics and first-failure coordinates; "
            "status_only returns PASS/FAIL status without element-level diagnostics; "
            "must agree with --arm when both are supplied"
        ),
    )
    q.add_argument(
        "--public-attestation",
        help=(
            "write a fresh formal attestation outside the private report directory; "
            "runs an isolated built-in Agent worker and requires bound, unchanged evidence"
        ),
    )
    _add_json(q)
    q.set_defaults(
        func=cmd_agent_evaluate,
        diagnostic_mode_supplied=False,
        arm_supplied=False,
    )

    # Agent alignment subcommands
    from inferref.cli.align import (
        add_align_init_arguments,
        add_align_narrow_arguments,
        add_align_note_arguments,
        add_align_plan_arguments,
        add_align_report_arguments,
        add_align_run_arguments,
        add_align_status_arguments,
        add_align_summary_arguments,
        register_align_subparsers,
    )

    register_align_subparsers(asub, name="align", aliases=("alignment",))

    # Legacy flat agent alignment_* aliases (hidden from primary agent --help)
    q = asub.add_parser(
        "alignment_init",
        description="Deprecated alias for 'inferref agent align init' (agent envelope).",
    )
    add_align_init_arguments(q, include_scenario=False, include_json=False)
    _add_json(q)
    q.set_defaults(func=cmd_agent_alignment_init)

    q = asub.add_parser(
        "alignment_plan",
        description="Deprecated alias for 'inferref agent align plan' (agent envelope).",
    )
    add_align_plan_arguments(q, include_json=False)
    _add_json(q)
    q.set_defaults(func=cmd_agent_alignment_plan)

    q = asub.add_parser(
        "alignment_run",
        description="Deprecated alias for 'inferref agent align run' (agent envelope).",
    )
    add_align_run_arguments(
        q, require_adapter=True, include_subject=False, include_json=False
    )
    _add_json(q)
    q.set_defaults(func=cmd_agent_alignment_run)

    q = asub.add_parser(
        "alignment_status",
        description="Deprecated alias for 'inferref agent align status' (agent envelope).",
    )
    add_align_status_arguments(q, include_json=False)
    _add_json(q)
    q.set_defaults(func=cmd_agent_alignment_status)

    q = asub.add_parser(
        "alignment_summary",
        description="Deprecated alias for 'inferref agent align summary' (agent envelope).",
    )
    add_align_summary_arguments(q, include_json=False)
    _add_json(q)
    q.set_defaults(func=cmd_agent_alignment_summary)

    q = asub.add_parser(
        "alignment_narrow",
        description="Deprecated alias for 'inferref agent align narrow' (agent envelope).",
    )
    add_align_narrow_arguments(q, include_json=False)
    _add_json(q)
    q.set_defaults(func=cmd_agent_alignment_narrow)

    q = asub.add_parser(
        "alignment_note",
        description="Deprecated alias for 'inferref agent align note' (agent envelope).",
    )
    add_align_note_arguments(q, default_author="agent", include_json=False)
    _add_json(q)
    q.set_defaults(func=cmd_agent_alignment_note)

    q = asub.add_parser(
        "alignment_report",
        description="Deprecated alias for 'inferref agent align report' (agent envelope).",
    )
    add_align_report_arguments(q, include_json=False)
    _add_json(q)
    q.set_defaults(func=cmd_agent_alignment_report)

    # suite
    p = sub.add_parser("suite", help="validate and run testcase suites")
    p.set_defaults(_group_parser=p)
    ssub = p.add_subparsers(dest="suite_command", metavar="<subcommand>")
    q = ssub.add_parser(
        "validate", help="validate a suite and all referenced testcases"
    )
    q.add_argument("suite", help="suite JSON manifest")
    q.add_argument(
        "--allow-nonreproducible",
        action="store_true",
        help="accept schema-valid suites with non-reproducible cases for inventory",
    )
    _add_json(q)
    q.set_defaults(func=cmd_suite_validate)

    q = ssub.add_parser(
        "run", help="run every testcase through one or more engine adapters"
    )
    q.add_argument("suite", help="suite JSON manifest")
    q.add_argument(
        "--adapter",
        required=True,
        action="append",
        help="engine adapter JSON; repeat to build a case-by-engine matrix",
    )
    q.add_argument("--runs-dir", required=True, help="output directory for case runs")
    q.add_argument(
        "--allow-unsupported",
        action="store_true",
        help="accept capability-declared unsupported cases for inventory runs",
    )
    q.add_argument(
        "--fail-fast",
        action="store_true",
        help="stop on the first cell configuration/infrastructure exception",
    )
    q.add_argument("--comparator", help="comparator plugin ID override")
    q.add_argument(
        "--comparison-config",
        help="JSON string or file path for comparator configuration",
    )
    q.add_argument("--tolerance", help="JSON file with per-dtype tolerances")
    q.add_argument("--atol", type=float, help="absolute tolerance override")
    q.add_argument("--rtol", type=float, help="relative tolerance override")
    _add_layout_options(q)
    _add_json(q, allow_summary=True)
    q.set_defaults(func=cmd_suite_run)

    q = ssub.add_parser("report", help="render a suite run as static HTML and JSON")
    q.add_argument("run", help="inferref-suite-run JSON")
    q.add_argument("--output", required=True, help="output HTML path")
    _add_json(q)
    q.set_defaults(func=cmd_suite_report)

    # scenario
    p = sub.add_parser(
        "scenario",
        help="validate and run ordered chains of testcases with state binding",
    )
    p.set_defaults(_group_parser=p)
    ssub = p.add_subparsers(dest="scenario_command", metavar="<subcommand>")
    q = ssub.add_parser(
        "validate",
        help="validate a scenario manifest and every referenced testcase",
    )
    q.add_argument("scenario", help="scenario root directory")
    q.add_argument(
        "--allow-nonreproducible",
        action="store_true",
        help="accept schema-valid scenarios with non-reproducible steps",
    )
    _add_json(q)
    q.set_defaults(func=cmd_scenario_validate)

    q = ssub.add_parser(
        "run",
        help="execute a scenario step chain through one engine adapter",
    )
    q.add_argument("scenario", help="scenario root directory")
    q.add_argument("--adapter", required=True, help="trusted adapter JSON file")
    q.add_argument("--runs-dir", required=True, help="output directory for scenario runs")
    q.add_argument(
        "--state-mode",
        default="reference",
        choices=["reference", "engine"],
        help="fill state slots from reference or engine outputs (default: reference)",
    )
    q.add_argument(
        "--compare-state",
        action="store_true",
        help="compare engine-produced state against reference state in engine mode",
    )
    q.add_argument(
        "--allow-unsupported",
        action="store_true",
        help="accept fully or partially unsupported scenario runs for inventory",
    )
    q.add_argument(
        "--fail-fast",
        action="store_true",
        help="raise on the first unexpected infrastructure exception",
    )
    q.add_argument("--comparator", help="comparator plugin ID override")
    q.add_argument(
        "--comparison-config",
        help="JSON string or file path for comparator configuration",
    )
    q.add_argument("--tolerance", help="JSON file with per-dtype tolerances")
    q.add_argument("--atol", type=float, help="absolute tolerance override")
    q.add_argument("--rtol", type=float, help="relative tolerance override")
    _add_layout_options(q)
    q.add_argument(
        "--all-failures",
        dest="first_failure",
        action="store_false",
        help="compare all outputs instead of stopping at the first failure (default: off, early stop enabled)",
    )
    q.add_argument(
        "--first-failure",
        dest="first_failure",
        action="store_true",
        help="stop at the earliest divergence (default: on)",
    )
    q.set_defaults(first_failure=True)
    _add_json(q, allow_summary=True)
    q.set_defaults(func=cmd_scenario_run)

    # export
    p = sub.add_parser("export", help="export a trace as a single JSON document")
    p.add_argument("trace", help="trace package directory")
    p.add_argument("-o", "--output", help="write to this file instead of stdout")
    _add_json(p)
    p.set_defaults(func=cmd_export)

    # align
    register_align_subparsers(sub, name="align", aliases=("alignment",))

    return parser


def _add_agent_compare_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--comparator", help="comparator plugin ID override")
    parser.add_argument(
        "--comparison-config",
        help="JSON string or file path for comparator configuration",
    )
    parser.add_argument("--atol", type=float, help="absolute tolerance override")
    parser.add_argument("--rtol", type=float, help="relative tolerance override")
    _add_layout_options(parser)
    parser.add_argument(
        "--all-failures",
        dest="first_failure",
        action="store_false",
        help="compare all outputs instead of stopping at the first failure (default: off, early stop enabled)",
    )
    parser.add_argument(
        "--first-failure",
        dest="first_failure",
        action="store_true",
        help="stop at the earliest divergence (default: on)",
    )
    parser.set_defaults(first_failure=True)


def main(argv: Sequence[str] | None = None) -> int:
    # Spec references (§) and model paths may be non-ASCII; the Windows console
    # defaults to a codepage that cannot encode them.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):  # pragma: no cover - exotic streams
                pass

    parser = build_parser()
    args = parser.parse_args(argv)

    if not getattr(args, "func", None):
        # A bare group like `inferref testcase` — show that group's help.
        target_parser = getattr(args, "_group_parser", parser)
        target_parser.print_help()
        return EXIT_USAGE

    try:
        return args.func(args)
    except BrokenPipeError:  # pragma: no cover - piping into head
        return EXIT_OK
    except (OSError, ValueError) as exc:
        return emit_cli_error(
            str(exc),
            args=args,
            exc_type=type(exc).__name__,
            exit_code=EXIT_USAGE,
        )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
