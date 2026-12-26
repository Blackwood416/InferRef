from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from inferref.agent.adapter import execute_adapter
from inferref.agent.executor import (
    PreparedExecution,
    execute_adapter_batch,
    prepare_adapter_execution,
)
from inferref.agent.protocol import AgentProtocolError, EngineAdapter
from inferref.agent.run_record import write_run_record
from inferref.compare.compare import compare_testcase
from inferref.ir.paths import PathBoundaryError, resolve_contained_path
from inferref.scenario import run_scenario
from inferref.suite.paths import artifact_key
from inferref.suite.schema import Suite, SuiteCase, SuiteError, load_suite
from inferref.testcase.validate import TestcaseValidationResult, require_valid_testcase

AdapterInput = str | Path | EngineAdapter

_BATCH_ITEM_ID_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")
_BATCH_TRUSTED_STATUSES = frozenset({"pass", "failed"})


def _batch_item_id(index: int, case_id: str) -> str:
    return f"{index}-{_BATCH_ITEM_ID_UNSAFE.sub('-', case_id)}"


def _infrastructure_error_result(
    engine: EngineAdapter, testcase: Path, exc: Exception
) -> dict[str, Any]:
    return {
        "run_id": None,
        "adapter": engine.to_dict(),
        "testcase": str(testcase),
        "requirements": None,
        "capability_status": "error",
        "status": "infrastructure_error",
        "execution": None,
        "comparison": None,
        "error": {
            "type": type(exc).__name__,
            "message": str(exc),
        },
    }


def _get_validated_testcase(
    testcase: Path,
    cache: dict[Path, TestcaseValidationResult | Exception],
) -> TestcaseValidationResult:
    resolved = Path(testcase).resolve()
    cached = cache.get(resolved)
    if cached is not None:
        if isinstance(cached, Exception):
            raise cached
        return cached
    try:
        validation = require_valid_testcase(resolved)
    except (AgentProtocolError, OSError, ValueError) as exc:
        cache[resolved] = exc
        raise
    cache[resolved] = validation
    return validation


def _finalize_batch_item(
    engine: EngineAdapter,
    prepared: PreparedExecution,
    batch_item: dict[str, Any],
    batch: dict[str, Any],
) -> dict[str, Any]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_id = f"{stamp}-{uuid.uuid4().hex[:8]}"
    output_path = Path(batch_item["output_dir"])
    execution: dict[str, Any] = {
        "status": "completed",
        "exit_code": batch_item["exit_code"],
        "batch_manifest": batch["manifest"],
        "batch_output": batch["batch_output"],
        "output_dir": batch_item["output_dir"],
    }
    if batch_item.get("error"):
        execution["error"] = batch_item["error"]
    result: dict[str, Any] = {
        "run_id": run_id,
        "adapter": engine.to_dict(),
        "testcase": str(prepared.testcase_path),
        "output": str(output_path),
        "execution": execution,
        "comparison": None,
        "effective_comparison": prepared.effective_comparison.to_dict(),
        "requirements": prepared.requirements,
        "capability_status": prepared.capability_status,
    }
    if batch_item["status"] != "passed" or batch_item["exit_code"] != 0:
        result["status"] = "execution_error"
    else:
        try:
            report = compare_testcase(
                prepared.testcase_path,
                output_path,
                effective_comparison=prepared.effective_comparison,
                first_failure=True,
                validated_testcase=prepared.validation,
            )
            rep_dict = report.to_dict()
            result["comparison"] = rep_dict
            if rep_dict.get("comparator"):
                result["comparator"] = rep_dict["comparator"]
            result["status"] = (
                "pass"
                if report.status == "pass"
                else ("error" if report.status == "error" else "mismatch")
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            result.update(
                status="comparison_error",
                comparison={"status": "error", "message": str(exc)},
            )
    write_run_record(output_path, result)
    return result


def _resolve_case_root(root: Path, adapter_id: str, case_id: str) -> tuple[Path, Path]:
    try:
        adapter_root = resolve_contained_path(
            root,
            artifact_key(adapter_id, fallback="adapter"),
            kind="suite adapter output",
        )
        case_root = resolve_contained_path(
            adapter_root,
            artifact_key(case_id, fallback="case"),
            kind=f"suite case {case_id!r} output",
        )
    except PathBoundaryError as exc:  # defensive: keys are single components
        raise SuiteError(str(exc)) from exc
    return adapter_root, case_root


def _run_case_sequential(
    case: SuiteCase,
    engine: EngineAdapter,
    case_root: Path,
    *,
    allow_unsupported: bool,
    fail_fast: bool,
    comparator: str | None,
    comparison_config: dict[str, Any] | None,
    tolerance: str | Path | dict[str, Any] | None,
    atol: float | None,
    rtol: float | None,
    ignore_stride: bool,
    strict_layout: bool,
    validation_cache: dict[Path, TestcaseValidationResult | Exception],
    validated_testcase: TestcaseValidationResult | None = None,
) -> dict[str, Any]:
    try:
        if case.kind == "scenario":
            return run_scenario(
                case.testcase,
                engine,
                case_root,
                allow_unsupported=allow_unsupported,
                comparator=comparator,
                comparison_config=comparison_config,
                tolerance=tolerance,
                atol=atol,
                rtol=rtol,
                ignore_stride=ignore_stride,
                strict_layout=strict_layout,
            )
        validation = (
            validated_testcase
            if validated_testcase is not None
            else _get_validated_testcase(case.testcase, validation_cache)
        )
        return execute_adapter(
            case.testcase,
            engine,
            case_root,
            suite_spec=case.comparison,
            comparator=comparator,
            comparison_config=comparison_config,
            tolerance=tolerance,
            atol=atol,
            rtol=rtol,
            ignore_stride=ignore_stride,
            strict_layout=strict_layout,
            validated_testcase=validation,
        )
    except (AgentProtocolError, OSError, ValueError) as exc:
        if fail_fast:
            raise
        return _infrastructure_error_result(engine, case.testcase, exc)


def _run_adapter_batched(
    loaded: Suite,
    adapter_id: str,
    engine: EngineAdapter,
    root: Path,
    *,
    allow_unsupported: bool,
    comparator: str | None,
    comparison_config: dict[str, Any] | None,
    tolerance: str | Path | dict[str, Any] | None,
    atol: float | None,
    rtol: float | None,
    ignore_stride: bool,
    strict_layout: bool,
    validation_cache: dict[Path, TestcaseValidationResult | Exception],
) -> list[dict[str, Any]]:
    adapter_results: list[dict[str, Any] | None] = [None] * len(loaded.cases)
    batch_candidates: list[tuple[int, SuiteCase, Path, PreparedExecution]] = []
    adapter_root: Path | None = None

    for case_idx, case in enumerate(loaded.cases):
        resolved_adapter_root, case_root = _resolve_case_root(root, adapter_id, case.id)
        adapter_root = resolved_adapter_root
        if case.kind == "scenario":
            adapter_results[case_idx] = _run_case_sequential(
                case,
                engine,
                case_root,
                allow_unsupported=allow_unsupported,
                fail_fast=False,
                comparator=comparator,
                comparison_config=comparison_config,
                tolerance=tolerance,
                atol=atol,
                rtol=rtol,
                ignore_stride=ignore_stride,
                strict_layout=strict_layout,
                validation_cache=validation_cache,
            )
            continue

        try:
            validation = _get_validated_testcase(case.testcase, validation_cache)
            prepared = prepare_adapter_execution(
                case.testcase,
                engine,
                suite_spec=case.comparison,
                comparator=comparator,
                comparison_config=comparison_config,
                tolerance=tolerance,
                atol=atol,
                rtol=rtol,
                ignore_stride=ignore_stride,
                strict_layout=strict_layout,
                validated_testcase=validation,
            )
        except (AgentProtocolError, OSError, ValueError) as exc:
            adapter_results[case_idx] = _infrastructure_error_result(
                engine, case.testcase, exc
            )
            continue

        if isinstance(prepared, dict):
            adapter_results[case_idx] = prepared
        else:
            batch_candidates.append((case_idx, case, case_root, prepared))

    if len(batch_candidates) >= 2 and adapter_root is not None:
        items = [
            (_batch_item_id(index, case.id), prepared.testcase_path)
            for index, (_, case, _, prepared) in enumerate(batch_candidates)
        ]
        batch: dict[str, Any] | None = None
        try:
            batch = execute_adapter_batch(items, engine, adapter_root)
        except (AgentProtocolError, OSError, ValueError):
            batch = None

        if (
            batch is not None
            and batch["status"] in _BATCH_TRUSTED_STATUSES
            and len(batch["results"]) == len(batch_candidates)
        ):
            for (case_idx, _, _, prepared), batch_item in zip(
                batch_candidates, batch["results"], strict=True
            ):
                adapter_results[case_idx] = _finalize_batch_item(
                    engine, prepared, batch_item, batch
                )
            batch_candidates = []

    for case_idx, case, case_root, prepared in batch_candidates:
        adapter_results[case_idx] = _run_case_sequential(
            case,
            engine,
            case_root,
            allow_unsupported=allow_unsupported,
            fail_fast=False,
            comparator=comparator,
            comparison_config=comparison_config,
            tolerance=tolerance,
            atol=atol,
            rtol=rtol,
            ignore_stride=ignore_stride,
            strict_layout=strict_layout,
            validation_cache=validation_cache,
            validated_testcase=prepared.validation,
        )

    return [result for result in adapter_results if result is not None]


def _load_adapters(adapter: AdapterInput | Sequence[AdapterInput]) -> tuple[EngineAdapter, ...]:
    raw = adapter if isinstance(adapter, Sequence) and not isinstance(adapter, (str, bytes, Path)) else (adapter,)
    loaded = tuple(item if isinstance(item, EngineAdapter) else EngineAdapter.load(item) for item in raw)
    if not loaded:
        raise ValueError("suite run requires at least one adapter")
    return loaded


def _adapter_ids(adapters: tuple[EngineAdapter, ...]) -> tuple[str, ...]:
    result: list[str] = []
    used: set[str] = set()
    for index, adapter in enumerate(adapters, 1):
        base = re.sub(r"[^a-zA-Z0-9_.-]+", "-", adapter.name).strip("-.") or f"adapter-{index}"
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}-{suffix}"
            suffix += 1
        used.add(candidate)
        result.append(candidate)
    return tuple(result)


def run_suite(
    suite: str | Path | Suite,
    adapter: AdapterInput | Sequence[AdapterInput],
    runs_dir: str | Path,
    *,
    allow_unsupported: bool = False,
    fail_fast: bool = False,
    comparator: str | None = None,
    comparison_config: dict[str, Any] | None = None,
    tolerance: str | Path | dict[str, Any] | None = None,
    atol: float | None = None,
    rtol: float | None = None,
    ignore_stride: bool = False,
    strict_layout: bool = False,
) -> dict[str, Any]:
    """Run each testcase against one or more adapters and write a matrix report."""

    loaded = load_suite(suite) if not isinstance(suite, Suite) else suite
    engines = _load_adapters(adapter)
    adapter_ids = _adapter_ids(engines)
    root = Path(runs_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    cases: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    validation_cache: dict[Path, TestcaseValidationResult | Exception] = {}

    results_matrix: list[list[dict[str, Any]]] = [
        [] for _ in range(len(loaded.cases))
    ]
    if fail_fast:
        for case_idx, case in enumerate(loaded.cases):
            for adapter_id, engine in zip(adapter_ids, engines, strict=True):
                _, case_root = _resolve_case_root(root, adapter_id, case.id)
                result = _run_case_sequential(
                    case,
                    engine,
                    case_root,
                    allow_unsupported=allow_unsupported,
                    fail_fast=True,
                    comparator=comparator,
                    comparison_config=comparison_config,
                    tolerance=tolerance,
                    atol=atol,
                    rtol=rtol,
                    ignore_stride=ignore_stride,
                    strict_layout=strict_layout,
                    validation_cache=validation_cache,
                )
                results_matrix[case_idx].append(result)
    else:
        for adapter_id, engine in zip(adapter_ids, engines, strict=True):
            if engine.supports_batch_execution:
                adapter_results = _run_adapter_batched(
                    loaded,
                    adapter_id,
                    engine,
                    root,
                    allow_unsupported=allow_unsupported,
                    comparator=comparator,
                    comparison_config=comparison_config,
                    tolerance=tolerance,
                    atol=atol,
                    rtol=rtol,
                    ignore_stride=ignore_stride,
                    strict_layout=strict_layout,
                    validation_cache=validation_cache,
                )
            else:
                adapter_results = []
                for case in loaded.cases:
                    _, case_root = _resolve_case_root(root, adapter_id, case.id)
                    adapter_results.append(
                        _run_case_sequential(
                            case,
                            engine,
                            case_root,
                            allow_unsupported=allow_unsupported,
                            fail_fast=False,
                            comparator=comparator,
                            comparison_config=comparison_config,
                            tolerance=tolerance,
                            atol=atol,
                            rtol=rtol,
                            ignore_stride=ignore_stride,
                            strict_layout=strict_layout,
                            validation_cache=validation_cache,
                        )
                    )
            for case_idx, result in enumerate(adapter_results):
                results_matrix[case_idx].append(result)

    for case_idx, case in enumerate(loaded.cases):
        results: list[dict[str, Any]] = []
        for adapter_id, engine, result in zip(
            adapter_ids, engines, results_matrix[case_idx], strict=True
        ):
            if case.kind == "scenario":
                accepted = bool(result.get("accepted"))
            else:
                accepted = result["status"] == "pass" or (
                    allow_unsupported and result["status"] == "unsupported"
                )
            cell = {
                "adapter_id": adapter_id,
                "adapter_name": engine.name,
                "status": result["status"],
                "accepted": accepted,
                "run": result,
            }
            results.append(cell)
            cells.append(cell)

        case_accepted = all(item["accepted"] for item in results)
        case_status = _aggregate_status(results, accepted=case_accepted)
        case_record: dict[str, Any] = {
            "id": case.id,
            "tags": list(case.tags),
            "status": case_status,
            "accepted": case_accepted,
            "results": results,
        }
        # Preserve the 0.1 single-adapter convenience shape for API callers.
        if len(results) == 1:
            case_record["status"] = results[0]["status"]
            case_record["run"] = results[0]["run"]
        cases.append(case_record)

    accepted = all(cell["accepted"] for cell in cells)
    status = _aggregate_status(cells, accepted=accepted)
    adapters = [
        {"id": adapter_id, "name": engine.name, "adapter": engine.to_dict()}
        for adapter_id, engine in zip(adapter_ids, engines, strict=True)
    ]
    outcomes = [_semantic_outcome(cell) for cell in cells]
    report: dict[str, Any] = {
        "format": "inferref-suite-run",
        "format_version": "0.3",
        "status": status,
        "accepted": accepted,
        "exit_code_policy_satisfied": accepted,
        "suite": loaded.to_dict(),
        "adapters": adapters,
        "allow_unsupported": allow_unsupported,
        "duration_ms": round((time.perf_counter() - started) * 1000, 3),
        "counts": {
            "total": len(cells),
            "pass": outcomes.count("pass"),
            "unsupported": outcomes.count("unsupported"),
            "partial": outcomes.count("partial"),
            "failed": sum(status not in ("pass", "unsupported", "partial") for status in outcomes),
            "rejected": sum(not cell["accepted"] for cell in cells),
        },
        "cases": cases,
    }
    if len(engines) == 1:
        report["adapter"] = engines[0].to_dict()
    (root / "inferref-suite-run.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return report


def _semantic_outcome(cell: dict[str, Any]) -> str:
    """Count outcomes independently of the unsupported exit-code policy.

    Scenarios retain their policy-dependent status for compatibility. Inspect
    their steps to distinguish unsupported-only rejection from real failures.
    """
    run = cell["run"]
    if run.get("format") == "inferref-scenario-run" and run.get("steps"):
        statuses = [step["status"] for step in run["steps"]]
        if all(status == "pass" for status in statuses):
            return "pass"
        if all(status == "unsupported" for status in statuses):
            return "unsupported"
        if all(status in ("pass", "unsupported") for status in statuses):
            return "partial"
        return "failed"
    return str(cell["status"])


def _aggregate_status(cells: Sequence[dict[str, Any]], *, accepted: bool) -> str:
    if not accepted:
        return "fail"
    statuses = [str(cell["status"]) for cell in cells]
    if all(status == "pass" for status in statuses):
        return "pass"
    if all(status == "unsupported" for status in statuses):
        return "unsupported"
    if all(status in ("pass", "unsupported", "partial") for status in statuses):
        return "partial"
    return "fail"
