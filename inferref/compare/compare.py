"""Comparison engine (SPEC §26, §30, §31, §35).

Two comparison modes:

``compare_testcase``
    A testcase directory against an engine output directory. This is the loop a
    coding agent runs (SPEC Appendix C) and requires nothing of the engine
    beyond writing ``.irtensor`` files (SPEC §22).

``compare_traces``
    Two complete traces, aligned by ``execution_index`` (IR §52), with
    first-divergence search (SPEC §30). Reporting stops at the earliest
    causally meaningful divergence because downstream errors are usually
    symptoms (SPEC §68.8).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from inferref.compare.layout import LayoutDiff, diff_layout
from inferref.compare.metrics import Metrics, _compute_metrics_with_details
from inferref.compare.tolerance import DEFAULT_TOLERANCES, TolerancePolicy
from inferref.comparison.keys import clean_custom_config
from inferref.ir.package import TracePackage
from inferref.ir.paths import resolve_contained_path
from inferref.tensor import codec
from inferref.tensor.codec import TensorView
from inferref.testcase.validate import TestcaseValidationResult, require_valid_testcase

STATUS_PASS = "pass"
STATUS_FAIL = "fail"
STATUS_ERROR = "error"
STATUS_MISSING = "missing"


@dataclass
class TensorComparison:
    """Outcome of comparing one tensor (or one testcase output) pair."""

    name: str
    status: str
    layout: LayoutDiff | None = None
    metrics: Metrics | None = None
    message: str = ""

    #: Provenance, when the comparison came from a trace (SPEC Appendix B).
    value_id: int | None = None
    producer_op_id: int | None = None
    execution_index: int | None = None
    operator: str | None = None
    module_path: str | None = None
    source: str | None = None
    region: str | None = None

    atol: float = 0.0
    rtol: float = 0.0
    comparison_domain: str | None = None
    diagnostics: list[dict[str, Any]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.status == STATUS_PASS

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "status": self.status,
            "tolerance": {"atol": self.atol, "rtol": self.rtol},
        }
        if self.message:
            out["message"] = self.message
        if self.comparison_domain:
            out["comparison_domain"] = self.comparison_domain
        if self.value_id is not None:
            out["value_id"] = self.value_id
        if self.producer_op_id is not None:
            out["producer_op_id"] = self.producer_op_id
        if self.execution_index is not None:
            out["execution_index"] = self.execution_index
        if self.operator is not None:
            out["operator"] = self.operator
        if self.module_path is not None:
            out["module_path"] = self.module_path
        if self.source is not None:
            out["source"] = self.source
        if self.region is not None:
            out["region"] = self.region
        if self.layout is not None:
            out["layout"] = self.layout.to_dict()
        if self.metrics is not None:
            out["metrics"] = self.metrics.to_dict()
        if self.diagnostics:
            out["diagnostics"] = self.diagnostics
        return out


@dataclass
class ComparisonReport:
    """The complete result of comparing one testcase against an engine run."""

    reference: str
    actual: str
    comparisons: list[TensorComparison] = field(default_factory=list)
    #: Set when ``--first-failure`` stopped the run early.
    stopped_early: bool = False
    tolerance: dict[str, Any] = field(default_factory=dict)
    effective_comparison: dict[str, Any] | None = None
    comparator: dict[str, Any] | None = None

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.comparisons if c.passed)

    @property
    def failed_count(self) -> int:
        return sum(1 for c in self.comparisons if c.status in (STATUS_FAIL, STATUS_ERROR))

    @property
    def missing_count(self) -> int:
        return sum(1 for c in self.comparisons if c.status == STATUS_MISSING)

    @property
    def first_failure(self) -> TensorComparison | None:
        for comparison in self.comparisons:
            if not comparison.passed:
                return comparison
        if self.comparator is not None:
            cs = self.comparator.get("status")
            if cs in (STATUS_FAIL, STATUS_ERROR):
                ff = self.comparator.get("first_failure") or {}
                comp_id = self.comparator.get("comparator", "comparator")
                return TensorComparison(
                    name=ff.get("output") or comp_id,
                    status=cs,
                    message=ff.get("message") or "custom comparator check failed",
                )
        return None

    @property
    def status(self) -> str:
        if not self.comparisons:
            if self.comparator is not None:
                return str(self.comparator.get("status", STATUS_ERROR))
            return STATUS_ERROR
        if self.comparator is not None:
            cs = self.comparator.get("status")
            if cs == STATUS_ERROR:
                return STATUS_ERROR
            if cs == STATUS_FAIL and self.first_failure is None:
                return STATUS_FAIL
        if any(c.status == STATUS_ERROR for c in self.comparisons):
            return STATUS_ERROR
        return STATUS_PASS if self.first_failure is None else STATUS_FAIL

    def to_dict(self) -> dict[str, Any]:
        first = self.first_failure
        out: dict[str, Any] = {
            "status": self.status,
            "reference": self.reference,
            "actual": self.actual,
            "summary": {
                "compared": len(self.comparisons),
                "passed": self.passed_count,
                "failed": self.failed_count,
                "missing": self.missing_count,
                "stopped_early": self.stopped_early,
            },
            "tolerance": self.tolerance,
            "first_failure": first.to_dict() if first else None,
            "comparisons": [c.to_dict() for c in self.comparisons],
        }
        if self.effective_comparison is not None:
            out["effective_comparison"] = self.effective_comparison
        if self.comparator is not None:
            out["comparator"] = self.comparator
        return out


# -- tensor-level ----------------------------------------------------------


def compare_tensors(
    name: str,
    reference: TensorView,
    actual: TensorView,
    *,
    policy: TolerancePolicy,
    ignore_stride: bool = False,
    strict_layout: bool = False,
    group_size: int | None = None,
) -> TensorComparison:
    """Compare one decoded tensor pair, separating layout from value errors.

    Shape and dtype must always agree. Stride and storage-offset differences are
    *reported* but do not fail by default: payloads hold canonical logical
    values (IR §20), and a fused engine is explicitly not required to reproduce
    PyTorch's layout (SPEC §20). Pass ``strict_layout`` to enforce them.
    """
    layout = diff_layout(reference, actual, ignore_stride=ignore_stride)
    atol, rtol = policy.for_dtype(reference.dtype)

    if not layout.comparable:
        return TensorComparison(
            name=name,
            status=STATUS_FAIL,
            layout=layout,
            message=layout.summary(),
            atol=atol,
            rtol=rtol,
        )

    ref_comparable = reference.as_comparable()
    act_comparable = actual.as_comparable()
    computed = _compute_metrics_with_details(
        ref_comparable, act_comparable, atol=atol, rtol=rtol
    )
    metrics = computed.metrics
    values_ok = metrics.mismatch_count == 0
    layout_ok = not layout.any_mismatch

    if not values_ok or strict_layout and not layout_ok:
        status = STATUS_FAIL
    else:
        status = STATUS_PASS

    message = ""
    if values_ok and not layout_ok:
        # The case SPEC §29 calls out explicitly.
        message = (
            "values are identical when interpreted logically, but layout differs: "
            + layout.summary()
        )
        if not strict_layout:
            message += " (not a failure; pass --strict-layout to enforce)"
    elif not values_ok and not layout_ok:
        message = "value mismatch and layout mismatch: " + layout.summary()

    diagnostics: list[dict[str, Any]] = []
    if not values_ok:
        from inferref.compare.diagnostics import _DiagnosticContext, classify_failure

        diag_context: _DiagnosticContext | None = None
        if computed.reference_f64 is not None and computed.actual_f64 is not None:
            diag_context = _DiagnosticContext.from_precomputed(
                computed.reference_f64,
                computed.actual_f64,
                atol=atol,
                rtol=rtol,
                mismatch=computed.mismatch,
                mismatch_count=metrics.mismatch_count,
                first_mismatch=computed.first_mismatch_flat_index,
                reference_finite=computed.reference_finite,
                actual_finite=computed.actual_finite,
                all_finite=computed.all_finite,
                abs_reference=computed.abs_reference,
            )
        try:
            diagnostics = classify_failure(
                ref_comparable,
                act_comparable,
                group_size=group_size,
                tolerance={"atol": atol, "rtol": rtol},
                _context=diag_context,
            )
        except ValueError:
            diagnostics = []

    return TensorComparison(
        name=name,
        status=status,
        layout=layout,
        metrics=metrics,
        message=message,
        atol=atol,
        rtol=rtol,
        diagnostics=diagnostics,
    )


# -- testcase vs engine output --------------------------------------------


def _engine_candidates(engine_dir: Path, name: str, value_id: Any) -> list[Path]:
    """Filenames an engine might plausibly have written for one output.

    Supports the SPEC §22 ``tensor_<value_id>.irtensor`` convention as well as
    name-based files, so an engine can emit whichever is more natural.
    """
    relatives = [
        f"{name}.irtensor",
        f"outputs/{name}.irtensor",
    ]
    if value_id is not None:
        relatives += [
            f"tensor_{value_id}.irtensor",
            f"v{int(value_id):08d}.irtensor",
            f"outputs/tensor_{value_id}.irtensor",
        ]
    return [
        resolve_contained_path(
            engine_dir, relative, kind=f"engine output {name!r} candidate path"
        )
        for relative in relatives
    ]


def compare_testcase(
    testcase_dir: str | Path,
    engine_dir: str | Path,
    *,
    policy: TolerancePolicy | None = None,
    ignore_stride: bool = False,
    strict_layout: bool = False,
    first_failure: bool = False,
    effective_comparison: Any | None = None,
    comparator: str | None = None,
    comparison_config: dict[str, Any] | None = None,
    validated_testcase: TestcaseValidationResult | None = None,
) -> ComparisonReport:
    """Compare a testcase's reference outputs against an engine output directory.

    Supports:
    - Global multi-output composite comparator plugins (Case A): evaluates the full
      artifact set jointly; plugin exceptions map to STATUS_ERROR. Global comparison
      evaluates the full artifact set in one shot so first_failure does not early-stop
      comparator invocation.
    - Per-role dispatch (Case B): numeric comparisons use per-role tolerance overrides,
      while custom per-output comparators receive all available artifacts and are invoked
      with required_roles=[name].
    - Non-numeric global comparators evaluate jointly across roles, with per-role
      diagnostics annotated onto the individual tensor comparisons.
    """
    testcase_dir = Path(testcase_dir)
    engine_dir = Path(engine_dir)

    if validated_testcase is None:
        validation = require_valid_testcase(testcase_dir)
    else:
        validated_testcase.raise_for_errors()
        validation = validated_testcase
    manifest = validation.manifest

    if effective_comparison is None:
        from inferref.comparison.resolution import resolve_comparison_policy

        tc_spec = manifest.get("comparison")
        effective_comparison = resolve_comparison_policy(
            testcase_spec=tc_spec,
            cli_comparator=comparator,
            cli_atol=policy.override_atol if policy and policy.override_atol is not None else None,
            cli_rtol=policy.override_rtol if policy and policy.override_rtol is not None else None,
            cli_strict_layout=strict_layout if strict_layout else None,
            cli_ignore_stride=ignore_stride if ignore_stride else None,
            cli_tolerance=policy.per_dtype if (policy and policy.per_dtype != DEFAULT_TOLERANCES) else None,
            cli_config=comparison_config,
        )

    resolved_policy = effective_comparison.to_tolerance_policy() if hasattr(effective_comparison, "to_tolerance_policy") else (policy or TolerancePolicy())
    resolved_strict_layout = bool(effective_comparison.config.get("strict_layout", strict_layout)) if hasattr(effective_comparison, "config") else strict_layout
    resolved_ignore_stride = bool(effective_comparison.config.get("ignore_stride", ignore_stride)) if hasattr(effective_comparison, "config") else ignore_stride

    effective_comparison_dict: dict[str, Any] | None
    if hasattr(effective_comparison, "to_dict"):
        effective_comparison_dict = effective_comparison.to_dict()
    elif isinstance(effective_comparison, dict):
        effective_comparison_dict = effective_comparison
    else:
        effective_comparison_dict = None

    report = ComparisonReport(
        reference=str(testcase_dir),
        actual=str(engine_dir),
        tolerance=resolved_policy.to_dict(),
        effective_comparison=effective_comparison_dict,
    )

    # An engine may declare its outputs explicitly; otherwise we probe filenames.
    engine_manifest_path = resolve_contained_path(
        engine_dir, "manifest.json", kind="engine output manifest path"
    )
    engine_map: dict[str, str] = {}
    if engine_manifest_path.is_file():
        engine_manifest = json.loads(engine_manifest_path.read_text(encoding="utf-8"))
        if not isinstance(engine_manifest, dict):
            raise ValueError("engine output manifest root must be a JSON object")
        if "quantization_parameters" in engine_manifest:
            raise ValueError("quantized engine output manifests are not supported; emit float32 outputs or compare two traces")
        if not isinstance(engine_manifest.get("outputs", []), list):
            raise ValueError("engine output manifest outputs must be an array")
        for entry in engine_manifest.get("outputs", ()):
            if not isinstance(entry, dict):
                raise ValueError("engine output manifest entries must be objects")
            if "quantization" in entry:
                raise ValueError("quantized engine output descriptors require trace-vs-trace comparison")
            if "name" in entry and "payload" in entry:
                if not isinstance(entry["name"], str) or not isinstance(
                    entry["payload"], str
                ):
                    raise ValueError(
                        "engine output manifest name and payload must be strings"
                    )
                if entry["name"] in engine_map:
                    raise ValueError(
                        f"duplicate engine output name {entry['name']!r}"
                    )
                engine_map[entry["name"]] = entry["payload"]

    from inferref.comparators.numeric import NUMERIC_COMPARATOR_ID
    from inferref.comparators.protocol import Artifact
    from inferref.comparators.runner import run_comparator

    manifest_outputs = manifest.get("outputs", [])
    ref_artifacts: dict[str, Artifact] = {}
    act_artifacts: dict[str, Artifact] = {}

    for output in manifest_outputs:
        name = output.get("name", "output")
        value_id = output.get("value_id")
        reference_payload = output.get("payload")
        if reference_payload:
            ref_path = resolve_contained_path(
                testcase_dir,
                reference_payload,
                kind=f"testcase output {name!r} payload path",
            )
            ref_artifacts[name] = Artifact(name=name, path=ref_path)

        actual_path: Path | None = None
        if name in engine_map:
            actual_path = resolve_contained_path(
                engine_dir,
                engine_map[name],
                kind=f"engine output {name!r} payload path",
            )
        else:
            for candidate in _engine_candidates(engine_dir, name, value_id):
                if candidate.is_file():
                    actual_path = candidate
                    break
        if actual_path and actual_path.is_file():
            act_artifacts[name] = Artifact(name=name, path=actual_path)

    # Comparators may need input-side evidence (for example router_logits for
    # MoE routing-flip margins). Numeric comparison still iterates outputs only.
    for input_entry in manifest.get("inputs", []):
        input_name = input_entry.get("name")
        input_payload = input_entry.get("payload")
        if (
            not isinstance(input_name, str)
            or not isinstance(input_payload, str)
            or input_name in ref_artifacts
        ):
            continue
        input_path = resolve_contained_path(
            testcase_dir,
            input_payload,
            kind=f"testcase input {input_name!r} payload path",
        )
        if input_path.is_file():
            ref_artifacts[input_name] = Artifact(name=input_name, path=input_path)

    top_comparator = getattr(effective_comparison, "comparator", NUMERIC_COMPARATOR_ID) or NUMERIC_COMPARATOR_ID
    per_output_specs = getattr(effective_comparison, "per_output", {}) or {}

    from inferref.quantization.artifacts import validate_comparison

    validate_comparison(manifest, effective_comparison)

    # Case A: Global multi-output comparator (top-level comparator is non-numeric)
    if top_comparator != NUMERIC_COMPARATOR_ID:
        required_roles = [e.get("name", "output") for e in manifest_outputs if e.get("payload")]
        raw_top_cfg = effective_comparison.config if hasattr(effective_comparison, "config") else comparison_config
        comp_result = run_comparator(
            top_comparator,
            ref_artifacts,
            act_artifacts,
            config=clean_custom_config(raw_top_cfg),
            required_roles=required_roles,
        )
        report.comparator = comp_result.to_dict()
        diag_by_role = {}
        for diag in comp_result.diagnostics:
            role = diag.get("output")
            if role:
                diag_by_role[role] = diag

        is_comp_error = comp_result.status == "error"
        is_comp_fail = comp_result.status == "fail" or not comp_result.passed
        ff = comp_result.first_failure or {}
        ff_role = ff.get("output")
        err_default_msg = (
            ff.get("message", "comparator error")
            if is_comp_error
            else ff.get("message", "comparator mismatch")
        )
        for output in manifest_outputs:
            name = output.get("name", "output")
            value_id = output.get("value_id")
            if name not in ref_artifacts:
                capture = output.get("capture") or {}
                comparison = TensorComparison(
                    name=name,
                    status=STATUS_MISSING,
                    message=f"reference payload is unavailable (capture mode {capture.get('mode', 'unknown')})",
                    value_id=value_id,
                )
            elif name not in act_artifacts:
                comparison = TensorComparison(
                    name=name,
                    status=STATUS_MISSING,
                    message=f"engine output {name!r} not found",
                    value_id=value_id,
                )
            elif name in diag_by_role:
                comparison = TensorComparison(
                    name=name,
                    status=STATUS_ERROR if is_comp_error else STATUS_FAIL,
                    message=diag_by_role[name].get("message", "comparator mismatch"),
                    value_id=value_id,
                )
            elif is_comp_error:
                comparison = TensorComparison(
                    name=name,
                    status=STATUS_ERROR,
                    message=err_default_msg,
                    value_id=value_id,
                )
            elif is_comp_fail and (ff_role == name or (not ff_role and not diag_by_role)):
                comparison = TensorComparison(
                    name=name,
                    status=STATUS_FAIL,
                    message=err_default_msg,
                    value_id=value_id,
                )
            else:
                comparison = TensorComparison(
                    name=name,
                    status=STATUS_PASS,
                    value_id=value_id,
                )
            _annotate_from_testcase(comparison, output)
            report.comparisons.append(comparison)

        if not manifest_outputs and not comp_result.passed:
            first_msg = comp_result.first_failure.get("message", "comparator failure") if comp_result.first_failure else "comparator failure"
            report.comparisons.append(TensorComparison(name="comparator", status=STATUS_ERROR if comp_result.status == "error" else STATUS_FAIL, message=first_msg))

        return report

    # Case B: Per-role execution
    quantization_param_paths: dict[int, Path] = {
        entry["value_id"]: resolve_contained_path(
            testcase_dir,
            entry["payload"],
            kind="quantization parameter",
        )
        for entry in manifest.get("quantization_parameters", [])
    }
    quantization_param_cache: dict[int, TensorView] = {}

    for output in manifest_outputs:
        name = output.get("name", "output")
        value_id = output.get("value_id")
        role_spec = per_output_specs.get(name)
        if isinstance(role_spec, dict):
            role_comp_id = role_spec.get("comparator") or NUMERIC_COMPARATOR_ID
            role_cfg = role_spec.get("config") or {}
        elif role_spec is not None:
            role_comp_id = getattr(role_spec, "comparator", None) or NUMERIC_COMPARATOR_ID
            role_cfg = getattr(role_spec, "config", None) or {}
        else:
            role_comp_id = NUMERIC_COMPARATOR_ID
            role_cfg = {}

        if name not in ref_artifacts:
            capture = output.get("capture") or {}
            comparison = TensorComparison(
                name=name,
                status=STATUS_MISSING,
                message=(
                    "reference payload is unavailable"
                    f" (capture mode {capture.get('mode', 'unknown')})"
                ),
                value_id=value_id,
            )
            _annotate_from_testcase(comparison, output)
            report.comparisons.append(comparison)
            if first_failure:
                report.stopped_early = True
                break
            continue

        if name not in act_artifacts:
            comparison = TensorComparison(
                name=name,
                status=STATUS_MISSING,
                message=f"engine output {name!r} not found",
                value_id=value_id,
            )
            _annotate_from_testcase(comparison, output)
            report.comparisons.append(comparison)
            if first_failure:
                report.stopped_early = True
                break
            continue

        reference_path = ref_artifacts[name].path
        actual_path = act_artifacts[name].path

        if role_comp_id != NUMERIC_COMPARATOR_ID:
            role_config = dict(effective_comparison.config or {}) if hasattr(effective_comparison, "config") else {}
            if role_cfg:
                role_config.update(role_cfg)
            role_config = clean_custom_config(role_config)
            role_res = run_comparator(
                role_comp_id,
                ref_artifacts,
                act_artifacts,
                config=role_config,
                required_roles=[name],
            )
            role_status = STATUS_PASS if role_res.passed else (STATUS_ERROR if role_res.status == "error" else STATUS_FAIL)
            role_msg = role_res.first_failure.get("message", "") if role_res.first_failure else ""
            comparison = TensorComparison(
                name=name,
                status=role_status,
                message=role_msg,
                value_id=value_id,
                diagnostics=list(role_res.diagnostics),
            )
        else:
            role_strict_layout = resolved_strict_layout
            role_ignore_stride = resolved_ignore_stride
            if role_cfg:
                role_policy = TolerancePolicy(
                    per_dtype=dict(role_cfg.get("per_dtype") or resolved_policy.per_dtype),
                    override_atol=role_cfg.get("atol") if "atol" in role_cfg else resolved_policy.override_atol,
                    override_rtol=role_cfg.get("rtol") if "rtol" in role_cfg else resolved_policy.override_rtol,
                )
                if "strict_layout" in role_cfg:
                    role_strict_layout = bool(role_cfg["strict_layout"])
                if "ignore_stride" in role_cfg:
                    role_ignore_stride = bool(role_cfg["ignore_stride"])
            else:
                role_policy = resolved_policy

            if "quantization" in output:
                from inferref.quantization.reference import dequantize
                from inferref.quantization.spec import QuantizationSpec

                try:
                    spec = QuantizationSpec.from_dict(output["quantization"])
                    parameters: dict[int, TensorView] = {}
                    for dep_id in spec.dependencies:
                        if dep_id not in quantization_param_cache:
                            param_path = quantization_param_paths.get(dep_id)
                            if param_path is None:
                                raise ValueError(
                                    f"missing quantization parameter value ID {dep_id}"
                                )
                            quantization_param_cache[dep_id] = codec.read(param_path)
                        parameters[dep_id] = quantization_param_cache[dep_id]
                    reference = codec.read(reference_path)
                    decoded = dequantize(reference, spec, values=parameters)
                    actual = codec.read(actual_path)
                    comparison = compare_tensors(
                        name,
                        replace(reference, dtype="float32", data=decoded),
                        actual,
                        policy=role_policy,
                        ignore_stride=role_ignore_stride,
                        strict_layout=role_strict_layout,
                        group_size=spec.group_size,
                    )
                except (ValueError, OSError, TypeError) as exc:
                    comparison = TensorComparison(
                        name=name, status=STATUS_ERROR, message=str(exc)
                    )
                comparison.comparison_domain = "dequantized_reference_vs_float32_output"
            else:
                comparison = _compare_one_file(
                    name,
                    reference_path,
                    actual_path,
                    policy=role_policy,
                    ignore_stride=role_ignore_stride,
                    strict_layout=role_strict_layout,
                    value_id=value_id,
                    group_size=None,
                )
                if manifest.get("quantization_parameters") and output.get("dtype") in {"float16", "float32"}:
                    comparison.comparison_domain = f"{output['dtype']}_kernel_output"

        _annotate_from_testcase(comparison, output)
        report.comparisons.append(comparison)
        if first_failure and not comparison.passed:
            report.stopped_early = True
            break

    return report


def _annotate_from_testcase(comparison: TensorComparison, output: dict[str, Any]) -> None:
    """Carry the producer context recorded at extraction time into the report."""
    producer = output.get("producer")
    if not producer:
        return
    comparison.producer_op_id = producer.get("op_id")
    comparison.execution_index = producer.get("execution_index")
    comparison.operator = producer.get("canonical_name")
    comparison.module_path = producer.get("module_path")
    comparison.source = producer.get("source")
    comparison.region = producer.get("region")


def _compare_one_file(
    name: str,
    reference_path: Path,
    actual_path: Path | None,
    *,
    policy: TolerancePolicy,
    ignore_stride: bool,
    strict_layout: bool = False,
    value_id: Any = None,
    group_size: int | None = None,
) -> TensorComparison:
    if actual_path is None or not actual_path.is_file():
        return TensorComparison(
            name=name,
            status=STATUS_MISSING,
            message=f"engine produced no output for {name!r}",
            value_id=value_id,
        )
    try:
        reference = codec.read(reference_path)
    except Exception as exc:
        return TensorComparison(
            name=name,
            status=STATUS_ERROR,
            message=f"cannot read reference {reference_path}: {exc}",
            value_id=value_id,
        )
    try:
        actual = codec.read(actual_path)
    except Exception as exc:
        return TensorComparison(
            name=name,
            status=STATUS_ERROR,
            message=f"cannot read engine output {actual_path}: {exc}",
            value_id=value_id,
        )

    comparison = compare_tensors(
        name,
        reference,
        actual,
        policy=policy,
        ignore_stride=ignore_stride,
        strict_layout=strict_layout,
        group_size=group_size,
    )
    comparison.value_id = value_id
    return comparison


# -- trace vs trace --------------------------------------------------------


def _annotate_from_trace(
    comparison: TensorComparison, package: TracePackage, value_id: int
) -> None:
    """Attach producer/module/source context to a comparison (SPEC Appendix B)."""
    graph = package.graph
    if not graph.has_value(value_id):
        return
    value = graph.value(value_id)
    comparison.value_id = value_id
    comparison.producer_op_id = value.producer
    if value.producer is not None and graph.has_op(value.producer):
        op = graph.op(value.producer)
        comparison.operator = op.canonical_name
        comparison.execution_index = op.execution_index
        comparison.module_path = package.module_path(op.module_stack) or None
        source = package.source(op.source_id)
        comparison.source = str(source) if source else None
        # Most specific containing region: regions nest (IR §36) and the
        # innermost one is what identifies the tensor.
        innermost = package.innermost_region_for_op(op.id)
        if innermost is not None:
            comparison.region = innermost.name


def _comparable_values(package: TracePackage) -> list[tuple[int, str]]:
    """Value ids in execution order that carry a full payload."""
    graph = package.graph
    out: list[tuple[int, str]] = []
    for op in graph.ops_in_execution_order():
        for value_id in graph.op_output_value_ids(op):
            if not graph.has_value(value_id):
                continue
            value = graph.value(value_id)
            if value.capture.mode == "full" and value.capture.payload:
                out.append((value_id, value.capture.payload))
    return out


def compare_traces(
    reference_dir: str | Path,
    actual_dir: str | Path,
    *,
    policy: TolerancePolicy | None = None,
    ignore_stride: bool = False,
    strict_layout: bool = False,
    first_failure: bool = False,
    comparator: str | None = None,
    comparison_config: dict[str, Any] | None = None,
    quantization_mode: str = "dequantized",
) -> ComparisonReport:
    """Compare traces by execution index using the built-in numeric comparator.

    Custom, role-based comparators require a testcase, not a trace pair.
    """
    from inferref.comparators.numeric import NUMERIC_COMPARATOR_ID, NumericComparator
    from inferref.comparison.resolution import resolve_comparison_policy

    if quantization_mode not in {"dequantized", "raw_codes"}:
        raise ValueError("quantization_mode must be dequantized or raw_codes")

    if comparator is not None and comparator != NUMERIC_COMPARATOR_ID:
        raise ValueError("trace comparison supports only tensor/numeric/v1; extract a testcase for custom comparators")
    NumericComparator().validate_config(comparison_config)
    config = comparison_config or {}
    reference_dir = Path(reference_dir)
    actual_dir = Path(actual_dir)
    policy = policy or TolerancePolicy()
    effective = resolve_comparison_policy(
        cli_comparator=comparator,
        cli_config=comparison_config,
        cli_atol=policy.override_atol if policy.override_atol is not None else config.get("atol"),
        cli_rtol=policy.override_rtol if policy.override_rtol is not None else config.get("rtol"),
        cli_tolerance=config.get("per_dtype", policy.per_dtype),
        cli_ignore_stride=True if ignore_stride else config.get("ignore_stride"),
        cli_strict_layout=True if strict_layout else config.get("strict_layout"),
    )
    policy = effective.to_tolerance_policy()
    ignore_stride = effective.config.get("ignore_stride", False)
    strict_layout = effective.config.get("strict_layout", False)

    ref_pkg = TracePackage.load(reference_dir)
    act_pkg = TracePackage.load(actual_dir)
    report = ComparisonReport(
        reference=str(reference_dir), actual=str(actual_dir), tolerance=policy.to_dict(),
        effective_comparison=effective.to_dict(),
    )

    # Align by (execution_index, output position) — the canonical fallback
    # alignment when no explicit mapping is supplied (IR §52).
    act_index = _index_by_execution(act_pkg)

    for op in ref_pkg.graph.ops_in_execution_order():
        outputs = ref_pkg.graph.op_output_value_ids(op)
        for position, value_id in enumerate(outputs):
            if not ref_pkg.graph.has_value(value_id):
                continue
            value = ref_pkg.graph.value(value_id)
            if value.capture.mode != "full" or not value.capture.payload:
                continue

            name = f"#{op.execution_index} {op.canonical_name}[{position}]"
            counterpart = act_index.get((op.execution_index, position))
            if counterpart is None:
                comparison = TensorComparison(
                    name=name,
                    status=STATUS_MISSING,
                    message="no counterpart at this execution index",
                )
            else:
                _actual_value_id, actual_payload = counterpart
                actual_value = act_pkg.graph.value(_actual_value_id)
                if value.quantization is not None or actual_value.quantization is not None:
                    from inferref.quantization.trace import trace_tensor

                    try:
                        if quantization_mode == "raw_codes" and (value.quantization is None or actual_value.quantization is None):
                            raise ValueError("raw_codes comparison requires quantized descriptors on both sides")
                        descriptor = value.quantization
                        group_size = (
                            descriptor.get("group_size")
                            if isinstance(descriptor, dict)
                            else getattr(descriptor, "group_size", None)
                        )
                        comparison = compare_tensors(
                            name, trace_tensor(ref_pkg, value_id, dequantize=quantization_mode == "dequantized"),
                            trace_tensor(act_pkg, _actual_value_id, dequantize=quantization_mode == "dequantized"),
                            policy=policy, ignore_stride=ignore_stride, strict_layout=strict_layout,
                            group_size=group_size,
                        )
                    except (ValueError, OSError) as exc:
                        comparison = TensorComparison(name=name, status=STATUS_ERROR, message=str(exc))
                    comparison.comparison_domain = quantization_mode
                else:
                    comparison = _compare_one_file(
                        name,
                        ref_pkg.tensor_payload_path(value.capture.payload),
                        act_pkg.tensor_payload_path(actual_payload),
                        policy=policy,
                        ignore_stride=ignore_stride,
                        strict_layout=strict_layout,
                    )
            # Provenance always comes from the reference side: it is the trace
            # that carries authoritative module/source context.
            _annotate_from_trace(comparison, ref_pkg, value_id)
            report.comparisons.append(comparison)
            if first_failure and not comparison.passed:
                report.stopped_early = True
                return report

    return report


def _index_by_execution(package: TracePackage) -> dict[tuple[int, int], tuple[int, str]]:
    """Map ``(execution_index, output position)`` to ``(value_id, payload)``."""
    out: dict[tuple[int, int], tuple[int, str]] = {}
    graph = package.graph
    for op in graph.ops_in_execution_order():
        for position, value_id in enumerate(graph.op_output_value_ids(op)):
            if not graph.has_value(value_id):
                continue
            value = graph.value(value_id)
            if value.capture.mode == "full" and value.capture.payload:
                out[(op.execution_index, position)] = (value_id, value.capture.payload)
    return out


def upstream_context(
    report: ComparisonReport, count: int = 3
) -> list[TensorComparison]:
    """The comparisons immediately preceding the first failure (SPEC Appendix B)."""
    first = report.first_failure
    if first is None:
        return []
    index = report.comparisons.index(first)
    start = max(0, index - count)
    return report.comparisons[start:index]
