"""Quantized artifacts must work end-to-end and fail closed at every boundary."""

from __future__ import annotations

import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from inferref.agent.executor import execute_adapter
from inferref.agent.protocol import EngineAdapter
from inferref.alignment.hashing import (
    HashingError,
    normalized_adapter_sha256,
    trace_metadata_sha256,
    tree_sha256,
)
from inferref.alignment.planner import boundary_requirements, plan_alignment
from inferref.alignment.runner import AlignmentRunner
from inferref.alignment.store import AlignmentStore
from inferref.cli.main import main
from inferref.compare.compare import compare_testcase, compare_traces
from inferref.ir.package import TracePackage
from inferref.ir.validate import validate_package
from inferref.quantization import QuantizationError
from inferref.suite import run_suite
from inferref.tensor import codec
from inferref.testcase.extract import extract_operator
from inferref.testcase.validate import validate_testcase

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/quantization"


def trace(tmp_path):
    return runpy.run_path(str(EXAMPLE / "int8_trace.py"))["build_trace"](tmp_path / "trace")


def case(package, root, *, contract=False):
    return extract_operator(package, 0, root, input_names=("x", "weight"), output_names=("y",),
                            contracts=("linear/affine-int8/v1",) if contract else None)


def adapter():
    return EngineAdapter.load(EXAMPLE / "int8_numpy.adapter.json")


def edit_json(path, change):
    value = json.loads(path.read_text(encoding="utf-8"))
    change(value)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_trace_and_standalone_parameter_roundtrip(tmp_path):
    package = trace(tmp_path)
    assert not [issue for issue in validate_package(package) if issue.severity == "error"]
    loaded = TracePackage.load(package.root)
    assert loaded.graph.value(1).quantization == package.graph.value(1).quantization
    extracted = case(loaded, tmp_path / "case", contract=True)
    assert extracted.reproducible
    result = validate_testcase(extracted.path)
    assert result.valid, result.to_dict()
    manifest = result.manifest
    assert manifest["format_version"] == "0.4"
    assert [item["name"] for item in manifest["inputs"]] == ["x", "weight"]
    assert [item["value_id"] for item in manifest["quantization_parameters"]] == [10]
    assert {item["id"] for item in manifest["values"]} == {0, 1, 2, 10}
    assert manifest["requirements"]["features"] == ["quantization/affine-int8/v1/per_group"]


def test_planner_validates_parameters_without_materializing_weights(tmp_path, monkeypatch):
    import inferref.quantization.trace as quantized_trace

    package = trace(tmp_path)
    original = quantized_trace.trace_tensor
    reads = []

    def parameter_only(package, value_id, **kwargs):
        assert value_id == 10, "planning must not load/dequantize the full weight"
        reads.append(value_id)
        return original(package, value_id, **kwargs)

    monkeypatch.setattr(quantized_trace, "trace_tensor", parameter_only)
    plan = plan_alignment(package, adapter=adapter())
    assert reads
    assert plan.candidates
    assert all(c.runnability.eligible for c in plan.candidates)


@pytest.mark.parametrize("version", ["0.1", "0.9", "1.1", "2.0"])
def test_trace_version_gate(tmp_path, version):
    package = trace(tmp_path)
    package.manifest.format_version = version
    with pytest.raises(ValueError):
        package.save(tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    edit_json(package.root / "manifest.json", lambda m: m.update(format_version=version))
    with pytest.raises(ValueError):
        TracePackage.load(package.root)


@pytest.mark.parametrize("mutation", ["missing", "cycle", "duplicate", "shape", "null"])
def test_invalid_graph_dependencies_rejected_before_copy(tmp_path, mutation):
    package = trace(tmp_path)
    record = package.graph.value(1)
    if mutation == "missing":
        record.quantization = replace(record.quantization, scale_value_id=99)
    elif mutation == "cycle":
        record.quantization = replace(record.quantization, scale_value_id=1)
    elif mutation == "duplicate":
        package.graph.values.append(package.graph.value(10))
    elif mutation == "shape":
        package.graph.value(10).shape = (1,)
    else:
        edit_json(package.root / "graph.json", lambda g: g["values"][1].update(quantization=None))
        with pytest.raises(QuantizationError):
            TracePackage.load(package.root)
        return
    with pytest.raises(QuantizationError):
        case(package, tmp_path / "case")
    assert not (tmp_path / "case").exists()


@pytest.mark.parametrize("mutation", ["version", "descriptor", "duplicate", "missing", "negative", "escape", "shape"])
def test_invalid_testcase_cannot_launch(tmp_path, monkeypatch, mutation):
    package = trace(tmp_path)
    root = case(package, tmp_path / "case").path
    path = root / "testcase.json"
    if mutation == "negative":
        codec.write_array(root / "quantization_parameters/v10.irtensor", np.full((2, 2), -1, dtype=np.float32))
    else:
        def corrupt(m):
            if mutation == "version":
                m["format_version"] = "0.3"
            elif mutation == "descriptor":
                m["inputs"][1]["quantization"]["group_size"] = 3
            elif mutation == "duplicate":
                m["quantization_parameters"] *= 2
            elif mutation == "missing":
                m["quantization_parameters"] = []
            elif mutation == "escape":
                m["quantization_parameters"][0]["payload"] = "../outside.irtensor"
            else:
                m["quantization_parameters"][0]["shape"] = [4]
        edit_json(path, corrupt)
    assert not validate_testcase(root).valid
    monkeypatch.setattr("inferref.agent.executor.subprocess.Popen", lambda *a, **k: pytest.fail("must not launch"))
    with pytest.raises(ValueError):
        execute_adapter(root, adapter(), tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("legacy", [True, False])
def test_undeclared_capabilities_fail_closed(tmp_path, monkeypatch, legacy):
    package = trace(tmp_path)
    root = case(package, tmp_path / "case").path
    engine = adapter()
    engine = replace(engine, capabilities=None if legacy else replace(engine.capabilities, features=()))
    monkeypatch.setattr("inferref.agent.executor.subprocess.Popen", lambda *a, **k: pytest.fail("must not launch"))
    result = execute_adapter(root, engine, tmp_path / "runs")
    assert result["status"] == "unsupported"
    assert not (tmp_path / "runs").exists()
    plan = plan_alignment(package, adapter=engine, include_unsupported=True)
    assert all(c.runnability.status == "unsupported" for c in plan.candidates)


def test_adapter_pass_and_injected_bug(tmp_path):
    package = trace(tmp_path)
    root = case(package, tmp_path / "case", contract=True).path
    result = execute_adapter(root, adapter(), tmp_path / "runs")
    assert result["status"] == "pass", result
    engine = adapter()
    result = execute_adapter(root, replace(engine, command=(*engine.command, "--inject-bug")), tmp_path / "runs")
    assert result["status"] == "mismatch", result
    assert result["comparison"]["first_failure"]["operator"] == "inferref.linear_affine_int8.default"


def test_trace_hash_and_comparison_bind_own_parameters(tmp_path):
    package = trace(tmp_path)
    # Expose weight as an op output to exercise trace comparison of q-values.
    package.graph.operators[0].result = package.graph.operators[0].positional_args[1]
    package.save(package.root)
    package.save(tmp_path / "actual")
    reference = tmp_path / "trace"
    before = trace_metadata_sha256(package.root)
    codec.write_array(package.root / "tensors/v10.irtensor", np.full((2, 2), 2, dtype=np.float32))
    assert trace_metadata_sha256(package.root) != before
    report = compare_traces(reference, package.root)
    assert report.status == "fail"
    assert report.first_failure.comparison_domain == "dequantized"
    raw = compare_traces(reference, package.root, quantization_mode="raw_codes")
    assert raw.status == "pass"
    assert raw.comparisons[0].to_dict()["comparison_domain"] == "raw_codes"
    codec.write_array(package.root / "tensors/v10.irtensor", np.full((2, 2), -1, dtype=np.float32))
    assert compare_traces(reference, package.root).status == "error"


def test_testcase_hash_binds_scale_bytes(tmp_path):
    root = case(trace(tmp_path), tmp_path / "case").path
    before = tree_sha256(root)
    codec.write_array(root / "quantization_parameters/v10.irtensor", np.full((2, 2), 2, dtype=np.float32))
    assert tree_sha256(root) != before


def test_quantized_output_requires_float32_engine_output(tmp_path):
    package = trace(tmp_path)
    package.graph.operators[0].result = package.graph.operators[0].positional_args[1]
    package.graph.value(2).producer = None
    package.graph.value(1).producer = 0
    package.graph.reindex()
    root = case(package, tmp_path / "case").path
    output = tmp_path / "engine"
    codec.write_array(output / "y.irtensor", np.array([[1, 2, 1.5], [-2, 0, 4]], dtype=np.float32))
    report = compare_testcase(root, output)
    assert report.status == "pass", report.to_dict()
    codec.write_array(output / "y.irtensor", np.array([[2, 4, 6], [-2, 0, 2]], dtype=np.int8))
    assert compare_testcase(root, output).status == "fail"


def test_alignment_plan_run_and_stale_scale(tmp_path):
    package = trace(tmp_path)
    engine = adapter()
    store = AlignmentStore.initialize(tmp_path / "alignment", trace_path=package.root,
                                      adapter_path=EXAMPLE / "int8_numpy.adapter.json",
                                      trace_metadata_digest=trace_metadata_sha256(package.root),
                                      adapter_digest=normalized_adapter_sha256(engine))
    runner = AlignmentRunner(store, package, engine)
    plan = plan_alignment(package, session=store.snapshot, adapter=engine)
    candidate = plan.candidates[0]
    root = case(package, tmp_path / "case").path
    assert boundary_requirements(package, runner.inventory.resolve(candidate.boundary)) == validate_testcase(root).manifest["requirements"]
    result = runner.run(limit=1, engine_revision="int8-test")
    assert result[0].status == "pass", result
    assert result[0].boundary == candidate.boundary
    codec.write_array(package.root / "tensors/v10.irtensor", np.full((2, 2), 2, dtype=np.float32))
    with pytest.raises(ValueError, match="digest mismatch"):
        AlignmentRunner(store, package, engine)
    with pytest.raises(ValueError, match="digest mismatch"):
        runner.run_candidate(candidate.boundary, engine_revision="int8-test")


def test_suite_and_agent_cli_smoke(tmp_path, capsys):
    package = trace(tmp_path)
    root = case(package, tmp_path / "case", contract=True).path
    assert main(["agent", "context", str(package.root), "--json"]) == 0
    assert main(["agent", "run", str(root), "--adapter", str(EXAMPLE / "int8_numpy.adapter.json"),
                 "--runs-dir", str(tmp_path / "agent-runs"), "--json"]) == 0
    capsys.readouterr()
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({"format": "inferref-suite", "format_version": "0.1", "name": "int8",
                                "cases": [{"id": "linear", "testcase": "case", "tags": ["quantization"]}]}), encoding="utf-8")
    result = run_suite(suite, adapter(), tmp_path / "suite-runs")
    assert result["counts"]["pass"] == 1, result


def test_relocated_trace_identity_and_parameter_bytes(tmp_path):
    package = trace(tmp_path)
    original = trace_metadata_sha256(package.root)
    package.save(tmp_path / "relocated")
    assert trace_metadata_sha256(package.root) == original
    root = case(package, tmp_path / "case").path
    assert execute_adapter(root, adapter(), tmp_path / "runs")["status"] == "pass"
    codec.write_array(package.root / "tensors/v1.irtensor", np.ones((2, 3), dtype=np.int8))
    assert trace_metadata_sha256(package.root) != original


def test_quantization_payload_symlink_is_not_hashable(tmp_path):
    package = trace(tmp_path)
    target = package.root / "tensors/v10.irtensor"
    link = package.root / "tensors/linked.irtensor"
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    package.graph.value(10).capture.payload = "tensors/linked.irtensor"
    package.save(package.root)
    with pytest.raises(HashingError, match="linked quantization"):
        trace_metadata_sha256(package.root)


def test_missing_parameter_payload_blocks_execution(tmp_path, monkeypatch):
    package = trace(tmp_path)
    package.graph.value(10).capture.mode = "metadata"
    package.graph.value(10).capture.payload = None
    extracted = case(package, tmp_path / "case")
    assert not extracted.reproducible
    assert extracted.missing_payloads == [10]
    monkeypatch.setattr("inferref.agent.executor.subprocess.Popen", lambda *a, **k: pytest.fail("must not launch"))
    with pytest.raises(ValueError):
        execute_adapter(extracted.path, adapter(), tmp_path / "runs")
    plan = plan_alignment(package, adapter=adapter())
    assert all(c.runnability.status == "blocked" for c in plan.candidates)
    assert all(not c.runnability.eligible for c in plan.candidates)


def test_trace_cli_comparison_domains(tmp_path, capsys):
    package = trace(tmp_path)
    package.graph.operators[0].result = package.graph.operators[0].positional_args[1]
    package.save(package.root)
    original = package.root
    package.save(tmp_path / "actual")
    codec.write_array(package.root / "tensors/v10.irtensor", np.ones((2, 2), dtype=np.float32))
    assert main(["compare", str(original), str(package.root), "--json"]) != 0
    report = json.loads(capsys.readouterr().out)
    assert report["first_failure"]["comparison_domain"] == "dequantized"
    assert main(["compare", str(original), str(package.root), "--quantization-mode", "raw_codes", "--json"]) == 0


def test_engine_manifest_cannot_hide_quantization(tmp_path):
    root = case(trace(tmp_path), tmp_path / "case").path
    output = tmp_path / "engine"
    codec.write_array(output / "y.irtensor", np.array([[9.5, 10]], dtype=np.float32))
    (output / "manifest.json").write_text(json.dumps({"outputs": [
        {"name": "y", "payload": "y.irtensor", "quantization": {}}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="trace-vs-trace"):
        compare_testcase(root, output)


def _quantized_sdpa_testcase(root: Path) -> Path:
    """Minimal valid 0.4 testcase bound to the M1 quantized SDPA contract."""

    from inferref.quantization.spec import QuantizationSpec
    from inferref.testcase.requirements import derive_requirements

    shape = (1, 1, 2, 2)
    spec_k = QuantizationSpec(logical_shape=shape, scale_value_id=4)
    spec_v = QuantizationSpec(logical_shape=shape, scale_value_id=5)
    query = np.array([[[[1.0, 2.0]]]], dtype=np.float32)
    cache_k = np.zeros(shape, dtype=np.int8)
    cache_v = np.ones(shape, dtype=np.int8)
    scale_k = np.array(0.5, dtype=np.float32)
    scale_v = np.array(0.25, dtype=np.float32)
    attn_output = np.zeros(query.shape, dtype=np.float32)
    arrays = {
        1: ("inputs/query.irtensor", query, None),
        2: ("inputs/cache_k.irtensor", cache_k, spec_k),
        3: ("inputs/cache_v.irtensor", cache_v, spec_v),
        4: ("quantization_parameters/v4.irtensor", scale_k, None),
        5: ("quantization_parameters/v5.irtensor", scale_v, None),
        6: ("reference/attn_output.irtensor", attn_output, None),
    }
    metadata = {}
    for value_id, (relative, array, _) in arrays.items():
        path = codec.write_array(root / relative, array)
        metadata[value_id] = (relative, codec.read(path).to_metadata())

    def record(name, value_id, *, payload_key="payload"):
        relative, meta = metadata[value_id]
        result = {"name": name, "value_id": value_id, payload_key: relative, **meta}
        spec = arrays[value_id][2]
        if spec is not None:
            result["quantization"] = spec.to_dict()
        return result

    inputs = [
        record("query", 1),
        record("cache_k", 2),
        record("cache_v", 3),
    ]
    outputs = [record("attn_output", 6)]
    parameters = []
    for value_id in (4, 5):
        relative, meta = metadata[value_id]
        parameters.append(
            {"name": f"scale_{value_id}", "value_id": value_id, "payload": relative, **meta}
        )
    values = []
    for value_id, (_, meta) in metadata.items():
        entry = {"id": value_id, **meta}
        spec = arrays[value_id][2]
        if spec is not None:
            entry["quantization"] = spec.to_dict()
        values.append(entry)
    manifest = {
        "format": "inferref-testcase",
        "format_version": "0.4",
        "name": "quantized-sdpa",
        "reproducible": True,
        "inputs": inputs,
        "outputs": outputs,
        "nodes": [],
        "values": values,
        "quantization_parameters": parameters,
        "contracts": ["attention/sdpa-gqa-quant-kv/v1"],
    }
    manifest["requirements"] = derive_requirements(manifest)
    (root / "testcase.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return root


def _kv_adapter(tmp_path: Path, features: list[str]) -> EngineAdapter:
    payload = {
        "format": "inferref-engine-adapter",
        "format_version": "0.2",
        "name": "kv-preflight",
        "target_device": "cpu",
        "capabilities": {
            "device_types": ["cpu"],
            "dtypes": ["float32", "int8"],
            "max_rank": 8,
            "features": features,
        },
        "command": [
            "{python}",
            str(ROOT / "tests" / "fixtures" / "adapters" / "copy_engine.py"),
            "{testcase}",
            "{output}",
        ],
    }
    path = tmp_path / "kv-adapter.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return EngineAdapter.load(path)


def test_quantization_features_register_fp8_and_kv_cache_tokens() -> None:
    from inferref.contracts.schema import FEATURE_VOCABULARY
    from inferref.quantization.artifacts import QUANTIZATION_FEATURES, feature
    from inferref.quantization.spec import QuantizationSpec

    for token in (
        "quantization/kv-cache/v1",
        "quantization/scaled-fp8-e4m3fn/v1/per_tensor",
        "quantization/scaled-fp8-e4m3fn/v1/per_axis",
        "quantization/scaled-fp8-e4m3fn/v1/per_group",
    ):
        assert token in QUANTIZATION_FEATURES
        assert token in FEATURE_VOCABULARY
    assert "quantization/scaled-fp8-e5m2/v1/per_tensor" in QUANTIZATION_FEATURES
    spec = QuantizationSpec(
        logical_shape=(1, 2, 4, 8),
        scale_value_id=1,
        scheme="scaled-fp8-e4m3fn/v1",
        storage_dtype="float8_e4m3fn",
    )
    assert feature(spec) == "quantization/scaled-fp8-e4m3fn/v1/per_tensor"
    # Existing affine derived tokens remain registered.
    assert "quantization/affine-int8/v1/per_axis" in QUANTIZATION_FEATURES


def test_missing_kv_cache_feature_fails_preflight_without_launch(
    tmp_path: Path, monkeypatch
) -> None:
    from inferref.contracts import contract_requirements

    root = _quantized_sdpa_testcase(tmp_path / "case")
    validation = validate_testcase(root)
    assert validation.valid, validation.to_dict()
    manifest = validation.manifest
    requirements = contract_requirements(manifest, "attention/sdpa-gqa-quant-kv/v1")
    assert requirements["features"] == [
        "quantization/affine-int8/v1/per_tensor",
        "quantization/kv-cache/v1",
    ]
    assert requirements["dtypes"] == ["float32", "int8"]

    engine = _kv_adapter(
        tmp_path, ["quantization/affine-int8/v1/per_tensor"]
    )
    assert engine.capabilities is not None
    issues = engine.capabilities.contract_incompatibilities(
        "attention/sdpa-gqa-quant-kv/v1", requirements
    )
    assert {"kind": "contract_feature", "contract": "attention/sdpa-gqa-quant-kv/v1",
            "required": "quantization/kv-cache/v1"} in issues

    monkeypatch.setattr(
        "inferref.agent.executor.subprocess.Popen",
        lambda *a, **k: pytest.fail("preflight must not launch the engine"),
    )
    result = execute_adapter(root, engine, tmp_path / "runs")
    assert result["status"] == "unsupported"
    assert result["capability_status"] == "unsupported"
    assert any(
        item.get("required") == "quantization/kv-cache/v1"
        for item in result["unsupported"]
    )
    assert not (tmp_path / "runs").exists()

    derived_missing = _kv_adapter(tmp_path, ["quantization/kv-cache/v1"])
    assert derived_missing.capabilities is not None
    derived_issues = derived_missing.capabilities.contract_incompatibilities(
        "attention/sdpa-gqa-quant-kv/v1", requirements
    )
    assert {
        "kind": "contract_feature",
        "contract": "attention/sdpa-gqa-quant-kv/v1",
        "required": "quantization/affine-int8/v1/per_tensor",
    } in derived_issues
    derived_result = execute_adapter(root, derived_missing, tmp_path / "runs-derived")
    assert derived_result["status"] == "unsupported"
    assert not (tmp_path / "runs-derived").exists()

    full = _kv_adapter(
        tmp_path,
        [
            "quantization/affine-int8/v1/per_tensor",
            "quantization/kv-cache/v1",
        ],
    )
    assert full.capabilities is not None
    assert full.capabilities.contract_incompatibilities(
        "attention/sdpa-gqa-quant-kv/v1", requirements
    ) == []


def test_quantized_sdpa_validate_testcase_checks_optional_mask(tmp_path: Path) -> None:
    from inferref.testcase.requirements import derive_requirements

    root = _quantized_sdpa_testcase(tmp_path / "case")
    assert validate_testcase(root).valid
    manifest_path = root / "testcase.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = codec.write_array(
        root / "inputs" / "attention_mask.irtensor",
        np.zeros((1, 1, 1, 2), dtype=np.float32),
    )
    metadata = codec.read(payload).to_metadata()
    manifest["inputs"].append(
        {
            "name": "attention_mask",
            "value_id": 7,
            "payload": "inputs/attention_mask.irtensor",
            **metadata,
        }
    )
    manifest["values"].append({"id": 7, **metadata})
    manifest["requirements"] = derive_requirements(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    validation = validate_testcase(root)
    assert not validation.valid
    assert any(
        "attention_mask must have dtype bool" in issue.message
        for issue in validation.errors
    )


def test_quantization_features_register_lut_tokens_and_codebook_lengths() -> None:
    from inferref.contracts.schema import FEATURE_VOCABULARY
    from inferref.quantization.artifacts import (
        QUANTIZATION_FEATURES,
        feature,
        validate_registry,
    )
    from inferref.quantization.spec import QuantizationError, QuantizationSpec

    for token in (
        "quantization/lut-q2/v1",
        "quantization/lut-q2/v1/per_block",
        "quantization/lut-q2/v1/per_group",
        "quantization/lut-q4/v1",
        "quantization/lut-q4/v1/per_block",
        "quantization/lut-q4/v1/per_group",
    ):
        assert token in QUANTIZATION_FEATURES
        assert token in FEATURE_VOCABULARY

    for scheme, storage, length in (
        ("lut-q2/v1", "uint2", 4),
        ("lut-q4/v1", "uint4", 16),
    ):
        spec = QuantizationSpec(
            logical_shape=(2, 3),
            scale_value_id=10,
            codebook_value_id=11,
            scheme=scheme,
            storage_dtype=storage,
            codebook="custom/v1",
            granularity="per_group",
            group_size=4,
            rounding="none",
            saturation="none",
        )
        assert spec.parameter_shape == (2,)
        assert feature(spec) == f"quantization/{scheme}/per_group"
        records = [
            {"id": 1, "dtype": storage, "shape": [2, 3], "quantization": spec.to_dict()},
            {"id": 10, "dtype": "float32", "shape": [2]},
            {"id": 11, "dtype": "float32", "shape": [length]},
        ]
        closure = validate_registry(records)
        assert closure.quantized_ids == (1,)
        assert closure.parameter_ids == (10, 11)
        with pytest.raises(QuantizationError, match="expected float32"):
            validate_registry([*records[:2], {"id": 11, "dtype": "float32", "shape": [length * 2]}])
        with pytest.raises(QuantizationError, match="expected float32"):
            validate_registry([*records[:2], {"id": 11, "dtype": "float16", "shape": [length]}])

    nf4 = QuantizationSpec(
        logical_shape=(2, 2),
        scale_value_id=10,
        codebook_value_id=11,
        scheme="nf4/v1",
        storage_dtype="uint4",
        codebook="bitsandbytes-nf4/v1",
        granularity="per_block",
        group_size=4,
        rounding="none",
        saturation="none",
    )
    nf4_records = [
        {"id": 1, "dtype": "uint4", "shape": [2, 2], "quantization": nf4.to_dict()},
        {"id": 10, "dtype": "float32", "shape": [1]},
        {"id": 11, "dtype": "float32", "shape": [16]},
    ]
    assert validate_registry(nf4_records).parameter_ids == (10, 11)
    with pytest.raises(QuantizationError, match="expected float32"):
        validate_registry([*nf4_records[:2], {"id": 11, "dtype": "float32", "shape": [4]}])


def test_quantization_features_register_mlx_affine_tokens_and_parameters() -> None:
    from inferref.contracts.schema import FEATURE_VOCABULARY
    from inferref.quantization.artifacts import (
        QUANTIZATION_FEATURES,
        feature,
        validate_registry,
    )
    from inferref.quantization.spec import (
        MLX_AFFINE_SCHEMES,
        QuantizationError,
        QuantizationSpec,
    )

    for token in (
        "quantization/mlx-affine/v1",
        "quantization/mlx-affine-uint2/v1/per_group",
        "quantization/mlx-affine-uint3/v1/per_group",
        "quantization/mlx-affine-uint4/v1/per_group",
        "quantization/mlx-affine-uint5/v1/per_group",
        "quantization/mlx-affine-uint6/v1/per_group",
        "quantization/mlx-affine-uint8/v1/per_group",
    ):
        assert token in QUANTIZATION_FEATURES
        assert token in FEATURE_VOCABULARY
    for scheme, storage in MLX_AFFINE_SCHEMES.items():
        spec = QuantizationSpec(
            logical_shape=(2, 64),
            scale_value_id=10,
            bias_value_id=13,
            scheme=scheme,
            storage_dtype=storage,
            granularity="per_group",
            axis=1,
            group_size=32,
        )
        assert feature(spec) == f"quantization/{scheme}/per_group"
        records = [
            {"id": 1, "dtype": storage, "shape": [2, 64], "quantization": spec.to_dict()},
            {"id": 10, "dtype": "float16", "shape": [2, 2]},
            {"id": 13, "dtype": "bfloat16", "shape": [2, 2]},
        ]
        closure = validate_registry(records)
        assert closure.quantized_ids == (1,)
        assert closure.parameter_ids == (10, 13)
        with pytest.raises(QuantizationError, match="expected float32, float16 or bfloat16"):
            validate_registry([*records[:2], {"id": 13, "dtype": "int8", "shape": [2, 2]}])
        with pytest.raises(QuantizationError, match="expected shape"):
            validate_registry([*records[:2], {"id": 13, "dtype": "bfloat16", "shape": [2, 4]}])


def _make_multi_output_uint4_testcase(
    tmp_path: Path,
    *,
    num_outputs: int = 4,
    share_last_with_first: bool = False,
    shape: tuple[int, int] = (4, 64),
    group_size: int = 32,
) -> tuple[Path, Path, dict[str, np.ndarray]]:
    """Build a valid multi-output affine-uint4/v1 testcase and matching float32 engine dir."""
    from inferref.quantization.reference import dequantize
    from inferref.quantization.spec import QuantizationSpec

    tc_dir = tmp_path / "tc"
    eng_dir = tmp_path / "eng"
    (tc_dir / "reference").mkdir(parents=True, exist_ok=True)
    (tc_dir / "quantization_parameters").mkdir(parents=True, exist_ok=True)
    eng_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    param_shape = (shape[0], shape[1] // group_size)
    outputs_manifest = []
    qparams_manifest = []
    values_manifest = []
    nodes_manifest = []
    expected_dequantized: dict[str, np.ndarray] = {}
    param_views: dict[int, codec.TensorView] = {}
    param_stride = list(codec.contiguous_stride(param_shape))
    out_stride = list(codec.contiguous_stride(shape))

    next_param_id = 1000
    first_scale_id = None
    first_zp_id = None

    for idx in range(num_outputs):
        out_vid = idx + 1
        name = f"out_{idx}"
        if share_last_with_first and idx == num_outputs - 1 and first_scale_id is not None:
            scale_id = first_scale_id
            zp_id = first_zp_id
        else:
            scale_id = next_param_id
            zp_id = next_param_id + 1
            next_param_id += 2
            if first_scale_id is None:
                first_scale_id = scale_id
                first_zp_id = zp_id

            scale_arr = rng.uniform(0.05, 0.5, size=param_shape).astype(np.float32)
            zp_arr = rng.integers(0, 16, size=param_shape, dtype=np.uint8)
            scale_rel = f"quantization_parameters/v{scale_id}.irtensor"
            zp_rel = f"quantization_parameters/v{zp_id}.irtensor"
            codec.write_array(tc_dir / scale_rel, scale_arr)
            codec.write_array(tc_dir / zp_rel, zp_arr)
            param_views[scale_id] = codec.read(tc_dir / scale_rel)
            param_views[zp_id] = codec.read(tc_dir / zp_rel)

            for pid, dtype_str, rel in (
                (scale_id, "float32", scale_rel),
                (zp_id, "uint8", zp_rel),
            ):
                qparams_manifest.append(
                    {
                        "name": f"param_{pid}",
                        "value_id": pid,
                        "dtype": dtype_str,
                        "shape": list(param_shape),
                        "stride": param_stride,
                        "storage_offset": 0,
                        "payload": rel,
                    }
                )
                values_manifest.append(
                    {
                        "id": pid,
                        "dtype": dtype_str,
                        "shape": list(param_shape),
                        "stride": param_stride,
                        "storage_offset": 0,
                    }
                )

        spec = QuantizationSpec(
            scheme="affine-uint4/v1",
            storage_dtype="uint4",
            logical_shape=shape,
            scale_value_id=scale_id,
            zero_point_value_id=zp_id,
            granularity="per_group",
            axis=1,
            group_size=group_size,
        )
        codes = rng.integers(0, 16, size=shape, dtype=np.uint8)
        packed = codec.pack_subbyte(codes, "uint4")
        ref_rel = f"reference/{name}.irtensor"
        (tc_dir / ref_rel).write_bytes(
            codec.encode(
                dtype="uint4",
                shape=shape,
                stride=codec.contiguous_stride(shape),
                payload=packed,
            )
        )
        ref_view = codec.read(tc_dir / ref_rel)
        deq = dequantize(ref_view, spec, values={scale_id: param_views[scale_id], zp_id: param_views[zp_id]})
        expected_dequantized[name] = deq
        codec.write_array(eng_dir / f"{name}.irtensor", deq)

        spec_dict = spec.to_dict()
        outputs_manifest.append(
            {
                "name": name,
                "value_id": out_vid,
                "dtype": "uint4",
                "shape": list(shape),
                "stride": out_stride,
                "storage_offset": 0,
                "payload": ref_rel,
                "quantization": spec_dict,
                "producer": {
                    "op_id": idx,
                    "execution_index": idx,
                    "canonical_name": "inferref.test_quant.default",
                },
            }
        )
        nodes_manifest.append(
            {
                "id": idx,
                "execution_index": idx,
                "canonical_name": "inferref.test_quant.default",
                "inputs": [],
                "outputs": [out_vid],
            }
        )
        values_manifest.append(
            {
                "id": out_vid,
                "dtype": "uint4",
                "shape": list(shape),
                "stride": out_stride,
                "storage_offset": 0,
                "quantization": spec_dict,
            }
        )

    features = ["quantization/affine-uint4/v1/per_group"]
    if num_outputs > 1:
        features.insert(0, "multiple_outputs")
    manifest = {
        "format": "inferref-testcase",
        "format_version": "0.4",
        "name": "multi_quant_test",
        "inputs": [],
        "outputs": outputs_manifest,
        "quantization_parameters": qparams_manifest,
        "values": values_manifest,
        "nodes": nodes_manifest,
        "requirements": {
            "dtypes": ["float32", "uint4", "uint8"],
            "max_rank": len(shape),
            "features": features,
        },
    }
    (tc_dir / "testcase.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert validate_testcase(tc_dir).valid, validate_testcase(tc_dir).to_dict()
    return tc_dir, eng_dir, expected_dequantized


def test_compare_testcase_quantized_single_read_and_lazy_parameter_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inferref.compare.compare as compare_mod

    tc_dir, eng_dir, _ = _make_multi_output_uint4_testcase(
        tmp_path, num_outputs=5, share_last_with_first=True
    )
    # Q = 5 quantized outputs; outputs 0..3 have distinct (scale, zp) pairs and
    # output 4 shares output 0's parameters -> P = 8 unique parameter files.
    in_validation = False
    orig_validate = compare_mod.require_valid_testcase
    orig_read = codec.read
    orig_unpack = codec.unpack_subbyte
    orig_compare_tensors = compare_mod.compare_tensors

    compare_reads: list[Path] = []
    unpack_calls = 0
    compare_calls = 0

    def tracked_validate(*args, **kwargs):
        nonlocal in_validation
        in_validation = True
        try:
            return orig_validate(*args, **kwargs)
        finally:
            in_validation = False

    def tracked_read(path):
        if not in_validation:
            compare_reads.append(Path(path))
        return orig_read(path)

    def tracked_unpack(*args, **kwargs):
        nonlocal unpack_calls
        unpack_calls += 1
        return orig_unpack(*args, **kwargs)

    def tracked_compare_tensors(*args, **kwargs):
        nonlocal compare_calls
        compare_calls += 1
        return orig_compare_tensors(*args, **kwargs)

    monkeypatch.setattr(compare_mod, "require_valid_testcase", tracked_validate)
    monkeypatch.setattr(codec, "read", tracked_read)
    monkeypatch.setattr(codec, "unpack_subbyte", tracked_unpack)
    monkeypatch.setattr(compare_mod, "compare_tensors", tracked_compare_tensors)

    report = compare_testcase(tc_dir, eng_dir)

    assert report.status == "pass", report.to_dict()
    assert len(report.comparisons) == 5
    for idx, comp in enumerate(report.comparisons):
        assert comp.status == "pass"
        assert comp.comparison_domain == "dequantized_reference_vs_float32_output"
        assert comp.operator == "inferref.test_quant.default"
        assert comp.execution_index == idx

    # Linear I/O: 5 references + 5 actuals + 8 unique cached parameters = 18 reads.
    assert len(compare_reads) == 5 + 5 + 8
    assert unpack_calls == 5
    assert compare_calls == 5


def test_compare_testcase_quantized_first_failure_stops_early_and_loads_lazily(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inferref.compare.compare as compare_mod

    tc_dir, eng_dir, expected = _make_multi_output_uint4_testcase(
        tmp_path, num_outputs=4, share_last_with_first=False
    )
    # Corrupt output 0 so it fails comparison.
    codec.write_array(eng_dir / "out_0.irtensor", expected["out_0"] + 10.0)

    in_validation = False
    orig_validate = compare_mod.require_valid_testcase
    orig_read = codec.read
    compare_reads: list[Path] = []

    def tracked_validate(*args, **kwargs):
        nonlocal in_validation
        in_validation = True
        try:
            return orig_validate(*args, **kwargs)
        finally:
            in_validation = False

    def tracked_read(path):
        if not in_validation:
            compare_reads.append(Path(path))
        return orig_read(path)

    monkeypatch.setattr(compare_mod, "require_valid_testcase", tracked_validate)
    monkeypatch.setattr(codec, "read", tracked_read)

    report = compare_testcase(tc_dir, eng_dir, first_failure=True)
    assert report.status == "fail"
    assert report.stopped_early is True
    assert len(report.comparisons) == 1
    assert report.comparisons[0].name == "out_0"
    assert report.comparisons[0].comparison_domain == "dequantized_reference_vs_float32_output"
    # Only out_0's 2 parameters + 1 reference + 1 actual should be read.
    assert len(compare_reads) == 4


@pytest.mark.parametrize(
    "case_kind",
    [
        "corrupt_reference",
        "corrupt_actual",
        "missing_param_dep",
        "invalid_descriptor",
        "missing_engine_output",
    ],
)
def test_compare_testcase_quantized_error_and_missing_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_kind: str
) -> None:
    import inferref.compare.compare as compare_mod

    tc_dir, eng_dir, _ = _make_multi_output_uint4_testcase(tmp_path, num_outputs=1)

    if case_kind == "missing_engine_output":
        (eng_dir / "out_0.irtensor").unlink()
        report = compare_testcase(tc_dir, eng_dir)
        assert report.status == "fail"
        assert report.comparisons[0].status == "missing"
        return

    if case_kind == "corrupt_actual":
        (eng_dir / "out_0.irtensor").write_bytes(b"not-a-valid-irtensor")
        report = compare_testcase(tc_dir, eng_dir)
        assert report.status == "error"
        assert report.comparisons[0].status == "error"
        assert report.comparisons[0].comparison_domain == "dequantized_reference_vs_float32_output"
        return

    # For cases that violate testcase validation, bypass require_valid_testcase
    # to directly verify compare_testcase's defensive STATUS_ERROR handling.
    validation = validate_testcase(tc_dir)
    manifest = json.loads(json.dumps(validation.manifest))

    if case_kind == "corrupt_reference":
        (tc_dir / "reference/out_0.irtensor").write_bytes(b"corrupt-payload")
    elif case_kind == "missing_param_dep":
        manifest["quantization_parameters"] = []
    elif case_kind == "invalid_descriptor":
        manifest["outputs"][0]["quantization"] = {"scheme": "unknown-scheme/v99"}

    validation.manifest = manifest
    monkeypatch.setattr(compare_mod, "require_valid_testcase", lambda _dir: validation)

    report = compare_testcase(tc_dir, eng_dir)
    assert report.status == "error"
    assert report.comparisons[0].status == "error"
    assert report.comparisons[0].comparison_domain == "dequantized_reference_vs_float32_output"


def test_quantization_registry_validation_and_immutability(tmp_path: Path) -> None:
    from inferref.ir.tensor_value import TensorValueRecord
    from inferref.quantization.artifacts import QuantizationRegistry
    from inferref.quantization.spec import QuantizationSpec

    package = trace(tmp_path)
    registry = QuantizationRegistry.from_values(package.graph.values)
    assert registry.has_quantization is True
    assert 1 in registry.specs

    # Immutability: frozen dataclass + MappingProxyType views.
    with pytest.raises((AttributeError, TypeError)):
        registry._specs = {}  # type: ignore[misc]
    with pytest.raises(TypeError):
        registry.specs[99] = package.graph.value(1).quantization  # type: ignore[index]

    # Embedded quantization smuggled via unknown fields must be rejected.
    smuggled = TensorValueRecord(id=50, dtype="int8", shape=(2, 3))
    smuggled.unknown["quantization"] = {"scheme": "affine-int8/v1"}
    with pytest.raises(QuantizationError, match="embedded quantization"):
        QuantizationRegistry.from_values([*package.graph.values, smuggled])

    # Non-QuantizationSpec descriptor must be rejected.
    bad_spec = TensorValueRecord(id=51, dtype="int8", shape=(2, 3), quantization={"scheme": "affine-int8/v1"})  # type: ignore[arg-type]
    with pytest.raises(QuantizationError, match="typed QuantizationSpec"):
        QuantizationRegistry.from_values([*package.graph.values, bad_spec])

    # Invalid ID types / negative IDs and duplicate IDs must be rejected.
    for bad_id in (-1, True, "5"):
        bad_rec = TensorValueRecord(id=bad_id, dtype="float32", shape=(2,))  # type: ignore[arg-type]
        with pytest.raises(QuantizationError, match="available value ID"):
            QuantizationRegistry.from_values([bad_rec])

    with pytest.raises(QuantizationError, match="duplicate value ID 10"):
        QuantizationRegistry.from_values([*package.graph.values, package.graph.value(10)])

    # Unselected invalid quantized values do not fail unrelated closures.
    extra_scale = TensorValueRecord(id=20, dtype="float32", shape=(99,))
    extra_q = TensorValueRecord(
        id=21,
        dtype="int8",
        shape=(2, 3),
        quantization=QuantizationSpec(logical_shape=(2, 3), scale_value_id=20),
    )
    reg_with_bad = QuantizationRegistry.from_values([*package.graph.values, extra_scale, extra_q])
    assert reg_with_bad.closure([0, 1, 2]).quantized_ids == (1,)
    with pytest.raises(QuantizationError, match="parameter 20"):
        reg_with_bad.closure([21])


def test_quantization_registry_memoizes_per_value_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inferref.quantization.artifacts as artifacts_mod

    package = trace(tmp_path)
    registry = artifacts_mod.QuantizationRegistry.from_values(package.graph.values)
    calls: list[int] = []
    original = artifacts_mod._validate_quantized_value

    def spy(value_id, value_dtype, value_shape, spec, lookup_dtype_shape):
        calls.append(value_id)
        return original(value_id, value_dtype, value_shape, spec, lookup_dtype_shape)

    monkeypatch.setattr(artifacts_mod, "_validate_quantized_value", spy)
    first = registry.closure([0, 1, 2])
    second = registry.closure([1, 2])
    assert first.quantized_ids == (1,)
    assert second.quantized_ids == (1,)
    assert calls == [1]

    # Failures must not be memoized.
    package.graph.value(10).shape = (1,)
    bad_registry = artifacts_mod.QuantizationRegistry.from_values(package.graph.values)
    with pytest.raises(QuantizationError, match="parameter 10"):
        bad_registry.closure([1])
    with pytest.raises(QuantizationError, match="parameter 10"):
        bad_registry.closure([1])


def _multi_boundary_quantized_trace(root: Path, num_ops: int = 6) -> TracePackage:
    from inferref.ir.graph import Graph
    from inferref.ir.manifest import Manifest
    from inferref.ir.module import ModuleRecord
    from inferref.ir.operator import OperatorRecord
    from inferref.ir.tensor_value import CaptureInfo, TensorValueRecord
    from inferref.ir.values import TensorRef
    from inferref.quantization import QuantizationSpec

    root.mkdir(parents=True, exist_ok=True)
    x_arr = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    w_arr = np.array([[2, 4, 6], [-2, 0, 2], [1, -1, 2]], dtype=np.int8)
    s_arr = np.array([0.5, 1.0, 0.25], dtype=np.float32)
    codec.write_array(root / "tensors/act.irtensor", x_arr)
    codec.write_array(root / "tensors/w.irtensor", w_arr, dtype="int8")
    codec.write_array(root / "tensors/s.irtensor", s_arr)

    modules = [
        ModuleRecord(id=0, path="model", type="Model", parent_id=None),
        ModuleRecord(id=1, path="model.block0", type="Block", parent_id=0),
        ModuleRecord(id=2, path="model.block1", type="Block", parent_id=0),
    ]
    values = [
        TensorValueRecord(
            id=0,
            dtype="float32",
            shape=x_arr.shape,
            stride=codec.contiguous_stride(x_arr.shape),
            consumers=(0,),
            role="input",
            capture=CaptureInfo(mode="full", payload="tensors/act.irtensor"),
        )
    ]
    operators = []
    prev_act = 0
    next_id = 1
    for idx in range(num_ops):
        w_id, s_id, out_id = next_id, next_id + 1, next_id + 2
        next_id += 3
        spec = QuantizationSpec(
            logical_shape=w_arr.shape,
            scale_value_id=s_id,
            scheme="affine-int8/v1",
            storage_dtype="int8",
            granularity="per_axis",
            axis=0,
        )
        values.extend(
            [
                TensorValueRecord(
                    id=s_id,
                    dtype="float32",
                    shape=s_arr.shape,
                    stride=codec.contiguous_stride(s_arr.shape),
                    role="parameter",
                    capture=CaptureInfo(mode="full", payload="tensors/s.irtensor"),
                ),
                TensorValueRecord(
                    id=w_id,
                    dtype="int8",
                    shape=w_arr.shape,
                    stride=codec.contiguous_stride(w_arr.shape),
                    consumers=(idx,),
                    role="parameter",
                    quantization=spec,
                    capture=CaptureInfo(mode="full", payload="tensors/w.irtensor"),
                ),
                TensorValueRecord(
                    id=out_id,
                    dtype="float32",
                    shape=x_arr.shape,
                    stride=codec.contiguous_stride(x_arr.shape),
                    producer=idx,
                    consumers=(idx + 1,) if idx + 1 < num_ops else (),
                    role="output" if idx + 1 == num_ops else "activation",
                    capture=CaptureInfo(mode="full", payload="tensors/act.irtensor"),
                ),
            ]
        )
        mod_id = 1 if idx < num_ops // 2 else 2
        operators.append(
            OperatorRecord(
                id=idx,
                execution_index=idx,
                namespace="inferref",
                op="linear_affine_int8",
                module_stack=(0, mod_id),
                positional_args=(TensorRef(prev_act), TensorRef(w_id)),
                result=TensorRef(out_id),
            )
        )
        prev_act = out_id

    graph = Graph(values=values, operators=operators)
    return TracePackage(manifest=Manifest(format_version="1.0"), graph=graph, modules=modules, root=root)


def test_plan_alignment_prebuilds_registry_without_to_dict_or_validate_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inferref.quantization.artifacts as artifacts_mod
    from inferref.ir.tensor_value import TensorValueRecord

    package = _multi_boundary_quantized_trace(tmp_path / "multi")
    engine = adapter()

    def forbid_to_dict(self):
        raise AssertionError("TensorValueRecord.to_dict must not be called during plan_alignment")

    def forbid_validate_registry(*args, **kwargs):
        raise AssertionError("validate_registry must not be called during plan_alignment")

    build_count = 0
    orig_from_values = artifacts_mod.QuantizationRegistry.from_values

    def tracked_from_values(values):
        nonlocal build_count
        build_count += 1
        return orig_from_values(values)

    monkeypatch.setattr(TensorValueRecord, "to_dict", forbid_to_dict)
    monkeypatch.setattr(artifacts_mod, "validate_registry", forbid_validate_registry)
    monkeypatch.setattr(artifacts_mod.QuantizationRegistry, "from_values", staticmethod(tracked_from_values))

    plan = plan_alignment(package, adapter=engine)
    assert build_count == 1
    assert len(plan.candidates) > 1
    assert all(c.runnability.eligible for c in plan.candidates)

    # Standalone boundary_requirements also skips to_dict and validate_registry.
    assert plan.inventory is not None
    req = boundary_requirements(package, plan.inventory.boundaries[0])
    assert "quantization/affine-int8/v1/per_axis" in req["features"]
    assert build_count == 2


def test_plan_alignment_observes_in_memory_value_mutations(tmp_path: Path) -> None:
    package = trace(tmp_path)
    engine = adapter()

    first = plan_alignment(package, adapter=engine)
    assert first.candidates
    assert all(c.runnability.eligible for c in first.candidates)

    # Mutating parameter capture in memory must be observed immediately (no stale cache).
    package.graph.value(10).capture.mode = "metadata"
    package.graph.value(10).capture.payload = None
    blocked = plan_alignment(package, adapter=engine)
    assert all(c.runnability.status == "blocked" and c.runnability.basis == "source" for c in blocked.candidates)

    # Mutating parameter shape in memory must fail closed with QuantizationError.
    package.graph.value(10).shape = (1,)
    with pytest.raises(QuantizationError, match="parameter 10"):
        plan_alignment(package, adapter=engine)


