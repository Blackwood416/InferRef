"""Tests for region preview (--details) and recommendation ranking (SPEC §10)."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from inferref.cli.main import EXIT_OK, main
from inferref.comparators.moe import (
    TOPK_INDEX_SET_COMPARATOR_ID,
    gated_deltanet_reference,
    moe_topk_route_combine_reference,
)
from inferref.compare import compare_testcase
from inferref.comparison.schema import ComparisonSpec
from inferref.contracts import get_contract
from inferref.ir.graph import Graph
from inferref.ir.manifest import Manifest, ModelInfo
from inferref.ir.operator import Annotation, OperatorRecord
from inferref.ir.package import TracePackage
from inferref.ir.region import RegionRecord
from inferref.ir.tensor_value import CaptureInfo, TensorValueRecord
from inferref.ir.validate import validate_package
from inferref.ir.values import TensorRef
from inferref.region.analysis import analyze_region
from inferref.region.recommend import recommend_regions
from inferref.tensor import codec
from inferref.testcase.extract import extract_region
from inferref.testcase.validate import validate_testcase


@pytest.fixture
def sample_package(tmp_path: Path) -> TracePackage:
    graph = Graph()
    # Boundary input without producer -> estimated parameter
    v_param = TensorValueRecord(
        id=1,
        dtype="float32",
        shape=(10, 10),
        producer=None,
        capture=CaptureInfo(mode="full", payload="payload_param.irtensor"),
    )
    # Boundary input with producer outside (external graph input)
    v_act = TensorValueRecord(
        id=2,
        dtype="float32",
        shape=(10, 10),
        producer=100,
        capture=CaptureInfo(mode="full", payload="payload_act.irtensor"),
    )
    # Output produced inside
    v_out = TensorValueRecord(
        id=3,
        dtype="float32",
        shape=(10, 10),
        producer=10,
        capture=CaptureInfo(mode="full", payload="payload_out.irtensor"),
    )
    op = OperatorRecord(
        id=10,
        namespace="aten",
        op="linear",
        overload="default",
        execution_index=0,
        result=TensorRef(v_out.id),
        positional_args=(TensorRef(v_act.id), TensorRef(v_param.id)),
    )
    graph.values = [v_param, v_act, v_out]
    graph.operators = [op]
    graph.reindex()

    reg = RegionRecord(
        id=0,
        name="LinearBlock",
        node_ids=(10,),
        inputs=(1, 2),
        outputs=(3,),
        semantic=Annotation(type="semantic", name="Linear"),
    )
    manifest = Manifest(model=ModelInfo(name="test_model"))
    package = TracePackage(
        root=tmp_path,
        manifest=manifest,
        graph=graph,
        regions=[reg],
    )
    return package


def test_analyze_region_details(sample_package: TracePackage):
    region = sample_package.regions[0]
    details = analyze_region(sample_package, region)
    assert details.operators == 1
    assert details.inputs == 2
    assert details.outputs == 1
    # 10*10 float32 = 400 bytes each
    assert details.parameter_bytes == 400
    assert details.activation_bytes == 800  # 1 input + 1 output
    assert details.largest_tensor == 400
    assert details.payload_coverage == 1.0
    assert details.reproducible is True
    assert details.mutation is False

    d_dict = details.to_dict()
    assert d_dict["parameter_bytes"] == {"estimated": 400}


def test_recommend_regions(sample_package: TracePackage):
    recommendations = recommend_regions(sample_package)
    assert len(recommendations) == 1
    rec = recommendations[0]
    assert rec.region_id == 0
    assert rec.score > 0
    assert any("+30: complete payload coverage" in r for r in rec.reasons)


def test_cli_region_list_details_and_recommend(sample_package: TracePackage, capsys):
    sample_package.save(sample_package.root)
    # Test region list --details --json
    assert main(["region", "list", str(sample_package.root), "--details", "--json"]) == EXIT_OK
    data = json.loads(capsys.readouterr().out)
    assert "regions" in data
    assert len(data["regions"]) == 1
    assert data["regions"][0]["parameter_bytes"] == {"estimated": 400}

    # Test region recommend --json
    assert main(["region", "recommend", str(sample_package.root), "--json"]) == EXIT_OK
    rec_data = json.loads(capsys.readouterr().out)
    assert rec_data["format"] == "inferref-region-recommendations"
    assert len(rec_data["recommendations"]) == 1


@pytest.fixture
def hybrid_trace(tmp_path: Path) -> Path:
    fixture = Path(__file__).parents[1] / "fixtures/hybrid_block/trace.py"
    trace = tmp_path / "trace"
    runpy.run_path(str(fixture))["build_trace"](trace)
    return trace


def test_hybrid_block_region_detect(hybrid_trace: Path, capsys) -> None:
    command = ["region", "detect", str(hybrid_trace), "--json"]
    assert main([*command, "--dry-run"]) == EXIT_OK
    preview = json.loads(capsys.readouterr().out)
    assert main(command) == EXIT_OK
    detected = json.loads(capsys.readouterr().out)
    assert detected["skipped"] == []
    assert detected["detections"] == preview["detections"]
    assert [
        (d["region_name"], d["node_ids"], d["confidence"], d["evidence"])
        for d in detected["detections"]
    ] == [
        ("Attention@sdpa", [0], 0.95, "operators issued from scaled_dot_product_attention()"),
        ("GatedDeltaNet@gdn", [2], 0.95, "operators issued from recurrent_gated_delta_rule()"),
        ("MoE@moe", [4], 0.90, "module moe is hybrid.Qwen3MoeSparseMoeBlock"),
    ]

    package = TracePackage.load(hybrid_trace)
    assert not [issue for issue in validate_package(package) if issue.severity == "error"]
    assert [r.name for r in package.regions] == ["Attention@sdpa", "GatedDeltaNet@gdn", "MoE@moe"]


def _extract_hybrid_case(
    trace: Path,
    region_name: str,
    contract_id: str,
    output: Path,
    comparison: ComparisonSpec | None = None,
) -> dict[str, np.ndarray]:
    assert main(["region", "detect", str(trace)]) == EXIT_OK
    package = TracePackage.load(trace)
    region = package.region(region_name)
    assert region is not None
    profile = get_contract(contract_id)
    assert profile is not None
    case = extract_region(
        package,
        region,
        output,
        input_names=profile.inputs,
        output_names=profile.outputs,
        contracts=[contract_id],
        comparison=comparison,
    )
    assert case.reproducible
    validation = validate_testcase(case.path)
    assert validation.valid, validation.to_dict()
    manifest = json.loads((case.path / "testcase.json").read_text(encoding="utf-8"))
    assert manifest["contracts"] == [contract_id]
    return {
        item["name"]: codec.read(case.path / item["payload"]).data for item in manifest["inputs"]
    }


def test_hybrid_sdpa_contract(hybrid_trace: Path, tmp_path: Path) -> None:
    case, engine = tmp_path / "case", tmp_path / "engine"
    inputs = _extract_hybrid_case(hybrid_trace, "Attention@sdpa", "attention/sdpa-gqa/v1", case)
    # With one key, the softmax has a single unit weight.
    codec.write_array(engine / "attn_output.irtensor", inputs["value"])
    assert compare_testcase(case, engine).status == "pass"


def test_hybrid_moe_routing_flip(hybrid_trace: Path, tmp_path: Path) -> None:
    case, engine = tmp_path / "case", tmp_path / "engine"
    inputs = _extract_hybrid_case(
        hybrid_trace,
        "MoE@moe",
        "moe/topk-route-combine/v1",
        case,
        comparison=ComparisonSpec(
            comparator="tensor/numeric/v1",
            outputs={"topk_indices": {"comparator": TOPK_INDEX_SET_COMPARATOR_ID}},
        ),
    )
    actual = moe_topk_route_combine_reference(**inputs)
    for role, array in actual.items():
        codec.write_array(engine / f"{role}.irtensor", array)
    assert compare_testcase(case, engine).status == "pass"

    actual["topk_indices"][0, 1] = 2
    codec.write_array(engine / "topk_indices.irtensor", actual["topk_indices"])
    report = compare_testcase(case, engine)
    assert report.status == "fail"
    failed = [item for item in report.comparisons if item.status == "fail"]
    assert [item.name for item in failed] == ["topk_indices"]
    flip = failed[0].diagnostics[0]
    assert flip["code"] == "routing_flip"
    assert flip["token"] == 0
    assert flip["missing_indices"] == [1]
    assert flip["unexpected_indices"] == [2]
    assert flip["logit_margin"] == 3.0
    assert flip["classification"] == "gross"


def test_hybrid_gdn_missing_decay(hybrid_trace: Path, tmp_path: Path) -> None:
    case, engine = tmp_path / "case", tmp_path / "engine"
    inputs = _extract_hybrid_case(
        hybrid_trace,
        "GatedDeltaNet@gdn",
        "recurrence/gated-deltanet/v1",
        case,
        comparison=ComparisonSpec(comparator="tensor/numeric/v1"),
    )
    for role, array in gated_deltanet_reference(**inputs).items():
        codec.write_array(engine / f"{role}.irtensor", array)
    assert compare_testcase(case, engine).status == "pass"

    # Drop the decayed previous state, keeping the delta update intact.
    inputs["decay"] = np.zeros_like(inputs["decay"])
    for role, array in gated_deltanet_reference(**inputs).items():
        codec.write_array(engine / f"{role}.irtensor", array)
    report = compare_testcase(case, engine)
    assert report.status == "fail"
    assert {item.name for item in report.comparisons if item.status == "fail"} == {
        "output",
        "state_out",
    }
