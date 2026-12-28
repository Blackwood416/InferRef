"""Tests for cached trace validation, typed closure projection, and indexed extraction lookups."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inferref.ir.graph import Graph, GraphIO
from inferref.ir.manifest import Manifest
from inferref.ir.operator import OperatorRecord
from inferref.ir.package import TracePackage
from inferref.ir.region import RegionRecord
from inferref.ir.tensor_value import CaptureInfo, TensorValueRecord
from inferref.ir.values import TensorRef
from inferref.quantization.artifacts import (
    validate_graph_quantization_closure,
    validate_trace_metadata,
)
from inferref.quantization.spec import QuantizationError, QuantizationSpec
from inferref.tensor import codec
from inferref.testcase.extract import ExtractionError, extract_operator, extract_region


class _CountingList(list):
    """List subclass that counts full iterations for regression assertions."""

    def __init__(self, items: Any = ()) -> None:
        super().__init__(items)
        self.iter_count = 0

    def __iter__(self):
        self.iter_count += 1
        return super().__iter__()


def _build_package(
    root: Path | None,
    *,
    quantized: bool = False,
    save_and_load: bool = True,
) -> TracePackage:
    act_payload: str | None = None
    w_payload: str | None = None
    s_payload: str | None = None
    if root is not None:
        root.mkdir(parents=True, exist_ok=True)
        (root / "tensors").mkdir(exist_ok=True)
        act_payload = "tensors/act.irtensor"
        codec.write_array(root / act_payload, np.zeros((2, 4), dtype=np.float32))
        if quantized:
            w_payload = "tensors/w.irtensor"
            s_payload = "tensors/scale.irtensor"
            codec.write_array(root / w_payload, np.ones((4, 4), dtype=np.int8))
            codec.write_array(root / s_payload, np.ones((4,), dtype=np.float32))

    # Intentionally non-monotonic IDs in graph.values to test original order preservation.
    v_out1 = TensorValueRecord(
        id=30,
        dtype="float32",
        shape=(2, 4),
        stride=(4, 1),
        role="activation",
        producer=1,
        capture=CaptureInfo(mode="full" if act_payload else "metadata", payload=act_payload),
    )
    v_in = TensorValueRecord(
        id=10,
        dtype="float32",
        shape=(2, 4),
        stride=(4, 1),
        role="input",
        capture=CaptureInfo(mode="full" if act_payload else "metadata", payload=act_payload),
    )
    v_mid = TensorValueRecord(
        id=20,
        dtype="float32",
        shape=(2, 4),
        stride=(4, 1),
        role="activation",
        producer=0,
        capture=CaptureInfo(mode="full" if act_payload else "metadata", payload=act_payload),
    )
    values = [v_out1, v_in, v_mid]
    if quantized:
        v_scale = TensorValueRecord(
            id=50,
            dtype="float32",
            shape=(4,),
            stride=(1,),
            role="parameter",
            capture=CaptureInfo(mode="full" if s_payload else "metadata", payload=s_payload),
        )
        v_weight = TensorValueRecord(
            id=40,
            dtype="int8",
            shape=(4, 4),
            stride=(4, 1),
            role="parameter",
            capture=CaptureInfo(mode="full" if w_payload else "metadata", payload=w_payload),
            quantization=QuantizationSpec(
                logical_shape=(4, 4),
                scale_value_id=50,
                granularity="per_axis",
                axis=0,
                scheme="affine-int8/v1",
                storage_dtype="int8",
            ),
        )
        values.extend([v_scale, v_weight])
        op0 = OperatorRecord(
            id=0,
            execution_index=0,
            op="linear",
            positional_args=(TensorRef(10), TensorRef(40)),
            result=TensorRef(20),
        )
    else:
        op0 = OperatorRecord(
            id=0,
            execution_index=0,
            op="relu",
            positional_args=(TensorRef(10),),
            result=TensorRef(20),
        )
    op1 = OperatorRecord(
        id=1,
        execution_index=1,
        op="relu",
        positional_args=(TensorRef(20),),
        result=TensorRef(30),
    )

    regions = [
        RegionRecord(id=0, name="outer", node_ids=(0, 1), inputs=(10,), outputs=(30,)),
        RegionRecord(id=1, name="tie_first", node_ids=(0,), inputs=(10,), outputs=(20,)),
        RegionRecord(id=2, name="tie_second", node_ids=(0,), inputs=(10,), outputs=(20,)),
    ]
    package = TracePackage(
        manifest=Manifest(format_version="1.0" if quantized else "0.1"),
        graph=Graph(
            operators=[op0, op1],
            values=values,
            inputs=[GraphIO("x", TensorRef(10))],
            outputs=[GraphIO("y", TensorRef(30))],
        ),
        regions=regions,
    )
    if root is not None and save_and_load:
        package.save(root)
        return TracePackage.load(root)
    return package


@pytest.mark.parametrize("quantized", [False, True])
def test_extract_skips_to_dict_and_validate_registry_on_loaded_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quantized: bool
) -> None:
    package = _build_package(tmp_path / "trace.irtrace", quantized=quantized)

    from inferref.quantization import artifacts as q_artifacts

    orig_validate_registry = q_artifacts.validate_registry

    def _forbid_to_dict(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("TensorValueRecord.to_dict must not be called during extraction")

    def _guard_validate_registry(records: list[dict[str, Any]], roots: Any = None) -> Any:
        if roots is not None:
            raise AssertionError("validate_registry must not be called with roots during extraction")
        return orig_validate_registry(records, roots)

    monkeypatch.setattr(TensorValueRecord, "to_dict", _forbid_to_dict)
    monkeypatch.setattr(q_artifacts, "validate_registry", _guard_validate_registry)

    op_case = extract_operator(package, 0, tmp_path / "op_case")
    reg_case = extract_region(package, package.regions[0], tmp_path / "reg_case")

    op_manifest = json.loads((op_case.path / "testcase.json").read_text(encoding="utf-8"))
    reg_manifest = json.loads((reg_case.path / "testcase.json").read_text(encoding="utf-8"))

    # Values preserve original graph.values order (not sorted by id).
    expected_op_order = [10, 20, 50, 40] if quantized else [10, 20]
    assert [v["id"] for v in op_manifest["values"]] == expected_op_order
    expected_reg_order = [30, 10, 20, 50, 40] if quantized else [30, 10, 20]
    assert [v["id"] for v in reg_manifest["values"]] == expected_reg_order

    # Provenance region picks smallest containing region, breaking ties by first in package.regions.
    assert op_manifest["outputs"][0]["producer"]["region"] == "tie_first"
    assert reg_manifest["outputs"][0]["producer"]["region"] == "outer"


@pytest.mark.parametrize("quantized", [False, True])
def test_extract_skips_to_dict_on_saved_and_in_memory_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quantized: bool
) -> None:
    from inferref.quantization import artifacts as q_artifacts

    orig_validate_registry = q_artifacts.validate_registry

    # Unvalidated in-memory package: validates directly without to_dict, then caches.
    package = _build_package(None, quantized=quantized, save_and_load=False)

    def _forbid_to_dict(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("TensorValueRecord.to_dict must not be called")

    def _guard_validate_registry(records: list[dict[str, Any]], roots: Any = None) -> Any:
        if roots is not None:
            raise AssertionError("validate_registry must not be called with roots during extraction")
        return orig_validate_registry(records, roots)

    monkeypatch.setattr(TensorValueRecord, "to_dict", _forbid_to_dict)
    monkeypatch.setattr(q_artifacts, "validate_registry", _guard_validate_registry)

    extract_operator(package, 0, tmp_path / "mem_case_0")
    assert package._has_valid_metadata_cache()
    extract_operator(package, 1, tmp_path / "mem_case_1")

    # After save(), cache stays valid without re-validation.
    monkeypatch.undo()
    saved_pkg = _build_package(tmp_path / "saved.irtrace", quantized=quantized, save_and_load=False)
    saved_pkg.save(tmp_path / "saved.irtrace")
    monkeypatch.setattr(TensorValueRecord, "to_dict", _forbid_to_dict)
    monkeypatch.setattr(q_artifacts, "validate_registry", _guard_validate_registry)
    extract_operator(saved_pkg, 0, tmp_path / "saved_case")


def test_region_index_avoids_linear_scan_per_extraction_and_invalidates(
    tmp_path: Path,
) -> None:
    package = _build_package(tmp_path / "trace.irtrace", quantized=False)
    counting_regions = _CountingList(package.regions)
    package.regions = counting_regions

    for i in range(4):
        extract_operator(package, 0, tmp_path / f"case_{i}")

    # Regions list was scanned only once to populate the lazy index.
    assert counting_regions.iter_count == 1

    # Appending a new smaller/different region invalidates the cache.
    counting_regions.append(
        RegionRecord(id=99, name="solo_op1", node_ids=(1,), inputs=(20,), outputs=(30,))
    )
    case_after_append = extract_operator(package, 1, tmp_path / "case_after_append")
    manifest = json.loads((case_after_append.path / "testcase.json").read_text(encoding="utf-8"))
    assert manifest["outputs"][0]["producer"]["region"] == "solo_op1"
    assert counting_regions.iter_count == 2

    # Replacing package.regions with a new list of the same length also invalidates.
    new_regions = _CountingList(
        [
            RegionRecord(id=0, name="outer", node_ids=(0, 1), inputs=(10,), outputs=(30,)),
            RegionRecord(id=1, name="renamed_op0", node_ids=(0,), inputs=(10,), outputs=(20,)),
            RegionRecord(id=2, name="tie_second", node_ids=(0,), inputs=(10,), outputs=(20,)),
            RegionRecord(id=99, name="solo_op1", node_ids=(1,), inputs=(20,), outputs=(30,)),
        ]
    )
    package.regions = new_regions
    case_after_replace = extract_operator(package, 0, tmp_path / "case_after_replace")
    manifest2 = json.loads((case_after_replace.path / "testcase.json").read_text(encoding="utf-8"))
    assert manifest2["outputs"][0]["producer"]["region"] == "renamed_op0"
    assert new_regions.iter_count == 1

    # Mutating a region in place and calling save_regions() invalidates the cache.
    new_regions[1] = RegionRecord(id=1, name="saved_op0", node_ids=(0,), inputs=(10,), outputs=(20,))
    package.save_regions()
    case_after_save = extract_operator(package, 0, tmp_path / "case_after_save")
    manifest3 = json.loads((case_after_save.path / "testcase.json").read_text(encoding="utf-8"))
    assert manifest3["outputs"][0]["producer"]["region"] == "saved_op0"


def test_metadata_validation_cache_invalidation(tmp_path: Path) -> None:
    package = _build_package(tmp_path / "trace.irtrace", quantized=True)
    assert package._has_valid_metadata_cache()
    assert validate_trace_metadata(package) is package._quantization_closure

    # 1. Mutating manifest.format_version invalidates cache and rejects quantized trace on 0.1.
    package.manifest.format_version = "0.1"
    assert not package._has_valid_metadata_cache()
    with pytest.raises(QuantizationError, match="format_version 1.0"):
        validate_trace_metadata(package)
    package.manifest.format_version = "1.0"
    validate_trace_metadata(package)
    assert package._has_valid_metadata_cache()

    # 2. Mutating manifest.format invalidates cache.
    package.manifest.format = "bogus-format"
    assert not package._has_valid_metadata_cache()
    with pytest.raises(ValueError):
        validate_trace_metadata(package)
    package.manifest.format = "inferref-trace"
    validate_trace_metadata(package)
    assert package._has_valid_metadata_cache()

    # 3. Appending to graph.values invalidates cache (catches duplicate value IDs).
    package.graph.values.append(package.graph.value(50))
    assert not package._has_valid_metadata_cache()
    with pytest.raises(QuantizationError, match="duplicate value ID"):
        validate_trace_metadata(package)
    package.graph.values.pop()
    validate_trace_metadata(package)
    assert package._has_valid_metadata_cache()

    # 4. Replacing graph.values list with same length invalidates cache (catches smuggled unknown).
    smuggled = replace(package.graph.value(10))
    smuggled.unknown = {"quantization": {"scheme": "affine-int8/v1"}}
    replaced_values = [smuggled if v.id == 10 else v for v in package.graph.values]
    package.graph.values = replaced_values
    assert not package._has_valid_metadata_cache()
    with pytest.raises(QuantizationError, match="embedded quantization metadata"):
        validate_trace_metadata(package)


def test_validate_graph_quantization_closure_fail_closed(tmp_path: Path) -> None:
    package = _build_package(tmp_path / "trace.irtrace", quantized=True)
    closure = validate_graph_quantization_closure(package.graph, [10, 40, 20])
    assert closure.quantized_ids == (40,)
    assert closure.parameter_ids == (50,)
    assert closure.value_ids == (10, 20, 40, 50)

    # Missing root value ID fails closed.
    with pytest.raises(QuantizationError, match="missing tensor value ID 999"):
        validate_graph_quantization_closure(package.graph, [999])

    # Nested quantized parameter fails closed.
    package.graph.value(50).quantization = QuantizationSpec(
        logical_shape=(4,),
        scale_value_id=10,
        granularity="per_tensor",
        scheme="affine-int8/v1",
        storage_dtype="int8",
    )
    with pytest.raises(QuantizationError, match="nested quantized parameters"):
        validate_graph_quantization_closure(package.graph, [40])


@pytest.mark.parametrize(
    "bad_name",
    ["../escaped_canary", r"..\escaped_canary", "nested/out", "C:out", "..", ".", "CON"],
)
def test_extract_rejects_unsafe_explicit_role_names(
    tmp_path: Path, bad_name: str
) -> None:
    package = _build_package(tmp_path / "trace.irtrace", quantized=False)
    out_dir = tmp_path / "extracted_op"
    with pytest.raises(ExtractionError, match="safe single path component"):
        extract_operator(package, 0, out_dir, output_names=[bad_name])
    assert not out_dir.exists()
    assert not (tmp_path / "escaped_canary.irtensor").exists()

    region_dir = tmp_path / "extracted_region"
    region = package.regions[0]
    with pytest.raises(ExtractionError, match="safe single path component"):
        extract_region(package, region, region_dir, input_names=[bad_name])
    assert not region_dir.exists()
