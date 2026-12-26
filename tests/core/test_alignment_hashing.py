"""Regression tests for trace metadata hashing package reuse and direct JSON scan."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inferref.alignment.hashing import (
    HashingError,
    canonical_json_sha256,
    sha256_file,
    trace_metadata_manifest,
    trace_metadata_sha256,
)
from inferref.ir.graph import Graph, GraphIO
from inferref.ir.manifest import Manifest
from inferref.ir.operator import OperatorRecord
from inferref.ir.package import TracePackage
from inferref.ir.tensor_value import CaptureInfo, TensorValueRecord
from inferref.ir.values import TensorRef
from inferref.ir.version import QUANTIZED_FORMAT_VERSION
from inferref.quantization.artifacts import validate_trace_metadata
from inferref.quantization.spec import QuantizationError, QuantizationSpec
from inferref.tensor import codec


def _build_plain_trace(root: Path, n_ops: int = 8) -> TracePackage:
    values = [
        TensorValueRecord(
            id=0,
            dtype="float32",
            shape=(2, 3),
            stride=(3, 1),
            role="input",
            capture=CaptureInfo(mode="metadata"),
        )
    ]
    ops = []
    for i in range(n_ops):
        out_id = i + 1
        values.append(
            TensorValueRecord(
                id=out_id,
                dtype="float32",
                shape=(2, 3),
                stride=(3, 1),
                producer=i,
                role="activation" if i < n_ops - 1 else "output",
                capture=CaptureInfo(mode="metadata"),
            )
        )
        ops.append(
            OperatorRecord(
                id=i,
                execution_index=i,
                namespace="aten",
                op="add",
                overload="Tensor",
                positional_args=(TensorRef(i), TensorRef(0)),
                result=TensorRef(out_id),
            )
        )
    pkg = TracePackage(
        manifest=Manifest(),
        graph=Graph(
            operators=ops,
            values=values,
            inputs=[GraphIO("x", TensorRef(0))],
            outputs=[GraphIO("y", TensorRef(n_ops))],
        ),
    )
    pkg.save(root)
    return TracePackage.load(root)


def _build_quantized_trace(root: Path) -> TracePackage:
    scale_spec = QuantizationSpec(
        scheme="affine-int8/v1",
        granularity="per_axis",
        storage_dtype="int8",
        logical_shape=(2, 3),
        scale_value_id=10,
        axis=0,
    )
    values = [
        TensorValueRecord(
            id=0,
            dtype="float32",
            shape=(1, 3),
            stride=(3, 1),
            role="input",
            capture=CaptureInfo(mode="full", payload="tensors/v0.irtensor"),
        ),
        TensorValueRecord(
            id=1,
            dtype="int8",
            shape=(2, 3),
            stride=(3, 1),
            role="parameter",
            capture=CaptureInfo(mode="full", payload="tensors/v1.irtensor"),
            quantization=scale_spec,
        ),
        TensorValueRecord(
            id=10,
            dtype="float32",
            shape=(2,),
            stride=(1,),
            role="parameter",
            capture=CaptureInfo(mode="full", payload="tensors/v10.irtensor"),
        ),
        TensorValueRecord(
            id=2,
            dtype="float32",
            shape=(1, 2),
            stride=(2, 1),
            producer=0,
            role="output",
            capture=CaptureInfo(mode="full", payload="tensors/v2.irtensor"),
        ),
    ]
    ops = [
        OperatorRecord(
            id=0,
            execution_index=0,
            namespace="aten",
            op="linear",
            positional_args=(TensorRef(0), TensorRef(1)),
            result=TensorRef(2),
        )
    ]
    pkg = TracePackage(
        manifest=Manifest(format_version=QUANTIZED_FORMAT_VERSION),
        graph=Graph(
            operators=ops,
            values=values,
            inputs=[GraphIO("x", TensorRef(0))],
            outputs=[GraphIO("y", TensorRef(2))],
        ),
    )
    pkg.save(root)
    codec.write_array(root / "tensors/v0.irtensor", np.ones((1, 3), dtype=np.float32))
    codec.write_array(
        root / "tensors/v1.irtensor",
        np.array([[1, 2, 3], [-1, 0, 2]], dtype=np.int8),
    )
    codec.write_array(
        root / "tensors/v10.irtensor",
        np.array([0.5, 0.25], dtype=np.float32),
    )
    codec.write_array(
        root / "tensors/v2.irtensor",
        np.array([[3.0, 0.25]], dtype=np.float32),
    )
    return TracePackage.load(root)


def _reference_trace_metadata_manifest(root: Path) -> list[dict[str, Any]]:
    """Reference implementation matching the original TracePackage.load behavior."""
    names = (
        "manifest.json",
        "graph.json",
        "modules.json",
        "sources.json",
        "regions.json",
        "storages.json",
    )
    entries: list[dict[str, Any]] = []
    for name in names:
        candidate = root / name
        if not candidate.exists():
            continue
        entries.append(
            {
                "path": name,
                "kind": "file",
                "size": candidate.stat().st_size,
                "sha256": sha256_file(candidate),
            }
        )
    package = TracePackage.load(root)
    closure = validate_trace_metadata(package)
    if closure:
        payloads = set()
        for value_id in (*closure.quantized_ids, *closure.parameter_ids):
            value = package.graph.value(value_id)
            if value.capture.mode == "full" and value.capture.payload:
                payloads.add(value.capture.payload)
        for relative in sorted(payloads):
            candidate = package.tensor_payload_path(relative)
            entries.append(
                {
                    "path": relative,
                    "kind": "file",
                    "size": candidate.stat().st_size,
                    "sha256": sha256_file(candidate),
                }
            )
    return entries


def test_non_quantized_trace_skips_load_validation_and_to_dict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "plain.irtrace"
    pkg = _build_plain_trace(root)
    expected_manifest = _reference_trace_metadata_manifest(root)
    expected_digest = canonical_json_sha256(expected_manifest)

    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("must not be called during trace_metadata_sha256")

    monkeypatch.setattr(TracePackage, "load", classmethod(_forbid))
    monkeypatch.setattr(
        "inferref.quantization.artifacts.validate_trace_metadata", _forbid
    )
    monkeypatch.setattr("inferref.quantization.artifacts.validate_registry", _forbid)
    monkeypatch.setattr(TensorValueRecord, "to_dict", _forbid)

    assert trace_metadata_manifest(root) == expected_manifest
    assert trace_metadata_sha256(root) == expected_digest
    assert trace_metadata_manifest(root, package=pkg) == expected_manifest
    assert trace_metadata_sha256(root, package=pkg) == expected_digest


def test_quantized_trace_skips_load_and_reuses_cached_closure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "quantized.irtrace"
    pkg = _build_quantized_trace(root)
    expected_manifest = _reference_trace_metadata_manifest(root)
    expected_digest = canonical_json_sha256(expected_manifest)

    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("must not be called during trace_metadata_sha256")

    monkeypatch.setattr(TracePackage, "load", classmethod(_forbid))
    monkeypatch.setattr(
        "inferref.quantization.artifacts.validate_trace_metadata", _forbid
    )
    monkeypatch.setattr(TensorValueRecord, "to_dict", _forbid)

    # Path-only call inspects JSON directly without TracePackage.load or to_dict
    assert trace_metadata_manifest(root) == expected_manifest
    assert trace_metadata_sha256(root) == expected_digest

    # Loaded-package call also skips validate_registry by reusing cached closure
    monkeypatch.setattr("inferref.quantization.artifacts.validate_registry", _forbid)
    assert trace_metadata_manifest(root, package=pkg) == expected_manifest
    assert trace_metadata_sha256(root, package=pkg) == expected_digest


def test_loaded_package_still_hashes_live_quantization_payloads(tmp_path: Path) -> None:
    root = tmp_path / "quantized.irtrace"
    pkg = _build_quantized_trace(root)
    before = trace_metadata_sha256(root, package=pkg)

    codec.write_array(
        root / "tensors/v10.irtensor",
        np.array([1.0, 2.0], dtype=np.float32),
    )
    after_with_pkg = trace_metadata_sha256(root, package=pkg)
    after_path_only = trace_metadata_sha256(root)

    assert after_with_pkg != before
    assert after_with_pkg == after_path_only


def test_stale_package_falls_back_to_direct_json_inspection(tmp_path: Path) -> None:
    root = tmp_path / "plain.irtrace"
    pkg = _build_plain_trace(root)
    manifest_path = root / "manifest.json"
    graph_path = root / "graph.json"
    original_manifest = manifest_path.read_text(encoding="utf-8")

    # Unsupported format_version on disk must be caught even when passing stale pkg
    bad_manifest = json.loads(original_manifest)
    bad_manifest["format_version"] = "9.0"
    manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported trace format_version"):
        trace_metadata_sha256(root, package=pkg)

    # Restore manifest, inject quantization descriptor on format_version 0.1
    manifest_path.write_text(original_manifest, encoding="utf-8")
    graph_data = json.loads(graph_path.read_text(encoding="utf-8"))
    graph_data["values"][0]["quantization"] = {"scheme": "affine-int8/v1"}
    graph_path.write_text(json.dumps(graph_data), encoding="utf-8")
    with pytest.raises(QuantizationError, match="format_version 1.0"):
        trace_metadata_sha256(root, package=pkg)

    # Unicode-escaped "quantization" key must not bypass direct JSON inspection
    escaped_json = json.dumps(graph_data).replace('"quantization"', '"\\u0071uantization"')
    graph_path.write_text(escaped_json, encoding="utf-8")
    with pytest.raises(QuantizationError, match="format_version 1.0"):
        trace_metadata_sha256(root)


def test_trace_metadata_error_contracts_and_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "quantized.irtrace"
    pkg = _build_quantized_trace(root)

    # Symlinked quantization payload rejected for both path-only and package=pkg
    target = root / "tensors/v10.irtensor"
    link = root / "tensors/linked.irtensor"
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    pkg.graph.value(10).capture.payload = "tensors/linked.irtensor"
    pkg.save(root)
    with pytest.raises(HashingError, match="linked quantization"):
        trace_metadata_sha256(root)
    with pytest.raises(HashingError, match="linked quantization"):
        trace_metadata_sha256(root, package=pkg)

    # Missing required metadata file
    (root / "graph.json").unlink()
    with pytest.raises(HashingError, match="missing required trace metadata file"):
        trace_metadata_sha256(root)
