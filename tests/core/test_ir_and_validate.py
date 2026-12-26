"""Trace IR schema and validation tests (IR §46, §48).

The validator's ten invariants are exercised with deliberately corrupted
packages: a validator that never fires is worthless, so each invariant has a
negative case.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inferref.ir.graph import Graph, GraphIO
from inferref.ir.manifest import Manifest
from inferref.ir.module import ModuleRecord, path_matches
from inferref.ir.operator import AliasEffect, Effects, OperatorRecord, StorageMutation
from inferref.ir.package import TracePackage
from inferref.ir.region import RegionRecord
from inferref.ir.source import SourceFrame, SourceRecord
from inferref.ir.tensor_value import CaptureInfo, Device, TensorValueRecord
from inferref.ir.validate import validate_package
from inferref.ir.values import (
    DictValue,
    ListValue,
    NoneValue,
    OpaqueValue,
    ScalarValue,
    StringValue,
    TensorRef,
    TupleValue,
    value_from_dict,
)
from inferref.ir.version import check_format_version
from inferref.region.boundary import derive_boundary, nodes_between, nodes_for_module


def _tensor(value_id: int, shape=(2, 2), **kwargs) -> TensorValueRecord:
    return TensorValueRecord(
        id=value_id,
        dtype=kwargs.pop("dtype", "float32"),
        shape=shape,
        stride=kwargs.pop("stride", tuple(reversed([1] * len(shape)))
                          if len(shape) < 2 else (shape[1], 1)),
        storage_id=kwargs.pop("storage_id", value_id),
        storage_version=kwargs.pop("storage_version", 0),
        **kwargs,
    )


def _package() -> TracePackage:
    """A minimal but valid two-operator package."""
    values = [_tensor(1), _tensor(2), _tensor(3), _tensor(4)]
    ops = [
        OperatorRecord(
            id=1, execution_index=0, namespace="aten", op="mm", overload="default",
            positional_args=(TensorRef(1), TensorRef(2)), result=TensorRef(3),
        ),
        OperatorRecord(
            id=2, execution_index=1, namespace="aten", op="add", overload="Tensor",
            positional_args=(TensorRef(3), TensorRef(1)), result=TensorRef(4),
        ),
    ]
    graph = Graph(
        operators=ops,
        values=values,
        inputs=[GraphIO("a", TensorRef(1)), GraphIO("b", TensorRef(2))],
        outputs=[GraphIO("out", TensorRef(4))],
    )
    graph.recompute_links()
    return TracePackage(manifest=Manifest(), graph=graph)


def _errors(package: TracePackage) -> list[str]:
    return [str(i) for i in validate_package(package) if i.severity == "error"]


def test_capture_degradation_metadata_roundtrip() -> None:
    capture = CaptureInfo(
        mode="hash",
        requested_mode="full",
        degraded_reason="max_capture_elements",
        limit=1_000_000,
        logical_numel=4_194_304,
    )

    encoded = capture.to_dict()
    decoded = CaptureInfo.from_dict(encoded)

    assert encoded == {
        "mode": "hash",
        "requested_mode": "full",
        "degraded_reason": "max_capture_elements",
        "limit": 1_000_000,
        "logical_numel": 4_194_304,
    }
    assert decoded == capture


# -- happy path ------------------------------------------------------------


def test_minimal_package_is_valid() -> None:
    assert _errors(_package()) == []


def test_package_roundtrips_through_disk(tmp_path: Path) -> None:
    package = _package()
    package.modules = [ModuleRecord(id=1, path="layers.0", type="torch.nn.Module")]
    package.sources = [
        SourceRecord(id=1, primary=SourceFrame("m.py", 10, "forward"),
                     stack=(SourceFrame("m.py", 10, "forward"),))
    ]
    package.save(tmp_path / "trace")

    reloaded = TracePackage.load(tmp_path / "trace")
    assert len(reloaded.graph.operators) == 2
    assert len(reloaded.graph.values) == 4
    assert reloaded.graph.op(1).canonical_name == "aten.mm.default"
    assert reloaded.modules[0].path == "layers.0"
    assert str(reloaded.sources[0].primary) == "m.py:10 in forward"
    assert _errors(reloaded) == []


def test_package_save_to_new_root_copies_payloads(tmp_path: Path) -> None:
    import numpy as np

    from inferref.tensor import codec

    package = _package()
    source = tmp_path / "source"
    package.save(source)
    codec.write_array(source / "tensors" / "v1.irtensor", np.zeros((2, 2), np.float32))
    package.graph.value(1).capture = CaptureInfo(
        mode="full", payload="tensors/v1.irtensor"
    )
    package.save(source)

    loaded = TracePackage.load(source)
    destination = tmp_path / "destination"
    loaded.save(destination)

    copied = TracePackage.load(destination)
    assert (destination / "tensors" / "v1.irtensor").is_file()
    assert _errors(copied) == []


# -- invariants 1 & 2: reference integrity ---------------------------------


def test_invariant_2_missing_value_is_reported() -> None:
    package = _package()
    package.graph.operators[0].positional_args = (TensorRef(1), TensorRef(999))
    package.graph.recompute_links()
    assert any("missing value:999" in e for e in _errors(package))


def test_invariant_1_missing_source_is_reported() -> None:
    package = _package()
    package.sources = [SourceRecord(id=1)]
    package.graph.operators[0].source_id = 42
    assert any("missing source:42" in e for e in _errors(package))


def test_invariant_1_missing_module_is_reported() -> None:
    package = _package()
    package.modules = [ModuleRecord(id=1, path="a")]
    package.graph.operators[0].module_stack = (99,)
    assert any("missing module:99" in e for e in _errors(package))


def test_duplicate_record_ids_are_reported_before_reindex() -> None:
    package = _package()
    package.graph.values.append(_tensor(1))
    package.graph.operators.append(
        OperatorRecord(id=1, execution_index=2, namespace="aten", op="neg")
    )

    errors = _errors(package)
    assert any("duplicate value id 1" in error for error in errors)
    assert any("duplicate operator id 1" in error for error in errors)


def test_alias_effect_endpoints_must_belong_to_operator() -> None:
    package = _package()
    package.graph.op(1).effects = Effects(
        aliases=(AliasEffect(output_value_id=4, input_value_id=3, relationship="view"),)
    )

    errors = _errors(package)
    assert any("alias output value:4 is not an output" in error for error in errors)
    assert any("alias input value:3 is not an input" in error for error in errors)


def test_alias_effect_relationship_and_identity_are_validated() -> None:
    package = _package()
    package.graph.value(1).runtime_object_id = 10
    package.graph.value(3).runtime_object_id = 11
    package.graph.op(1).effects = Effects(
        aliases=(
            AliasEffect(3, 1, "same_object"),
            AliasEffect(3, 2, "view"),
            AliasEffect(3, 1, "future_alias"),
        )
    )

    errors = _errors(package)
    assert any("different runtime_object_id" in error for error in errors)
    assert any("view alias does not share one storage_id" in error for error in errors)
    assert any("unknown alias relationship 'future_alias'" in error for error in errors)


def test_duplicate_mutation_and_alias_effects_are_rejected() -> None:
    package = _package()
    mutation = StorageMutation(storage_id=1, version_before=0, version_after=1)
    alias = AliasEffect(3, 1, "unknown_alias")
    package.graph.op(1).effects = Effects(
        mutated_storages=(mutation, mutation), aliases=(alias, alias)
    )

    errors = _errors(package)
    assert any("mutated more than once" in error for error in errors)
    assert any("duplicate alias effect" in error for error in errors)


# -- invariant 3: execution order ------------------------------------------


def test_invariant_3_duplicate_execution_index() -> None:
    package = _package()
    package.graph.operators[1].execution_index = 0
    assert any("duplicate execution_index" in e for e in _errors(package))


def test_invariant_3_negative_execution_index() -> None:
    package = _package()
    package.graph.operators[0].execution_index = -5
    assert any("negative execution_index" in e for e in _errors(package))


# -- invariants 4 & 5: producer / consumer ---------------------------------


def test_invariant_4_wrong_producer() -> None:
    package = _package()
    package.graph.value(3).producer = 2      # actually produced by op 1
    assert any("producer recorded as 2" in e for e in _errors(package))


def test_invariant_5_wrong_consumers() -> None:
    package = _package()
    package.graph.value(1).consumers = (1,)  # op 2 also consumes it
    assert any("consumers recorded as" in e for e in _errors(package))


# -- invariant 6: rank consistency -----------------------------------------


def test_invariant_6_rank_mismatch() -> None:
    package = _package()
    package.graph.value(1).stride = (1,)     # shape is rank 2
    assert any("rank mismatch" in e for e in _errors(package))


def test_invariant_6_unknown_dtype() -> None:
    package = _package()
    package.graph.value(1).dtype = "float128"
    assert any("unknown dtype" in e for e in _errors(package))


# -- invariant 7: storage versions never decrease --------------------------


def test_invariant_7_version_going_backwards() -> None:
    package = _package()
    # value 1 is consumed by op 1 (index 0) and op 2 (index 1); make the later
    # observation claim an older version of the same storage.
    package.graph.value(3).storage_id = 1
    package.graph.value(3).storage_version = 5
    package.graph.value(4).storage_id = 1
    package.graph.value(4).storage_version = 2
    assert any("version went backwards" in e for e in _errors(package))


def test_invariant_7_mutation_must_advance_version() -> None:
    package = _package()
    package.graph.operators[0].effects = Effects(
        mutated_storages=(StorageMutation(storage_id=1, version_before=3,
                                          version_after=3),)
    )
    assert any("does not advance version" in e for e in _errors(package))


def test_invariant_7_mutation_cannot_skip_generations() -> None:
    package = _package()
    package.graph.operators[0].effects = Effects(
        mutated_storages=(
            StorageMutation(storage_id=1, version_before=7, version_after=9),
        )
    )

    errors = _errors(package)
    assert any("skips generations (7 -> 9)" in error for error in errors)
    assert any("does not match observed version (0 != 7)" in error for error in errors)


def test_invariant_7_mutation_must_be_connected_to_tensor_input() -> None:
    package = _package()
    package.graph.operators[0].effects = Effects(
        mutated_storages=(
            StorageMutation(storage_id=99, version_before=0, version_after=1),
        )
    )

    assert any(
        "storage:99 mutation is not connected to a tensor input" in error
        for error in _errors(package)
    )


def test_invariant_7_mutation_effect_advances_high_water_without_tensor_result() -> None:
    values = [
        _tensor(1, storage_id=1, storage_version=0),
        _tensor(2, storage_id=1, storage_version=0),
        _tensor(3, storage_id=3, storage_version=0),
    ]
    mutate = OperatorRecord(
        id=1,
        execution_index=0,
        namespace="custom",
        op="update_cache",
        overload="default",
        positional_args=(TensorRef(1),),
        result=NoneValue(),
        effects=Effects(
            mutated_storages=(
                StorageMutation(storage_id=1, version_before=0, version_after=1),
            )
        ),
    )
    stale_read = OperatorRecord(
        id=2,
        execution_index=1,
        namespace="custom",
        op="read_cache",
        overload="default",
        positional_args=(TensorRef(2),),
        result=TensorRef(3),
    )
    graph = Graph(operators=[mutate, stale_read], values=values)
    graph.recompute_links()
    package = TracePackage(manifest=Manifest(), graph=graph)

    assert any("version went backwards" in error for error in _errors(package))


def test_mutation_effect_produces_unreturned_storage_alias() -> None:
    """A base tensor at version_after is caused by copy_, not an input."""
    values = [
        _tensor(1, storage_id=1, storage_version=0),  # target before write
        _tensor(2, storage_id=1, storage_version=1),  # copy_ target result
        _tensor(3, storage_id=1, storage_version=1),  # base cache after write
        _tensor(4, shape=(1, 2), storage_id=1, storage_version=1),  # live view
        _tensor(5, storage_id=5, storage_version=0),  # source values
    ]
    copy = OperatorRecord(
        id=1,
        execution_index=0,
        namespace="aten",
        op="copy_",
        overload="default",
        positional_args=(TensorRef(1), TensorRef(5)),
        result=TensorRef(2),
        effects=Effects(
            mutated_storages=(
                StorageMutation(storage_id=1, version_before=0, version_after=1),
            )
        ),
    )
    live_slice = OperatorRecord(
        id=2,
        execution_index=1,
        namespace="aten",
        op="slice",
        overload="Tensor",
        positional_args=(TensorRef(3),),
        result=TensorRef(4),
    )
    graph = Graph(operators=[copy, live_slice], values=values)
    graph.recompute_links()

    assert graph.value(2).producer == 1  # explicit return
    assert graph.value(3).producer == 1  # storage-generation effect
    assert graph.value(4).producer == 2  # explicit downstream view wins
    assert derive_boundary(graph, [1, 2])[0] == [1, 5]

    package = TracePackage(manifest=Manifest(), graph=graph)
    assert _errors(package) == []


# -- invariants 8 & 9: regions ---------------------------------------------


def test_invariant_8_region_references_missing_op() -> None:
    package = _package()
    package.regions = [RegionRecord(id=1, name="r", node_ids=(1, 42))]
    assert any("missing op:42" in e for e in _errors(package))


def test_invariant_9_region_boundary_must_match_derivation() -> None:
    package = _package()
    package.regions = [
        RegionRecord(id=1, name="r", node_ids=(1,), inputs=(1,), outputs=(3,))
    ]
    # The real boundary for {op 1} is inputs (1, 2), outputs (3).
    assert any("recorded inputs" in e for e in _errors(package))


def test_correct_region_boundary_validates() -> None:
    package = _package()
    package.regions = [
        RegionRecord(id=1, name="r", node_ids=(1,), inputs=(1, 2), outputs=(3,))
    ]
    assert _errors(package) == []


# -- invariant 10: payload byte counts -------------------------------------


def test_invariant_10_missing_payload(tmp_path: Path) -> None:
    package = _package()
    package.graph.value(1).capture = CaptureInfo(mode="full", payload="tensors/nope.irtensor")
    package.save(tmp_path / "trace")
    assert any("missing payload" in e for e in _errors(TracePackage.load(tmp_path / "trace")))


def test_invariant_10_payload_cannot_escape_trace_root(tmp_path: Path) -> None:
    package = _package()
    package.graph.value(1).capture = CaptureInfo(
        mode="full", payload="../outside.irtensor"
    )
    package.save(tmp_path / "trace")
    (tmp_path / "outside.irtensor").write_bytes(b"not part of the trace")

    errors = _errors(TracePackage.load(tmp_path / "trace"))
    assert any("payload path escapes trace package" in error for error in errors)


def test_invariant_10_payload_shape_must_match(tmp_path: Path) -> None:
    import numpy as np

    from inferref.tensor import codec

    package = _package()
    root = tmp_path / "trace"
    package.save(root)
    # Write a payload whose header describes a different shape than the value.
    codec.write_array(root / "tensors" / "v1.irtensor", np.zeros((4, 4), np.float32))
    package.graph.value(1).capture = CaptureInfo(mode="full", payload="tensors/v1.irtensor")
    package.save(root)

    errors = _errors(TracePackage.load(root))
    assert any("shape" in e for e in errors), errors


def test_invariant_10_payload_header_must_match_value_metadata(tmp_path: Path) -> None:
    import struct

    import numpy as np

    from inferref.ir.dtypes import dtype_code
    from inferref.tensor import codec

    package = _package()
    root = tmp_path / "trace"
    package.save(root)
    payload = root / "tensors" / "v1.irtensor"
    codec.write_array(payload, np.zeros((2, 2), np.float32))
    blob = bytearray(payload.read_bytes())
    struct.pack_into("<H", blob, 8, dtype_code("int32"))
    struct.pack_into("<I", blob, 10, 0)
    struct.pack_into("<Q", blob, 18, 3)
    struct.pack_into("<2q", blob, 50, 1, 2)
    struct.pack_into("<q", blob, 66, 4)
    payload.write_bytes(blob)
    package.graph.value(1).capture = CaptureInfo(
        mode="full", payload="tensors/v1.irtensor"
    )
    package.save(root)

    errors = _errors(TracePackage.load(root))
    assert any("payload dtype int32 != value dtype float32" in error for error in errors)
    assert any("logical_numel 3" in error for error in errors)
    assert any("not marked canonical contiguous" in error for error in errors)
    assert any("payload stride" in error for error in errors)
    assert any("payload storage_offset 4" in error for error in errors)


# -- IR §46 forward compatibility ------------------------------------------


def test_unknown_fields_are_preserved_on_rewrite() -> None:
    data = {
        "id": 7,
        "kind": "tensor",
        "dtype": "float32",
        "shape": [2],
        "stride": [1],
        "a_field_from_the_future": {"nested": True},
    }
    record = TensorValueRecord.from_dict(data)
    assert record.id == 7
    assert record.unknown["a_field_from_the_future"] == {"nested": True}
    assert record.to_dict()["a_field_from_the_future"] == {"nested": True}


def test_extensions_are_preserved() -> None:
    data = {
        "id": 1, "execution_index": 0, "canonical_name": "aten.mm.default",
        "extensions": {"pytorch": {"source_fn_stack": ["torch.nn.Linear"]}},
    }
    record = OperatorRecord.from_dict(data)
    assert record.extensions["pytorch"]["source_fn_stack"] == ["torch.nn.Linear"]
    assert record.to_dict()["extensions"] == data["extensions"]


def test_canonical_name_is_recovered_when_parts_are_absent() -> None:
    record = OperatorRecord.from_dict(
        {"id": 1, "execution_index": 0, "canonical_name": "aten.slice.Tensor"}
    )
    assert (record.namespace, record.op, record.overload) == ("aten", "slice", "Tensor")
    assert record.canonical_name == "aten.slice.Tensor"


def test_unknown_value_kind_degrades_to_opaque() -> None:
    value = value_from_dict({"kind": "quantum_superposition", "value": 42})
    assert isinstance(value, OpaqueValue)
    assert value.portable is False


def test_incompatible_major_version_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported trace format_version"):
        check_format_version("inferref-trace", "9.0")
    with pytest.raises(ValueError, match="not an InferRef trace"):
        check_format_version("something-else", "0.1")


# -- value system ----------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        TensorRef(5),
        ScalarValue("int64", 3),
        ScalarValue.from_number(float("nan"), "float32"),
        ScalarValue.from_number(float("-inf"), "float64"),
        NoneValue(),
        StringValue("hello"),
        ListValue((TensorRef(1), ScalarValue("int64", 2))),
        TupleValue((NoneValue(), StringValue("x"))),
        DictValue(((StringValue("dim"), ScalarValue("int64", 1)),)),
        OpaqueValue("torch.dtype", "float16", True),
    ],
)
def test_value_json_roundtrip(value) -> None:
    encoded = json.loads(json.dumps(value.to_dict()))
    assert value_from_dict(encoded).to_dict() == value.to_dict()


def test_special_scalar_decoding() -> None:
    import math

    assert math.isnan(ScalarValue.from_number(float("nan"), "float32").as_number())
    assert ScalarValue.from_number(float("inf"), "float32").as_number() == math.inf
    assert ScalarValue.from_number(float("-inf"), "float32").as_number() == -math.inf
    assert ScalarValue("int64", 5).as_number() == 5


def test_tensor_value_derived_sizes() -> None:
    value = _tensor(1, shape=(2, 3, 4), dtype="float16")
    assert value.logical_numel == 24
    assert value.logical_nbytes == 48
    assert value.rank == 3


def test_device_parsing() -> None:
    assert str(Device.from_dict({"type": "cuda", "index": 1})) == "cuda:1"
    assert str(Device.from_dict("cpu")) == "cpu"
    assert str(Device.from_dict(None)) == "cpu"


# -- module path matching --------------------------------------------------


@pytest.mark.parametrize(
    "path,pattern,expected",
    [
        ("layers.0", "layers.0", True),
        ("layers.0.self_attn", "layers.0", True),
        ("layers.0", "model.layers.0", True),      # tolerate an absent root name
        ("layers.10", "layers.1", False),          # not a prefix match on digits
        ("layers.0", "layers.1", False),
        ("anything", "", True),
    ],
)
def test_path_matches(path: str, pattern: str, expected: bool) -> None:
    assert path_matches(path, pattern) is expected


# -- lazy Graph indices & boundary derivation ------------------------------


def test_graph_lazy_indices_invalidate_on_reindex_and_recompute_links() -> None:
    """Mutating operators, values, or outputs and reindexing yields fresh results."""
    package = _package()
    graph = package.graph
    graph.operators[0].module_stack = (10,)
    graph.operators[1].module_stack = (10, 20)
    graph.reindex()

    # Warm all lazy indices.
    assert graph.produced_value_ids(graph.op(1)) == [3]
    assert derive_boundary(graph, [1]) == ([1, 2], [3])
    assert derive_boundary(graph, [1, 2]) == ([1, 2], [4])
    assert nodes_for_module(graph, [10]) == [1, 2]
    assert nodes_for_module(graph, [20]) == [2]

    # Mutate operators (add op 3 consuming value 4, update module_stack),
    # values (add value 5 produced by op 3 and storage-effect alias value 6),
    # and external graph outputs.
    graph.values.append(_tensor(5, storage_id=5, storage_version=0))
    graph.values.append(_tensor(6, storage_id=1, storage_version=1))
    graph.operators[0].effects = Effects(
        mutated_storages=(StorageMutation(storage_id=1, version_before=0, version_after=1),)
    )
    graph.operators[1].module_stack = (10,)
    graph.operators.append(
        OperatorRecord(
            id=3,
            execution_index=2,
            namespace="aten",
            op="relu",
            overload="default",
            positional_args=(TensorRef(4),),
            result=TensorRef(5),
            module_stack=(10, 30),
        )
    )
    graph.outputs = [GraphIO("out", TensorRef(5))]

    graph.reindex()
    graph.recompute_links()

    # Producer index reflects storage mutation effect (value 6) on op 1 and new op 3.
    assert graph.produced_value_ids(graph.op(1)) == [3, 6]
    assert graph.produced_value_ids(graph.op(3)) == [5]
    # Value 4 is now consumed outside {1, 2} by op 3; value 6 is dangling so it escapes.
    assert derive_boundary(graph, [1, 2]) == ([1, 2], [6, 4])
    # Full graph boundary now outputs dangling value 6 and external output value 5.
    assert derive_boundary(graph, [1, 2, 3]) == ([1, 2], [6, 5])
    # Module index reflects removed module 20 and newly added module 30.
    assert nodes_for_module(graph, [10]) == [1, 2, 3]
    assert nodes_for_module(graph, [20]) == []
    assert nodes_for_module(graph, [30]) == [3]


def test_graph_lazy_indices_guard_against_unindexed_list_mutations() -> None:
    """In-place list length changes or list replacements invalidate lazy caches."""
    package = _package()
    graph = package.graph
    graph.operators[0].module_stack = (10,)
    graph.operators[1].module_stack = (20,)
    graph.reindex()

    # Warm caches: value 3 is only consumed inside {1, 2} and not a graph output.
    assert derive_boundary(graph, [1, 2]) == ([1, 2], [4])
    assert nodes_for_module(graph, [10]) == [1]

    # Mutate graph.outputs in place without calling reindex(): value 3 now escapes.
    graph.outputs.append(GraphIO("mid", TensorRef(3)))
    assert derive_boundary(graph, [1, 2]) == ([1, 2], [3, 4])

    # Replace graph.outputs with a new list of the same length.
    graph.outputs = [GraphIO("out", TensorRef(4)), GraphIO("a", TensorRef(1))]
    assert derive_boundary(graph, [1, 2]) == ([1, 2], [4])

    # Append a value with producer=1 without calling reindex().
    effect_val = _tensor(9, storage_id=9, storage_version=0, producer=1)
    graph.values.append(effect_val)
    assert graph.produced_value_ids(graph.op(1)) == [3, 9]

    # Append an operator without calling reindex().
    graph.operators.append(
        OperatorRecord(
            id=3,
            execution_index=2,
            namespace="aten",
            op="neg",
            overload="default",
            positional_args=(TensorRef(4),),
            result=TensorRef(9),
            module_stack=(10,),
        )
    )
    assert nodes_for_module(graph, [10]) == [1, 3]


def test_derive_boundary_escape_rules_and_nodes_for_module_ordering() -> None:
    """Verify exact escape rules and deterministic ordering for multi-module queries."""
    values = [_tensor(i) for i in range(1, 7)]
    ops = [
        OperatorRecord(
            id=10,
            execution_index=2,
            namespace="aten",
            op="add",
            overload="Tensor",
            positional_args=(TensorRef(3), TensorRef(4)),
            result=TensorRef(5),
            module_stack=(1, 3),
        ),
        OperatorRecord(
            id=20,
            execution_index=0,
            namespace="aten",
            op="mm",
            overload="default",
            positional_args=(TensorRef(1), TensorRef(2)),
            result=TensorRef(3),
            module_stack=(1, 2),
        ),
        OperatorRecord(
            id=30,
            execution_index=1,
            namespace="aten",
            op="relu",
            overload="default",
            positional_args=(TensorRef(3),),
            result=TensorRef(4),
            module_stack=(1, 2, 2),  # duplicate module id in stack
        ),
        OperatorRecord(
            id=40,
            execution_index=3,
            namespace="aten",
            op="neg",
            overload="default",
            positional_args=(TensorRef(5),),
            result=TensorRef(6),
            module_stack=(4,),
        ),
    ]
    graph = Graph(
        operators=ops,
        values=values,
        inputs=[GraphIO("a", TensorRef(1)), GraphIO("b", TensorRef(2))],
        outputs=[GraphIO("mid", TensorRef(4)), GraphIO("final", TensorRef(6))],
    )
    graph.recompute_links()

    # For {20, 30, 10}:
    # - value 3 is consumed only inside (by 30 and 10) and is NOT a graph output -> does not escape.
    # - value 4 is consumed inside (by 10) AND is a graph output -> escapes.
    # - value 5 is consumed outside (by 40) -> escapes.
    assert derive_boundary(graph, [10, 20, 30]) == ([1, 2], [4, 5])
    # Single-op region for op 40: value 6 has no consumers and is a graph output -> escapes.
    assert derive_boundary(graph, [40]) == ([5], [6])

    # Execution order is 20 (idx 0), 30 (idx 1), 10 (idx 2), 40 (idx 3).
    assert nodes_for_module(graph, []) == []
    assert nodes_for_module(graph, [2]) == [20, 30]
    assert nodes_for_module(graph, [2, 2]) == [20, 30]
    assert nodes_for_module(graph, [4, 2]) == [20, 30, 40]
    assert nodes_for_module(graph, [999]) == []


def test_lazy_indices_do_not_mutate_graph_records() -> None:
    """Building lazy indices must not mutate Graph record lists or serialized output."""
    from inferref.alignment.boundaries import inventory_boundaries

    package = _package()
    package.modules = [ModuleRecord(id=1, path="block", type="Block")]
    package.graph.operators[0].module_stack = (1,)
    package.graph.operators[1].module_stack = (1,)
    package.graph.reindex()

    before_dict = package.graph.to_dict()
    _ = inventory_boundaries(package)
    assert package.graph.to_dict() == before_dict


def test_boundary_and_produced_value_ids_avoid_full_graph_rescans() -> None:
    """Regression test: produced_value_ids, derive_boundary, and nodes_for_module
    must not rescan graph.operators or graph.values on every call."""

    class _CountingList(list):
        def __init__(self, items):
            super().__init__(items)
            self.iter_count = 0

        def __iter__(self):
            self.iter_count += 1
            return super().__iter__()

    num_ops = 128
    values = [_tensor(1)]
    ops = []
    next_vid = 2
    prev_vid = 1
    for idx in range(num_ops):
        out_vid = next_vid
        next_vid += 1
        values.append(_tensor(out_vid))
        ops.append(
            OperatorRecord(
                id=idx + 1,
                execution_index=idx,
                namespace="aten",
                op="relu",
                overload="default",
                positional_args=(TensorRef(prev_vid),),
                result=TensorRef(out_vid),
                module_stack=(1, 2 + (idx // 8)),
            )
        )
        prev_vid = out_vid

    graph = Graph(
        operators=_CountingList(ops),
        values=_CountingList(values),
        inputs=[GraphIO("x", TensorRef(1))],
        outputs=[GraphIO("y", TensorRef(prev_vid))],
    )
    graph.recompute_links()

    ops_list: _CountingList = graph.operators  # type: ignore[assignment]
    vals_list: _CountingList = graph.values  # type: ignore[assignment]

    # 1. Calling produced_value_ids for every op should build the index once (O(1) scans).
    ops_list.iter_count = 0
    vals_list.iter_count = 0
    for op in ops:
        assert graph.produced_value_ids(op) == [op.id + 1]
    assert vals_list.iter_count == 1
    assert ops_list.iter_count == 1

    # 2. Calling derive_boundary for every op should build adjacency once (no per-call scans).
    ops_list.iter_count = 0
    vals_list.iter_count = 0
    for op in ops:
        in_ids, out_ids = derive_boundary(graph, [op.id])
        assert in_ids == [op.id]
        assert out_ids == [op.id + 1]
    assert ops_list.iter_count == 1
    assert vals_list.iter_count == 0

    # 3. Calling nodes_for_module for every module should build the module index once.
    ops_list.iter_count = 0
    for mid in range(2, 2 + num_ops // 8):
        assert len(nodes_for_module(graph, [mid])) == 8
    assert ops_list.iter_count == 1

    # 4. Calling op_ids_in_execution_span and nodes_between repeatedly must not rescan.
    ops_list.iter_count = 0
    for start_idx in range(0, num_ops, 4):
        end_idx = min(start_idx + 7, num_ops - 1)
        expected = tuple(range(start_idx + 1, end_idx + 2))
        assert graph.op_ids_in_execution_span(start_idx, end_idx) == expected
        assert nodes_between(graph, start_idx + 1, end_idx + 1) == list(expected)
    assert ops_list.iter_count == 0


def test_execution_span_query_parity_edge_cases_and_invalidation() -> None:
    """Graph.op_ids_in_execution_span and nodes_between match linear filtering across
    sparse gaps, duplicate execution indices, reversed endpoints, and mutations."""

    def _reference_span(graph: Graph, lo: int, hi: int) -> tuple[int, ...]:
        return tuple(
            op.id
            for op in graph.ops_in_execution_order()
            if lo <= op.execution_index <= hi
        )

    # Empty graph
    empty = Graph()
    assert empty.op_ids_in_execution_span(0, 10) == ()

    # Unvalidated graph with out-of-order operators, sparse gaps, and duplicate indices.
    ops = [
        OperatorRecord(id=10, execution_index=20, namespace="aten", op="add"),
        OperatorRecord(id=20, execution_index=5, namespace="aten", op="mm"),
        OperatorRecord(id=30, execution_index=5, namespace="aten", op="relu"),
        OperatorRecord(id=40, execution_index=12, namespace="aten", op="mul"),
        OperatorRecord(id=50, execution_index=20, namespace="aten", op="neg"),
        OperatorRecord(id=60, execution_index=0, namespace="aten", op="t"),
    ]
    graph = Graph(operators=ops)

    for lo, hi in [
        (0, 0),
        (5, 5),
        (5, 12),
        (5, 20),
        (6, 11),   # gap containing no operators
        (1, 19),   # non-exact bounds spanning sparse indices
        (0, 100),  # full span
        (20, 5),   # inverted bounds
        (-5, -1),  # before all ops
    ]:
        assert graph.op_ids_in_execution_span(lo, hi) == _reference_span(graph, lo, hi)

    # nodes_between handles reversed endpoints, duplicate execution indices, and KeyError.
    assert nodes_between(graph, 20, 10) == list(_reference_span(graph, 5, 20))
    assert nodes_between(graph, 10, 20) == list(_reference_span(graph, 5, 20))
    assert nodes_between(graph, 20, 20) == [20, 30]
    assert nodes_between(graph, 60, 60) == [60]
    with pytest.raises(KeyError, match="no such operator id"):
        nodes_between(graph, 999, 20)
    with pytest.raises(KeyError, match="no such operator id"):
        nodes_between(graph, 20, 999)

    # Mutating the list returned by ops_in_execution_order() must not corrupt the cache.
    ordered_copy = graph.ops_in_execution_order()
    ordered_copy.clear()
    assert graph.op_ids_in_execution_span(0, 20) == (60, 20, 30, 40, 10, 50)

    # Appending an operator without reindex() invalidates via length stamp.
    graph.operators.append(
        OperatorRecord(id=70, execution_index=15, namespace="aten", op="sin")
    )
    assert graph.op_ids_in_execution_span(12, 20) == (40, 70, 10, 50)

    # Replacing graph.operators with a new list of the same length invalidates via identity stamp.
    graph.operators = [
        OperatorRecord(id=101, execution_index=2, namespace="aten", op="a"),
        OperatorRecord(id=102, execution_index=10, namespace="aten", op="b"),
        OperatorRecord(id=103, execution_index=6, namespace="aten", op="c"),
    ]
    graph.reindex()
    assert graph.op_ids_in_execution_span(2, 10) == (101, 103, 102)
    assert nodes_between(graph, 101, 102) == [101, 103, 102]

    # Mutating execution_index in place followed by reindex() invalidates the span cache.
    graph.op(103).execution_index = 25
    graph.reindex()
    assert graph.op_ids_in_execution_span(2, 10) == (101, 102)
    assert graph.op_ids_in_execution_span(2, 25) == (101, 102, 103)
    assert nodes_between(graph, 101, 102) == [101, 102]

def test_trace_package_lookup_semantics_duplicates_numeric_names_and_tie_breaking() -> None:
    """TracePackage lookups preserve first-match precedence, numeric fallback, and tie-breaking."""
    package = _package()

    first_mod = ModuleRecord(id=1, path="layers.0.first", type="Linear")
    dup_mod = ModuleRecord(id=1, path="layers.0.second", type="Linear")
    package.modules = [first_mod, dup_mod]

    first_src = SourceRecord(id=7, primary=SourceFrame("a.py", 10, "f"))
    dup_src = SourceRecord(id=7, primary=SourceFrame("b.py", 20, "g"))
    package.sources = [first_src, dup_src]

    r_id1 = RegionRecord(id=1, name="first_id_1", node_ids=(1, 2))
    r_dup_id1 = RegionRecord(id=1, name="dup_id_1", node_ids=(1,))
    r_numeric_name = RegionRecord(id=2, name="1", node_ids=(1, 2))
    r_dup_name = RegionRecord(id=3, name="shared", node_ids=(1, 2))
    r_dup_name_2 = RegionRecord(id=4, name="shared", node_ids=(2,))
    r_tie_a = RegionRecord(id=5, name="tie_a", node_ids=(2,))
    r_tie_b = RegionRecord(id=6, name="tie_b", node_ids=(2,))
    r_dup_op = RegionRecord(id=7, name="dup_op", node_ids=(1, 1, 2))
    package.regions = [
        r_id1,
        r_dup_id1,
        r_numeric_name,
        r_dup_name,
        r_dup_name_2,
        r_tie_a,
        r_tie_b,
        r_dup_op,
    ]

    # First-match precedence for duplicate IDs and names.
    assert package.module(1) is first_mod
    assert package.module(999) is None
    assert package.module_path(()) == ""
    assert package.module_path((999, 1)) == "layers.0.first"
    assert package.source(None) is None
    assert package.source(7) is first_src
    assert package.source(999) is None

    assert package.region(1) is r_id1
    assert package.region("shared") is r_dup_name
    # Exact string name "1" beats numeric ID fallback to id=1.
    assert package.region("1") is r_numeric_name
    # Numeric string fallback works when no region has that exact name.
    assert package.region("5") is r_tie_a
    assert package.region("05") is r_tie_a
    assert package.region("999") is None
    assert package.region("missing") is None

    # regions_for_op preserves self.regions order and deduplicates repeated op_ids per region.
    assert package.regions_for_op(1) == (
        r_id1,
        r_dup_id1,
        r_numeric_name,
        r_dup_name,
        r_dup_op,
    )
    assert package.regions_for_op(999) == ()

    # innermost_region_for_op picks smallest len(node_ids) and breaks ties by earliest region.
    assert package.innermost_region_for_op(1) is r_dup_id1
    assert package.innermost_region_for_op(2) is r_dup_name_2
    assert package.innermost_region_for_op(999) is None

    # Lazy index caches are excluded from equality and repr.
    package_copy = _package()
    package_copy.modules = list(package.modules)
    package_copy.sources = list(package.sources)
    package_copy.regions = list(package.regions)
    assert package == package_copy
    assert "_module_index_cache" not in repr(package)
    assert "_regions_by_op_cache" not in repr(package)


def test_trace_package_lazy_indices_invalidate_on_mutations_and_reindex() -> None:
    """List replacements, in-place append/remove, region manager ops, and reindex() refresh caches."""
    from inferref.region.manager import create_region, delete_region

    package = _package()
    m1 = ModuleRecord(id=1, path="a")
    s1 = SourceRecord(id=1, primary=SourceFrame("a.py", 1, "f"))
    r1 = RegionRecord(id=1, name="r1", node_ids=(1, 2))
    package.modules = [m1]
    package.sources = [s1]
    package.regions = [r1]

    # Warm all lazy caches.
    assert package.module(1) is m1
    assert package.source(1) is s1
    assert package.region("r1") is r1
    assert package.regions_for_op(1) == (r1,)
    assert package.innermost_region_for_op(1) is r1

    # In-place append invalidates caches automatically.
    m2 = ModuleRecord(id=2, path="b")
    s2 = SourceRecord(id=2, primary=SourceFrame("b.py", 2, "g"))
    r2 = RegionRecord(id=2, name="r2", node_ids=(1,))
    package.modules.append(m2)
    package.sources.append(s2)
    package.regions.append(r2)
    assert package.module(2) is m2
    assert package.source(2) is s2
    assert package.region("r2") is r2
    assert package.regions_for_op(1) == (r1, r2)
    assert package.innermost_region_for_op(1) is r2

    # In-place remove invalidates caches automatically.
    package.modules.remove(m2)
    package.sources.remove(s2)
    package.regions.remove(r2)
    assert package.module(2) is None
    assert package.source(2) is None
    assert package.region("r2") is None
    assert package.regions_for_op(1) == (r1,)
    assert package.innermost_region_for_op(1) is r1

    # List replacement (including same length) invalidates caches automatically.
    m1_new = ModuleRecord(id=1, path="a_new")
    s1_new = SourceRecord(id=1, primary=SourceFrame("new.py", 9, "h"))
    r1_new = RegionRecord(id=1, name="r1_new", node_ids=(2,))
    package.modules = [m1_new]
    package.sources = [s1_new]
    package.regions = [r1_new]
    assert package.module(1) is m1_new
    assert package.source(1) is s1_new
    assert package.region("r1") is None
    assert package.region("r1_new") is r1_new
    assert package.regions_for_op(1) == ()
    assert package.innermost_region_for_op(2) is r1_new

    # create_region() and delete_region() refresh region indices.
    created = create_region(package, "created", [1])
    assert package.region("created") is created
    assert package.regions_for_op(1) == (created,)
    assert package.innermost_region_for_op(1) is created
    delete_region(package, "created")
    assert package.region("created") is None
    assert package.regions_for_op(1) == ()

    # In-place record mutation with same list identity and length requires explicit reindex().
    package.modules[0].id = 42
    package.sources[0].id = 42
    package.regions[0].name = "renamed"
    package.regions[0].node_ids = (1,)
    package.reindex()
    assert package.module(42) is m1_new
    assert package.source(42) is s1_new
    assert package.region("renamed") is r1_new
    assert package.regions_for_op(1) == (r1_new,)
    assert package.innermost_region_for_op(1) is r1_new
    assert package.regions_for_op(2) == ()


def test_trace_package_lookups_and_callers_avoid_linear_rescans() -> None:
    """Regression test: TracePackage lookups and callers must not linearly scan per operator."""
    from inferref.compare.compare import TensorComparison, _annotate_from_trace
    from inferref.inspect.text import render_trace
    from inferref.testcase.extract import _provenance

    class _CountingList(list):
        def __init__(self, items):
            super().__init__(items)
            self.iter_count = 0

        def __iter__(self):
            self.iter_count += 1
            return super().__iter__()

    num_ops = 64
    values = [_tensor(1)]
    ops = []
    modules = []
    sources = []
    for i in range(num_ops):
        op_id = i + 1
        out_vid = i + 2
        values.append(_tensor(out_vid, producer=op_id))
        modules.append(ModuleRecord(id=op_id, path=f"layers.{i // 8}.op_{i % 8}"))
        frame = SourceFrame("model.py", 10 + i, f"fn_{i}")
        sources.append(SourceRecord(id=op_id, primary=frame, stack=(frame,)))
        ops.append(
            OperatorRecord(
                id=op_id,
                execution_index=i,
                namespace="aten",
                op="relu",
                overload="default",
                positional_args=(TensorRef(i + 1),),
                result=TensorRef(out_vid),
                module_stack=(op_id,),
                source_id=op_id,
            )
        )
    regions = [
        RegionRecord(id=1, name="outer", node_ids=tuple(range(1, num_ops + 1))),
        *[
            RegionRecord(
                id=2 + i,
                name=f"inner_{i}",
                node_ids=tuple(range(i * 4 + 1, i * 4 + 5)),
            )
            for i in range(num_ops // 4)
        ],
    ]

    graph = Graph(
        operators=ops,
        values=values,
        inputs=[GraphIO("x", TensorRef(1))],
        outputs=[GraphIO("y", TensorRef(num_ops + 1))],
    )
    graph.recompute_links()

    modules_list = _CountingList(modules)
    sources_list = _CountingList(sources)
    regions_list = _CountingList(regions)
    package = TracePackage(
        manifest=Manifest(),
        graph=graph,
        modules=modules_list,
        sources=sources_list,
        regions=regions_list,
    )

    # Direct lookups build each index exactly once across all operators.
    for op in ops:
        assert package.module(op.id) is not None
        assert package.module_path(op.module_stack) == f"layers.{(op.id - 1) // 8}.op_{(op.id - 1) % 8}"
        assert package.source(op.source_id) is not None
        assert package.region(1) is regions[0]
        assert len(package.regions_for_op(op.id)) == 2
        innermost = package.innermost_region_for_op(op.id)
        assert innermost is not None
        assert innermost.name == f"inner_{(op.id - 1) // 4}"

    assert modules_list.iter_count == 1
    assert sources_list.iter_count == 1
    # 1 scan for region() id/name index + 1 scan for op-to-region index.
    assert regions_list.iter_count == 2

    # Subsequent render_trace(), _provenance(), and _annotate_from_trace() reuse cached indices.
    modules_list.iter_count = 0
    sources_list.iter_count = 0
    regions_list.iter_count = 0

    rendered = render_trace(package)
    assert "region: outer" in rendered
    assert "region: inner_0" in rendered

    for value in values[1:]:
        prov = _provenance(package, value)
        assert prov["producer"]["region"] == f"inner_{(value.producer - 1) // 4}"
        comp = TensorComparison(name=f"v{value.id}", status="pass")
        _annotate_from_trace(comp, package, value.id)
        assert comp.region == f"inner_{(value.producer - 1) // 4}"

    assert modules_list.iter_count == 0
    assert sources_list.iter_count == 0
    # Only the single summary footer loop in render_trace() iterates package.regions.
    assert regions_list.iter_count == 1


