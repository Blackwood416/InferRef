"""Semantic detection tests (SPEC §17, §56; IR §31, §32, §35).

These live in the core suite because detection operates on a loaded trace
package and never touches PyTorch — the packages here are built by hand, which
also lets each case isolate one rule.
"""

from __future__ import annotations

import pytest

from inferref.ir.graph import Graph, GraphIO
from inferref.ir.manifest import Manifest
from inferref.ir.module import ModuleRecord
from inferref.ir.operator import Effects, OperatorRecord, StorageMutation
from inferref.ir.package import TracePackage
from inferref.ir.source import SourceFrame, SourceRecord
from inferref.ir.tensor_value import TensorValueRecord
from inferref.ir.validate import validate_package
from inferref.ir.values import TensorRef
from inferref.semantic import (
    CONFIDENCE_DETERMINISTIC,
    CONFIDENCE_STRONG,
    CONFIDENCE_VERY_STRONG,
    CacheUpdateDetector,
    Detection,
    ModuleTypeDetector,
    SourceFunctionDetector,
    apply_detections,
    clear_semantic_annotations,
    detect,
    detector_names,
    is_contiguous,
    select,
    semantic_for_function,
    semantic_for_type,
    split_invocations,
)

# -- fixtures --------------------------------------------------------------


def _build(
    *,
    ops: list[tuple[int, str, list[int], int, tuple[int, ...], int | None]],
    modules: list[ModuleRecord] | None = None,
    sources: list[SourceRecord] | None = None,
) -> TracePackage:
    """Build a package from ``(id, name, inputs, output, module_stack, source_id)``."""
    value_ids = {v for _, _, ins, out, _, _ in ops for v in [*ins, out]}
    values = [
        TensorValueRecord(id=v, dtype="float32", shape=(2, 2), stride=(2, 1), storage_id=v)
        for v in sorted(value_ids)
    ]
    records = [
        OperatorRecord(
            id=op_id,
            execution_index=index,
            namespace="aten",
            op=name,
            overload="default",
            positional_args=tuple(TensorRef(v) for v in ins),
            result=TensorRef(out),
            module_stack=stack,
            source_id=source_id,
        )
        for index, (op_id, name, ins, out, stack, source_id) in enumerate(ops)
    ]
    graph = Graph(operators=records, values=values)
    graph.recompute_links()
    produced = {out for _, _, _, out, _, _ in ops}
    graph.inputs = [
        GraphIO(f"in_{v}", TensorRef(v)) for v in sorted(value_ids - produced)
    ]
    return TracePackage(
        manifest=Manifest(),
        graph=graph,
        modules=modules or [],
        sources=sources or [],
    )


def _linear_package() -> TracePackage:
    """Two Linear modules under one Attention, plus an unlabelled module."""
    modules = [
        ModuleRecord(id=1, path="", type="mymodel.Net"),
        ModuleRecord(id=2, path="attn", type="mymodel.Attention", parent_id=1),
        ModuleRecord(
            id=3, path="attn.q_proj", type="torch.nn.modules.linear.Linear", parent_id=2
        ),
        ModuleRecord(
            id=4, path="attn.k_proj", type="torch.nn.modules.linear.Linear", parent_id=2
        ),
        ModuleRecord(id=5, path="mystery", type="mymodel.Frobnicator", parent_id=1),
    ]
    ops = [
        (1, "t", [1], 2, (1, 2, 3), None),
        (2, "mm", [2, 3], 4, (1, 2, 3), None),
        (3, "t", [5], 6, (1, 2, 4), None),
        (4, "mm", [6, 7], 8, (1, 2, 4), None),
        (5, "frobnicate", [8], 9, (1, 5), None),
    ]
    return _build(ops=ops, modules=modules)


# -- module type mapping ---------------------------------------------------


@pytest.mark.parametrize(
    "type_path,expected,confidence",
    [
        ("torch.nn.modules.linear.Linear", "Linear", CONFIDENCE_DETERMINISTIC),
        ("torch.nn.modules.normalization.LayerNorm", "LayerNorm", CONFIDENCE_DETERMINISTIC),
        ("torch.nn.modules.sparse.Embedding", "Embedding", CONFIDENCE_DETERMINISTIC),
        ("mymodel.RMSNorm", "RMSNorm", CONFIDENCE_STRONG),
        ("transformers.models.qwen3.Qwen3RMSNorm", "RMSNorm", CONFIDENCE_STRONG),
        ("mymodel.LlamaRotaryEmbedding", "RoPE", CONFIDENCE_STRONG),
        ("mymodel.SwiGLUMLP", "SwiGLU", CONFIDENCE_STRONG),
        ("mymodel.CausalSelfAttention", "Attention", CONFIDENCE_STRONG),
        ("mymodel.DecoderLayer", "TransformerBlock", CONFIDENCE_STRONG),
        ("mymodel.StaticKVCache", "KVCacheUpdate", CONFIDENCE_STRONG),
        ("mymodel.KeyValueCache", "KVCacheUpdate", CONFIDENCE_STRONG),
        ("mymodel.SparseMoeBlock", "MoE", CONFIDENCE_STRONG),
        ("mymodel.Qwen3MoeSparseMoeBlock", "MoE", CONFIDENCE_STRONG),
        ("mymodel.GatedDeltaNet", "GatedDeltaNet", CONFIDENCE_STRONG),
        ("mymodel.Qwen3_5GatedDeltaNet", "GatedDeltaNet", CONFIDENCE_STRONG),
    ],
)
def test_module_type_mapping(type_path: str, expected: str, confidence: float) -> None:
    resolved = semantic_for_type(type_path)
    assert resolved is not None, type_path
    assert resolved == (expected, confidence)


@pytest.mark.parametrize(
    "type_path",
    [
        "",
        "mymodel.Frobnicator",
        "mymodel.SparseMoeBlockConfig",
        "mymodel.GatedDeltaNetConfig",
        "mymodel.Qwen3MoeRouter",
        # An unlisted torch built-in is left unlabelled rather than guessed at.
        "torch.nn.modules.rnn.LSTM",
    ],
)
def test_unrecognised_types_are_not_guessed(type_path: str) -> None:
    assert semantic_for_type(type_path) is None


def test_specific_patterns_win_over_general() -> None:
    """`RMSNorm` must not be swallowed by the `layernorm` pattern."""
    assert semantic_for_type("m.RMSNorm")[0] == "RMSNorm"
    assert semantic_for_type("m.LayerNorm")[0] == "LayerNorm"
    # `SwiGLUMLP` contains both `swiglu` and `mlp`; the specific one wins.
    assert semantic_for_type("m.SwiGLUMLP")[0] == "SwiGLU"
    assert semantic_for_type("m.AttentionKVCache")[0] == "KVCacheUpdate"


def test_builtin_beats_name_heuristic() -> None:
    """A real torch class scores 1.0, not the 0.9 its name would earn."""
    name, confidence = semantic_for_type("torch.nn.modules.normalization.LayerNorm")
    assert (name, confidence) == ("LayerNorm", CONFIDENCE_DETERMINISTIC)


# -- module type detector --------------------------------------------------


def test_module_detector_labels_each_module() -> None:
    package = _linear_package()
    found = ModuleTypeDetector().detect(package)
    by_name = {d.region_name: d for d in found}

    assert by_name["Linear@attn.q_proj"].confidence == CONFIDENCE_DETERMINISTIC
    assert by_name["Linear@attn.q_proj"].node_ids == (1, 2)
    assert by_name["Linear@attn.k_proj"].node_ids == (3, 4)
    # Attention contains its projections (IR §36 permits the nesting).
    assert by_name["Attention@attn"].node_ids == (1, 2, 3, 4)
    assert "Frobnicator" not in " ".join(by_name)
    assert all(d.method == "module" for d in found)


def test_module_detector_skips_containers() -> None:
    """A Sequential would produce a region identical to its children's."""
    modules = [
        ModuleRecord(id=1, path="seq", type="torch.nn.modules.container.Sequential"),
        ModuleRecord(
            id=2, path="seq.0", type="torch.nn.modules.linear.Linear", parent_id=1
        ),
    ]
    package = _build(ops=[(1, "mm", [1, 2], 3, (1, 2), None)], modules=modules)
    names = {d.name for d in ModuleTypeDetector().detect(package)}
    assert names == {"Linear"}


def test_module_detector_splits_repeated_invocations() -> None:
    """A module called twice yields two regions, not one spanning both."""
    modules = [
        ModuleRecord(id=1, path="", type="mymodel.Net"),
        ModuleRecord(id=2, path="fc", type="torch.nn.modules.linear.Linear", parent_id=1),
        ModuleRecord(id=3, path="act", type="torch.nn.modules.activation.SiLU", parent_id=1),
    ]
    ops = [
        (1, "mm", [1, 2], 3, (1, 2), None),      # fc, first call
        (2, "silu", [3], 4, (1, 3), None),       # act, in between
        (3, "mm", [4, 2], 5, (1, 2), None),      # fc, second call
    ]
    package = _build(ops=ops, modules=modules)
    linear = [d for d in ModuleTypeDetector().detect(package) if d.name == "Linear"]

    assert len(linear) == 2
    assert linear[0].node_ids == (1,)
    assert linear[1].node_ids == (3,)
    assert {d.scope for d in linear} == {"fc#0", "fc#1"}


# -- source function detector ----------------------------------------------


def _rope_package() -> TracePackage:
    """RoPE calling an inlined `rotate_half`, twice, as a real trace does."""
    modules = [
        ModuleRecord(id=1, path="", type="mymodel.Net"),
        ModuleRecord(id=2, path="attn", type="mymodel.Attention", parent_id=1),
    ]
    outer = SourceFrame("model.py", 10, "apply_rotary_pos_emb")
    inner = SourceFrame("model.py", 20, "rotate_half")
    caller = SourceFrame("model.py", 99, "forward")
    sources = [
        SourceRecord(id=1, primary=outer, stack=(outer, caller)),
        # The helper's own frame is innermost; the target function is its caller.
        SourceRecord(id=2, primary=inner, stack=(inner, outer, caller)),
        SourceRecord(id=3, primary=caller, stack=(caller,)),
    ]
    ops = [
        (1, "mul", [1, 2], 3, (1, 2), 1),     # apply_rotary_pos_emb
        (2, "neg", [3], 4, (1, 2), 2),        # rotate_half
        (3, "cat", [4], 5, (1, 2), 2),        # rotate_half
        (4, "add", [5], 6, (1, 2), 1),        # apply_rotary_pos_emb
        (5, "mm", [6, 7], 8, (1, 2), 3),      # unrelated
        (6, "mul", [8, 2], 9, (1, 2), 1),     # second invocation
        (7, "add", [9], 10, (1, 2), 1),
    ]
    return _build(ops=ops, modules=modules, sources=sources)


def test_source_detector_matches_the_whole_stack() -> None:
    """Operators from an inlined helper belong to their caller's region.

    Matching only the innermost frame would drop the `rotate_half` operators,
    leaving a node set with holes and therefore spurious region inputs.
    """
    package = _rope_package()
    found = [d for d in SourceFunctionDetector().detect(package) if d.name == "RoPE"]

    assert len(found) == 2
    first = found[0]
    assert first.node_ids == (1, 2, 3, 4)     # includes the rotate_half ops
    assert first.confidence == CONFIDENCE_VERY_STRONG
    assert first.method == "source_function"
    # Repeated invocations at one module path get stable ordinals.  Distinct
    # layer paths do not need them, but prefill/decode calls do.
    assert first.scope == "attn#0"
    assert found[1].scope == "attn#1"
    assert is_contiguous(package.graph, first.node_ids)

    # The unrelated `mm` at index 4 splits the two invocations.
    assert found[1].node_ids == (6, 7)


def test_nested_helper_is_not_its_own_region() -> None:
    """`rotate_half` only ever runs inside RoPE, so it is not detected alone."""
    assert semantic_for_function("rotate_half") is None
    names = {d.name for d in SourceFunctionDetector().detect(_rope_package())}
    assert names == {"RoPE"}


@pytest.mark.parametrize(
    "function,expected",
    [
        ("apply_rotary_pos_emb", "RoPE"),
        ("apply_rope", "RoPE"),
        ("repeat_kv", "RepeatKV"),
        ("update_kv_cache", "KVCacheUpdate"),
        ("append_kv_cache", "KVCacheUpdate"),
        ("scaled_dot_product_attention", "Attention"),
        ("topk", "MoE"),
        ("chunk_gated_delta_rule", "GatedDeltaNet"),
        ("recurrent_gated_delta_rule", "GatedDeltaNet"),
        ("sample_topk", None),
        ("topk_accuracy", None),
        ("chunk_gated_delta_rule_backward", None),
        ("forward", None),
        ("some_random_helper", None),
    ],
)
def test_source_function_mapping(function: str, expected: str | None) -> None:
    assert semantic_for_function(function) == expected


def test_topk_requires_moe_context_and_preserves_attention_caller() -> None:
    topk = SourceFrame("model.py", 10, "topk")
    attention = SourceFrame("model.py", 20, "scaled_dot_product_attention")
    package = _build(
        modules=[
            ModuleRecord(id=1, path="experts", type="model.SparseMoeBlock"),
            ModuleRecord(id=2, path="experts.gate", type="model.Router", parent_id=1),
            ModuleRecord(id=3, path="sampler", type="model.Sampler"),
        ],
        sources=[
            SourceRecord(id=1, primary=topk, stack=(topk,)),
            SourceRecord(id=2, primary=topk, stack=(topk, attention)),
        ],
        ops=[
            (1, "topk", [1], 2, (1, 2), 1),
            (2, "topk", [2], 3, (3,), 1),
            (3, "topk", [3], 4, (), 2),
        ],
    )
    routing, caller = SourceFunctionDetector().detect(package)
    assert routing.region_name == "MoE@experts.gate"
    assert routing.node_ids == (1,)
    assert routing.confidence == CONFIDENCE_VERY_STRONG
    assert routing.evidence == "operators issued from topk()"
    assert (caller.name, caller.node_ids) == ("Attention", (3,))


def test_source_detector_honours_instance_patterns() -> None:
    """Custom detector configuration must not fall back to global patterns."""
    frame = SourceFrame("extension.py", 7, "project_fused_gate")
    package = _build(
        ops=[(1, "mul", [1, 2], 3, (), 1)],
        sources=[SourceRecord(id=1, primary=frame, stack=(frame,))],
    )
    detector = SourceFunctionDetector(
        patterns=((r"^project_fused_gate$", "ProjectGate"),)
    )

    found = detector.detect(package)

    assert [d.name for d in found] == ["ProjectGate"]
    assert found[0].node_ids == (1,)


# -- cache update detector -------------------------------------------------


def _cache_update_package(*, file: str = "transformers/cache_utils.py") -> TracePackage:
    module = ModuleRecord(id=1, path="model.layers.0.self_attn", type="example.Attention")
    frame = SourceFrame(file, 100, "update")
    package = _build(
        ops=[
            (1, "arange", [1], 2, (1,), 1),
            (2, "add", [2, 3], 4, (1,), 1),
            (3, "add_", [5, 6], 7, (1,), 1),
            (4, "index_copy_", [8, 4, 9], 10, (1,), 1),
            (5, "index_copy_", [11, 4, 12], 13, (1,), 1),
        ],
        modules=[module],
        sources=[SourceRecord(id=1, primary=frame, stack=(frame,))],
    )
    for op_id, storage_id in ((3, 5), (4, 8), (5, 11)):
        package.graph.op(op_id).effects = Effects(
            mutated_storages=(StorageMutation(storage_id, 0, 1),)
        )
    return package


def test_cache_detector_requires_source_and_physical_evidence() -> None:
    detection = CacheUpdateDetector().detect(_cache_update_package())

    assert len(detection) == 1
    assert detection[0].name == "KVCacheUpdate"
    assert detection[0].node_ids == (1, 2, 3, 4, 5)
    assert detection[0].scope == "model.layers.0.self_attn"
    assert detection[0].confidence == CONFIDENCE_VERY_STRONG
    assert detection[0].method == "semantic_pattern"
    assert "3 storage mutation(s)" in detection[0].evidence


def test_cache_detector_does_not_match_generic_update() -> None:
    package = _cache_update_package(file="project/model.py")
    assert CacheUpdateDetector().detect(package) == []


def test_cache_detector_rejects_one_weak_cache_file_signal() -> None:
    frame = SourceFrame("project/cache.py", 20, "update")
    package = _build(
        ops=[(1, "add_", [1, 2], 3, (), 1)],
        sources=[SourceRecord(id=1, primary=frame, stack=(frame,))],
    )
    package.graph.op(1).effects = Effects(
        mutated_storages=(StorageMutation(1, 0, 1),)
    )

    assert CacheUpdateDetector().detect(package) == []


def test_cache_detector_recognises_dynamic_concat_without_mutation() -> None:
    frame = SourceFrame("transformers/cache_utils.py", 50, "update")
    package = _build(
        ops=[
            (1, "cat", [1, 2], 3, (), 1),
            (2, "cat", [4, 5], 6, (), 1),
        ],
        sources=[SourceRecord(id=1, primary=frame, stack=(frame,))],
    )

    detection = CacheUpdateDetector().detect(package)

    assert len(detection) == 1
    assert detection[0].node_ids == (1, 2)
    assert detection[0].confidence == CONFIDENCE_STRONG
    assert "2 tensor concatenation(s)" in detection[0].evidence


def test_cache_detector_recognises_named_recurrent_state_write() -> None:
    frame = SourceFrame("transformers/cache_utils.py", 100, "update_recurrent_state")
    package = _build(
        ops=[(1, "copy_", [1, 2], 3, (), 1)],
        sources=[SourceRecord(id=1, primary=frame, stack=(frame,))],
    )
    package.graph.op(1).effects = Effects(
        mutated_storages=(StorageMutation(1, 0, 1),)
    )

    detection = CacheUpdateDetector().detect(package)

    assert len(detection) == 1
    assert detection[0].name == "StateCacheUpdate"
    assert detection[0].node_ids == (1,)
    assert detection[0].confidence == CONFIDENCE_VERY_STRONG
    assert "update_recurrent_state" in detection[0].evidence


def test_cache_detector_recognises_direct_causal_conv_state_write() -> None:
    frame = SourceFrame(
        "transformers/models/hybrid/modeling.py", 50, "torch_causal_conv1d_update"
    )
    package = _build(
        ops=[(1, "copy_", [1, 2], 3, (), 1)],
        sources=[SourceRecord(id=1, primary=frame, stack=(frame,))],
    )
    package.graph.op(1).effects = Effects(
        mutated_storages=(StorageMutation(1, 0, 1),)
    )

    detection = CacheUpdateDetector().detect(package)

    assert len(detection) == 1
    assert detection[0].name == "StateCacheUpdate"
    assert "torch_causal_conv1d_update" in detection[0].evidence


def test_named_state_update_still_requires_physical_mutation() -> None:
    frame = SourceFrame("transformers/cache_utils.py", 100, "update_conv_state")
    package = _build(
        ops=[(1, "clone", [1], 2, (), 1)],
        sources=[SourceRecord(id=1, primary=frame, stack=(frame,))],
    )

    assert CacheUpdateDetector().detect(package) == []


def test_named_recurrent_update_outside_cache_source_is_rejected() -> None:
    frame = SourceFrame("project/model.py", 100, "update_recurrent_state")
    package = _build(
        ops=[(1, "copy_", [1, 2], 3, (), 1)],
        sources=[SourceRecord(id=1, primary=frame, stack=(frame,))],
    )
    package.graph.op(1).effects = Effects(
        mutated_storages=(StorageMutation(1, 0, 1),)
    )

    assert CacheUpdateDetector().detect(package) == []


# -- invocation splitting --------------------------------------------------


def test_split_is_strict_by_default() -> None:
    """A hole splits the run unless the caller opts into tolerating it."""
    package = _rope_package()
    assert split_invocations(package.graph, [1, 4]) == [(1,), (4,)]


def test_split_fills_a_tolerated_gap() -> None:
    """With a larger max_gap the in-between operators are absorbed.

    This is what keeps a region a contiguous slice of execution, so its derived
    boundary stays clean (IR §34).
    """
    package = _rope_package()
    assert split_invocations(package.graph, [1, 4], max_gap=3) == [(1, 2, 3, 4)]


def test_split_keeps_contiguous_runs_intact() -> None:
    package = _rope_package()
    assert split_invocations(package.graph, [1, 2, 3, 4]) == [(1, 2, 3, 4)]


def test_split_separates_distant_runs() -> None:
    package = _rope_package()
    runs = split_invocations(package.graph, [1, 2, 3, 4, 6, 7])
    assert runs == [(1, 2, 3, 4), (6, 7)]


def test_split_ignores_unknown_ids() -> None:
    package = _rope_package()
    assert split_invocations(package.graph, [999]) == []
    assert split_invocations(package.graph, []) == []


def test_is_contiguous() -> None:
    package = _rope_package()
    assert is_contiguous(package.graph, [1, 2, 3])
    assert not is_contiguous(package.graph, [1, 4])


def test_split_invocations_sparse_duplicates_and_reindex_invalidation() -> None:
    """split_invocations matches linear span filtering for sparse gaps, duplicate
    execution_index values, single-op runs, and post-mutation reindex()."""
    ops = [
        OperatorRecord(id=1, execution_index=0, namespace="aten", op="a"),
        OperatorRecord(id=2, execution_index=2, namespace="aten", op="b"),
        OperatorRecord(id=3, execution_index=5, namespace="aten", op="c"),
        OperatorRecord(id=4, execution_index=5, namespace="aten", op="d"),
        OperatorRecord(id=5, execution_index=8, namespace="aten", op="e"),
        OperatorRecord(id=6, execution_index=20, namespace="aten", op="f"),
    ]
    graph = Graph(operators=ops)

    # Single-op run keeps just that matched op even when another op shares execution_index.
    assert split_invocations(graph, [3]) == [(3,)]
    # Contiguous run with duplicate execution_index (gap == 0 <= 1) stays in one run.
    assert split_invocations(graph, [3, 4]) == [(3, 4)]
    # Sparse gaps: 5 - 0 = 5 > 3 splits op 1 from (3, 4, 5), while max_gap=5 merges all.
    assert split_invocations(graph, [1, 3, 5], max_gap=1) == [(1,), (3,), (5,)]
    assert split_invocations(graph, [1, 3, 5], max_gap=3) == [(1,), (3, 4, 5)]
    assert split_invocations(graph, [1, 3, 5], max_gap=5) == [(1, 2, 3, 4, 5)]
    assert split_invocations(graph, [1, 3, 5, 6], max_gap=5) == [
        (1, 2, 3, 4, 5),
        (6,),
    ]

    # Post-mutation reindex() invalidates cached execution span.
    graph.op(6).execution_index = 4
    graph.reindex()
    assert split_invocations(graph, [1, 3, 5], max_gap=5) == [(1, 2, 6, 3, 4, 5)]


def test_fill_span_does_not_call_ops_in_execution_order(monkeypatch) -> None:
    """_fill_span must use Graph's cached execution-span query instead of copying all ops."""
    package = _rope_package()
    # Warm the cache first.
    package.graph.op_ids_in_execution_span(0, 0)

    def _forbidden(_self: Graph):
        raise AssertionError("ops_in_execution_order should not be called by _fill_span")

    monkeypatch.setattr(Graph, "ops_in_execution_order", _forbidden)
    assert split_invocations(package.graph, [1, 2, 3, 4]) == [(1, 2, 3, 4)]
    assert split_invocations(package.graph, [1, 4], max_gap=3) == [(1, 2, 3, 4)]


def _build_synthetic_transformer(num_layers: int) -> TracePackage:
    modules: list[ModuleRecord] = [
        ModuleRecord(
            id=1,
            path="model",
            type="transformers.models.llama.modeling_llama.LlamaModel",
        ),
    ]
    sources: list[SourceRecord] = [
        SourceRecord(
            id=1,
            primary=SourceFrame("modeling_llama.py", 120, "apply_rotary_pos_emb"),
            stack=(
                SourceFrame("modeling_llama.py", 120, "apply_rotary_pos_emb"),
                SourceFrame("modeling_llama.py", 350, "forward"),
            ),
        ),
        SourceRecord(
            id=2,
            primary=SourceFrame("transformers/cache_utils.py", 210, "update"),
            stack=(
                SourceFrame("transformers/cache_utils.py", 210, "update"),
                SourceFrame("modeling_llama.py", 360, "forward"),
            ),
        ),
        SourceRecord(
            id=3,
            primary=SourceFrame(
                "modeling_llama.py", 400, "scaled_dot_product_attention"
            ),
            stack=(
                SourceFrame(
                    "modeling_llama.py", 400, "scaled_dot_product_attention"
                ),
            ),
        ),
    ]

    ops: list[OperatorRecord] = []
    values: list[TensorValueRecord] = [
        TensorValueRecord(
            id=1,
            dtype="float32",
            shape=(2, 2),
            stride=(2, 1),
            storage_id=1,
            storage_version=0,
        )
    ]
    next_mid = 2
    next_op_id = 1
    next_val_id = 2
    prev_vid = 1

    def _add_op(
        op_name: str,
        mstack: tuple[int, ...],
        sid: int | None = None,
        mutate: bool = False,
    ) -> None:
        nonlocal next_op_id, next_val_id, prev_vid
        out_vid = next_val_id
        next_val_id += 1
        values.append(
            TensorValueRecord(
                id=out_vid,
                dtype="float32",
                shape=(2, 2),
                stride=(2, 1),
                storage_id=out_vid,
                storage_version=1 if mutate else 0,
            )
        )
        effects = (
            Effects(mutated_storages=(StorageMutation(out_vid, 0, 1),))
            if mutate
            else Effects()
        )
        ops.append(
            OperatorRecord(
                id=next_op_id,
                execution_index=next_op_id - 1,
                namespace="aten",
                op=op_name,
                overload="default",
                positional_args=(TensorRef(prev_vid),),
                result=TensorRef(out_vid),
                module_stack=mstack,
                source_id=sid,
                effects=effects,
            )
        )
        next_op_id += 1
        prev_vid = out_vid

    for layer in range(num_layers):
        prefix = f"model.layers.{layer}"
        mids = list(range(next_mid, next_mid + 12))
        next_mid += 12
        (
            layer_mid,
            norm1_mid,
            attn_mid,
            q_mid,
            k_mid,
            v_mid,
            o_mid,
            norm2_mid,
            mlp_mid,
            gate_mid,
            up_mid,
            down_mid,
        ) = mids
        modules.extend(
            [
                ModuleRecord(
                    id=layer_mid,
                    path=prefix,
                    type="transformers.models.llama.modeling_llama.LlamaDecoderLayer",
                ),
                ModuleRecord(
                    id=norm1_mid,
                    path=f"{prefix}.input_layernorm",
                    type="transformers.models.llama.modeling_llama.LlamaRMSNorm",
                ),
                ModuleRecord(
                    id=attn_mid,
                    path=f"{prefix}.self_attn",
                    type="transformers.models.llama.modeling_llama.LlamaAttention",
                ),
                ModuleRecord(
                    id=q_mid,
                    path=f"{prefix}.self_attn.q_proj",
                    type="torch.nn.modules.linear.Linear",
                ),
                ModuleRecord(
                    id=k_mid,
                    path=f"{prefix}.self_attn.k_proj",
                    type="torch.nn.modules.linear.Linear",
                ),
                ModuleRecord(
                    id=v_mid,
                    path=f"{prefix}.self_attn.v_proj",
                    type="torch.nn.modules.linear.Linear",
                ),
                ModuleRecord(
                    id=o_mid,
                    path=f"{prefix}.self_attn.o_proj",
                    type="torch.nn.modules.linear.Linear",
                ),
                ModuleRecord(
                    id=norm2_mid,
                    path=f"{prefix}.post_attention_layernorm",
                    type="transformers.models.llama.modeling_llama.LlamaRMSNorm",
                ),
                ModuleRecord(
                    id=mlp_mid,
                    path=f"{prefix}.mlp",
                    type="transformers.models.llama.modeling_llama.LlamaMLP",
                ),
                ModuleRecord(
                    id=gate_mid,
                    path=f"{prefix}.mlp.gate_proj",
                    type="torch.nn.modules.linear.Linear",
                ),
                ModuleRecord(
                    id=up_mid,
                    path=f"{prefix}.mlp.up_proj",
                    type="torch.nn.modules.linear.Linear",
                ),
                ModuleRecord(
                    id=down_mid,
                    path=f"{prefix}.mlp.down_proj",
                    type="torch.nn.modules.linear.Linear",
                ),
            ]
        )
        for op_name in ("pow", "mean", "add", "rsqrt", "mul"):
            _add_op(op_name, (1, layer_mid, norm1_mid))
        for proj_mid in (q_mid, k_mid, v_mid):
            for op_name in ("t", "mm", "view"):
                _add_op(op_name, (1, layer_mid, attn_mid, proj_mid))
        for op_name in ("mul", "neg", "cat", "mul", "add", "mul", "cat", "add"):
            _add_op(op_name, (1, layer_mid, attn_mid), sid=1)
        _add_op("slice", (1, layer_mid, attn_mid), sid=2)
        _add_op("copy_", (1, layer_mid, attn_mid), sid=2, mutate=True)
        _add_op("slice", (1, layer_mid, attn_mid), sid=2)
        _add_op("copy_", (1, layer_mid, attn_mid), sid=2, mutate=True)
        for op_name in ("bmm", "mul", "softmax", "bmm", "transpose", "contiguous"):
            _add_op(op_name, (1, layer_mid, attn_mid), sid=3)
        for op_name in ("t", "mm", "view"):
            _add_op(op_name, (1, layer_mid, attn_mid, o_mid))
        _add_op("add", (1, layer_mid))
        for op_name in ("pow", "mean", "add", "rsqrt", "mul"):
            _add_op(op_name, (1, layer_mid, norm2_mid))
        for proj_mid in (gate_mid, up_mid):
            for op_name in ("t", "mm", "view"):
                _add_op(op_name, (1, layer_mid, mlp_mid, proj_mid))
        _add_op("silu", (1, layer_mid, mlp_mid))
        _add_op("mul", (1, layer_mid, mlp_mid))
        for op_name in ("t", "mm", "view"):
            _add_op(op_name, (1, layer_mid, mlp_mid, down_mid))
        _add_op("add", (1, layer_mid))

    graph = Graph(
        operators=ops,
        values=values,
        inputs=[GraphIO("x", TensorRef(1))],
        outputs=[GraphIO("y", TensorRef(prev_vid))],
    )
    graph.recompute_links()
    return TracePackage(
        manifest=Manifest(), graph=graph, modules=modules, sources=sources
    )


def test_semantic_detect_scaling_and_baseline_parity(monkeypatch) -> None:
    """Synthetic Transformer regression test: detect() matches linear-scan baseline
    identically (detections, regions, annotations) and scales linearly from 8 to 96 layers."""
    import inferref.semantic.invocations as inv_mod

    def _baseline_fill_span(graph: Graph, run: list[int]) -> tuple[int, ...]:
        first = graph.op(run[0]).execution_index
        last = graph.op(run[-1]).execution_index
        if first == last:
            return tuple(run)
        return tuple(
            op.id
            for op in graph.ops_in_execution_order()
            if first <= op.execution_index <= last
        )

    sorts_by_graph: dict[int, int] = {}
    span_ids_by_graph: dict[int, int] = {}
    in_fill_span = 0

    real_ensure_ops_order = Graph._ensure_ops_order
    real_ops_in_execution_order = Graph.ops_in_execution_order
    real_op_ids_in_execution_span = Graph.op_ids_in_execution_span
    real_fill_span = inv_mod._fill_span

    def _counting_ensure_ops_order(self: Graph):
        stamp = self._ops_order_stamp
        is_cache_miss = (
            self._ops_order_cache is None
            or self._op_exec_indices_cache is None
            or self._op_exec_ids_cache is None
            or stamp is None
            or stamp[0] is not self.operators
            or stamp[1] != len(self.operators)
        )
        if is_cache_miss:
            sorts_by_graph[id(self)] = sorts_by_graph.get(id(self), 0) + 1
        return real_ensure_ops_order(self)

    def _guarded_ops_in_execution_order(self: Graph):
        if in_fill_span > 0:
            raise AssertionError(
                "_fill_span must not call Graph.ops_in_execution_order"
            )
        return real_ops_in_execution_order(self)

    def _counting_op_ids_in_execution_span(
        self: Graph, first_execution_index: int, last_execution_index: int
    ) -> tuple[int, ...]:
        result = real_op_ids_in_execution_span(
            self, first_execution_index, last_execution_index
        )
        span_ids_by_graph[id(self)] = span_ids_by_graph.get(id(self), 0) + len(result)
        return result

    def _tracking_fill_span(graph: Graph, run: list[int]) -> tuple[int, ...]:
        nonlocal in_fill_span
        in_fill_span += 1
        try:
            return real_fill_span(graph, run)
        finally:
            in_fill_span -= 1

    pkg_8 = _build_synthetic_transformer(8)
    pkg_96 = _build_synthetic_transformer(96)

    with monkeypatch.context() as mp:
        mp.setattr(Graph, "_ensure_ops_order", _counting_ensure_ops_order)
        mp.setattr(Graph, "ops_in_execution_order", _guarded_ops_in_execution_order)
        mp.setattr(
            Graph, "op_ids_in_execution_span", _counting_op_ids_in_execution_span
        )
        mp.setattr(inv_mod, "_fill_span", _tracking_fill_span)

        new_8 = detect(pkg_8)
        new_96 = detect(pkg_96)

        span_ids_8 = span_ids_by_graph.get(id(pkg_8.graph), 0)
        span_ids_96 = span_ids_by_graph.get(id(pkg_96.graph), 0)

        # A second detect() call must reuse the cached operator ordering.
        assert detect(pkg_8) == new_8
        assert detect(pkg_96) == new_96

    assert len(new_8) == 120
    assert len(new_96) == 1440
    # Operator ordering is sorted at most once per graph across repeated detect() calls.
    assert sorts_by_graph.get(id(pkg_8.graph), 0) <= 1
    assert sorts_by_graph.get(id(pkg_96.graph), 0) <= 1
    # Span lookups scale strictly linearly (12x) from 8 to 96 layers.
    assert span_ids_8 > 0
    assert span_ids_96 == 12 * span_ids_8

    # Verify exact parity of Detection tuples, regions, and annotations vs baseline.
    pkg_8_ref = _build_synthetic_transformer(8)
    with monkeypatch.context() as mp:
        mp.setattr(inv_mod, "_fill_span", _baseline_fill_span)
        ref_8 = detect(pkg_8_ref)
    assert new_8 == ref_8

    applied_new = apply_detections(pkg_8, new_8)
    applied_ref = apply_detections(pkg_8_ref, ref_8)
    assert [r.to_dict() for r in applied_new.regions] == [
        r.to_dict() for r in applied_ref.regions
    ]
    assert [op.annotations for op in pkg_8.graph.operators] == [
        op.annotations for op in pkg_8_ref.graph.operators
    ]


@pytest.mark.benchmark
def test_semantic_detect_scaling_benchmark() -> None:
    import statistics
    import time

    trials = 5
    pkg_8 = _build_synthetic_transformer(8)
    pkg_96 = _build_synthetic_transformer(96)

    # Warmup
    assert len(detect(pkg_8)) == 120
    assert len(detect(pkg_96)) == 1440

    samples_8: list[float] = []
    samples_96: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        detect(pkg_8)
        samples_8.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        detect(pkg_96)
        samples_96.append(time.perf_counter() - t0)

    dt_8 = statistics.median(samples_8)
    dt_96 = statistics.median(samples_96)
    # 12x depth should scale near-linearly (well below the ~60-80x quadratic baseline).
    assert dt_96 / max(dt_8, 1e-6) < 25.0


# -- orchestration ---------------------------------------------------------


def test_detect_filters_by_confidence() -> None:
    package = _linear_package()
    assert any(d.confidence == CONFIDENCE_STRONG for d in detect(package))
    # 1.0 keeps only the deterministic torch built-ins.
    strict = detect(package, min_confidence=1.0)
    assert strict
    assert {d.name for d in strict} == {"Linear"}


def test_detect_deduplicates_identical_node_sets() -> None:
    """One construct recognised twice yields one region, the more confident."""
    modules = [ModuleRecord(id=1, path="rope", type="mymodel.RotaryEmbedding")]
    frame = SourceFrame("model.py", 10, "apply_rotary_pos_emb")
    sources = [SourceRecord(id=1, primary=frame, stack=(frame,))]
    package = _build(
        ops=[(1, "mul", [1, 2], 3, (1,), 1)], modules=modules, sources=sources
    )

    found = detect(package)
    assert len(found) == 1
    # source_function (0.95) beats module name heuristic (0.90).
    assert found[0].confidence == CONFIDENCE_VERY_STRONG


def test_detect_retains_different_semantics_on_identical_node_sets() -> None:
    """One physical boundary may carry multiple valid semantic readings."""
    package = _build(ops=[(1, "mul", [1, 2], 3, (), None)])

    class FixedDetector:
        def __init__(self, semantic: str) -> None:
            self.semantic = semantic

        def detect(self, _package: TracePackage) -> list[Detection]:
            return [
                Detection(
                    name=self.semantic,
                    node_ids=(1,),
                    confidence=CONFIDENCE_STRONG,
                    detector=f"test.{self.semantic}",
                    method="module",
                )
            ]

    found = detect(
        package,
        detectors=[FixedDetector("MLP"), FixedDetector("SwiGLU")],
    )

    assert {d.name for d in found} == {"MLP", "SwiGLU"}
    applied = apply_detections(package, found)
    assert {region.semantic.name for region in applied.regions} == {"MLP", "SwiGLU"}
    assert {annotation.name for annotation in package.graph.op(1).annotations} == {
        "MLP",
        "SwiGLU",
    }


def test_detect_orders_outermost_first() -> None:
    found = detect(_linear_package())
    sizes = [len(d.node_ids) for d in found]
    assert sizes == sorted(sizes, reverse=True)


def test_detect_uses_execution_order_not_opaque_operator_ids() -> None:
    package = _build(
        ops=[
            (100, "early", [1], 2, (), None),
            (1, "late", [2], 3, (), None),
        ]
    )

    class ReversedIdDetector:
        name = "reversed_ids"

        def detect(self, _package: TracePackage) -> list[Detection]:
            return [
                Detection("Late", (1,), 1.0, "test.order", "module"),
                Detection("Early", (100,), 1.0, "test.order", "module"),
            ]

    found = detect(package, detectors=[ReversedIdDetector()])

    assert [item.name for item in found] == ["Early", "Late"]


def test_apply_writes_annotations_and_regions() -> None:
    package = _linear_package()
    result = apply_detections(package, detect(package))

    assert result.regions
    assert result.annotated_operators == 4      # the Frobnicator op stays unlabelled
    assert {r.name for r in package.regions} >= {
        "Linear@attn.q_proj",
        "Linear@attn.k_proj",
        "Attention@attn",
    }
    region = next(r for r in package.regions if r.name == "Linear@attn.q_proj")
    assert region.semantic is not None
    assert region.semantic.name == "Linear"
    assert region.semantic.confidence == CONFIDENCE_DETERMINISTIC
    assert region.creation_method == "module"


def test_annotations_nest_innermost_last() -> None:
    package = _linear_package()
    apply_detections(package, detect(package))

    op = package.graph.op(1)   # inside Linear, inside Attention
    names = [a.name for a in op.annotations if a.type == "semantic"]
    assert names == ["Attention", "Linear"]


def test_apply_does_not_touch_physical_truth() -> None:
    """SPEC §68.3: semantics annotate, they never rewrite the trace."""
    package = _linear_package()
    before = [
        (o.id, o.canonical_name, o.execution_index, o.positional_args, o.result)
        for o in package.graph.operators
    ]
    apply_detections(package, detect(package))
    after = [
        (o.id, o.canonical_name, o.execution_index, o.positional_args, o.result)
        for o in package.graph.operators
    ]
    assert before == after


def test_detected_regions_validate() -> None:
    """Derived boundaries must satisfy IR §48 invariant 9."""
    package = _linear_package()
    apply_detections(package, detect(package))
    errors = [i for i in validate_package(package) if i.severity == "error"]
    assert not errors, "\n".join(str(i) for i in errors)


def test_annotate_only() -> None:
    package = _linear_package()
    result = apply_detections(package, detect(package), create_regions=False)
    assert result.annotated_operators > 0
    assert not package.regions


def test_regions_only() -> None:
    package = _linear_package()
    apply_detections(package, detect(package), annotate=False)
    assert package.regions
    assert all(not op.annotations for op in package.graph.operators)


def test_clear_semantic_annotations() -> None:
    package = _linear_package()
    apply_detections(package, detect(package))
    removed = clear_semantic_annotations(package)
    assert removed > 0
    assert all(not op.annotations for op in package.graph.operators)


def test_name_collisions_are_suffixed() -> None:
    package = _linear_package()
    detections = detect(package)
    apply_detections(package, detections)
    apply_detections(package, detections)   # again, into the same package
    names = [r.name for r in package.regions]
    assert len(names) == len(set(names))
    assert any(n.endswith("#1") for n in names)


def test_annotations_are_not_duplicated_on_rerun() -> None:
    package = _linear_package()
    detections = detect(package)
    apply_detections(package, detections, create_regions=False)
    first = [len(op.annotations) for op in package.graph.operators]
    apply_detections(package, detections, create_regions=False)
    assert [len(op.annotations) for op in package.graph.operators] == first


def test_detections_survive_a_roundtrip(tmp_path) -> None:
    package = _linear_package()
    apply_detections(package, detect(package))
    package.save(tmp_path / "trace")

    reloaded = TracePackage.load(tmp_path / "trace")
    op = reloaded.graph.op(1)
    semantic = [a for a in op.annotations if a.type == "semantic"]
    assert [a.name for a in semantic] == ["Attention", "Linear"]
    assert semantic[-1].detector.startswith("inferref.semantic.")
    assert any(r.name == "Attention@attn" for r in reloaded.regions)


# -- registry --------------------------------------------------------------


def test_registry() -> None:
    assert detector_names() == ["module_type", "source_function", "cache_update"]
    assert len(select(None)) == 3
    assert [d.name for d in select(["source_function"])] == ["source_function"]
    with pytest.raises(ValueError, match="unknown detector"):
        select(["nope"])


def test_detector_entry_point_is_explicit_and_validated(monkeypatch) -> None:
    from inferref.semantic import registry

    class PluginDetector:
        name = "project_gate"

        def detect(self, _package):
            return []

    class Distribution:
        name = "project-detectors"
        version = "1.2.3"

    class Entry:
        name = "project_gate"
        value = "project.detectors:create"
        dist = Distribution()

        def load(self):
            return PluginDetector

    class Entries(list):
        def select(self, *, group):
            return self if group == registry.ENTRY_POINT_GROUP else []

    def fake_entry_points(*, group: str | None = None, **kwargs: object) -> Entries:
        if group is None or group == registry.ENTRY_POINT_GROUP:
            return Entries([Entry()])
        return Entries()

    monkeypatch.setattr(registry.metadata, "entry_points", fake_entry_points)

    # Installed plugins do not alter the default detector set.
    assert [item.name for item in select(None)] == [
        "module_type",
        "source_function",
        "cache_update",
    ]
    assert "project_gate" in detector_names()
    assert [item.name for item in select(["project_gate"])] == ["project_gate"]
    descriptor = registry.plugin_descriptors(load=True)[0]
    assert descriptor.status == "loaded"
    assert descriptor.version == "1.2.3"


def test_selecting_one_detector_excludes_the_other() -> None:
    package = _rope_package()
    found = detect(package, detector_names=["module_type"])
    assert all(d.method == "module" for d in found)


# -- Detection record ------------------------------------------------------


def test_detection_rejects_empty_node_set() -> None:
    with pytest.raises(ValueError, match="no nodes"):
        Detection(name="X", node_ids=(), confidence=1.0, detector="d", method="module")


def test_detection_rejects_out_of_range_confidence() -> None:
    with pytest.raises(ValueError, match="confidence"):
        Detection(name="X", node_ids=(1,), confidence=1.5, detector="d", method="module")


def test_detection_region_name() -> None:
    scoped = Detection(
        name="RoPE", node_ids=(1,), confidence=1.0, detector="d",
        method="source_function", scope="layers.0.self_attn",
    )
    assert scoped.region_name == "RoPE@layers.0.self_attn"
    bare = Detection(name="RoPE", node_ids=(1,), confidence=1.0, detector="d", method="module")
    assert bare.region_name == "RoPE"
