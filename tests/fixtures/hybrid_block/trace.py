"""Build a single-token SDPA → Gated DeltaNet → sparse MoE trace without Torch."""

from pathlib import Path

import numpy as np

from inferref.ir.graph import Graph, GraphIO
from inferref.ir.manifest import Capture, Manifest, ModelInfo, NamedVersion
from inferref.ir.module import ModuleRecord
from inferref.ir.operator import OperatorRecord
from inferref.ir.package import TracePackage
from inferref.ir.source import SourceFrame, SourceRecord
from inferref.ir.tensor_value import CaptureInfo, TensorValueRecord
from inferref.ir.values import TensorRef, TupleValue
from inferref.tensor import codec


def build_trace(root: Path) -> TracePackage:
    # One key makes attention weight 1. The two squeeze copies connect the
    # rank-4, rank-3 and rank-2 boundaries without changing their contracts.
    arrays = {
        "query": np.array([[[[1, 0]]]], np.float32),
        "key": np.array([[[[0, 1]]]], np.float32),
        "value": np.array([[[[1, 2]]]], np.float32),
        "attn_output": np.array([[[[1, 2]]]], np.float32),
        "q": np.array([[[1, 2]]], np.float32),
        "k": np.array([[[1, 0]]], np.float32),
        "v": np.array([[[3, 1]]], np.float32),
        "decay": np.array([[0.5]], np.float32),
        "beta": np.array([[0.5]], np.float32),
        "state_in": np.array([[[[1, 1], [2, 0]]]], np.float32),
        "gdn_output": np.array([[[3.5, 0.5]]], np.float32),
        "state_out": np.array([[[[1.5, 0.5], [1, 0]]]], np.float32),
        "hidden_states": np.array([[3.5, 0.5]], np.float32),
        "router_logits": np.array([[3, 3, 0]], np.float32),
        "top_k": np.array([2], np.int32),
        "norm_topk_prob": np.array([True]),
        "expert_outputs": np.array([[[1, 2], [3, 0]]], np.float32),
        "moe_output": np.array([[2, 1]], np.float32),
        "topk_indices": np.array([[0, 1]], np.int32),
        "topk_weights": np.array([[0.5, 0.5]], np.float32),
    }
    graph = Graph()
    refs = {}
    for index, (name, array) in enumerate(arrays.items()):
        payload = f"tensors/v{index}.irtensor"
        codec.write_array(root / payload, array)
        refs[name] = TensorRef(index)
        graph.values.append(
            TensorValueRecord(
                id=index,
                dtype=str(array.dtype),
                shape=array.shape,
                stride=codec.contiguous_stride(array.shape),
                capture=CaptureInfo(mode="full", payload=payload),
            )
        )

    def op(
        name: str,
        inputs: tuple[str, ...],
        outputs: tuple[str, ...],
        module: int | None = None,
        source: int | None = None,
    ) -> None:
        index = len(graph.operators)
        results = tuple(refs[key] for key in outputs)
        graph.operators.append(
            OperatorRecord(
                id=index,
                execution_index=index,
                namespace="hybrid",
                op=name,
                positional_args=tuple(refs[key] for key in inputs),
                result=results[0] if len(results) == 1 else TupleValue(results),
                module_stack=(module,) if module is not None else (),
                source_id=source,
            )
        )

    op("sdpa", ("query", "key", "value"), ("attn_output",), module=1, source=1)
    op("squeeze_copy", ("attn_output",), ("q",))
    op(
        "gated_delta_step",
        ("q", "k", "v", "decay", "beta", "state_in"),
        ("gdn_output", "state_out"),
        module=2,
        source=2,
    )
    op("squeeze_copy", ("gdn_output",), ("hidden_states",))
    op(
        "route_combine",
        ("hidden_states", "router_logits", "top_k", "norm_topk_prob", "expert_outputs"),
        ("moe_output", "topk_indices", "topk_weights"),
        module=3,
    )
    graph.reindex()
    graph.recompute_links()
    for name, ref in refs.items():
        value = graph.value(ref.value_id)
        if value.producer is None:
            graph.inputs.append(GraphIO(name, ref))
        if not value.consumers:
            graph.outputs.append(GraphIO(name, ref))

    sdpa = SourceFrame("hybrid.py", 10, "scaled_dot_product_attention")
    gdn = SourceFrame("hybrid.py", 20, "recurrent_gated_delta_rule")
    package = TracePackage(
        manifest=Manifest(
            model=ModelInfo(name="hybrid_block"),
            capture=Capture(tensor_policy="full"),
            frontend=NamedVersion("synthetic", "1"),
            reference_framework=NamedVersion("numpy", "unknown"),
        ),
        graph=graph,
        modules=[
            ModuleRecord(id=1, path="sdpa", type="hybrid.Attention"),
            ModuleRecord(id=2, path="gdn", type="hybrid.GatedDeltaNet"),
            ModuleRecord(id=3, path="moe", type="hybrid.Qwen3MoeSparseMoeBlock"),
        ],
        sources=[
            SourceRecord(id=1, primary=sdpa, stack=(sdpa,)),
            SourceRecord(id=2, primary=gdn, stack=(gdn,)),
        ],
    )
    package.save(root)
    return package
