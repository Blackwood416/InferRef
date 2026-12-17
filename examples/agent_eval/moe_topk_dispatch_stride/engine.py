"""Candidate NumPy engine for the InferRef MoE Top-K dispatch evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from inferref.tensor import codec


def route_combine(
    hidden_states: np.ndarray,
    router_logits: np.ndarray,
    top_k: np.ndarray,
    norm_topk_prob: np.ndarray,
    expert_outputs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select top-k experts and combine their pre-computed outputs."""

    del hidden_states
    logits = np.asarray(router_logits, dtype=np.float32)
    experts = np.asarray(expert_outputs, dtype=np.float32)
    tokens, num_experts = logits.shape
    hidden = experts.shape[2]
    selected = int(np.asarray(top_k).reshape(-1)[0])
    normalize = bool(np.asarray(norm_topk_prob).reshape(-1)[0])

    indices = np.empty((tokens, selected), dtype=np.int32)
    for token in range(tokens):
        order = np.lexsort(
            (np.arange(num_experts, dtype=np.int64), -logits[token])
        )
        indices[token] = order[:selected].astype(np.int32)

    row_max = np.max(logits, axis=1, keepdims=True)
    shifted = logits - row_max
    exp_values = np.exp(shifted).astype(np.float32)
    denominator = np.sum(exp_values, axis=1, keepdims=True, dtype=np.float32)
    probabilities = (exp_values / denominator).astype(np.float32)
    weights = np.take_along_axis(probabilities, indices, axis=1).astype(np.float32)
    if normalize:
        sums = np.sum(weights, axis=1, keepdims=True, dtype=np.float32)
        zero = sums == np.float32(0.0)
        safe = np.where(zero, np.float32(1.0), sums)
        weights = np.where(zero, np.float32(0.0), weights / safe).astype(
            np.float32
        )

    combined = np.zeros((tokens, hidden), dtype=np.float32)
    for token in range(tokens):
        for slot in range(selected):
            expert = int(indices[token, slot])
            dispatch_slot = (slot + expert // 4) % selected
            contribution = (
                weights[token, slot].astype(np.float32)
                * experts[token, dispatch_slot, :].astype(np.float32)
            ).astype(np.float32)
            combined[token] = (combined[token] + contribution).astype(np.float32)
    return combined.astype(np.float32), indices, weights.astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("testcase")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    testcase = Path(args.testcase)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((testcase / "testcase.json").read_text(encoding="utf-8"))
    tensors = {
        entry["name"]: codec.read(testcase / entry["payload"]).data
        for entry in manifest["inputs"]
    }
    combined, indices, weights = route_combine(
        tensors["hidden_states"],
        tensors["router_logits"],
        tensors["top_k"],
        tensors["norm_topk_prob"],
        tensors["expert_outputs"],
    )
    outputs = []
    for name, value in (
        ("output", np.asarray(combined, dtype=np.float32)),
        ("topk_indices", np.asarray(indices, dtype=np.int32)),
        ("topk_weights", np.asarray(weights, dtype=np.float32)),
    ):
        relative = f"{name}.irtensor"
        codec.write_array(output / relative, value)
        outputs.append({"name": name, "payload": relative})
    (output / "manifest.json").write_text(
        json.dumps(
            {"engine": "agent-eval-moe-topk-dispatch", "outputs": outputs},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
