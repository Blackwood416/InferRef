"""Candidate NumPy engine for the InferRef quantized KV decode evaluation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from inferref.tensor import codec


def decode_attention(
    scales: np.ndarray,
    new_k: np.ndarray,
    new_v: np.ndarray,
    query: np.ndarray,
) -> np.ndarray:
    """Append INT8 K/V tokens and run GQA attention at each step."""

    batch, kv_heads, capacity = scales.shape
    head_dim = new_k.shape[-1]
    steps = new_k.shape[2]
    query_heads = query.shape[1]
    ratio = query_heads // kv_heads
    cache_k_codes = np.zeros((batch, kv_heads, capacity, head_dim), dtype=np.int8)
    cache_v_codes = np.zeros((batch, kv_heads, capacity, head_dim), dtype=np.int8)
    output = np.empty((batch, query_heads, steps, head_dim), dtype=np.float32)
    scale_value = np.float32(1.0 / math.sqrt(head_dim))
    for step in range(steps):
        quant_scale = scales[:, :, step][:, :, None]
        cache_k_codes[:, :, step, :] = np.clip(
            np.rint(new_k[:, :, step, :] / quant_scale), -127.0, 127.0
        ).astype(np.int8)
        cache_v_codes[:, :, step, :] = np.clip(
            np.rint(new_v[:, :, step, :] / quant_scale), -127.0, 127.0
        ).astype(np.int8)
        cache_k = np.empty((batch, kv_heads, capacity, head_dim), dtype=np.float32)
        cache_v = np.empty((batch, kv_heads, capacity, head_dim), dtype=np.float32)
        for pos in range(step + 1):
            slot = pos % (capacity - 1)
            dequant_scale = scales[:, :, slot][:, :, None]
            cache_k[:, :, pos, :] = (
                cache_k_codes[:, :, pos, :].astype(np.float32) * dequant_scale
            )
            cache_v[:, :, pos, :] = (
                cache_v_codes[:, :, pos, :].astype(np.float32) * dequant_scale
            )
        expanded_k = np.repeat(cache_k[:, :, : step + 1, :], ratio, axis=1)
        expanded_v = np.repeat(cache_v[:, :, : step + 1, :], ratio, axis=1)
        query_step = query[:, :, step : step + 1, :]
        scores = (
            np.matmul(query_step, np.swapaxes(expanded_k, -1, -2)) * scale_value
        ).astype(np.float32)
        row_max = np.max(scores, axis=-1, keepdims=True)
        shifted = (scores - row_max).astype(np.float32)
        exp_values = np.exp(shifted).astype(np.float32)
        denominator = np.sum(exp_values, axis=-1, keepdims=True, dtype=np.float32)
        weights = (exp_values / denominator).astype(np.float32)
        attended = np.matmul(weights, expanded_v).astype(np.float32)
        output[:, :, step, :] = attended[:, :, 0, :]
    return output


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
    result = decode_attention(
        tensors["scales"],
        tensors["new_k"],
        tensors["new_v"],
        tensors["query"],
    )
    relative = "output.irtensor"
    codec.write_array(output / relative, np.asarray(result, dtype=np.float32))
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "engine": "agent-eval-quant-kv-decode",
                "outputs": [{"name": "output", "payload": relative}],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
