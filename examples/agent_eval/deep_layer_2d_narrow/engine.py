"""Candidate NumPy engine for the InferRef multi-step stack evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from inferref.tensor import codec


def run_stack(
    x: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
) -> np.ndarray:
    """Run the synthetic tanh stack over every step and layer."""

    batch, steps, hidden = x.shape
    layers = weights.shape[0]
    output = np.empty((batch, steps, hidden), dtype=np.float32)
    for step in range(steps):
        state = x[:, step, :].astype(np.float32)
        for layer in range(layers):
            scale = 2.0 if layer == 11 and step > 0 else 1.0
            state = (
                state
                + np.tanh(state @ weights[layer] + bias[layer] * np.float32(scale))
            ).astype(np.float32)
        output[:, step, :] = state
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
    result = run_stack(tensors["x"], tensors["weights"], tensors["bias"])
    relative = "output.irtensor"
    codec.write_array(output / relative, np.asarray(result, dtype=np.float32))
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "engine": "agent-eval-deep-layer",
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
