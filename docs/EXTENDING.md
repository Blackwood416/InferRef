# Extending InferRef

This page is the "where do I plug in my thing" guide for external engine
developers. InferRef ships five extension points: semantic detectors,
executable contracts, engine adapters, corpus cases, and comparator plugins.

For stateful chains of testcases (prefill → decode), see
[InferRef Scenario v0.1](spec/InferRef_Scenario_v0.1.md).

## 1. Add a semantic detector

**Goal:** teach `inferref region detect` to recognise a construct your model
uses.

**Files to create:** a Python module exposing a zero-argument factory, and a
`pyproject.toml` entry point in the `inferref.semantic_detectors` group. The
entry-point name and `detector.name` must match, and the name must not shadow a
built-in detector.

**Minimal example:**

```toml
[project.entry-points."inferref.semantic_detectors"]
my_gate = "my_pack.detectors:create_detector"
```

```python
from inferref.semantic.base import SemanticDetector, Detection

class MyGateDetector:
    name = "my_gate"

    def detect(self, package) -> list[Detection]:
        """Return every construct this detector recognises in the trace."""
        # Inspect package.graph.ops_in_execution_order() and
        # package.source(op.source_id).stack, then return Detection records
        # with contiguous node_ids. See inferref/semantic/source_function.py
        # for a complete reference implementation.
        return []

def create_detector() -> SemanticDetector:
    return MyGateDetector()
```

**Verify:**

```bash
inferref doctor --verify-plugins
inferref region detect trace/ --detector my_gate
```

If the same pack also ships executable contracts, document them with
[InferRef Contract Schema v0.1](spec/InferRef_Contract_Schema_v0.1.md).

## 2. Add an executable contract

**Goal:** define the engine ABI for one semantic operation so extraction,
validation, and adapter preflight all share the same input/output roles and
invariants.

**Files to create:** a Python module returning contract descriptors, an
optional standalone `.contract.json` schema file, and a `pyproject.toml` entry
point in the `inferref.contracts` group.

**Minimal example (SwiGLU-style):**

```toml
[project.entry-points."inferref.contracts"]
my_pack = "my_pack.contracts:build"
```

```python
def build():
    return [{
        "format": "inferref-contract",
        "format_version": "0.1",
        "id": "swiglu/fused/v1",
        "description": "SwiGLU fusion over the last dimension",
        "inputs": {"x": {"kind": "tensor"}, "gate": {"kind": "tensor"}},
        "outputs": {"y": {"kind": "tensor"}},
        "relations": [
            "y.shape == x.shape",
            "y.dtype == x.dtype",
            "gate.shape == x.shape",
        ],
        "effects": ["pure"],
    }]
```

**Verify:**

```bash
inferref contract list
inferref contract validate contracts/swiglu.contract.json
inferref testcase extract trace/ --region "SwiGLU@layers.0.mlp" \
    -o repro/swiglu --input-names x,gate --output-names y \
    --contract swiglu/fused/v1
```

The full schema, relation grammar, and CLI contract are in
[InferRef Contract Schema v0.1](spec/InferRef_Contract_Schema_v0.1.md).

## 3. Add an engine adapter

**Goal:** run your engine against a standalone testcase or a whole suite,
with capability preflight before any process is started.

**Files to create:** one `inferref-engine-adapter` v0.3 JSON file (v0.1 and
v0.2 adapters remain readable).

**Minimal example:**

```json
{
  "format": "inferref-engine-adapter",
  "format_version": "0.3",
  "name": "my-engine",
  "target_device": "cuda",
  "capabilities": {
    "device_types": ["cuda"],
    "dtypes": ["float32", "float16"],
    "max_rank": 5,
    "features": ["multiple_outputs"],
    "contracts": ["swiglu/fused/v1"],
    "contract_capabilities": {
      "swiglu/fused/v1": {
        "dtypes": ["float32"],
        "max_rank": 4
      }
    }
  },
  "command": ["my_engine", "--testcase", "{testcase}", "--output", "{output}"],
  "binary_paths": ["build/my_engine"],
  "build": {
    "argv": ["cmake", "--build", "{adapter_dir}/build", "--config", "Release"],
    "cwd": ".",
    "timeout_s": 300
  }
}
```

InferRef expands exactly four placeholders in `command` — `{testcase}`,
`{output}`, `{adapter_dir}`, and `{python}` — and starts the process without a
shell, so the adapter JSON is trusted executable configuration. Per-contract
capabilities must be subsets of the global declaration; a contradictory file is
rejected at load time, and mismatches become `unsupported` before launch.

Engine Adapter v0.3 adds two optional fields for compiled-engine alignment
loops:

- `binary_paths`: a non-empty unique array of regular-file paths (resolved
  relative to the adapter working directory). InferRef computes a deterministic
  composite SHA-256 fingerprint over the sorted files and binds it into
  `engine_identity` automatically. Missing files, directories, symlinks, and
  escaping paths fail closed before engine launch.
- `build`: an opt-in object with `argv` (non-empty string array executed with
  `shell=False`, expanding only `{python}` and `{adapter_dir}`), optional `cwd`
  (relative to the adapter directory), and optional `timeout_s` (positive
  finite number, default `300`). `build` is never executed automatically by
  `run_engine`, `run_scenario`, or `alignment_run`; it runs only on explicit
  rebuild requests such as `inferref align verify-patch <session> --rebuild`
  (or `inferref_verify_patch(rebuild=True)`).

For a C++ engine, generate the whole project instead of writing the JSON by
hand:

```bash
# Standard mode: edit the RunYourEngine body and return named outputs.
# Output loading, writing, and manifest.json are already wired.
inferref adapter scaffold repro/swiglu --language cpp --output adapter/

# Runtime-bridge mode: edit only the DebugInvoke callback; the bridge resolves
# the region key and handles loading, output writing, and manifest.json.
inferref adapter scaffold repro/swiglu --language cpp --runtime-bridge \
  --output bridge/
```

The scaffold derives `capabilities` from `derive_requirements()`, validates the
generated `adapter.json` with the same loader used by `inferref agent run`, and
writes a compilable `main.cpp` against the header-only C++ testcase helper and
runtime bridge. See
[InferRef 0.8 Adapter DX](spec/InferRef_0.8_Adapter_DX.md) for the C++ API and
the scaffold output layout.

**Verify:**

```bash
inferref agent run repro/swiglu --adapter my_engine.adapter.json \
    --runs-dir runs --json
inferref suite run suite.json --adapter my_engine.adapter.json --runs-dir runs
```

See
[InferRef 0.13 2D alignment, adapter v0.3, verify_patch and diagnostics freeze](spec/InferRef_0.13_Alignment_2D_Adapter_v0.3.md)
for Engine Adapter v0.3 (`binary_paths` and `build`) and
[InferRef Engine Adapter v0.2](spec/InferRef_Engine_Adapter_v0.2.md) for the
baseline wire contract.

## 4. Add a corpus case

**Goal:** contribute a reusable, reproducible testcase to a corpus suite.

**Files to create:** a standalone testcase directory with `testcase.json`,
`inputs/*.irtensor`, and `reference/*.irtensor`, plus a suite manifest entry.

**Minimal layout:**

```text
corpus/my-corpus/
  suite.json
  cases/swiglu-fp32/
    testcase.json
    inputs/x.irtensor
    inputs/gate.irtensor
    reference/y.irtensor
```

Suite manifest entry:

```json
{
  "format": "inferref-suite",
  "format_version": "0.1",
  "name": "my-corpus",
  "cases": [
    {"id": "swiglu-fp32", "testcase": "cases/swiglu-fp32", "tags": ["swiglu"]}
  ]
}
```

**Verify:**

```bash
inferref suite validate suite.json
inferref suite run suite.json --adapter my_engine.adapter.json --runs-dir runs
```

Suite manifest rules, execution order, and run status semantics are in
[InferRef Suite v0.1](spec/InferRef_Suite_v0.1.md).

## 5. Add a comparator plugin

**Goal:** teach `inferref compare` (and the agent/scenario/suite commands that
accept `--comparator`) to validate engine outputs with domain-specific
semantics instead of plain numeric tolerance.

**Files to create:** a Python module exposing a `ComparatorPlugin` and a
`pyproject.toml` entry point in the `inferref.comparators` group. The
entry-point name must equal `comparator.id` and must not shadow
`tensor/numeric/v1` or another built-in comparator.

**Minimal example:**

```toml
[project.entry-points."inferref.comparators"]
"my_vision/v1" = "my_pack.comparators:MyVisionComparator"
```

```python
from inferref.comparators.protocol import ArtifactSet, ComparatorPlugin, ComparatorResult


class MyVisionComparator:
    id = "my_vision/v1"

    def validate_config(self, config: dict | None = None) -> None:
        """Reject invalid configuration before an engine launches."""

    def compare(
        self,
        reference: ArtifactSet,
        actual: ArtifactSet,
        config: dict | None = None,
    ) -> ComparatorResult:
        """Compare named artifacts and return a structured result."""
```

**Verify:**

```bash
inferref comparator list
inferref comparator show my_vision/v1
inferref doctor --verify-plugins
inferref compare repro/case engine-out/ --comparator my_vision/v1 \
    --comparison-config '{"min_iou": 0.9}'
```

The full protocol, built-in `tensor/numeric/v1`, and a worked object-detection
comparator are in
[InferRef 0.9 Semantic Validation](spec/InferRef_0.9_Semantic_Validation.md)
and [examples/comparators/object_detection.py](../examples/comparators/object_detection.py).
