# Workflows

## 1. Validate an existing adapter against one testcase

```powershell
inferref agent context cases/rope --json
inferref agent run cases/rope --adapter examples/engine_sim/rope_numpy.adapter.json --runs-dir runs --json
```

Interpret the envelope:

- `pass` - the adapter agrees with the reference; move on.
- `fail` - read `data.comparison.first_failure`, fix the engine, rerun.
- `error` - read `data.execution` (stderr, exit code, command, cwd) and
  `data.adapter`.

To compare an output directory that already exists, skip the run:

```powershell
inferref agent compare cases/rope engine-out/ --json
```

## 2. Extract a failing region from a trace and isolate it

Record a trace with semantic analysis:

```powershell
inferref trace examples/mini_llama/run_trace.py -o trace/ --semantic-analysis --json
```

Find the region that contains the failing kernel:

```powershell
inferref analyze trace/ --json
inferref inspect trace/ --json
inferref region detect trace/ --dry-run --json
inferref region detect trace/ --json
```

Project the region into a standalone testcase (replace `<region>` with a
detected name, and pass `--contract` when the operation has one):

```powershell
inferref agent extract trace/ --region <region> -o cases/<region> --input-names query,key,cos,sin --output-names q_embed,k_embed --contract rope/rotate-half/v1 --json
```

Isolate the failure against the numpy reference engine:

```powershell
inferref agent run cases/<region> --adapter examples/engine_sim/rope_numpy.adapter.json --runs-dir runs --json
```

If the extracted testcase is not reproducible, re-trace with full capture
(`--capture-tensors full`) and re-extract.

## 3. Run a KV scenario: reference state, then engine state

Validate the committed fixture first:

```powershell
inferref scenario validate tests/fixtures/scenarios/kv-chain --json
```

Run with reference state (default) - each step receives reference state, so a
failure is localised to one kernel:

```powershell
inferref agent run_scenario tests/fixtures/scenarios/kv-chain --adapter <kv-adapter.json> --runs-dir runs --state-mode reference --json
```

Run with engine state and numeric state comparison - engine state feeds the next
step, and a corrupted cache write is reported at the producing step
(`state_status` becomes `state_mismatch` or `state_shape_mismatch` /
`state_dtype_mismatch` and the chain stops):

```powershell
inferref agent run_scenario tests/fixtures/scenarios/kv-chain --adapter <kv-adapter.json> --runs-dir runs --state-mode engine --compare-state --json
```

The adapter must declare capabilities covering every step's derived
requirements (the fixture steps are float32, rank <= 4, with
`multiple_outputs` on the prefill step). Read `data.steps[].state_status` and
`data.steps[].run` to localise the first divergence.

## 4. 2D Step x Layer stateful decode narrowing

For a stateful decode engine with step and layer boundaries, initialize a
scenario-backed Alignment Session v0.2 and use temporal + spatial midpoint
narrowing instead of guessing:

```powershell
inferref align init trace/ adapter.json --dir alignment/ --scenario scenario/ --json
inferref align plan alignment/ --json
inferref align run alignment/ --boundary step:0 --json
inferref align narrow alignment/ --json
```

`align narrow` returns the smallest confirmed failing boundary, temporal/spatial
midpoint probes, and a minimal testcase plan for the isolated step/region.
Record any custom tooling escape hatch with
`inferref align note alignment/ <boundary> missing-observation "<reason>" --json`.

## 5. C++ compiled-engine patch loop (Adapter v0.3 + verify_patch)

Use an Engine Adapter v0.3 with `binary_paths` and an opt-in `build` hook so
binary freshness is fingerprinted automatically:

```powershell
inferref align init trace/ adapter.json --dir alignment/ --json
inferref align run alignment/ --boundary region:1 --json
# edit engine.cpp, then rebuild and re-verify the failing boundary + neighbors
inferref align verify-patch alignment/ --rebuild --json
```

`inferref align verify-patch` delegates to `inferref_verify_patch` and reports
`binary_changed`, an unchanged-binary warning when appropriate, error delta,
first-failure movement, and neighbor regressions. Omit `--rebuild` to check
whether the built binary actually changed; pass `--no-neighbors` for the active
boundary only.

In full-mode compare output, inspect `diagnostic_fingerprints` (for example
`sign_inversion`, `group_boundary_periodic`, `single_slice_localized`) to guide
the fix; they are omitted in `status_only` evaluation responses.

## 6. MLX affine import and MLX frontend trace

MLX affine schemes are `mlx-affine-uint2/v1`, `mlx-affine-uint3/v1`,
`mlx-affine-uint4/v1`, `mlx-affine-uint5/v1`, `mlx-affine-uint6/v1` and
`mlx-affine-uint8/v1` (`w = q * scale + bias`; storage `uint2` packed for
2-bit, `uint4` packed for 4-bit, `uint8` for 3/5/6/8-bit; `per_group` only;
`group_size` 32/64/128 with exact divisibility; float `bias_value_id`;
`scale`/`bias` dtypes float32/float16/bfloat16; scheme-aware code ranges fail
closed for 3/5/6-bit, rejecting `q > 7/31/63`). The twelve built-in contracts
are `linear/mlx-affine-w{2,3,4,5,6,8}a16/v1` and
`linear/mlx-affine-w{2,3,4,5,6,8}a16-bf16/v1`, with capability tokens
`quantization/mlx-affine/v1` and
`quantization/mlx-affine-uint{2,3,4,5,6,8}/v1/per_group`.

Check the MLX backend before tracing:

```powershell
inferref doctor --frontend mlx --json
inferref doctor --device metal --json
```

Import an MLX affine layer offline and write a standalone v0.4 testcase.
Supported bit widths are `{2, 3, 4, 5, 6, 8}`; non-power-of-two widths unpack
a contiguous little-endian LSB-first bit stream in bounded chunks. Pass
explicit `bits`/`group_size` from `config.json` when the packed weight and
scales shapes are ambiguous: ambiguity occurs when two candidate pairs share
the same `bits * group_size` product (0.14.3 adds pairs such as 4-bit/32 vs
2-bit/64 and 3-bit/64 vs 6-bit/32; 4-bit/64 vs 8-bit/32 already existed in
0.14.0), and ambiguous inference fails closed with `QuantizationError`.

```python
from inferref.quantization.importers.mlx import (
    import_mlx_affine_linear_testcase,
    import_mlx_affine_weight,
    read_safetensors,
    unpack_mlx_uint32_weight,
)

result = import_mlx_affine_linear_testcase(
    x,
    "model.safetensors",
    layer_prefix="model.layers.0.self_attn.q_proj",
    bits=4,
    group_size=64,
    x_dtype="float16",
    output_dir="cases/mlx-q_proj",
)
```

The imported testcase carries a stable `mlx-affine-importer[:prefix]` origin
and binds the matching `linear/mlx-affine-*` contract. Imported results and the
saved v0.4 quantization parameters preserve native `float32`/`float16`/
`bfloat16` scale/bias wire dtypes; `read_safetensors` validates offsets for all
standard safetensors dtypes while only requiring supported dtypes on selected
tensors; `unpack_mlx_uint32_weight` unpacks large weights in bounded chunks.
The same functions are lazily exported from `inferref.quantization`, together
with all twelve helpers `mlx_affine_linear_w{2,3,4,5,6,8}a16{,_bf16}` and the
matching `linear_mlx_affine_w{2,3,4,5,6,8}a16{,_bf16}_reference` aliases.

Trace an MLX model at module/region level (no op-level `mlx.core`
interception; synthetic `mlx.<kind>.module` operators; `bfloat16` preserved as
raw uint16; `QuantizedLinear`/`QuantizedEmbedding` auto-attach MLX affine
descriptors for all six bit widths `{2,3,4,5,6,8}` with `uint2`/`uint4` packed
or `uint8` storage; quantized trace `format_version` `1.0`, plain `0.1`):

```python
from inferref.frontend.mlx import compile_mlx_step_trace, trace_mlx_lm_step

package = compile_mlx_step_trace(
    model,
    inputs,
    output_dir="trace-mlx/",
    step_id="step",
    output_name="output",
)
```

Tied embeddings that call `embed_tokens.as_linear(h)` capture the final
projection as a distinct `LMHead`/`QuantizedLinear` leaf and
`<embed_path>.as_linear` region span that reuses the embedding quantization.
Multi-input quantized leaves (for example MoE `QuantizedSwitchLinear(x,
indices)`) and non-2D expert-stack weights fail closed with
`HierarchicalTraceError` instead of dropping inputs; dedicated MoE quantized
ops are deferred to 0.15.

`trace_mlx_lm_step` wraps one `mlx-lm`-compatible prefill or decode step for a
caller-supplied model without importing `mlx_lm`, so it works on Windows
`mlx-cpu` as well as macOS/Linux. `prompt_tokens` must be 2D
`[batch, seq_len]` (array or nested integer sequence); 1D/empty sequences and
non-2D arrays fail closed. The upstream `mlx_lm` package and the
`inferref[mlx-lm]` extra remain macOS/Linux only because upstream imports the
POSIX-only `resource` module.
Use `granularity="region"` for nested container regions or
`granularity="module"` for `WholeModel` plus flat leaf modules only. Feed the
resulting trace into the normal alignment loop:

```powershell
inferref align init trace-mlx/ adapter.json --dir alignment/ --json
inferref align plan alignment/ --json
inferref align run alignment/ --boundary region:1 --json
inferref align narrow alignment/ --json
```

For tolerance decisions, remember InferRef has two MLX reference modes: the
FP32 Mathematical Reference (offline importer, `reference.py`, C++
`quantization.hpp`) for kernel math and bit-exact parity, and the MLX Native
Execution Reference (live frontend trace) for framework behavior and real
checkpoint parity. Compare fused FP16/BF16 dequant + FP32 DPAS kernels with
empirically calibrated ULP-aware tolerances rather than bit-exact equality
against the wrong mode; see the MLX affine contract §12.

## 7. Evaluation MCP alignment and verify loop

The blind evaluation proxy `evaluation_mcp.py` exposes 12 tools: 3 core tools
(`inferref_capabilities`, `inferref_context`, `inferref_run_engine`) plus 9
alignment/verification tools (`inferref_alignment_init`,
`inferref_alignment_plan`, `inferref_alignment_run`,
`inferref_alignment_status`, `inferref_alignment_summary`,
`inferref_alignment_narrow`, `inferref_alignment_note`,
`inferref_alignment_report`, `inferref_verify_patch`). A benchmark opts in with
an `alignment` block:

```json
"alignment": {
  "trace": "trace",
  "adapter": "adapter.json",
  "scenario": "scenario",
  "session_name": "alignment"
}
```

`trace` and `adapter` must be entries of `workspace_template`; `scenario` and
`session_name` are optional. The proxy addresses inputs only through opaque
`eval://alignment/{trace,adapter,scenario,session}` URIs. Single-testcase
benchmarks return `alignment_unavailable` / `required_tool_sequence` for
alignment calls; each `alignment_run` executes one boundary and consumes one
engine run (`limit != 1` returns `invalid_request`), and `verify_patch`
consumes one engine run. Responses are scrubbed of host paths and reference
payloads in full and `status_only` modes.

## Deeper docs

- [0.14 MLX quantization and frontend](../../../docs/spec/InferRef_0.14_MLX_Quantization_and_Frontend.md)
- [0.14 MLX affine and evaluation MCP freeze](../../../docs/spec/InferRef_0.14_MLX_Affine_Contract.md)
- [0.13 quantization and Agent loop](../../../docs/spec/InferRef_0.13_Quantization_and_Agent_Loop.md)
- [0.13 2D alignment and Adapter v0.3](../../../docs/spec/InferRef_0.13_Alignment_2D_Adapter_v0.3.md)
- [0.13 Evaluation v0.3](../../../docs/spec/InferRef_0.13_Evaluation_v0.3.md)
- [Agent Protocol v0.1](../../../docs/spec/InferRef_Agent_Protocol_v0.1.md)
- [Scenario v0.1](../../../docs/spec/InferRef_Scenario_v0.1.md)
- [0.6 Contract Ecosystem](../../../docs/spec/InferRef_0.6_Contract_Ecosystem.md)
- [EXTENDING](../../../docs/EXTENDING.md)
