# InferRef Agent Workflow

This guide is the procedural layer for a coding agent that has to validate,
debug, or fix an inference engine with InferRef. It assumes a clean checkout
and nothing else: every command below is a real `inferref` command on current
`main`, and every response is the versioned JSON envelope described in the
Agent Protocol.

If you are an inference-engine developer rather than an agent, this document
is still the fastest path from "I have a trace" to "my engine passes".

## 1. When to use this guide

Use InferRef when you need to:

- validate an engine against a reference trace or a standalone testcase;
- extract the smallest reproducible engine boundary from a trace;
- debug a first numerical divergence between a reference and an engine;
- add a corpus case (an operator, region, or contract-bound testcase);
- run a stateful prefill -> decode scenario against your engine.

Do not use it for model training, profiling, or anything that needs the
original framework at runtime. The engine side of the loop is
framework-neutral: it consumes `.irtensor` files and emits `.irtensor` files.

## 2. Install

```bash
uv pip install -e ".[torch,dev,agent]"
```

The `torch` extra is only needed to produce reference traces; reading,
validating, extracting, comparing, and running against an engine do not need
it. The `agent` extra adds the optional MCP transport. For MLX models,
`inferref[mlx]` (Python 3.11 or newer) adds the optional module/region-level
frontend; `inferref[mlx-lm]` (macOS/Linux only) adds the upstream `mlx_lm`
package, while `trace_mlx_lm_step` itself works without importing it.

Prove the installation before doing anything else:

```bash
inferref doctor
```

`doctor` reports the Python runtime, NumPy, PyTorch, MLX, and accelerator state
(`inferref doctor --device cpu` requires a working CPU device). A `pass` here
means the runtime is ready; a `warn` for PyTorch is fine when you only run the
engine-side loop. Use `inferref doctor --frontend mlx` to require a working MLX
frontend, `inferref doctor --frontend all` to require both PyTorch and MLX, and
`inferref doctor --device metal` to require Metal on macOS Apple Silicon.
`frontends.mlx.capabilities` in the JSON report probes `affine_bits`,
`mxfp4`/`mxfp8`/`nvfp4` quantize modes and `nvfp4_global_scale_matmul` safely
(returning complete all-false probe results when MLX or its backend is absent).

For an MLX model, `inferref.frontend.mlx.compile_mlx_step_trace` records a
module/region-level `TracePackage` that feeds `inferref align init` like any
other trace (quantized traces use trace `format_version` `1.0`, plain traces
`0.1`). `granularity="region"` keeps nested region hierarchy; `granularity="module"`
emits `WholeModel` plus flat leaf modules only. It is module/region-level only
(no op-level `mlx.core` tracing), preserves `bfloat16` as a raw uint16 carrier,
and automatically attaches MLX affine descriptors to
`QuantizedLinear`/`QuantizedEmbedding` leaves for all six MLX affine bit widths
(`2/3/4/5/6/8`-bit, storage `uint2` packed for 2-bit, `uint4` packed for 4-bit,
and `uint8` for 3/5/6/8-bit). `QuantizedLinear` also accepts microscaling modes
`mxfp4`, `mxfp8` and `nvfp4` (`mlx-mxfp4/v1`, `mlx-mxfp8/v1`,
`mlx-nvfp4/v1`); `QuantizedEmbedding` remains affine-only. Tied embeddings that
call `embed_tokens.as_linear(h)` capture the projection as a distinct
`LMHead`/`QuantizedLinear` leaf reusing the embedding quantization.
`QuantizedSwitchLinear` leaves (explicit `QuantizedSwitchLinear` class name;
other duck-typed quantized leaves must be rank-2 `QuantizedLinear`, so 3D
duck-typed leaves fail closed) capture 3D `[experts, out_features, in_features]` affine and microscaling
weights with `axis=2`, preserve every dynamic input (`x`, expert `indices`, ...)
with the weight last, and capture an optional nvfp4 `global_scale` attribute as
a scalar `float32` parameter. Microscaling leaves reject non-`None` `biases`,
wrong bits/group sizes or ranks, invalid E8M0/FP8 bytes and non-finite/non-scalar
`global_scale`; unrecognized multi-input or wrong-rank quantized leaves fail
closed. On MLX builds that reject `global_scale` on both
`mx.quantized_matmul` and `mx.dequantize`, tracing an nvfp4 module with a
non-`None` `global_scale` raises a clear `HierarchicalTraceError`; builds that
lack it only in `quantized_matmul` but support `mx.dequantize` remain
capturable and are reported by `frontends.mlx.capabilities`.
`trace_mlx_lm_step` wraps one prefill or decode step for a caller-supplied
compatible model without importing `mlx_lm` (so it works on Windows `mlx-cpu`
too); `prompt_tokens` must be 2D `[batch, seq_len]`. The upstream `mlx_lm`
package and the `inferref[mlx-lm]` extra remain macOS/Linux only because
upstream imports the POSIX-only `resource` module.

MLX affine quantization supports schemes `mlx-affine-uint{2,3,4,5,6,8}/v1`
(`w = q * scale + bias`, `per_group` only, `group_size` `32/64/128` with exact
divisibility, float `bias_value_id`, `scale`/`bias` dtypes
`float32`/`float16`/`bfloat16`, scheme-aware code ranges that fail closed for
3/5/6-bit) and 12 built-in contracts
`linear/mlx-affine-w{2,3,4,5,6,8}a16{,-bf16}/v1` with per-scheme capability
tokens. The offline MLX affine importer
(`import_mlx_affine_weight`/`import_mlx_affine_linear_testcase`) infers and
validates `(bits, group_size)` across `{2,3,4,5,6,8} × {32,64,128}`, unpacks
non-power-of-two 3/5/6-bit weights from an LSB-first little-endian bit stream
in bounded chunks, and preserves native `float32`/`float16`/`bfloat16`
scale/bias wire dtypes. Because inference now spans six bit widths, omitting
both `bits` and `group_size` can be ambiguous when two candidate pairs share
the same `bits * group_size` product (0.14.3 adds pairs such as 4-bit/32 vs
2-bit/64 and 3-bit/64 vs 6-bit/32; 4-bit/64 vs 8-bit/32 already existed in
0.14.0); ambiguous layouts fail closed with `QuantizationError`,
so pass explicit `bits`/`group_size` from `config.json`. `read_safetensors`
validates offsets for all standard safetensors dtypes while only requiring
supported dtypes on selected tensors.

MLX microscaling quantization adds schemes `mlx-mxfp4/v1` (`uint4`,
`group_size=32`, E8M0 `uint8` scales), `mlx-mxfp8/v1` (`float8_e4m3fn`,
`group_size=32`, E8M0 `uint8` scales), and `mlx-nvfp4/v1` (`uint4`,
`group_size=16`, `float8_e4m3fn` scales, optional scalar `float32`
`global_scale_value_id`). All three require `per_group` granularity, exact
divisibility along `axis`, no bias/zero point/codebook/block shape, and fail
closed on E8M0 `0xFF`, FP8 E4M3 NaN (`0x7F`/`0xFF`), non-finite `global_scale`,
invalid group sizes or unknown schemes. `global_scale_value_id` is allowed only
on `mlx-nvfp4/v1`, is emitted only when set, and uses the exact arithmetic
`inv = float32(global_scale / (448 * 6))` then `fp4 * (scale * inv)` (matching
MLX 0.33.0 bit-for-bit). The reference surface adds `FP4_E2M1_TABLE`,
`decode_e8m0_scale` (`0xFF` reject, `e == 0` exact `2**-127`),
`dequantize_mlx_microscaling`, the six
`mlx_{mxfp4,mxfp8,nvfp4}_linear_w{4,8,4}a16{,_bf16}` helpers and matching
`linear_mlx_*_reference` aliases (lazy exports from `inferref.quantization`).
The 6 built-in contracts are `linear/mlx-mxfp4-w4a16/v1`,
`linear/mlx-mxfp4-w4a16-bf16/v1`, `linear/mlx-mxfp8-w8a16/v1`,
`linear/mlx-mxfp8-w8a16-bf16/v1`, `linear/mlx-nvfp4-w4a16/v1`, and
`linear/mlx-nvfp4-w4a16-bf16/v1` with capability `quantization/mlx-microscaling/v1` and
per-scheme tokens `quantization/mlx-mxfp4/v1/per_group`,
`quantization/mlx-mxfp8/v1/per_group`, `quantization/mlx-nvfp4/v1/per_group`.
The offline microscaling importer exposes `import_mlx_microscaling_weight` and
`import_mlx_microscaling_linear_testcase` (lazy exports from
`inferref.quantization` and `inferref.quantization.importers`). Inputs are
raw NumPy `(weight, scales)` arrays or a safetensors file selecting
`<prefix>.weight` and `<prefix>.scales` (no `biases` tensor required);
`mode` is required (`mxfp4`/`mxfp8`/`nvfp4`) and bits/group sizes are fixed
(4/32, 8/32, 4/16). The v0.4 testcase preserves native scale wire dtypes
(`uint8` for mxfp4/mxfp8, `float8_e4m3fn` for nvfp4), writes an optional nvfp4
`global_scale` as a scalar `float32` parameter, allocates distinct value IDs,
and uses the stable origin `mlx-microscaling-importer[:prefix]`. Real MLX
`float8_e4m3fn` scales are stored as `U8` raw bytes in safetensors; selected
`F8_E4M3` safetensors scale entries fail closed per frozen D5.

MoE `QuantizedSwitchLinear` contracts take `x`, integer expert `indices`
(`int32`/`uint32`/`int64`, broadcast-compatible with `x` leading dimensions),
and a quantized 3D `[experts, out_features, in_features]` weight with
`per_group` granularity and `axis=2`. The 18 built-in contracts are the 12
affine `moe/mlx-switch-linear-affine-w2a16/v1`,
`moe/mlx-switch-linear-affine-w2a16-bf16/v1`,
`moe/mlx-switch-linear-affine-w3a16/v1`,
`moe/mlx-switch-linear-affine-w3a16-bf16/v1`,
`moe/mlx-switch-linear-affine-w4a16/v1`,
`moe/mlx-switch-linear-affine-w4a16-bf16/v1`,
`moe/mlx-switch-linear-affine-w5a16/v1`,
`moe/mlx-switch-linear-affine-w5a16-bf16/v1`,
`moe/mlx-switch-linear-affine-w6a16/v1`,
`moe/mlx-switch-linear-affine-w6a16-bf16/v1`,
`moe/mlx-switch-linear-affine-w8a16/v1`, and
`moe/mlx-switch-linear-affine-w8a16-bf16/v1` (features
`moe/mlx-switch-linear/v1` and `quantization/mlx-affine/v1`), plus 6
microscaling `moe/mlx-switch-linear-mxfp4-w4a16/v1`,
`moe/mlx-switch-linear-mxfp4-w4a16-bf16/v1`,
`moe/mlx-switch-linear-mxfp8-w8a16/v1`,
`moe/mlx-switch-linear-mxfp8-w8a16-bf16/v1`,
`moe/mlx-switch-linear-nvfp4-w4a16/v1`, and
`moe/mlx-switch-linear-nvfp4-w4a16-bf16/v1` (features
`moe/mlx-switch-linear/v1` and `quantization/mlx-microscaling/v1`).
`switch_linear_mlx_reference` in `inferref.quantization.reference` dequantizes
only active experts, accumulates in float32 with optional per-expert float32
bias, and rounds once to `float16`/`bfloat16`. Built-in MoE contracts take
inputs `("x", "indices", "weight")` and no bias input; `indices` may be
`int32`/`uint32`/`int64` and broadcast-compatible with `x.shape[:-1]`, and
out-of-range/negative indices fail closed. C++ `quantization.hpp` and
`testcase.hpp` mirror the microscaling ABI bit-for-bit (including `DecodeE8M0`
`e == 0` exact `2**-127`, the 16-entry FP4 table, nvfp4 `global_scale`
arithmetic and parameter validation, and `DequantizeExpertSliceToFloat32` for
sparse MoE expert-slice dequantization).

Known MLX 0.33.0 limitations: `nn.QuantizedLinear.__call__` does not forward a
module `global_scale` attribute to `quantized_matmul` (InferRef still captures
the attribute and emits the descriptor/parameter, while forward parity is
checked against direct `mx.quantized_matmul(..., global_scale=...)` or
`mx.dequantize`); CPU `mx.gather_qmm` rejects `global_scale`, so nvfp4
global-scale MoE parity uses a dequantize + gather/matmul forward path; MLX
0.33.0 has no `nn.QuantizedSwitchLinear`, so only the explicit
`QuantizedSwitchLinear` class name is recognized (via duck typing; duck-typed
modules without that class name remain `QuantizedLinear` and 3D weights fail
closed); `mlx-lm` `QuantizedSwitchLinear(global_scale=True)`
uses per-expert `global_scale` shape `(E,)` and fails closed because
`mlx-nvfp4/v1` requires scalar `()` (while `nn.quantize(..., mode="nvfp4")`
on `mlx-lm` MoE sets `global_scale=None` and is captured); unquantized
`mlx_lm` `SwitchLinear` has no `bits`/`group_size`/`mode` and is not recognized
as a switch-linear leaf; and E8M0 byte 254 (`2**127`) can overflow float32 for
nonzero codes and fails closed in reference dequantization and C++ while MLX
yields `inf` (E8M0 `0xFF` is rejected as NaN everywhere).

## 3. Discover the protocol

```bash
inferref agent capabilities --json
```

The response is the standard envelope:

```json
{
  "protocol": {"format": "inferref-agent-response", "version": "0.1"},
  "operation": "capabilities",
  "status": "ok",
  "data": {
    "inferref_version": "0.15.1",
    "formats": {"trace": "...", "testcase": "...", "suite": "...", "scenario": "...", "tensor": "...", "engine_adapter": "..."},
    "operations": [
      {"name": "context", "mutates": false, "description": "..."},
      {"name": "extract_testcase", "mutates": true, "description": "..."},
      {"name": "compare_outputs", "mutates": false, "description": "..."},
      {"name": "run_engine", "mutates": true, "description": "..."},
      {"name": "run_scenario", "mutates": true, "description": "..."},
      {"name": "alignment_init", "mutates": true, "description": "..."},
      {"name": "alignment_plan", "mutates": false, "description": "..."},
      {"name": "alignment_run", "mutates": true, "description": "..."},
      {"name": "alignment_status", "mutates": false, "description": "..."},
      {"name": "alignment_summary", "mutates": false, "description": "..."},
      {"name": "alignment_narrow", "mutates": false, "description": "..."},
      {"name": "alignment_note", "mutates": true, "description": "..."},
      {"name": "alignment_report", "mutates": true, "description": "..."},
      {"name": "verify_patch", "mutates": true, "description": "..."}
    ],
    "mcp_tools": ["inferref_capabilities", "inferref_context", "inferref_extract_testcase", "inferref_compare_outputs", "inferref_run_engine", "inferref_run_scenario", "inferref_alignment_init", "inferref_alignment_plan", "inferref_alignment_run", "inferref_alignment_status", "inferref_alignment_summary", "inferref_alignment_narrow", "inferref_alignment_note", "inferref_alignment_report", "inferref_verify_patch"]
  },
  "diagnostics": [],
  "next_actions": [{"operation": "context", "reason": "Inspect a trace or testcase before extracting or executing it."}]
}
```

Read `data.operations` to know what is available, `data.mcp_tools` for the
MCP tool names, and `next_actions` for what the protocol recommends next.
Every operation returns this same envelope shape.

### Two facades, one execution model

InferRef exposes two facades over the same core operations:

```text
Human / exploratory:
  inspect analyze region testcase compare suite scenario

Stable automation / agent facade:
  agent context agent extract agent run agent compare agent run_scenario
```

`inferref agent ...` does not define a separate InferRef execution model. It is
the stable, machine-readable protocol facade over the same core operations.
The `inferref adapter scaffold` command sits on the human side: it generates
the adapter or runtime-bridge project that the agent facade then executes.

## 4. Configure MCP (optional)

The MCP transport is a stdio server that exposes the same core operations plus
alignment and verification tools as 15 MCP tools. Start it with explicit
path-policy roots:

```bash
inferref-mcp --read-root <workspace> --write-root <runs>
```

`--read-root` controls which artifacts the tools may read; `--write-root`
controls where testcases and runs may be written. Both are repeatable. Then
add a host-specific stdio entry to your MCP client configuration:

```json
{
  "mcpServers": {
    "inferref": {
      "command": "<path-to-inferref-mcp>",
      "args": [
        "--read-root", "<workspace>",
        "--write-root", "<runs>"
      ]
    }
  }
}
```

The exact paths are host policy: they depend on the user's machine and must
never be committed to a repository. MCP roots are path-policy containment, not
a sandbox; the adapters the tools execute are trusted code.

## 5. Standard agent loop

Alignment-first loop for numerical debugging:

```text
discover -> align init [--scenario] -> align plan -> align run -> align narrow -> fix -> inferref_verify_patch(rebuild=True)
```

For legacy standalone extraction and scenario chains:

```text
discover -> context -> extract -> run / scenario -> compare -> fix -> rerun
```

| Step | CLI | MCP tool |
| --- | --- | --- |
| discover | `inferref agent capabilities --json` | `inferref_capabilities` |
| init alignment | `inferref align init trace/ adapter.json --dir alignment/ --json` | `inferref_alignment_init(trace, adapter, session_dir=...)` |
| init 2D alignment | `inferref align init trace/ adapter.json --dir alignment/ --scenario scenario/ --json` | `inferref_alignment_init(..., scenario=...)` |
| plan | `inferref align plan alignment/ --json` | `inferref_alignment_plan(session=...)` |
| run | `inferref align run alignment/ --boundary region:1 --json` | `inferref_alignment_run(session, adapter, ...)` |
| narrow | `inferref align narrow alignment/ --json` | `inferref_alignment_narrow(session, ...)` |
| verify patch | `inferref align verify-patch alignment/ --rebuild --json` | `inferref_verify_patch(session, rebuild=True)` |
| context | `inferref agent context trace/ --json` | `inferref_context(path)` |
| extract | `inferref agent extract trace/ --region "..." -o repro/ ...` | `inferref_extract_testcase(trace, output, region=..., input_names=[...], output_names=[...], contracts=[...])` |
| run | `inferref agent run repro/ --adapter adapter.json --runs-dir runs --json` | `inferref_run_engine(testcase, adapter, runs_root)` |
| scenario | `inferref agent run_scenario scenarios/kv-chain --adapter adapter.json --runs-dir runs --json` | `inferref_run_scenario(scenario, adapter, runs_root, state_mode="reference", compare_state=false)` |
| compare | `inferref agent compare repro/ engine-out/ --first-failure --json` | `inferref_compare_outputs(testcase, engine_output)` |
| fix + verify | edit engine, then `inferref align verify-patch alignment/ --rebuild --json` | `inferref_verify_patch(session, rebuild=True)` |

Stay inside the loop: `context` before `extract`, `extract` before `run`, and
`compare` (or the comparison inside `run`) before declaring success. The
envelope's `next_actions` tells you the next step when you are unsure.

In full-mode compare/MCP responses, inspect `diagnostic_fingerprints` on a
failing numeric comparison (`pattern_id`, `confidence`, `root_cause_class`,
`evidence`). They are deterministic hints and are omitted from `status_only`
responses. `inferref_verify_patch` reports `binary_changed`, an unchanged-binary
warning, previous/current status, error delta, first-failure movement, and
neighbor regressions; use `rebuild=True` (or `--rebuild`) to run an Adapter v0.3
`build` hook.

The full `inferref-mcp` server exposes 15 tools (core, alignment, and
verification). The blind evaluation proxy `evaluation_mcp.py` now exposes 12
tools: the 3 core tools (`inferref_capabilities`, `inferref_context`,
`inferref_run_engine`) plus the 9 alignment and verification tools
(`inferref_alignment_init`, `inferref_alignment_plan`,
`inferref_alignment_run`, `inferref_alignment_status`,
`inferref_alignment_summary`, `inferref_alignment_narrow`,
`inferref_alignment_note`, `inferref_alignment_report`,
`inferref_verify_patch`). Alignment access uses opaque
`eval://alignment/{trace,adapter,scenario,session}` URIs and an optional
benchmark `alignment` block (`trace`, `adapter`, optional `scenario`, optional
`session_name`); `candidate.required_tools` must contain the core three and may
include any of the 12. Single-testcase benchmarks return clean structured
errors (`alignment_unavailable` / `required_tool_sequence`) for alignment
tools. Each `alignment_run` executes one boundary and consumes one engine run
(`limit != 1` returns `invalid_request`), and `verify_patch` consumes one
engine run. Full and `status_only` responses are scrubbed of host paths and
reference payloads, and the audit state machine validates the 12 tools. For a
benchmark that declares alignment, the evaluation proxy follows the same
`inferref_alignment_init` -> `inferref_alignment_plan` -> `inferref_alignment_run`
-> `inferref_alignment_narrow` -> `inferref_verify_patch` loop as the full MCP
server.

Evaluation v0.3 supports three ablation arms (`inferref_full`,
`inferref_status_only`, `no_inferref`), `--repeats N`, and
`--randomize-order`, with Attestation v0.6 (v0.5 remains readable):

```bash
inferref agent evaluate examples/agent_eval/rope_sign/benchmark.json \
  --agents codex,claude --report-dir .scratch/agent-eval/rope-sign \
  --arm inferref_full,no_inferref --repeats 3 --randomize-order --json
```

## 6. Inspect a trace

```bash
inferref agent context trace/ --json
```

For a trace the response contains:

- `data.analysis` - operator/value totals, operator and module counts,
  semantic coverage (`region`, `semantic`, `source`, `payload`), and the
  detected regions with their node counts;
- `data.regions` - every semantic region record (id, name, node count,
  creation method, engine op mapping);
- `data.validation` - `status`, `errors`, and `warnings` from the Trace IR
  invariants;
- `diagnostics` - one entry per invariant issue;
- `next_actions` - usually `region_detect` (no regions yet), `extract_testcase`
  (regions exist), or `validate` (Trace IR errors must be repaired first).

Read `data.analysis.coverage.payload`: if it is below 1.0, re-trace with full
capture (`--capture-tensors all`) before extracting, or the boundary will lack
runnable payloads.

For a testcase directory the response instead reports `data.artifact:
"testcase"`, `data.reproducible`, `data.validation` (full standalone
validation), and the bound inputs/outputs.

## 7. Extract a testcase

```bash
inferref agent extract trace/ --region "RoPE@layers.0.self_attn" \
  -o repro/rope \
  --input-names cos,sin,query,key \
  --output-names q_embed,k_embed --json
```

Pass exactly one selection: `--region "NAME"` or `--op <operator-id>` (the
operator id is shown by `inferref inspect trace/`). The explicit names are
assigned positionally to the boundary values in trace order, so the order
must match the region boundary shown by `inferref agent context trace/ --json`
or `inferref region list trace/`.

Add `--contract <id>` when the operation has an executable contract:

```bash
inferref agent extract trace/ --region "RoPE@layers.0.self_attn" \
  -o repro/rope \
  --input-names cos,sin,query,key \
  --output-names q_embed,k_embed \
  --contract rope/rotate-half/v1 --json
```

The contract binds the exact role names and shape/dtype invariants, and the
extraction refuses to publish a boundary that violates them. List the
available contracts with `inferref contract list --json`.

A `pass` status means the testcase is independently reproducible: every
boundary value has a payload and no side effects are unobservable. A `fail`
means payloads are missing (re-trace with full capture) or the boundary is
not self-contained. The envelope's `next_actions` says what to do next.

## 8. Run an engine

```bash
inferref agent run repro/rope \
  --adapter examples/engine_sim/rope_numpy.adapter.json \
  --runs-dir runs --json
```

This executes the trusted adapter in a fresh run directory, applies the
capability preflight (dtype, rank, feature, and contract requirements), and
compares the engine output with the reference. Never reuse a run directory:
InferRef always creates a fresh one and records `inferref-run.json` inside it.

Preflight happens before any process is created. If the adapter does not
declare a requirement the testcase needs, the response is `error` with
`capability_status: "unsupported"` and the exact reason:

```json
{"kind": "feature", "required": "alias_effects"}
```

Adapters are the engine author's declaration of what the engine supports.
For the README's ready-to-run mini-Llama example, use
`examples/engine_sim/rope_numpy.alias.adapter.json`, which already declares
`alias_effects` for this NumPy implementation. The minimal adapter used here
deliberately demonstrates incomplete capability declarations.

When the declaration is incomplete, copy the adapter, extend
`capabilities.features` (and adjust `command`/`cwd` for the new location),
then rerun:

```bash
cp examples/engine_sim/rope_numpy.adapter.json rope.adapter.json
```

```json
{
  "capabilities": {
    "features": ["multiple_outputs", "strided_inputs", "alias_effects"]
  },
  "command": ["{python}", "examples/engine_sim/rope_numpy.py", "{testcase}", "--output", "{output}"],
  "cwd": "."
}
```

```bash
inferref agent run repro/rope --adapter rope.adapter.json \
  --runs-dir runs --json
```

When an engine output directory already exists, compare it without executing
anything:

```bash
inferref agent compare repro/rope engine-out/ --json
```

## 9. Run a scenario

A scenario is an ordered chain of testcases with explicit state binding, for
example prefill -> decode -> decode with the KV cache flowing between steps.

Validate the scenario and every referenced testcase first:

```bash
inferref scenario validate scenarios/kv-chain --json
```

Then run it through one trusted adapter:

```bash
inferref agent run_scenario scenarios/kv-chain \
  --adapter kv-copy.adapter.json \
  --runs-dir runs --json
```

`state_mode=reference` (the default) feeds each step the reference state from
the previous step, isolating every kernel from state-continuity bugs. Opt in
to engine state with:

```bash
inferref agent run_scenario scenarios/kv-chain \
  --adapter kv-copy.adapter.json \
  --runs-dir runs --json \
  --state-mode engine --compare-state
```

`--compare-state` additionally compares the engine-produced state against the
reference state after each step, localizing a bad cache write to the step that
produced it. The scenario run report records per-step status, run ids, state
status, and outputs; the equivalent CLI is `inferref scenario run ...`.

## 10. Interpret the envelope

Every response has `status`, `data`, `diagnostics`, and `next_actions`:

| status | meaning | agent action |
| --- | --- | --- |
| `ok` | discovery/inspection succeeded | read `data` and `next_actions` |
| `pass` | validation/extraction/run succeeded | stop or move to the next case |
| `fail` | domain found a mismatch or non-reproducible artifact | fix the first divergence and rerun |
| `error` | adapter/process/protocol failure | inspect `data.execution` (stderr, command, cwd) and the diagnostics code |

`diagnostics` is a list of `{severity, code, message}` entries; on `error` it
carries a stable structured summary, while the execution record details
(`stderr`, `exit_code`, `command`, `cwd`) live in `data.execution`.
`next_actions` is the protocol's recommendation and is safe to follow verbatim.

## 11. Common traps

- `fail` is not a crash; it is the expected result of a numerical mismatch.
  The comparison localizes the first diverging tensor, element, producer, and
  source line.
- Adapters are executable configuration and must be trusted. Only run adapters
  you or the repository owner wrote; never one from an untrusted message.
- Never reuse a run directory; InferRef always creates a fresh one.
- `reproducible: true` in a manifest is not trusted until validation runs.
- MCP roots are path-policy containment, not a sandbox.
- Use environment variables for secrets; expanded argv is recorded in the run
  record.

## 12. Worked end-to-end example

This is the complete loop shipped with the repository, verified on `main`.

```bash
# 1. Produce a reference trace of the mini-Llama block
python examples/mini_llama/run_trace.py --output trace/

# 2. Discover the semantic regions
inferref region detect trace/

# 3. Inspect what the trace knows (analysis, regions, validation)
inferref agent context trace/ --json

# 4. Extract the RoPE region as a standalone testcase (contract-bound)
inferref agent extract trace/ --region "RoPE@layers.0.self_attn" \
  -o repro/rope \
  --input-names cos,sin,query,key \
  --output-names q_embed,k_embed \
  --contract rope/rotate-half/v1 --json

# 5. Quickest pass: run the numpy engine directly, then compare
python examples/engine_sim/rope_numpy.py repro/rope --output engine-out/
inferref agent compare repro/rope engine-out/ --json

# 6. Or run through the trusted adapter (with capability preflight)
inferref agent run repro/rope \
  --adapter examples/engine_sim/rope_numpy.adapter.json \
  --runs-dir runs --json

# 7. Inject a realistic bug and let the comparator localize it
python examples/engine_sim/rope_numpy.py repro/rope \
  --output engine-bad/ --inject-bug
inferref agent compare repro/rope engine-bad/ --json
```

Step 4 returns `pass` with `reproducible: true`. Step 5 returns `pass`. Step 6
may return `error` with `capability_status: "unsupported"` and
`{"kind": "feature", "required": "alias_effects"}` because the mini-Llama RoPE
region records aliasing operators; follow section 8 to extend the copied
adapter's capabilities and rerun. Step 7 returns `fail` and reports the first
mismatching element of `q_embed` with its producer operator, module path, and
source line - that is the divergence to fix, not the whole output.

To exercise the stateful path with the repository fixture:

```bash
inferref scenario validate tests/fixtures/scenarios/kv-chain --json
```

Then run it with an adapter whose engine implements KV append (the scenario
steps bind `cache`/`update` to `cache_out` and `logits`):

```bash
inferref agent run_scenario tests/fixtures/scenarios/kv-chain \
  --adapter kv-copy.adapter.json --runs-dir runs --json
```

## 13. Where to go deeper

- [Agent Protocol v0.1](spec/InferRef_Agent_Protocol_v0.1.md) - envelope,
  status, diagnostics, next_actions;
- [Engine Adapter v0.3](spec/InferRef_0.13_Alignment_2D_Adapter_v0.3.md) -
  adapter JSON v0.3 (`binary_paths`, `build`), placeholders, capability
  preflight, and 2D alignment;
- [Evaluation v0.3](spec/InferRef_0.13_Evaluation_v0.3.md) - three arms,
  repeats, and Attestation v0.6;
- [0.15 MLX microscaling and MoE](spec/InferRef_0.15_MLX_Microscaling_and_MoE.md) -
  microscaling schemes/contracts/importer/frontend and MoE
  `QuantizedSwitchLinear`;
- [0.15 contract freeze](spec/InferRef_0.15_MLX_Microscaling_and_MoE_Contract.md) -
  frozen decisions D1-D7 and 57-contract surface;
- [0.14 MLX quantization and frontend](spec/InferRef_0.14_MLX_Quantization_and_Frontend.md) -
  MLX affine schemes/contracts, offline importer, optional MLX frontend, and
  evaluation MCP parity;
- [0.13 quantization and Agent loop](spec/InferRef_0.13_Quantization_and_Agent_Loop.md) -
  contracts, importers, diagnostic fingerprints, and benchmarks;
- [Scenario v0.1](spec/InferRef_Scenario_v0.1.md) - state binding and replay
  modes;
- [Contract Schema v0.1](spec/InferRef_Contract_Schema_v0.1.md) - executable
  contracts and role binding;
- [EXTENDING](EXTENDING.md) - adding detectors, contracts, adapters, and
  corpus cases.
