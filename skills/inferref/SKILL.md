---
name: inferref
description: "Validate and debug inference engines with InferRef 0.14.3: alignment orchestrator sessions (including 2D Step x Layer narrowing), trace inspection, testcase extraction, Engine Adapter v0.3, numerical comparison, diagnostic fingerprints, verify-patch loops, stateful scenarios, quantization contracts (including MLX affine), optional MLX frontend tracing, and suite validation. Use when a coding agent must validate an engine or kernel against InferRef artifacts, align an engine through an alignment session, isolate a failing region from a trace, write or run an engine adapter, interpret an InferRef agent response envelope, or run a prefill/decode scenario."
---

# InferRef Engine Validation

## Standard loop

Alignment-first workflow (0.14):

```text
capabilities -> align init [--scenario] -> align plan -> align run -> align narrow [2D] -> fix -> inferref_verify_patch(rebuild=True)
```

For standalone extraction and scenario chains:

```text
discover -> context -> extract -> run / scenario -> compare [diagnostic fingerprints] -> fix -> rerun
```

## Choose the operation

| Task | Operation | Notes |
| --- | --- | --- |
| Inventory formats, operations, and MCP tools | capabilities | call once before relying on optional features |
| Initialize or resume an alignment session | alignment_init / alignment_status | use `--scenario <dir>` for 2D Step x Layer stateful debugging |
| Inspect alignment candidate frontier | alignment_plan | plans in-scope boundaries in topological order |
| Execute alignment boundary run | alignment_run | executes candidate boundary against explicit adapter |
| Narrow causal divergence subtree | alignment_narrow | temporal + spatial midpoint narrowing for v0.2 sessions |
| Record missing capability or escape-hatch | alignment_note | record `missing-observation` when using custom tools |
| Verify a patch and rebuild binaries | verify_patch | `inferref_verify_patch(rebuild=True)` checks binary freshness, error delta, and neighbor regressions |
| Summarise or validate one trace/testcase | context | read `data.analysis`, `data.regions`, `data.validation` |
| Project one operator or region into a testcase | extract_testcase | pass exactly one of `--op` / `--region` |
| Compare an existing engine output with a testcase | compare_outputs | inspect `diagnostic_fingerprints` in full mode |
| Execute a trusted adapter and compare | run_engine | always creates a fresh run directory |
| Execute a stateful chain of testcases | run_scenario | `reference` state by default; `engine` state opt-in |

## Read the references

| File | When to read |
| --- | --- |
| [references/cli.md](references/cli.md) | need the exact CLI subcommand, flag, or MCP tool name |
| [references/adapter.md](references/adapter.md) | create, edit, or debug an Engine Adapter v0.3 JSON |
| [references/protocol.md](references/protocol.md) | interpret an envelope, diagnostics, fingerprints, the 15-tool MCP surface, or the 12-tool evaluation proxy |
| [references/workflows.md](references/workflows.md) | follow a full workflow with commands |

## Procedure

### 1. Discover capabilities

Run `inferref agent capabilities --json` (or MCP `inferref_capabilities`) and read
the returned formats, operations, and MCP tool names before relying on optional
features. `inferref-mcp` exposes the full 15-tool server; the blind evaluation
proxy `evaluation_mcp.py` exposes 12 tools: the core three
(`inferref_capabilities`, `inferref_context`, `inferref_run_engine`) plus the 9
alignment/verification tools (`inferref_alignment_init`,
`inferref_alignment_plan`, `inferref_alignment_run`,
`inferref_alignment_status`, `inferref_alignment_summary`,
`inferref_alignment_narrow`, `inferref_alignment_note`,
`inferref_alignment_report`, `inferref_verify_patch`). In evaluation sessions,
alignment inputs are addressed by opaque
`eval://alignment/{trace,adapter,scenario,session}` URIs; single-testcase
benchmarks return structured `alignment_unavailable` /
`required_tool_sequence` errors, each `alignment_run` executes one boundary
and consumes one engine run, and `verify_patch` consumes one engine run.

### 2. Alignment-first session

Begin numerical engine debugging by initializing or resuming an alignment session:
- Initialize: `inferref align init <trace> <adapter> --dir <session-dir> --json` (or MCP `inferref_alignment_init`).
- For 2D Step x Layer stateful bugs, pass `--scenario <scenario-dir>` to create Alignment Session v0.2.
- Check status: `inferref align status <session-dir> --json` (or MCP `inferref_alignment_status`).

### 3. Plan alignment frontier

Run `inferref align plan <session-dir> --json` (or MCP `inferref_alignment_plan`).
Inspect the candidate boundaries recommended in topological order along the in-scope frontier.

### 4. Run boundary alignment

Run `inferref align run <session-dir> --boundary <id> --json`
(or MCP `inferref_alignment_run`).
If an external testcase is supplied, pass `--testcase <path>` and explicitly specify `--fixture-kind <kind>`.

### 5. Narrow divergence and diagnose

When a boundary run fails:
- Run `inferref align narrow <session-dir> --boundary <id> --json` (or MCP `inferref_alignment_narrow`) to identify the earliest failing causal descendant; v0.2 sessions also return temporal/spatial midpoint narrowing.
- Inspect diagnostic classification candidates (e.g. implementation, layout, model_artifact, quantization).
- In full-mode compare/MCP output, read `diagnostic_fingerprints` (`pattern_id`, `confidence`, `root_cause_class`, `evidence`) for deterministic hints such as `sign_inversion`, `group_boundary_periodic`, `single_slice_localized`, `tail_padding_only`, `uniform_scale_drift`, and `nan_inf_propagation`. They are omitted in `status_only` mode.

### 6. Patch and verify

After editing the engine, close the loop in one step:
- MCP: `inferref_verify_patch(rebuild=True)` (or `rebuild=False` to check whether the binary fingerprint changed).
- CLI: `inferref align verify-patch <session-dir> --rebuild --json`.
- `--no-neighbors` limits verification to the active failing boundary; `--adapter <path>` overrides the session adapter.
The result reports `binary_changed`, warning on unchanged binary, `previous_status`/`current_status`, error delta, `first_failure_moved`, and neighbor regressions.

### 7. Ad-hoc tooling escape hatch

Whenever custom numerical inspection, ad-hoc scripts, or external debuggers are used outside InferRef, record the missing capability:
- Run `inferref align note <session-dir> <boundary> missing-observation "<reason>" --duration-minutes <minutes> --json` (or MCP `inferref_alignment_note`).
This records the escape-hatch reason and tracks debugging metrics without compromising session integrity.

### 8. Standalone extraction, runs, and scenarios

For standalone workflows or multi-step chains:
- Extract testcase: `inferref agent extract <trace> --op <id> --output <dir> --json` or `--region <name>`.
- Run engine adapter: `inferref agent run <testcase> --adapter <adapter.json> --runs-dir <runs> --json`.
- Compare output: `inferref agent compare <testcase> <engine-output> --first-failure --json`.
- Run scenario: `inferref agent run_scenario <scenario-dir> --adapter <adapter.json> --runs-dir <runs> --json` (validate first: `inferref scenario validate <scenario-dir> --json`).

### 9. Interpret the envelope and iterate

- `ok` means discovery/inspection succeeded; `pass` means validation, extraction, or boundary verification passed; `fail` indicates numerical mismatch; `error` indicates process or protocol failure.
- Iterate fixes and rerun candidate boundaries until all in-scope frontier boundaries reach `verified` state, emitting `session_verified`.

### 10. MLX affine import and MLX frontend

- Check the MLX backend with `inferref doctor --frontend mlx`;
  `inferref doctor --device metal` requires Metal on macOS Apple Silicon.
- Import MLX affine weights offline with
  `inferref.quantization.importers.mlx.import_mlx_affine_linear_testcase`,
  `import_mlx_affine_weight`, or `unpack_mlx_uint32_weight` (also lazily
  exported from `inferref.quantization`). Supported bit widths are
  `{2, 3, 4, 5, 6, 8}` (storage `uint2` packed for 2-bit, `uint4` packed for
  4-bit, `uint8` for 3/5/6/8-bit); non-power-of-two widths unpack a contiguous
  little-endian LSB-first bit stream in bounded chunks. Layout inference spans
  `{2,3,4,5,6,8} × {32,64,128}`; because 0.14.3 adds 2/3/5/6-bit candidates,
  callers omitting both `bits` and `group_size` may now be ambiguous when two
  candidate pairs share the same `bits * group_size` product (0.14.3 adds new
  pairs such as 4-bit/32 vs 2-bit/64 and 3-bit/64 vs 6-bit/32; 4-bit/64 vs
  8-bit/32 already existed in 0.14.0). Pass
  explicit `bits`/`group_size` from `config.json`; ambiguity fails closed with
  `QuantizationError`. Imported results and v0.4 testcases preserve native
  `float32`/`float16`/`bfloat16` scale/bias wire dtypes. The module includes a
  minimal numpy/stdlib `read_safetensors` reader that validates offsets for all
  standard safetensors dtypes while only requiring supported dtypes on selected
  tensors.
- Trace an MLX model with `compile_mlx_step_trace` (module/region-level only,
  no op-level `mlx.core` interception; synthetic `mlx.<kind>.module` operators;
  `granularity="region"` keeps nested region hierarchy, `granularity="module"`
  emits `WholeModel` plus flat leaf modules only; `bfloat16` preserved as raw
  uint16; `QuantizedLinear`/`QuantizedEmbedding` auto-attach MLX affine
  descriptors for all six bit widths `{2,3,4,5,6,8}` and fail closed on
  invalid bit width, group size, mode or missing attributes; quantized trace
  `format_version` `1.0`, plain `0.1`). Tied embeddings calling
  `embed_tokens.as_linear(h)` capture the projection as a distinct
  `LMHead`/`QuantizedLinear` leaf reusing the embedding quantization;
  multi-input or non-2D (MoE expert-stack) quantized leaves fail closed instead
  of dropping inputs.
  `trace_mlx_lm_step` wraps one prefill/decode step for a caller-supplied
  compatible model without importing `mlx_lm`, so it works on Windows
  `mlx-cpu` as well as macOS/Linux; `prompt_tokens` must be 2D
  `[batch, seq_len]`. The upstream `mlx_lm` package and the `inferref[mlx-lm]`
  extra remain macOS/Linux only because upstream imports the POSIX-only
  `resource` module.
- Feed the resulting trace into `inferref align init` like any other trace.
- Choose the reference mode deliberately: use the FP32 Mathematical Reference
  (`importers/mlx.py`, `reference.py`, C++ `quantization.hpp`) for importer/
  kernel math and bit-exact parity, and a live MLX trace for framework behavior
  and real-checkpoint parity; calibrate `atol`/`rtol` empirically for fused
  FP16/BF16 dequant + FP32 DPAS kernels instead of requiring bit-exact equality
  against the wrong mode (see the MLX affine contract §12).

## 0.14.3 contract quick reference

- Quantized KV: `kv-cache/quantized-append/v1`, `attention/sdpa-gqa-quant-kv/v1`.
- Quantization/linear: `linear/affine-int8/v1`, `linear/affine-int8-bias/v1`, `linear/affine-w4a16/v1`, `linear/affine-w4a16-bf16/v1`, `linear/nf4-w4a16/v1`, `linear/nf4-w4a16-bf16/v1`, `linear/lut-q2-w2a16/v1`, `linear/lut-q2-w2a16-bf16/v1`, `linear/mlx-affine-w2a16/v1`, `linear/mlx-affine-w2a16-bf16/v1`, `linear/mlx-affine-w3a16/v1`, `linear/mlx-affine-w3a16-bf16/v1`, `linear/mlx-affine-w4a16/v1`, `linear/mlx-affine-w4a16-bf16/v1`, `linear/mlx-affine-w5a16/v1`, `linear/mlx-affine-w5a16-bf16/v1`, `linear/mlx-affine-w6a16/v1`, `linear/mlx-affine-w6a16-bf16/v1`, `linear/mlx-affine-w8a16/v1`, `linear/mlx-affine-w8a16-bf16/v1`, `linear/mlx-mxfp4-w4a16/v1`, `linear/mlx-mxfp4-w4a16-bf16/v1`, `linear/mlx-mxfp8-w8a16/v1`, `linear/mlx-mxfp8-w8a16-bf16/v1`, `linear/mlx-nvfp4-w4a16/v1`, `linear/mlx-nvfp4-w4a16-bf16/v1`, `linear/w8a8-int32-accum/v1`, `linear/scaled-fp8/v1`, `linear/w8a8-int32-accum-bias/v1`.
- MoE switch-linear: `moe/mlx-switch-linear-affine-w2a16/v1`, `moe/mlx-switch-linear-affine-w2a16-bf16/v1`, `moe/mlx-switch-linear-affine-w3a16/v1`, `moe/mlx-switch-linear-affine-w3a16-bf16/v1`, `moe/mlx-switch-linear-affine-w4a16/v1`, `moe/mlx-switch-linear-affine-w4a16-bf16/v1`, `moe/mlx-switch-linear-affine-w5a16/v1`, `moe/mlx-switch-linear-affine-w5a16-bf16/v1`, `moe/mlx-switch-linear-affine-w6a16/v1`, `moe/mlx-switch-linear-affine-w6a16-bf16/v1`, `moe/mlx-switch-linear-affine-w8a16/v1`, `moe/mlx-switch-linear-affine-w8a16-bf16/v1`, `moe/mlx-switch-linear-mxfp4-w4a16/v1`, `moe/mlx-switch-linear-mxfp4-w4a16-bf16/v1`, `moe/mlx-switch-linear-mxfp8-w8a16/v1`, `moe/mlx-switch-linear-mxfp8-w8a16-bf16/v1`, `moe/mlx-switch-linear-nvfp4-w4a16/v1`, `moe/mlx-switch-linear-nvfp4-w4a16-bf16/v1` (feature `moe/mlx-switch-linear/v1` plus `quantization/mlx-affine/v1` or `quantization/mlx-microscaling/v1`; `switch_linear_mlx_reference` in `inferref.quantization.reference`).
- MLX affine schemes and tokens: `mlx-affine-uint2/v1`, `mlx-affine-uint3/v1`, `mlx-affine-uint4/v1`, `mlx-affine-uint5/v1`, `mlx-affine-uint6/v1`, `mlx-affine-uint8/v1`
  (`w = q * scale + bias`, storage `uint2` packed for 2-bit, `uint4` packed
  for 4-bit, `uint8` for 3/5/6/8-bit, `per_group` only, `group_size`
  32/64/128, exact divisibility, float `bias_value_id`, `scale`/`bias` dtypes
  float32/float16/bfloat16, zero_point/codebook/block_shape absent,
  scheme-aware code ranges fail closed for 3/5/6-bit: reject `q > 7/31/63`);
  capability tokens `quantization/mlx-affine/v1`,
  `quantization/mlx-affine-uint2/v1/per_group`,
  `quantization/mlx-affine-uint3/v1/per_group`,
  `quantization/mlx-affine-uint4/v1/per_group`,
  `quantization/mlx-affine-uint5/v1/per_group`,
  `quantization/mlx-affine-uint6/v1/per_group`,
  `quantization/mlx-affine-uint8/v1/per_group`. Reference helpers:
  `dequantize_mlx_affine`, `mlx_affine_linear_w2a16`,
  `mlx_affine_linear_w2a16_bf16`, `mlx_affine_linear_w3a16`,
  `mlx_affine_linear_w3a16_bf16`, `mlx_affine_linear_w4a16`,
  `mlx_affine_linear_w4a16_bf16`, `mlx_affine_linear_w5a16`,
  `mlx_affine_linear_w5a16_bf16`, `mlx_affine_linear_w6a16`,
  `mlx_affine_linear_w6a16_bf16`, `mlx_affine_linear_w8a16`,
  `mlx_affine_linear_w8a16_bf16`, plus matching aliases
  `linear_mlx_affine_w2a16_reference`,
  `linear_mlx_affine_w2a16_bf16_reference`,
  `linear_mlx_affine_w3a16_reference`,
  `linear_mlx_affine_w3a16_bf16_reference`,
  `linear_mlx_affine_w4a16_reference`,
  `linear_mlx_affine_w4a16_bf16_reference`,
  `linear_mlx_affine_w5a16_reference`,
  `linear_mlx_affine_w5a16_bf16_reference`,
  `linear_mlx_affine_w6a16_reference`,
  `linear_mlx_affine_w6a16_bf16_reference`,
  `linear_mlx_affine_w8a16_reference`,
  `linear_mlx_affine_w8a16_bf16_reference`. Use the FP32
  Mathematical Reference for offline importer/kernel math and bit-exact parity,
  and a live MLX trace for framework behavior; see the MLX affine contract §12
  for tolerance calibration on fused kernels.
- Core ops: `rmsnorm/last-dim/v1`, `swiglu/mlp/v1`, `attention/sdpa-gqa/v1`, `rope/rotate-half/v1`, `kv-cache/append/v1`, `kv-cache/indexed-update/v1`.
- MoE / Gated DeltaNet: `moe/topk-route-combine/v1`, `recurrence/gated-deltanet/v1`; routing uses `topk/index-set/v1` comparator.
- Offline importers: GGUF (`Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, `Q2_K`), AWQ (explicit `pack_order`), GPTQ (explicit `gptq_version`), TorchAO, and MLX affine (`mlx-affine-uint2/v1`, `mlx-affine-uint3/v1`, `mlx-affine-uint4/v1`, `mlx-affine-uint5/v1`, `mlx-affine-uint6/v1`, `mlx-affine-uint8/v1`); read-only and numpy-only. Pass explicit `bits`/`group_size` when MLX affine layout inference is ambiguous.
