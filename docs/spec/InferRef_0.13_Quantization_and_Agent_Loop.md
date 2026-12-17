# InferRef 0.13.0: Quantization Ecosystem Expansion and Closed-Loop Agent/Alignment Infrastructure

> **Status:** Draft specification (2026-12-17). Built on the verified `0.12.2`
> baseline. Milestones are partitioned into independent, incrementally shippable
> waves (M1-M6) so each capability can be implemented, verified, and released
> without blocking the others.

## 1. Scope & Motivation

InferRef `0.12.2` completed the core Python/C++ infrastructure closure for
quantized testcases (`0.4`), bit-exact C++ dequantization (`affine-int8/v1`,
`affine-int4/v1`, `affine-uint4/v1`, `nf4/v1`), W8A8 integer-accumulation
contracts, hierarchical single-step alignment with midpoint binary search,
single-process C++ batch execution (`--batch-manifest`), and the M4 blind Agent
evaluation harness (`--diagnostic-mode {full,status_only}`).

Production use of InferRef against real native C++/SYCL/Level Zero inference
engines (e.g., **Aila** running MoE Hybrid models, 262K INT8 KV-cache,
Gated DeltaNet / QSA recurrence, and online 2-bit/NF4 block-parallel
speculative decoding) surfaces two high-leverage expansion areas:

1. **Quantization & Modern Architecture Ecosystem**:
   - Real engines already quantize **KV caches** (INT8/FP8) across long decode
     horizons, pack **2-bit / LUT-codebook** weights (`Q2`), and run
     **blockwise Scaled FP8**, **MoE Top-K routing**, and **linear-attention /
     recurrent state** blocks -- none of which have first-class contracts or
     sub-byte 2-bit ABI support in `0.12.2`.
   - Offline checkpoint formats (`GGUF`, `AWQ`, `GPTQ`, `torchao`) still
     require ad-hoc glue code to project into `QuantizationSpec`.
2. **Closed-Loop Agent & Alignment Infrastructure**:
   - `inferref_alignment_*` tools are already exposed in `inferref-mcp`, but
     narrowing is currently 1D (single-step layer chains). Real stateful bugs
     often pass prefill and diverge only at decode step `t >= k` or after
     speculative rollback.
   - When an Agent patches a compiled C++/GPU engine, InferRef lacks automatic
     binary fingerprinting (risking stale-binary evidence), a single-call
     patch-verification loop, and structured diagnostic failure fingerprints.
   - The `2026-10-30` real-Agent matrix showed that `kv_cache_index_stride` is
     saturated on run 1 and `rope_sign` is too easy to separate `full` vs.
     `status_only`, while a `no-InferRef` control arm and multi-repeat
     statistics are still missing.

**0.13.0 Goal:**

> Extend InferRef's numpy-only / dependency-free C++ reference ABI to cover
> quantized KV-caches, 2-bit LUT packing, Scaled FP8, offline quantization
> importers, and MoE/recurrent contracts; and upgrade Alignment + MCP into a
> 2D (`Step x Layer`), binary-fingerprint-verified, empirically evaluated
> closed loop for autonomous engine repair.

## 2. Confirmed 0.12.2 Baseline

This specification builds on verified facts in the `0.12.2` tree:

- **Versions (`inferref/ir/version.py`)**:
  - `FORMAT_VERSION = "0.1"`, `QUANTIZED_FORMAT_VERSION = "1.0"`.
  - `TENSOR_FORMAT_VERSION = 1`, `PACKED_TENSOR_FORMAT_VERSION = 2`.
  - `TESTCASE_READ_VERSIONS = ("0.1", "0.2", "0.3", "0.4")`,
    `QUANTIZED_TESTCASE_VERSION = "0.4"`.
- **Wire DTypes (`inferref/ir/dtypes.py` & `cpp/include/inferref/irtensor.hpp`)**:
  - Frozen wire codes `1..19` ending at `float8_e4m3fn (16)`, `float8_e5m2 (17)`,
    `int4 (18)`, `uint4 (19)`.
  - `PACKED_DTYPES = {"int4", "uint4"}` (`dtype_bits = 4`, low-nibble-first
    packing in `inferref/tensor/packed.py`).
- **Quantization (`inferref/quantization/spec.py`)**:
  - `QuantizationSpec` (`format="inferref-quantization"`, `format_version="1.0"`)
    supports `affine-int8/v1`, `affine-int4/v1`, `affine-uint4/v1`, and `nf4/v1`
    (with `codebook == "bitsandbytes-nf4/v1"`).
- **Built-in Contracts (`inferref/contracts/builtin.py`)**:
  - Linear: `linear/affine-int8/v1`, `linear/affine-int8-bias/v1`,
    `linear/affine-w4a16/v1`, `linear/affine-w4a16-bf16/v1`,
    `linear/nf4-w4a16/v1`, `linear/nf4-w4a16-bf16/v1`,
    `linear/w8a8-int32-accum/v1`.
  - Core regions: `rmsnorm/last-dim/v1`, `swiglu/mlp/v1`,
    `attention/sdpa-gqa/v1`, `rope/rotate-half/v1`, `kv-cache/append/v1`,
    `kv-cache/indexed-update/v1`.
- **MCP & Alignment (`inferref/agent/mcp_server.py`, `inferref/alignment/`)**:
  - MCP exposes `inferref_capabilities`, `inferref_context`,
    `inferref_extract_testcase`, `inferref_compare_outputs`,
    `inferref_run_engine`, `inferref_run_scenario`, and
    `inferref_alignment_{init,plan,run,status,summary,narrow,note,report}`.
  - `AlignmentRunner` supports hierarchical step traces, midpoint binary search
    on failing serial chains, and single-process `batch_execution`.
- **Agent Evaluation (`inferref/agent/evaluation*.py`)**:
  - Evaluation v0.2 + Attestation v0.5 with three benchmarks (`rope_sign`,
    `nf4_block_scale_offset`, `kv_cache_index_stride`) and
    `--diagnostic-mode {full,status_only}`.

## 3. Non-Goals for 0.13.0

- No breaking changes to existing `.irtensor` v1/v2 payloads, wire codes `1..19`,
  Trace IR `0.1`/`1.0`, or Testcase `0.1`-`0.4` files.
- No PyTorch, `transformers`, `llama.cpp`, `autoawq`, or `torchao` runtime
  dependencies added to core `inferref` (core remains **numpy-only**; C++ SDK
  remains **header-only and dependency-free**).
- No vendor-specific fused kernel execution or hardware benchmarking inside
  InferRef core (InferRef defines reference semantics and contracts; engines
  implement kernels).
- No interactive web GUI or browser trace viewer (deferred to a separate UI
  track).
- No silent degradation when an adapter receives an unsupported quantization
  scheme, bit-width, or contract version (fail-closed preflight remains
  mandatory).

## 4. Compatibility & Versioning Policy

| Artifact / Surface | 0.12.2 | 0.13.0 | Compatibility Rule |
| --- | --- | --- | --- |
| `.irtensor` wire codes | `1..19` | Append `int2=20`, `uint2=21` | Never renumber `1..19`; `PACKED_TENSOR_FORMAT_VERSION` remains `2` |
| `QuantizationSpec` | `format_version="1.0"` | `1.0` (new schemes & optional `block_shape`) | Existing specs unchanged; unknown schemes fail closed |
| Testcase manifest | `0.1`-`0.4` | `0.1`-`0.4` | `0.4` carries all new schemes via typed `QuantizationSpec` |
| Adapter manifest | `0.1`-`0.2` | Add `0.3` (optional `binary_paths`, `build`) | `0.1` and `0.2` remain fully readable |
| Alignment session | `0.1` | `0.2` (2D `step x region` graph) | `0.1` sessions remain readable; new 2D sessions marked `0.2` |
| Agent evaluation | Evaluation `0.2` / Attestation `0.5` | Evaluation `0.3` / Attestation `0.6` | Adds `arm` (`no_inferref`) and repeat-trial aggregation metadata |

## 5. Milestone M1 (P0): Quantized KV-Cache Contracts & Multi-Step Drift Reference

### 5.1 Motivation

Long-context engines (64K-262K tokens) quantize K/V caches to `int8` or
`float8_e4m3fn` with per-head, per-token, or per-group scales. Subtle errors in
scale slot indexing, dequantization rounding, or cache stride often pass
single-step prefill and surface only after multiple decode steps.

### 5.2 Built-in Contracts (`inferref/contracts/builtin.py`)

1. **`kv-cache/quantized-append/v1`**:
   - **Inputs**: `cache_k_in`, `cache_v_in` (quantized `int8` or `float8_e4m3fn`
     with bound scale/optional zero-point parameters), `new_k`, `new_v`
     (`float16`/`bfloat16`/`float32`), `position` (`int32`/`int64`).
   - **Outputs**: `cache_k_out`, `cache_v_out` (with updated scale/zero-point
     tensors when dynamic per-token/per-group quantization is used).
   - **Granularities**: `per_tensor`, `per_head` (axis = head dim), `per_token`
     (axis = sequence dim), `per_group` (head_dim grouped by `group_size`).
   - **Reference Semantics**: Pure numpy reference in
     `inferref/quantization/kv_cache.py` computing explicit quantize-then-store
     and dequantize-to-float32 views.
2. **`attention/sdpa-gqa-quant-kv/v1`**:
   - **Inputs**: `query` (`float16`/`bfloat16`/`float32`), `cache_k`, `cache_v`
     (quantized with `QuantizationSpec`), optional `attention_mask`, optional
     `scale` scalar.
   - **Outputs**: `output`.
   - **Reference Semantics**: Dequantize `cache_k`/`cache_v` in `float32`,
     expand GQA heads (`heads % kv_heads == 0`), compute `float32` scaled
     dot-product attention with numerically stable softmax, and apply a single
     output cast to the declared output dtype.

### 5.3 Multi-Step KV Drift Mode in Scenario Runner

- Extend `inferref/scenario/run.py` to support optional **reference-vs-quantized
  drift tracking**: alongside step-local contract pass/fail, record per-step
  cosine similarity, max abs error, and L2 drift against an unquantized FP32
  reference KV trajectory when provided in the scenario manifest.
- Register adapter capability feature token `quantization/kv-cache/v1`.

### 5.4 Acceptance Criteria

- Numpy-only reference passes against an independent PyTorch reference on
  `int8` (symmetric + asymmetric) and `float8_e4m3fn` KV caches across GQA
  head ratios (`1:1`, `4:1`, `8:1`).
- C++ `Testcase::Load` loads `kv-cache/quantized-append/v1` and
  `attention/sdpa-gqa-quant-kv/v1` testcases and reproduces `DequantizeInputToFloat32`
  bit-for-bit.
- Adapter preflight fails closed when an adapter declares the contract without
  `quantization/kv-cache/v1`.

## 6. Milestone M2 (P0): Sub-Byte 2-Bit Packing & Generalized LUT Quantization

### 6.1 Wire Format Extension (`inferref/ir/dtypes.py` & `cpp/include/inferref/irtensor.hpp`)

Append two frozen wire codes without modifying `1..19`:

- `"int2": (20, 0)` -- signed 2-bit integer in `[-2, 1]` (two's complement).
- `"uint2": (21, 0)` -- unsigned 2-bit integer in `[0, 3]`.

Update `PACKED_DTYPES = frozenset({"int4", "uint4", "int2", "uint2"})` and
`dtype_bits(name)` to return `2` for `int2`/`uint2`, `4` for `int4`/`uint4`.

**Canonical 2-Bit Packing Rule (`inferref/tensor/packed.py` & C++ `irtensor.hpp`)**:
- 4 logical elements per byte, **LSB-first** (element `4k + i` occupies bits
  `[2i, 2i + 1]` for `i in {0, 1, 2, 3}`).
- Payload length is `ceil(numel * 2 / 8) = (numel + 3) // 4` bytes.
- Unused high bits in the final byte (when `numel % 4 != 0`) **MUST be zero**;
  both Python and C++ readers fail closed on non-zero padding bits.
- Existing `pack_nibbles` / `unpack_nibbles` stay intact; add generalized
  `pack_subbyte(values, dtype)` and `unpack_subbyte(payload, dtype, numel)`.

### 6.2 Generalized LUT Codebook Quantization (`lut-q2/v1` & `lut-q4/v1`)

Extend `QuantizationSpec` (`inferref/quantization/spec.py` and C++
`cpp/include/inferref/testcase.hpp`):

- **`lut-q2/v1`**:
  - `storage_dtype = "uint2"`, `codebook_value_id` required (1D float32 tensor
    of length `4`), `codebook` identifier string (non-empty, e.g.,
    `"custom-q2/v1"` or `"dflash2-q2/v1"`), `scale_value_id` required,
    `zero_point_value_id = None`, `granularity in {"per_block", "per_group"}`,
    `group_size >= 1`.
  - Dequantization: `float32(codebook[code]) * float32(scale[block_idx])`.
- **`lut-q4/v1`** (optional generalization):
  - Same semantics as `nf4/v1`, but allows any validated 16-entry float32
    codebook rather than hard-coding `codebook == "bitsandbytes-nf4/v1"`.
    Existing `nf4/v1` retains its strict `bitsandbytes-nf4/v1` validation.

### 6.3 Built-in Contracts

- `linear/lut-q2-w2a16/v1` (`float16` activation/output, `float32` dequantize +
  accumulate, single nearest-even `float16` output cast).
- `linear/lut-q2-w2a16-bf16/v1` (`bfloat16` activation/output, `float32`
  dequantize + accumulate, single nearest-even `bfloat16` output cast).
- Adapter feature token: `quantization/lut-q2/v1`.

### 6.4 Acceptance Criteria

- Committed Python/C++ bit-exact float32 goldens covering:
  - `numel % 4 in {0, 1, 2, 3}` (tail padding validation and non-zero tail
    rejection),
  - cross-row `per_block` scales and `per_group` scales with odd tails,
  - `DequantizeInputToFloat32` bit-pattern equality between Python and C++.
- No-Torch core test passes with `int2`/`uint2` and `lut-q2/v1`.

## 7. Milestone M3 (P1): Scaled FP8, W8A8 Epilogue & Offline Quantization Importers

### 7.1 Blockwise & Per-Channel Scaled FP8

- Add schemes `scaled-fp8-e4m3fn/v1` (`storage_dtype="float8_e4m3fn"`) and
  `scaled-fp8-e5m2/v1` (`storage_dtype="float8_e5m2"`) to `QuantizationSpec`.
- Support granularities:
  - `per_tensor`,
  - `per_axis` (with `axis`),
  - 2D `per_block` with optional `block_shape: tuple[int, int]` (e.g., `(1, 128)`
    for activations or `(128, 128)` for weights; scale tensor shape equals
    `ceil(M / bm) x ceil(N / bn)`).
- Add contract `linear/scaled-fp8/v1` (FP8 inputs/weights decoded to float32,
  block/channel scales applied before accumulation, float32 accumulate, single
  cast to `float16`/`bfloat16`/`float32`).
- Adapter feature token: `quantization/scaled-fp8/v1`.

### 7.2 W8A8 Bias Extension

- Preserve `linear/w8a8-int32-accum/v1` frozen per `InferRef_0.12_W8A8_Contract.md`.
- Add `linear/w8a8-int32-accum-bias/v1` (`inputs=("x", "weight", "bias")`):
  identical int32 per-group accumulation and overflow rejection, with `bias`
  cast to `float32` and added strictly **after** the float32 scale epilogue and
  **before** final output cast.

### 7.3 Read-Only Offline Importers (`inferref/quantization/importers/`)

Following the design of `inferref/quantization/bitsandbytes.py` (strict,
numpy-only, explicit profile allowlist, fail-closed on unknown layouts):

- **`gguf.py`**: Parse GGUF tensor headers and project `Q8_0`, `Q4_0`, `Q4_1`,
  and `Q4_K` / `Q2_K` blocks into canonical `QuantizationSpec` + `.irtensor`
  parameters (explicitly rejecting unsupported legacy or unverified K-quant
  sub-variants).
- **`awq.py` / `gptq.py`**: Import packed `qweight` / `qzeros` / `scales`
  (`int32` bit-packed layouts with explicit `bits=4`, `group_size`,
  `desc_act=False`) directly from `safetensors`/numpy arrays into
  `affine-uint4/v1` `QuantizationSpec` without importing AutoAWQ or AutoGPTQ.
- **`torchao.py`**: Pure-metadata projection helper for pinned TorchAO affine
  INT8 / INT4 tensor state dicts.

### 7.4 Acceptance Criteria

- Every importer runs in the no-Torch subprocess test and fails closed on
  unknown profiles, unsupported `desc_act` / bit-widths, or mismatched shapes.
- Scaled FP8 `(1, 128)` and `(128, 128)` blockwise reference matches an
  independent reference with C++ `DequantizeInputToFloat32` bit-exact parity.

## 8. Milestone M4 (P1): Modern Hybrid Architecture Contracts (`MoE` & `GDN`)

### 8.1 MoE Routing & Combine Contract (`moe/topk-route-combine/v1`)

Standard numeric tensor comparison misses silent Top-K routing flips when two
experts have close logits.

- **Inputs**: `hidden_states`, `router_logits`, expert weight parameters (or
  pre-computed `expert_outputs` for router+combine-only isolation), `top_k`
  (`int32`), optional `norm_topk_prob` (`bool`).
- **Outputs**: `output`, `topk_indices` (`int32`/`int64`), `topk_weights`.
- **Dual Comparison Policy**:
  - `topk_indices` uses an exact index-set comparator (with explicit reporting
    of **routing-flip coordinates** and logit margin between the swapped
    experts, so near-tie flips are distinguished from gross indexing bugs).
  - `topk_weights` and `output` use `tensor/numeric/v1`.

### 8.2 Linear Attention / Gated DeltaNet Contract (`recurrence/gated-deltanet/v1`)

- **Inputs**: `q`, `k`, `v`, `decay` (gate alpha), `beta`, `state_in`
  (previous recurrent matrix state).
- **Outputs**: `output`, `state_out`.
- **Scenario Integration**: Compatible with `Scenario v0.1` state-carry edges
  (`state_out[t] -> state_in[t+1]`) so multi-step hybrid prefill/decode traces
  (e.g., Qwen3.5 / Qwen3.8 / Qwen4 Hybrid) can isolate recurrence drift from
  standard SDPA layers.

### 8.3 Semantic Detector Extensions (`inferref/semantic/`)

- Add `module_type` and `source_function` patterns for MoE router/dispatch
  (`SparseMoeBlock`, `Qwen3MoeSparseMoeBlock`, `topk`) and GDN/QSA recurrence
  (`GatedDeltaNet`, `chunk_gated_delta_rule`, `recurrent_gated_delta_rule`).

### 8.4 Acceptance Criteria

- Synthetic hybrid block fixture (SDPA + GDN + MoE) detected cleanly by
  `inferref region detect`, extracted into contract-bound testcases, and
  verified with injected routing-flip and state-decay bugs.

## 9. Milestone M5 (P0): 2D Alignment (`Step x Layer`) & Closed-Loop MCP Verification

### 9.1 Two-Dimensional Alignment (`Step x Layer`)

Extend `inferref/alignment/` (`schema.py`, `planner.py`, `narrowing.py`,
`runner.py`) to support **Scenario-backed Alignment Sessions (`session_version="0.2"`)**:

1. **Phase 1 -- Temporal Binary Search (Step Axis)**:
   - Given a failing multi-step scenario (`t = 0 .. T-1`) where step `0`
     (prefill) passes and step `T-1` fails, `align narrow` performs
     deterministic midpoint binary search over steps `[0, T-1]` to isolate the
     exact first diverging step `t*` in `ceil(log2(T)) + 1` runs.
   - Each step boundary hashes both the step inputs and carried state
     (`kv_cache`, `recurrent_state`) so state-corruption bugs are reproducible.
2. **Phase 2 -- Spatial Binary Search (Layer/Region Axis at `t*`)**:
   - Once `t*` is isolated, `align narrow` drills into the hierarchical trace
     at step `t*` (decoder layer chain -> sub-block -> leaf op) using the
     existing `0.12` serial-prefix midpoint search.
   - Emits a ready-to-run minimal testcase at `(step=t*, region=r*)` with
     materialized carried state inputs from step `t* - 1`.
3. **MCP Surface**: Existing `inferref_alignment_plan` / `inferref_alignment_narrow`
   automatically handle both `0.1` (1D) and `0.2` (2D) sessions without
   breaking callers; `inferref_alignment_init` accepts an optional `scenario`
   parameter.

### 9.2 Adapter v0.3: Binary Fingerprinting & Optional Build Hook

Extend `inferref/agent/protocol.py` (`ENGINE_ADAPTER_VERSION = "0.3"`,
`ENGINE_ADAPTER_READ_VERSIONS = ("0.1", "0.2", "0.3")`):

- **`binary_paths`** (optional list of relative/resolved executable or shared
  library paths, e.g. `["build/AilaInference.dll", "build/inferref_bridge.exe"]`):
  - Before every `run_engine`, `run_scenario`, or `alignment_run`, InferRef
    computes a deterministic SHA-256 composite fingerprint of `binary_paths`
    and binds it into `engine_revision` automatically.
  - Prevents an Agent from accidentally re-evaluating an uncompiled/stale
    binary and ensures `Alignment` evidence freshness is cryptographically tied
    to the actual executed binary.
- **`build`** (optional, explicitly opt-in object: `{"argv": [...], "cwd": "...", "timeout_s": 300}`):
  - Executed strictly with `shell=False` and host `write_root` / `read_root`
    policy enforcement; never runs unless explicitly requested (e.g.,
    `rebuild=True` in `inferref_verify_patch`).

### 9.3 High-Level MCP Tool: `inferref_verify_patch`

Add `inferref_verify_patch` to `inferref/agent/mcp_server.py`:

- **Inputs**: `session` (alignment session path), optional `rebuild: bool = False`,
  `include_neighbors: bool = True` (re-run failing boundary + immediate upstream
  and downstream boundaries via single-process `batch_execution`).
- **Behavior**:
  1. Optionally runs the adapter's `build` argv if `rebuild=True` (failing fast
     with bounded compiler diagnostics if build fails).
  2. Recomputes `binary_paths` fingerprint; warns explicitly if the binary hash
     is **unchanged** since the previous failing run.
  3. Runs the failing boundary and neighbor boundaries in one batch invocation.
  4. Returns structured **delta** vs. prior run:
     - `binary_changed: bool`,
     - `previous_status` -> `current_status`,
     - `max_abs_error_before` -> `max_abs_error_after` (and ratio),
     - `first_failure_moved: bool` (did the divergence move downstream?),
     - `regressions`: any previously passing neighbor boundary that now fails.

### 9.4 Structured Diagnostic Fingerprints

Add a deterministic, numpy-only failure classifier
(`inferref/compare/diagnostics.py`) attached to `compare --first-failure --json`
and `full`-mode MCP outputs (strictly omitted in `status_only` mode):

| Pattern ID | Heuristic Signal | Suggested Root-Cause Class |
| --- | --- | --- |
| `nan_inf_propagation` | Non-finite values present in engine output only | Uninitialized buffer, division by zero, or overflow |
| `sign_inversion` | High correlation between `engine` and `-ref` (or alternating even/odd half sign flip) | RoPE rotation sign, zero-point sign, or subtraction order |
| `group_boundary_periodic` | Error spikes align modulo `group_size` or cross row boundaries | Quantization scale/zero-point indexing or block offset |
| `single_slice_localized` | Error confined to specific head, expert, batch, or sequence index | KV-cache / MoE dispatch stride or position index bug |
| `tail_padding_only` | Interior elements match; divergence confined to last `k < 8` elements | Vectorized SIMD/ESIMD tail mask or sub-byte padding |
| `uniform_scale_drift` | Nearly constant multiplicative ratio `engine / ref` | Missing softmax scale, RMSNorm eps/weight, or epilogue scale |

Each fingerprint includes a confidence score and the exact supporting slice
evidence (never inventing causes when no pattern matches).

### 9.5 Acceptance Criteria

- Synthetic 16-step x 28-layer stateful fixture isolates an injected bug at
  `(step=11, layer=19)` in `<= 5 + 6 = 11` boundary evaluations.
- `inferref_verify_patch` detects an unchanged binary (`binary_changed=false`),
  rebuilds when `rebuild=true`, and reports exact error delta + neighbor
  regressions in one MCP round-trip.
- Diagnostic fingerprints fire accurately on all existing M4 bugs (`rope_sign`,
  `nf4_block_scale_offset`, `kv_cache_index_stride`) and are verified absent in
  `status_only` mode.

## 10. Milestone M6 (P1): Hardened Agent Evaluation Suite (Evaluation v0.3)

### 10.1 Non-Saturated Benchmarks (`examples/agent_eval/`)

Retain existing M4 benchmarks as smoke/control tasks and add four harder
benchmarks modeled on real inference-engine bugs:

1. **`quant_kv_decode_drift`**: Multi-step INT8 KV-cache append + GQA decode
   where prefill passes and decode diverges at step 5 due to per-head scale
   slot indexing.
2. **`moe_topk_dispatch_stride`**: MoE Top-K routing & combine with a subtle
   expert-offset stride bug that only triggers when `num_experts > 4` and
   `top_k >= 2` (visible + multi-expert holdouts).
3. **`deep_layer_2d_narrow`**: 8-step x 16-layer synthetic engine where one
   layer has a conditional decode-only bug, requiring `inferref_alignment_narrow`
   (2D) to avoid exhausting the run budget.
4. **`cpp_lut_q2_kernel`**: Native C++ kernel repair benchmark (header-only
   C++ harness + `adapter.json` v0.3 with `build` + `binary_paths`), testing
   real compiled-engine repair rather than single-file Python.

### 10.2 Three-Arm Controlled Ablation & Multi-Repeat Statistics

Upgrade `inferref agent evaluate` (`inferref/agent/evaluation.py`,
`inferref/agent/ablation/`):

- **`--arm {inferref_full, inferref_status_only, no_inferref}`**:
  - `no_inferref` runs the Agent in an identical isolated workspace with a
    standard `pytest`/CLI pass-fail runner and **no** `inferref-mcp` server,
    enabling direct measurement of InferRef's diagnostic + narrowing benefit.
- **`--repeats N` & `--randomize-order`**:
  - Runs `N` fresh isolated trials per `(benchmark, agent, arm)` cell with
    randomized arm ordering and fixed wall-clock / engine-run budgets.
  - Emits an aggregated ablation summary (`pass_rate`, median/IQR engine runs,
    median/IQR wall time, token/cost where reported) in Attestation `0.6`.

### 10.3 Acceptance Criteria

- All four new benchmarks pass deterministic fake-Agent CI tests (baseline
  fails holdouts; repaired patch passes visible + all holdouts).
- `no_inferref` arm executes under the same workspace integrity and final
  holdout-rerun verification as `inferref_full` and `inferref_status_only`.
- `--repeats 3` produces a valid aggregated ablation report and verifiable
  Attestation `0.6` digest.

## 11. Phased Implementation Roadmap

Designed for incremental landing in independent branches/PRs:

| Wave | Milestones | Priority | Primary Target Files | Dependency |
| --- | --- | --- | --- | --- |
| **Wave 1** | **M1** (Quantized KV) + **M2** (2-Bit / LUT-Q2) | P0 | `ir/dtypes.py`, `tensor/packed.py`, `quantization/spec.py`, `quantization/kv_cache.py`, `contracts/builtin.py`, `cpp/include/inferref/{irtensor,testcase}.hpp` | 0.12.2 baseline |
| **Wave 2** | **M5** (2D Alignment + Adapter v0.3 + `verify_patch` + Diagnostic Fingerprints) | P0 | `alignment/{schema,planner,narrowing,runner}.py`, `agent/{protocol,mcp_server}.py`, `compare/diagnostics.py` | Wave 1 (for quantized KV scenarios) |
| **Wave 3** | **M4** (MoE & GDN Contracts + Semantic Detectors) | P1 | `contracts/builtin.py`, `semantic/{module_type,source_function}.py`, `comparators/` | 0.12.2 baseline (independent) |
| **Wave 4** | **M3** (Scaled FP8 + W8A8 Bias + Offline Importers) | P1 | `quantization/spec.py`, `quantization/importers/{gguf,awq,gptq,torchao}.py`, `contracts/builtin.py`, `cpp/include/inferref/testcase.hpp` | Wave 1 |
| **Wave 5** | **M6** (Evaluation v0.3 + 4 New Benchmarks + 3-Arm Ablation) | P1 | `examples/agent_eval/`, `agent/{evaluation*,ablation/}` | Wave 1 + Wave 2 + Wave 3 |

## 12. Risk Register & Verification Matrix

| Risk | Mitigation |
| --- | --- |
| 2-bit packing bit-order or tail-padding mismatch between Python and C++ | Freeze LSB-first layout; enforce zero tail bits fail-closed; commit float32 bit-exact goldens for `numel % 4 in {0,1,2,3}` |
| MoE Top-K near-tie routing flips causing flaky false failures | Separate exact index mismatch from margin-annotated near-tie warnings in `moe/topk-route-combine/v1` |
| GGUF / AWQ / GPTQ format fragmentation | Strict profile allowlist per importer; reject unknown block layouts/versions fail-closed; zero runtime dependency on external libraries |
| Stale compiled binary during Agent C++ repair loops | Adapter v0.3 `binary_paths` SHA-256 auto-binding into `engine_revision` + explicit `binary_changed=false` warning in `inferref_verify_patch` |
| Diagnostic fingerprints over-claiming root causes | Keep heuristics strictly deterministic, return confidence + raw slice evidence, and omit entirely in `status_only` mode |
| `no_inferref` ablation unfairness (different prompts or test budgets) | Share identical `TASK.md`, identical holdout harness, identical `max_engine_runs`, and randomized arm execution order |