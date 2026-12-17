# InferRef 0.13.0 execution plan (PM)

- Status: approved 2026-12-17; Wave 1 + Wave 2 are the 0.13.0 release gate
- Source scope: [InferRef_0.13_Quantization_and_Agent_Loop.md](InferRef_0.13_Quantization_and_Agent_Loop.md)
- Wave 1 freezes: [KV cache](InferRef_0.13_KV_Cache_Contract.md) and
  [sub-byte/LUT](InferRef_0.13_Subbyte_LUT_Contract.md)
- Baseline: verified `0.12.2` (commit `44d7667`; PyPI and GitHub Release published)
- Release policy: 0.13.0 gate is **Wave 1 + Wave 2 (P0)**.
  Waves 3–5 (P1) may land in 0.13.0 when green; otherwise they ship in
  0.13.x without blocking the P0 gate.

This plan does not authorize a release, tag, or PyPI upload. Each wave is
implemented, reviewed, and verified independently.

## 1. Scope lock and decisions

| Milestone | Priority | Wave | Release rule (proposed) |
| --- | --- | --- | --- |
| M1 Quantized KV-cache contracts and drift | P0 | 1 | 0.13.0 gate |
| M2 2-bit packing and LUT quantization | P0 | 1 | 0.13.0 gate |
| M5 2D Alignment, adapter v0.3, verify_patch, diagnostics | P0 | 2 | 0.13.0 gate |
| M4 MoE and Gated DeltaNet contracts | P1 | 3 | 0.13.0 if ready, else 0.13.x |
| M3 Scaled FP8, W8A8 bias, offline importers | P1 | 4 | 0.13.0 if ready, else 0.13.x |
| M6 Evaluation v0.3 and hard benchmarks | P1 | 5 | 0.13.0 if ready, else 0.13.x |

### 1.1 Decisions that must be frozen before code

The source SPEC leaves several wire/arithmetic details open. Code must not
guess them. Each decision is recorded in a short freeze document and reviewed
before the owning work package starts.

| ID | Decision | PM proposed default | Blocks |
| --- | --- | --- | --- |
| D1 | 0.13.0 release gate | **Confirmed 2026-12-17:** Wave 1 + Wave 2 are the gate; Waves 3–5 land when ready | all waves |
| D2 | M1 `float8_e4m3fn` KV dependency | **Confirmed 2026-12-17:** pull the minimal `scaled-fp8-e4m3fn/v1` `per_tensor`/`per_axis`/`per_group` descriptor into Wave 1 for M1; M3 owns `float8_e5m2`, 2D `per_block`/`block_shape`, `linear/scaled-fp8/v1`, feature token and importers | W1a, W4a |
| D3 | KV granularity and axis mapping | Map `per_head`, `per_token`, `per_group` to explicit axis/scale shapes in `InferRef_0.13_KV_Cache_Contract.md`; freeze dynamic scale/zero-point update and output-parameter rules there. Do not infer axes from prose | W1a |
| D4 | `lut-q4/v1` scope | `lut-q2/v1` is required for Wave 1; `lut-q4/v1` is a stretch item in W1b and may be deferred without blocking M2 | W1b |
| D5 | LUT block indexing and codebook identity | Flattened row-major blocks for `per_block`/`per_group` (same convention as NF4), codebook length fixed by scheme (4 for Q2, 16 for Q4), non-empty identity string; record exact shape formula in the freeze document | W1a, W1b, W1c |
| D6 | MoE/GDN semantics | **Confirmed 2026-12-17:** frozen in [InferRef_0.13_MoE_GDN_Contract.md](InferRef_0.13_MoE_GDN_Contract.md) | W3a |
| D7 | 2D alignment and adapter v0.3 | **Confirmed 2026-12-17:** frozen in [InferRef_0.13_Alignment_2D_Adapter_v0.3.md](InferRef_0.13_Alignment_2D_Adapter_v0.3.md) | W2a–W2c |
| D8 | Evaluation v0.3 and attestation 0.6 | **Confirmed 2026-12-17:** frozen in [InferRef_0.13_Evaluation_v0.3.md](InferRef_0.13_Evaluation_v0.3.md) | W5a |

### 1.2 Compatibility constraints

- No renumbering of `.irtensor` wire codes `1..19`; append `int2=20`,
  `uint2=21`. Keep `PACKED_TENSOR_FORMAT_VERSION = 2`.
- Existing `.irtensor` v1/v2, Trace IR `0.1`/`1.0`, testcase `0.1`–`0.4`,
  adapter `0.1`/`0.2`, alignment `0.1`, evaluation `0.2` and attestation `0.5`
  remain readable.
- Core `inferref` stays numpy-only; C++ SDK stays header-only and
  dependency-free. No torch/transformers/GGUF/AWQ/GPTQ/torchao runtime
  dependencies.
- Fail closed on unknown quantization schemes, unsupported block layouts,
  unknown adapter versions, malformed binary paths, unknown comparator IDs and
  malformed alignment/evaluation records.

## 2. Work packages and file ownership

One writer per worktree. A work package must not edit files owned by another
package. Shared-file hotspots (`contracts/builtin.py`,
`quantization/spec.py`, `quantization/artifacts.py`, `alignment/runner.py`,
`agent/mcp_server.py`, `agent/evaluation_host.py`) are merged in the order
listed in §3; later branches are based on the merged predecessor, not on an
unmerged sibling.

### W0 — Planning and contract freezes (Wave 0, P0)

Owner: PM/docs. Branch `docs/0.13-plan`.

Deliverables:

1. This execution plan and `docs/index.md` link.
2. Wave 1 freezes (approved 2026-12-17):
   - [InferRef_0.13_KV_Cache_Contract.md](InferRef_0.13_KV_Cache_Contract.md) (D3 and M1 arithmetic)
   - [InferRef_0.13_Subbyte_LUT_Contract.md](InferRef_0.13_Subbyte_LUT_Contract.md) (D4/D5 and M2 wire layout)
3. Later wave freezes before their owning package starts:
   - [InferRef_0.13_Alignment_2D_Adapter_v0.3.md](InferRef_0.13_Alignment_2D_Adapter_v0.3.md)
   - [InferRef_0.13_MoE_GDN_Contract.md](InferRef_0.13_MoE_GDN_Contract.md)
   - [InferRef_0.13_Scaled_FP8_Importers.md](InferRef_0.13_Scaled_FP8_Importers.md)
   - [InferRef_0.13_Evaluation_v0.3.md](InferRef_0.13_Evaluation_v0.3.md)

Acceptance gate:

- D1–D8 are recorded as approved or explicitly changed by the maintainer.
- Every arithmetic formula, role list and wire shape needed by the first
  implementation branch is present in a freeze document.
- No runtime code is changed in W0.

### W1a — Python quantized KV cache and drift tracking (Wave 1, P0)

Owner: Python core developer. Branch `feat/0.13-m1-kv`. Depends on W0.

Exclusive files:

- `inferref/quantization/kv_cache.py` (new)
- `inferref/quantization/spec.py` (minimal `scaled-fp8-e4m3fn/v1` descriptor)
- `inferref/quantization/__init__.py`
- `inferref/quantization/reference.py` (shared quantize/dequantize helpers
  only if needed)
- `inferref/quantization/artifacts.py` (feature token registration)
- `inferref/contracts/builtin.py` (M1 contracts only)
- `inferref/testcase/validate.py` (optional input extras passed to contract
  validators; approved review fix)
- `inferref/scenario/run.py`
- `inferref/scenario/schema.py` (optional drift-tracking manifest fields)
- `tests/core/test_quantization_kv_cache.py` (new)
- `tests/core/test_contracts.py` (M1 cases only)
- `tests/core/test_contract_registry.py` (approved deviation: hard-coded
  built-in contract ID expectations only)
- `tests/core/test_scenario_run.py`
- `tests/core/test_scenario_manifest.py`
- `tests/core/test_quantization_artifacts.py`

Deliverables:

1. `kv-cache/quantized-append/v1` and
   `attention/sdpa-gqa-quant-kv/v1` validators and contract descriptors.
2. Pure numpy reference in `inferref/quantization/kv_cache.py`:
   explicit quantize-then-store and dequantize-to-float32 views; GQA head
   expansion; numerically stable float32 softmax; single output cast; exact
   granularity/axis/shape rules from D3.
3. Scenario reference-vs-quantized drift tracking: optional manifest input,
   per-step cosine similarity, max absolute error and L2 drift, without
   breaking existing Scenario v0.1 behavior or changing its default output.
4. Adapter feature `quantization/kv-cache/v1` registered, derived from
   contract requirements and enforced by preflight before engine launch.
5. Tests for INT8 symmetric/asymmetric and `float8_e4m3fn`, GQA ratios `1:1`,
   `4:1`, `8:1`, malformed axes/scales, and no-Torch core execution.

Acceptance gate:

- Numpy reference agrees with an independent oracle on the frozen cases
  (torch-based oracle may live in a frontend test only when torch is installed;
  the core test uses committed expected values).
- C++ handoff fixtures for `kv-cache/quantized-append/v1` and
  `attention/sdpa-gqa-quant-kv/v1` are generated and validated by W1c (the
  C++ owner), using the frozen Python reference cases.
- Missing `quantization/kv-cache/v1` capability returns `unsupported` without
  launching the adapter.
- Full `tests/core` passes in a no-Torch environment.

### W1b — Python 2-bit packing and LUT-Q2/Q4 (Wave 1, P0)

Owner: same Python core developer as W1a. Branch `feat/0.13-m2-lut`. Depends on
W1a merged (shared `quantization` and `contracts` files).

Exclusive files:

- `inferref/ir/dtypes.py`
- `inferref/ir/validate.py` (approved deviation: generalized packed tail
  validation)
- `inferref/tensor/packed.py`
- `inferref/tensor/dtype_numpy.py` (approved deviation: int2/uint2 carrier
  mappings)
- `inferref/tensor/__init__.py` (export generalized sub-byte helpers)
- `inferref/tensor/codec.py` (only if packed payload dispatch needs changes)
- `inferref/quantization/spec.py`
- `inferref/quantization/reference.py`
- `inferref/quantization/lut.py` (new, optional codebook helper module)
- `inferref/quantization/__init__.py`
- `inferref/quantization/artifacts.py`
- `inferref/contracts/builtin.py` (M2 contracts only)
- `tests/core/test_packed_tensor.py`
- `tests/core/test_quantization.py`
- `tests/core/test_contracts.py` (M2 cases only)
- `tests/core/test_contract_registry.py` (approved deviation: hard-coded
  built-in contract ID expectations only)
- `tests/core/test_irtensor_codec.py` (approved deviation: packed sample and
  stable dtype-code expectations only)
- `tests/core/test_quantization_artifacts.py`
- `tests/core/test_quantization_lut.py` (new)

Deliverables:

1. Frozen wire codes `int2=20`, `uint2=21`; `PACKED_DTYPES` includes all four
   packed names; `dtype_bits` returns 2 for 2-bit and 4 for 4-bit; payload
   length `(numel + 3) // 4` for 2-bit.
2. `pack_subbyte(values, dtype)` and `unpack_subbyte(payload, dtype, numel)`
   with LSB-first 4-elements-per-byte packing, carrier dtype validation and
   zero tail-bit enforcement. Existing `pack_nibbles`/`unpack_nibbles` remain
   restricted to INT4/UINT4 and unchanged in behavior.
3. `lut-q2/v1` (required) and `lut-q4/v1` (stretch per D4) descriptor
   validation, codebook identity/length, flattened block indexing per D5, and
   float32 dequantization.
4. Contracts `linear/lut-q2-w2a16/v1` and
   `linear/lut-q2-w2a16-bf16/v1`; feature `quantization/lut-q2/v1`.
5. Tests covering `numel % 4 in {0,1,2,3}`, non-zero tail rejection, odd
   per-group tails, cross-row per-block scales, malformed codebooks and
   no-Torch import paths.

Acceptance gate:

- Python goldens for INT2/UINT2 and LUT-Q2/Q4 are deterministic.
- All existing INT4/UINT4/NF4 tests remain green.
- C++ handoff fixtures are generated and validated by W1c using the committed
  Python reference cases.

### W1c — C++ Wave 1 wire, packing and quantization ABI (Wave 1, P0)

Owner: C++ developer. Branch `feat/0.13-cpp-quant`. Depends on W0 freezes;
final goldens depend on W1a/W1b merged interfaces.

Exclusive files:

- `cpp/include/inferref/irtensor.hpp`
- `cpp/include/inferref/quantization.hpp`
- `cpp/include/inferref/testcase.hpp` (only where quantization/load rules
  require changes)
- `cpp/examples/quantization_selftest/main.cpp`
- `cpp/examples/testcase_selftest/main.cpp`
- `cpp/CMakeLists.txt` (only for new test targets)
- `scripts/generate_cpp_golden.py`
- `tests/fixtures/cpp_quantization_goldens/`
- `tests/core/test_cpp_quantization_goldens.py`

Deliverables:

1. `DataType` enum/codes and `IsPacked`/`DataTypeBits`/`PayloadSize` updates
   for `int2`/`uint2`; 2-bit LSB-first decoding and zero tail-bit rejection;
   existing 4-bit behavior preserved.
2. Quantization descriptor parsing/dequantization for `lut-q2/v1` (and
   `lut-q4/v1` if W1b includes it), including arbitrary codebook validation and
   fail-closed unknown schemes.
3. `Testcase::Load` and `DequantizeInputToFloat32` parity for M1 quantized KV
   testcases and M2 LUT testcases, with float32 bit-pattern equality.
4. Deterministic goldens for `numel % 4` tails, cross-row scales, odd group
   tails and KV fixtures; C++ self-test and `ctest` pass.
5. No Python/numpy dependency in C++ headers or self-tests.

Acceptance gate:

- `ctest` passes on Windows MSVC.
- Python goldens match C++ bit-for-bit.
- Negative tests reject nonzero tail bits, unknown schemes, wrong codebook
  lengths and malformed KV descriptors.
- Linux C++ is reported only after an actual Linux/WSL or CircleCI run.

### W2a — 2D Alignment Session v0.2 (Wave 2, P0)

Owner: alignment developer. Branch `feat/0.13-m5-2d-align`. Depends on W1a
merged and D7 freeze.

Exclusive files:

- `inferref/alignment/schema.py`
- `inferref/alignment/store.py`
- `inferref/alignment/planner.py`
- `inferref/alignment/narrowing.py`
- `inferref/alignment/boundaries.py` (only if step boundaries require it)
- `inferref/alignment/two_d.py` (new 2D narrowing helper)
- `inferref/alignment/runner.py` (scenario-backed execution only)
- `inferref/alignment/__init__.py` (exports)
- `inferref/agent/service.py` (`alignment_init`/`alignment_plan`/
  `alignment_narrow` additions only)
- `inferref/agent/mcp_server.py` (`inferref_alignment_init` optional
  `scenario` parameter only)
- `inferref/cli/align.py` (`--scenario` and v0.2 options)
- `tests/core/test_alignment_schema.py` (new or existing schema coverage)
- `tests/core/test_alignment_2d.py` (new)
- `tests/core/test_alignment_planner.py`
- `tests/core/test_alignment_binary_search.py`

Deliverables:

1. Alignment session v0.2 records with `session_version="0.2"`; v0.1 sessions
   remain readable and unchanged.
2. Scenario-backed initialization (`--scenario`/`scenario` parameter) and step
   boundary graph; each step boundary hashes step inputs and carried state
   (`kv_cache`, recurrent state) per D7.
3. Phase 1 temporal midpoint binary search over `[0, T-1]`, deterministic
   rounding/tie-break, followed by Phase 2 existing spatial narrowing at `t*`.
4. Minimal testcase emission at `(step=t*, region=r*)` with materialized carried
   state from `t* - 1`.
5. MCP `inferref_alignment_init/plan/narrow` handle both 0.1 and 0.2 without
   breaking existing callers.

Acceptance gate:

- Synthetic 16-step x 28-layer stateful fixture isolates an injected bug at
  `(step=11, layer=19)` in at most `5 + 6 = 11` boundary evaluations.
- Existing 0.1 alignment tests remain green.
- Corrupted/missing carried state fails closed with a structured error.

### W2b — Adapter v0.3 binary fingerprint and build hook (Wave 2, P0)

Owner: Agent/alignment developer. Branch `feat/0.13-m5-adapter03`. Depends on
W2a merged and D7 freeze.

Exclusive files:

- `inferref/agent/protocol.py`
- `inferref/agent/executor.py`
- `inferref/agent/build.py` (new build helper)
- `inferref/agent/path_policy.py` (only if build path policy needs extension)
- `inferref/alignment/hashing.py`
- `inferref/alignment/runner.py` (`resolve_engine_identity` and fingerprint
  binding only)
- `tests/core/test_adapter_capabilities.py`
- `tests/core/test_adapter_v03.py` (new)
- `tests/core/test_executor_batch.py`
- `tests/core/test_alignment_runner.py`

Deliverables:

1. `ENGINE_ADAPTER_VERSION = "0.3"` and read versions `0.1`, `0.2`, `0.3`;
   existing 0.1/0.2 adapters load unchanged.
2. Optional `binary_paths` list: deterministic composite SHA-256 of resolved
   regular files, bound into `engine_revision` before `run_engine`,
   `run_scenario` and `alignment_run`; missing/escaping paths fail closed.
3. Optional `build` object (`argv`, `cwd`, `timeout_s`): opt-in only, executed
   with `shell=False`, bounded timeout, host read/write policy enforcement;
   never runs unless `rebuild=True` or an explicit build request is made.
4. Tests for unchanged binary, changed binary, missing path, symlink/escape
   rejection, build failure diagnostics and legacy adapter behavior.

Acceptance gate:

- A rebuilt binary changes the automatic engine revision; an unchanged binary
  keeps it stable.
- Build failure does not launch the engine and returns bounded diagnostics.
- Existing adapter/scaffold/bridge tests pass.

### W2c — `inferref_verify_patch` MCP tool (Wave 2, P0)

Owner: Agent/alignment developer. Branch `feat/0.13-m5-verify-patch`. Depends
on W2b merged.

Exclusive files:

- `inferref/agent/mcp_server.py`
- `inferref/agent/service.py` (`verify_patch` service only)
- `inferref/alignment/runner.py` (neighbor/batch helper only)
- `inferref/alignment/verify.py` (new, optional helper)
- `tests/agent/test_mcp_verify_patch.py` (new)
- `tests/core/test_alignment_runner_batch.py`

Deliverables:

1. MCP tool `inferref_verify_patch` with `session`, `rebuild=False`,
   `include_neighbors=True`.
2. Optional build execution via adapter v0.3; explicit warning if binary
   fingerprint is unchanged since the previous failing run.
3. One batch invocation for the failing boundary plus immediate upstream and
   downstream neighbors when `include_neighbors=True`.
4. Structured delta: `binary_changed`, `previous_status` -> `current_status`,
   `max_abs_error_before` -> `max_abs_error_after` and ratio,
   `first_failure_moved`, and `regressions` for previously passing neighbors.
5. Path policy enforcement for session and build paths.

Acceptance gate:

- Fake adapter proves one process launch for the neighbor batch.
- Unchanged binary reports `binary_changed=false`; `rebuild=true` rebuilds and
  updates the fingerprint.
- A previously passing neighbor that fails is listed in `regressions`.

### W2d — Structured diagnostic fingerprints (Wave 2, P0)

Owner: compare/Agent developer. Branch `feat/0.13-m5-diagnostics`. Compare
changes may start after W2a; MCP attachment lands after W2c.

Exclusive files:

- `inferref/compare/diagnostics.py` (new)
- `inferref/compare/compare.py` (diagnostic attachment)
- `inferref/compare/report.py` (text rendering only if required)
- `inferref/agent/service.py` (full-mode attachment only)
- `inferref/agent/mcp_server.py` (full-mode attachment only)
- `tests/core/test_compare_diagnostics.py` (new)
- `tests/agent/test_repair_evaluation.py` (status_only absence only)
- `tests/core/test_compare.py`

Deliverables:

1. Deterministic numpy-only classifier with the six patterns from SPEC §9.4:
   `nan_inf_propagation`, `sign_inversion`, `group_boundary_periodic`,
   `single_slice_localized`, `tail_padding_only`, `uniform_scale_drift`.
2. Confidence score and exact supporting slice evidence; no cause invented
   when no pattern matches.
3. Attach fingerprints to `compare --first-failure --json` and `full`-mode MCP
   outputs; strictly omit in `status_only` mode.
4. Tests that fire on the existing M4 bugs (`rope_sign`,
   `nf4_block_scale_offset`, `kv_cache_index_stride`) and verify absence in
   `status_only`.

Acceptance gate:

- All six patterns have positive and negative fixtures.
- `status_only` response contains no fingerprint fields or coordinates.
- Full core/agent tests remain green.

### W3a — MoE and Gated DeltaNet contracts (Wave 3, P1)

Owner: contracts developer. Branch `feat/0.13-m4-moe-gdn`. Depends on W0 D6
freeze and W1a/W1b merged (shared `contracts/builtin.py`).

Exclusive files:

- `inferref/contracts/builtin.py` (M4 contracts only)
- `inferref/comparators/moe.py` (new)
- `inferref/comparators/registry.py` (register built-in comparator)
- `inferref/compare/compare.py` (per-output comparator hook only if required)
- `tests/core/test_contracts.py` (M4 cases only)
- `tests/core/test_contract_registry.py` (approved deviation: hard-coded built-in contract ID expectations only)
- `tests/core/test_moe_gdn.py` (new)
- `tests/core/test_comparator_registry.py`

Deliverables:

1. `moe/topk-route-combine/v1` validator and reference semantics with exact
   role names and `expert_outputs` isolation path frozen by D6.
2. Built-in exact index-set comparator for `topk_indices`, reporting
   routing-flip coordinates and logit margin; numeric comparison for
   `topk_weights` and `output`.
3. `recurrence/gated-deltanet/v1` validator and reference semantics for
   `q`, `k`, `v`, `decay`, `beta`, `state_in` -> `output`, `state_out` per D6.
4. Scenario state-carry compatibility for multi-step GDN traces.
5. Tests for close-logit near-tie routing, gross indexing bugs, state decay
   bugs and negative shape/dtype cases.

Acceptance gate:

- Injected routing-flip and state-decay bugs are detected by the new
  contracts/comparator.
- Near-tie flips are reported with margin evidence, not silently conflated with
  gross index errors.
- No-Torch core tests pass.

### W3b — Semantic detector extensions and hybrid fixture (Wave 3, P1)

Owner: semantic developer. Branch `feat/0.13-m4-semantic`. Depends on W3a.

Exclusive files:

- `inferref/semantic/module_type.py`
- `inferref/semantic/source_function.py`
- `tests/core/test_semantic.py`
- `tests/core/test_region_recommend.py`
- `tests/fixtures/hybrid_block/` (new synthetic fixture; do not modify
  unrelated fixtures)

Deliverables:

1. Module/source patterns for MoE routing/dispatch (`SparseMoeBlock`,
   `Qwen3MoeSparseMoeBlock`, `topk`) and GDN/QSA recurrence
   (`GatedDeltaNet`, `chunk_gated_delta_rule`,
   `recurrent_gated_delta_rule`).
2. Synthetic hybrid block fixture containing SDPA + GDN + MoE, detected cleanly
   by `inferref region detect`.
3. Contract-bound testcase extraction and injected routing-flip/state-decay
   verification on the fixture.

Acceptance gate:

- `inferref region detect` identifies all three block families with
  deterministic confidence/evidence.
- Extracted testcases validate and the injected bugs fail as expected.
- Existing semantic/region tests remain green.

### W4a — Scaled FP8 and W8A8 bias Python semantics (Wave 4, P1)

Owner: quantization developer. Branch `feat/0.13-m3-scaled-fp8`. Depends on
W1b and W3a merged (shared `quantization/spec.py` and `contracts/builtin.py`).

Exclusive files:

- `inferref/quantization/spec.py`
- `inferref/quantization/reference.py`
- `inferref/quantization/artifacts.py`
- `inferref/quantization/__init__.py`
- `inferref/contracts/builtin.py` (M3 contracts only)
- `tests/core/test_quantization.py`
- `tests/core/test_quantization_kv_cache.py` (approved deviation: W1a scaled-FP8 descriptor negative expectations for newly supported e5m2/per_block/per_axis and per_group axes only; keep KV-level restrictions tested)
- `tests/core/test_quantization_artifacts.py` (approved deviation: W1a negative expectation for e5m2 feature token only)
- `tests/core/test_contracts.py` (M3 cases only)
- `tests/core/test_contract_registry.py` (approved deviation: hard-coded built-in contract ID expectations only)
- `tests/core/test_quantization_scaled_fp8.py` (new)
- `tests/core/test_w8a8_contract.py`
- `tests/core/test_w8a8_reference.py`

Deliverables:

1. `scaled-fp8-e4m3fn/v1` and `scaled-fp8-e5m2/v1` with `per_tensor`,
   `per_axis`, and 2D `per_block` plus optional `block_shape`; scale shape
   `ceil(M/bm) x ceil(N/bn)`; strict validation of rank/block shapes.
2. `linear/scaled-fp8/v1` contract: FP8 inputs/weights decoded to float32,
   scales applied before accumulation, float32 accumulate, single output cast;
   feature `quantization/scaled-fp8/v1`.
3. `linear/w8a8-int32-accum-bias/v1` preserving frozen W8A8 semantics; bias
   cast to float32 and added after the float32 scale epilogue and before final
   output cast; explicit overflow rejection.
4. Negative tests for malformed `block_shape`, mismatched scale shapes,
   unknown FP8 schemes and W8A8 bias ordering.

Acceptance gate:

- `(1,128)` and `(128,128)` blockwise references match an independent oracle.
- Existing W8A8 contract remains unchanged.
- No-Torch core tests pass.

### W4b — C++ scaled FP8 dequantization and goldens (Wave 4, P1)

Owner: C++ developer. Branch `feat/0.13-m3-cpp-scaled-fp8`. Depends on W4a
merged.

Exclusive files:

- `cpp/include/inferref/quantization.hpp`
- `cpp/include/inferref/testcase.hpp` (only scaled FP8 rules)
- `cpp/examples/quantization_selftest/main.cpp` (approved deviation: W1a scaled-FP8 negative expectations and Descriptor block_shape support only; keep affine/NF4/LUT/2-bit self-tests unchanged)
- `scripts/generate_cpp_golden.py`
- `tests/fixtures/cpp_quantization_goldens/`
- `tests/core/test_cpp_quantization_goldens.py`

Deliverables:

1. C++ parser/dequantizer for scaled FP8 schemes and `block_shape`/scale
   shapes; unknown layouts fail closed.
2. Float32 bit-exact parity with Python for `per_tensor`, `per_axis` and
   `per_block` `(1,128)`/`(128,128)` cases.
3. Deterministic goldens and C++ self-test updates.

Acceptance gate:

- C++ `ctest` passes; Python/C++ goldens match bit-for-bit.
- Existing NF4/INT4/INT8 C++ goldens remain unchanged.

### W4c — Offline quantization importers (Wave 4, P1)

Owner: quantization developer. Branch `feat/0.13-m3-importers`. Depends on W4a
merged and `InferRef_0.13_Scaled_FP8_Importers.md` freeze.

Exclusive files:

- `inferref/quantization/importers/__init__.py` (new)
- `inferref/quantization/importers/gguf.py` (new)
- `inferref/quantization/importers/awq.py` (new)
- `inferref/quantization/importers/gptq.py` (new)
- `inferref/quantization/importers/torchao.py` (new)
- `tests/core/test_quantization_importers.py` (new)
- `tests/fixtures/quantization_importers/` (new deterministic fixtures)

Deliverables:

1. Strict read-only GGUF parser/projector for `Q8_0`, `Q4_0`, `Q4_1` and the
   frozen allowlisted `Q4_K`/`Q2_K` subset; unknown layouts/versions fail
   closed.
2. AWQ/GPTQ packed `qweight`/`qzeros`/`scales` projection into
   `affine-uint4/v1` with explicit `bits=4`, `group_size`, `desc_act=False`;
   unsupported bit widths/desc_act/shapes rejected.
3. TorchAO pure-metadata projection helper for pinned affine INT8/INT4 state
   dicts, per the freeze document.
4. No external library or Torch import; all importer tests run in a no-Torch
   subprocess.

Acceptance gate:

- Deterministic fixtures cover each supported profile and every fail-closed
  negative case.
- No-Torch importer tests pass on core install.
- No model downloads or third-party runtime dependencies.

### W5a — Evaluation v0.3, three arms and repeats (Wave 5, P1)

Owner: Agent/evaluation developer. Branch `feat/0.13-m6-eval03`. Depends on
W1a/W1b + W2a/W2c + W3a merged and D8 freeze.

Exclusive files:

- `inferref/agent/evaluation.py`
- `inferref/agent/evaluation_host.py`
- `inferref/agent/evaluation_worker.py`
- `inferref/agent/evaluation_mcp.py`
- `inferref/agent/ablation/` (new package)
- `inferref/cli/main.py` (evaluate options only)
- `tests/agent/test_repair_evaluation.py`
- `tests/agent/test_ablation.py` (new)

Deliverables:

1. Evaluation v0.3 and Attestation v0.6 read/write support with backward
   compatibility for evaluation 0.2 / attestation 0.5.
2. `--arm {inferref_full, inferref_status_only, no_inferref}`:
   `no_inferref` uses an identical isolated workspace, prompt, holdouts and
   budgets with a standard pytest/CLI runner and no `inferref-mcp` server.
3. `--repeats N` and `--randomize-order` with fresh isolated trials per
   `(benchmark, agent, arm)` cell; aggregated report with pass rate, median/IQR
   engine runs, median/IQR wall time and token/cost when reported.
4. Same workspace integrity and final holdout rerun verification for all arms;
   verifiable Attestation 0.6 digest.

Acceptance gate:

- Deterministic fake agents pass/fail identically under each arm's intended
  policy; `no_inferref` has no MCP server in its command.
- `--repeats 3` produces a valid aggregated report and verifiable digest.
- Existing M4 evaluation/audit invariants remain green.

### W5b — Three Python hard benchmarks (Wave 5, P1)

Owner: Agent/evaluation developer. Branch `feat/0.13-m6-bench-python`. Depends
on W5a and W1/W3 merged.

Exclusive files:

- `examples/agent_eval/quant_kv_decode_drift/` (new)
- `examples/agent_eval/moe_topk_dispatch_stride/` (new)
- `examples/agent_eval/deep_layer_2d_narrow/` (new)
- `inferref/agent/evaluation.py` (benchmark kind/generator additions only)
- `inferref/agent/evaluation_host.py` (case wiring only)
- `tests/agent/test_repair_evaluation.py`

Deliverables:

1. `quant_kv_decode_drift`: multi-step INT8 KV append + GQA decode; prefill
   passes, decode diverges at step 5 from per-head scale slot indexing; visible
   and holdouts.
2. `moe_topk_dispatch_stride`: MoE Top-K/combine expert-offset stride bug
   requiring `num_experts > 4` and `top_k >= 2`; visible and multi-expert
   holdouts.
3. `deep_layer_2d_narrow`: 8-step x 16-layer synthetic engine with a
   decode-only conditional layer bug; designed so 2D narrowing avoids budget
   exhaustion.
4. Deterministic fake-agent CI tests: baseline fails holdouts; repaired patch
   passes visible and all holdouts; anti-spoiler TASK.md.

Acceptance gate:

- Each benchmark fails baseline and passes repaired patch in fake-agent tests.
- `deep_layer_2d_narrow` demonstrates 2D narrowing within the run budget.
- Existing M4 benchmarks remain smoke/control tasks and stay green.

### W5c — C++ `cpp_lut_q2_kernel` benchmark (Wave 5, P1)

Owner: C++/Agent developer. Branch `feat/0.13-m6-bench-cpp`. Depends on W5a,
W1c (LUT-Q2) and W2b (adapter v0.3) merged.

Exclusive files:

- `examples/agent_eval/cpp_lut_q2_kernel/` (new: benchmark.json, engine C++
  harness, adapter.json v0.3 with `build`/`binary_paths`, TASK.md, prepare.py)
- `tests/agent/test_cpp_lut_benchmark.py` (new)

Deliverables:

1. Header-only C++ LUT-Q2 kernel repair benchmark with a v0.3 adapter
   declaring `build` and `binary_paths`.
2. Baseline fails visible/holdouts; repaired C++ patch passes; rebuild changes
   binary fingerprint.
3. Deterministic fake-agent test that compiles/runs where a C++ toolchain is
   available; missing toolchain is an explicit skip, never a silent pass.

Acceptance gate:

- Windows MSVC CI builds and runs the benchmark; C++ self-test/ctest remains
  green.
- `verify_patch` integration detects stale binary and rebuilds correctly.
- No Python source edits are required to repair the C++ kernel.

## 3. Waves and merge order

```text
Wave 0 (docs/freeze): W0 freezes and decisions D1-D8.
Wave 1 (P0): W1a -> W1b (same Python owner); W1c C++ starts after W0 freeze,
             final goldens after W1a/W1b merge.
Wave 2 (P0): W2a -> W2b -> W2c -> W2d (alignment/agent shared files).
Wave 3 (P1): W3a -> W3b; starts after Wave 1 merge, may run parallel with Wave 2.
Wave 4 (P1): W4a -> W4b/W4c; starts after W1b and W3a merge (shared spec/builtin
             files), may run parallel with Wave 2/3 after rebase.
Wave 5 (P1): W5a -> W5b/W5c; starts after W1+W2+W3; W4 is not a blocker.
Release:    0.13.0 gate = Wave 1 + Wave 2; P1 waves ship when green.
```

Parallelism is allowed only when file ownership is disjoint. In particular:

- `W1a` and `W1b` are sequential because both touch `quantization/__init__.py`,
  `quantization/artifacts.py` and `contracts/builtin.py`.
- `W1c` may begin once W0 freezes are approved, but its committed goldens must
  be regenerated after W1a/W1b merge.
- `W2a`/`W2b`/`W2c` share `alignment/runner.py`, `agent/service.py` and
  `agent/mcp_server.py`; merge in order.
- `W3a` and `W4a` share `contracts/builtin.py`; W4a starts after W3a merge or
  is integrated by a single contracts owner.
- `W5b` and `W5c` may run in parallel after W5a; W5b owns evaluation kind
  registration and W5c owns only the C++ benchmark directory.

## 4. Verification matrix

| Platform | Scope | Required timing |
| --- | --- | --- |
| Windows local | Full `pytest tests` (core/frontend/agent/docs), Ruff 0.17.5, `scripts/check_agent_workflow_skill.py`, C++ `ctest` | Every work package; full before wave gate |
| No-Torch core | Subprocess test blocking `import torch`; core quantization/KV/LUT/importer tests | Every core/quantization WP |
| WSL Arch Linux | Core/no-Torch/agent/docs and C++ where toolchain is available; network via `127.0.0.1:7897` when needed | Wave gates; record exact commands |
| Remote CircleCI | Branch 16/16 and tag 23/23 qualification | Before any 0.13 release |
| A770/XPU | Optional local evidence for GPU-related changes | Record when run; never claim without run |
| Real checkpoints/agents | Optional local evidence only; no CI dependency; no agent reruns without approval | Not a CI gate |
| Packaging | `uv build`, `uvx twine check`, `check_distributions.py --install`, C++/skill release assets | 0.13 release wave |

Windows-only results must say Windows-only. Linux results must name the exact
WSL/CircleCI environment. Do not convert a local artifact check into a
post-publish validation claim.

## 5. Definition of done (each work package)

- Focused new tests fail before the change and pass after it.
- Relevant suites are green: `tests/core`, `tests/agent`, `tests/frontend`,
  `tests/docs` as applicable; C++ `ctest` for C++ changes.
- `uvx --from ruff==0.17.5 ruff check inferref tests scripts` passes.
- No-Torch core acceptance remains intact.
- Compatibility rules in §1.2 are respected; no renumbering, no silent
  degradation, no new core runtime dependency.
- User-visible changes are recorded in `CHANGELOG.md` under `Unreleased`.
- Evidence includes exact commands, environment, changed files and results.
- No unrelated refactors or generated artifacts in the patch.

## 6. Dispatch briefs

### W0 brief

> Read the 0.13 SPEC and write the Wave 1 freeze documents before any runtime
> code. Freeze KV axes/shapes/dynamic updates, LUT block indexing/tail rules
> and the M1/M3 scaled-FP8 dependency. Record D1–D8 as proposed defaults for
> maintainer approval. Do not modify runtime code.

### W1a brief

> Implement 0.13 M1 Python quantized KV cache and scenario drift in an isolated
> worktree. Only edit W1a files. Follow the KV freeze document exactly; keep
> core numpy-only and no-Torch tests. Add contract validators, reference,
> feature preflight and drift metrics. Generate C++ handoff fixtures. Run
> focused and full core tests. Report exact commands and results.

### W1b brief

> Implement 0.13 M2 Python 2-bit/LUT in an isolated worktree based on W1a.
> Only edit W1b files. Preserve `pack_nibbles`/`unpack_nibbles` for 4-bit only;
> add generalized sub-byte packing with zero tail-bit validation. Add LUT-Q2
> (and LUT-Q4 if approved), contracts, feature token and tests. Do not claim
> C++ parity until W1c runs.

### W1c brief

> Implement 0.13 C++ Wave 1 ABI in an isolated worktree. Only edit W1c files.
> Append wire codes 20/21, preserve codes 1..19, enforce 2-bit zero tail bits,
> parse LUT-Q2/Q4 and KV testcases, and match Python float32 goldens bit-for-bit.
> Run `ctest` on Windows; report Linux as unverified unless actually run.

### W2a brief

> Implement 0.13 M5.1 Alignment Session v0.2 in an isolated worktree. Only edit
> W2a files. Keep 0.1 readable; add scenario-backed step boundaries, carried
> state hashing, temporal midpoint search then spatial narrowing, and minimal
> `(step, region)` testcase emission. Use the 16x28 synthetic fixture and count
> boundary evaluations. Report exact results.

### W2b brief

> Implement 0.13 M5.2 Adapter v0.3 in an isolated worktree based on W2a. Only
> edit W2b files. Add optional `binary_paths` composite SHA-256 and opt-in
> `build` with `shell=False` and host policy. Preserve 0.1/0.2 adapters. Test
> unchanged/changed/missing binary and build failure. Report exact results.

### W2c brief

> Implement 0.13 M5.3 `inferref_verify_patch` in an isolated worktree based on
> W2b. Only edit W2c files. Add rebuild warning, failing boundary + neighbor
> batch execution, and the exact delta/regression schema. Prove one-process
> batch launch and path-policy enforcement with a fake adapter.

### W2d brief

> Implement 0.13 M5.4 diagnostic fingerprints in an isolated worktree. Only
> edit W2d files. Add deterministic numpy-only patterns with confidence and
> slice evidence; attach to full-mode compare/MCP and omit in `status_only`.
> Test all six patterns and absence in status_only. Report exact results.

### W3a brief

> Implement 0.13 M4 MoE/GDN contracts in an isolated worktree based on Wave 1.
> Only edit W3a files. Follow the frozen role lists, comparator ID/config and
> GDN recurrence equation. Add exact Top-K index comparator with routing-flip
> coordinates and margin evidence; preserve numeric comparison for weights and
> output. Run focused and full core tests.

### W3b brief

> Implement 0.13 M4 semantic detectors and hybrid fixture in an isolated
> worktree based on W3a. Only edit W3b files. Add MoE/GDN patterns and a
> synthetic SDPA+GDN+MoE fixture; verify region detection, testcase extraction
> and injected bugs. Report exact results.

### W4a brief

> Implement 0.13 M3.1/M3.2 scaled FP8 and W8A8 bias in an isolated worktree
> based on W1b and W3a. Only edit W4a files. Follow the Scaled FP8/importers
> freeze and frozen W8A8 contract. Add per_tensor/per_axis/2D per_block,
> `linear/scaled-fp8/v1`, feature token and bias-after-epilogue semantics. Run
> focused and full core tests.

### W4b brief

> Implement 0.13 M3.1 C++ scaled FP8 dequantization in an isolated worktree
> based on W4a. Only edit W4b files. Add parser/dequantizer, block shape
> validation and bit-exact Python/C++ goldens. Run `ctest` on Windows; report
> unverified platforms honestly.

### W4c brief

> Implement 0.13 M3.3 offline importers in an isolated worktree based on W4a.
> Only edit W4c files. Implement strict read-only GGUF/AWQ/GPTQ/TorchAO
> projections per freeze; reject unsupported profiles, bit widths, desc_act and
> shapes. Keep numpy-only/no-Torch; add deterministic fixtures and no-Torch
> subprocess tests.

### W5a brief

> Implement 0.13 M6.2 Evaluation v0.3/Attestation 0.6 in an isolated worktree
> based on W1/W2/W3. Only edit W5a files. Add three arms, `no_inferref` runner
> without MCP, repeats/randomized order, aggregated statistics and verifiable
> digest. Preserve 0.2/0.5 compatibility and audit invariants.

### W5b brief

> Implement 0.13 M6.1 three Python hard benchmarks in an isolated worktree
> based on W5a. Only edit W5b files. Add `quant_kv_decode_drift`,
> `moe_topk_dispatch_stride` and `deep_layer_2d_narrow` with visible/holdouts
> and anti-spoiler tasks. Prove baseline fail/repaired pass with deterministic
> fake agents; show 2D narrowing benefit.

### W5c brief

> Implement 0.13 M6.1 `cpp_lut_q2_kernel` in an isolated worktree based on W5a,
> W1c and W2b. Only edit W5c files. Provide a header-only C++ harness, v0.3
> adapter with build/binary_paths, baseline/repaired fake-agent test and
> verify_patch stale-binary check. Use Windows MSVC CI; explicit skip only when
> no toolchain exists.

## 7. Release checklist (0.13.0, after P0 gates)

- [ ] All approved P0 work packages merged and green; P1 status recorded.
- [ ] `CHANGELOG.md` Unreleased -> 0.13.0; `docs/releases/0.13.0.md` written.
- [ ] Version bump in `pyproject.toml` and `inferref/ir/version.py`.
- [ ] Full Windows tests, no-Torch core, Ruff 0.17.5, Agent skill check, C++
      ctest; WSL/Linux results recorded; A770 optional.
- [ ] Distribution build/twine/install check; C++/skill release assets and
      `SHA256SUMS` verified.
- [ ] Branch CI 16/16 and tag qualification 23/23 before GitHub Release.
- [ ] Publish GitHub Release assets first; upload the exact same wheel/sdist to
      PyPI only after explicit maintainer approval with `UV_PUBLISH_TOKEN`.
- [ ] Post-publish install checks in fresh Windows/Docker/WSL environments;
      record evidence in `docs/dev/status/` without editing old snapshots.
- [ ] Do not reuse or overwrite 0.12.x versions; any post-release change uses a
      new version.

## 8. Risk register

| Risk | Mitigation |
| --- | --- |
| M1 FP8 KV depends on M3 scaled FP8 | D2 decision: pull minimal e4m3fn per-tensor/per-axis descriptor into Wave 1; freeze before W1a |
| KV per-head/per-token/per-group axes ambiguous | D3 freeze document with exact axis numbers, scale shapes and dynamic update rules |
| 2-bit tail bits or LSB order differ between Python/C++ | D5 freeze; tests for `numel % 4` 0..3 and non-zero tail rejection; bit-exact goldens |
| Adding int2/uint2 accidentally loosens `pack_nibbles` | Keep nibble functions restricted to int4/uint4; separate generalized sub-byte API; negative tests |
| LUT codebook identity/length ambiguity | Scheme-specific codebook length (4/16), non-empty identity, fail-closed validation; Q4 stretch if needed |
| Scaled FP8 block shape/layout ambiguity | Freeze `block_shape`, scale shape and rank; independent oracle and C++ parity |
| GGUF/AWQ/GPTQ format fragmentation | Strict allowlist per importer, deterministic fixtures, reject unknown/unsupported layouts |
| MoE near-tie flips cause flaky failures | Separate exact index mismatch from margin-annotated near-tie warning; comparator tests |
| GDN recurrence equation unspecified | Freeze equation, gate ordering and state shape before W3a; injected decay-bug tests |
| 2D alignment state hashing/materialization bugs | Hash inputs+carried state; deterministic binary search; 16x28 fixture count; fail closed on missing state |
| Adapter `build` arbitrary execution | Trusted adapter config only, `shell=False`, host read/write policy, timeout, opt-in |
| Stale compiled binary during repair | `binary_paths` composite SHA-256 bound to engine revision; `verify_patch` warns on unchanged hash |
| Diagnostic fingerprints over-claim | Deterministic heuristics, confidence + slice evidence, no invented cause, omitted in status_only |
| `no_inferref` arm unfairness | Identical workspace/prompt/holdouts/budgets, randomized order, same final rerun verification |
| Shared-file merge conflicts | One writer per worktree; merge order in §3; later branches rebase on merged predecessor |
| Unverified Linux/platform claims | Record exact environment; never claim unrun platforms; use WSL/CircleCI evidence only when actually run |
