# InferRef 0.13.2: Entrypoint Parity, README / Skill Sync & Doc-Drift Gate Checklist

> **Target:** Patch release `0.13.2` (wire-compatible with `0.13.0` / `0.13.1`;
> no `.irtensor`, Trace IR, Testcase, Adapter, Alignment, or Evaluation format
> changes).
> **Audience:** Execution checklist for the coding agent responsible for
> entrypoint parity, documentation/skill alignment, and CI drift prevention.

## 0. Constraints & Non-Goals

- **No wire/ABI changes**: Keep `.irtensor`, Trace IR `0.1`/`1.0`, Testcase
  `0.1`-`0.4`, Adapter `0.1`-`0.3`, Alignment `0.1`-`0.2`, and Evaluation
  `0.2`-`0.3` unchanged.
- **No core dependency changes**: Core `inferref` remains numpy-only; no-Torch
  subprocess test must remain green.
- **PyPI link hygiene**: Every link in `README.md` must remain an **absolute
  GitHub URL** (0 relative links), matching the PyPI release gate.
- **No unverified claims**: Keep `evaluation_mcp.py` blind-proxy scope accurate
  (do not claim `inferref_alignment_*` or `cpp_lut_q2_kernel` are inside
  `inferref agent evaluate` until implemented).

---

## 1. Entrypoint Functional Parity (Code)

### 1.1 Add `inferref align verify-patch` CLI Subcommand
- [ ] **`inferref/cli/align.py`** (alongside `init`, `plan`, `run`, `status`,
      `summary`, `narrow`, `note`, `report` around lines 534-606):
  - Add `verify-patch` subparser taking:
    - positional `session` (alignment session directory),
    - `--rebuild` (default `False`, opt-in adapter `build` hook),
    - `--no-neighbors` (maps to `include_neighbors=False`, default `True`),
    - `--adapter` (optional override path, matching `service.verify_patch`),
    - `--json` (machine-readable output matching `AgentResponse.to_dict()`).
  - Delegate directly to `inferref.agent.service.verify_patch(...)` so CLI and
    MCP `inferref_verify_patch` share identical validation, binary-fingerprint
    checking, unchanged-binary warning, and delta/regression semantics.
  - Return non-zero exit code on `status == "error"` or failing verification
    consistently with `inferref align run`.
- [ ] **Tests**: Add CLI unit/integration tests covering `inferref align
      verify-patch --json`, `--rebuild`, `--no-neighbors`, unchanged-binary
      warning, and non-zero exit on build/adapter-digest mismatch.

### 1.2 Export Offline Importers from `inferref.quantization`
- [ ] **`inferref/quantization/__init__.py`**:
  - Add lazy re-exports (matching `bitsandbytes` / `nf4` / `kv_cache` /
    `reference` pattern in `TYPE_CHECKING` and `__getattr__`) for:
    - `ImportedQuantization`, `GGUFModel`, `GGUFTensorInfo`,
    - `parse_gguf`, `import_gguf`, `import_awq`, `import_gptq`,
      `import_torchao`.
  - Keep `import inferref.quantization` stdlib-only until an attribute is
    accessed (preserving lazy numpy import invariant).
- [ ] **Tests**: Verify lazy import works in the no-Torch subprocess test and
      matches `inferref.quantization.importers.<symbol>` identity.

### 1.3 Minor Cleanup (Optional, Same PR)
- [ ] **`inferref/quantization/importers/__init__.py`**:
  - Optionally reuse `inferref.tensor.dtype_numpy.bfloat16_bytes_to_float32`
    inside `_scales_to_float32` to avoid duplicating the `uint16 -> float32`
    bit-shift logic (preserve exact output dtype, ownership, and finiteness
    checks).

---

## 2. `skills/inferref/` & `docs/AGENT_WORKFLOW.md` Sync (Highest Doc Priority)

All skill files currently lag at `0.7`-`0.12.1` (`SKILL.md` 2026-09-03;
`references/{adapter,protocol,workflows}.md` 2026-08-16; `references/cli.md`
2026-10-29). Bring every file to `0.13.x`:

### 2.1 `skills/inferref/SKILL.md`
- [ ] Update the canonical Agent debugging loop to include:
  1. `align init` (with `--scenario` for 2D `Step x Layer` stateful debugging),
  2. `align plan` / `align narrow` (2D temporal + spatial midpoint narrowing),
  3. inspecting `diagnostic_fingerprints` from `full`-mode compare/MCP output,
  4. patching engine code and calling **`inferref_verify_patch(rebuild=True)`**
     (or `inferref align verify-patch --rebuild`) to verify binary freshness,
     error delta, and neighbor regressions in one step.
- [ ] Add quick-reference mention of `0.13` contracts (`kv-cache/quantized-append/v1`,
      `attention/sdpa-gqa-quant-kv/v1`, `linear/lut-q2-w2a16{,-bf16}/v1`,
      `linear/scaled-fp8/v1`, `linear/w8a8-int32-accum-bias/v1`,
      `moe/topk-route-combine/v1`, `recurrence/gated-deltanet/v1`).

### 2.2 `skills/inferref/references/adapter.md`
- [ ] Upgrade header and schema example from **Engine Adapter v0.2** to
      **Engine Adapter v0.3** (`"format_version": "0.3"`), noting `0.1`/`0.2`
      backward readability.
- [ ] Document `binary_paths` (composite SHA-256 auto-bound into
      `engine_revision`) and opt-in `build` (`{"argv": [...], "cwd": "...",
      "timeout_s": ...}`, strictly `shell=False`, policy-checked).
- [ ] Document `0.13` capability feature tokens:
      `quantization/kv-cache/v1`, `quantization/lut-q2/v1`,
      `quantization/scaled-fp8/v1` (alongside `quantization/w8a8-int32-accum/v1`
      and `batch_execution`).

### 2.3 `skills/inferref/references/protocol.md`
- [ ] List all 15 tools registered in `inferref/agent/mcp_server.py`:
  - Core: `inferref_capabilities`, `inferref_context`,
    `inferref_extract_testcase`, `inferref_compare_outputs`,
    `inferref_run_engine`, `inferref_run_scenario`.
  - Alignment & verification: `inferref_alignment_init`,
    `inferref_alignment_plan`, `inferref_alignment_run`,
    `inferref_alignment_status`, `inferref_alignment_summary`,
    `inferref_alignment_narrow`, `inferref_alignment_note`,
    `inferref_alignment_report`, `inferref_verify_patch`.
- [ ] Document `diagnostic_fingerprints` payload structure in `full` mode and
      explicit omission in `status_only` mode.
- [ ] Explicitly note the boundary between `inferref-mcp` (full 15-tool server)
      and `evaluation_mcp.py` (3-tool blind evaluation proxy:
      `inferref_capabilities`, `inferref_context`, `inferref_run_engine`).

### 2.4 `skills/inferref/references/cli.md`
- [ ] Add `inferref align init --scenario <dir>` (2D Alignment Session v0.2).
- [ ] Add `inferref align verify-patch <session> [--rebuild] [--no-neighbors] [--json]`.
- [ ] Update `inferref agent evaluate` flags:
      `--arm {inferref_full,inferref_status_only,no_inferref}`,
      `--repeats N`, `--randomize-order`, and note Attestation `0.6`.
- [ ] Note `compare --first-failure --json` diagnostic fingerprint fields.

### 2.5 `skills/inferref/references/workflows.md` & `docs/AGENT_WORKFLOW.md`
- [ ] Update `workflows.md` to add:
  - 2D stateful decode narrowing workflow (`align init --scenario` -> `narrow`),
  - C++ compiled-engine patch loop (`Adapter v0.3` + `inferref_verify_patch`),
  - reference links to `InferRef_0.13_Quantization_and_Agent_Loop.md` and
    `InferRef_0.13_Alignment_2D_Adapter_v0.3.md`.
- [ ] Update `docs/AGENT_WORKFLOW.md` (currently referencing `Engine Adapter v0.2`
      at line 393) to match `SKILL.md` and `Adapter v0.3` / `verify_patch`.

---

## 3. `README.md` & `docs/index.md` Alignment

### 3.1 `README.md` (Keep All Links Absolute GitHub URLs)
- [ ] **Line ~36**: Update `Adapter v0.2 declares...` -> mention **Adapter v0.3**
      (`binary_paths` SHA-256 fingerprinting and opt-in `build` hook, with
      `0.1`/`0.2` backward compatibility).
- [ ] **Lines ~96-125 (`Current dtype and quantization limits`)**:
  - Replace stale `0.12.x` framing with current `0.13.x` capabilities so the
    `0.13.1` scope paragraph does not appear without context:
    - `int2` / `uint2` (wire codes 20/21, LSB-first packing) and
      `lut-q2/v1` / `lut-q4/v1` codebook quantization,
    - `scaled-fp8-e4m3fn/v1` & `scaled-fp8-e5m2/v1` (including 2D `per_block`
      / `block_shape`),
    - Quantized KV-cache (`kv-cache/quantized-append/v1`,
      `attention/sdpa-gqa-quant-kv/v1`) and scenario KV drift tracking,
    - `linear/w8a8-int32-accum-bias/v1`,
    - MoE (`moe/topk-route-combine/v1` + `topk/index-set/v1`) and Gated
      DeltaNet (`recurrence/gated-deltanet/v1`),
    - Read-only numpy-only offline importers (`GGUF`, `AWQ` with explicit
      `pack_order`, `GPTQ` with explicit `gptq_version`, `TorchAO`).
- [ ] **Lines ~155-175 (`Alignment orchestration`)**:
  - Add 2D `Step x Layer` Alignment Session v0.2 (`inferref align init --scenario`),
    `inferref align verify-patch`, and `compare --first-failure` diagnostic
    fingerprints.
- [ ] **MCP tools section (~lines 270-295)**:
  - Update tool list to include `inferref_alignment_{init,plan,run,status,summary,narrow,note,report}`
    and `inferref_verify_patch`.
- [ ] **Line ~402**:
  - Fix stale `Attestation v0.5` -> **`Attestation v0.6`** (matching line 317's
    `Evaluation v0.3` and `ATTESTATION_VERSION = "0.6"` in code, noting `0.5`
    remains readable).

### 3.2 `docs/index.md`
- [ ] In **Start here** / **Build an integration**, add primary links to:
  - 2D Alignment & Adapter v0.3 (`spec/InferRef_0.13_Alignment_2D_Adapter_v0.3.md`),
  - 0.13 Quantization & Importers (`spec/InferRef_0.13_Scaled_FP8_Importers.md`,
    `spec/InferRef_0.13_KV_Cache_Contract.md`,
    `spec/InferRef_0.13_Subbyte_LUT_Contract.md`),
  - MoE / GDN contracts (`spec/InferRef_0.13_MoE_GDN_Contract.md`).

---

## 4. Automated CI Doc / Entrypoint Drift Gate (Prevent Future Regressions)

- [ ] Add a focused pytest module (e.g. `tests/test_doc_entrypoint_parity.py`)
      running in the default core suite (no Torch required):
  1. **MCP tool parity**: Extract all `@server.tool()` function names from
     `inferref/agent/mcp_server.py` and assert every tool name appears in both
     `README.md` and `skills/inferref/references/protocol.md`.
  2. **Built-in contract parity**: Assert every `contract_id` registered in
     `inferref/contracts/builtin.py` appears in `skills/inferref/` (or
     `docs/AGENT_WORKFLOW.md`).
  3. **Version constant parity**: Assert `ENGINE_ADAPTER_VERSION`,
     `EVALUATION_VERSION`, and `ATTESTATION_VERSION` from code match the
     current version references in `README.md` and
     `skills/inferref/references/adapter.md`.
  4. **CLI alignment parity**: Assert `verify-patch` is registered under
     `inferref align` and documented in `skills/inferref/references/cli.md`.
  5. **README absolute-link check**: Keep/reuse the check asserting 0 relative
     Markdown links in `README.md`.

---

## 5. Verification Checklist Before Merge

- [ ] `pytest -q` (full suite + new `test_doc_entrypoint_parity.py`) passes.
- [ ] No-Torch core subprocess test passes (including lazy importer exports).
- [ ] `ruff check` clean.
- [ ] Existing Agent workflow skill check passes.
- [ ] Verify `skills/inferref/` tarball packaging script still includes all
      updated `references/*.md` files cleanly.

---

## 6. Agent Dispatch Brief (Ready to Hand Off)

> Implement `docs/spec/InferRef_0.13.2_Entrypoint_Docs_Alignment.md` in a clean
> branch off `0.13.1`. Complete sections 1-4 in order:
> (1) add `inferref align verify-patch` delegating to `service.verify_patch`
> and lazy-export offline importers in `inferref/quantization/__init__.py`;
> (2) bring `skills/inferref/` and `docs/AGENT_WORKFLOW.md` up to `0.13.x`
> (Adapter v0.3, all 15 MCP tools, 2D alignment, `verify_patch`, diagnostic
> fingerprints, new contracts, and Evaluation v0.3 flags);
> (3) update `README.md` (preserving 100% absolute GitHub URLs) and
> `docs/index.md` to eliminate `0.12.x` / `Attestation v0.5` drift;
> (4) add `tests/test_doc_entrypoint_parity.py` to fail CI on future MCP,
> contract, CLI, or version doc drift.
> Do not alter any wire/schema versions. Run full pytest, no-Torch test, ruff,
> and skill checks, and report changed files and exact test results.